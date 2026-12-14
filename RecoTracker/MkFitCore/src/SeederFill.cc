// The pixel fill of the seeder's seeds (seeder_fill_pixels(), MkSeeder.h), after the pixel fill of MkSeederAlpaka
// (fillPixelHits): a seed takes pixel hits along its circle on the pixel layers it has no hit on, and overlap hits on
// other modules, so that it carries the pixel hits its particle left. Everything is in the seeder's beam-relative
// transverse frame (SeedStructures.h); the hits are fetched from the seeder's binned pixel layers.

#include "RecoTracker/MkFitCore/interface/MkSeeder.h"
#include "RecoTracker/MkFitCore/interface/Config.h"
#include "RecoTracker/MkFitCore/interface/TrackerInfo.h"

#include <algorithm>
#include <cmath>

namespace mkfit::pixie {

  namespace {
    float wrap_phi(float d) { return d - Const::TwoPI * std::round(d / Const::TwoPI); }

    // The circle in (x, y) through the points a, b, c (b between them). s is the transverse arc length from a,
    // positive towards b. lin: a (near) straight line, the circle degenerate or R > 1e5 cm, with the unit direction
    // (ux, uy) from a to c. ok false: a line with a and c at the same point.
    struct FillCircle {
      float ax = 0, ay = 0, a2 = 0;
      float xc = 0, yc = 0, R = 1e9f, sgn = 1, ang0 = 0, ux = 0, uy = 0;
      bool lin = false, ok = false;
    };

    FillCircle fill_circle(float ax, float ay, float bx, float by, float cx, float cy) {
      FillCircle c;
      c.ax = ax, c.ay = ay;
      const float d = 2 * (ax * (by - cy) + bx * (cy - ay) + cx * (ay - by));
      c.a2 = ax * ax + ay * ay;
      const float b2 = bx * bx + by * by, c2 = cx * cx + cy * cy;
      const bool line = std::abs(d) < 1e-6f;
      if (!line) {
        c.xc = (c.a2 * (by - cy) + b2 * (cy - ay) + c2 * (ay - by)) / d;
        c.yc = (c.a2 * (cx - bx) + b2 * (ax - cx) + c2 * (bx - ax)) / d;
        c.R = std::sqrt((ax - c.xc) * (ax - c.xc) + (ay - c.yc) * (ay - c.yc));
        c.ang0 = std::atan2(ay - c.yc, ax - c.xc);
        c.sgn = wrap_phi(std::atan2(by - c.yc, bx - c.xc) - c.ang0) >= 0 ? 1.f : -1.f;
      }
      c.lin = line || c.R > 1e5f;
      c.ok = true;
      if (c.lin) {
        const float lu = std::sqrt((cx - ax) * (cx - ax) + (cy - ay) * (cy - ay));
        if (lu < 1e-6f) {
          c.ok = false;
          return c;
        }
        c.ux = (cx - ax) / lu, c.uy = (cy - ay) / lu;
      }
      return c;
    }

    // the arc length of the point of the circle nearest to (x, y), within half a turn of a
    float fill_arc_length(const FillCircle &c, float x, float y) {
      return c.lin ? (x - c.ax) * c.ux + (y - c.ay) * c.uy
                   : c.sgn * wrap_phi(std::atan2(y - c.yc, x - c.xc) - c.ang0) * c.R;
    }

    void fill_position_at_s(const FillCircle &c, float s, float &x, float &y) {
      if (c.lin) {
        x = c.ax + s * c.ux, y = c.ay + s * c.uy;
      } else {
        const float an = c.ang0 + c.sgn * s / c.R;
        x = c.xc + c.R * std::cos(an), y = c.yc + c.R * std::sin(an);
      }
    }

    // the crossing of the circle of radius r around the origin with s_lo < s < s_max, the smallest such s; false if
    // none
    bool fill_position_at_r(const FillCircle &c, float r, float s_lo, float s_max, float &x, float &y, float &s) {
      float cand[2][2];
      if (c.lin) {
        const float b = c.ax * c.ux + c.ay * c.uy, q = c.a2 - r * r, disc = b * b - q;
        if (disc < 0)
          return false;
        const float sq = std::sqrt(disc);
        cand[0][0] = c.ax + (-b - sq) * c.ux, cand[0][1] = c.ay + (-b - sq) * c.uy;
        cand[1][0] = c.ax + (-b + sq) * c.ux, cand[1][1] = c.ay + (-b + sq) * c.uy;
      } else {
        const float dc = std::sqrt(c.xc * c.xc + c.yc * c.yc);
        if (dc < 1e-6f)
          return false;
        const float aa = (r * r - c.R * c.R + dc * dc) / (2 * dc), h2 = r * r - aa * aa;
        if (h2 < 0)
          return false;
        const float h = std::sqrt(h2), ex = c.xc / dc, ey = c.yc / dc;
        cand[0][0] = aa * ex - h * ey, cand[0][1] = aa * ey + h * ex;
        cand[1][0] = aa * ex + h * ey, cand[1][1] = aa * ey - h * ex;
      }
      bool found = false;
      for (int k = 0; k < 2; ++k) {
        const float sk = fill_arc_length(c, cand[k][0], cand[k][1]);
        if (sk > s_lo && sk < s_max && (!found || sk < s))
          x = cand[k][0], y = cand[k][1], s = sk, found = true;
      }
      return found;
    }

    // The fill score of a hit at (hx, hy) against the point (px, py) of the seed's circle at the hit's r (barrel) or
    // at the hit's z (discs): the hit's transverse distance from the line through the origin and (px, py) over srp,
    // and dq (z in the barrel, r on the discs, hit minus seed) over sq, squared and added.
    float fill_score(float hx, float hy, float px, float py, float dq, float srp, float sq) {
      const float drp = (px * hy - py * hx) / std::sqrt(px * px + py * py);
      return (drp / srp) * (drp / srp) + (dq / sq) * (dq / sq);
    }

    bool in_phi_range(float ph, float lo, float hi) {
      return lo <= hi ? (ph >= lo && ph <= hi) : (ph >= lo || ph <= hi);
    }

    // the fill's fetch pad in phi (rad), and in q (cm) around the q window
    constexpr float kPhiPad = 0.01f, kQPad = 0.1f;

    struct FillHit {
      float s;  // the arc length
      int layer;
      int index;     // the original hit index
      bool overlap;  // taken as an overlap
    };
  }  // namespace

  int seeder_fill_pixels(const SeederConfig &cfg,
                         const SeedHitSource &src,
                         const TrackerInfo &ti,
                         const SeedEventOfHits &eoh,
                         TrackVec &seeds,
                         int *n_hits_added) {
    if (n_hits_added)
      *n_hits_added = 0;
    if (cfg.pix_fill <= 0 || seeds.empty())
      return 0;
    constexpr int kMaxHits = Track::Status::kMaxSeedHits;
    // the pixel layers with hits, by increasing id; their beam spot (one per event)
    std::vector<const SeedLayerOfHits *> layers;
    for (const auto &[l, L] : eoh.layer_map())
      if (ti[l].is_pixel() && L->n() > 0)
        layers.push_back(L);
    if (layers.empty())
      return 0;
    const BeamSpot &bs = layers.front()->m_bs;
    auto hit_of = [&](int lyr, int idx) -> const Hit & { return (*src[lyr].hits)[idx]; };
    const float sig2 = cfg.pix_fill_sig * cfg.pix_fill_sig;
    const float sig2_disc = cfg.pix_fill_sig_disc > 0 ? cfg.pix_fill_sig_disc * cfg.pix_fill_sig_disc : sig2;

    std::vector<int> which;
    std::vector<std::vector<HitOnTrack>> hits;
    int n_added = 0;
    struct PixHit {
      HitOnTrack h;
      float x, y, z;
    };
    std::vector<PixHit> pix;
    std::vector<HitOnTrack> outer;
    std::vector<FillHit> add, all;
    struct Passed {
      float sc, s;
      int index;
      unsigned int mod;
    };
    std::vector<Passed> passed;
    for (int i = 0; i < (int)seeds.size(); ++i) {
      const Track &t = seeds[i];
      pix.clear();
      outer.clear();
      for (int k = 0; k < t.nTotalHits(); ++k) {
        const HitOnTrack h = t.getHitOnTrack(k);
        if (h.index < 0)
          continue;
        if (ti[h.layer].is_pixel()) {
          // the seeder's frame: x, y from the beam line at the hit's z, as SeedLayerOfHits::fill()
          const Hit &hh = hit_of(h.layer, h.index);
          const float dz = hh.z() - bs.z;
          pix.push_back({h, hh.x() - (bs.x + bs.dxdz * dz), hh.y() - (bs.y + bs.dydz * dz), hh.z()});
        } else
          outer.push_back(h);
      }
      const int np = pix.size(), no = outer.size();
      if (np < 3 || np + no >= kMaxHits)
        continue;
      // the seed's circle through its first, middle and last pixel hits, and its line z = Az + cot s
      const PixHit &A = pix[0], &B = pix[np / 2], &C = pix[np - 1];
      const FillCircle fc = fill_circle(A.x, A.y, B.x, B.y, C.x, C.y);
      if (!fc.ok)
        continue;
      const float s_last = fill_arc_length(fc, C.x, C.y);
      if (s_last <= 0)
        continue;
      const float Az = A.z, cot = (C.z - Az) / s_last;
      const float s_max = cfg.pix_fill >= 2 ? 1e4f : s_last;
      const float pt = fc.lin ? 100.f : std::max(0.3f, Const::sol_over_100 * Config::Bfield * fc.R);
      const float srp = cfg.pix_fill_w[0] + cfg.pix_fill_w[1] / pt, sq = cfg.pix_fill_w[2] + cfg.pix_fill_w[3] / pt;
      const float rA = std::sqrt(A.x * A.x + A.y * A.y);

      add.clear();
      for (const SeedLayerOfHits *L : layers) {
        const int l = L->m_id;
        const LayerInfo &li = ti[l];
        // the seed's hits on the layer, and the module of its last one there
        bool has = false;
        unsigned int mod = 0;
        for (const PixHit &p : pix)
          if (p.h.layer == l)
            has = true, mod = hit_of(l, p.h.index).detIDinLayer();
        if (has && !cfg.pix_fill_ov)
          continue;
        const float s_lo = has ? -2.f : 0.f;
        const bool disc = !li.is_barrel();
        const float sig2l = disc ? sig2_disc : sig2;
        // the straight-line pre-check
        if (disc) {
          if (std::abs(cot) < 1e-6f)
            continue;
          const float rl = rA + (li.z_mean() - Az) / cot;
          if (rl < li.rin() - 3.f || rl > li.rout() + 3.f)
            continue;
        } else {
          const float zl = Az + cot * (0.5f * (li.rin() + li.rout()) - rA);
          if (zl < li.zmin() - 3.f || zl > li.zmax() + 3.f)
            continue;
        }
        // the seed's point on the layer: at the disc's mean z, or at the barrel layer's middle radius
        float x, y, s;
        if (disc) {
          s = (li.z_mean() - Az) / cot;
          if (!(s > s_lo && s < s_max))
            continue;
          fill_position_at_s(fc, s, x, y);
          const float r = std::sqrt(x * x + y * y);
          if (r < li.rin() - 1.f || r > li.rout() + 1.f)
            continue;
        } else {
          if (!fill_position_at_r(fc, 0.5f * (li.rin() + li.rout()), s_lo, s_max, x, y, s))
            continue;
          const float z = Az + cot * s;
          if (z < li.zmin() - 1.f || z > li.zmax() + 1.f)
            continue;
        }
        // the window: q (r on the discs, z in the barrel) within qpad of qc, phi within wphi of pc
        const float rp = std::sqrt(x * x + y * y), pc = std::atan2(y, x);
        float qc, qpad;
        if (disc) {
          qc = rp;
          qpad = 0.5f * (li.zmax() - li.zmin()) / std::max(std::abs(cot), 0.05f) + cfg.pix_fill_sig * sq + 0.5f;
        } else {
          qc = Az + cot * s;
          qpad = 0.5f * (li.rout() - li.rin()) * std::abs(cot) * 1.2f + cfg.pix_fill_sig * sq + 0.5f;
        }
        const float wphi =
            (cfg.pix_fill_sig * srp + 0.5f * std::abs(li.rout() - li.rin()) * 0.05f) / std::max(1.f, rp) + 0.01f;
        const float lo = wrap_phi(pc - wphi), hi = wrap_phi(pc + wphi);
        passed.clear();
        L->for_each_in(L->phi_range(pc - wphi - kPhiPad, pc + wphi + kPhiPad),
                       L->q_range(qc - qpad - kQPad, qc + qpad + kQPad),
                       [&](unsigned int k) {
                         const float hr = L->m_r[k], hz = L->m_z[k];
                         if (std::abs((disc ? hr : hz) - qc) > qpad || !in_phi_range(L->m_phi[k], lo, hi))
                           return;
                         float px, py, ps, dq;
                         if (disc) {
                           ps = (hz - Az) / cot;
                           if (ps <= s_lo || ps >= s_max)
                             return;
                           fill_position_at_s(fc, ps, px, py);
                           dq = hr - std::sqrt(px * px + py * py);
                         } else {
                           if (!fill_position_at_r(fc, hr, s_lo, s_max, px, py, ps))
                             return;
                           dq = hz - (Az + cot * ps);
                         }
                         const float sc = fill_score(L->m_x[k], L->m_y[k], px, py, dq, srp, sq);
                         if (!(sc < sig2l))
                           return;
                         const int idx = L->m_orig[k];
                         for (const PixHit &p : pix)
                           if (p.h.layer == l && p.h.index == idx)
                             return;  // a hit of the seed's
                         passed.push_back({sc, ps, idx, hit_of(l, idx).detIDinLayer()});
                       });
        // the best hit where the seed has none; then the best on another module than the seed's (or the one just
        // taken), an overlap; ties: the lower hit index
        auto better = [](const Passed &a, const Passed &b) {
          return a.sc < b.sc || (a.sc == b.sc && a.index < b.index);
        };
        const Passed *best = nullptr;
        if (!has) {
          for (const Passed &p : passed)
            if (!best || better(p, *best))
              best = &p;
          if (best)
            add.push_back({best->s, l, best->index, false}), mod = best->mod, has = true;
        }
        if (cfg.pix_fill_ov && has) {
          const Passed *ov = nullptr;
          for (const Passed &p : passed)
            if (p.mod != mod && (!ov || better(p, *ov)))
              ov = &p;
          if (ov)
            add.push_back({ov->s, l, ov->index, true});
        }
      }
      if (add.empty())
        continue;
      // at most the free slots, the ones of smallest s (then lowest hit index)
      const int room = kMaxHits - (np + no);
      if ((int)add.size() > room) {
        std::stable_sort(add.begin(), add.end(), [](const FillHit &a, const FillHit &b) {
          return a.s < b.s || (a.s == b.s && a.index < b.index);
        });
        add.resize(room);
      }
      // the pixel hits by s (the seed's first where equal), the overlaps before the third layer dropped with
      // pix_fill_ov 2, then the outer-tracker hits
      all.clear();
      for (const PixHit &p : pix)
        all.push_back({fill_arc_length(fc, p.x, p.y), p.h.layer, p.h.index, false});
      all.insert(all.end(), add.begin(), add.end());
      std::stable_sort(all.begin(), all.end(), [](const FillHit &a, const FillHit &b) { return a.s < b.s; });
      std::vector<HitOnTrack> hv;
      int nlay = 0, prev = -1;
      for (const FillHit &a : all) {
        if (a.overlap && cfg.pix_fill_ov >= 2 && nlay < 3)
          continue;
        if (a.layer != prev)
          ++nlay, prev = a.layer;
        hv.push_back({a.index, a.layer});
      }
      const int n_new = (int)hv.size() - np;
      if (n_new <= 0)
        continue;
      hv.insert(hv.end(), outer.begin(), outer.end());
      n_added += n_new;
      which.push_back(i);
      hits.push_back(std::move(hv));
    }
    seeder_refit_seeds(cfg.fit, src, ti, seeds, which, hits);
    if (n_hits_added)
      *n_hits_added = n_added;
    return which.size();
  }

}  // namespace mkfit::pixie
