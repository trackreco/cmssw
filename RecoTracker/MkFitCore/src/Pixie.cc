#include "RecoTracker/MkFitCore/interface/Pixie.h"
#include "RecoTracker/MkFitCore/interface/SeedChain.h"
#include "RecoTracker/MkFitCore/interface/SensorGapMap.h"
#include "RecoTracker/MkFitCore/interface/TrackerInfo.h"
#include "RecoTracker/MkFitCore/src/SeedChainFinder.h"

#include <algorithm>
#include <cmath>
#include <set>
#include <stdexcept>

namespace mkfit::pixie {

  QuadFinder::QuadFinder() {
    m_finder[0] = std::make_unique<SeedChainFinder>();
    m_finder[1] = std::make_unique<SeedChainFinder>();
  }

  QuadFinder::~QuadFinder() = default;

  void QuadFinder::setup(SeedChain &plus, SeedChain &minus) {
    m_finder[0]->setup(plus);
    m_finder[1]->setup(minus);
  }

  void QuadFinder::configure(const PixieConfig &cfg, const TrackerInfo &ti) {
    m_cfg = cfg;
    // the patterns, each followed by its mirror if it has +z discs; the mirror keeps the windows
    std::vector<PixieConfig::Pattern> pats;
    for (const PixieConfig::Pattern &p : cfg.patterns) {
      pats.push_back(p);
      PixieConfig::Pattern m = p;
      bool has = false;
      for (int &l : m.layers)
        if (l >= 16 && l <= 27)
          l += 22, has = true;
      if (has)
        pats.push_back(m);
    }
    m_patterns.clear();
    m_pat_index.clear();
    for (const PixieConfig::Pattern &p : pats) {
      m_pat_index.insert({p.layers, (int)m_patterns.size()});
      m_patterns.push_back(p.layers);
    }
    // the layers: the patterns', then every one the chain can visit; OT1-P and OT2-P for the OT2 check
    for (const PixieConfig::Pattern &p : pats)
      for (int l : p.layers)
        m_hits.add_layer(l, ti[l], ti[l].is_barrel() ? 2.0 : 1.0);
    std::set<int> have;
    for (const PixieConfig::Pattern &p : pats)
      for (int l : p.layers)
        have.insert(l);
    for (int l : {0, 1, 2, 3})
      have.insert(l);
    for (int l = 16; l <= 27; ++l)
      have.insert(l), have.insert(l + 22);
    for (int l : have)
      m_hits.add_layer(l, ti[l], ti[l].is_barrel() ? 2.0 : 1.0);
    if (cfg.fk_ot1 > 0)
      m_hits.add_layer(4, ti[4], 2.0);
    if (cfg.fk_ot2 > 0)
      for (int l : {4, 6})
        m_hits.add_layer(l, ti[l], 2.0);
    m_hits.set_with_double(false);  // the batched finder is float
    // the merged-cluster tag of the pixel hits
    SeedMergedTag mt;
    mt.on = cfg.mrg.tag > 0;
    if (mt.on)
      for (int l : have)
        if (ti[l].is_pixel())
          for (int s = 0; s < ti[l].n_shapes(); ++s)
            if (!(ti[l].module_shape(s).pitch_x > 0.f && ti[l].module_shape(s).pitch_y > 0.f))
              throw std::runtime_error("pixie::QuadFinder::configure: mrg.tag needs the module pitch, which layer " +
                                       std::to_string(l) +
                                       " of this geometry does not have (a geometry file of format 5 or older); "
                                       "use a geometry of format 6 or set mrg.tag 0");
    mt.q_min = cfg.mrg.q * cfg.mrg.q_mpv, mt.dsx = cfg.mrg.dsx, mt.dsy = cfg.mrg.dsy;
    m_hits.set_merged_tag(mt);
    // the envelopes and the gap map
    m_env = std::make_unique<SeedLayerEnvelopes>();
    m_env->setup(ti, have);
    m_env->delta = cfg.crossing_margin;
    m_gap.reset();
    if (cfg.gap_map_margin >= 0) {
      m_gap = std::make_unique<SensorGapMap>();
      m_gap->build(ti, cfg.gap_map_margin);
    }
    // the two chains: the parameters, the options, the window tables
    SeedingParams P;
    P.pt_min = cfg.pt_min, P.d0_max = cfg.d0_max, P.zv = cfg.zv, P.marg_b = cfg.marg_b;
    P.phi_c = cfg.phi_c, P.q_c = cfg.q_c, P.phi_d = cfg.phi_d, P.q_d = cfg.q_d;
    const double ws = cfg.win_scale;
    auto params_of = [&](const PixieConfig::Pattern &p) {
      SeedingParams Q = P;
      if (p.win[0] >= 0)
        Q.phi_c = p.win[0], Q.q_c = p.win[1], Q.phi_d = p.win[2], Q.q_d = p.win[3];
      Q.b_phi_d = p.bwin[0], Q.b_q_d = p.bwin[1];
      Q.s_ref = p.sref;
      for (const PixieConfig::EtaWin &e : p.eta_win) {
        SeedingParams::EtaWin w{e.lo, e.hi, e.aphi, e.bphi, e.aq, e.bq};
        w.aphi *= ws, w.bphi *= ws, w.aq *= ws, w.bq *= ws;
        Q.add_eta_win(w);
      }
      Q.phi_c *= ws, Q.q_c *= ws, Q.phi_d *= ws, Q.q_d *= ws;
      Q.b_phi_d *= ws, Q.b_q_d *= ws;
      return Q;
    };
    for (int sd = 0; sd < 2; ++sd) {
      m_chain[sd] = std::make_unique<SeedChain>();
      SeedChain &C = *m_chain[sd];
      C.P = P;
      C.P.phi_c *= ws, C.P.q_c *= ws, C.P.phi_d *= ws, C.P.q_d *= ws;
      C.max_holes = cfg.max_holes;
      C.max_holes_ot = cfg.max_holes_ot;
      C.start_holes = cfg.start_holes;
      C.lead_only = cfg.lead_only;
      C.inner_ot_only = cfg.inner_ot_only;
      C.start_gap = cfg.start_gap;
      C.gap_map = m_gap.get();
      C.setup(*m_env, sd == 0 ? 1 : -1, have);
    }
    for (const PixieConfig::Pattern &p : pats) {
      const SeedingParams Q = params_of(p);
      for (auto &chain : m_chain) {
        SeedChain &C = *chain;
        auto &wc = C.win_c[{p.layers[0], p.layers[1], p.layers[2]}];
        wc.first = std::max(wc.first, (float)Q.phi_c), wc.second = std::max(wc.second, (float)Q.q_c);
        C.win_d[p.layers] = {(float)Q.phi_d,
                             (float)Q.b_phi_d,
                             (float)Q.q_d,
                             (float)Q.b_q_d,
                             Q.s_ref,
                             std::vector<SeedingParams::EtaWin>(Q.eta_win, Q.eta_win + Q.n_eta_win),
                             (float)Q.q_c};
      }
    }
    // the finders, and their fake cuts
    setup(*m_chain[0], *m_chain[1]);
    for (auto &f : m_finder) {
      SeedChainFinder &B = *f;
      B.fk_score = cfg.fk_score, B.fk_shape = cfg.fk_shape, B.fk_ot2 = cfg.fk_ot2;
      B.mrg_shape = cfg.mrg.tag > 0 && cfg.mrg.shape > 0;
      B.fk_score_fwd = cfg.fk_score_fwd, B.fk_cot_fwd = std::sinh(cfg.fk_eta_fwd);
      B.ot2_aphi = cfg.ot2_win[0], B.ot2_bphi = cfg.ot2_win[1], B.ot2_aq = cfg.ot2_win[2], B.ot2_bq = cfg.ot2_win[3];
      B.ot2_phimin = cfg.ot2_phimin;
      B.fk_ot1 = cfg.fk_ot1, B.fk_ot1_cot = cfg.fk_ot1_eta >= 10 ? 1e30f : std::sinh(cfg.fk_ot1_eta);
      B.fk_ot1_gate = cfg.fk_ot1_gate, B.fk_ot2_sig = cfg.fk_ot2_sig, B.fk_ot2_gate = cfg.fk_ot2_gate;
      for (const PixieConfig::ShapeWin &w : cfg.shape_win) {
        if (w.layer < 0 || w.layer > 3 || w.bin_width <= 0 || w.lo.empty() || w.lo.size() != w.hi.size())
          throw std::invalid_argument("QuadFinder::configure: bad shape_win for layer " + std::to_string(w.layer));
        SeedChainFinder::ShapeTab &T = B.shape_[w.layer];
        T.inv_bw = 1.0f / w.bin_width;
        T.lo = w.lo, T.hi = w.hi;
      }
    }
  }

  void QuadFinder::seed(const SeedHitSource &src, const BeamSpot &bs, std::vector<Quad> &out, SeedCounters &cnt) {
    out.clear();
    fill(src, bs);
    std::vector<std::pair<std::array<int, 4>, SeedQuad>> cq;
    std::vector<float> sc, fk;
    find(cq, cnt, &sc, &fk);
    // by pattern, in the configured order; a combination no pattern lists after
    // them, in the order first found in this event; within a pattern as found
    const int np = m_patterns.size();
    std::map<std::array<int, 4>, int> extra;
    std::vector<int> pi(cq.size());
    for (size_t i = 0; i < cq.size(); ++i) {
      auto it = m_pat_index.find(cq[i].first);
      if (it != m_pat_index.end())
        pi[i] = it->second;
      else
        pi[i] = np + extra.insert({cq[i].first, (int)extra.size()}).first->second;
    }
    std::vector<int> order(cq.size());
    for (size_t i = 0; i < cq.size(); ++i)
      order[i] = i;
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return pi[a] < pi[b]; });
    std::vector<std::array<int, 4>> ll(cq.size());
    std::vector<SeedQuad> qq(cq.size());
    std::vector<float> ss(cq.size());
    for (size_t i = 0; i < cq.size(); ++i)
      ll[i] = cq[order[i]].first, qq[i] = cq[order[i]].second, ss[i] = sc[order[i]];
    std::vector<char> keep(cq.size(), 1);
    std::vector<int> amb(cq.size(), 0);
    if (m_cfg.dedup > 0) {
      SeedCleanOptions co;
      co.dedup_mrg = m_cfg.mrg.tag > 0 ? m_cfg.mrg.dedup : 0;
      co.hpt_shared = m_cfg.dedup_hpt, co.hpt_pt = m_cfg.dedup_hpt_pt;
      clean(src, ll, qq, ss, m_cfg.dedup, keep, &amb, co);
    }
    for (size_t i = 0; i < cq.size(); ++i)
      if (keep[i])
        out.push_back({ll[i], qq[i], ss[i], fk[order[i]], amb[i]});
  }

  void QuadFinder::fill(const std::vector<HitVec> &layer_hits, const BeamSpot &bs) { m_hits.fill(layer_hits, bs); }

  void QuadFinder::fill(const SeedHitSource &src, const BeamSpot &bs) { m_hits.fill(src, bs); }

  void QuadFinder::find(std::vector<std::pair<std::array<int, 4>, SeedQuad>> &out,
                        SeedCounters &cnt,
                        std::vector<float> *scores,
                        std::vector<float> *fake_scores) {
    SeedChainFinder::run_both(*m_finder[0], *m_finder[1], m_hits.layer_map(), out, cnt, scores, fake_scores);
  }

  void QuadFinder::clean(const std::vector<HitVec> &layer_hits,
                         const std::vector<std::array<int, 4>> &layers,
                         const std::vector<SeedQuad> &quads,
                         const std::vector<float> &scores,
                         int min_shared,
                         std::vector<char> &keep,
                         std::vector<int> *n_dropped,
                         const SeedCleanOptions &opt) {
    clean(seed_hit_source(layer_hits), layers, quads, scores, min_shared, keep, n_dropped, opt);
  }

  void QuadFinder::clean(const SeedHitSource &src,
                         const std::vector<std::array<int, 4>> &layers,
                         const std::vector<SeedQuad> &quads,
                         const std::vector<float> &scores,
                         int min_shared,
                         std::vector<char> &keep,
                         std::vector<int> *n_dropped,
                         const SeedCleanOptions &opt) {
    const int nc = quads.size();
    const int dedup_mrg = opt.dedup_mrg;
    keep.assign(nc, 1);
    if (n_dropped)
      n_dropped->assign(nc, 0);
    // the order: tier first (a pattern with an outer-tracker layer after every pure-pixel one: its
    // windows are several times wider, so its scores are not comparable), then the score, packed in
    // one 32-bit key for the (stable) radix sort: the tier in the top 3 bits, then the score's float
    // bits without their 3 lowest (the score is >= 0, so its bits sort as the value; relative 1e-6)
    std::vector<unsigned int> &key = m_cl_key, &rank = m_cl_rank;
    seedmem::resize(key, nc);
    for (int i = 0; i < nc; ++i) {
      int t = 0;
      for (int l : layers[i])
        t += !SeedLayerEnvelopes::is_pix(l);
      const float sf = scores[i];
      unsigned int sb;
      __builtin_memcpy(&sb, &sf, 4);
      key[i] = (unsigned int)t << 29 | sb >> 3;
    }
    m_cl_sort.sort(key, rank);
    // each quad's hits as sorted global indices: the layer's offset + the hit's position within the layer.
    // Which quads are kept does not depend on the numbering, but which kept quad a dropped one is charged
    // to (n_dropped) does, through ties; so a layer given by index (SeedLayerHits::idx) is numbered by
    // position too, as if it had a HitVec of its own. m_cl_pos: the position of each external index.
    const int nl = src.size();
    std::vector<unsigned int> off(nl + 1, 0);
    for (int l = 0; l < nl; ++l)
      off[l + 1] = off[l] + src[l].n;
    std::vector<const unsigned int *> pos_of(nl, nullptr);
    {
      std::vector<std::pair<const HitVec *, size_t>> base;  // per shared HitVec: its start in m_cl_pos
      size_t total = 0;
      for (int l = 0; l < nl; ++l)
        if (src[l].idx) {
          bool found = false;
          for (const auto &b : base)
            found |= b.first == src[l].hits;
          if (!found)
            base.push_back({src[l].hits, total}), total += src[l].hits->size();
        }
      seedmem::resize(m_cl_pos, total);
      for (int l = 0; l < nl; ++l)
        if (src[l].idx) {
          size_t b0 = 0;
          for (const auto &b : base)
            if (b.first == src[l].hits)
              b0 = b.second;
          unsigned int *p = m_cl_pos.data() + b0;
          for (unsigned int k = 0; k < src[l].n; ++k)
            p[src[l].idx[k]] = k;
          pos_of[l] = p;
        }
    }
    std::vector<std::array<unsigned int, 4>> &gh = m_cl_gh;
    seedmem::resize(gh, nc);
    for (int i = 0; i < nc; ++i) {
      const auto &ll = layers[i];
      for (int k = 0; k < 4; ++k)
        gh[i][k] = off[ll[k]] + (pos_of[ll[k]] ? pos_of[ll[k]][quads[i][k]] : quads[i][k]);
      std::sort(gh[i].begin(), gh[i].end());
    }
    // dedup_mrg: per global hit, whether it counts as a merged-cluster candidate (the tags of the last fill())
    std::vector<unsigned char> &mrg = m_cl_mrg;
    if (dedup_mrg > 0) {
      seedmem::resize(mrg, off[nl]);
      for (int l = 0; l < nl; ++l) {
        const SeedLayerOfHits *L = m_hits.layer(l);
        const bool tagged = L && L->m_mrg_src.size() == src[l].n;
        for (unsigned int k = 0; k < src[l].n; ++k) {
          const unsigned char t = tagged ? L->m_mrg_src[k] : 0;
          mrg[off[l] + k] = dedup_mrg == 2 ? (t & 1) && (t & 6) : t != 0;
        }
      }
    }
    std::vector<CleanHL> &hl = m_cl_hl;
    if (hl.size() < off[nl])
      seedmem::resize(hl, off[nl]);
    std::vector<std::pair<int, int>> &link = m_cl_link;
    link.clear();
    // hpt_shared: per quad, whether its pT (the circle through hits 0, 2, 3 in the transverse plane,
    // R = |a| |b| |c| / (2 |a x b|)) is >= hpt_pt
    std::vector<unsigned char> &hpt = m_cl_hpt;
    if (opt.hpt_shared > 0) {
      seedmem::resize(hpt, nc);
      const float r_min = opt.hpt_pt / (Const::sol_over_100 * Config::Bfield);  // cm
      for (int i = 0; i < nc; ++i) {
        float x[3], y[3];
        for (int j = 0; j < 3; ++j) {
          const int k = j == 0 ? 0 : j + 1;
          const Hit &h = (*src[layers[i][k]].hits)[quads[i][k]];
          x[j] = h.x(), y[j] = h.y();
        }
        const float ax = x[1] - x[0], ay = y[1] - y[0], bx = x[2] - x[0], by = y[2] - y[0];
        const float cx = x[2] - x[1], cy = y[2] - y[1];
        const float cr = std::abs(ax * by - ay * bx);
        const float abc = std::sqrt((ax * ax + ay * ay) * (bx * bx + by * by) * (cx * cx + cy * cy));
        hpt[i] = abc >= 2 * r_min * cr;
      }
    }
    // a kept quad sharing >= N of the 4 hits holds at least one of any 5 - N of them: walk the
    // 5 - N shortest lists only, and count the shared hits of each quad found there directly; N is the
    // lower of the two thresholds with hpt_shared
    const int n_lo = opt.hpt_shared > 0 ? std::min(min_shared, opt.hpt_shared) : min_shared;
    const int nwalk = std::clamp(5 - n_lo, 1, 4);
    for (int ik = 0; ik < nc; ++ik) {
      // the order is by score, so every access below is random: prefetch the hit lists 8 quads ahead
      // and their hit indices 16 ahead (the loop is latency-bound, ~135 ns per quad without)
      if (ik + 16 < nc)
        __builtin_prefetch(&gh[rank[ik + 16]]);
      if (ik + 8 < nc)
        for (unsigned int gk : gh[rank[ik + 8]])
          __builtin_prefetch(&hl[gk]);
      const int i = rank[ik];
      const auto &g = gh[i];
      // which of the quad's hits are merged-cluster candidates (dedup_mrg)
      int mg[4] = {0, 0, 0, 0};
      if (dedup_mrg > 0)
        for (int a = 0; a < 4; ++a)
          mg[a] = mrg[g[a]];
      // the positions by list length: rank each (ties by position), no branches
      const int ln[4] = {hl[g[0]].len, hl[g[1]].len, hl[g[2]].len, hl[g[3]].len};
      int pos[4];
      for (int a = 0; a < 4; ++a) {
        int r = 0;
        for (int b = 0; b < 4; ++b)
          r += ln[b] < ln[a] || (ln[b] == ln[a] && b < a);
        pos[r] = a;
      }
      bool drop = false;
      for (int w = 0; w < nwalk && !drop; ++w)
        for (int e = hl[g[pos[w]]].head; e >= 0; e = link[e].second) {
          const auto &h = gh[link[e].first];
          // shared hits: all 16 pairs, no branches (the hits of one quad are distinct); the shared
          // merged-cluster candidates count as one in total (dedup_mrg; nm is 0 without it)
          int ns = 0, nm = 0;
          for (int a = 0; a < 4; ++a)
            for (int b = 0; b < 4; ++b) {
              const int eq = g[a] == h[b];
              ns += eq, nm += eq & mg[a];
            }
          ns -= nm > 1 ? nm - 1 : 0;
          const int thr = opt.hpt_shared > 0 && hpt[i] && hpt[link[e].first] ? opt.hpt_shared : min_shared;
          if (ns >= thr) {
            drop = true;
            if (n_dropped)
              ++(*n_dropped)[link[e].first];
            break;
          }
        }
      if (drop) {
        keep[i] = 0;
        continue;
      }
      for (int k = 0; k < 4; ++k) {
        CleanHL &h = hl[g[k]];
        link.push_back({i, h.head});
        h.head = link.size() - 1;
        ++h.len;
      }
    }
    // back to empty, for the next event
    for (const auto &e : link)
      for (unsigned int gk : gh[e.first])
        hl[gk] = CleanHL();
  }

}  // namespace mkfit::pixie
