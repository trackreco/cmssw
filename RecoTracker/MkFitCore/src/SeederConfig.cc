#include "RecoTracker/MkFitCore/interface/SeederConfig.h"

#include "nlohmann/json.hpp"

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <stdexcept>

// As IterationConfig.cc: to_json / from_json for both json and ordered_json, so that a saved file keeps the
// member order.
#define SEEDCONF_DEFINE_TYPE_NON_INTRUSIVE(Type, ...)                                           \
  inline void to_json(nlohmann::json &nlohmann_json_j, const Type &nlohmann_json_t) {           \
    NLOHMANN_JSON_EXPAND(NLOHMANN_JSON_PASTE(NLOHMANN_JSON_TO, __VA_ARGS__))                    \
  }                                                                                             \
  inline void from_json(const nlohmann::json &nlohmann_json_j, Type &nlohmann_json_t) {         \
    NLOHMANN_JSON_EXPAND(NLOHMANN_JSON_PASTE(NLOHMANN_JSON_FROM, __VA_ARGS__))                  \
  }                                                                                             \
  inline void to_json(nlohmann::ordered_json &nlohmann_json_j, const Type &nlohmann_json_t) {   \
    NLOHMANN_JSON_EXPAND(NLOHMANN_JSON_PASTE(NLOHMANN_JSON_TO, __VA_ARGS__))                    \
  }                                                                                             \
  inline void from_json(const nlohmann::ordered_json &nlohmann_json_j, Type &nlohmann_json_t) { \
    NLOHMANN_JSON_EXPAND(NLOHMANN_JSON_PASTE(NLOHMANN_JSON_FROM, __VA_ARGS__))                  \
  }

// The same for a type with more members than NLOHMANN_JSON_PASTE takes (63): the members as two parenthesised lists.
#define SEEDCONF_UNPAREN(...) __VA_ARGS__
#define SEEDCONF_PASTE_2(F, L1, L2)                                 \
  NLOHMANN_JSON_EXPAND(NLOHMANN_JSON_PASTE(F, SEEDCONF_UNPAREN L1)) \
  NLOHMANN_JSON_EXPAND(NLOHMANN_JSON_PASTE(F, SEEDCONF_UNPAREN L2))
#define SEEDCONF_DEFINE_TYPE_NON_INTRUSIVE_2(Type, L1, L2)                                      \
  inline void to_json(nlohmann::json &nlohmann_json_j, const Type &nlohmann_json_t) {           \
    SEEDCONF_PASTE_2(NLOHMANN_JSON_TO, L1, L2)                                                  \
  }                                                                                             \
  inline void from_json(const nlohmann::json &nlohmann_json_j, Type &nlohmann_json_t) {         \
    SEEDCONF_PASTE_2(NLOHMANN_JSON_FROM, L1, L2)                                                \
  }                                                                                             \
  inline void to_json(nlohmann::ordered_json &nlohmann_json_j, const Type &nlohmann_json_t) {   \
    SEEDCONF_PASTE_2(NLOHMANN_JSON_TO, L1, L2)                                                  \
  }                                                                                             \
  inline void from_json(const nlohmann::ordered_json &nlohmann_json_j, Type &nlohmann_json_t) { \
    SEEDCONF_PASTE_2(NLOHMANN_JSON_FROM, L1, L2)                                                \
  }

namespace mkfit::pixie {

  SEEDCONF_DEFINE_TYPE_NON_INTRUSIVE(SeederConfig::EtaWin, lo, hi, aphi, bphi, aq, bq)
  SEEDCONF_DEFINE_TYPE_NON_INTRUSIVE(SeederConfig::Pattern, layers, win, bwin, sref, eta_win)
  SEEDCONF_DEFINE_TYPE_NON_INTRUSIVE(SeederConfig::ShapeWin, layer, bin_width, lo, hi)
  SEEDCONF_DEFINE_TYPE_NON_INTRUSIVE(SeederConfig::Merged, tag, q_mpv, q, dsx, dsy, shape, dedup, share)
  SEEDCONF_DEFINE_TYPE_NON_INTRUSIVE(SeederConfig::Fit,
                                     mode,
                                     prior_sigma,
                                     prior_scale,
                                     pos_from_hit0,
                                     fake_sigma,
                                     beamline_state,
                                     bl_err_rescale,
                                     neg_chi2)
  SEEDCONF_DEFINE_TYPE_NON_INTRUSIVE_2(SeederConfig,
                                       (pt_min,
                                        d0_max,
                                        zv,
                                        marg_b,
                                        phi_c,
                                        q_c,
                                        phi_d,
                                        q_d,
                                        win_scale,
                                        patterns,
                                        max_holes,
                                        max_holes_ot,
                                        hole_always,
                                        any_combination,
                                        start_holes,
                                        lead_only,
                                        inner_ot_only,
                                        start_gap,
                                        crossing_margin,
                                        gap_map_margin,
                                        d_mode,
                                        fk_score,
                                        fk_score_fwd,
                                        fk_eta_fwd,
                                        fk_shape,
                                        shape_win,
                                        fk_ot2,
                                        ot2_win,
                                        ot2_phimin,
                                        fk_ot1,
                                        fk_ot1_eta,
                                        fk_ot1_gate,
                                        fk_ot2_sig,
                                        fk_ot2_gate),
                                       (dedup,
                                        dedup_hpt,
                                        dedup_hpt_pt,
                                        dup_sig,
                                        dup_shared,
                                        dup_dphi,
                                        dup_dz,
                                        dup_merge,
                                        dup_noshare_eta,
                                        dup_deta,
                                        dup_ns_sig,
                                        dup_ns_dphi,
                                        dup_ns_dz,
                                        dup_ns_merge,
                                        dup_inner,
                                        ext_ot,
                                        ext_sig,
                                        ext_eta,
                                        ext_nlay,
                                        ext_any,
                                        pix_fill,
                                        pix_fill_w,
                                        pix_fill_sig,
                                        pix_fill_sig_disc,
                                        pix_fill_ov,
                                        pix_fill_dedup,
                                        refit_out_pt,
                                        refit_out_chi2,
                                        refit_out_n,
                                        mrg,
                                        fit))

  void SeederConfig::load(const std::string &json_file) {
    std::ifstream ifs(json_file);
    if (!ifs)
      throw std::runtime_error("SeederConfig::load: cannot open '" + json_file + "'");
    // every member must be present: a file that misses one is a file written for another version. The members
    // added after the working point 2026-10-06-transwin are the exception: a file without them gets the default,
    // which is the behaviour before them.
    nlohmann::ordered_json j = nlohmann::ordered_json::parse(ifs);
    const nlohmann::ordered_json defaults = SeederConfig();
    for (const char *key :
         {"fk_ot1",       "fk_ot1_eta",        "fk_ot1_gate", "fk_ot2_sig",     "fk_ot2_gate",     "dup_sig",
          "dup_shared",   "dup_dphi",          "dup_dz",      "dup_merge",      "dup_noshare_eta", "dup_deta",
          "dup_ns_sig",   "dup_ns_dphi",       "dup_ns_dz",   "dup_ns_merge",   "dup_inner",       "ext_ot",
          "ext_sig",      "ext_eta",           "ext_nlay",    "ext_any",        "pix_fill",        "pix_fill_w",
          "pix_fill_sig", "pix_fill_sig_disc", "pix_fill_ov", "pix_fill_dedup", "refit_out_pt",    "refit_out_chi2",
          "refit_out_n",  "dedup_hpt",         "dedup_hpt_pt"})
      if (!j.contains(key))
        j[key] = defaults[key];
    if (!j.contains("mrg"))
      j["mrg"] = defaults["mrg"];
    for (const char *key : {"tag", "q_mpv", "q", "dsx", "dsy", "shape", "dedup", "share"})
      if (!j["mrg"].contains(key))
        j["mrg"][key] = defaults["mrg"][key];
    if (j.contains("fit"))
      for (const char *key : {"beamline_state", "bl_err_rescale", "neg_chi2"})
        if (!j["fit"].contains(key))
          j["fit"][key] = defaults["fit"][key];
    *this = j.get<SeederConfig>();
  }

  void SeederConfig::save(const std::string &json_file) const {
    std::ofstream ofs(json_file);
    if (!ofs)
      throw std::runtime_error("SeederConfig::save: cannot open '" + json_file + "'");
    ofs << dump() << "\n";
  }

  namespace {
    // Every number as the shortest decimal that reads back to the same float: the members are floats (but
    // win_scale, which a working point sets to round values), and nlohmann prints a float through double,
    // 0.9f as 0.8999999761581421.
    void shorten_floats(nlohmann::ordered_json &j) {
      if (j.is_number_float()) {
        const float f = j.get<double>();
        char b[32];
        for (int p = 1; p <= 9; ++p) {
          snprintf(b, sizeof(b), "%.*g", p, (double)f);
          if ((float)strtod(b, nullptr) == f) {
            j = strtod(b, nullptr);
            return;
          }
        }
      } else if (j.is_structured())
        for (auto &e : j)
          shorten_floats(e);
    }
  }  // namespace

  std::string SeederConfig::dump() const {
    nlohmann::ordered_json j = *this;
    shorten_floats(j);
    return j.dump(1);
  }

}  // namespace mkfit::pixie
