#ifndef RecoTracker_MkFitCore_interface_MkSeeder_h
#define RecoTracker_MkFitCore_interface_MkSeeder_h

// MkSeeder: the mkFit seeder's driver, as MkBuilder is the track finding's.
// Per event it fills the seeder's layers (fill), runs the feed-forward chain on
// both z sides (find) and removes quads that share hits with a better one
// (clean).
//
// Two ways to set it up. configure() builds everything from a SeederConfig (the
// two SeedChains, the layers, the envelopes, the gap map, the finders' fake cuts)
// and seed() then runs a whole event: this is the path CMSSW takes. Or the caller
// sets up the two passes itself and hands them to setup(), the finders' fake cuts
// through finder() and the layers through hits(), and calls fill(), find() and
// clean() (the standalone research driver).

#include "RecoTracker/MkFitCore/interface/SeedStructures.h"
#include "RecoTracker/MkFitCore/interface/SeederConfig.h"
#include "RecoTracker/MkFitCore/interface/Track.h"
#include "RecoTracker/MkFitCore/interface/radix_sort.h"

#include <array>
#include <map>
#include <memory>
#include <utility>
#include <vector>

namespace mkfit::pixie {

  struct SeedChain;
  class SeedChainFinder;
  class SeedLayerEnvelopes;
  class SensorGapMap;

  // Per-seed quality from the seeder, indexed by seed label: the seeder labels its seeds by quad index, and a found
  // track carries its seed's label. The defaults mean "unknown".
  struct SeedQuality {
    float clean_score = -1;  // the seeder's cleaning score
    float fake_score = -1;   // the seeder's fake score
    int n_amb = 0;           // quads the seeder dropped for sharing >= 3 hits with this one
  };

  // One quad kept by MkSeeder::seed(): its layers and hit indices (into the HitVec each layer's hits come
  // from), the cleaning score, the fake score, and the quads the cleaning dropped for sharing hits with it.
  struct SeederQuad {
    std::array<int, 4> layers;
    SeedQuad hits;
    float score, fake_score;
    int n_amb;
  };

  // The seed fit's failures, per call of seeder_make_seeds()
  struct SeedFitCounters {
    int n_bad_helix = 0;  // no helix through the quad
    int n_fail = 0;       // a failed propagation or update, a non-finite or negative variance, or, with
                          // SeederConfig::Fit::neg_chi2, a negative chi2 increment
    int n_neg_chi2 = 0;   // the fits with a negative chi2 increment at any hit, failed or not
    int n_neg_pos = 0;    // position variances in [-1e-6, 0] cm^2 at the last hit: float rounding, kept
  };

  // The seeds of the quads (SeederConfig::Fit): per quad a Track with the fitted state at its last hit, its
  // four hits, the quad's index as the label and track_algo as the algorithm. A quad without a helix or
  // with a failed fit gets no seed, so the labels can have gaps. quality, if given: per quad, i.e. by
  // label, the SeedQuality (above). The hits are looked up in src as the seeder took them.
  void seeder_make_seeds(const SeederConfig::Fit &fit,
                         const std::vector<SeederQuad> &quads,
                         const SeedHitSource &src,
                         const TrackerInfo &ti,
                         int track_algo,
                         TrackVec &out,
                         std::vector<SeedQuality> *quality = nullptr,
                         SeedFitCounters *counters = nullptr);

  // The duplicate cleaning of the seeds of seeder_make_seeds() (SeederConfig::dup_sig): removes from seeds, in
  // place and keeping the order, each seed whose helix is compatible with a better kept seed sharing >= dup_shared
  // hits with it. quality: per quad, i.e. by the seeds' labels. Returns the number of seeds removed; none when
  // dup_sig <= 0.
  // dup_noshare_eta: forward seeds are also compared with kept seeds that share no hit with them.
  // dup_merge: the hits of the removed seeds go into the kept seed they were compatible with (dup_merge 1: not a
  // second hit on a module it has a hit on; 2: not a second hit on a layer; at most Track::Status::kMaxSeedHits
  // hits), ordered by distance
  // from the origin, and the kept seed is
  // refitted with them (seeder_refit_seeds); a failed refit leaves it as it was.
  // dup_inner: the helices come from the seeds' inward fits, at their first hits.
  // mrg.share (with eoh, the seeder's binned layers of this event, MkSeeder::hits(), for the merged-cluster tags): a
  // hit with tag bit 0 and bit 1 or 2 is not a shared hit.
  int seeder_clean_duplicates(const SeederConfig &cfg,
                              const SeedHitSource &src,
                              const TrackerInfo &ti,
                              TrackVec &seeds,
                              const std::vector<SeedQuality> &quality,
                              int *n_merged = nullptr,
                              const SeedEventOfHits *eoh = nullptr);

  // The outward extension of barrel seeds into OT1-P, OT2-P and OT3-P (SeederConfig::ext_ot): adds the hits in
  // place and refits the extended seeds. Returns the number of seeds extended; n_hits_added, if given, the hits.
  int seeder_extend_seeds(const SeederConfig &cfg,
                          const SeedHitSource &src,
                          const TrackerInfo &ti,
                          TrackVec &seeds,
                          int *n_hits_added = nullptr);

  // The pixel fill of the seeds (SeederConfig::pix_fill), after seeder_extend_seeds(): adds pixel hits along each
  // seed's circle in place, fetched from eoh (the seeder's binned layers of this event, MkSeeder::hits()), and
  // refits the seeds that gained hits. Returns the number of seeds filled; n_hits_added, if given, the hits.
  int seeder_fill_pixels(const SeederConfig &cfg,
                         const SeedHitSource &src,
                         const TrackerInfo &ti,
                         const SeedEventOfHits &eoh,
                         TrackVec &seeds,
                         int *n_hits_added = nullptr);

  // The outlier removal (SeederConfig::refit_out_pt), after seeder_fill_pixels(): drops from each selected seed the hit
  // whose removal lowers its chi2 most, by more than refit_out_chi2, and refits it, at most refit_out_n times. Returns
  // the number of hits dropped; n_selected, if given, the seeds tested.
  int seeder_drop_outliers(const SeederConfig &cfg,
                           const SeedHitSource &src,
                           const TrackerInfo &ti,
                           TrackVec &seeds,
                           int *n_selected = nullptr);

  // The state of each seed for a consumer that takes it to the beam line (SeederConfig::Fit::beamline_state, a test
  // for the phase-2 HLT): the inward fit over the seed's hits, from its state at the last hit with the covariance
  // times fit.bl_err_rescale, and its state at the first hit propagated without material onto the last hit's module
  // plane. With at_first_hit the state stays on the first hit's module plane, for a consumer that carries it out in
  // the field of its way back (MkFitTrajectorySeedConverter). A seed whose fit or propagation fails keeps its state.
  // Does nothing when fit.beamline_state is 0.
  void seeder_beamline_states(const SeederConfig::Fit &fit,
                              const SeedHitSource &src,
                              const TrackerInfo &ti,
                              TrackVec &seeds,
                              SeedFitCounters *counters = nullptr,
                              bool at_first_hit = false);

  // The fit of seeds[which[i]] with the hits hits[i] (in fit order), as seeder_make_seeds() fits a quad. A seed
  // whose fit fails is left as it was.
  void seeder_refit_seeds(const SeederConfig::Fit &fit,
                          const SeedHitSource &src,
                          const TrackerInfo &ti,
                          TrackVec &seeds,
                          const std::vector<int> &which,
                          const std::vector<std::vector<HitOnTrack>> &hits,
                          SeedFitCounters *counters = nullptr);

  // The options of MkSeeder::clean() beyond min_shared. dedup_mrg (SeederConfig::Merged::dedup): the shared hits
  // that are tagged as merged-cluster candidates count as one shared hit in total, with the tags of the last fill(),
  // which must have taken the same hits; 0: off. hpt_shared > 0 (SeederConfig::dedup_hpt): two quads whose pTs, from
  // the circle through their first, third and fourth hit, are both >= hpt_pt (GeV) need hpt_shared shared hits.
  struct SeedCleanOptions {
    int dedup_mrg = 0;
    int hpt_shared = 0;
    float hpt_pt = 10;
  };

  class MkSeeder {
  public:
    MkSeeder();
    ~MkSeeder();

    // the two passes: plus for the +z side, minus for the -z side
    void setup(SeedChain &plus, SeedChain &minus);

    // Builds the seeder from cfg, as seedsurf builds it from its options: the patterns (+z disc ones also
    // mirrored to -z), the layers they and the chain use, the envelopes, the two chains with the patterns'
    // window tables, the gap map, and the finders' fake cuts. ti must outlive the seeder.
    void configure(const SeederConfig &cfg, const TrackerInfo &ti);
    const SeederConfig &config() const { return m_cfg; }

    // A whole event, after configure(): fill, find, the quads ordered by pattern (the configured order, each
    // pattern followed by its mirror; within a pattern as found), the cleaning with cfg.dedup, and the kept
    // quads in that order.
    void seed(const SeedHitSource &src, const BeamSpot &bs, std::vector<SeederQuad> &out, SeedCounters &cnt);

    SeedEventOfHits &hits() { return m_hits; }
    const SeedEventOfHits &hits() const { return m_hits; }
    // side 0: +z, 1: -z
    SeedChainFinder &finder(int side) { return *m_finder[side]; }

    // layer_hits: the event's HitVecs, indexed by mkFit layer id; bs: the event's beam spot, the origin
    // of the seeder's transverse coordinates
    void fill(const std::vector<HitVec> &layer_hits, const BeamSpot &bs);
    // the same with each layer's hits by index into an external HitVec (SeedLayerHits; CMSSW)
    void fill(const SeedHitSource &src, const BeamSpot &bs);

    // out: (layer ids, original hit indices) per quad, +z side first; scores, if given: the cleaning
    // score of each quad, parallel to out; fake_scores, if given: the fake score (the sum the fake cut
    // is applied to), parallel to out
    void find(std::vector<std::pair<std::array<int, 4>, SeedQuad>> &out,
              SeedCounters &cnt,
              std::vector<float> *scores = nullptr,
              std::vector<float> *fake_scores = nullptr);

    // Over all quads, keep a quad only if it shares fewer than min_shared hits with every better kept
    // quad; better = fewer outer-tracker layers, then the smaller score. The quads are given in the
    // caller's order, which breaks ties: layers[i], quads[i] and scores[i] describe quad i, and
    // keep[i] is set to 0 for a dropped one, 1 otherwise. n_dropped, if given: per quad, how many
    // quads were dropped for sharing hits with it (each dropped quad is charged to the first kept
    // quad found sharing enough hits). opt: SeedCleanOptions.
    void clean(const std::vector<HitVec> &layer_hits,
               const std::vector<std::array<int, 4>> &layers,
               const std::vector<SeedQuad> &quads,
               const std::vector<float> &scores,
               int min_shared,
               std::vector<char> &keep,
               std::vector<int> *n_dropped = nullptr,
               const SeedCleanOptions &opt = {});
    // the same with the hits as fill() took them
    void clean(const SeedHitSource &src,
               const std::vector<std::array<int, 4>> &layers,
               const std::vector<SeedQuad> &quads,
               const std::vector<float> &scores,
               int min_shared,
               std::vector<char> &keep,
               std::vector<int> *n_dropped = nullptr,
               const SeedCleanOptions &opt = {});

  private:
    SeedEventOfHits m_hits;
    std::unique_ptr<SeedChainFinder> m_finder[2];

    // configure()'s own configuration objects
    SeederConfig m_cfg;
    std::unique_ptr<SeedLayerEnvelopes> m_env;
    std::unique_ptr<SensorGapMap> m_gap;
    std::unique_ptr<SeedChain> m_chain[2];
    std::vector<std::array<int, 4>> m_patterns;     // as used: each configured one, then its mirror
    std::map<std::array<int, 4>, int> m_pat_index;  // layers -> position in m_patterns

    // the cleaning's buffers, kept across events: allocated afresh, their first touch cost as much as
    // the cleaning itself. m_cl_hl: per global hit (layer offset + hit), the list of kept quads using it
    // and its length; all entries are back at {-1, 0} between events.
    struct CleanHL {
      int head = -1, len = 0;
    };
    std::vector<CleanHL> m_cl_hl;
    std::vector<std::pair<int, int>> m_cl_link;  // (kept quad, next entry)
    std::vector<unsigned int> m_cl_key, m_cl_rank;
    radix_sort<unsigned int, unsigned int> m_cl_sort;
    std::vector<std::array<unsigned int, 4>> m_cl_gh;
    std::vector<unsigned int> m_cl_pos;   // the position within its layer of each external hit index (indexed input)
    std::vector<unsigned char> m_cl_mrg;  // per global hit: 1 if it counts as a merged-cluster candidate (dedup_mrg)
    std::vector<unsigned char> m_cl_hpt;  // per quad: 1 if its pT is >= hpt_pt (hpt_shared)
  };

}  // namespace mkfit::pixie

#endif
