#ifndef RecoTracker_MkFit_MkFitSeedWrapper_h
#define RecoTracker_MkFit_MkFitSeedWrapper_h

#include <memory>
#include <vector>

namespace mkfit {
  class Track;
  using TrackVec = std::vector<Track>;
  namespace pixie {
    struct SeedQuality;
  }
}  // namespace mkfit

class MkFitSeedWrapper {
public:
  MkFitSeedWrapper();
  MkFitSeedWrapper(mkfit::TrackVec seeds);
  // With pixie's quality field, by seed label (mkfit::pixie::SeedQuality, Pixie.h)
  MkFitSeedWrapper(mkfit::TrackVec seeds, std::vector<mkfit::pixie::SeedQuality> quality);
  ~MkFitSeedWrapper();

  MkFitSeedWrapper(MkFitSeedWrapper const&) = delete;
  MkFitSeedWrapper& operator=(MkFitSeedWrapper const&) = delete;
  MkFitSeedWrapper(MkFitSeedWrapper&&);
  MkFitSeedWrapper& operator=(MkFitSeedWrapper&&);

  mkfit::TrackVec const& seeds() const { return *seeds_; }
  // empty unless the seeds come from pixie
  std::vector<mkfit::pixie::SeedQuality> const& quality() const;

private:
  std::unique_ptr<mkfit::TrackVec> seeds_;  // for pimpl pattern
  std::unique_ptr<std::vector<mkfit::pixie::SeedQuality>> quality_;
};

#endif
