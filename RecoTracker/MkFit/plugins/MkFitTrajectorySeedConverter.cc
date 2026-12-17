#include "FWCore/Framework/interface/global/EDProducer.h"

#include "FWCore/Framework/interface/Event.h"
#include "FWCore/Framework/interface/EventSetup.h"
#include "FWCore/Framework/interface/MakerMacros.h"
#include "FWCore/MessageLogger/interface/MessageLogger.h"
#include "FWCore/ParameterSet/interface/ConfigurationDescriptions.h"
#include "FWCore/ParameterSet/interface/ParameterSet.h"
#include "FWCore/ParameterSet/interface/ParameterSetDescription.h"
#include "FWCore/Utilities/interface/Exception.h"

#include "DataFormats/TrajectorySeed/interface/TrajectorySeedCollection.h"
#include "DataFormats/TrackingRecHit/interface/TrackingRecHit.h"
#include "MagneticField/Engine/interface/MagneticField.h"
#include "MagneticField/UniformEngine/interface/UniformMagneticField.h"
#include "MagneticField/Records/interface/IdealMagneticFieldRecord.h"
#include "TrackingTools/GeomPropagators/interface/AnalyticalPropagator.h"
#include "TrackingTools/GeomPropagators/interface/Propagator.h"
#include "TrackingTools/Records/interface/TrackingComponentsRecord.h"
#include "TrackingTools/TrajectoryParametrization/interface/CurvilinearTrajectoryError.h"
#include "TrackingTools/TrajectoryParametrization/interface/GlobalTrajectoryParameters.h"
#include "TrackingTools/TrajectoryState/interface/FreeTrajectoryState.h"
#include "TrackingTools/TrajectoryState/interface/TrajectoryStateTransform.h"

#include "RecoTracker/MkFit/interface/MkFitClusterIndexToHit.h"
#include "RecoTracker/MkFit/interface/MkFitGeometry.h"
#include "RecoTracker/MkFit/interface/MkFitSeedWrapper.h"
#include "RecoTracker/Record/interface/TrackerRecoGeometryRecord.h"

// mkFit includes
#include "RecoTracker/MkFitCore/interface/Pixie.h"
#include "RecoTracker/MkFitCore/interface/Track.h"
#include "RecoTracker/MkFitCore/interface/TrackerInfo.h"

#include <cmath>
#include <vector>

// mkFit seeds (from MkFitPixieProducer) as CMSSW TrajectorySeeds: the seed's hits as the cluster's
// TrackingRecHits, and its state at the last hit as the seed's starting state, along the momentum.
//
// It also puts out the mkFit seeds again, those that could be converted, labelled by their position, so that
// mkFit seed i and TrajectorySeed i are the same seed: MkFitProducer takes its seeds from here, and
// MkFitOutputConverter finds a candidate's TrajectorySeed by the label of its mkFit seed.
class MkFitTrajectorySeedConverter : public edm::global::EDProducer<> {
public:
  explicit MkFitTrajectorySeedConverter(edm::ParameterSet const& iConfig);

  static void fillDescriptions(edm::ConfigurationDescriptions& descriptions);

private:
  void produce(edm::StreamID, edm::Event& iEvent, const edm::EventSetup& iSetup) const override;

  const edm::EDGetTokenT<MkFitSeedWrapper> mkFitSeedsToken_;
  edm::EDGetTokenT<MkFitSeedWrapper> mkFitSeedsBeamlineToken_;
  const edm::EDGetTokenT<MkFitClusterIndexToHit> pixelClusterIndexToHitToken_;
  const edm::EDGetTokenT<MkFitClusterIndexToHit> stripClusterIndexToHitToken_;
  const edm::ESGetToken<MkFitGeometry, TrackerRecoGeometryRecord> mkFitGeomToken_;
  const edm::ESGetToken<MagneticField, IdealMagneticFieldRecord> mfToken_;
  const edm::ESGetToken<Propagator, TrackingComponentsRecord> propagatorAlongToken_;
  const edm::ESGetToken<Propagator, TrackingComponentsRecord> propagatorOppositeToken_;
  const edm::EDPutTokenT<TrajectorySeedCollection> seedPutToken_;
  const edm::EDPutTokenT<MkFitSeedWrapper> mkFitSeedPutToken_;
  edm::EDPutTokenT<TrajectorySeedCollection> beamlineSeedPutToken_;
};

MkFitTrajectorySeedConverter::MkFitTrajectorySeedConverter(edm::ParameterSet const& iConfig)
    : mkFitSeedsToken_{consumes(iConfig.getParameter<edm::InputTag>("mkFitSeeds"))},
      pixelClusterIndexToHitToken_{consumes(iConfig.getParameter<edm::InputTag>("mkFitPixelHits"))},
      stripClusterIndexToHitToken_{consumes(iConfig.getParameter<edm::InputTag>("mkFitStripHits"))},
      mkFitGeomToken_{esConsumes()},
      mfToken_{esConsumes()},
      propagatorAlongToken_{esConsumes(iConfig.getParameter<edm::ESInputTag>("propagatorAlong"))},
      propagatorOppositeToken_{esConsumes(iConfig.getParameter<edm::ESInputTag>("propagatorOpposite"))},
      seedPutToken_{produces<TrajectorySeedCollection>()},
      mkFitSeedPutToken_{produces<MkFitSeedWrapper>()} {
  const auto& beamline = iConfig.getParameter<edm::InputTag>("mkFitSeedsBeamline");
  if (!beamline.label().empty()) {
    mkFitSeedsBeamlineToken_ = consumes(beamline);
    beamlineSeedPutToken_ = produces<TrajectorySeedCollection>("beamline");
  }
}

void MkFitTrajectorySeedConverter::fillDescriptions(edm::ConfigurationDescriptions& descriptions) {
  edm::ParameterSetDescription desc;
  desc.add("mkFitSeeds", edm::InputTag{"mkFitPixieProducer"})->setComment("The mkFit seeds (MkFitSeedWrapper)");
  desc.add("mkFitPixelHits", edm::InputTag{"mkFitSiPixelHits"})
      ->setComment("The pixel hits' TrackingRecHits by cluster index (MkFitClusterIndexToHit)");
  desc.add("mkFitStripHits", edm::InputTag{"mkFitSiPhase2Hits"})
      ->setComment("The outer-tracker hits' TrackingRecHits by cluster index (MkFitClusterIndexToHit)");
  desc.add("mkFitSeedsBeamline", edm::InputTag{})
      ->setComment(
          "If set: the same mkFit seeds, in the same order, with the state for consumers at the beam line "
          "(MkFitPixieProducer 'beamline'); then also put out their TrajectorySeeds ('beamline'), one to one "
          "with the main ones. A seed whose state fails to convert in either is dropped from both. Their "
          "state is on the first hit's module (MkFitPixieProducer): it is carried onto the last hit's module "
          "in a uniform field equal to the field's z component where it crosses that module, the field in "
          "which a consumer takes it from there back to the beam line (TrackFromSeedProducer), so that the "
          "two steps close.");
  desc.add("propagatorAlong", edm::ESInputTag{"", "PropagatorWithMaterial"});
  desc.add("propagatorOpposite", edm::ESInputTag{"", "PropagatorWithMaterialOpposite"});
  descriptions.addWithDefaultLabel(desc);
}

void MkFitTrajectorySeedConverter::produce(edm::StreamID, edm::Event& iEvent, const edm::EventSetup& iSetup) const {
  const auto& mkFitSeeds = iEvent.get(mkFitSeedsToken_);
  const auto& pixelHits = iEvent.get(pixelClusterIndexToHitToken_).hits();
  const auto& stripHits = iEvent.get(stripClusterIndexToHitToken_).hits();
  const auto& trackerInfo = iSetup.getData(mkFitGeomToken_).trackerInfo();
  const auto& mf = iSetup.getData(mfToken_);
  const auto& propagatorAlong = iSetup.getData(propagatorAlongToken_);
  const auto& propagatorOpposite = iSetup.getData(propagatorOppositeToken_);

  const auto& seeds = mkFitSeeds.seeds();
  const auto& quality = mkFitSeeds.quality();
  const bool doBeamline = !mkFitSeedsBeamlineToken_.isUninitialized();
  const mkfit::TrackVec* beamlineSeeds = doBeamline ? &iEvent.get(mkFitSeedsBeamlineToken_).seeds() : nullptr;
  if (doBeamline && beamlineSeeds->size() != seeds.size())
    throw cms::Exception("LogicError") << "MkFitTrajectorySeedConverter: " << beamlineSeeds->size()
                                       << " beam-line seeds for " << seeds.size() << " seeds";
  TrajectorySeedCollection outBeamline;
  // a seed's state as a FreeTrajectoryState in the given field; invalid errors if not positive definite
  auto freeState = [&](const mkfit::Track& seed, const MagneticField* field) {
    auto state = seed.state();
    state.convertFromCCSToGlbCurvilinear();
    const auto& par = state.parameters;
    AlgebraicSymMatrix55 cov;
    for (int i = 0; i < 5; ++i)
      for (int j = i; j < 5; ++j)
        cov[i][j] = state.errors.At(i, j);
    return FreeTrajectoryState(
        GlobalTrajectoryParameters(
            GlobalPoint(par[0], par[1], par[2]), GlobalVector(par[3], par[4], par[5]), state.charge, field),
        CurvilinearTrajectoryError(cov));
  };
  // a seed's state, onto its last hit's module surface; invalid if it cannot be converted
  auto toSurface = [&](const mkfit::Track& seed, const GeomDet* lastDet) {
    const auto fts = freeState(seed, &mf);
    if (!fts.curvilinearError().posDef())
      return TrajectoryStateOnSurface();
    auto tsos = propagatorAlong.propagate(fts, lastDet->surface());
    if (!tsos.isValid())
      tsos = propagatorOpposite.propagate(fts, lastDet->surface());
    return tsos;
  };
  // the distance of a seed's state from a module's plane, in cm
  auto offPlane = [](const mkfit::Track& seed, const GeomDet* det) {
    const auto& par = seed.state().parameters;
    return std::abs(det->surface().toLocal(GlobalPoint(par[0], par[1], par[2])).z());
  };
  constexpr float kOnPlane = 0.01f;
  // a beam-line seed's state, from its first hit's module onto its last hit's: first in the field map, for the
  // point where it crosses that module, then in a uniform field equal to the field's z component there, which is
  // the field TrackFromSeedProducer's step from there to the beam line takes; so the two steps close
  auto toSurfaceFromFirst = [&](const mkfit::Track& seed, const GeomDet* lastDet) {
    const auto probe = toSurface(seed, lastDet);
    if (!probe.isValid())
      return probe;
    const UniformMagneticField uniform(mf.inTesla(probe.globalPosition()).z());
    const AnalyticalPropagator along(&uniform, alongMomentum), opposite(&uniform, oppositeToMomentum);
    const auto fts = freeState(seed, &uniform);
    auto tsos = along.propagate(fts, lastDet->surface());
    if (!tsos.isValid())
      tsos = opposite.propagate(fts, lastDet->surface());
    if (!tsos.isValid())
      return tsos;
    // the local parameters and errors, evaluated while the uniform field exists, on the field map
    return TrajectoryStateOnSurface(tsos.localParameters(), tsos.localError(), lastDet->surface(), &mf);
  };
  TrajectorySeedCollection out;
  out.reserve(seeds.size());
  mkfit::TrackVec outMkFit;
  outMkFit.reserve(seeds.size());
  std::vector<mkfit::pixie::SeedQuality> outQuality;
  outQuality.reserve(quality.size());
  int nFailed = 0;
  int nBeamlineNotFirst = 0;

  for (unsigned int is = 0; is < seeds.size(); ++is) {
    const mkfit::Track& seed = seeds[is];

    // the hits, inside out
    edm::OwnVector<TrackingRecHit> recHits;
    for (int i = 0; i < seed.nTotalHits(); ++i) {
      const auto& hot = seed.getHitOnTrack(i);
      if (hot.index < 0 || hot.layer < 0 || hot.layer >= trackerInfo.n_layers())
        throw cms::Exception("LogicError") << "MkFitTrajectorySeedConverter: seed " << is << " has hit " << i
                                           << " with layer " << hot.layer << " index " << hot.index;
      const auto& hits = trackerInfo[hot.layer].is_pixel() ? pixelHits : stripHits;
      if (hot.index >= (int)hits.size() || hits[hot.index] == nullptr)
        throw cms::Exception("LogicError") << "MkFitTrajectorySeedConverter: seed " << is << " hit " << i
                                           << " has no TrackingRecHit at cluster index " << hot.index;
      recHits.push_back(hits[hot.index]->clone());
    }
    const GeomDet* lastDet = recHits.back().det();
    if (lastDet == nullptr)
      throw cms::Exception("LogicError") << "MkFitTrajectorySeedConverter: the last hit of seed " << is
                                         << " has no GeomDet";

    // the state, at the last hit: mkFit's state (CCS parameters, curvilinear errors) to a FreeTrajectoryState, as
    // MkFitOutputConverter converts a candidate, then onto the last hit's module surface
    const auto tsos = toSurface(seed, lastDet);
    // the beam-line state is on the first hit's module plane; a seed whose inward fit failed kept its forward state,
    // on the last hit's
    TrajectoryStateOnSurface tsosBeamline;
    if (doBeamline) {
      const mkfit::Track& bl = (*beamlineSeeds)[is];
      const bool fromFirst = offPlane(bl, recHits.front().det()) < kOnPlane && !(offPlane(bl, lastDet) < kOnPlane);
      tsosBeamline = fromFirst ? toSurfaceFromFirst(bl, lastDet) : toSurface(bl, lastDet);
      nBeamlineNotFirst += !fromFirst;
    }
    if (!tsos.isValid() || (doBeamline && !tsosBeamline.isValid())) {
      ++nFailed;
      continue;
    }

    if (doBeamline)
      outBeamline.emplace_back(
          trajectoryStateTransform::persistentState(tsosBeamline, lastDet->geographicalId().rawId()),
          edm::OwnVector<TrackingRecHit>(recHits),
          alongMomentum);
    out.emplace_back(trajectoryStateTransform::persistentState(tsos, lastDet->geographicalId().rawId()),
                     std::move(recHits),
                     alongMomentum);
    outMkFit.push_back(seed);
    outMkFit.back().setLabel(outMkFit.size() - 1);
    if (!quality.empty())
      outQuality.push_back(quality.at(seed.label()));
  }
  if (nFailed > 0)
    edm::LogInfo("MkFitTrajectorySeedConverter")
        << nFailed << " of " << seeds.size() << " seeds failed the state conversion and were dropped";
  if (nBeamlineNotFirst > 0)
    edm::LogInfo("MkFitTrajectorySeedConverter")
        << nBeamlineNotFirst << " of " << seeds.size()
        << " beam-line states were not on their first hit's module plane (a failed inward fit) and were converted "
           "from where they were";

  iEvent.emplace(seedPutToken_, std::move(out));
  if (doBeamline)
    iEvent.emplace(beamlineSeedPutToken_, std::move(outBeamline));
  iEvent.emplace(mkFitSeedPutToken_, std::move(outMkFit), std::move(outQuality));
}

DEFINE_FWK_MODULE(MkFitTrajectorySeedConverter);
