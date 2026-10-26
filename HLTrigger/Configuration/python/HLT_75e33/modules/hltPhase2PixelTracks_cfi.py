import FWCore.ParameterSet.Config as cms

hltPhase2PixelTracks = cms.EDProducer("PixelTrackProducerFromSoAAlpaka",
    beamSpot = cms.InputTag("hltOnlineBeamSpot"),
    minNumberOfHits = cms.int32(0),
    minQuality = cms.string('tight'),
    pixelRecHitLegacySrc = cms.InputTag("hltSiPixelRecHits"),
    trackSrc = cms.InputTag("hltPhase2PixelTrackTorchHighPuritySelector"),
    outerTrackerRecHitSrc = cms.InputTag("hltSiPhase2RecHits"),
    outerTrackerRecHitSoAConverterSrc = cms.InputTag("hltPhase2OtRecHitsSoA"),
    useOTExtension = cms.bool(True),
    requireQuadsFromConsecutiveLayers = cms.bool(False)
)

from Configuration.ProcessModifiers.hltPhase2LegacyTracking_cff import hltPhase2LegacyTracking
_hltPhase2PixelTracksLegacy = cms.EDProducer("PixelTrackProducer",
    Cleaner = cms.string('hltPixelTracksCleanerBySharedHits'),
    Filter = cms.InputTag("hltPhase2PixelTrackFilterByKinematics"),
    Fitter = cms.InputTag("hltPhase2PixelFitterByHelixProjections"),
    SeedingHitSets = cms.InputTag("hltPhase2PixelTracksHitSeeds"),
    mightGet = cms.optional.untracked.vstring,
    passLabel = cms.string('hltPhase2PixelTracks')
)
hltPhase2LegacyTracking.toReplaceWith(hltPhase2PixelTracks, _hltPhase2PixelTracksLegacy)

from Configuration.ProcessModifiers.phase2CAVectorHits_cff import phase2CAVectorHits
from Configuration.ProcessModifiers.ngtScouting_cff import ngtScouting
from .hltPhase2PixelTracksWithVectorHits_cfi import hltPhase2PixelTracksWithVectorHits as _hltPhase2PixelTracksWithVectorHits
(phase2CAVectorHits | ngtScouting).toReplaceWith(hltPhase2PixelTracks, _hltPhase2PixelTracksWithVectorHits)
# phase2MkSeeder: the "pixel tracks" are the mkFit seeder's seeds that pass the seed classifier, as tracks; the pixel
# vertices and the MTV hltPhase2Pixel folder use them, and the pixel CA does not run. They are the 'beamline' copies,
# whose state comes from the inward fit, so that taken back to the beam line it is the fit of all the seed's hits
_hltPhase2PixelTracksMkSeeder = cms.EDProducer("TrackFromSeedProducer",
    src = cms.InputTag("hltMkFitSeederSeedsClassified", "beamline"),
    beamSpot = cms.InputTag("hltOnlineBeamSpot"),
    TTRHBuilder = cms.string("hltESPTTRHBuilderWithoutRefit")
)
from Configuration.ProcessModifiers.phase2MkSeeder_cff import phase2MkSeeder
phase2MkSeeder.toReplaceWith(hltPhase2PixelTracks, _hltPhase2PixelTracksMkSeeder)
