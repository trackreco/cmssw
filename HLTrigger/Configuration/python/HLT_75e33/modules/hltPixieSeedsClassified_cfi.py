import FWCore.ParameterSet.Config as cms

# The mkFit seeder's seeds that pass the seed classifier, for hltInputLST (phase2Pixie)
hltPixieSeedsClassified = cms.EDProducer("MkFitSeedClassifier",
    seeds = cms.InputTag("hltPixieSeeds"),
    mkFitSeeds = cms.InputTag("hltPixieSeeds"),
    beamlineSeeds = cms.InputTag("hltPixieSeeds", "beamline"),
    beamSpot = cms.InputTag("hltOnlineBeamSpot"),
    model = cms.string("RecoTracker/MkFit/data/mkfit-phase2-pixie-classifier.json"),
    threshold = cms.double(0.7446),
    saveFeatures = cms.bool(False),
    mightGet = cms.optional.untracked.vstring
)
