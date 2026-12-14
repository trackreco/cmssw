import FWCore.ParameterSet.Config as cms

def _addMkFitPixieConfig(process):
    process.hltPixieConfig = cms.ESProducer("MkFitPixieConfigESProducer",
        ComponentName = cms.string('hltPixieConfig'),
        appendToDataLabel = cms.string(''),
        config = cms.FileInPath('RecoTracker/MkFit/data/mkfit-phase2-pixie.json')
    )

from Configuration.ProcessModifiers.phase2Pixie_cff import phase2Pixie
modifyHLTForMkFitPixieConfig_ = phase2Pixie.makeProcessModifier(_addMkFitPixieConfig)
