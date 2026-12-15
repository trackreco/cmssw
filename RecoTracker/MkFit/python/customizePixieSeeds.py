import FWCore.ParameterSet.Config as cms

def customizePixieSeeds(process, config = 'RecoTracker/MkFit/data/mkfit-phase2-pixie.json', label = 'mkFitPixieSeeds'):
    """pixie's seeds as TrajectorySeeds, beside the standard tracking and used by nothing in it.

    For phase 2 with mkFit in initialStep (the default), whose mkFit hit converters (mkFitSiPixelHits,
    mkFitSiPhase2Hits) pixie reads. MkFitPixieProducer makes mkFit seeds from all pixel and outer-tracker
    hits (no masking by any iteration); MkFitTrajectorySeedConverter, under the given label, turns them into a
    TrajectorySeedCollection (the seed's hits, its state at the last hit) and also puts out the converted mkFit
    seeds with their seed quality (MkFitSeedWrapper). The modules are added to InitialStepTask and run only when
    something consumes the label, e.g. process.lstInputProducer.pixelSeeds = ['mkFitPixieSeeds'].

    A seed starts from 4 hits: pixel hits, and an OT1-P (outer-tracker layer 1, PS module P sensor) hit where a
    pixel layer is missing; the outward extension and the pixel fill of the configuration add hits.

    config: pixie's configuration (mkfit::pixie::PixieConfig JSON); the default is the HLT working point."""
    from RecoTracker.MkFit.mkFitPixieConfigESProducer_cfi import mkFitPixieConfigESProducer as _config
    from RecoTracker.MkFit.mkFitPixieProducer_cfi import mkFitPixieProducer as _pixie
    from RecoTracker.MkFit.mkFitTrajectorySeedConverter_cfi import mkFitTrajectorySeedConverter as _converter

    for m in ('mkFitSiPixelHits', 'mkFitSiPhase2Hits', 'InitialStepTask'):
        if not hasattr(process, m):
            raise RuntimeError('customizePixieSeeds: the process has no ' + m +
                               '; it needs phase 2 with mkFit in initialStep')

    process.mkFitPixieConfig = _config.clone(
        ComponentName = 'mkFitPixieConfig',
        config = config,
    )
    setattr(process, label + 'MkFit', _pixie.clone(
        config = ('', 'mkFitPixieConfig'),
    ))
    setattr(process, label, _converter.clone(
        mkFitSeeds = label + 'MkFit',
    ))
    process.InitialStepTask.add(getattr(process, label + 'MkFit'), getattr(process, label))
    return process
