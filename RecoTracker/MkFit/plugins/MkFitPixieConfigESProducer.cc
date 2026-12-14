#include "FWCore/Framework/interface/ModuleFactory.h"
#include "FWCore/Framework/interface/ESProducer.h"
#include "FWCore/ParameterSet/interface/ConfigurationDescriptions.h"
#include "FWCore/ParameterSet/interface/FileInPath.h"
#include "FWCore/ParameterSet/interface/ParameterSet.h"
#include "FWCore/ParameterSet/interface/ParameterSetDescription.h"
#include "FWCore/Utilities/interface/Exception.h"

#include "RecoTracker/Record/interface/TrackerRecoGeometryRecord.h"

// mkFit includes
#include "RecoTracker/MkFitCore/interface/PixieConfig.h"

#include <exception>

// pixie's configuration (mkfit::pixie::PixieConfig) from a JSON file, as MkFitIterationConfigESProducer
// does for an iteration. The file is what `seedsurf --write-config` writes for a working point.
class MkFitPixieConfigESProducer : public edm::ESProducer {
public:
  MkFitPixieConfigESProducer(const edm::ParameterSet &iConfig);

  static void fillDescriptions(edm::ConfigurationDescriptions &descriptions);

  std::unique_ptr<mkfit::pixie::PixieConfig> produce(const TrackerRecoGeometryRecord &iRecord);

private:
  const std::string configFile_;
};

MkFitPixieConfigESProducer::MkFitPixieConfigESProducer(const edm::ParameterSet &iConfig)
    : configFile_{iConfig.getParameter<edm::FileInPath>("config").fullPath()} {
  setWhatProduced(this, iConfig.getParameter<std::string>("ComponentName"));
}

void MkFitPixieConfigESProducer::fillDescriptions(edm::ConfigurationDescriptions &descriptions) {
  edm::ParameterSetDescription desc;
  desc.add<std::string>("ComponentName", "")->setComment("Product label");
  desc.add<edm::FileInPath>("config", edm::FileInPath())
      ->setComment("Path to the JSON file with pixie's configuration (mkfit::pixie::PixieConfig)");
  descriptions.addWithDefaultLabel(desc);
}

std::unique_ptr<mkfit::pixie::PixieConfig> MkFitPixieConfigESProducer::produce(
    const TrackerRecoGeometryRecord &iRecord) {
  auto cfg = std::make_unique<mkfit::pixie::PixieConfig>();
  try {
    cfg->load(configFile_);
  } catch (const std::exception &e) {
    throw cms::Exception("Configuration")
        << "MkFitPixieConfigESProducer: cannot read pixie configuration " << configFile_ << ": " << e.what();
  }
  return cfg;
}

DEFINE_FWK_EVENTSETUP_MODULE(MkFitPixieConfigESProducer);
