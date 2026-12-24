// Bremsstrahlung photons from single electrons in water, scored where they are created.
// Usage: brem KEV ELECTRONS OUT
// Writes OUT.E.bin (photons per keV) and OUT.R.bin (10 keV by 0.1 mm), per electron.
#include "G4Electron.hh"
#include "G4EmStandardPhysics_option4.hh"
#include "G4Gamma.hh"
#include "G4LogicalVolume.hh"
#include "G4NistManager.hh"
#include "G4Orb.hh"
#include "G4PVPlacement.hh"
#include "G4ParticleGun.hh"
#include "G4ProductionCutsTable.hh"
#include "G4RandomDirection.hh"
#include "G4RunManager.hh"
#include "G4SystemOfUnits.hh"
#include "G4Track.hh"
#include "G4UImanager.hh"
#include "G4UserStackingAction.hh"
#include "G4VModularPhysicsList.hh"
#include "G4VUserDetectorConstruction.hh"
#include "G4VUserPrimaryGeneratorAction.hh"
#include <fstream>
#include <string>
#include <vector>

static std::vector<double> energies(2400), distances(240 * 400);

struct Water : G4VUserDetectorConstruction {
  G4VPhysicalVolume* Construct() override {
    auto water = G4NistManager::Instance()->FindOrBuildMaterial("G4_WATER");
    auto volume = new G4LogicalVolume(new G4Orb("world", 2 * m), water, "world");
    return new G4PVPlacement(nullptr, {}, volume, "world", nullptr, false, 0);
  }
};

struct Electrons : G4VUserPrimaryGeneratorAction {
  G4ParticleGun gun{G4Electron::Definition()};
  explicit Electrons(double energy) { gun.SetParticleEnergy(energy); }
  void GeneratePrimaries(G4Event* event) override {
    gun.SetParticleMomentumDirection(G4RandomDirection());
    gun.GeneratePrimaryVertex(event);
  }
};

struct Photons : G4UserStackingAction {
  double weight;
  explicit Photons(double electrons) : weight(1 / electrons) {}
  G4ClassificationOfNewTrack ClassifyNewTrack(const G4Track* track) override {
    if (track->GetDefinition() != G4Gamma::Definition()) return fUrgent;
    double kev = track->GetKineticEnergy() / keV;
    int shell = std::min(399, int(track->GetPosition().mag() / (0.1 * mm)));
    energies.at(int(kev)) += track->GetWeight() * weight;
    distances[int(kev / 10) * 400 + shell] += track->GetWeight() * weight;
    return fKill;
  }
};

static void write(const std::string& path, const std::vector<double>& values) {
  std::ofstream(path, std::ios::binary).write((const char*)values.data(), values.size() * 8);
}

int main(int, char** argv) {
  const double kev = std::stod(argv[1]);
  const int electrons = std::stoi(argv[2]);
  G4RunManager run;
  run.SetUserInitialization(new Water);
  auto physics = new G4VModularPhysicsList;
  physics->RegisterPhysics(new G4EmStandardPhysics_option4(0));
  physics->SetDefaultCutValue(10 * um);
  run.SetUserInitialization(physics);
  G4ProductionCutsTable::GetProductionCutsTable()->SetEnergyRange(250 * eV, 100 * GeV);
  run.SetUserAction(new Electrons(kev * keV));
  run.SetUserAction(new Photons(electrons));
  // Sample 50 weighted photons for each emission.
  G4UImanager::GetUIpointer()->ApplyCommand("/process/em/setSecBiasing eBrem world 50 100 GeV");
  run.Initialize();
  run.BeamOn(electrons);
  write(std::string(argv[3]) + ".E.bin", energies);
  write(std::string(argv[3]) + ".R.bin", distances);
}
