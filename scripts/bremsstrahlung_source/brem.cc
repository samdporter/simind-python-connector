// Bremsstrahlung photons emitted by electrons in water, scored where they are created.
//
// Usage: brem -o OUT -n ELECTRONS -seed SEED (-E KEV | -spec FILE) [-phys std]
//   -E     single electron energy in keV
//   -spec  beta spectrum: lines of "low_keV high_keV weight"
//   -phys  std for standard physics; the default is option4
// Writes OUT.E.bin (photons per 1 keV), OUT.R.bin (10 keV by 0.1 mm from the start)
// and OUT.json, and prints the radius holding 90% of the deposited energy.
#include "G4Electron.hh"
#include "G4EmStandardPhysics.hh"
#include "G4EmStandardPhysics_option4.hh"
#include "G4Gamma.hh"
#include "G4LogicalVolume.hh"
#include "G4NistManager.hh"
#include "G4Orb.hh"
#include "G4PVPlacement.hh"
#include "G4RandomDirection.hh"
#include "G4ParticleGun.hh"
#include "G4ProductionCutsTable.hh"
#include "G4RunManager.hh"
#include "G4Step.hh"
#include "G4SystemOfUnits.hh"
#include "G4Track.hh"
#include "G4UImanager.hh"
#include "G4UserStackingAction.hh"
#include "G4UserSteppingAction.hh"
#include "G4VModularPhysicsList.hh"
#include "G4VProcess.hh"
#include "G4VUserDetectorConstruction.hh"
#include "G4VUserPrimaryGeneratorAction.hh"
#include "Randomize.hh"
#include <algorithm>
#include <fstream>
#include <iostream>
#include <map>
#include <random>
#include <string>
#include <vector>

const int NE = 2400, NR = 400;  // 1 keV bins; 0.1 mm shells, the last holds the rest
const int SPLIT = 50;           // photons sampled per emission, each with weight 1/50
static std::vector<double> photons(NE), radii(240 * NR), deposited(NR);

static int shell(const G4ThreeVector& r) { return std::min(NR - 1, int(r.mag() / (0.1 * mm))); }

struct Water : G4VUserDetectorConstruction {
  G4VPhysicalVolume* Construct() override {
    auto material = G4NistManager::Instance()->FindOrBuildMaterial("G4_WATER");
    auto volume = new G4LogicalVolume(new G4Orb("world", 2 * m), material, "world");
    return new G4PVPlacement(nullptr, {}, volume, "world", nullptr, false, 0);
  }
};

struct Physics : G4VModularPhysicsList {
  explicit Physics(bool standard) {
    if (standard) RegisterPhysics(new G4EmStandardPhysics(0));
    else RegisterPhysics(new G4EmStandardPhysics_option4(0));
    SetDefaultCutValue(10 * um);
  }
};

struct Source : G4VUserPrimaryGeneratorAction {
  G4ParticleGun gun{1};
  double energy;
  std::vector<double> low, high, cdf;
  Source(double keV_, const std::string& file) : energy(keV_) {
    std::ifstream in(file);
    for (double a, b, w; in >> a >> b >> w;) {
      low.push_back(a);
      high.push_back(b);
      cdf.push_back(w + (cdf.empty() ? 0 : cdf.back()));
    }
    gun.SetParticleDefinition(G4Electron::Definition());
  }
  void GeneratePrimaries(G4Event* event) override {
    double t = energy;
    if (!cdf.empty()) {
      auto i = std::lower_bound(cdf.begin(), cdf.end(), G4UniformRand() * cdf.back()) - cdf.begin();
      t = low[i] + G4UniformRand() * (high[i] - low[i]);
    }
    gun.SetParticleEnergy(t * keV);
    gun.SetParticleMomentumDirection(G4RandomDirection());
    gun.GeneratePrimaryVertex(event);
  }
};

struct Photons : G4UserStackingAction {
  G4ClassificationOfNewTrack ClassifyNewTrack(const G4Track* track) override {
    if (track->GetDefinition() != G4Gamma::Definition()) return fUrgent;
    double e = track->GetKineticEnergy() / keV;
    if (e < NE && track->GetCreatorProcess()->GetProcessName() == "eBrem") {
      photons[int(e)] += track->GetWeight();
      radii[int(e / 10) * NR + shell(track->GetPosition())] += track->GetWeight();
    }
    return fKill;
  }
};

struct Dose : G4UserSteppingAction {
  std::mt19937 rng{1};
  std::uniform_real_distribution<double> uniform;
  void UserSteppingAction(const G4Step* step) override {
    auto a = step->GetPreStepPoint()->GetPosition(), b = step->GetPostStepPoint()->GetPosition();
    deposited[shell(a + uniform(rng) * (b - a))] += step->GetTotalEnergyDeposit() / keV;
  }
};

static void write(const std::string& path, const std::vector<double>& values) {
  std::ofstream(path, std::ios::binary).write((const char*)values.data(), values.size() * sizeof(double));
}

int main(int argc, char** argv) {
  std::map<std::string, std::string> arg{{"-E", "0"}, {"-n", "1000"}, {"-o", "out"}, {"-seed", "1"}};
  for (int i = 1; i + 1 < argc; i += 2) arg[argv[i]] = argv[i + 1];
  const int electrons = std::stoi(arg["-n"]);
  G4Random::setTheSeed(std::stol(arg["-seed"]));

  G4RunManager run;
  run.SetUserInitialization(new Water);
  run.SetUserInitialization(new Physics(arg["-phys"] == "std"));
  G4ProductionCutsTable::GetProductionCutsTable()->SetEnergyRange(250 * eV, 100 * GeV);
  run.SetUserAction(new Source(std::stod(arg["-E"]), arg["-spec"]));
  run.SetUserAction(new Photons);
  run.SetUserAction(new Dose);
  G4UImanager::GetUIpointer()->ApplyCommand("/process/em/setSecBiasing eBrem world " + std::to_string(SPLIT) + " 100 GeV");
  run.Initialize();
  run.BeamOn(electrons);

  write(arg["-o"] + ".E.bin", photons);
  write(arg["-o"] + ".R.bin", radii);
  std::ofstream(arg["-o"] + ".json") << "{\"N\": " << electrons << "}\n";
  double total = 0, sum = 0;
  for (double e : deposited) total += e;
  int i = 0;
  while (sum + deposited[i] < 0.9 * total) sum += deposited[i++];
  std::cout << "90% of the energy is deposited within " << 0.1 * (i + (0.9 * total - sum) / deposited[i]) << " mm\n";
}
