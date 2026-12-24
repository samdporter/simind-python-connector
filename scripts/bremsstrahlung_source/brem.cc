// bremsstrahlung source-term scorer: brem photons recorded at creation, never transported
#include "G4RunManager.hh"
#include "G4NistManager.hh"
#include "G4Orb.hh"
#include "G4LogicalVolume.hh"
#include "G4PVPlacement.hh"
#include "G4VUserDetectorConstruction.hh"
#include "G4VModularPhysicsList.hh"
#include "G4EmStandardPhysics_option4.hh"
#include "G4EmLivermorePhysics.hh"
#include "G4EmStandardPhysics.hh"
#include "G4Step.hh"
#include "G4UserSteppingAction.hh"
#include "G4EmPenelopePhysics.hh"
#include "G4DecayPhysics.hh"
#include "G4RadioactiveDecayPhysics.hh"
#include "G4VUserPrimaryGeneratorAction.hh"
#include "G4ParticleGun.hh"
#include "G4UserStackingAction.hh"
#include "G4UserRunAction.hh"
#include "G4Track.hh"
#include "G4VProcess.hh"
#include "G4Electron.hh"
#include "G4Gamma.hh"
#include "G4IonTable.hh"
#include "G4Event.hh"
#include "G4SystemOfUnits.hh"
#include "G4UImanager.hh"
#include "G4ProductionCutsTable.hh"
#include "G4EmParameters.hh"
#include "Randomize.hh"
#include <fstream>
#include <iostream>
#include <random>
#include <map>
#include <cmath>
#include <string>
#include <vector>
#include <algorithm>

static std::string mat="G4_WATER", phys="opt4", src="fermi", out="x", specf;
static double mono=0, cutum=10, split=1; static long N=1000; static int NB=20;
const int NE=2400;           // 1 keV bins
const int NR=400;            // 0.1 mm radial bins to 4 cm, last = overflow
static std::vector<double> hE, hR, hBeta, hOther; static double Erad=0; static int batch=0;
static std::map<std::string,double> procs;

struct Det: G4VUserDetectorConstruction {
  G4VPhysicalVolume* Construct() override {
    auto m=G4NistManager::Instance()->FindOrBuildMaterial(mat);
    auto s=new G4Orb("w",2*m_); auto l=new G4LogicalVolume(s,m,"w");
    return new G4PVPlacement(nullptr,{},l,"w",nullptr,false,0);
  }
  static constexpr double m_=1000.0; // mm -> 2 m radius
};
struct Phys: G4VModularPhysicsList {
  Phys(){ if(phys=="liv") RegisterPhysics(new G4EmLivermorePhysics(0));
    else if(phys=="pen") RegisterPhysics(new G4EmPenelopePhysics(0));
    else if(phys=="std") RegisterPhysics(new G4EmStandardPhysics(0));
    else RegisterPhysics(new G4EmStandardPhysics_option4(0));
    if(src=="ion"){ RegisterPhysics(new G4DecayPhysics(0)); RegisterPhysics(new G4RadioactiveDecayPhysics(0)); } }
};
struct Gen: G4VUserPrimaryGeneratorAction {
  G4ParticleGun gun{1}; std::vector<double> lo,hi,cdf;
  Gen(){ if(src=="fermi"){ std::ifstream f(specf); double a,b,w,c=0; while(f>>a>>b>>w){c+=w; lo.push_back(a);hi.push_back(b);cdf.push_back(c);} for(auto&x:cdf)x/=c; } }
  void GeneratePrimaries(G4Event* ev) override {
    double u=G4UniformRand(), dz=2*G4UniformRand()-1, ph=CLHEP::twopi*G4UniformRand(), st=std::sqrt(1-dz*dz);
    gun.SetParticlePosition({0,0,0}); gun.SetParticleMomentumDirection({st*std::cos(ph),st*std::sin(ph),dz});
    if(src=="ion"){ gun.SetParticleDefinition(G4IonTable::GetIonTable()->GetIon(39,90,0.)); gun.SetParticleCharge(0); gun.SetParticleEnergy(0); }
    else { gun.SetParticleDefinition(G4Electron::Definition());
      double T=mono; if(src=="fermi"){ int i=std::lower_bound(cdf.begin(),cdf.end(),u)-cdf.begin(); T=lo[i]+G4UniformRand()*(hi[i]-lo[i]); }
      gun.SetParticleEnergy(T*keV); }
    gun.GeneratePrimaryVertex(ev);
  }
};
struct Stack: G4UserStackingAction {
  G4ClassificationOfNewTrack ClassifyNewTrack(const G4Track* t) override {
    if(t->GetParentID()==0) return fUrgent;
    auto p=t->GetCreatorProcess(); std::string n=p?p->GetProcessName():"none";
    auto d=t->GetParticleDefinition(); double E=t->GetKineticEnergy()/keV, w=t->GetWeight();
    if(src=="ion"){
      if(n.find("Radio")!=std::string::npos){
        procs[std::string(d->GetParticleName())+":"+n]+=1;
        if(d==G4Electron::Definition() && E<NE) hBeta[batch*NE+int(E)]+=1;
        if(d==G4Gamma::Definition() && E<NE) hOther[int(E)]+=1;
      }
      if(d->GetAtomicNumber()>0) return fUrgent; // daughter ion
    }
    if(d==G4Gamma::Definition()){
      if(n=="eBrem"){ Erad+=w*E; if(E<NE){ hE[batch*NE+int(E)]+=w; int r=int(t->GetPosition().mag()/(0.1*mm)); if(r>=NR)r=NR-1; hR[int(E/10)*NR+r]+=w; } }
      return fKill;
    }
    if(d==G4Electron::Definition()) return fUrgent;
    return fKill; // neutrinos etc
  }
};
// Beta energy deposited per 0.1 mm shell; own generator, so the photon tables do not depend on it
static std::vector<double> hDep(NR,0.);
struct Dose: G4UserSteppingAction {
  std::mt19937 rng{1}; std::uniform_real_distribution<double> uni;
  void UserSteppingAction(const G4Step* s) override {
    double e=s->GetTotalEnergyDeposit()/keV; if(e<=0) return;
    auto a=s->GetPreStepPoint()->GetPosition(), b=s->GetPostStepPoint()->GetPosition();
    hDep[std::min(NR-1,int((a+uni(rng)*(b-a)).mag()/(0.1*mm)))]+=e;
  }
};
int main(int argc,char**argv){
  for(int i=1;i+1<argc;i+=2){ std::string k=argv[i], v=argv[i+1];
    if(k=="-mat")mat=v; else if(k=="-phys")phys=v; else if(k=="-src")src=v; else if(k=="-spec")specf=v; else if(k=="-E")mono=std::stod(v);
    else if(k=="-cut")cutum=std::stod(v); else if(k=="-split")split=std::stod(v); else if(k=="-n")N=std::stol(v); else if(k=="-o")out=v; else if(k=="-seed")G4Random::setTheSeed(std::stol(v)); }
  hE.assign((size_t)NB*NE,0); hBeta.assign((size_t)NB*NE,0); hOther.assign(NE,0); hR.assign((size_t)240*NR,0);
  auto rm=new G4RunManager; rm->SetUserInitialization(new Det);
  auto pl=new Phys; pl->SetDefaultCutValue(cutum*um); rm->SetUserInitialization(pl);
  G4ProductionCutsTable::GetProductionCutsTable()->SetEnergyRange(250*eV,100*GeV);
  rm->SetUserAction(new Gen); rm->SetUserAction(new Stack); rm->SetUserAction(new Dose);
  auto ui=G4UImanager::GetUIpointer();
  if(split>1){ ui->ApplyCommand("/process/em/setSecBiasing eBrem world "+std::to_string((int)split)+" 100 GeV"); }
  if(src=="ion") ui->ApplyCommand("/process/had/rdm/thresholdForVeryLongDecayTime 1e+60 year");
  rm->Initialize();
  std::vector<double> erad;
  for(batch=0;batch<NB;batch++){ double e0=Erad; rm->BeamOn(N/NB); erad.push_back(Erad-e0); }
  std::ofstream(out+".E.bin",std::ios::binary).write((char*)hE.data(),hE.size()*8);
  std::ofstream(out+".R.bin",std::ios::binary).write((char*)hR.data(),hR.size()*8);
  if(src=="ion"){ std::ofstream(out+".beta.bin",std::ios::binary).write((char*)hBeta.data(),hBeta.size()*8);
    std::ofstream(out+".g.bin",std::ios::binary).write((char*)hOther.data(),hOther.size()*8); }
  std::ofstream j(out+".json"); j.precision(10);
  j<<"{\"mat\":\""<<mat<<"\",\"phys\":\""<<phys<<"\",\"src\":\""<<src<<"\",\"E\":"<<mono<<",\"cut_um\":"<<cutum<<",\"split\":"<<split<<",\"N\":"<<(N/NB)*NB<<",\"erad_keV_batches\":[";
  for(int i=0;i<NB;i++) j<<(i?",":"")<<erad[i];
  j<<"],\"procs\":{"; bool f=true; for(auto&kv:procs){ j<<(f?"":",")<<"\""<<kv.first<<"\":"<<kv.second; f=false;} j<<"}}\n";
  double all=0, sum=0; for(double e:hDep) all+=e;
  for(int i=0;i<NR;i++){ if(sum+hDep[i]>=0.9*all){ std::cout<<"90% of beta energy deposited within "<<0.1*(i+(0.9*all-sum)/hDep[i])<<" mm\n"; break; } sum+=hDep[i]; }
  delete rm;
}
