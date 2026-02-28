#include "compute_spin_elastic_strain.h"

#include "atom.h"
#include "error.h"
#include "force.h"
#include "memory.h"
#include "pair.h"
#include "pair_spin_elastic.h"
#include "update.h"

using namespace LAMMPS_NS;

ComputeSpinElasticStrain::ComputeSpinElasticStrain(LAMMPS *lmp, int narg, char **arg)
  : Compute(lmp, narg, arg), pair(nullptr), strain(nullptr), nmax_store(0)
{
  if (narg != 3) error->all(FLERR,"Illegal compute spin/elastic/strain command");

  peratom_flag = 1;
  size_peratom_cols = 6;
  array_atom = nullptr;        // IMPORTANT: dump reads this pointer
}

ComputeSpinElasticStrain::~ComputeSpinElasticStrain()
{
  memory->destroy(strain);
}

void ComputeSpinElasticStrain::init()
{
  Pair *p = force->pair_match("spin/elastic", 1);
  if (!p)
    error->all(FLERR,
      "compute spin/elastic/strain requires spin/elastic in pair_style (including hybrid)");

  pair = dynamic_cast<PairSpinElastic *>(p);
  if (!pair) error->all(FLERR,"compute spin/elastic/strain: pair cast failed");
}

void ComputeSpinElasticStrain::compute_peratom()
{
  invoked_peratom = update->ntimestep;

  const int nmax = atom->nmax;
  const int nlocal = atom->nlocal;

  if (nmax > nmax_store) {
    nmax_store = nmax;
    memory->destroy(strain);
    memory->create(strain, nmax_store, 6, "spin/elastic/strain");
  }

  // dump_custom uses compute->array_atom
  array_atom = strain;

  for (int i = 0; i < nlocal; i++) {
    double E[3][3] = {{0,0,0},{0,0,0},{0,0,0}};
    pair->compute_local_strain(i, E);

    strain[i][0] = E[0][0]; // Exx
    strain[i][1] = E[1][1]; // Eyy
    strain[i][2] = E[2][2]; // Ezz
    strain[i][3] = E[0][1]; // Exy
    strain[i][4] = E[0][2]; // Exz
    strain[i][5] = E[1][2]; // Eyz
  }
}

double ComputeSpinElasticStrain::memory_usage()
{
  return (double) nmax_store * 6 * sizeof(double);
}
