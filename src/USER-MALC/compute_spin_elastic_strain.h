#ifdef COMPUTE_CLASS
ComputeStyle(spin/elastic/strain,ComputeSpinElasticStrain)
#else

#ifndef LMP_COMPUTE_SPIN_ELASTIC_STRAIN_H
#define LMP_COMPUTE_SPIN_ELASTIC_STRAIN_H

#include "compute.h"

namespace LAMMPS_NS {

class PairSpinElastic;

class ComputeSpinElasticStrain : public Compute {
 public:
  ComputeSpinElasticStrain(class LAMMPS *, int, char **);
  ~ComputeSpinElasticStrain() override;

  void init() override;
  void compute_peratom() override;
  double memory_usage() override;

 private:
  PairSpinElastic *pair;   // cached pointer to spin/elastic pair style (from pair_match)
  double **strain;         // [nmax][6]
  int nmax_store;
};

} // namespace LAMMPS_NS

#endif
#endif
