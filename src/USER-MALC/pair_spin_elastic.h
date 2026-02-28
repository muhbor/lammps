/* -*- ----------------------------------------------------------

   LAMMPS - Large-scale Atomic/Molecular Massively Parallel Simulator

   https://www.lammps.org/, Sandia National Laboratories

------------------------------------------------------------------------- */

#ifdef PAIR_CLASS

// clang-format off
PairStyle(spin/elastic,PairSpinElastic);
// clang-format on

#else

#ifndef LMP_PAIR_SPIN_ELASTIC_H
#define LMP_PAIR_SPIN_ELASTIC_H

#include "pair_spin.h"
#include "lmptype.h" // tagint

#include <string>
#include <vector>

namespace LAMMPS_NS {

class NeighList;

class PairSpinElastic : public PairSpin {
 public:
  PairSpinElastic(LAMMPS *lmp);
  ~PairSpinElastic() override;

  void settings(int, char **) override;
  void coeff(int, char **) override;
  void init_style() override;
  void init_list(int, NeighList *) override;
  double init_one(int, int) override;
  void *extract(const char *, int &) override;

  void compute(int, int) override;
  void compute_single_pair(int, double *) override;

  // keep your API
  void compute_local_strain(int i, double E[3][3]) const;

  void write_restart(FILE *) override;
  void read_restart(FILE *) override;
  void write_restart_settings(FILE *) override;
  void read_restart_settings(FILE *) override;

 protected:
  NeighList *list;

  // ---- r0 (reference positions) handling ----
  // Kept for compatibility with your prior code/restarts, but NOT used now.
  enum R0Mode { R0_NONE = 0, R0_CAPTURE = 1, R0_FILE = 2 };
  int r0_mode;
  std::string r0_filename;

  // r0 is now sourced from fix store/r0 (copied into this array)
  int r0_valid;

  // Local per-atom reference positions (local + ghosts), owned by this pair style
  double **r0;
  int nmax_r0;

  // Legacy tag store kept for compatibility (unused with fix-based r0)
  std::vector<double> r0_by_tag;
  tagint natoms_r0;
  tagint max_tag_r0;

  // Box lengths for minimum-image mapping of reference vectors (periodic only)
  double Lx, Ly, Lz;
  double L0x, L0y, L0z;
  int have_L0;


  // ---- pair parameters ----
  double cut_spin_elastic_global;
  double **cut_spin_elastic;

  double **b1_mag, **b1_mech; // b1_mag=b1/hbar, b1_mech=b1
  double **b2_mag, **b2_mech;

  // Optional experimental scaling:
  // - melastic_scale_mech scales the magnetoelastic energy, spin torque, and mechanical forces
  //   consistently to maintain thermodynamic consistency (force/torque = energy gradients).
  // - energy_tally_scale scales only the *reported* energies (emag, eng_vdwl, eatom), not forces.
  double melastic_scale_mech;
  double energy_tally_scale;

  // Optional: gate mechanical forces (position forces/virial) from magnetoelastic energy.
  // Spin torques and energies are still computed.
  int mech_flag;

  // per-local atom magnetic energy buffer
  double *emag;
  int nlocal_max;

  // user-defined axes (unit vectors) for magnetoelastic coupling
  double n1x, n1y, n1z;
  double n2x, n2y, n2z;
  double n3x, n3y, n3z;

  // ---- helpers ----
  void allocate() override;

  // allocate/grow our owned r0 array
  void ensure_r0_storage();

  // NEW: copy r0 from fix store/r0 into our owned r0 array
  void sync_r0_local_from_fix();

  // legacy forward-comm hooks retained (defined in .cpp)
  void forward_comm_r0();
  int pack_forward_comm(int n, int *list, double *buf, int pbc_flag, int *pbc) override;
  void unpack_forward_comm(int n, int first, double *buf) override;

  // linear algebra
  bool solve3x3exactly(const double b[3][3], const double a[3][3],
                       double F[3][3], double b_inv[3][3]) const;

  // strain: E = 0.5(F^T F - I)
  void compute_green_lagrange_E(const double F[3][3], double E[3][3]) const;

  // magnetoelastic energy and spin "force"
  double elastic_energy_from_E(int itype, const double E[3][3], const double si[3]) const;
  void elastic_spin_force_from_E(int itype, const double E[3][3], const double si[3],
                                 double fmi[3]) const;

  // derivative dE/dx for neighbor j
  void dE_dxj(const double r0_ij[3], const double Binv[3][3], const double F[3][3],
              double dE[3][3][3]) const;

  // dH/dE matrix used for mechanical forces
  void dHdE_matrix(int itype, const double si[3], double dHdE[3][3]) const;
};

} // namespace LAMMPS_NS

#endif
#endif
