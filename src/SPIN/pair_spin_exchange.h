/* -*- c++ -*- ----------------------------------------------------------
   LAMMPS - Large-scale Atomic/Molecular Massively Parallel Simulator
   https://www.lammps.org/, Sandia National Laboratories
   LAMMPS development team: developers@lammps.org

   Copyright (2003) Sandia Corporation.  Under the terms of Contract
   DE-AC04-94AL85000 with Sandia Corporation, the U.S. Government retains
   certain rights in this software.  This software is distributed under
   the GNU General Public License.

   See the README file in the top-level LAMMPS directory.
------------------------------------------------------------------------- */

#ifdef PAIR_CLASS
// clang-format off
PairStyle(spin/exchange,PairSpinExchange);
// clang-format on
#else

#ifndef LMP_PAIR_SPIN_EXCHANGE_H
#define LMP_PAIR_SPIN_EXCHANGE_H

#include "pair_spin.h"

namespace LAMMPS_NS {

class PairSpinExchange : public PairSpin {
 public:
  PairSpinExchange(class LAMMPS *);
  ~PairSpinExchange() override;
  void settings(int, char **) override;
  void coeff(int, char **) override;
  void init_style() override;
  double init_one(int, int) override;
  void *extract(const char *, int &) override;

  void compute(int, int) override;
  void compute_single_pair(int, double *) override;

  int pack_forward_comm(int n, int *list, double *buf, int pbc_flag, int *pbc) override;
  void unpack_forward_comm(int n, int first, double *buf) override;

  void compute_exchange(int, int, double, double *, double *);
  void compute_exchange_mech(int, int, double, double *, double *, double *, double *);
  double compute_energy(int, int, double, double *, double *);

  void write_restart(FILE *) override;
  void read_restart(FILE *) override;
  void write_restart_settings(FILE *) override;
  void read_restart_settings(FILE *) override;

  double cut_spin_exchange_global;    // global exchange cutoff distance
  double cut_spin_exchange_max;       // [ADDED] maximum cutoff actually in use

 protected:
  int e_offset;                  // apply energy offset
  double **J1_mag;               // exchange coeffs in eV
  double **J1_mech;              // mech exchange coeffs in
  double **J2, **J3;             // J1 in eV, J2 adim, J3 in Ang
  double **cut_spin_exchange;    // cutoff distance exchange

   // Optional controls:
   // - mech_flag gates whether mechanical forces are computed (when lattice_flag is on).
   // - use_r0 switches exchange distance from x-geometry to reference r0-geometry.
   int mech_flag;
   int use_r0;

   // r0 reference geometry (from fix store/r0)
   double **r0;
   int nmax_r0;
   int r0_valid;
   double L0x, L0y, L0z;
   int have_L0;

   void allocate() override;

   void update_cut_max();         // [ADDED] recompute cut_spin_exchange_max

   void ensure_r0_storage();
   void sync_r0_local_from_fix();
};

}    // namespace LAMMPS_NS

#endif
#endif
