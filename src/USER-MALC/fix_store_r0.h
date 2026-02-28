/* -*- c++ -*- ----------------------------------------------------------
   LAMMPS - Large-scale Atomic/Molecular Massively Parallel Simulator
   https://www.lammps.org/, Sandia National Laboratories
------------------------------------------------------------------------- */

#ifdef FIX_CLASS
FixStyle(store/r0,FixStoreR0);
#else

#ifndef LMP_FIX_STORE_R0_H
#define LMP_FIX_STORE_R0_H

#include "fix.h"
#include "lmptype.h" // tagint

namespace LAMMPS_NS {

class NeighList;

class FixStoreR0 : public Fix {
 public:
  FixStoreR0(LAMMPS *lmp, int narg, char **arg);
  ~FixStoreR0() override;

  virtual void post_neighbor();
  
  int setmask() override;
  void init() override;
  void setup(int vflag) override;

  void grow_arrays(int nmax) override;
  void copy_arrays(int i, int j, int delflag) override;
  void set_arrays(int i) override;

  int pack_exchange(int i, double *buf) override;
  int unpack_exchange(int nlocal, double *buf) override;

  int pack_forward_comm(int n, int *list, double *buf, int pbc_flag, int *pbc) override;
  void unpack_forward_comm(int n, int first, double *buf) override;

  int size_restart(int nlocal) override;
  int maxsize_restart() override;
  int pack_restart(int i, double *buf) override;
  void unpack_restart(int nlocal, int nth) override;

  double memory_usage() override;

  double **r0;

  // reference partner list (tag-based), built once from a neighbor list
  void build_partner_list(NeighList *list, double cutoff);
  int have_partner_list() const { return partners_valid; }
  int use_partner_list() const { return use_partners; }
  tagint **partner;
  int *npartner;
  int maxpartner;

 private:
  int nmax;
  int capture_done;
  int r0_valid;
  int partners_valid;
  double update_thresh;
  int use_partners;
};

} // namespace LAMMPS_NS

#endif
#endif
