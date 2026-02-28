/* ----------------------------------------------------------------------
   LAMMPS - Large-scale Atomic/Molecular Massively Parallel Simulator
   https://www.lammps.org/, Sandia National Laboratories
------------------------------------------------------------------------- */

#include "fix_store_r0.h"

#include "atom.h"
#include "comm.h"
#include "domain.h"
#include "error.h"
#include "memory.h"
#include "neighbor.h"
#include "neigh_list.h"
#include "update.h"
#include "utils.h"

#include "mpi.h"

#include <algorithm>
#include <cstring>

using namespace LAMMPS_NS;

/*
Syntax:
  fix ID group store/r0 once [thresh <distance>] [partners <yes|no>]

Behavior:
  - Captures r0 = x at setup() time exactly once (trigger with "run 0")
  - Stores r0 as per-atom array (3 cols) so you can dump f_ID[1..3]
  - Migrates with atoms via exchange pack/unpack
  - Ghost comm via forward_comm
  - Restart pack/unpack supported
  - Optional: build a reference partner list (tag-based) when partners=yes
*/

FixStoreR0::FixStoreR0(LAMMPS *lmp, int narg, char **arg) : Fix(lmp, narg, arg)
{
  // fix ID group style once  --> narg == 4
  if (narg < 4) error->all(FLERR, "Illegal fix store/r0 command");
  if (strcmp(arg[3], "once") != 0)
    error->all(FLERR, "Fix store/r0 syntax: fix ID group store/r0 once");

  r0 = nullptr;
  nmax = 0;
  capture_done = 0;
  r0_valid = 0;
  npartner = nullptr;
  partner = nullptr;
  maxpartner = 0;
  partners_valid = 0;
  update_thresh = 0.0;
  use_partners = 0;

  // Optional:
  //   thresh <distance>  -> rebuild partner list if max displacement exceeds threshold
  //   partners <yes|no>  -> enable/disable building a reference partner list
  int iarg = 4;
  while (iarg < narg) {
    if (strcmp(arg[iarg], "thresh") == 0) {
      if (iarg + 1 >= narg) error->all(FLERR, "Illegal fix store/r0 command");
      update_thresh = utils::numeric(FLERR, arg[iarg + 1], false, lmp);
      if (update_thresh < 0.0) error->all(FLERR, "Fix store/r0: thresh must be >= 0");
      iarg += 2;
    } else if (strcmp(arg[iarg], "partners") == 0) {
      if (iarg + 1 >= narg) error->all(FLERR, "Illegal fix store/r0 command");
      use_partners = utils::logical(FLERR, arg[iarg + 1], false, lmp);
      iarg += 2;
    } else {
      error->all(FLERR, "Illegal fix store/r0 command");
    }
  }

  // This is what makes "dump ... f_R0[1]" work:
  array_flag = 1;
  size_peratom_cols = 3;

  // communicate 3 doubles per atom to ghosts
  comm_forward = 3;

  // participates in atom exchange (so it migrates)
  peratom_flag = 1;
  peratom_freq = 1;
  extarray = 1;   // <<< THIS LINE FIXES THE ERROR

  // Ensure r0 (and optional partner arrays) grow when atom->nmax grows
  atom->add_callback(Atom::GROW);
}

FixStoreR0::~FixStoreR0()
{
  // unregister this fix so atom class doesn't invoke it any more
  atom->delete_callback(id, Atom::GROW);
  memory->destroy(r0);
  memory->destroy(npartner);
  memory->destroy(partner);
}

int FixStoreR0::setmask()
{
  int mask = 0;
  mask |= FixConst::PRE_EXCHANGE;
  mask |= FixConst::POST_NEIGHBOR;
  return mask;
}

void FixStoreR0::init() {}

void FixStoreR0::setup(int /*vflag*/)
{
  if (!capture_done) {
    grow_arrays(atom->nmax);

    double **x = atom->x;
    int nlocal = atom->nlocal;
    for (int i = 0; i < nlocal; i++) {
      r0[i][0] = x[i][0];
      r0[i][1] = x[i][1];
      r0[i][2] = x[i][2];
    }

    capture_done = 1;
    r0_valid = 1;
    partners_valid = 0;

    // populate ghosts right away
    comm->forward_comm(this);
  }
}

void FixStoreR0::grow_arrays(int nmax_in)
{
  if (nmax_in <= nmax) return;
  nmax = nmax_in;

  memory->grow(r0, nmax, 3, "fix/store/r0:r0");

  // CRITICAL: tell LAMMPS where the per-atom array is
  array_atom = r0;

  if (npartner) memory->grow(npartner, nmax, "fix/store/r0:npartner");
  if (partner && maxpartner > 0)
    memory->grow(partner, nmax, maxpartner, "fix/store/r0:partner");
}

void FixStoreR0::copy_arrays(int i, int j, int /*delflag*/)
{
  r0[j][0] = r0[i][0];
  r0[j][1] = r0[i][1];
  r0[j][2] = r0[i][2];
  if (npartner) {
    npartner[j] = npartner[i];
    for (int m = 0; m < npartner[j]; m++) {
      partner[j][m] = partner[i][m];
    }
  }
}

void FixStoreR0::set_arrays(int i)
{
  double **x = atom->x;
  r0[i][0] = x[i][0];
  r0[i][1] = x[i][1];
  r0[i][2] = x[i][2];
  if (npartner) npartner[i] = 0;
}

int FixStoreR0::pack_exchange(int i, double *buf)
{
  // Only migrate the reference position. Partner lists are rebuilt as needed.
  buf[0] = r0[i][0];
  buf[1] = r0[i][1];
  buf[2] = r0[i][2];
  return 3;
}

int FixStoreR0::unpack_exchange(int nlocal, double *buf)
{
  r0[nlocal][0] = buf[0];
  r0[nlocal][1] = buf[1];
  r0[nlocal][2] = buf[2];

  // Migrated atoms have no partner list on this rank; force a rebuild.
  if (npartner) npartner[nlocal] = 0;
  partners_valid = 0;
  return 3;
}

int FixStoreR0::pack_forward_comm(int n, int *list, double *buf, int /*pbc_flag*/, int * /*pbc*/)
{
  int m = 0;
  for (int ii = 0; ii < n; ii++) {
    int i = list[ii];
    buf[m++] = r0[i][0];
    buf[m++] = r0[i][1];
    buf[m++] = r0[i][2];
  }
  return m;
}

void FixStoreR0::unpack_forward_comm(int n, int first, double *buf)
{
  int m = 0;
  for (int i = first; i < first + n; i++) {
    r0[i][0] = buf[m++];
    r0[i][1] = buf[m++];
    r0[i][2] = buf[m++];
  }
}

int FixStoreR0::maxsize_restart() { return 3; }
int FixStoreR0::size_restart(int /*nlocal*/) { return 3; }

int FixStoreR0::pack_restart(int i, double *buf)
{
  buf[0] = r0[i][0];
  buf[1] = r0[i][1];
  buf[2] = r0[i][2];
  return 3;
}

void FixStoreR0::unpack_restart(int /*nlocal*/, int /*nth*/)
{
  // LAMMPS handles restart unpack using pack_restart() data.
  // This is intentionally empty for modern-style fixes.
  partners_valid = 0;
}

double FixStoreR0::memory_usage()
{
  double bytes = (double)nmax * 3 * sizeof(double);
  if (npartner) bytes += (double)nmax * sizeof(int);
  if (partner && maxpartner > 0) bytes += (double)nmax * maxpartner * sizeof(tagint);
  return bytes;
}

void FixStoreR0::build_partner_list(NeighList *list, double cutoff)
{
  if (!use_partners) return;

  int ready = (capture_done && list && list->firstneigh && list->numneigh && list->ilist) ? 1 : 0;
  int ready_all = 0;
  MPI_Allreduce(&ready, &ready_all, 1, MPI_INT, MPI_MIN, world);
  if (!ready_all) return;

  int need = partners_valid ? 0 : 1;
  if (partners_valid && update_thresh > 0.0) {
    double maxdisp2 = 0.0;
    double **x = atom->x;
    const int nlocal = atom->nlocal;
    for (int i = 0; i < nlocal; i++) {
      const double dx = x[i][0] - r0[i][0];
      const double dy = x[i][1] - r0[i][1];
      const double dz = x[i][2] - r0[i][2];
      const double d2 = dx * dx + dy * dy + dz * dz;
      if (d2 > maxdisp2) maxdisp2 = d2;
    }
    double maxdisp2_all = 0.0;
    MPI_Allreduce(&maxdisp2, &maxdisp2_all, 1, MPI_DOUBLE, MPI_MAX, world);
    if (maxdisp2_all >= update_thresh * update_thresh) need = 1;
  }
  int need_all = 0;
  MPI_Allreduce(&need, &need_all, 1, MPI_INT, MPI_MAX, world);
  if (!need_all) return;

  if (atom->nmax > nmax) grow_arrays(atom->nmax);
  if (!npartner) memory->grow(npartner, nmax, "fix/store/r0:npartner");


  const double cutsq = cutoff * cutoff;
  const int inum = list->inum;
  int *ilist = list->ilist;
  int *numneigh = list->numneigh;
  int **firstneigh = list->firstneigh;
  // first pass: count partners
  for (int i = 0; i < atom->nlocal; i++) npartner[i] = 0;
  for (int ii = 0; ii < inum; ii++) {
    const int i = ilist[ii];
    int *jlist = firstneigh[i];
    const int jnum = numneigh[i];
    for (int jj = 0; jj < jnum; jj++) {
      const int j = jlist[jj] & NEIGHMASK;
      double dx = r0[j][0] - r0[i][0];
      double dy = r0[j][1] - r0[i][1];
      double dz = r0[j][2] - r0[i][2];
      const double rsq = dx * dx + dy * dy + dz * dz;
      if (rsq <= cutsq) npartner[i]++;
    }
  }

  int maxloc = 0;
  for (int i = 0; i < atom->nlocal; i++) maxloc = std::max(maxloc, npartner[i]);
  MPI_Allreduce(&maxloc, &maxpartner, 1, MPI_INT, MPI_MAX, world);

  if (maxpartner > 0) {
    if (partner) memory->grow(partner, nmax, maxpartner, "fix/store/r0:partner");
    else memory->create(partner, nmax, maxpartner, "fix/store/r0:partner");
  }

  // second pass: fill partner tags
  for (int i = 0; i < atom->nlocal; i++) npartner[i] = 0;
  tagint *tag = atom->tag;
  for (int ii = 0; ii < inum; ii++) {
    const int i = ilist[ii];
    int *jlist = firstneigh[i];
    const int jnum = numneigh[i];
    for (int jj = 0; jj < jnum; jj++) {
      const int j = jlist[jj] & NEIGHMASK;
      double dx = r0[j][0] - r0[i][0];
      double dy = r0[j][1] - r0[i][1];
      double dz = r0[j][2] - r0[i][2];
      const double rsq = dx * dx + dy * dy + dz * dz;
      if (rsq <= cutsq) partner[i][npartner[i]++] = tag[j];
    }
  }

  for (int i = 0; i < atom->nlocal; i++) {
    if (npartner[i] > 1)
      std::sort(partner[i], partner[i] + npartner[i]);
  }

  partners_valid = 1;
}
void FixStoreR0::post_neighbor()
{
  // This ensures new ghost atoms ALWAYS receive the correct r0
  // when they are created at processor boundaries.
  if (atom->nmax > nmax) grow_arrays(atom->nmax);
  comm->forward_comm(this);
}
