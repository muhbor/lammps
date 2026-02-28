/* ----------------------------------------------------------------------

   LAMMPS - Large-scale Atomic/Molecular Massively Parallel Simulator

   https://www.lammps.org/, Sandia National Laboratories

------------------------------------------------------------------------- */

// clang-format on

#include "pair_spin_elastic.h"

#include "atom.h"
#include "comm.h"
#include "domain.h"
#include "error.h"
#include "force.h"
#include "info.h"
#include "memory.h"
#include "modify.h"
#include "neighbor.h"
#include "neigh_list.h"
#include "neigh_request.h"
#include "update.h"
#include "utils.h"

#include <algorithm>

#include "fix.h"
#include "fix_store_r0.h"
#include "mpi.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

using namespace LAMMPS_NS;

// Forward declaration (used before definition)
static FixStoreR0 *find_store_r0_fix(LAMMPS *lmp);

/* ----------------------------------------------------------------------

  store/r0 integration (copy local, forward_comm to ghosts)

  Notes for MPI consistency:
  - You MUST include ghost neighbors when building A/B (local kinematics),
    otherwise results change with processor decomposition.
  - You MUST obey Newton when APPLYING forces and tallying virial.

------------------------------------------------------------------------- */

PairSpinElastic::PairSpinElastic(LAMMPS *lmp) : PairSpin(lmp)
{
  // Constructor: initialize all pointers, sizes, and reference-frame state.
  // This class relies on forward communication of r0 (reference positions).
  allocated = 0;

  cut_spin_elastic = nullptr;
  b1_mag = nullptr;
  b2_mag = nullptr;
  b1_mech = nullptr;
  b2_mech = nullptr;

  emag = nullptr;
  nlocal_max = 0;

  r0 = nullptr;
  nmax_r0 = 0;

  cut_spin_elastic_global = 0.0;

  r0_mode = R0_NONE;
  r0_filename.clear();
  r0_valid = 0;

  r0_by_tag.clear();
  natoms_r0 = 0;
  max_tag_r0 = 0;

  Lx = Ly = Lz = 0.0;
  L0x = L0y = L0z = 0.0;
  have_L0 = 0;
  n1x = 1.0;
  n1y = 0.0;
  n1z = 0.0;
  n2x = 0.0;
  n2y = 1.0;
  n2z = 0.0;
  n3x = 0.0;
  n3y = 0.0;
  n3z = 1.0;

  melastic_scale_mech = 1.0;
  energy_tally_scale = 1.0;
  mech_flag = 1;

  comm_forward = 3;
  list = nullptr;
}

PairSpinElastic::~PairSpinElastic()
{
  // Destructor: release all dynamically allocated arrays and cached metadata.
  if (allocated) {
    memory->destroy(cut_spin_elastic);
    memory->destroy(b1_mag);
    memory->destroy(b2_mag);
    memory->destroy(b1_mech);
    memory->destroy(b2_mech);

    memory->destroy(setflag);
    memory->destroy(cutsq);
  }

  if (emag) memory->destroy(emag);
  if (r0) memory->destroy(r0);

  r0_by_tag.clear();
  natoms_r0 = 0;
  max_tag_r0 = 0;
}

void PairSpinElastic::settings(int narg, char **arg)
{
  // Parse pair_style settings.
  // Syntax:
  //   pair_style spin/elastic <cutoff> [melastic_scale_mech <s>]
  //                               [energy_scale <t>] [mech <0/1>]
  // where:
  // - melastic_scale_mech scales magnetoelastic energy + mechanical forces/virial + spin torque (via b1/b2).
  // - energy_scale scales only energy tallies (emag/eng_vdwl/eatom), not forces.
  //
  // Defaults: melastic_scale_mech=1, energy_scale=1, mech=1.
  if (narg < 1) error->all(FLERR, "Illegal pair_style spin/elastic command");

  // keep original PairSpin behavior
  PairSpin::settings(1, arg);

  cut_spin_elastic_global = utils::numeric(FLERR, arg[0], false, lmp);

  // reset to defaults each time settings() is called
  melastic_scale_mech = 1.0;
  energy_tally_scale = 1.0;
  mech_flag = 1;

  int iarg = 1;
  while (iarg < narg) {
    if (iarg + 2 > narg) error->all(FLERR, "Illegal pair_style spin/elastic command");

    if (strcmp(arg[iarg], "melastic_scale_mech") == 0) {
      melastic_scale_mech = utils::numeric(FLERR, arg[iarg + 1], false, lmp);
      if (!(melastic_scale_mech > 0.0))
        error->all(FLERR, "pair_style spin/elastic melastic_scale_mech must be > 0");
      iarg += 2;
    } else if (strcmp(arg[iarg], "energy_scale") == 0 || strcmp(arg[iarg], "energyscale") == 0) {
      energy_tally_scale = utils::numeric(FLERR, arg[iarg + 1], false, lmp);
      if (!(energy_tally_scale > 0.0))
        error->all(FLERR, "pair_style spin/elastic energy_scale must be > 0");
      iarg += 2;
    } else if (strcmp(arg[iarg], "mech") == 0 || strcmp(arg[iarg], "mechanical") == 0) {
      mech_flag = utils::logical(FLERR, arg[iarg + 1], false, lmp);
      iarg += 2;
    } else {
      error->all(FLERR, "Unknown pair_style spin/elastic keyword: {}", arg[iarg]);
    }
  }

  // r0 ONLY via fix store/r0
  r0_mode = R0_NONE;
  r0_filename.clear();
  r0_valid = 0;
  r0_by_tag.clear();
  natoms_r0 = 0;
  max_tag_r0 = 0;

  if (allocated) {
    for (int i = 1; i <= atom->ntypes; i++)
      for (int j = i; j <= atom->ntypes; j++)
        if (setflag[i][j]) cut_spin_elastic[i][j] = cut_spin_elastic_global;
  }
}

void PairSpinElastic::coeff(int narg, char **arg)
{
  // Parse pair_coeff: per-type elastic parameters and local cutoff.
  // Also normalize the three crystallographic axes for magnetoelastic coupling.
  if (!allocated) allocate();

  if (strcmp(arg[2], "elastic") != 0)
    error->all(FLERR, "Incorrect args in pair_coeff for spin/elastic");
  if (narg != 15)
    error->all(FLERR, "Incorrect number of args in pair_coeff for spin/elastic");

  int ilo, ihi, jlo, jhi;
  utils::bounds(FLERR, arg[0], 1, atom->ntypes, ilo, ihi, error);
  utils::bounds(FLERR, arg[1], 1, atom->ntypes, jlo, jhi, error);

  const double rij = utils::numeric(FLERR, arg[3], false, lmp);
  if (rij > cut_spin_elastic_global) {
    error->all(FLERR,
               "pair_style spin/elastic cutoff ({}) is smaller than pair_coeff rij ({}). "
               "Increase pair_style cutoff.",
               cut_spin_elastic_global, rij);
  }
  const double b1 = utils::numeric(FLERR, arg[4], false, lmp);
  const double b2 = utils::numeric(FLERR, arg[5], false, lmp);
  // NOTE: b1/b2 are currently used per-atom type (itype,itype) in this model.
  // Mixed-type values are accepted by pair_coeff but are not used in the physics.

  const double n1xc = utils::numeric(FLERR, arg[6], false, lmp);
  const double n1yc = utils::numeric(FLERR, arg[7], false, lmp);
  const double n1zc = utils::numeric(FLERR, arg[8], false, lmp);

  const double n2xc = utils::numeric(FLERR, arg[9], false, lmp);
  const double n2yc = utils::numeric(FLERR, arg[10], false, lmp);
  const double n2zc = utils::numeric(FLERR, arg[11], false, lmp);

  const double n3xc = utils::numeric(FLERR, arg[12], false, lmp);
  const double n3yc = utils::numeric(FLERR, arg[13], false, lmp);
  const double n3zc = utils::numeric(FLERR, arg[14], false, lmp);

  int count = 0;
  for (int i = ilo; i <= ihi; i++) {
    for (int j = MAX(jlo, i); j <= jhi; j++) {
      cut_spin_elastic[i][j] = rij;
      b1_mag[i][j] = b1 / hbar;
      b2_mag[i][j] = b2 / hbar;
      b1_mech[i][j] = b1;
      b2_mech[i][j] = b2;
      setflag[i][j] = 1;
      count++;
    }
  }
  if (count == 0) error->all(FLERR, "Incorrect args in pair_coeff for spin/elastic");

  auto norm3 = [&](double x, double y, double z) {
    const double n2 = x * x + y * y + z * z;
    if (n2 == 0.0) error->all(FLERR, "Illegal spin/elastic axis vector (zero length)");
    return 1.0 / std::sqrt(n2);
  };

  double inv = norm3(n1xc, n1yc, n1zc);
  n1x = n1xc * inv;
  n1y = n1yc * inv;
  n1z = n1zc * inv;

  inv = norm3(n2xc, n2yc, n2zc);
  n2x = n2xc * inv;
  n2y = n2yc * inv;
  n2z = n2zc * inv;

  inv = norm3(n3xc, n3yc, n3zc);
  n3x = n3xc * inv;
  n3y = n3yc * inv;
  n3z = n3zc * inv;
}

void PairSpinElastic::init_style()
{
  // Initialize style: request full neighbor list (needed for deformation gradient),
  // snapshot box lengths for reference frame, and sync r0 to ghosts.
  PairSpin::init_style();

  // Request a full neighbor list so local kinematics (A/B) are decomposition-independent
  int irequest = neighbor->request(this, instance_me);
  neighbor->requests[irequest]->enable_full();

  Lx = domain->xprd;
  Ly = domain->yprd;
  Lz = domain->zprd;

  ensure_r0_storage();
  r0_valid = 0;
  sync_r0_local_from_fix();

  // Save reference box lengths ONCE (reference frame)
  if (!have_L0) {
    L0x = domain->xprd;
    L0y = domain->yprd;
    L0z = domain->zprd;
    have_L0 = 1;
  }
}

void PairSpinElastic::init_list(int, NeighList *ptr)
{
  // Cache pointer to the neighbor list for use in compute().
  list = ptr;
}

double PairSpinElastic::init_one(int i, int j)
{
  // Initialize per-type interaction data and return global neighbor cutoff.
  if (setflag[i][j] == 0)
    error->all(FLERR, Error::NOLASTLINE,
               "All pair coeffs are not set. Status\n" +
                   Info::get_pair_coeff_status(lmp));

  b1_mag[j][i] = b1_mag[i][j];
  b2_mag[j][i] = b2_mag[i][j];
  b1_mech[j][i] = b1_mech[i][j];
  b2_mech[j][i] = b2_mech[i][j];
  cut_spin_elastic[j][i] = cut_spin_elastic[i][j];

  cutsq[i][j] = cutsq[j][i] = cut_spin_elastic[i][j] * cut_spin_elastic[i][j];
  return cut_spin_elastic_global;
}

void *PairSpinElastic::extract(const char *str, int &dim)
{
  // Expose select data to other parts of LAMMPS (only "cut" supported here).
  dim = 0;
  if (strcmp(str, "cut") == 0) return (void *)&cut_spin_elastic_global;
  return nullptr;
}

/* ---------------------------------------------------------------------- */

void PairSpinElastic::compute(int eflag, int vflag)
{
  // Main force/energy kernel:
  // 1) Sync r0 to ghosts.
  // 2) Build deformation gradient F from neighbor sets (A/B).
  // 3) Compute strain E, spin torque, elastic energy, and mechanical forces.
  ev_init(eflag, vflag);
  if (!list || !list->firstneigh || !list->numneigh || !list->ilist) return;

  // Refresh box lengths
  Lx = domain->xprd;
  Ly = domain->yprd;
  Lz = domain->zprd;

  // Sync r0 from fix and communicate to ghosts
  sync_r0_local_from_fix();

  double **x  = atom->x;
  double **f  = atom->f;
  double **fm = atom->fm;
  double **sp = atom->sp;
  int *type   = atom->type;

  // Allocate emag to atom->nmax (safe for ghosts)
  if (nlocal_max < atom->nmax) {
    nlocal_max = atom->nmax;
    memory->grow(emag, nlocal_max, "pair/spin:emag");
  }

  const int nlocal = atom->nlocal;
  const int nall = nlocal + atom->nghost;

  // Initialize emag for ALL atoms (including ghosts)
  if (eflag) {
    for (int i = 0; i < nall; i++) emag[i] = 0.0;
  }

  const int inum = list->inum;
  int *ilist = list->ilist;
  int *numneigh = list->numneigh;
  int **firstneigh = list->firstneigh;

  FixStoreR0 *fx = find_store_r0_fix(lmp);
  if (fx && fx->use_partner_list()) fx->build_partner_list(list, cut_spin_elastic_global);
  const bool map_ok = (atom->map_style != Atom::MAP_NONE);
  static int warned_map = 0;
  if (fx && fx->use_partner_list() && fx->have_partner_list() && !map_ok && !warned_map) {
    error->warning(FLERR,
                   "spin/elastic: reference partner list requires atom map. "
                   "Add 'atom_modify map array' to enable tag->index lookup.");
    warned_map = 1;
  }
  const bool use_partners = fx && fx->use_partner_list() && fx->have_partner_list() && map_ok;

  // CRITICAL: This pair style relies on Newton's 3rd law for communication.
  // We force a check here. (Ensure your input script has "newton on")
  if (force->newton_pair == 0)
     error->all(FLERR, "Pair spin/elastic requires 'newton on' pair setting.");

  for (int ii = 0; ii < inum; ii++) {
    const int i = ilist[ii];
    const int itype = type[i];

    const double xi[3] = {x[i][0], x[i][1], x[i][2]};
    const double si[3] = {sp[i][0], sp[i][1], sp[i][2]};

    double A[3][3] = {{0,0,0},{0,0,0},{0,0,0}};
    double B[3][3] = {{0,0,0},{0,0,0},{0,0,0}};

    // Build a deterministic neighbor index list either from the reference
    // partner tags (preferred, decomposition-independent) or from the live
    // neighbor list (fallback).
    tagint *tag = atom->tag;
    std::vector<int> neigh;
    if (use_partners) {
      const int jnum_ref = fx->npartner[i];
      if (jnum_ref <= 0) continue;
      neigh.reserve(jnum_ref);
      for (int jj = 0; jj < jnum_ref; jj++) {
        const tagint jtag = fx->partner[i][jj];
        if (jtag == 0) continue;
        const int j = atom->map(jtag);
        if (j < 0) continue;
        neigh.push_back(j);
      }
      if (neigh.empty()) continue;
    } else {
      int *jlist = firstneigh[i];
      const int jnum = numneigh[i];
      if (!jlist || jnum <= 0) continue;
      neigh.reserve(jnum);
      for (int jj = 0; jj < jnum; jj++) neigh.push_back(jlist[jj] & NEIGHMASK);
    }

    std::sort(neigh.begin(), neigh.end(),
              [&](int a, int b) { return tag[a] < tag[b]; });

    // Build A,B using ALL neighbors
    for (int jj = 0; jj < (int)neigh.size(); jj++) {
      const int j = neigh[jj];
      const int jtype = type[j];

      const double local_cut2 = cutsq[itype][jtype];

      const double rij[3] = {x[j][0]-xi[0], x[j][1]-xi[1], x[j][2]-xi[2]};
      const double rsq = rij[0]*rij[0] + rij[1]*rij[1] + rij[2]*rij[2];
      if (rsq > local_cut2) continue;

      double r0ij[3] = {r0[j][0]-r0[i][0], r0[j][1]-r0[i][1], r0[j][2]-r0[i][2]};

      if (domain->nonperiodic == 0) {
        const double bx = (have_L0 ? L0x : domain->xprd);
        const double by = (have_L0 ? L0y : domain->yprd);
        const double bz = (have_L0 ? L0z : domain->zprd);

        if (bx > 0.0) r0ij[0] -= bx * std::nearbyint(r0ij[0] / bx);
        if (by > 0.0) r0ij[1] -= by * std::nearbyint(r0ij[1] / by);
        if (bz > 0.0) r0ij[2] -= bz * std::nearbyint(r0ij[2] / bz);
      }

      for (int a = 0; a < 3; a++)
        for (int b = 0; b < 3; b++) {
          B[a][b] += r0ij[a] * r0ij[b];
          A[a][b] += r0ij[a] * rij[b];
        }
    }

    double Fm[3][3]   = {{0,0,0},{0,0,0},{0,0,0}};
    double Binv[3][3] = {{0,0,0},{0,0,0},{0,0,0}};
    if (!solve3x3exactly(B, A, Fm, Binv)) continue;

    double E[3][3] = {{0,0,0},{0,0,0},{0,0,0}};
    compute_green_lagrange_E(Fm, E);

    // spin "force" (torque-like)
    double fmi_loc[3] = {0.0, 0.0, 0.0};
    elastic_spin_force_from_E(itype, E, si, fmi_loc);
    fm[i][0] += fmi_loc[0];
    fm[i][1] += fmi_loc[1];
    fm[i][2] += fmi_loc[2];

    // Energy: store H = -e
    if (eflag) {
      const double e_i = elastic_energy_from_E(itype, E, si); // +e
      const double H_i = -e_i;
      const double H_tally = energy_tally_scale * H_i;
      emag[i] += H_tally;
      if (eflag_global) eng_vdwl += H_tally;
      if (eflag_atom) eatom[i] += H_tally;
    }

    if (mech_flag) {
      // -------------------- Mechanical forces --------------------
      double de_dE[3][3];
      dHdE_matrix(itype, si, de_dE);

      for (int jj = 0; jj < (int)neigh.size(); jj++) {
        const int j = neigh[jj];

        const int jtype = type[j];
        const double local_cut2 = cutsq[itype][jtype];

        const double rij[3] = {x[j][0]-xi[0], x[j][1]-xi[1], x[j][2]-xi[2]};
        const double rsq = rij[0]*rij[0] + rij[1]*rij[1] + rij[2]*rij[2];
        if (rsq > local_cut2) continue;

        double r0ij[3] = {r0[j][0]-r0[i][0], r0[j][1]-r0[i][1], r0[j][2]-r0[i][2]};
        if (domain->nonperiodic == 0) {
          const double bx = (have_L0 ? L0x : domain->xprd);
          const double by = (have_L0 ? L0y : domain->yprd);
          const double bz = (have_L0 ? L0z : domain->zprd);

          if (bx > 0.0) r0ij[0] -= bx * std::nearbyint(r0ij[0] / bx);
          if (by > 0.0) r0ij[1] -= by * std::nearbyint(r0ij[1] / by);
          if (bz > 0.0) r0ij[2] -= bz * std::nearbyint(r0ij[2] / bz);
        }

        double dE[3][3][3];
        dE_dxj(r0ij, Binv, Fm, dE);

        double fj[3] = {0.0, 0.0, 0.0};
        for (int c = 0; c < 3; c++) {
          double acc = 0.0;
          for (int a = 0; a < 3; a++)
            for (int b = 0; b < 3; b++)
              acc += de_dE[a][b] * dE[a][b][c];
          fj[c] = acc;
        }

        // Apply forces to both i and j (Newton's 3rd law)
        f[j][0] += fj[0];
        f[j][1] += fj[1];
        f[j][2] += fj[2];

        f[i][0] -= fj[0];
        f[i][1] -= fj[1];
        f[i][2] -= fj[2];

        if (vflag) {
          const double delx = -rij[0];
          const double dely = -rij[1];
          const double delz = -rij[2];
          const double fix = -fj[0];
          const double fiy = -fj[1];
          const double fiz = -fj[2];
          ev_tally_xyz_full(i, 0.0, 0.0, fix, fiy, fiz, delx, dely, delz);
        }
      }
    }
  }
}

/* ---------------------------------------------------------------------- */
/* REQUIRED METHODS                                                       */
/* ---------------------------------------------------------------------- */

void PairSpinElastic::compute_single_pair(int ii, double *fmi)
{
  // Compute only the spin "force" (torque-like) for one local atom ii.
  // Uses the same kinematics (A/B, F, E) as the main compute().
  if (!list || !list->firstneigh || !list->numneigh) return;
  if (ii < 0 || ii >= atom->nlocal) return;

  Lx = domain->xprd;
  Ly = domain->yprd;
  Lz = domain->zprd;

  sync_r0_local_from_fix();

  double **x = atom->x;
  double **sp = atom->sp;
  int *type = atom->type;

  FixStoreR0 *fx = find_store_r0_fix(lmp);
  if (fx && fx->use_partner_list()) fx->build_partner_list(list, cut_spin_elastic_global);
  const bool map_ok = (atom->map_style != Atom::MAP_NONE);
  static int warned_map = 0;
  if (fx && fx->use_partner_list() && fx->have_partner_list() && !map_ok && !warned_map) {
    error->warning(FLERR,
                   "spin/elastic: reference partner list requires atom map. "
                   "Add 'atom_modify map array' to enable tag->index lookup.");
    warned_map = 1;
  }
  const bool use_partners = fx && fx->use_partner_list() && fx->have_partner_list() && map_ok;

  const int itype = type[ii];
  const double xi[3] = {x[ii][0], x[ii][1], x[ii][2]};
  const double si[3] = {sp[ii][0], sp[ii][1], sp[ii][2]};

  // Deterministic neighbor order for MPI consistency
  tagint *tag = atom->tag;
  std::vector<int> neigh;
  if (use_partners) {
    const int jnum_ref = fx->npartner[ii];
    if (jnum_ref <= 0) return;
    neigh.reserve(jnum_ref);
    for (int jj = 0; jj < jnum_ref; jj++) {
      const tagint jtag = fx->partner[ii][jj];
      if (jtag == 0) continue;
      const int j = atom->map(jtag);
      if (j < 0) continue;
      neigh.push_back(j);
    }
    if (neigh.empty()) return;
  } else {
    int *jlist = list->firstneigh[ii];
    const int jnum = list->numneigh[ii];
    if (!jlist || jnum <= 0) return;
    neigh.reserve(jnum);
    for (int jj = 0; jj < jnum; jj++) neigh.push_back(jlist[jj] & NEIGHMASK);
  }

  std::sort(neigh.begin(), neigh.end(),
            [&](int a, int b) { return tag[a] < tag[b]; });

  double A[3][3] = {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}};
  double B[3][3] = {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}};

  // Build A,B using ALL neighbors (including ghosts)
  for (int jj = 0; jj < (int)neigh.size(); jj++) {
    const int j = neigh[jj];
    const int jtype = type[j];

    const double local_cut2 = cutsq[itype][jtype];

    const double rij[3] = {x[j][0] - xi[0], x[j][1] - xi[1], x[j][2] - xi[2]};
    const double rsq = rij[0] * rij[0] + rij[1] * rij[1] + rij[2] * rij[2];
    if (rsq > local_cut2) continue;

    double r0ij[3] = {r0[j][0] - r0[ii][0], r0[j][1] - r0[ii][1], r0[j][2] - r0[ii][2]};
    if (domain->nonperiodic == 0) {
      const double bx = (have_L0 ? L0x : domain->xprd);
      const double by = (have_L0 ? L0y : domain->yprd);
      const double bz = (have_L0 ? L0z : domain->zprd);

      if (bx > 0.0) r0ij[0] -= bx * std::nearbyint(r0ij[0] / bx);
      if (by > 0.0) r0ij[1] -= by * std::nearbyint(r0ij[1] / by);
      if (bz > 0.0) r0ij[2] -= bz * std::nearbyint(r0ij[2] / bz);
    }

    for (int a = 0; a < 3; a++)
      for (int b = 0; b < 3; b++) {
        B[a][b] += r0ij[a] * r0ij[b];
        A[a][b] += r0ij[a] * rij[b];
      }
  }

  double Fm[3][3] = {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}};
  double Binv[3][3] = {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}};
  if (!solve3x3exactly(B, A, Fm, Binv)) return;

  double E[3][3] = {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}};
  compute_green_lagrange_E(Fm, E);

  double tmp[3] = {0.0, 0.0, 0.0};
  elastic_spin_force_from_E(itype, E, si, tmp);

  fmi[0] += tmp[0];
  fmi[1] += tmp[1];
  fmi[2] += tmp[2];
}

void PairSpinElastic::compute_local_strain(int i, double E[3][3]) const
{
  // Compute the local Green-Lagrange strain tensor for a single atom.
  // This is a diagnostic helper; no forces or energies are accumulated.
  for (int a = 0; a < 3; a++)
    for (int b = 0; b < 3; b++) E[a][b] = 0.0;

  if (!list || !list->firstneigh || !list->numneigh) return;
  if (i < 0 || i >= atom->nlocal) return;

  const_cast<PairSpinElastic *>(this)->Lx = domain->xprd;
  const_cast<PairSpinElastic *>(this)->Ly = domain->yprd;
  const_cast<PairSpinElastic *>(this)->Lz = domain->zprd;

  const_cast<PairSpinElastic *>(this)->sync_r0_local_from_fix();

  double **x = atom->x;
  int *type = atom->type;

  FixStoreR0 *fx = find_store_r0_fix(lmp);
  if (fx && fx->use_partner_list()) fx->build_partner_list(list, cut_spin_elastic_global);
  const bool map_ok = (atom->map_style != Atom::MAP_NONE);
  static int warned_map = 0;
  if (fx && fx->use_partner_list() && fx->have_partner_list() && !map_ok && !warned_map) {
    error->warning(FLERR,
                   "spin/elastic: reference partner list requires atom map. "
                   "Add 'atom_modify map array' to enable tag->index lookup.");
    warned_map = 1;
  }
  const bool use_partners = fx && fx->use_partner_list() && fx->have_partner_list() && map_ok;

  const int itype = type[i];
  const double xi[3] = {x[i][0], x[i][1], x[i][2]};

  // Deterministic neighbor order for MPI consistency
  tagint *tag = atom->tag;
  std::vector<int> neigh;
  if (use_partners) {
    const int jnum_ref = fx->npartner[i];
    if (jnum_ref <= 0) return;
    neigh.reserve(jnum_ref);
    for (int jj = 0; jj < jnum_ref; jj++) {
      const tagint jtag = fx->partner[i][jj];
      if (jtag == 0) continue;
      const int j = atom->map(jtag);
      if (j < 0) continue;
      neigh.push_back(j);
    }
    if (neigh.empty()) return;
  } else {
    int *jlist = list->firstneigh[i];
    const int jnum = list->numneigh[i];
    if (!jlist || jnum <= 0) return;
    neigh.reserve(jnum);
    for (int jj = 0; jj < jnum; jj++) neigh.push_back(jlist[jj] & NEIGHMASK);
  }

  std::sort(neigh.begin(), neigh.end(),
            [&](int a, int b) { return tag[a] < tag[b]; });

  double A[3][3] = {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}};
  double Bm[3][3] = {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}};

  // Build using ALL neighbors (including ghosts)
  for (int jj = 0; jj < (int)neigh.size(); jj++) {
    const int j = neigh[jj];
    const int jtype = type[j];

    const double local_cut2 = cutsq[itype][jtype];

    const double rij[3] = {x[j][0] - xi[0], x[j][1] - xi[1], x[j][2] - xi[2]};
    const double rsq = rij[0] * rij[0] + rij[1] * rij[1] + rij[2] * rij[2];
    if (rsq > local_cut2) continue;

    double r0ij[3] = {r0[j][0] - r0[i][0], r0[j][1] - r0[i][1], r0[j][2] - r0[i][2]};
    if (domain->nonperiodic == 0) {
      const double bx = (have_L0 ? L0x : domain->xprd);
      const double by = (have_L0 ? L0y : domain->yprd);
      const double bz = (have_L0 ? L0z : domain->zprd);

      if (bx > 0.0) r0ij[0] -= bx * std::nearbyint(r0ij[0] / bx);
      if (by > 0.0) r0ij[1] -= by * std::nearbyint(r0ij[1] / by);
      if (bz > 0.0) r0ij[2] -= bz * std::nearbyint(r0ij[2] / bz);
    }

  
  
    for (int a = 0; a < 3; a++)
      for (int b = 0; b < 3; b++) {
        Bm[a][b] += r0ij[a] * r0ij[b];
        A[a][b] += r0ij[a] * rij[b];
      }
  }

  double Fm[3][3] = {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}};
  double Binv[3][3] = {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}};
  if (!solve3x3exactly(Bm, A, Fm, Binv)) return;

  compute_green_lagrange_E(Fm, E);
}

/* ---------------------------------------------------------------------- */
/* r0 helpers                                                             */
/* ---------------------------------------------------------------------- */

void PairSpinElastic::ensure_r0_storage()
{
  // Ensure r0 storage is large enough for current atom->nmax.
  const int nmax = atom->nmax;
  if (nmax_r0 < nmax) {
    nmax_r0 = nmax;
    memory->grow(r0, nmax_r0, 3, "pair/spin/elastic:r0");
  }
}

static FixStoreR0 *find_store_r0_fix(LAMMPS *lmp)
{
  // Locate fix store/r0 by style (not by fix ID).
  Modify *modify = lmp->modify;

  // Find the fix by STYLE (store/r0), not by ID.
  for (int i = 0; i < modify->nfix; i++) {
    Fix *f = modify->fix[i];
    if (f && f->style && strcmp(f->style, "store/r0") == 0) {
      return dynamic_cast<FixStoreR0 *>(f);
    }
  }

  return nullptr;
}

void PairSpinElastic::sync_r0_local_from_fix()
{
  // Copy r0 from fix store/r0 for locals and forward-comm to ghosts.
  // This keeps reference positions consistent across MPI ranks.
  ensure_r0_storage();

  FixStoreR0 *fx = find_store_r0_fix(lmp);
  if (!fx) {
    error->all(FLERR,
               "spin/elastic: could not find fix store/r0. Add:\n"
               "  fix R0 all store/r0 once\n"
               "  run 0\n"
               "before running.");
  }


  double **r0fix = fx->array_atom;
  if (!r0fix) error->all(FLERR, "spin/elastic: store/r0 fix has null array_atom");


  const int nlocal = atom->nlocal;
  for (int i = 0; i < nlocal; i++) {
    r0[i][0] = r0fix[i][0];
    r0[i][1] = r0fix[i][1];
    r0[i][2] = r0fix[i][2];
  }

  if (atom->nghost > 0) comm->forward_comm(this);
  r0_valid = 1;
}

int PairSpinElastic::pack_forward_comm(int n, int *list, double *buf, int /*pbc_flag*/,
                                       int * /*pbc*/)
{
  // Pack r0 for forward communication to ghost atoms.
  int m = 0;
  for (int i = 0; i < n; i++) {
    int j = list[i];
    buf[m++] = r0[j][0];
    buf[m++] = r0[j][1];
    buf[m++] = r0[j][2];
  }
  return m;
}

void PairSpinElastic::unpack_forward_comm(int n, int first, double *buf)
{
  // Unpack r0 values received for ghost atoms.
  int m = 0;
  for (int i = 0; i < n; i++) {
    int j = first + i;
    r0[j][0] = buf[m++];
    r0[j][1] = buf[m++];
    r0[j][2] = buf[m++];
  }
}

/* ---------------------------------------------------------------------- */
/* Linear algebra / strain                                                */
/* ---------------------------------------------------------------------- */

bool PairSpinElastic::solve3x3exactly(const double b[3][3], const double a[3][3], double F[3][3],
                                     double b_inv[3][3]) const
{
  // Solve F = B^{-1} A for 3x3 matrices.
  // Apply adaptive diagonal regularization; return false if B is singular.
  static int warned_illcond = 0;
  static int warn_count = 0;
  static bigint last_warn_step = -1;

  // If B is exactly zero (no neighbors within cutoff), skip coupling.
  double norm_raw = 0.0;
  for (int i = 0; i < 3; i++)
    for (int j = 0; j < 3; j++) norm_raw += b[i][j] * b[i][j];
  norm_raw = std::sqrt(norm_raw);
  if (norm_raw == 0.0) return false;

  const double tol = 1e-12;
  const double tr = (b[0][0] + b[1][1] + b[2][2]) / 3.0;
  const double base_reg = tol * (std::fabs(tr) > 1.0 ? std::fabs(tr) : 1.0);
  const double reg_factors[3] = {1.0, 10.0, 100.0};

  double last_det = 0.0;
  double last_norm = 0.0;
  double last_reg = 0.0;

  for (int attempt = 0; attempt < 3; attempt++) {
    const double reg = base_reg * reg_factors[attempt];
    last_reg = reg;

    double Bm[3][3] = {{b[0][0] + reg, b[0][1], b[0][2]},
                       {b[1][0], b[1][1] + reg, b[1][2]},
                       {b[2][0], b[2][1], b[2][2] + reg}};

    const double det = Bm[0][0] * (Bm[1][1] * Bm[2][2] - Bm[1][2] * Bm[2][1]) -
                       Bm[0][1] * (Bm[1][0] * Bm[2][2] - Bm[1][2] * Bm[2][0]) +
                       Bm[0][2] * (Bm[1][0] * Bm[2][1] - Bm[1][1] * Bm[2][0]);

    double norm = 0.0;
    for (int i = 0; i < 3; i++)
      for (int j = 0; j < 3; j++) norm += Bm[i][j] * Bm[i][j];
    norm = std::sqrt(norm);

    last_det = det;
    last_norm = norm;

    const double scale = (norm > 1.0 ? norm : 1.0);
    const double det_warn = 1.0e-12 * scale * scale * scale;
    if (!warned_illcond && attempt == 0 && comm->me == 0 && std::fabs(det) < det_warn) {
      error->warning(FLERR,
                     "spin/elastic: ill-conditioned B matrix (det={:.3e}, |B|={:.3e}) at step {}. "
                     "Consider increasing cutoff or neighbor count.",
                     det, norm, update->ntimestep);
      warned_illcond = 1;
    }

    const double det_min = 1.0e-30 * scale * scale * scale;
    if (std::fabs(det) < det_min) continue;

    const double inv_det = 1.0 / det;

    b_inv[0][0] = (Bm[1][1] * Bm[2][2] - Bm[2][1] * Bm[1][2]) * inv_det;
    b_inv[0][1] = (Bm[0][2] * Bm[2][1] - Bm[0][1] * Bm[2][2]) * inv_det;
    b_inv[0][2] = (Bm[0][1] * Bm[1][2] - Bm[0][2] * Bm[1][1]) * inv_det;

    b_inv[1][0] = (Bm[1][2] * Bm[2][0] - Bm[1][0] * Bm[2][2]) * inv_det;
    b_inv[1][1] = (Bm[0][0] * Bm[2][2] - Bm[0][2] * Bm[2][0]) * inv_det;
    b_inv[1][2] = (Bm[0][2] * Bm[1][0] - Bm[0][0] * Bm[1][2]) * inv_det;

    b_inv[2][0] = (Bm[1][0] * Bm[2][1] - Bm[1][1] * Bm[2][0]) * inv_det;
    b_inv[2][1] = (Bm[0][1] * Bm[2][0] - Bm[0][0] * Bm[2][1]) * inv_det;
    b_inv[2][2] = (Bm[0][0] * Bm[1][1] - Bm[0][1] * Bm[1][0]) * inv_det;

    // F = B^{-1} A
    for (int i = 0; i < 3; i++)
      for (int j = 0; j < 3; j++) {
        F[i][j] = 0.0;
        for (int k = 0; k < 3; k++) F[i][j] += b_inv[i][k] * a[k][j];
      }

    return true;
  }

  if (comm->me == 0) {
    const bigint step = update->ntimestep;
    if (warn_count < 5 || step - last_warn_step >= 10000) {
      error->warning(FLERR,
                     "spin/elastic: singular B matrix even after regularization (det={:.3e}, |B|={:.3e}, reg={:.3e}) "
                     "at step {}. Magnetoelastic coupling skipped for some atoms.",
                     last_det, last_norm, last_reg, step);
      last_warn_step = step;
      warn_count++;
    }
  }

  return false;
}

void PairSpinElastic::compute_green_lagrange_E(const double F[3][3], double E[3][3]) const
{
  // Compute Green-Lagrange strain E = 1/2 (F^T F - I).
  double C[3][3] = {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}};
  for (int m = 0; m < 3; m++)
    for (int n = 0; n < 3; n++) {
      double s = 0.0;
      for (int p = 0; p < 3; p++) s += F[p][m] * F[p][n];
      C[m][n] = s;
    }

  for (int m = 0; m < 3; m++)
    for (int n = 0; n < 3; n++) E[m][n] = 0.5 * (C[m][n] - (m == n ? 1.0 : 0.0));
}

/* ---------------------------------------------------------------------- */
/* Magnetoelastic energy and spin force                                   */
/* ---------------------------------------------------------------------- */

double PairSpinElastic::elastic_energy_from_E(int itype, const double E[3][3], const double si[3]) const
{
  // Magnetoelastic energy density based on deviatoric strain and spin direction.
  // Note: Energy uses melastic_scale_mech for consistency with mechanical forces (dE/dH)
  const double b1 = b1_mech[itype][itype] * melastic_scale_mech;
  const double b2 = b2_mech[itype][itype] * melastic_scale_mech;

  const double skx = si[0] * n1x + si[1] * n1y + si[2] * n1z;
  const double sky = si[0] * n2x + si[1] * n2y + si[2] * n2z;
  const double skz = si[0] * n3x + si[1] * n3y + si[2] * n3z;

  const double skx2 = skx * skx;
  const double sky2 = sky * sky;
  const double skz2 = skz * skz;

  const double trE = (E[0][0] + E[1][1] + E[2][2]) / 3.0;
  const double Exx = E[0][0] - trE;
  const double Eyy = E[1][1] - trE;
  const double Ezz = E[2][2] - trE;

  double e = 0.0;
  e += b1 * (skx2 * Exx + sky2 * Eyy + skz2 * Ezz);
  e += 2.0 * b2 * (skx * sky * E[0][1] + skx * skz * E[0][2] + sky * skz * E[1][2]);
  return e;
}

void PairSpinElastic::elastic_spin_force_from_E(int itype, const double E[3][3], const double si[3],
                                                double fmi[3]) const
{
  // Spin "force" (torque-like) from derivative of magnetoelastic energy.
  // Scaling is consistent with elastic_energy_from_E for thermodynamic consistency.
  const double b1 = b1_mag[itype][itype] * melastic_scale_mech;
  const double b2 = b2_mag[itype][itype] * melastic_scale_mech;

  const double skx = si[0] * n1x + si[1] * n1y + si[2] * n1z;
  const double sky = si[0] * n2x + si[1] * n2y + si[2] * n2z;
  const double skz = si[0] * n3x + si[1] * n3y + si[2] * n3z;

  const double trE = (E[0][0] + E[1][1] + E[2][2]) / 3.0;
  const double Exx = E[0][0] - trE;
  const double Eyy = E[1][1] - trE;
  const double Ezz = E[2][2] - trE;

  const double dH_dskx = b1 * (2.0 * skx * Exx) + 2.0 * b2 * (sky * E[0][1] + skz * E[0][2]);
  const double dH_dsky = b1 * (2.0 * sky * Eyy) + 2.0 * b2 * (skx * E[0][1] + skz * E[1][2]);
  const double dH_dskz = b1 * (2.0 * skz * Ezz) + 2.0 * b2 * (skx * E[0][2] + sky * E[1][2]);

  fmi[0] += (dH_dskx * n1x + dH_dsky * n2x + dH_dskz * n3x);
  fmi[1] += (dH_dskx * n1y + dH_dsky * n2y + dH_dskz * n3y);
  fmi[2] += (dH_dskx * n1z + dH_dsky * n2z + dH_dskz * n3z);
}

/* ---------------------------------------------------------------------- */
/* Analytic derivative dE/dx_j                                            */
/* ---------------------------------------------------------------------- */

void PairSpinElastic::dE_dxj(const double r0_ij[3], const double Binv[3][3], const double F[3][3],
                            double dE[3][3][3]) const
{
  // Analytic derivative of strain tensor with respect to neighbor position x_j.
  // Used to convert dE into mechanical forces.
  // q = Binv * r0
  double q[3] = {0.0, 0.0, 0.0};
  for (int m = 0; m < 3; m++)
    for (int p = 0; p < 3; p++) q[m] += Binv[m][p] * r0_ij[p];

  // w = q^T F
  double w[3] = {0.0, 0.0, 0.0};
  for (int n = 0; n < 3; n++)
    for (int m = 0; m < 3; m++) w[n] += q[m] * F[m][n];

  for (int m = 0; m < 3; m++)
    for (int n = 0; n < 3; n++)
      for (int c = 0; c < 3; c++)
        dE[m][n][c] = 0.5 * ((m == c ? w[n] : 0.0) + (n == c ? w[m] : 0.0));
}

void PairSpinElastic::dHdE_matrix(int itype, const double si[3], double de_dE[3][3]) const
{
  // Compute dH/dE for the magnetoelastic energy (used in force chain rule).
  const double b1 = b1_mech[itype][itype] * melastic_scale_mech;
  const double b2 = b2_mech[itype][itype] * melastic_scale_mech;

  const double skx = si[0] * n1x + si[1] * n1y + si[2] * n1z;
  const double sky = si[0] * n2x + si[1] * n2y + si[2] * n2z;
  const double skz = si[0] * n3x + si[1] * n3y + si[2] * n3z;

  const double s2 = skx * skx + sky * sky + skz * skz;

  for (int a = 0; a < 3; a++)
    for (int b = 0; b < 3; b++) de_dE[a][b] = 0.0;

  // Diagonal deviatoric terms
  de_dE[0][0] = b1 * (skx * skx - s2 / 3.0);
  de_dE[1][1] = b1 * (sky * sky - s2 / 3.0);
  de_dE[2][2] = b1 * (skz * skz - s2 / 3.0);

  // Off-diagonal terms (restore factor of 2 consistent with E_me = ... + 2*b2*...).
  const double dxy = 2.0 * b2 * (skx * sky);
  const double dxz = 2.0 * b2 * (skx * skz);
  const double dyz = 2.0 * b2 * (sky * skz);

  de_dE[0][1] = de_dE[1][0] = dxy;
  de_dE[0][2] = de_dE[2][0] = dxz;
  de_dE[1][2] = de_dE[2][1] = dyz;
}

/* ---------------------------------------------------------------------- */

void PairSpinElastic::allocate()
{
  // Allocate per-type arrays for parameters and cutoffs.
  allocated = 1;

  const int n = atom->ntypes;

  memory->create(setflag, n + 1, n + 1, "pair:setflag");
  for (int i = 1; i <= n; i++)
    for (int j = i; j <= n; j++) setflag[i][j] = 0;

  memory->create(cut_spin_elastic, n + 1, n + 1, "pair/spin/elastic:cut");
  memory->create(b1_mag, n + 1, n + 1, "pair/spin/elastic:b1_mag");
  memory->create(b2_mag, n + 1, n + 1, "pair/spin/elastic:b2_mag");
  memory->create(b1_mech, n + 1, n + 1, "pair/spin/elastic:b1_mech");
  memory->create(b2_mech, n + 1, n + 1, "pair/spin/elastic:b2_mech");
  memory->create(cutsq, n + 1, n + 1, "pair:cutsq");

  r0 = nullptr;
  nmax_r0 = 0;

  emag = nullptr;
  nlocal_max = 0;

  r0_by_tag.clear();
  natoms_r0 = 0;
  max_tag_r0 = 0;
}

/* ---------------------------------------------------------------------- */
/* Restart I/O (kept as you provided)                                     */
/* ---------------------------------------------------------------------- */

void PairSpinElastic::write_restart(FILE *fp)
{
  // Write per-type parameters to restart file.
  write_restart_settings(fp);

  for (int i = 1; i <= atom->ntypes; i++)
    for (int j = i; j <= atom->ntypes; j++) {
      fwrite(&setflag[i][j], sizeof(int), 1, fp);
      if (setflag[i][j]) {
        fwrite(&b1_mag[i][j], sizeof(double), 1, fp);
        fwrite(&b2_mag[i][j], sizeof(double), 1, fp);
        fwrite(&b1_mech[i][j], sizeof(double), 1, fp);
        fwrite(&b2_mech[i][j], sizeof(double), 1, fp);
        fwrite(&cut_spin_elastic[i][j], sizeof(double), 1, fp);
      }
    }
}

void PairSpinElastic::read_restart(FILE *fp)
{
  // Read per-type parameters from restart file and broadcast to all ranks.
  read_restart_settings(fp);
  allocate();

  const int me = comm->me;

  for (int i = 1; i <= atom->ntypes; i++)
    for (int j = i; j <= atom->ntypes; j++) {
      if (me == 0) utils::sfread(FLERR, &setflag[i][j], sizeof(int), 1, fp, nullptr, error);
      MPI_Bcast(&setflag[i][j], 1, MPI_INT, 0, world);

      if (setflag[i][j]) {
        if (me == 0) {
          utils::sfread(FLERR, &b1_mag[i][j], sizeof(double), 1, fp, nullptr, error);
          utils::sfread(FLERR, &b2_mag[i][j], sizeof(double), 1, fp, nullptr, error);
          utils::sfread(FLERR, &b1_mech[i][j], sizeof(double), 1, fp, nullptr, error);
          utils::sfread(FLERR, &b2_mech[i][j], sizeof(double), 1, fp, nullptr, error);
          utils::sfread(FLERR, &cut_spin_elastic[i][j], sizeof(double), 1, fp, nullptr, error);
        }
        MPI_Bcast(&b1_mag[i][j], 1, MPI_DOUBLE, 0, world);
        MPI_Bcast(&b2_mag[i][j], 1, MPI_DOUBLE, 0, world);
        MPI_Bcast(&b1_mech[i][j], 1, MPI_DOUBLE, 0, world);
        MPI_Bcast(&b2_mech[i][j], 1, MPI_DOUBLE, 0, world);
        MPI_Bcast(&cut_spin_elastic[i][j], 1, MPI_DOUBLE, 0, world);
      }
    }

  r0_valid = 0;
  r0_by_tag.clear();
  natoms_r0 = 0;
  max_tag_r0 = 0;
}

void PairSpinElastic::write_restart_settings(FILE *fp)
{
  // Write global settings for this pair style.
  fwrite(&cut_spin_elastic_global, sizeof(double), 1, fp);
  fwrite(&offset_flag, sizeof(int), 1, fp);
  fwrite(&mix_flag, sizeof(int), 1, fp);

  fwrite(&r0_mode, sizeof(int), 1, fp);

  int len = (int)r0_filename.size();
  fwrite(&len, sizeof(int), 1, fp);
  if (len) fwrite(r0_filename.c_str(), sizeof(char), len, fp);
}

void PairSpinElastic::read_restart_settings(FILE *fp)
{
  // Read global settings for this pair style and broadcast to all ranks.
  if (comm->me == 0) {
    utils::sfread(FLERR, &cut_spin_elastic_global, sizeof(double), 1, fp, nullptr, error);
    utils::sfread(FLERR, &offset_flag, sizeof(int), 1, fp, nullptr, error);
    utils::sfread(FLERR, &mix_flag, sizeof(int), 1, fp, nullptr, error);
    utils::sfread(FLERR, &r0_mode, sizeof(int), 1, fp, nullptr, error);

    int len = 0;
    utils::sfread(FLERR, &len, sizeof(int), 1, fp, nullptr, error);
    r0_filename.clear();
    if (len > 0) {
      std::vector<char> buf(len + 1, 0);
      utils::sfread(FLERR, buf.data(), sizeof(char), len, fp, nullptr, error);
      r0_filename.assign(buf.data(), len);
    }
  }

  MPI_Bcast(&cut_spin_elastic_global, 1, MPI_DOUBLE, 0, world);
  MPI_Bcast(&offset_flag, 1, MPI_INT, 0, world);
  MPI_Bcast(&mix_flag, 1, MPI_INT, 0, world);
  MPI_Bcast(&r0_mode, 1, MPI_INT, 0, world);

  int len = (int)r0_filename.size();
  MPI_Bcast(&len, 1, MPI_INT, 0, world);
  if (comm->me != 0) r0_filename.resize(len);
  if (len) MPI_Bcast(&r0_filename[0], len, MPI_CHAR, 0, world);

  r0_valid = 0;
  r0_by_tag.clear();
  natoms_r0 = 0;
  max_tag_r0 = 0;
}
