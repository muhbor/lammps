// clang-format off
/* ----------------------------------------------------------------------
   LAMMPS - Large-scale Atomic/Molecular Massively Parallel Simulator
   https://www.lammps.org/
------------------------------------------------------------------------- */
// clang-format on

#include "pair_spin_dipole_cut.h"

#include "atom.h"
#include "comm.h"
#include "domain.h"
#include "error.h"
#include "force.h"
#include "info.h"
#include "math_const.h"
#include "memory.h"
#include "modify.h"
#include "neigh_list.h"
#include "utils.h"

#include "fix.h"

#include <cmath>
#include <cstring>

using namespace LAMMPS_NS;
using namespace MathConst;

/* ---------------------------------------------------------------------- */

PairSpinDipoleCut::PairSpinDipoleCut(LAMMPS *lmp) : PairSpin(lmp)
{
  spinflag = 1;

  hbar = force->hplanck/MY_2PI;                 // eV/(rad.THz)
  mub = 9.274e-4;                               // in A.Ang^2
  mu_0 = 784.15;                                // in eV/Ang/A^2
  mub2mu0 = mub * mub * mu_0 / (4.0*MY_PI);     // in eV.Ang^3
  mub2mu0hbinv = mub2mu0 / hbar;                // in rad.THz

  // r0 reference geometry
  r0 = nullptr;
  nmax_r0 = 0;
  r0_valid = 0;

  L0x = L0y = L0z = 0.0;
  have_L0 = 0;

  // default behavior (matches previous implementation):
  // - use reference geometry (r0)
  // - no mechanical forces
  use_r0 = 1;
  mech_flag = 0;

  // we forward-comm 3 doubles per atom (r0x,r0y,r0z)
  comm_forward = 3;
}

/* ---------------------------------------------------------------------- */

PairSpinDipoleCut::~PairSpinDipoleCut()
{
  if (allocated) {
    memory->destroy(setflag);
    memory->destroy(cut_spin_long);
    memory->destroy(cutsq);
    memory->destroy(emag);
  }
  if (r0) memory->destroy(r0);
}

/* ---------------------------------------------------------------------- */

void PairSpinDipoleCut::settings(int narg, char **arg)
{
  if (narg < 1) error->all(FLERR,"Incorrect args in pair_style command");

  // keep base spin checks (units) without enforcing narg count
  PairSpin::settings(1,arg);

  cut_spin_long_global = utils::numeric(FLERR,arg[0],false,lmp);

  // reset to defaults for each pair_style call
  use_r0 = 1;
  mech_flag = 0;

  // optional keywords:
  //   r0 yes|no    -> use reference geometry from fix store/r0
  //   mech yes|no  -> enable/disable mechanical forces
  int iarg = 1;
  while (iarg < narg) {
    if (strcmp(arg[iarg],"r0") == 0 || strcmp(arg[iarg],"reference") == 0) {
      if (iarg + 1 >= narg) error->all(FLERR,"Incorrect args in pair_style command");
      use_r0 = utils::logical(FLERR,arg[iarg+1],false,lmp);
      iarg += 2;
    } else if (strcmp(arg[iarg],"mech") == 0) {
      if (iarg + 1 >= narg) error->all(FLERR,"Incorrect args in pair_style command");
      mech_flag = utils::logical(FLERR,arg[iarg+1],false,lmp);
      iarg += 2;
    } else {
      error->all(FLERR,"Incorrect args in pair_style command");
    }
  }

  // mechanical forces are not physically consistent with r0-geometry
  if (use_r0 && mech_flag) {
    error->warning(FLERR,
                   "spin/dipole/cut: mech=yes with r0=yes is not physically consistent. "
                   "Disabling mechanical forces.");
    mech_flag = 0;
  }

  // reset cutoffs that have been explicitly set
  if (allocated) {
    for (int i = 1; i <= atom->ntypes; i++) {
      for (int j = i+1; j <= atom->ntypes; j++) {
        if (setflag[i][j]) cut_spin_long[i][j] = cut_spin_long_global;
      }
    }
  }
}

/* ---------------------------------------------------------------------- */

void PairSpinDipoleCut::coeff(int narg, char **arg)
{
  if (!allocated) allocate();

  if (narg != 3)
    error->all(FLERR,"Incorrect args in pair_style command");

  int ilo,ihi,jlo,jhi;
  utils::bounds(FLERR,arg[0],1,atom->ntypes,ilo,ihi,error);
  utils::bounds(FLERR,arg[1],1,atom->ntypes,jlo,jhi,error);

  double spin_long_cut_one = utils::numeric(FLERR,arg[2],false,lmp);

  int count = 0;
  for (int i = ilo; i <= ihi; i++) {
    for (int j = MAX(jlo,i); j <= jhi; j++) {
      setflag[i][j] = 1;
      cut_spin_long[i][j] = spin_long_cut_one;
      count++;
    }
  }

  if (count == 0)
    error->all(FLERR,"Incorrect args for pair coefficients" + utils::errorurl(21));
}

/* ---------------------------------------------------------------------- */

double PairSpinDipoleCut::init_one(int i, int j)
{
  if (setflag[i][j] == 0)
    error->all(FLERR, Error::NOLASTLINE,
               "All pair coeffs are not set. Status\n" + Info::get_pair_coeff_status(lmp));

  cut_spin_long[j][i] = cut_spin_long[i][j];
  return cut_spin_long_global;
}

/* ---------------------------------------------------------------------- */

void *PairSpinDipoleCut::extract(const char *str, int &dim)
{
  if (strcmp(str,"cut") == 0) {
    dim = 0;
    return (void *) &cut_spin_long_global;
  } else if (strcmp(str,"cut_coul") == 0) {
    dim = 0;
    return (void *) &cut_spin_long_global;
  } else if (strcmp(str,"ewald_order") == 0) {
    ewald_order = 0;
    ewald_order |= 1<<1;
    ewald_order |= 1<<3;
    dim = 0;
    return (void *) &ewald_order;
  } else if (strcmp(str,"ewald_mix") == 0) {
    dim = 0;
    return (void *) &mix_flag;
  }
  return nullptr;
}

/* ---------------------------------------------------------------------- */
/* init_style: capture reference box once + ensure r0 exists              */
/* ---------------------------------------------------------------------- */

void PairSpinDipoleCut::init_style()
{
  PairSpin::init_style();

  if (use_r0) {
    // Capture reference box lengths ONCE (used for MIC on r0 separations)
    if (!have_L0) {
      L0x = domain->xprd;
      L0y = domain->yprd;
      L0z = domain->zprd;
      have_L0 = 1;
    }

    // Make sure r0 is available before running
    ensure_r0_storage();
    r0_valid = 0;
    // NOTE: do not call sync here; fix store/r0 may not have populated array_atom
    // until after its setup() on run 0. We sync lazily in compute().
  }
}

/* ---------------------------------------------------------------------- */
/* r0 helpers                                                             */
/* ---------------------------------------------------------------------- */

void PairSpinDipoleCut::ensure_r0_storage()
{
  const int nmax = atom->nmax;
  if (nmax_r0 < nmax) {
    nmax_r0 = nmax;
    memory->grow(r0, nmax_r0, 3, "pair/spin/dipole/cut:r0");
  }
}

static Fix *find_store_r0_fix(LAMMPS *lmp)
{
  Modify *modify = lmp->modify;
  for (int i = 0; i < modify->nfix; i++) {
    Fix *fx = modify->fix[i];
    if (!fx) continue;
    if (strcmp(fx->style, "store/r0") != 0) continue;
    if (fx->peratom_flag == 0) continue;
    if (fx->size_peratom_cols < 3) continue;
    return fx;
  }
  return nullptr;
}

void PairSpinDipoleCut::sync_r0_local_from_fix()
{
  if (!use_r0) return;
  ensure_r0_storage();

  Fix *fx = find_store_r0_fix(lmp);
  if (!fx) {
    error->all(FLERR,
      "spin/dipole/cut (r0-geometry): could not find fix store/r0. Add:\n"
      "  fix R0 all store/r0 once\n"
      "  run 0\n"
      "before running.");
  }

  double **r0fix = fx->array_atom;
  if (!r0fix) error->all(FLERR, "spin/dipole/cut: store/r0 fix has null array_atom");

  const int nlocal = atom->nlocal;
  for (int i = 0; i < nlocal; i++) {
    r0[i][0] = r0fix[i][0];
    r0[i][1] = r0fix[i][1];
    r0[i][2] = r0fix[i][2];
  }

  if (atom->nghost > 0) comm->forward_comm(this);
  r0_valid = 1;
}

int PairSpinDipoleCut::pack_forward_comm(int n, int *list_in, double *buf, int, int *)
{
  int m = 0;
  for (int ii = 0; ii < n; ii++) {
    const int i = list_in[ii];
    buf[m++] = r0[i][0];
    buf[m++] = r0[i][1];
    buf[m++] = r0[i][2];
  }
  return m;
}

void PairSpinDipoleCut::unpack_forward_comm(int n, int first, double *buf)
{
  int m = 0;
  for (int i = first; i < first + n; i++) {
    r0[i][0] = buf[m++];
    r0[i][1] = buf[m++];
    r0[i][2] = buf[m++];
  }
}

/* ---------------------------------------------------------------------- */

void PairSpinDipoleCut::compute(int eflag, int vflag)
{
  int i,j,ii,jj,inum,jnum,itype,jtype;
  int *ilist,*jlist,*numneigh,**firstneigh;
  double rinv,r2inv,r3inv,rsq,local_cut2,evdwl,ecoul;
  double xi[3],delx,dely,delz;
  double r0i[3],r0ij[3],eij[3],spi[4],spj[4],fmi[3],fi[3];

  ev_init(eflag,vflag);

  evdwl = ecoul = 0.0;

  int *type = atom->type;
  int nlocal = atom->nlocal;
  double **x = atom->x;
  double **f = atom->f;
  double **fm = atom->fm;
  double **sp = atom->sp;

  inum = list->inum;
  ilist = list->ilist;
  numneigh = list->numneigh;
  firstneigh = list->firstneigh;

  if (nlocal_max < nlocal) {
    nlocal_max = nlocal;
    memory->grow(emag,nlocal_max,"pair/spin:emag");
  }

  // Refresh r0 each call (safe; ensures ghosts consistent) if enabled
  if (use_r0) sync_r0_local_from_fix();

  for (ii = 0; ii < inum; ii++) {
    i = ilist[ii];
    itype = type[i];

    xi[0] = x[i][0];
    xi[1] = x[i][1];
    xi[2] = x[i][2];
    if (use_r0) {
      r0i[0] = r0[i][0];
      r0i[1] = r0[i][1];
      r0i[2] = r0[i][2];
    }

    jlist = firstneigh[i];
    jnum = numneigh[i];

    spi[0] = sp[i][0];
    spi[1] = sp[i][1];
    spi[2] = sp[i][2];
    spi[3] = sp[i][3];

    emag[i] = 0.0;

    for (jj = 0; jj < jnum; jj++) {
      j = jlist[jj] & NEIGHMASK;
      jtype = type[j];

      spj[0] = sp[j][0];
      spj[1] = sp[j][1];
      spj[2] = sp[j][2];
      spj[3] = sp[j][3];

      evdwl = 0.0;
      fi[0] = fi[1] = fi[2] = 0.0;
      fmi[0] = fmi[1] = fmi[2] = 0.0;

      if (use_r0) {
        // --- reference separation for dipolar geometry ---
        r0ij[0] = r0[j][0] - r0i[0];
        r0ij[1] = r0[j][1] - r0i[1];
        r0ij[2] = r0[j][2] - r0i[2];

        // MIC using reference box (prevents "breathing reference")
        if (domain->nonperiodic == 0) {
          const double bx = (have_L0 ? L0x : domain->xprd);
          const double by = (have_L0 ? L0y : domain->yprd);
          const double bz = (have_L0 ? L0z : domain->zprd);

          if (bx > 0.0) r0ij[0] -= bx * std::nearbyint(r0ij[0] / bx);
          if (by > 0.0) r0ij[1] -= by * std::nearbyint(r0ij[1] / by);
          if (bz > 0.0) r0ij[2] -= bz * std::nearbyint(r0ij[2] / bz);
        }

        rsq = r0ij[0]*r0ij[0] + r0ij[1]*r0ij[1] + r0ij[2]*r0ij[2];
        if (rsq <= 0.0) continue;

        local_cut2 = cut_spin_long[itype][jtype]*cut_spin_long[itype][jtype];
        if (rsq >= local_cut2) continue;

        rinv = 1.0/std::sqrt(rsq);
        eij[0] = r0ij[0]*rinv;
        eij[1] = r0ij[1]*rinv;
        eij[2] = r0ij[2]*rinv;
      } else {
        delx = xi[0] - x[j][0];
        dely = xi[1] - x[j][1];
        delz = xi[2] - x[j][2];
        rsq = delx*delx + dely*dely + delz*delz;
        if (rsq <= 0.0) continue;

        local_cut2 = cut_spin_long[itype][jtype]*cut_spin_long[itype][jtype];
        if (rsq >= local_cut2) continue;

        rinv = 1.0/std::sqrt(rsq);
        eij[0] = -delx*rinv;
        eij[1] = -dely*rinv;
        eij[2] = -delz*rinv;
      }

      r2inv = 1.0/rsq;
      r3inv = r2inv*rinv;

      // dipolar interaction: spin torque/effective field
      compute_dipolar(i,j,eij,fmi,spi,spj,r3inv);

      if (lattice_flag && mech_flag && !use_r0) {
        compute_dipolar_mech(i,j,eij,fi,spi,spj,r2inv);
      }

      if (eflag) {
        // same as your original energy bookkeeping
        evdwl -= (spi[0]*fmi[0] + spi[1]*fmi[1] + spi[2]*fmi[2]);
        evdwl *= 0.5*hbar;
        emag[i] += evdwl;
      } else evdwl = 0.0;

      fm[i][0] += fmi[0];
      fm[i][1] += fmi[1];
      fm[i][2] += fmi[2];

      if (lattice_flag && mech_flag && !use_r0) {
        f[i][0] += fi[0];
        f[i][1] += fi[1];
        f[i][2] += fi[2];
        if (force->newton_pair || j < nlocal) {
          f[j][0] -= fi[0];
          f[j][1] -= fi[1];
          f[j][2] -= fi[2];
        }

        if (evflag) ev_tally_xyz(i,j,nlocal,force->newton_pair,
            evdwl,ecoul,fi[0],fi[1],fi[2],delx,dely,delz);
      }

      // No ev_tally_xyz: avoids virial + avoids pretending there are forces
      // If you need global dipolar energy in thermo, PairSpin’s mechanisms
      // typically already handle it via emag/eatom/global terms upstream.
    }
  }

  if (vflag_fdotr && lattice_flag && mech_flag && !use_r0) virial_fdotr_compute();
}

/* ---------------------------------------------------------------------- */

void PairSpinDipoleCut::compute_single_pair(int ii, double fmi[3])
{
  int j,jnum,itype,jtype,ntypes;
  int *jlist,*numneigh,**firstneigh;
  double rsq,rinv,r2inv,r3inv,local_cut2;
  double xi[3],delx,dely,delz;
  double r0i[3],r0ij[3],eij[3],spi[4],spj[4];

  int k,locflag;
  int *type = atom->type;
  double **sp = atom->sp;
  double **x = atom->x;

  numneigh = list->numneigh;
  firstneigh = list->firstneigh;

  itype = type[ii];
  ntypes = atom->ntypes;

  locflag = 0;
  k = 1;
  while (k <= ntypes) {
    if (k <= itype) {
      if (setflag[k][itype] == 1) { locflag = 1; break; }
      k++;
    } else if (k > itype) {
      if (setflag[itype][k] == 1) { locflag = 1; break; }
      k++;
    } else error->all(FLERR,"Wrong type number");
  }

  if (locflag == 1) {
    xi[0] = x[ii][0];
    xi[1] = x[ii][1];
    xi[2] = x[ii][2];
    if (use_r0) {
      // Refresh r0 (safe)
      sync_r0_local_from_fix();

      r0i[0] = r0[ii][0];
      r0i[1] = r0[ii][1];
      r0i[2] = r0[ii][2];
    }

    spi[0] = sp[ii][0];
    spi[1] = sp[ii][1];
    spi[2] = sp[ii][2];
    spi[3] = sp[ii][3];

    jlist = firstneigh[ii];
    jnum = numneigh[ii];

    for (int jj = 0; jj < jnum; jj++) {
      j = jlist[jj] & NEIGHMASK;
      jtype = type[j];

      spj[0] = sp[j][0];
      spj[1] = sp[j][1];
      spj[2] = sp[j][2];
      spj[3] = sp[j][3];

      if (use_r0) {
        r0ij[0] = r0[j][0] - r0i[0];
        r0ij[1] = r0[j][1] - r0i[1];
        r0ij[2] = r0[j][2] - r0i[2];

        if (domain->nonperiodic == 0) {
          const double bx = (have_L0 ? L0x : domain->xprd);
          const double by = (have_L0 ? L0y : domain->yprd);
          const double bz = (have_L0 ? L0z : domain->zprd);

          if (bx > 0.0) r0ij[0] -= bx * std::nearbyint(r0ij[0] / bx);
          if (by > 0.0) r0ij[1] -= by * std::nearbyint(r0ij[1] / by);
          if (bz > 0.0) r0ij[2] -= bz * std::nearbyint(r0ij[2] / bz);
        }

        rsq = r0ij[0]*r0ij[0] + r0ij[1]*r0ij[1] + r0ij[2]*r0ij[2];
        if (rsq <= 0.0) continue;

        local_cut2 = cut_spin_long[itype][jtype]*cut_spin_long[itype][jtype];
        if (rsq >= local_cut2) continue;

        rinv = 1.0/std::sqrt(rsq);
        eij[0] = r0ij[0]*rinv;
        eij[1] = r0ij[1]*rinv;
        eij[2] = r0ij[2]*rinv;
      } else {
        delx = xi[0] - x[j][0];
        dely = xi[1] - x[j][1];
        delz = xi[2] - x[j][2];
        rsq = delx*delx + dely*dely + delz*delz;
        if (rsq <= 0.0) continue;

        local_cut2 = cut_spin_long[itype][jtype]*cut_spin_long[itype][jtype];
        if (rsq >= local_cut2) continue;

        rinv = 1.0/std::sqrt(rsq);
        eij[0] = -delx*rinv;
        eij[1] = -dely*rinv;
        eij[2] = -delz*rinv;
      }

      r2inv = 1.0/rsq;
      r3inv = r2inv*rinv;

      compute_dipolar(ii,j,eij,fmi,spi,spj,r3inv);
    }
  }
}

/* ---------------------------------------------------------------------- */

void PairSpinDipoleCut::compute_dipolar(int /* i */, int /* j */, double eij[3],
    double fmi[3], double spi[4], double spj[4], double r3inv)
{
  double sjdotr;
  double gigjiri3,pre;

  sjdotr = spj[0]*eij[0] + spj[1]*eij[1] + spj[2]*eij[2];
  gigjiri3 = (spi[3] * spj[3])*r3inv;
  pre = mub2mu0hbinv * gigjiri3;

  fmi[0] += pre * (3.0 * sjdotr *eij[0] - spj[0]);
  fmi[1] += pre * (3.0 * sjdotr *eij[1] - spj[1]);
  fmi[2] += pre * (3.0 * sjdotr *eij[2] - spj[2]);
}

/* ---------------------------------------------------------------------- */

void PairSpinDipoleCut::compute_dipolar_mech(int /* i */, int /* j */, double eij[3],
    double fi[3], double spi[4], double spj[4], double r2inv)
{
  // Kept for compatibility, but NOT used by compute() in the r0-decoupled version.
  double sisj,sieij,sjeij;
  double gigjri4,bij,pre;

  gigjri4 = (spi[3] * spj[3])*r2inv*r2inv;
  sisj = spi[0]*spj[0] + spi[1]*spj[1] + spi[2]*spj[2];
  sieij = spi[0]*eij[0] + spi[1]*eij[1] + spi[2]*eij[2];
  sjeij = spj[0]*eij[0] + spj[1]*eij[1] + spj[2]*eij[2];

  bij = sisj - 5.0*sieij*sjeij;
  pre = 0.5*3.0*mub2mu0*gigjri4;

  fi[0] += pre * (eij[0] * bij + (sjeij*spi[0] + sieij*spj[0]));
  fi[1] += pre * (eij[1] * bij + (sjeij*spi[1] + sieij*spj[1]));
  fi[2] += pre * (eij[2] * bij + (sjeij*spi[2] + sieij*spj[2]));
}

/* ---------------------------------------------------------------------- */

void PairSpinDipoleCut::allocate()
{
  allocated = 1;
  int n = atom->ntypes;

  memory->create(setflag,n+1,n+1,"pair:setflag");
  for (int i = 1; i <= n; i++)
    for (int j = i; j <= n; j++)
      setflag[i][j] = 0;

  memory->create(cut_spin_long,n+1,n+1,"pair/spin/long:cut_spin_long");
  memory->create(cutsq,n+1,n+1,"pair/spin/long:cutsq");
}

/* ---------------------------------------------------------------------- */

void PairSpinDipoleCut::write_restart(FILE *fp)
{
  write_restart_settings(fp);

  for (int i = 1; i <= atom->ntypes; i++) {
    for (int j = i; j <= atom->ntypes; j++) {
      fwrite(&setflag[i][j],sizeof(int),1,fp);
      if (setflag[i][j]) {
        // FIX: this is a double, must write sizeof(double)
        fwrite(&cut_spin_long[i][j],sizeof(double),1,fp);
      }
    }
  }
}

/* ---------------------------------------------------------------------- */

void PairSpinDipoleCut::read_restart(FILE *fp)
{
  read_restart_settings(fp);
  allocate();

  int me = comm->me;
  for (int i = 1; i <= atom->ntypes; i++) {
    for (int j = i; j <= atom->ntypes; j++) {
      if (me == 0) utils::sfread(FLERR,&setflag[i][j],sizeof(int),1,fp,nullptr,error);
      MPI_Bcast(&setflag[i][j],1,MPI_INT,0,world);

      if (setflag[i][j]) {
        if (me == 0) {
          // FIX: this is a double, must read sizeof(double)
          utils::sfread(FLERR,&cut_spin_long[i][j],sizeof(double),1,fp,nullptr,error);
        }
        MPI_Bcast(&cut_spin_long[i][j],1,MPI_DOUBLE,0,world);
      }
    }
  }

  r0_valid = 0;
}

/* ---------------------------------------------------------------------- */

void PairSpinDipoleCut::write_restart_settings(FILE *fp)
{
  fwrite(&cut_spin_long_global,sizeof(double),1,fp);
  fwrite(&mix_flag,sizeof(int),1,fp);
  fwrite(&use_r0,sizeof(int),1,fp);
  fwrite(&mech_flag,sizeof(int),1,fp);
}

/* ---------------------------------------------------------------------- */

void PairSpinDipoleCut::read_restart_settings(FILE *fp)
{
  if (comm->me == 0) {
    utils::sfread(FLERR,&cut_spin_long_global,sizeof(double),1,fp,nullptr,error);
    utils::sfread(FLERR,&mix_flag,sizeof(int),1,fp,nullptr,error);
    utils::sfread(FLERR,&use_r0,sizeof(int),1,fp,nullptr,error);
    utils::sfread(FLERR,&mech_flag,sizeof(int),1,fp,nullptr,error);
  }
  MPI_Bcast(&cut_spin_long_global,1,MPI_DOUBLE,0,world);
  MPI_Bcast(&mix_flag,1,MPI_INT,0,world);
  MPI_Bcast(&use_r0,1,MPI_INT,0,world);
  MPI_Bcast(&mech_flag,1,MPI_INT,0,world);
}
