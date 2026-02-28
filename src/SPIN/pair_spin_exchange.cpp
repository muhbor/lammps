// clang-format off
/* ----------------------------------------------------------------------
   LAMMPS - Large-scale Atomic/Molecular Massively Parallel Simulator
   https://www.lammps.org/, Sandia National Laboratories
   LAMMPS development team: developers@lammps.org

   Copyright (2003) Sandia Corporation.  Under the terms of Contract
   DE-AC04-94AL85000 with Sandia Corporation, the U.S. Government retains
   certain rights in this software.  This software is distributed under
   the GNU General Public License.

   See the README file in the top-level LAMMPS directory.
------------------------------------------------------------------------- */

/* ------------------------------------------------------------------------
   Contributing authors: Julien Tranchida (SNL)
                         Aidan Thompson (SNL)

   Please cite the related publication:
   Tranchida, J., Plimpton, S. J., Thibaudeau, P., & Thompson, A. P. (2018).
   Massively parallel symplectic algorithm for coupled magnetic spin dynamics
   and molecular dynamics. Journal of Computational Physics.
------------------------------------------------------------------------- */

#include "pair_spin_exchange.h"

#include "atom.h"
#include "comm.h"
#include "domain.h"
#include "error.h"
#include "info.h"
#include "force.h"
#include "modify.h"
#include "memory.h"
#include "neigh_list.h"
#include "utils.h"

#include "fix.h"

#include <algorithm>   // NOTE: added for std::max  [CHANGE]
#include <cmath>
#include <cstring>

using namespace LAMMPS_NS;

static Fix *find_store_r0_fix(LAMMPS *lmp);

/* ---------------------------------------------------------------------- */

PairSpinExchange::PairSpinExchange(LAMMPS *lmp) :
  PairSpin(lmp)
{
  e_offset = 0;

  // Track max cutoff actually used by this pair style (important in hybrid/overlay)
  // [CHANGE]
  cut_spin_exchange_max = 0.0;

  // optional controls
  mech_flag = 1;
  use_r0 = 0;

  // r0 reference geometry
  r0 = nullptr;
  nmax_r0 = 0;
  r0_valid = 0;
  L0x = L0y = L0z = 0.0;
  have_L0 = 0;

  // forward-comm 3 doubles per atom (r0x,r0y,r0z) when r0 geometry is used
  comm_forward = 3;
}

/* ---------------------------------------------------------------------- */

PairSpinExchange::~PairSpinExchange()
{
  if (allocated) {
    memory->destroy(setflag);
    memory->destroy(cut_spin_exchange);
    memory->destroy(J1_mag);
    memory->destroy(J1_mech);
    memory->destroy(J2);
    memory->destroy(J3);
    memory->destroy(cutsq); // NOTE: currently unused, but keep destroy() if header allocates it
    memory->destroy(emag);
  }

  if (r0) memory->destroy(r0);
}

/* ---------------------------------------------------------------------- */
// recompute cut_spin_exchange_max from the per-type cutoff matrix [CHANGE]
void PairSpinExchange::update_cut_max()
{
  cut_spin_exchange_max = cut_spin_exchange_global;
  if (!allocated) return;

  const int n = atom->ntypes;
  for (int i = 1; i <= n; i++) {
    for (int j = 1; j <= n; j++) {
      if (setflag[i][j])
        cut_spin_exchange_max = std::max(cut_spin_exchange_max, cut_spin_exchange[i][j]);
    }
  }
}

/* ----------------------------------------------------------------------
   global settings
------------------------------------------------------------------------- */

void PairSpinExchange::settings(int narg, char **arg)
{
  if (narg < 1) error->all(FLERR, "Illegal pair_style command");

  // keep base spin checks (units) without enforcing narg count
  PairSpin::settings(1, arg);

  cut_spin_exchange_global = utils::numeric(FLERR, arg[0], false, lmp);

  // reset to defaults each time settings() is called
  use_r0 = 0;
  mech_flag = 1;

  // optional keywords:
  //   r0 yes|no    -> use reference geometry from fix store/r0 for exchange distance
  //   mech yes|no  -> enable/disable mechanical forces
  int iarg = 1;
  while (iarg < narg) {
    if (strcmp(arg[iarg], "r0") == 0 || strcmp(arg[iarg], "reference") == 0) {
      if (iarg + 1 >= narg) error->all(FLERR, "Illegal pair_style command");
      use_r0 = utils::logical(FLERR, arg[iarg + 1], false, lmp);
      iarg += 2;
    } else if (strcmp(arg[iarg], "mech") == 0) {
      if (iarg + 1 >= narg) error->all(FLERR, "Illegal pair_style command");
      mech_flag = utils::logical(FLERR, arg[iarg + 1], false, lmp);
      iarg += 2;
    } else {
      error->all(FLERR, "Illegal pair_style command");
    }
  }

  // mechanical forces are not physically consistent with r0-geometry
  if (use_r0 && mech_flag) {
    error->warning(FLERR,
                   "spin/exchange: mech=yes with r0=yes is not physically consistent. "
                   "Disabling mechanical forces.");
    mech_flag = 0;
  }

  r0_valid = 0;

  // reset cutoffs that have been explicitly set
  if (allocated) {
    for (int i = 1; i <= atom->ntypes; i++)
      for (int j = i+1; j <= atom->ntypes; j++)
        if (setflag[i][j]) {
          cut_spin_exchange[i][j] = cut_spin_exchange_global;
        }
  }

  update_cut_max(); // [CHANGE]
}

/* ---------------------------------------------------------------------- */

void PairSpinExchange::init_style()
{
  PairSpin::init_style();

  if (use_r0) {
    if (!have_L0) {
      L0x = domain->xprd;
      L0y = domain->yprd;
      L0z = domain->zprd;
      have_L0 = 1;
    }

    ensure_r0_storage();
    r0_valid = 0;
    // sync lazily in compute(); fix store/r0 may not be ready until run 0
  }
}

/* ----------------------------------------------------------------------
   set coeffs for one or more type spin pairs
------------------------------------------------------------------------- */

void PairSpinExchange::coeff(int narg, char **arg)
{
  if (!allocated) allocate();

  // check if args correct
  if (strcmp(arg[2],"exchange") != 0)
    error->all(FLERR,"Incorrect args for pair coefficients" + utils::errorurl(21));
  if ((narg != 7) && (narg != 9))
    error->all(FLERR,"Incorrect args for pair coefficients" + utils::errorurl(21));

  int ilo,ihi,jlo,jhi;
  utils::bounds(FLERR,arg[0],1,atom->ntypes,ilo,ihi,error);
  utils::bounds(FLERR,arg[1],1,atom->ntypes,jlo,jhi,error);

  // get exchange arguments from input command
  const double rc = utils::numeric(FLERR,arg[3],false,lmp);
  const double j1 = utils::numeric(FLERR,arg[4],false,lmp);
  const double j2 = utils::numeric(FLERR,arg[5],false,lmp);
  const double j3 = utils::numeric(FLERR,arg[6],false,lmp);

  // read energy offset flag if specified
  int iarg = 7;
  while (iarg < narg) {
    if (strcmp(arg[iarg],"offset") == 0) {
      e_offset = utils::logical(FLERR, arg[iarg+1], false, lmp);
      iarg += 2;
    } else error->all(FLERR,"Incorrect args for pair coefficients" + utils::errorurl(21));
  }

  int count = 0;
  for (int i = ilo; i <= ihi; i++) {
    for (int j = MAX(jlo,i); j <= jhi; j++) {
      cut_spin_exchange[i][j] = rc;
      J1_mag[i][j]  = j1/hbar;
      J1_mech[i][j] = j1;
      J2[i][j] = j2;
      J3[i][j] = j3;
      setflag[i][j] = 1;
      count++;
    }
  }

  if (count == 0) error->all(FLERR,"Incorrect args in pair_style command");

  update_cut_max(); // [CHANGE]
}

/* ----------------------------------------------------------------------
   init for one type pair i,j and corresponding j,i
------------------------------------------------------------------------- */

double PairSpinExchange::init_one(int i, int j)
{
  if (setflag[i][j] == 0)
    error->all(FLERR, Error::NOLASTLINE,
               "All pair coeffs are not set. Status\n" + Info::get_pair_coeff_status(lmp));

  J1_mag[j][i] = J1_mag[i][j];
  J1_mech[j][i] = J1_mech[i][j];
  J2[j][i] = J2[i][j];
  J3[j][i] = J3[i][j];
  cut_spin_exchange[j][i] = cut_spin_exchange[i][j];

  // IMPORTANT: return the actual per-type-pair cutoff (required by LAMMPS)
  // previously returned the global cutoff, which can break neighbor/build logic
  // in hybrid styles. [CHANGE]
  return cut_spin_exchange[i][j];
}

/* ----------------------------------------------------------------------
   extract the larger cutoff
------------------------------------------------------------------------- */

void *PairSpinExchange::extract(const char *str, int &dim)
{
  dim = 0;
  if (strcmp(str,"cut") == 0) {
    // Return max cutoff actually used by this pair style (important in hybrid/overlay)
    // [CHANGE]
    return (void *) &cut_spin_exchange_max;
  }
  return nullptr;
}

/* ---------------------------------------------------------------------- */

void PairSpinExchange::compute(int eflag, int vflag)
{
  int i,j,ii,jj,inum,jnum,itype,jtype;
  double evdwl, ecoul;
  double xi[3], eij[3];
  double delx,dely,delz;
  double spi[3], spj[3];
  double fi[3], fmi[3];
  double local_cut2;
  double rsq, inorm;
  int *ilist,*jlist,*numneigh,**firstneigh;

  evdwl = ecoul = 0.0;
  ev_init(eflag,vflag);

  double **x = atom->x;
  double **f = atom->f;
  double **fm = atom->fm;
  double **sp = atom->sp;
  int *type = atom->type;
  int nlocal = atom->nlocal;
  int newton_pair = force->newton_pair;

  inum = list->inum;
  ilist = list->ilist;
  numneigh = list->numneigh;
  firstneigh = list->firstneigh;

  const int do_mech = (lattice_flag && mech_flag && !use_r0);

  // checking size of emag
  if (nlocal_max < nlocal) {    // grow emag lists if necessary
    nlocal_max = nlocal;
    memory->grow(emag,nlocal_max,"pair/spin:emag");
  }

  // refresh reference geometry if requested
  if (use_r0) sync_r0_local_from_fix();

  // loop over atoms and their neighbors
  for (ii = 0; ii < inum; ii++) {
    i = ilist[ii];
    itype = type[i];

    jlist = firstneigh[i];
    jnum = numneigh[i];
    xi[0] = x[i][0];
    xi[1] = x[i][1];
    xi[2] = x[i][2];
    spi[0] = sp[i][0];
    spi[1] = sp[i][1];
    spi[2] = sp[i][2];
    emag[i] = 0.0;

    for (jj = 0; jj < jnum; jj++) {
      j = jlist[jj];
      j &= NEIGHMASK;
      jtype = type[j];

      spj[0] = sp[j][0];
      spj[1] = sp[j][1];
      spj[2] = sp[j][2];

      evdwl = 0.0;
      fi[0] = fi[1] = fi[2] = 0.0;
      fmi[0] = fmi[1] = fmi[2] = 0.0;

      delx = xi[0] - x[j][0];
      dely = xi[1] - x[j][1];
      delz = xi[2] - x[j][2];

      if (use_r0) {
        double dx = r0[i][0] - r0[j][0];
        double dy = r0[i][1] - r0[j][1];
        double dz = r0[i][2] - r0[j][2];
        if (domain->nonperiodic == 0) {
          const double bx = (have_L0 ? L0x : domain->xprd);
          const double by = (have_L0 ? L0y : domain->yprd);
          const double bz = (have_L0 ? L0z : domain->zprd);
          if (bx > 0.0) dx -= bx * std::nearbyint(dx / bx);
          if (by > 0.0) dy -= by * std::nearbyint(dy / by);
          if (bz > 0.0) dz -= bz * std::nearbyint(dz / bz);
        }
        rsq = dx * dx + dy * dy + dz * dz;
      } else {
        rsq = delx*delx + dely*dely + delz*delz;
      }

      // avoid divide-by-zero if pathological overlaps (defensive) [CHANGE]
      if (rsq == 0.0) continue;

      if (do_mech) {
        inorm = 1.0/sqrt(rsq);
        eij[0] = -inorm*delx;
        eij[1] = -inorm*dely;
        eij[2] = -inorm*delz;
      }

      local_cut2 = cut_spin_exchange[itype][jtype]*cut_spin_exchange[itype][jtype];

      if (rsq <= local_cut2) {
        compute_exchange(i,j,rsq,fmi,spj);

        if (do_mech)
          compute_exchange_mech(i,j,rsq,eij,fi,spi,spj);

        if (eflag) {
          evdwl -= compute_energy(i,j,rsq,spi,spj);
          emag[i] += evdwl;
        } else evdwl = 0.0;

        f[i][0] += fi[0];
        f[i][1] += fi[1];
        f[i][2] += fi[2];
        if (newton_pair || j < nlocal) {
          f[j][0] -= fi[0];
          f[j][1] -= fi[1];
          f[j][2] -= fi[2];
        }
        fm[i][0] += fmi[0];
        fm[i][1] += fmi[1];
        fm[i][2] += fmi[2];

        if (evflag) ev_tally_xyz(i,j,nlocal,newton_pair,
            evdwl,ecoul,fi[0],fi[1],fi[2],delx,dely,delz);
      }
    }
  }

  if (vflag_fdotr && do_mech) virial_fdotr_compute();
}

/* ----------------------------------------------------------------------
   update the pair interactions fmi acting on the spin ii
------------------------------------------------------------------------- */

void PairSpinExchange::compute_single_pair(int ii, double fmi[3])
{
  int *type = atom->type;
  double **x = atom->x;
  double **sp = atom->sp;
  double local_cut2;
  double xi[3];
  double delx,dely,delz;
  double spj[3];

  int j,jnum,itype,jtype,ntypes;
  int k,locflag;
  int *jlist,*numneigh,**firstneigh;

  double rsq;

  numneigh = list->numneigh;
  firstneigh = list->firstneigh;

  if (use_r0) sync_r0_local_from_fix();

  // check if interaction applies to type of ii
  itype = type[ii];
  ntypes = atom->ntypes;
  locflag = 0;
  k = 1;
  while (k <= ntypes) {
    if (k <= itype) {
      if (setflag[k][itype] == 1) {
        locflag =1;
        break;
      }
      k++;
    } else if (k > itype) {
      if (setflag[itype][k] == 1) {
        locflag =1;
        break;
      }
      k++;
    } else error->all(FLERR,"Wrong type number");
  }

  if (locflag == 1) {

    xi[0] = x[ii][0];
    xi[1] = x[ii][1];
    xi[2] = x[ii][2];

    jlist = firstneigh[ii];
    jnum = numneigh[ii];

    for (int jj = 0; jj < jnum; jj++) {

      j = jlist[jj];
      j &= NEIGHMASK;
      jtype = type[j];
      local_cut2 = cut_spin_exchange[itype][jtype]*cut_spin_exchange[itype][jtype];

      spj[0] = sp[j][0];
      spj[1] = sp[j][1];
      spj[2] = sp[j][2];

      delx = xi[0] - x[j][0];
      dely = xi[1] - x[j][1];
      delz = xi[2] - x[j][2];
      if (use_r0) {
        double dx = r0[ii][0] - r0[j][0];
        double dy = r0[ii][1] - r0[j][1];
        double dz = r0[ii][2] - r0[j][2];
        if (domain->nonperiodic == 0) {
          const double bx = (have_L0 ? L0x : domain->xprd);
          const double by = (have_L0 ? L0y : domain->yprd);
          const double bz = (have_L0 ? L0z : domain->zprd);
          if (bx > 0.0) dx -= bx * std::nearbyint(dx / bx);
          if (by > 0.0) dy -= by * std::nearbyint(dy / by);
          if (bz > 0.0) dz -= bz * std::nearbyint(dz / bz);
        }
        rsq = dx * dx + dy * dy + dz * dz;
      } else {
        rsq = delx*delx + dely*dely + delz*delz;
      }

      if (rsq == 0.0) continue; // defensive [CHANGE]

      if (rsq <= local_cut2) {
        compute_exchange(ii,j,rsq,fmi,spj);
      }
    }
  }
}

/* ----------------------------------------------------------------------
   compute exchange interaction between spins i and j
------------------------------------------------------------------------- */

void PairSpinExchange::compute_exchange(int i, int j, double rsq, double fmi[3], double spj[3])
{
  int *type = atom->type;
  int itype, jtype;
  double Jex, ra;
  itype = type[i];
  jtype = type[j];

  ra = rsq/J3[itype][jtype]/J3[itype][jtype];
  Jex = 4.0*J1_mag[itype][jtype]*ra;
  Jex *= (1.0-J2[itype][jtype]*ra);
  Jex *= exp(-ra);

  fmi[0] += Jex*spj[0];
  fmi[1] += Jex*spj[1];
  fmi[2] += Jex*spj[2];
}

/* ----------------------------------------------------------------------
   compute the mechanical force due to the exchange interaction between atom i and atom j
------------------------------------------------------------------------- */

void PairSpinExchange::compute_exchange_mech(int i, int j, double rsq,
    double eij[3], double fi[3],  double spi[3], double spj[3])
{
  int *type = atom->type;
  int itype, jtype;
  double Jex, Jex_mech, ra, sdots;
  double rr, iJ3;
  double fx, fy, fz;
  itype = type[i];
  jtype = type[j];

  Jex = J1_mech[itype][jtype];
  iJ3 = 1.0/(J3[itype][jtype]*J3[itype][jtype]);

  ra = rsq*iJ3;
  rr = sqrt(rsq)*iJ3;

  Jex_mech = 1.0-ra-J2[itype][jtype]*ra*(2.0-ra);
  Jex_mech *= 8.0*Jex*rr*exp(-ra);

  sdots = (spi[0]*spj[0]+spi[1]*spj[1]+spi[2]*spj[2]);

  fx = fy = fz = 0.0;
  if (e_offset == 1) { // set offset
    fx = Jex_mech*(sdots-1.0)*eij[0];
    fy = Jex_mech*(sdots-1.0)*eij[1];
    fz = Jex_mech*(sdots-1.0)*eij[2];
  } else if (e_offset == 0) { // no offset ("normal" calculation)
    fx =  Jex_mech*sdots*eij[0];
    fy =  Jex_mech*sdots*eij[1];
    fz =  Jex_mech*sdots*eij[2];
  } else error->all(FLERR,"Illegal option in pair exchange/biquadratic command");

  fi[0] -= 0.5*fx;
  fi[1] -= 0.5*fy;
  fi[2] -= 0.5*fz;
}

/* ----------------------------------------------------------------------
   compute energy of spin pair i and j
------------------------------------------------------------------------- */

double PairSpinExchange::compute_energy(int i, int j, double rsq, double spi[3], double spj[3])
{
  int *type = atom->type;
  int itype, jtype;
  double Jex, ra, sdots;
  double energy = 0.0;
  itype = type[i];
  jtype = type[j];

  Jex = J1_mech[itype][jtype];
  ra = rsq/J3[itype][jtype]/J3[itype][jtype];
  Jex = 4.0*Jex*ra;
  Jex *= (1.0-J2[itype][jtype]*ra);
  Jex *= exp(-ra);

  sdots = (spi[0]*spj[0]+spi[1]*spj[1]+spi[2]*spj[2]);

  if (e_offset == 1) { // set offset
    energy = 0.5*Jex*(sdots-1.0);
  } else if (e_offset == 0) { // no offset ("normal" calculation)
    energy = 0.5*Jex*sdots;
  } else error->all(FLERR,"Illegal option in pair exchange/biquadratic command");

  return energy;
}

/* ----------------------------------------------------------------------
   allocate all arrays
------------------------------------------------------------------------- */

void PairSpinExchange::allocate()
{
  allocated = 1;
  int n = atom->ntypes;

  memory->create(setflag,n+1,n+1,"pair:setflag");
  for (int i = 1; i <= n; i++)
    for (int j = i; j <= n; j++)
      setflag[i][j] = 0;

  memory->create(cut_spin_exchange,n+1,n+1,"pair/spin/exchange:cut_spin_exchange");
  memory->create(J1_mag,n+1,n+1,"pair/spin/exchange:J1_mag");
  memory->create(J1_mech,n+1,n+1,"pair/spin/exchange:J1_mech");
  memory->create(J2,n+1,n+1,"pair/spin/exchange:J2");
  memory->create(J3,n+1,n+1,"pair/spin/exchange:J3");
  memory->create(cutsq,n+1,n+1,"pair:cutsq"); // NOTE: not used, but kept if header expects it

  update_cut_max(); // [CHANGE]
}

/* ----------------------------------------------------------------------
   proc 0 writes to restart file
------------------------------------------------------------------------- */

void PairSpinExchange::write_restart(FILE *fp)
{
  write_restart_settings(fp);

  int i,j;
  for (i = 1; i <= atom->ntypes; i++) {
    for (j = i; j <= atom->ntypes; j++) {
      fwrite(&setflag[i][j],sizeof(int),1,fp);
      if (setflag[i][j]) {
        fwrite(&J1_mag[i][j],sizeof(double),1,fp);
        fwrite(&J1_mech[i][j],sizeof(double),1,fp);
        fwrite(&J2[i][j],sizeof(double),1,fp);
        fwrite(&J3[i][j],sizeof(double),1,fp);
        fwrite(&cut_spin_exchange[i][j],sizeof(double),1,fp);
      }
    }
  }
}

/* ----------------------------------------------------------------------
   proc 0 reads from restart file, bcasts
------------------------------------------------------------------------- */

void PairSpinExchange::read_restart(FILE *fp)
{
  read_restart_settings(fp);

  allocate();

  int i,j;
  int me = comm->me;
  for (i = 1; i <= atom->ntypes; i++) {
    for (j = i; j <= atom->ntypes; j++) {
      if (me == 0) utils::sfread(FLERR,&setflag[i][j],sizeof(int),1,fp,nullptr,error);
      MPI_Bcast(&setflag[i][j],1,MPI_INT,0,world);
      if (setflag[i][j]) {
        if (me == 0) {
          utils::sfread(FLERR,&J1_mag[i][j],sizeof(double),1,fp,nullptr,error);
          utils::sfread(FLERR,&J1_mech[i][j],sizeof(double),1,fp,nullptr,error);
          utils::sfread(FLERR,&J2[i][j],sizeof(double),1,fp,nullptr,error);
          utils::sfread(FLERR,&J3[i][j],sizeof(double),1,fp,nullptr,error);
          utils::sfread(FLERR,&cut_spin_exchange[i][j],sizeof(double),1,fp,nullptr,error);
        }
        MPI_Bcast(&J1_mag[i][j],1,MPI_DOUBLE,0,world);
        MPI_Bcast(&J1_mech[i][j],1,MPI_DOUBLE,0,world);
        MPI_Bcast(&J2[i][j],1,MPI_DOUBLE,0,world);
        MPI_Bcast(&J3[i][j],1,MPI_DOUBLE,0,world);
        MPI_Bcast(&cut_spin_exchange[i][j],1,MPI_DOUBLE,0,world);
      }
    }
  }

  update_cut_max(); // [CHANGE]
}


/* ----------------------------------------------------------------------
   proc 0 writes to restart file
------------------------------------------------------------------------- */

void PairSpinExchange::write_restart_settings(FILE *fp)
{
  fwrite(&cut_spin_exchange_global,sizeof(double),1,fp);
  fwrite(&cut_spin_exchange_max,sizeof(double),1,fp); // store max for consistency [CHANGE]
  fwrite(&e_offset,sizeof(int),1,fp);
  fwrite(&offset_flag,sizeof(int),1,fp);
  fwrite(&mix_flag,sizeof(int),1,fp);
  fwrite(&mech_flag,sizeof(int),1,fp);
  fwrite(&use_r0,sizeof(int),1,fp);
}

/* ----------------------------------------------------------------------
   proc 0 reads from restart file, bcasts
------------------------------------------------------------------------- */

void PairSpinExchange::read_restart_settings(FILE *fp)
{
  if (comm->me == 0) {
    utils::sfread(FLERR,&cut_spin_exchange_global,sizeof(double),1,fp,nullptr,error);

    // NOTE: backward compatibility: older restarts won't have this; but since you asked
    // for a "corrected file", we assume you're regenerating restarts.
    // If you need compatibility, remove this read+write of cut_spin_exchange_max.
    // [CHANGE]
    utils::sfread(FLERR,&cut_spin_exchange_max,sizeof(double),1,fp,nullptr,error);

    utils::sfread(FLERR,&e_offset,sizeof(int),1,fp,nullptr,error);
    utils::sfread(FLERR,&offset_flag,sizeof(int),1,fp,nullptr,error);
    utils::sfread(FLERR,&mix_flag,sizeof(int),1,fp,nullptr,error);
    utils::sfread(FLERR,&mech_flag,sizeof(int),1,fp,nullptr,error);
    utils::sfread(FLERR,&use_r0,sizeof(int),1,fp,nullptr,error);
  }
  MPI_Bcast(&cut_spin_exchange_global,1,MPI_DOUBLE,0,world);
  MPI_Bcast(&cut_spin_exchange_max,1,MPI_DOUBLE,0,world); // [CHANGE]
  MPI_Bcast(&e_offset,1,MPI_INT,0,world);
  MPI_Bcast(&offset_flag,1,MPI_INT,0,world);
  MPI_Bcast(&mix_flag,1,MPI_INT,0,world);
  MPI_Bcast(&mech_flag,1,MPI_INT,0,world);
  MPI_Bcast(&use_r0,1,MPI_INT,0,world);

  if (use_r0 && mech_flag) {
    if (comm->me == 0) {
      error->warning(FLERR,
                     "spin/exchange: mech=yes with r0=yes is not physically consistent. "
                     "Disabling mechanical forces.");
    }
    mech_flag = 0;
  }

  r0_valid = 0;
}

/* ---------------------------------------------------------------------- */
/* r0 helpers                                                             */
/* ---------------------------------------------------------------------- */

void PairSpinExchange::ensure_r0_storage()
{
  const int nmax = atom->nmax;
  if (nmax_r0 < nmax) {
    nmax_r0 = nmax;
    memory->grow(r0, nmax_r0, 3, "pair/spin/exchange:r0");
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

void PairSpinExchange::sync_r0_local_from_fix()
{
  if (!use_r0) return;

  ensure_r0_storage();

  Fix *fx = find_store_r0_fix(lmp);
  if (!fx) {
    error->all(FLERR,
      "spin/exchange (r0-geometry): could not find fix store/r0. Add:\n"
      "  fix R0 all store/r0 once\n"
      "  run 0\n"
      "before running.");
  }

  double **r0fix = fx->array_atom;
  if (!r0fix) error->all(FLERR, "spin/exchange: store/r0 fix has null array_atom");

  const int nlocal = atom->nlocal;
  for (int i = 0; i < nlocal; i++) {
    r0[i][0] = r0fix[i][0];
    r0[i][1] = r0fix[i][1];
    r0[i][2] = r0fix[i][2];
  }

  if (atom->nghost > 0) comm->forward_comm(this);
  r0_valid = 1;
}

int PairSpinExchange::pack_forward_comm(int n, int *list, double *buf, int /*pbc_flag*/, int * /*pbc*/)
{
  int m = 0;
  for (int i = 0; i < n; i++) {
    int j = list[i];
    buf[m++] = r0[j][0];
    buf[m++] = r0[j][1];
    buf[m++] = r0[j][2];
  }
  return m;
}

void PairSpinExchange::unpack_forward_comm(int n, int first, double *buf)
{
  int m = 0;
  for (int i = 0; i < n; i++) {
    int j = first + i;
    r0[j][0] = buf[m++];
    r0[j][1] = buf[m++];
    r0[j][2] = buf[m++];
  }
}
// clang-format on
