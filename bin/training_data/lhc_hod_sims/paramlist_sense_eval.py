"""
Parameters of the rockstar+HOD evaluation set for the sense flow: the 900 Quijote
LHC cosmologies of 900_LHC_idx.txt (reserved for testing; disjoint from the NLB flow
test set of paramlist.py), each with N_REAL draws of the HOD prior.
Reproducible (fixed seed). Run from anywhere:

    python paramlist_sense_eval.py

writes, next to this script:
    paramlist_hod_senseflow.hdf5
        i_lhc       (N_COSMO,)            Quijote LHC index, sorted; row = idx_cosmo
        theta_cosmo (N_COSMO, 5)          COSMO_KEYS, from hodalpt's quijote_lhc_cosmo.txt
        theta_hod   (N_COSMO, N_REAL, 9)  HOD_KEYS (the 3 etas are fixed: real space)

Same layout as paramlist_hod_nlbflow.h5, so rockstar_hod_LHC.py reads it.
"""
import os
from pathlib import Path

import h5py
import numpy as np

import hodalpt
from hodalpt.priors import sample_HOD_realspace_array

SCRIPTDIR = Path(__file__).resolve().parent

# ---------------- config ----------------
SEED_HOD = 20261212   # HOD prior draws; differs from the seeds of paramlist.py and sense_sims/paramlist.py
N_REAL   = 10

COSMO_KEYS = ('Omega_m', 'Omega_b', 'h', 'n_s', 'sigma_8')
HOD_KEYS   = ('logMmin', 'sigma_logM', 'logM0', 'logM1', 'alpha', 'Abias',   # sampled
              'eta_conc', 'eta_cen', 'eta_sat')                              # fixed
HOD_FIXED  = (1.0, 0.0, 1.0)   # eta_conc, eta_cen, eta_sat: velocity bias, unused without RSD

# ---------------- cosmologies ----------------
i_lhc   = np.loadtxt(SCRIPTDIR / '900_LHC_idx.txt', dtype=int)   # sorted
N_COSMO = len(i_lhc)

# the table hodalpt.sims.quijote._cosmo_lookup reads: Om, Ob, h, ns, s8 per LHC index
fcosmo = os.path.join(os.path.dirname(hodalpt.__file__), 'sims', 'dat', 'quijote_lhc_cosmo.txt')
theta_cosmo = np.loadtxt(fcosmo, usecols=range(5))[i_lhc]

# ---------------- HOD prior ----------------
hod6 = sample_HOD_realspace_array(seed=SEED_HOD, size=(N_COSMO, N_REAL))   # (N_COSMO, N_REAL, 6)
theta_hod = np.concatenate([hod6, np.broadcast_to(HOD_FIXED, hod6.shape[:-1] + (3,))], axis=-1)

# ---------------- write ----------------
with h5py.File(SCRIPTDIR / 'paramlist_hod_senseflow.hdf5', 'w') as f:
    f['i_lhc']       = i_lhc
    f['theta_cosmo'] = theta_cosmo
    f['theta_hod']   = theta_hod
    f.attrs.update(COSMO_KEYS=COSMO_KEYS, HOD_KEYS=HOD_KEYS,
                   seed_hod=SEED_HOD, n_cosmo=N_COSMO, n_real=N_REAL)

print('wrote %i cosmologies x %i HOD draws; i_lhc[:10] = %s' % (N_COSMO, N_REAL, i_lhc[:10]))
