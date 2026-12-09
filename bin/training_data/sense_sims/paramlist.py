"""
Script to generate theta_NLB and Omega_cosmo for the NLB flow trainingset. 
Should be reproducible. Output writes to paramlist.h5
"""

import pickle
from pathlib import Path
import h5py
import numpy as np
import torch
from scipy.special import erf
import hodalpt
import hodalpt.priors as s
import os

# ---------------- config ----------------
SEED_COSMO = 20261209        # flow (torch) and extra params (numpy)
SEED_NLB   = SEED_COSMO + 1  # must differ from the numpy seed used for extras
SEED_LHC   = SEED_COSMO + 2  # theta_HOD, theta_NLB at the LHC cosmologies
N_COSMO, N_REAL = 2000, 25
NG_FID = 444682

COSMO_KEYS = ('Omega_m', 'Omega_b', 'h', 'n_s', 'sigma_8')
NLB_KEYS   = ('alpha', 'beta', 'nmean', 'rhoeps', 'eps')
HOD_KEYS   = ('logMmin', 'sigma_logM', 'logM0', 'logM1', 'alpha', 'Abias')
HOD_FIXED_REALSPACE = {'eta_conc': 1.0, 'eta_cen': 0.0, 'eta_sat': 1.0}
#----------------cosmo-------------------------


extra_names  = ["Ob", "h", "ns"]
extra_bounds = np.array([(0.03, 0.07),   # Ob
                         (0.50, 0.90),   # h
                         (0.80, 1.20)])  # ns
def cdf_transform(x, bounds):
    return 0.5 * (1 + erf(x / np.sqrt(2))) * (bounds[1] - bounds[0]) + bounds[0]

def sample_reproducible(posterior, x, n, seed):
    with torch.random.fork_rng():
        torch.manual_seed(seed)
        return posterior.sample((n,), x=x, show_progress_bars=True)
    
def sample_cosmoprior_ngal(n_samp, seed):
    #loads the cosmo prior from qphi(Om, s8 | ngs)
    with open("qphi_cosmo_ngal.pkl", "rb") as f:
        ckpt = pickle.load(f)

    posterior = ckpt['posterior']
    bounds = ckpt['bounds']

    ng_fid = 444682
    x_o = torch.tensor([[np.log1p(ng_fid)]], dtype=torch.float32)
    samples = sample_reproducible(posterior, x_o, n_samp, seed=seed)               # Gaussianized space
    samples_phys_fid = cdf_transform(samples.numpy(), bounds)       # (Om, s8)
    return samples_phys_fid

def sample_extra(n_samp, seed):
    rng = np.random.default_rng(seed)
    return rng.uniform(extra_bounds[:, 0], extra_bounds[:, 1], size=(n_samp, len(extra_bounds)))

# ----------------sampling-----------------------------------
samples = sample_cosmoprior_ngal(N_COSMO, SEED_COSMO)
extra = sample_extra(N_COSMO, seed=SEED_COSMO)            # columns: Ob, h, ns

cosmo = np.column_stack([
    samples[:, 0],   # Om
    extra[:, 0],              # Ob
    extra[:, 1],              # h
    extra[:, 2],              # ns
    samples[:, 1],   # s8
])

# one (theta_HOD, theta_NLB) draw per realization: each cosmology is repeated N_REAL times
theta_hod, theta_nlb = s.pip_cosmo_NLB(SEED_NLB, cosmo=np.repeat(cosmo, N_REAL, axis=0))
theta_hod = theta_hod.reshape(N_COSMO, N_REAL, len(HOD_KEYS))
theta_nlb = theta_nlb[0].reshape(N_COSMO, N_REAL, len(NLB_KEYS), 4, 4)

with h5py.File('paramlist_alpt.h5', 'w') as f:
    f['theta_cosmo'] = cosmo
    f.create_dataset('theta_nlb', data=theta_nlb,
                        chunks=(1, N_REAL, len(NLB_KEYS), 4, 4))
    f.create_dataset('theta_hod', data=theta_hod,
                        chunks=(1, N_REAL, len(HOD_KEYS)))
    f.attrs.update(COSMO_KEYS=COSMO_KEYS, NLB_KEYS=NLB_KEYS, HOD_KEYS=HOD_KEYS,
                    seed_cosmo=SEED_COSMO, seed_nlb=SEED_NLB,
                    n_cosmo=N_COSMO, n_real=N_REAL, ng_fid=NG_FID)

#------------------LHC-------------------------
# rockstar+HOD counterpart: the 900 Quijote LHC cosmologies not in the NLB flow test set
i_lhc = np.loadtxt('900_LHC_idx.txt', dtype=int)
fcosmo = os.path.join(os.path.dirname(hodalpt.__file__), 'sims', 'dat', 'quijote_lhc_cosmo.txt')
cosmo_lhc = np.loadtxt(fcosmo, usecols=range(5))[i_lhc]   # (900, 5) COSMO_KEYS; row of the table = LHC index

N_REAL_HOD = 1
theta_hod, theta_nlb = s.pip_cosmo_NLB(SEED_LHC, cosmo=np.repeat(cosmo_lhc, N_REAL_HOD, axis=0))
theta_hod = theta_hod.reshape(len(i_lhc), N_REAL_HOD, len(HOD_KEYS))
# append the fixed eta_conc, eta_cen, eta_sat: the 9-column layout rockstar_hod_LHC.py reads
eta = np.broadcast_to(list(HOD_FIXED_REALSPACE.values()), theta_hod.shape[:-1] + (3,))
theta_hod = np.concatenate([theta_hod, eta], axis=-1)
theta_nlb = theta_nlb[0].reshape(len(i_lhc), N_REAL_HOD, len(NLB_KEYS), 4, 4)

with h5py.File('paramlist_hod.h5', 'w') as f:
    f['i_lhc'] = i_lhc
    f['theta_cosmo'] = cosmo_lhc
    f['theta_nlb'] = theta_nlb
    f['theta_hod'] = theta_hod
    f.attrs.update(COSMO_KEYS=COSMO_KEYS, NLB_KEYS=NLB_KEYS, HOD_KEYS=HOD_KEYS + tuple(HOD_FIXED_REALSPACE),
                   seed_lhc=SEED_LHC, n_cosmo=len(i_lhc), n_real=N_REAL_HOD)
