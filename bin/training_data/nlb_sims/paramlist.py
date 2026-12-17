"""
Script to generate theta_NLB and Omega_cosmo for the NLB flow trainingset. 
Should be reproducible. Output writes to paramlist.h5
(paramlist_wide.h5 if WIDENED_NLB_PRIOR: independent cosmologies and theta_NLB draws).
"""

import pickle
from pathlib import Path
import h5py
import numpy as np
import torch
from scipy.special import erf

# ---------------- config ----------------
WIDENED_NLB_PRIOR = True
# the two priors use different seeds, so their training sets can be combined
SEED_COSMO = 30261106 if WIDENED_NLB_PRIOR else 20261106   # flow (torch) and extra params (numpy)
SEED_NLB   = SEED_COSMO + 1  # must differ from the numpy seed used for extras
N_COSMO, N_REAL = 2000, 25
NG_FID = 444682
COSMO_KEYS = ('Omega_m', 'Omega_b', 'h', 'n_s', 'sigma_8')
NLB_KEYS   = ('alpha', 'beta', 'nmean', 'rhoeps', 'eps')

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
        return posterior.sample((n,), x=x, show_progress_bars=False)
    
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

#----------------NLB prior-----------------------------------
def sample_bias_realspace_conservative_vec(n_samples, seed=None):
    rng = np.random.default_rng(seed)
    n = n_samples
    logu = lambda lo, hi: 10**rng.uniform(np.log10(lo), np.log10(hi), size=n)

    nmean = np.zeros((n, 4, 4))
    bounds = {(0,0): (3e-5, 3e-4), (0,1): (1e-5, 1e-4), (0,2): (1e-7, 1e-5),
              (1,0): (1e-5, 1e-4), (1,1): (5e-5, 5e-4), (1,2): (1e-6, 1e-5),
              (2,0): (1e-7, 1e-5), (2,1): (1e-6, 1e-5), (2,2): (1e-7, 5e-6)}
    for (i, j), (lo, hi) in bounds.items():
        nmean[:, i, j] = logu(lo, hi)

    alpha = np.zeros((n, 4, 4));  alpha[:, :3, :3] = rng.uniform(0.01, 3, size=(n, 3, 3))
    alpha[:, 1, 1] = rng.uniform(0.01, 4, size=n)          # alpha_ff up to 4
    beta = np.zeros((n, 4, 4));   beta[:, :3, :3] = rng.uniform(0.1, 100, size=(n, 3, 3))
    rhoeps = np.zeros((n, 4, 4)); rhoeps[:, :3, :3] = rng.uniform(1.0, 200, size=(n, 3, 3))
    eps = np.zeros((n, 4, 4));    eps[:, :3, :3] = rng.uniform(0.01, 4, size=(n, 3, 3))
    theta = {'nmean': nmean, 'alpha': alpha, 'beta': beta, 'rhoeps': rhoeps, 'eps': eps}
    return np.stack([theta[k] for k in NLB_KEYS], axis=1)   

def sample_bias_realspace_widened_vec(n_samples, seed=None):
    '''sample_bias_realspace_conservative_vec, widened only where the NLB flow (trial 52,
    pdf+p0+q123) piles up against the prior at HOD summaries (bin/npe/hod_prior_pileup.py).
    Changes are marked. See NLB_PRIOR.md. Environments are (tweb, dweb) with 0 knot, 1 filament, 2 sheet.
    '''
    rng = np.random.default_rng(seed)
    n = n_samples
    logu = lambda lo, hi: 10**rng.uniform(np.log10(lo), np.log10(hi), size=n)

    nmean = np.zeros((n, 4, 4))
    bounds = {(0,0): (1e-5, 3e-4),   # floor 3e-5 -> 1e-5
              (0,1): (1e-5, 3e-4),   # ceiling 1e-4 -> 3e-4
              (0,2): (1e-7, 1e-5),
              (1,0): (1e-5, 2e-4),   # ceiling 1e-4 -> 2e-4
              (1,1): (5e-5, 8e-4),   # ceiling 5e-4 -> 8e-4
              (1,2): (1e-6, 1e-5),
              (2,0): (1e-7, 1e-5), (2,1): (1e-6, 1e-5), (2,2): (1e-7, 5e-6)}
    for (i, j), (lo, hi) in bounds.items():
        nmean[:, i, j] = logu(lo, hi)

    alpha = np.zeros((n, 4, 4));  alpha[:, :3, :3] = rng.uniform(0.01, 3, size=(n, 3, 3))
    alpha[:, 0, 0] = rng.uniform(0.01, 5, size=n)          # alpha_kk ceiling 3 -> 5
    alpha[:, 1, 1] = rng.uniform(0.01, 4, size=n)          # alpha_ff up to 4
    beta = np.zeros((n, 4, 4));   beta[:, :3, :3] = rng.uniform(0.1, 100, size=(n, 3, 3))
    rhoeps = np.zeros((n, 4, 4)); rhoeps[:, :3, :3] = rng.uniform(1.0, 200, size=(n, 3, 3))
    for i, j in ((0, 0), (1, 1)):                          # rhoeps_kk, rhoeps_ff: uniform 1-200 -> log-uniform 0.3-200
        rhoeps[:, i, j] = logu(0.3, 200)
    eps = np.zeros((n, 4, 4));    eps[:, :3, :3] = rng.uniform(0.01, 4, size=(n, 3, 3))
    theta = {'nmean': nmean, 'alpha': alpha, 'beta': beta, 'rhoeps': rhoeps, 'eps': eps}
    return np.stack([theta[k] for k in NLB_KEYS], axis=1)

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
if WIDENED_NLB_PRIOR:
    outname = 'paramlist_wide.h5'
    theta_nlb = sample_bias_realspace_widened_vec(N_COSMO * N_REAL, seed=SEED_NLB)
else:
    outname = 'paramlist.h5'
    theta_nlb = sample_bias_realspace_conservative_vec(N_COSMO * N_REAL, seed=SEED_NLB)

theta_nlb = theta_nlb.reshape(N_COSMO, N_REAL, len(NLB_KEYS), 4, 4)


with h5py.File(outname, 'w') as f:
    f['theta_cosmo'] = cosmo
    f.create_dataset('theta_nlb', data=theta_nlb,
                        chunks=(1, N_REAL, len(NLB_KEYS), 4, 4))
    f.attrs.update(COSMO_KEYS=COSMO_KEYS, NLB_KEYS=NLB_KEYS,
                    seed_cosmo=SEED_COSMO, seed_nlb=SEED_NLB,
                    n_cosmo=N_COSMO, n_real=N_REAL, ng_fid=NG_FID)

