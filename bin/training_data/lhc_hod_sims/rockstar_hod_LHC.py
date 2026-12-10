'''
rockstar_hod_LHC.py: rockstar+HOD test set for the NLB flow. For one Quijote LHC
cosmology, read the Rockstar halos once, populate them with the N_REAL HOD draws
paired with it in the paramlist file and save all their summary statistics in ONE file.

    python rockstar_hod_LHC.py <idx_cosmo> [--paramfn FILE] [--overwrite]

--paramfn picks the set (N_COSMO and N_REAL are whatever that file holds):
    paramlist_hod_nlbflow.h5      (default) NLB flow test set, written by paramlist.py
    paramlist_hod_senseflow.hdf5  sense flow test set, written by paramlist_sense_eval.py

idx_cosmo is the row of i_lhc / theta_cosmo / theta_hod in the paramlist file
(0 .. N_COSMO-1), NOT the LHC index itself.

    output: <LHC_ROOT>/<i_lhc>/bias/HOD/spec.noRSD.<i_lhc>.h5
            per-realization arrays have leading axis N_REAL, row j <-> theta_hod[idx_cosmo, j]

The summary statistics are measured by hodalpt.stats.measure() (the measurement of
the NLB flow training set) and the file is written by alpt_nlb's checkpointing
functions, so x and the file layout are those of the NLB flow training set (theta is (N_REAL, 9) HOD_KEYS instead of (N_REAL, 80)). A spec
file from the old pipeline (one HOD, old bispectrum) lacks the 'ok' dataset, counts
as incomplete and is replaced.
'''
import argparse
import os
import sys
import time
import traceback
from pathlib import Path

import h5py
import numpy as np

SCRIPTDIR = Path(__file__).resolve().parent
sys.path.append(str(SCRIPTDIR.parent / 'nlb_sims'))   # append: this directory's collect.py / paramlist.py come first
# same file layout and checkpointing as the NLB flow training set
from alpt_nlb import (open_partial, partial_path, save_realization, finalize_block,
                      REAL_KEYS, FILE_KEYS, LBOX, ZSNAP, NTHREADS)

LHC_ROOT = Path('/corral/utexas/AST25023/simbig/quijote/latinhypercube_hr')
PARAMFN  = SCRIPTDIR / 'paramlist_hod_nlbflow.h5'   # default paramlist; see --paramfn

SEED_GAL = 20261201  # HOD population seed for (idx_cosmo, j): SEED_GAL + idx_cosmo * N_REAL + j

# ---------------- parameters ----------------

def n_cosmo(paramfn=PARAMFN):
    """Number of cosmologies in the paramlist file."""
    with h5py.File(paramfn, 'r') as f:
        return f['i_lhc'].shape[0]

def load_params(idx_cosmo, paramfn=PARAMFN):
    """Returns i_lhc, cosmo (5,), theta_hod (N_REAL, 9), hod_keys."""
    with h5py.File(paramfn, 'r') as f:
        i_lhc     = int(f['i_lhc'][idx_cosmo])
        cosmo     = f['theta_cosmo'][idx_cosmo]
        theta_hod = f['theta_hod'][idx_cosmo]
        hod_keys  = [str(k) for k in f.attrs['HOD_KEYS']]
    return i_lhc, cosmo, theta_hod, hod_keys

# ---------------- paths and completeness ----------------

def lhc_paths(i_lhc, root=LHC_ROOT):
    d = Path(root) / str(i_lhc)
    return dict(
        path_quij = d,
        fname_HOD = d / 'bias' / 'HOD' / f'spec.noRSD.{i_lhc}.h5',
    )

def hod_complete(i_lhc, root=LHC_ROOT):
    """True if the block file is an openable h5 with every key of the new layout."""
    f = lhc_paths(i_lhc, root)['fname_HOD']
    if not f.is_file():
        return False
    try:
        with h5py.File(f, 'r') as h:
            return all(k in h for k in REAL_KEYS + FILE_KEYS)
    except OSError:  # truncated
        return False

# ---------------- HOD ----------------

def hod_model(halos):
    """The simbig HOD model HODgalaxies uses. Built once per cosmology: its first
    population takes ~1 min (phase-space lookup table), later ones < 1 s."""
    from simbig import galaxies as G
    return G.VelAssembiasZheng07Model().to_halotools(
        halos.cosmo, halos.attrs['redshift'], halos.attrs['mdef'],
        sec_haloprop_key='halo_nfw_conc')

def populate(halos, model, hod, seed):
    """hodalpt.sims.quijote.HODgalaxies for halos and a model already in memory, with
    the seed of the HOD population set (HODgalaxies leaves it random). Returns xyz (N, 3)."""
    theta = {
        'logMmin': hod['logMmin'], 'sigma_logM': hod['sigma_logM'], 'logM0': hod['logM0'],
        'logM1': hod['logM1'], 'alpha': hod['alpha'],
        'mean_occupation_centrals_assembias_param1': hod['Abias'],
        'mean_occupation_satellites_assembias_param1': hod['Abias'],
        'conc_gal_bias.satellites': hod['eta_conc'],
        'eta_vb.centrals': hod['eta_cen'],
        'eta_vb.satellites': hod['eta_sat'],
    }
    gals = halos.populate(model, seed=seed, **theta)
    return np.array(gals['Position'])

def run_hod_block(idx_cosmo, theta_hod, cosmo, hod_keys, path_quij, fname):
    """Populate the same halos with each HOD draw, checkpointing each one.
    Realizations already in the checkpoint file are skipped."""
    from hodalpt import stats
    from hodalpt.sims import quijote as Q
    n_real = len(theta_hod)
    done = open_partial(fname, theta_hod, cosmo)
    if done.all():
        return
    if done.any():
        print('cosmo %i: resuming, %i/%i realizations already done' % (idx_cosmo, done.sum(), n_real), flush=True)

    t0 = time.time()
    halos = Q.Halos(path_quij, z=ZSNAP)  # path must not end in '/': Halos parses the LHC index from it
    model = hod_model(halos)
    print('cosmo %i: read halos in %.1f s' % (idx_cosmo, time.time() - t0), flush=True)

    for j in np.flatnonzero(~done):
        hod = {k: float(v) for k, v in zip(hod_keys, theta_hod[j])}
        try:
            t0 = time.time()
            xyz = populate(halos, model, hod, seed=SEED_GAL + idx_cosmo * n_real + j)
            t_gal = time.time() - t0
            res, T = stats.measure(xyz, Lbox=LBOX, nthreads=NTHREADS)
            print('cosmo %i real %i: ngal = %i  [s: galaxies %.1f, %s]'
                  % (idx_cosmo, j, xyz.shape[0], t_gal, ', '.join('%s %.1f' % kv for kv in T.items())),
                  flush=True)
        except Exception:
            print('cosmo %i real %i FAILED:' % (idx_cosmo, j), flush=True)
            traceback.print_exc()
            res = None
        save_realization(fname, j, res)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('idx_cosmo', type=int)
    ap.add_argument('--paramfn', default=str(PARAMFN))
    ap.add_argument('--overwrite', action='store_true')
    args = ap.parse_args()
    idx_cosmo, overwrite = args.idx_cosmo, args.overwrite

    i_lhc, cosmo, theta_hod, hod_keys = load_params(idx_cosmo, args.paramfn)
    p = lhc_paths(i_lhc)
    fname_HOD = str(p['fname_HOD'])

    if hod_complete(i_lhc) and not overwrite:
        print(f'{fname_HOD} exists, skipping'); raise SystemExit

    p['fname_HOD'].parent.mkdir(exist_ok=True, parents=True)
    if overwrite and os.path.isfile(partial_path(fname_HOD)):
        os.remove(partial_path(fname_HOD))  # --overwrite also discards checkpointed realizations

    print(f'cosmology {idx_cosmo} (LHC {i_lhc}) with {NTHREADS} bispectrum threads', flush=True)
    run_hod_block(idx_cosmo, theta_hod, cosmo, hod_keys, str(p['path_quij']), fname_HOD)
    n_ok = finalize_block(fname_HOD)   # replaces any old-pipeline spec file
    with h5py.File(fname_HOD, 'a') as f:
        f.attrs['i_lhc'] = i_lhc
        f.attrs['HOD_KEYS'] = hod_keys
    print(f'cosmology {idx_cosmo} (LHC {i_lhc}): {n_ok}/{len(theta_hod)} realizations succeeded', flush=True)
    if n_ok == 0:
        print('every realization failed (rerun with --overwrite to retry)', flush=True)
        sys.exit(1)
    print('done for cosmology %i' % idx_cosmo)
