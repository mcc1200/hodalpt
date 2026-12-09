'''
pip_alpt.py: for one cosmology, run ALPT once (DM field, Tweb, velocities,
subgrid positions), then apply the N_REAL NLB realizations paired with it in
paramlist_alpt.h5 (theta_NLB from the physically informed prior, paramlist.py) and
save all their summary statistics in ONE file: the training set of the sensitivity
analysis flow. Launched in parallel (one task per cosmology) by pip_alpt_pylauncher.py,
which also uses the completeness checks below.

    python pip_alpt.py <idx_cosmo> [--dm | --bias] [--overwrite] [--keep-dm]

idx_cosmo is the row of theta_cosmo / theta_nlb / theta_hod in paramlist_alpt.h5.

    DM fields : <SENSE_ROOT>/dm/<idx_cosmo>/           (pruned once the block is verified)
    spectra   : <SENSE_ROOT>/spec/spec.noRSD.<idx_cosmo>.h5
                per-realization arrays have leading axis N_REAL, row j <-> theta_nlb[idx_cosmo, j];
                theta_hod (N_REAL, 6) is the HOD draw each theta_nlb was conditioned on

A realization whose bias model or measurement fails is recorded with ok=False
and NaN rows rather than killing the block. Each realization is checkpointed to
spec.noRSD.<idx_cosmo>.h5.partial as it finishes, and a rerun resumes from there
(--overwrite discards it). Exits non-zero if the ALPT outputs
are incomplete, or if every realization fails (DM files are then kept).
'''
import os
import sys
import time
import traceback
from pathlib import Path

import h5py
import numpy as np

SENSE_ROOT  = Path('/corral/utexas/AST25023/simbig/alpt/sense_flow_train/')
SCRIPTDIR = Path(__file__).resolve().parent
# theta_cosmo (N_COSMO, 5), theta_nlb (N_COSMO, N_REAL, 5, 4, 4), theta_hod (N_COSMO, N_REAL, 6)
PARAMFN   = SCRIPTDIR / 'paramlist_alpt.h5'

# both outside the seed ranges of nlb_sims/alpt_nlb.py: no IC phases shared with the NLB flow training set
SEED_IC  = 30261209  # ALPT IC seed for cosmology i:          SEED_IC + i
SEED_GAL = 80261209  # galaxy sampling seed for (i, j):       SEED_GAL + (i * N_REAL + j) * SEED_STRIDE
SEED_STRIDE = 1000   # > 2 * NGRID: CSbox_galaxy seeds one stream per grid slab in two functions
NGRID, LBOX, ZSNAP = 256, 1000., 0.5

# threads for the bispectrum: the cores the launcher reserves for this task
NTHREADS = int(os.environ.get('OMP_NUM_THREADS', 10))

DM_FILES = [
    'super_deltaBOX.dat', 'Tweb_.dat', 'TwebDelta_.dat',
    'VExEULz0.500.dat', 'VEyEULz0.500.dat', 'VEzEULz0.500.dat',
    'super_BOXposx.dat', 'super_BOXposy.dat', 'super_BOXposz.dat',
]

# ---------------- parameters ----------------

def n_cosmo():
    """Number of cosmologies in paramlist_alpt.h5."""
    with h5py.File(PARAMFN, 'r') as f:
        return f['theta_cosmo'].shape[0]

def load_params(idx_cosmo):
    """Returns cosmo (5,), cosmo_dict, theta_nlb (N_REAL, 5, 4, 4), theta_hod (N_REAL, 6), nlb_keys."""
    with h5py.File(PARAMFN, 'r') as f:
        cosmo      = f['theta_cosmo'][idx_cosmo]
        theta_nlb  = f['theta_nlb'][idx_cosmo]
        theta_hod  = f['theta_hod'][idx_cosmo]
        cosmo_keys = [str(k) for k in f.attrs['COSMO_KEYS']]
        nlb_keys   = [str(k) for k in f.attrs['NLB_KEYS']]
    cosmo_dict = {k: float(v) for k, v in zip(cosmo_keys, cosmo)}
    return cosmo, cosmo_dict, theta_nlb, theta_hod, nlb_keys

# ---------------- paths and completeness ----------------

def alpt_paths(idx_cosmo, root=SENSE_ROOT):
    root = Path(root)
    return dict(
        dm_dir    = root / 'dm' / str(idx_cosmo),
        fname_NLB = root / 'spec' / f'spec.noRSD.{idx_cosmo}.h5',
    )

def alpt_missing(idx_cosmo, root=SENSE_ROOT):
    """DM_FILES that are absent or the wrong size in the ALPT output dir (empty list = complete).

    The gridded fields (delta, Tweb, TwebDelta, velocities) must be exactly
    NGRID^3 float32. The subgrid position files only need to be non-empty float32
    arrays, since their length is set by the subgrid model."""
    dm_dir = alpt_paths(idx_cosmo, root)['dm_dir']
    ngrid_bytes = NGRID**3 * 4
    bad = []
    for fn in DM_FILES:
        f = dm_dir / fn
        if not f.is_file():
            bad.append(fn)
            continue
        size = f.stat().st_size
        if fn.startswith('super_BOXpos'):
            ok = size > 0 and size % 4 == 0
        else:
            ok = size == ngrid_bytes
        if not ok:
            bad.append(f'{fn} (bad size {size})')
    return bad

def alpt_complete(idx_cosmo, root=SENSE_ROOT):
    return not alpt_missing(idx_cosmo, root)

# per-realization datasets (leading axis N_REAL) and per-file datasets
REAL_KEYS = ['ok', 'theta', 'theta_hod', 'ngs', 'p0', 'shotnoise', 'cic_pdf', 'b123', 'q123']
FILE_KEYS = ['cosmo', 'k', 'nmodes', 'cic_pdf_edges', 'i_k1', 'i_k2', 'i_k3']

def bias_complete(idx_cosmo, root=SENSE_ROOT):
    """True if the block file is an openable h5 with every key the bias stage writes.

    Realizations are checkpointed to <file>.partial, which is renamed to the block
    file by finalize_block(), so it only exists once all N_REAL have been attempted."""
    f = alpt_paths(idx_cosmo, root)['fname_NLB']
    if not f.is_file():
        return False
    try:
        with h5py.File(f, 'r') as h:
            return all(k in h for k in REAL_KEYS + FILE_KEYS)
    except OSError:  # truncated
        return False

# ---------------- DM stage ----------------

def run_alpt_dm(idx_cosmo, cosmo_dict, dm_dir):
    """Generate ICs from cosmo_dict and run ALPT, writing the DM fields to dm_dir."""
    from hodalpt.sims import alpt as CS
    print('ALPT running for cosmo %i' % idx_cosmo, flush=True)
    CS.CSbox_alpt(cosmo_dict, dm_dir, seed=SEED_IC + idx_cosmo, dgrowth_short=5.,
                  ngrid=NGRID, lbox=LBOX, zsnap=ZSNAP, lambdath_tweb=0.,
                  lambdath_twebdelta=0., Nmesh_ic=512, Nsample_ic=256,
                  subgrid=True, return_pos=False, silent=True)

# small provenance files left in the DM dir after pruning
KEEP_AFTER_PRUNE = ('2LPT.param', 'input.par', 'cosmology.par', 'z_input.par')

def prune_dm(dm_dir):
    """Delete every file in dm_dir except KEEP_AFTER_PRUNE; returns bytes freed.

    Only call once the block for this cosmology is verified (bias_complete): the
    DM fields are ~2.8 GB per cosmology and are not needed once spec.*.h5 exists."""
    freed = 0
    for f in os.scandir(dm_dir):
        if f.is_file() and f.name not in KEEP_AFTER_PRUNE:
            freed += f.stat().st_size
            os.remove(f.path)
    return freed

# ---------------- bias stage ----------------

PK_NMESH, PK_DK, PK_KMIN = 256, 0.005, 0.008
PDF_NMESH = 40
PDF_BINS  = np.arange(-0.5, 85.5, 1)

def measure(xyz):
    """P0(k), CIC PDF and bispectrum of one galaxy catalog.
    Returns (dict of arrays, dict of seconds per stage)."""
    from nbodykit.lab import ArrayCatalog, FFTPower
    from hodalpt import stats
    T = {}

    t0 = time.time()
    cat = ArrayCatalog({'Position': xyz}, BoxSize=LBOX)
    r   = FFTPower(cat, mode='2d', Nmesh=PK_NMESH, dk=PK_DK, kmin=PK_KMIN,
                   Nmu=10, los=[0, 0, 1], poles=[0])
    poles = r.poles
    T['pk'] = time.time() - t0

    t0 = time.time()
    mesh  = cat.to_mesh(Nmesh=PDF_NMESH, BoxSize=LBOX, resampler='cic',
                        compensated=False, interlaced=False)
    field = mesh.paint(mode='real')
    counts = field.value.ravel() * (cat.csize / LBOX**3) * (LBOX / PDF_NMESH)**3
    pdf, edges = np.histogram(counts, bins=PDF_BINS, density=False)
    T['pdf'] = time.time() - t0

    t0 = time.time()
    T_bk = {}
    bispec = stats.B0_periodic_threaded(xyz.T, Lbox=LBOX, nthreads=NTHREADS, timing=T_bk)
    T['bk'] = time.time() - t0
    T.update({'bk:' + k: v for k, v in T_bk.items()})

    return dict(
        ngs=xyz.shape[0],
        k=poles['k'], nmodes=poles['modes'],
        p0=poles['power_0'].real - poles.attrs['shotnoise'],
        shotnoise=poles.attrs['shotnoise'],
        cic_pdf=pdf / pdf.sum(), cic_pdf_edges=edges,
        i_k1=bispec['i_k1'], i_k2=bispec['i_k2'], i_k3=bispec['i_k3'],
        b123=bispec['b123'], q123=bispec['q123'],
    ), T

# ---------------- block file with per-realization checkpointing ----------------
# Realizations are written one at a time to <fname>.partial, which also holds a
# 'done' mask. Once all N_REAL have been attempted it is renamed to <fname>, so the
# final file still only exists when the block is complete (see bias_complete).

def partial_path(fname):
    return str(fname) + '.partial'

def open_partial(fname, theta_nlb, theta_hod, cosmo):
    """Create the checkpoint file, or reuse one left by an interrupted run.
    Returns the 'done' mask (N_REAL,): realizations already attempted."""
    part = partial_path(fname)
    n_real = len(theta_nlb)
    theta = theta_nlb.reshape(n_real, -1)  # (N_REAL, 80), NLB_KEYS-major
    if os.path.isfile(part):
        try:
            with h5py.File(part, 'r') as f:
                # only reuse it if it was made for these parameters
                if np.array_equal(f['theta'][:], theta) and np.array_equal(f['cosmo'][:], cosmo):
                    return f['done'][:]
            print(f'{part} was written for different parameters, starting over', flush=True)
        except (OSError, KeyError):  # killed mid-write
            print(f'{part} is unreadable, starting over', flush=True)
        os.remove(part)
    with h5py.File(part, 'w') as f:
        f['done']  = np.zeros(n_real, dtype=bool)
        f['ok']    = np.zeros(n_real, dtype=bool)
        f['theta'] = theta
        f['theta_hod'] = theta_hod
        f['cosmo'] = cosmo
        f.attrs['BoxSize'] = LBOX
        f.attrs['Nmesh']   = PK_NMESH
        f.attrs['kmin']    = PK_KMIN
        f.attrs['dk']      = PK_DK
        f.attrs['cic_pdf_Nmesh'] = PDF_NMESH
    return np.zeros(n_real, dtype=bool)

def save_realization(fname, j, res):
    """Record realization j in the checkpoint file; res is a measure() dict, or None if it failed."""
    with h5py.File(partial_path(fname), 'a') as f:
        n_real = f['done'].shape[0]
        if res is not None:
            if 'p0' not in f:  # first success: allocate the per-realization arrays, write the shared ones
                f.create_dataset('ngs', data=np.zeros(n_real, dtype=np.int64))
                for key in ('p0', 'shotnoise', 'cic_pdf', 'b123', 'q123'):
                    f.create_dataset(key, data=np.full((n_real,) + np.shape(res[key]), np.nan))
                for key in ('k', 'nmodes', 'cic_pdf_edges', 'i_k1', 'i_k2', 'i_k3'):
                    f[key] = res[key]  # identical for every realization
            for key in ('ngs', 'p0', 'shotnoise', 'cic_pdf', 'b123', 'q123'):
                f[key][j] = res[key]
            f['ok'][j] = True
        f['done'][j] = True

def finalize_block(fname):
    """Rename the checkpoint file to the final block file. Returns the number of
    successful realizations; if that is 0 the checkpoint is left in place."""
    part = partial_path(fname)
    with h5py.File(part, 'a') as f:
        assert f['done'][:].all(), 'finalize_block called before every realization was attempted'
        n_ok = int(f['ok'][:].sum())
        if n_ok > 0:
            del f['done']
    if n_ok > 0:
        os.replace(part, fname)
    return n_ok

def run_bias_block(idx_cosmo, theta_nlb, theta_hod, cosmo, nlb_keys, dm_dir, fname):
    """Apply each NLB realization to the same DM field, checkpointing each one.
    Realizations already in the checkpoint file are skipped."""
    from hodalpt.sims import alpt as CS
    n_real = len(theta_nlb)
    done = open_partial(fname, theta_nlb, theta_hod, cosmo)
    if done.any():
        print('cosmo %i: resuming, %i/%i realizations already done' % (idx_cosmo, done.sum(), n_real), flush=True)
    for j in np.flatnonzero(~done):
        theta_gal = dict(zip(nlb_keys, theta_nlb[j]))  # (4, 4) arrays
        try:
            t0 = time.time()
            # CSbox_galaxy builds the velocity filenames with `dm_dir + 'VEx...'`, so dm_dir
            # needs a trailing slash. Its seed defaults to a constant: set it per realization.
            xyz = CS.CSbox_galaxy(theta_gal, None, os.path.join(dm_dir, ''), Ngrid=NGRID,
                                  Lbox=LBOX, zsnap=ZSNAP, bias_model='nonlocal2',
                                  subgrid=True, silent=True, rsd=False,
                                  seed=SEED_GAL + (idx_cosmo * n_real + j) * SEED_STRIDE)
            t_gal = time.time() - t0
            res, T = measure(xyz)
            print('cosmo %i real %i: ngal = %i  [s: galaxies %.1f, %s]'
                  % (idx_cosmo, j, xyz.shape[0], t_gal, ', '.join('%s %.1f' % kv for kv in T.items())),
                  flush=True)
        except Exception:
            print('cosmo %i real %i FAILED:' % (idx_cosmo, j), flush=True)
            traceback.print_exc()
            res = None
        save_realization(fname, j, res)


if __name__ == '__main__':
    idx_cosmo = int(sys.argv[1])
    flags = sys.argv[2:]
    overwrite = '--overwrite' in flags

    # --dm / --bias select a stage; with neither, run both
    do_dm   = '--dm' in flags or '--bias' not in flags
    do_bias = '--bias' in flags or '--dm' not in flags

    p = alpt_paths(idx_cosmo)
    # hodalpt.sims.alpt does string ops on these, so pass str, not Path
    dm_dir    = str(p['dm_dir'])
    fname_NLB = str(p['fname_NLB'])

    if bias_complete(idx_cosmo) and not overwrite:
        print(f'{fname_NLB} exists, skipping'); raise SystemExit

    cosmo, cosmo_dict, theta_nlb, theta_hod, nlb_keys = load_params(idx_cosmo)

    p['dm_dir'].mkdir(exist_ok=True, parents=True)
    p['fname_NLB'].parent.mkdir(exist_ok=True, parents=True)

    if overwrite and os.path.isfile(partial_path(fname_NLB)):
        os.remove(partial_path(fname_NLB))  # --overwrite also discards checkpointed realizations

    if do_dm:
        run_alpt_dm(idx_cosmo, cosmo_dict, dm_dir)

    # fail loudly (and before the expensive bias stage) if the ALPT outputs are incomplete
    missing = alpt_missing(idx_cosmo)
    if missing:
        print(f'ALPT outputs incomplete for cosmology {idx_cosmo}, missing: {missing}', flush=True)
        sys.exit(1)

    if do_bias:
        print(f'bias stage for cosmology {idx_cosmo} with {NTHREADS} threads', flush=True)
        run_bias_block(idx_cosmo, theta_nlb, theta_hod, cosmo, nlb_keys, dm_dir, fname_NLB)
        n_ok = finalize_block(fname_NLB)
        print(f'cosmology {idx_cosmo}: {n_ok}/{len(theta_nlb)} realizations succeeded', flush=True)
        if n_ok == 0:
            print(f'every realization failed for cosmology {idx_cosmo}, keeping DM files '
                  f'(rerun with --overwrite to retry)', flush=True)
            sys.exit(1)

        # prune only after the block is re-opened and verified; --keep-dm opts out
        if '--keep-dm' not in flags:
            if not bias_complete(idx_cosmo):
                print(f'block for cosmology {idx_cosmo} failed verification, keeping DM files', flush=True)
                sys.exit(1)
            print(f'pruned DM files for cosmology {idx_cosmo}: {prune_dm(dm_dir)/1e9:.2f} GB freed', flush=True)

    print('done for cosmology %i' % idx_cosmo)
