'''
alpt_nlb.py: for one cosmology, run ALPT once (DM field, Tweb, velocities,
subgrid positions), then apply the N_REAL NLB realizations paired with it in
paramlist.h5 and save all their summary statistics in ONE file. Launched in
parallel (one task per cosmology) by alpt_nlb_pylauncher.py, which also uses
the completeness checks below.

    python alpt_nlb.py <idx_cosmo> [--dm | --bias] [--overwrite] [--keep-dm]

idx_cosmo is the row of theta_cosmo / theta_nlb in paramlist.h5.

    DM fields : <NLB_ROOT>/dm/<idx_cosmo>/           (pruned once the block is verified)
    spectra   : <NLB_ROOT>/spec/spec.noRSD.<idx_cosmo>.h5
                per-realization arrays have leading axis N_REAL, row j <-> theta_nlb[idx_cosmo, j]

A realization whose bias model or measurement fails is recorded with ok=False
and NaN rows rather than killing the block. Exits non-zero if the ALPT outputs
are incomplete, or if every realization fails (DM files are then kept).
'''
import os
import sys
import traceback
from pathlib import Path

import h5py
import numpy as np

NLB_ROOT  = Path('/corral/utexas/AST25023/simbig/alpt/nlb_flow_train/')
SCRIPTDIR = Path(__file__).resolve().parent
PARAMFN   = SCRIPTDIR / 'paramlist.h5'  # theta_cosmo (N_COSMO, 5), theta_nlb (N_COSMO, N_REAL, 5, 4, 4)

SEED_IC  = 20261127  # ALPT IC seed for cosmology i:          SEED_IC + i
SEED_GAL = 20261128  # galaxy sampling seed for (i, j):       SEED_GAL + (i * N_REAL + j) * SEED_STRIDE
SEED_STRIDE = 1000   # > 2 * NGRID: CSbox_galaxy seeds one stream per grid slab in two functions
NGRID, LBOX, ZSNAP = 256, 1000., 0.5

DM_FILES = [
    'super_deltaBOX.dat', 'Tweb_.dat', 'TwebDelta_.dat',
    'VExEULz0.500.dat', 'VEyEULz0.500.dat', 'VEzEULz0.500.dat',
    'super_BOXposx.dat', 'super_BOXposy.dat', 'super_BOXposz.dat',
]

# ---------------- parameters ----------------

def n_cosmo():
    """Number of cosmologies in paramlist.h5."""
    with h5py.File(PARAMFN, 'r') as f:
        return f['theta_cosmo'].shape[0]

def load_params(idx_cosmo):
    """Returns cosmo (5,), cosmo_dict, theta_nlb (N_REAL, 5, 4, 4), nlb_keys."""
    with h5py.File(PARAMFN, 'r') as f:
        cosmo      = f['theta_cosmo'][idx_cosmo]
        theta_nlb  = f['theta_nlb'][idx_cosmo]
        cosmo_keys = [str(k) for k in f.attrs['COSMO_KEYS']]
        nlb_keys   = [str(k) for k in f.attrs['NLB_KEYS']]
    cosmo_dict = {k: float(v) for k, v in zip(cosmo_keys, cosmo)}
    return cosmo, cosmo_dict, theta_nlb, nlb_keys

# ---------------- paths and completeness ----------------

def alpt_paths(idx_cosmo, root=NLB_ROOT):
    root = Path(root)
    return dict(
        dm_dir    = root / 'dm' / str(idx_cosmo),
        fname_NLB = root / 'spec' / f'spec.noRSD.{idx_cosmo}.h5',
    )

def alpt_missing(idx_cosmo, root=NLB_ROOT):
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

def alpt_complete(idx_cosmo, root=NLB_ROOT):
    return not alpt_missing(idx_cosmo, root)

# per-realization datasets (leading axis N_REAL) and per-file datasets
REAL_KEYS = ['ok', 'theta', 'ngs', 'p0', 'shotnoise', 'cic_pdf', 'b123', 'q123']
FILE_KEYS = ['cosmo', 'k', 'nmodes', 'cic_pdf_edges', 'i_k1', 'i_k2', 'i_k3']

def bias_complete(idx_cosmo, root=NLB_ROOT):
    """True if the block file is an openable h5 with every key save_block() writes.

    The file is written to a temp name and renamed, so it only exists once all
    N_REAL realizations have been attempted."""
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
    """P0(k), CIC PDF and bispectrum of one galaxy catalog; returns a dict of arrays."""
    from nbodykit.lab import ArrayCatalog, FFTPower
    from hodalpt import stats

    cat = ArrayCatalog({'Position': xyz}, BoxSize=LBOX)
    r   = FFTPower(cat, mode='2d', Nmesh=PK_NMESH, dk=PK_DK, kmin=PK_KMIN,
                   Nmu=10, los=[0, 0, 1], poles=[0])
    poles = r.poles

    mesh  = cat.to_mesh(Nmesh=PDF_NMESH, BoxSize=LBOX, resampler='cic',
                        compensated=False, interlaced=False)
    field = mesh.paint(mode='real')
    counts = field.value.ravel() * (cat.csize / LBOX**3) * (LBOX / PDF_NMESH)**3
    pdf, edges = np.histogram(counts, bins=PDF_BINS, density=False)

    bispec = stats.B0_periodic_threaded(xyz.T, w=None, Lbox=LBOX, fft='pyfftw', silent=True, timing=None)

    return dict(
        ngs=xyz.shape[0],
        k=poles['k'], nmodes=poles['modes'],
        p0=poles['power_0'].real - poles.attrs['shotnoise'],
        shotnoise=poles.attrs['shotnoise'],
        cic_pdf=pdf / pdf.sum(), cic_pdf_edges=edges,
        i_k1=bispec['i_k1'], i_k2=bispec['i_k2'], i_k3=bispec['i_k3'],
        b123=bispec['b123'], q123=bispec['q123'],
    )

def run_bias_block(idx_cosmo, theta_nlb, nlb_keys, dm_dir):
    """Apply each NLB realization to the same DM field. Returns a list of
    measure() dicts, with None where a realization failed."""
    from hodalpt.sims import alpt as CS
    n_real = len(theta_nlb)
    out = []
    for j in range(n_real):
        theta_gal = dict(zip(nlb_keys, theta_nlb[j]))  # (4, 4) arrays
        try:
            # CSbox_galaxy builds the velocity filenames with `dm_dir + 'VEx...'`, so dm_dir
            # needs a trailing slash. Its seed defaults to a constant: set it per realization.
            xyz = CS.CSbox_galaxy(theta_gal, None, os.path.join(dm_dir, ''), Ngrid=NGRID,
                                  Lbox=LBOX, zsnap=ZSNAP, bias_model='nonlocal2',
                                  subgrid=True, silent=True, rsd=False,
                                  seed=SEED_GAL + (idx_cosmo * n_real + j) * SEED_STRIDE)
            out.append(measure(xyz))
            print('cosmo %i real %i: ngal = %i' % (idx_cosmo, j, xyz.shape[0]), flush=True)
        except Exception:
            print('cosmo %i real %i FAILED:' % (idx_cosmo, j), flush=True)
            traceback.print_exc()
            out.append(None)
    return out

def save_block(fname, results, theta_nlb, cosmo):
    """Stack the per-realization results into one h5 (written atomically)."""
    n_real = len(results)
    ok   = np.array([r is not None for r in results])
    good = results[int(np.argmax(ok))]  # any successful realization, for shapes and shared arrays

    def stack(key, dtype=float):
        arr = np.full((n_real,) + np.shape(good[key]), np.nan if dtype is float else 0, dtype=dtype)
        for j, r in enumerate(results):
            if r is not None:
                arr[j] = r[key]
        return arr

    tmp = str(fname) + '.tmp'
    with h5py.File(tmp, 'w') as f:
        f['ok']    = ok
        f['theta'] = theta_nlb.reshape(n_real, -1)  # (N_REAL, 80), NLB_KEYS-major
        f['cosmo'] = cosmo
        f['ngs']   = stack('ngs', dtype=np.int64)
        for key in ('p0', 'shotnoise', 'cic_pdf', 'b123', 'q123'):
            f[key] = stack(key)
        for key in ('k', 'nmodes', 'cic_pdf_edges', 'i_k1', 'i_k2', 'i_k3'):
            f[key] = good[key]  # identical for every realization
        f.attrs['BoxSize'] = LBOX
        f.attrs['Nmesh']   = PK_NMESH
        f.attrs['kmin']    = PK_KMIN
        f.attrs['dk']      = PK_DK
        f.attrs['cic_pdf_Nmesh'] = PDF_NMESH
    os.replace(tmp, fname)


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

    cosmo, cosmo_dict, theta_nlb, nlb_keys = load_params(idx_cosmo)

    p['dm_dir'].mkdir(exist_ok=True, parents=True)
    p['fname_NLB'].parent.mkdir(exist_ok=True, parents=True)

    if do_dm:
        run_alpt_dm(idx_cosmo, cosmo_dict, dm_dir)

    # fail loudly (and before the expensive bias stage) if the ALPT outputs are incomplete
    missing = alpt_missing(idx_cosmo)
    if missing:
        print(f'ALPT outputs incomplete for cosmology {idx_cosmo}, missing: {missing}', flush=True)
        sys.exit(1)

    if do_bias:
        results = run_bias_block(idx_cosmo, theta_nlb, nlb_keys, dm_dir)
        n_ok = sum(r is not None for r in results)
        print(f'cosmology {idx_cosmo}: {n_ok}/{len(results)} realizations succeeded', flush=True)
        if n_ok == 0:
            print(f'every realization failed for cosmology {idx_cosmo}, keeping DM files', flush=True)
            sys.exit(1)
        save_block(fname_NLB, results, theta_nlb, cosmo)

        # prune only after the block is re-opened and verified; --keep-dm opts out
        if '--keep-dm' not in flags:
            if not bias_complete(idx_cosmo):
                print(f'block for cosmology {idx_cosmo} failed verification, keeping DM files', flush=True)
                sys.exit(1)
            print(f'pruned DM files for cosmology {idx_cosmo}: {prune_dm(dm_dir)/1e9:.2f} GB freed', flush=True)

    print('done for cosmology %i' % idx_cosmo)
