'''
collect_alpt.py: collect the sensitivity-analysis flow-trainset block files into one dataset.

Usage:
    python collect_alpt.py

Reads <SENSE_ROOT>/spec/spec.noRSD.<idx_cosmo>.h5 (written by pip_alpt.py, N_REAL
realizations per file) for every cosmology that has one and writes
sense_flow_trainset.hdf5 next to this script, one row per successful realization:

    idx_cosmo, idx_real   (N,)       row <-> theta_nlb[idx_cosmo, idx_real] in paramlist_alpt.h5
    theta (N, 80)         theta_NLB from the physically informed prior
    theta_hod (N, 6)      the HOD draw theta was conditioned on
    cosmo (N, 5), ngs (N,), shotnoise (N,)
    p0 (N, nk), b123 / q123 (N, ntri), cic_pdf (N, nbin)
    k, nmodes, i_k1, i_k2, i_k3, cic_pdf_edges   shared by all rows (cuts already applied)

Realizations flagged ok=False by pip_alpt.py are dropped, and a file that fails
to read is dropped entirely, so all per-row arrays line up. Rows are ordered by
(idx_cosmo, idx_real).
'''
import glob
import os
import time
from concurrent.futures import ProcessPoolExecutor

import h5py
import numpy as np

from pip_alpt import SENSE_ROOT, LBOX, PARAMFN, n_cosmo

out_dir = os.path.dirname(os.path.abspath(__file__))
out_fn  = f'{out_dir}/sense_flow_trainset.hdf5'

kmax        = 1.0
kmin_bispec = 0.0
k_fund      = 2 * np.pi / LBOX   # fundamental wavenumber
N_WORKERS   = 16

ROW_KEYS    = ('theta', 'theta_hod', 'ngs', 'shotnoise', 'p0', 'b123', 'q123', 'cic_pdf')
SHARED_KEYS = ('k', 'nmodes', 'i_k1', 'i_k2', 'i_k3', 'cic_pdf_edges')


def _cosmo_idx(fn):
    return int(os.path.basename(fn).split('.')[2])


def _load(fn):
    '''One block file -> dict of arrays restricted to ok realizations and the k cuts,
    or an error string.'''
    try:
        with h5py.File(fn, 'r') as f:
            ok = f['ok'][:]
            k  = f['k'][:]
            kmask = k <= kmax
            i_k = [f[key][:] for key in ('i_k1', 'i_k2', 'i_k3')]
            klim = np.all([(i * k_fund > kmin_bispec) & (i * k_fund <= kmax) for i in i_k], axis=0)
            d = dict(
                idx_real=np.flatnonzero(ok),
                theta=f['theta'][:][ok],
                theta_hod=f['theta_hod'][:][ok],
                cosmo=np.repeat(f['cosmo'][:][None, :], ok.sum(), axis=0),
                ngs=f['ngs'][:][ok],
                shotnoise=f['shotnoise'][:][ok],
                p0=f['p0'][:][ok][:, kmask],
                # float32: the bispectra are ~2.4 GB each in float64, too much for a login node
                b123=f['b123'][:][ok][:, klim].astype(np.float32),
                q123=f['q123'][:][ok][:, klim].astype(np.float32),
                cic_pdf=f['cic_pdf'][:][ok],
                # shared across realizations and files
                k=k[kmask], nmodes=f['nmodes'][:][kmask],
                i_k1=i_k[0][klim], i_k2=i_k[1][klim], i_k3=i_k[2][klim],
                cic_pdf_edges=f['cic_pdf_edges'][:],
            )
            d['n_real'] = len(ok)
        return d
    except Exception as e:
        return f'{type(e).__name__}: {e}'


def collect(out_fn):
    files = sorted(glob.glob(f'{SENSE_ROOT}/spec/spec.noRSD.*.h5'), key=_cosmo_idx)
    if not files:
        raise SystemExit(f'no block files found in {SENSE_ROOT}/spec')
    n_expected = n_cosmo()
    print(f'Found {len(files)}/{n_expected} block files in {SENSE_ROOT}/spec')

    t0 = time.time()
    with ProcessPoolExecutor(max_workers=N_WORKERS) as pool:
        loaded = list(pool.map(_load, files, chunksize=8))
    print(f'read in {time.time() - t0:.0f}s')

    blocks, idx, unreadable = [], [], []
    for fn, d in zip(files, loaded):
        if isinstance(d, str):
            print(f'  Skipping idx_cosmo={_cosmo_idx(fn)}: {d}')
            unreadable.append(_cosmo_idx(fn))
        else:
            blocks.append(d)
            idx.append(_cosmo_idx(fn))
    if not blocks:
        raise SystemExit('no readable block files')

    # the shared arrays must be identical in every file, or the rows are not comparable
    ref = blocks[0]
    for i, d in zip(idx, blocks):
        for key in SHARED_KEYS:
            if d[key].shape != ref[key].shape or not np.allclose(d[key], ref[key]):
                raise SystemExit(f'{key} in idx_cosmo={i} differs from idx_cosmo={idx[0]}')

    out = {'idx_cosmo': np.concatenate([np.full(len(d['idx_real']), i) for i, d in zip(idx, blocks)])}
    for key in ('idx_real', 'cosmo') + ROW_KEYS:   # pop: free each block's copy once it is concatenated
        out[key] = np.concatenate([d.pop(key) for d in blocks])
    for key in SHARED_KEYS:
        out[key] = ref[key]

    # report
    n_rows = len(out['idx_cosmo'])
    n_attempted = sum(d['n_real'] for d in blocks)
    missing = sorted(set(range(n_expected)) - set(idx) - set(unreadable))
    print(f'{n_rows} rows from {len(blocks)} cosmologies '
          f'({n_attempted - n_rows} of {n_attempted} realizations failed and were dropped)')
    if missing:
        print(f'{len(missing)} cosmologies have no block file; first few: {missing[:20]}')
    if unreadable:
        print(f'{len(unreadable)} unreadable block files: {unreadable}')
    for key in ('p0', 'b123', 'q123', 'cic_pdf'):
        n_bad = int((~np.isfinite(out[key])).any(axis=1).sum())
        if n_bad:
            print(f'WARNING: {n_bad} kept rows have non-finite {key}')

    tmp = out_fn + '.tmp'
    with h5py.File(tmp, 'w') as f:
        for key, val in out.items():
            f.create_dataset(key, data=val)
        f.attrs['kmax'] = kmax
        f.attrs['kmin_bispec'] = kmin_bispec
        f.attrs['n_cosmo_expected'] = n_expected
        f.attrs['n_cosmo_collected'] = len(blocks)
        with h5py.File(PARAMFN, 'r') as p:   # column names of cosmo, theta_hod, theta
            for key in ('COSMO_KEYS', 'HOD_KEYS', 'NLB_KEYS'):
                f.attrs[key] = p.attrs[key]
    os.replace(tmp, out_fn)
    print(f'Wrote {out_fn}: theta {out["theta"].shape}, theta_hod {out["theta_hod"].shape}, p0 {out["p0"].shape}, b123 {out["b123"].shape}')


if __name__ == '__main__':
    collect(out_fn)
