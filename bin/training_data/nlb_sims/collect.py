'''
Collect the NLB flow-trainset block files into one dataset.

Usage:
    python collect.py

Reads <NLB_ROOT>/spec/spec.noRSD.<idx_cosmo>.h5 (written by alpt_nlb.py, N_REAL
realizations per file) for every cosmology that has one and writes
nlb_flow_trainset.hdf5 next to this script, one row per successful realization:

    idx_cosmo, idx_real   (N,)       row <-> theta_nlb[idx_cosmo, idx_real] in paramlist.h5
    theta (N, 80), cosmo (N, 5), ngs (N,), shotnoise (N,)
    p0 (N, nk), b123 / q123 (N, ntri), cic_pdf (N, nbin)
    k, nmodes, i_k1, i_k2, i_k3, cic_pdf_edges   shared by all rows (cuts already applied)

With WIDENED_NLB_PRIOR (set in alpt_nlb.py) the block files, paramlist and output all
carry a _wide suffix, and idx_cosmo is offset by WIDE_IDX_OFFSET: its cosmologies are not
those of paramlist.h5, so no idx_cosmo is shared when the two datasets are combined.
idx_cosmo - WIDE_IDX_OFFSET is the row of paramlist_wide.h5.

Realizations flagged ok=False by alpt_nlb.py are dropped, and a file that fails
to read is dropped entirely, so all per-row arrays line up. Rows are ordered by
(idx_cosmo, idx_real).
'''
import glob
import os
import time
from concurrent.futures import ProcessPoolExecutor

import h5py
import numpy as np

from alpt_nlb import NLB_ROOT, LBOX, n_cosmo, WIDENED_NLB_PRIOR
suffix = "_wide" if WIDENED_NLB_PRIOR else ""
out_dir = os.path.dirname(os.path.abspath(__file__))
out_fn  = f'{out_dir}/nlb_flow_trainset{suffix}.hdf5'

kmax        = 1.0
kmin_bispec = 0.0
k_fund      = 2 * np.pi / LBOX   # fundamental wavenumber
N_WORKERS   = 16
WIDE_IDX_OFFSET = 2000           # number of cosmologies in paramlist.h5

ROW_KEYS    = ('theta', 'ngs', 'shotnoise', 'p0', 'b123', 'q123', 'cic_pdf')
SHARED_KEYS = ('k', 'nmodes', 'i_k1', 'i_k2', 'i_k3', 'cic_pdf_edges')


def _cosmo_idx(fn):
    '''spec.noRSD.12.h5 or spec.noRSD.12_wide.h5 -> 12'''
    return int(os.path.basename(fn).split('.')[2].removesuffix('_wide'))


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
                cosmo=np.repeat(f['cosmo'][:][None, :], ok.sum(), axis=0),
                ngs=f['ngs'][:][ok],
                shotnoise=f['shotnoise'][:][ok],
                p0=f['p0'][:][ok][:, kmask],
                b123=f['b123'][:][ok][:, klim],
                q123=f['q123'][:][ok][:, klim],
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


def collect(out_fn, widened=WIDENED_NLB_PRIOR):
    suffix = "_wide" if widened else ""
    files = glob.glob(f"{NLB_ROOT}/spec/spec.noRSD.*{suffix}.h5")
    if not widened:
        files = [f for f in files if not f.endswith("_wide.h5")]
    files = sorted(files, key=_cosmo_idx)
    if not files:
        raise SystemExit(f'no block files found in {NLB_ROOT}/spec')
    n_expected = n_cosmo()
    print(f'Found {len(files)}/{n_expected} block files in {NLB_ROOT}/spec')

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

    out = {key: np.concatenate([d[key] for d in blocks]) for key in ('idx_real', 'cosmo') + ROW_KEYS}
    out['idx_cosmo'] = np.concatenate([np.full(len(d['idx_real']), i) for i, d in zip(idx, blocks)])
    if widened:
        out['idx_cosmo'] += WIDE_IDX_OFFSET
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
        f.attrs['idx_cosmo_offset'] = WIDE_IDX_OFFSET if widened else 0
        f.attrs['n_cosmo_expected'] = n_expected
        f.attrs['n_cosmo_collected'] = len(blocks)
    os.replace(tmp, out_fn)
    print(f'Wrote {out_fn}: theta {out["theta"].shape}, p0 {out["p0"].shape}, b123 {out["b123"].shape}')


if __name__ == '__main__':
    collect(out_fn)
