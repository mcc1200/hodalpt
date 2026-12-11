'''
Collect the rockstar+HOD block files into one evaluation set for the NLB flow.

Usage:
    python collect.py

(collect_sensetest.py does the same for the sense flow test set.)

Reads <LHC_ROOT>/<i_lhc>/bias/HOD/spec.noRSD.<i_lhc>.h5 (written by
rockstar_hod_LHC.py, N_REAL HOD draws per file) for every cosmology in
paramlist_hod_nlbflow.h5 and writes nlb_flow_hod_evalset.hdf5 next to this script,
one row per successful realization, with the layout and k cuts of
nlb_flow_trainset.hdf5 (so npe_utils.load_data reads it):

    idx_cosmo, idx_real   (N,)   row <-> theta_hod[idx_cosmo, idx_real] in paramlist_hod_nlbflow.h5
    i_lhc                 (N,)   Quijote LHC index of the row
    theta (N, 9) HOD_KEYS, cosmo (N, 5), ngs (N,), shotnoise (N,)
    p0 (N, nk), b123 / q123 (N, ntri), cic_pdf (N, nbin)
    k, nmodes, i_k1, i_k2, i_k3, cic_pdf_edges   shared by all rows (cuts already applied)

Realizations flagged ok=False are dropped; cosmologies whose block file is missing,
unreadable or still from the old pipeline are skipped and reported. Rows are
ordered by (idx_cosmo, idx_real).
'''
import os

import h5py
import numpy as np

from pathlib import Path

from rockstar_hod_LHC import LBOX, PARAMFN, hod_complete, lhc_paths

out_dir = os.path.dirname(os.path.abspath(__file__))
out_fn  = f'{out_dir}/nlb_flow_hod_evalset.hdf5'

# same cuts as nlb_sims/collect.py
kmax        = 1.0
kmin_bispec = 0.0
k_fund      = 2 * np.pi / LBOX   # fundamental wavenumber

ROW_KEYS    = ('theta', 'ngs', 'shotnoise', 'p0', 'b123', 'q123', 'cic_pdf')
SHARED_KEYS = ('k', 'nmodes', 'i_k1', 'i_k2', 'i_k3', 'cic_pdf_edges')


def _load(fn):
    '''One block file -> dict of arrays restricted to ok realizations and the k cuts.'''
    with h5py.File(fn, 'r') as f:
        ok = f['ok'][:]
        k  = f['k'][:]
        kmask = k <= kmax
        i_k = [f[key][:] for key in ('i_k1', 'i_k2', 'i_k3')]
        klim = np.all([(i * k_fund > kmin_bispec) & (i * k_fund <= kmax) for i in i_k], axis=0)
        return dict(
            n_real=len(ok),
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


def collect(out_fn, paramfn=PARAMFN):
    with h5py.File(paramfn, 'r') as f:
        i_lhc_all = f['i_lhc'][:]
        theta_hod = f['theta_hod'][:]
        hod_keys  = list(f.attrs['HOD_KEYS'])
        cosmo_keys = list(f.attrs['COSMO_KEYS'])

    blocks, idx, skipped = [], [], []
    for i, i_lhc in enumerate(i_lhc_all):
        if not hod_complete(i_lhc):
            skipped.append(i)
            continue
        d = _load(lhc_paths(i_lhc)['fname_HOD'])
        # the block must have been made from the current paramlist
        if not np.array_equal(d['theta'], theta_hod[i][d['idx_real']]):
            raise SystemExit(f'theta in the block file of idx_cosmo={i} (LHC {i_lhc}) is not '
                             f'theta_hod[{i}] of {Path(paramfn).name}')
        blocks.append(d)
        idx.append(i)
    if not blocks:
        raise SystemExit('no complete block files')

    # the shared arrays must be identical in every file, or the rows are not comparable
    ref = blocks[0]
    for i, d in zip(idx, blocks):
        for key in SHARED_KEYS:
            if d[key].shape != ref[key].shape or not np.allclose(d[key], ref[key]):
                raise SystemExit(f'{key} in idx_cosmo={i} differs from idx_cosmo={idx[0]}')

    out = {key: np.concatenate([d[key] for d in blocks]) for key in ('idx_real', 'cosmo') + ROW_KEYS}
    out['idx_cosmo'] = np.concatenate([np.full(len(d['idx_real']), i) for i, d in zip(idx, blocks)])
    out['i_lhc'] = i_lhc_all[out['idx_cosmo']]
    for key in SHARED_KEYS:
        out[key] = ref[key]

    # report
    n_rows = len(out['idx_cosmo'])
    n_attempted = sum(d['n_real'] for d in blocks)
    print(f'{n_rows} rows from {len(blocks)}/{len(i_lhc_all)} cosmologies '
          f'({n_attempted - n_rows} of {n_attempted} realizations failed and were dropped)')
    if skipped:
        print(f'{len(skipped)} cosmologies have no complete block file; idx_cosmo: {skipped[:20]}')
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
        f.attrs['n_cosmo_expected'] = len(i_lhc_all)
        f.attrs['n_cosmo_collected'] = len(blocks)
        f.attrs['HOD_KEYS'] = hod_keys
        f.attrs['COSMO_KEYS'] = cosmo_keys
    os.replace(tmp, out_fn)
    print(f'Wrote {out_fn}: theta {out["theta"].shape}, p0 {out["p0"].shape}, b123 {out["b123"].shape}')


if __name__ == '__main__':
    collect(out_fn)
