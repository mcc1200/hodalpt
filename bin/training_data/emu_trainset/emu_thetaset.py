'''
emu_thetaset.py: training set for the emulator flow q(theta_NLB | theta_HOD, cosmo).

Samples n_nlb (100) theta_NLB from q_phi(theta_NLB | cosmo, x_hod) (the NLB flow trained by
npe/train_nlb.py, passed with --study-name) at every row of nlb_flow_hod_evalset.hdf5: the
2k rockstar+HOD sims, 100 cosmologies x 20 theta_HOD. No simulations are run, only the flow.

Total 200,000 (theta_NLB, theta_HOD, cosmo) rows: 100 cosmologies, 20 theta_HOD per
cosmology, 100 theta_NLB per (cosmology, theta_HOD).

    conda activate simbig
    python emu_thetaset.py --study-name <study> [--trial best|N] [--n-nlb 100]

Output: emu_flow_trainset.hdf5 (default: npe/data/), ordered by (evalset row, sample):

    theta_nlb_gauss (N, 45)  flow samples in the Gaussianized space of train_nlb.py
    theta_nlb       (N, 45)  the same in physical units; column j is entry active_idx[j]
                             of the (80,) NLB vector (alpha, beta, nmean, rhoeps, eps; 4x4 each)
    theta_hod       (N, 9)   HOD_KEYS
    cosmo           (N, 5)   COSMO_KEYS
    ngs             (N,)     galaxy number of the HOD sim
    idx_row         (N,)     row of nlb_flow_hod_evalset.hdf5 the sample was conditioned on
    idx_cosmo, idx_real, i_lhc (N,)   as in the evalset; split train / test on idx_cosmo
    active_idx      (45,)
'''
import argparse
import os
import sys

import h5py
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
NPE = os.path.abspath(os.path.join(HERE, '..', '..', 'npe'))
sys.path.insert(0, NPE)
from npe_utils import PARAM_NAMES, gauss_to_nlb_theta, get_nlb_bounds_conservative   # noqa: E402
from validate_nlb_flow import build_x_hod, load_trial                                 # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--study-name', required=True)
    p.add_argument('--trial', default='best', help="trial number, or 'best' (lowest validation loss)")
    p.add_argument('--studies-dir', default=os.path.join(NPE, 'studies'))
    p.add_argument('--hod-evalset', default=os.path.join(NPE, 'data', 'nlb_flow_hod_evalset.hdf5'))
    p.add_argument('-o', '--output', default=os.path.join(NPE, 'data', 'emu_flow_trainset.hdf5'))
    p.add_argument('--n-nlb', type=int, default=100, help='theta_NLB samples per HOD sim')
    p.add_argument('--batch', type=int, default=250, help='HOD sims sampled per batch')
    p.add_argument('--kmin', type=float, default=0.01, help='kmin of train_nlb.py')
    p.add_argument('--kmax', type=float, default=0.4, help='kmax of train_nlb.py')
    p.add_argument('--seed', type=int, default=0)
    return p.parse_args()


if __name__ == '__main__':
    args = parse_args()
    device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    torch.manual_seed(args.seed)

    qphi, trial, test_name = load_trial(args.studies_dir, args.study_name, args.trial, device)
    if test_name is None:
        raise SystemExit('the study does not record its test file (older train_nlb.py)')
    norm_x = np.load(os.path.join(args.studies_dir, test_name + 'x_norm.npz'))
    active_idx = np.load(os.path.join(args.studies_dir, test_name))['active_idx']

    with h5py.File(args.hod_evalset, 'r') as f:
        x_hod = build_x_hod(f, norm_x, args.kmin, args.kmax)
        hod = {key: f[key][...] for key in ('theta', 'cosmo', 'ngs', 'idx_cosmo', 'idx_real', 'i_lhc')}
        hod_keys, cosmo_keys = list(f.attrs['HOD_KEYS']), list(f.attrs['COSMO_KEYS'])
    rows = np.flatnonzero(np.isfinite(x_hod).all(axis=1))
    print('study %s, trial %i: %i of %i HOD rows usable (%i cosmologies), %i theta_NLB each'
          % (args.study_name, trial, len(rows), len(x_hod), len(np.unique(hod['idx_cosmo'][rows])), args.n_nlb),
          flush=True)

    samples = []
    for i in range(0, len(rows), args.batch):
        x = torch.from_numpy(x_hod[rows[i:i + args.batch]]).to(device)
        s = qphi.sample_batched((args.n_nlb,), x=x, show_progress_bars=False)    # (n_nlb, batch, 45)
        samples.append(s.cpu().numpy().transpose(1, 0, 2))
        print('  sampled %i/%i rows' % (min(i + args.batch, len(rows)), len(rows)), flush=True)
    theta_t = np.concatenate(samples).reshape(-1, len(active_idx))               # (N, 45), Gaussianized
    # the bounds train_nlb.py Gaussianized theta with
    bounds = get_nlb_bounds_conservative()
    theta = gauss_to_nlb_theta(theta_t, active_idx, bounds)
    theta = np.clip(theta, *bounds[active_idx].T)    # 10**log10(bound) can round ~1e-16 outside
    if not (np.isfinite(theta_t).all() and np.isfinite(theta).all()):
        raise SystemExit('non-finite theta_NLB samples')
    idx_row = np.repeat(rows, args.n_nlb)

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    tmp = args.output + '.tmp'
    with h5py.File(tmp, 'w') as f:
        f['theta_nlb_gauss'] = theta_t.astype(np.float32)
        f['theta_nlb'] = theta
        f['theta_hod'] = hod['theta'][idx_row]
        for key in ('cosmo', 'ngs', 'idx_cosmo', 'idx_real', 'i_lhc'):
            f[key] = hod[key][idx_row]
        f['idx_row'] = idx_row
        f['active_idx'] = active_idx
        f.attrs.update(study=args.study_name, trial=trial, n_nlb=args.n_nlb, seed=args.seed,
                       kmin=args.kmin, kmax=args.kmax, hod_evalset=os.path.basename(args.hod_evalset),
                       HOD_KEYS=hod_keys, COSMO_KEYS=cosmo_keys,
                       # names of the theta_nlb columns (active_idx < 80: no RSD block)
                       NLB_KEYS=PARAM_NAMES[:len(active_idx)])
    os.replace(tmp, args.output)
    print('wrote %s: theta_nlb %s, theta_hod %s, cosmo %s'
          % (args.output, theta.shape, (len(idx_row), hod['theta'].shape[1]), (len(idx_row), hod['cosmo'].shape[1])))
