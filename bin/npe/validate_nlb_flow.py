'''
validate_nlb_flow.py: validation of a q_phi(theta_NLB | cosmo, x) trial trained by
train_nlb.py: the TARP coverage test on the held-out cosmologies and, with --ppc,
a posterior predictive check against the rockstar+HOD evaluation set.

    python validate_nlb_flow.py --study-name <study> [--trial best|N] [--n-posterior 500]
    python validate_nlb_flow.py --study-name <study> --ppc [--no-tarp] [--n-ppc 50]

Reads, from <studies-dir> (default: ./studies):
    <study>/<study>.db            optuna study (best trial, name of the test file)
    <study>/<study>.<trial>.pt    posterior saved by train_nlb.py
    test_data.NLB.*.npz           x_test, y_test, active_idx of the held-out cosmologies
    test_data.NLB.*.npzx_norm.npz how train_nlb.py transformed ngs and the spectra (PPC)
and writes <study>/tarp.<trial>.png and tarp.<trial>.npz (ecp, alpha).

TARP is run in the Gaussianized space the flow is trained in, where all 45
parameters have unit scale.

PPC (--ppc; needs webonx, so run it where ALPT runs): three x_hod are picked from
data/nlb_flow_hod_evalset.hdf5, from three different cosmologies: low ngs, the one
closest to the fiducial cosmology and ngs, and high ngs. For each, n_ppc theta'_NLB ~ q_phi(. | cosmo, x_hod)
are run through CSbox_alpt (once, at the cosmology of x_hod) + CSbox_galaxy and
measured with hodalpt.stats.measure. Everything is cached in <study>/ppc.<trial>.h5
(a rerun resumes, and only replots once the cache is complete, unless --reselect), and plotted in
    <study>/ppc_p0.<trial>.png     P0(k), three panels side by side, with residuals
    <study>/ppc_q123.<trial>.png   Q(k1,k2,k3), three panels stacked, with residuals
The ALPT box has its own initial phases, not those of the Quijote box behind x_hod,
so the large-scale residuals include cosmic variance.
'''
import argparse
import os
import time
import traceback

import h5py
import numpy as np
import optuna
import tarp
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from npe_utils import gauss_to_nlb_theta, get_nlb_bounds_conservative, load_data

HERE = os.path.dirname(os.path.abspath(__file__))


def parse_args():
    p = argparse.ArgumentParser(description='TARP coverage test for an NLB flow trial')
    p.add_argument('--study-name', required=True)
    p.add_argument('--trial', default='best', help="trial number, or 'best' (lowest validation loss)")
    p.add_argument('--studies-dir', default=os.path.join(HERE, 'studies'))
    p.add_argument('--test-npz', default=None, help='test file (default: the one recorded in the study)')
    p.add_argument('--n-posterior', type=int, default=500, help='posterior samples per test sim')
    p.add_argument('--n-test', type=int, default=None, help='use only the first n test sims (quick look)')
    p.add_argument('--batch', type=int, default=500, help='test sims sampled per batch')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--no-tarp', action='store_true', help='skip the TARP test')
    g = p.add_argument_group('posterior predictive check')
    g.add_argument('--ppc', action='store_true', help='run (or replot) the PPC against the HOD evaluation set')
    g.add_argument('--hod-evalset', default=os.path.join(HERE, 'data', 'nlb_flow_hod_evalset.hdf5'))
    g.add_argument('--n-ppc', type=int, default=50, help='posterior samples simulated per x_hod')
    g.add_argument('--ngs-percentiles', type=float, nargs=2, default=[12.5, 87.5],
                   help='ngs percentiles of the low and high x_hod (default: middle of the bottom and top quartiles)')
    g.add_argument('--ngs-fid', type=float, default=NGS_FID, help='fiducial ngs: the middle x_hod is the one closest to it and to the fiducial cosmology')
    g.add_argument('--kmin', type=float, default=0.01, help='kmin of train_nlb.py')
    g.add_argument('--kmax', type=float, default=0.4, help='kmax of train_nlb.py')
    g.add_argument('--q-kmax-plot', type=float, default=None,
                   help='bispectrum figure: show triangles with largest side up to this k (default: --kmax, '
                        'i.e. exactly the triangles the flow saw; if larger, a dashed line marks kmax)')
    g.add_argument('--dm-root', default=None,
                   help='where the ALPT fields go, ~3 GB per cosmology (default: $SCRATCH/nlb_flow_ppc_dm, '
                        'or <study>/ppc_dm without $SCRATCH)')
    g.add_argument('--reselect', action='store_true',
                   help='redo the x_hod selection even if the cache is complete; panels whose x_hod changed are resimulated')
    g.add_argument('--keep-dm', action='store_true', help='keep the ALPT fields once the PPC is cached')
    return p.parse_args()


def load_trial(studies_dir, study_name, trial, device):
    '''Returns (posterior, trial number, test file name recorded by train_nlb.py or None).'''
    study_dir = os.path.join(studies_dir, study_name)
    study = optuna.load_study(study_name=study_name,
                              storage='sqlite:///%s/%s.db' % (study_dir, study_name))
    n = study.best_trial.number if trial == 'best' else int(trial)
    fqphi = os.path.join(study_dir, '%s.%i.pt' % (study_name, n))
    qphi = torch.load(fqphi, map_location=device, weights_only=False)
    return qphi, n, study.user_attrs.get('test_data')


def sample_test(qphi, x_test, n_posterior, batch, device):
    '''Posterior samples for every test sim: (n_posterior, N_test, n_par), Gaussianized space.'''
    out = []
    for i in range(0, len(x_test), batch):
        s = qphi.sample_batched((n_posterior,), x=x_test[i:i + batch].to(device),
                                show_progress_bars=False)
        out.append(s.cpu().numpy())
        print('  sampled %i/%i test sims' % (min(i + batch, len(x_test)), len(x_test)), flush=True)
    return np.concatenate(out, axis=1)


def nlb_samples_to_theta80(samples_t, active_idx, bounds=None):
    '''Gaussianized flow samples (..., 45) -> full physical NLB vector (..., 80), zeros in the
    void-row / 4th-column slots; theta80[i].reshape(5, 4, 4) is (alpha, beta, nmean, rhoeps, eps).'''
    if bounds is None:
        bounds = get_nlb_bounds_conservative()
    samples_t = np.asarray(samples_t)
    theta80 = np.zeros(samples_t.shape[:-1] + (80,))
    theta80[..., active_idx] = gauss_to_nlb_theta(samples_t, active_idx, bounds)
    return theta80


def plot_tarp(ecp, alpha, title, out_path):
    '''ecp: (n_bootstrap, n_alpha). Plots the median and the 2-sigma bootstrap band.'''
    lo, med, hi = np.percentile(ecp, [2.5, 50, 97.5], axis=0)
    fig, ax = plt.subplots(figsize=(4.5, 4.5))
    ax.plot([0, 1], [0, 1], 'k--', lw=1, label='ideal')
    ax.fill_between(alpha, lo, hi, alpha=0.3, lw=0)
    ax.plot(alpha, med, lw=1.5, label='TARP (95% bootstrap)')
    ax.set_xlabel('Credibility Level')
    ax.set_ylabel('Expected Coverage Probability')
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.set_title(title, fontsize=7)
    ax.legend(loc='upper left', frameon=False)
    fig.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close(fig)


# ======================================================================================
# posterior predictive check
# ======================================================================================
NGS_FID  = 444682      # fiducial galaxy number (ng_fid of the training cosmology prior)
SEED_IC  = 20261202    # ALPT IC seed of a PPC cosmology:  SEED_IC + i_lhc
SEED_GAL = 20261203    # galaxy seed of (panel p, sample s): SEED_GAL + (p * n_ppc + s) * 1000
NGRID, LBOX, ZSNAP = 256, 1000., 0.5
NLB_KEYS   = ('alpha', 'beta', 'nmean', 'rhoeps', 'eps')           # order of theta80.reshape(5, 4, 4)
COSMO_KEYS = ('Omega_m', 'Omega_b', 'h', 'n_s', 'sigma_8')
COSMO_FID  = np.array([0.3175, 0.049, 0.6711, 0.9624, 0.834])   # Quijote fiducial
DM_FILES = ['super_deltaBOX.dat', 'Tweb_.dat', 'TwebDelta_.dat',
            'VExEULz0.500.dat', 'VEyEULz0.500.dat', 'VEzEULz0.500.dat',
            'super_BOXposx.dat', 'super_BOXposy.dat', 'super_BOXposz.dat']
PPC_LABELS = ('low $n_g$', 'closest to fiducial', 'high $n_g$')


def build_x_hod(f, norm, kmin, kmax):
    """The flow input [cosmo, ngs, pdf, p0, q123] of every row of the HOD evaluation set,
    transformed as in train_nlb.py with the statistics it saved in *x_norm.npz."""
    _, cosmo, ngs, p0, _, q123, pdf, _ = load_data(f, kmin, kmax, has_p2=False, has_pdf=True)
    nolog = bool(norm['nolog'])
    ngs_col = np.abs(ngs.reshape(-1, 1)) if nolog else np.log1p(np.abs(ngs.reshape(-1, 1)))
    if bool(norm['ngs_zscore']):
        ngs_col = (ngs_col - float(norm['ngs_mean'])) / (float(norm['ngs_std']) + 1e-8)
    x_spec = np.hstack([pdf, p0, q123])
    x_spec = x_spec if nolog else np.sign(x_spec) * np.log1p(np.abs(x_spec))
    if bool(norm['spec_zscore']):
        x_spec = (x_spec - norm['mean']) / (norm['std'] + 1e-8)
    return np.hstack([cosmo, ngs_col, x_spec]).astype(np.float32)


def select_x_hod(ngs, cosmo, idx_cosmo, usable, percentiles, ngs_fid):
    """Rows of the evaluation set for the three panels, each from a different cosmology.
    Middle: the row closest to the fiducial cosmology AND ngs_fid, i.e. the smallest
    distance over (Om, Ob, h, ns, s8, log ngs), each in units of its spread over the
    evaluation set. Left / right: ngs closest to the low / high percentile."""
    z = np.column_stack([cosmo - COSMO_FID, np.log(ngs / ngs_fid)])
    z = z / z[usable].std(axis=0)
    dist = np.sqrt((z**2).sum(axis=1))
    dist[~usable] = np.inf
    mid = int(np.argmin(dist))
    print('fiducial panel: row %i is %.2f sigma from (fiducial cosmology, ngs_fid); per parameter '
          '(Om, Ob, h, ns, s8, log ngs): %s' % (mid, dist[mid], np.round(z[mid], 2)), flush=True)

    lo, hi = np.percentile(ngs[usable], percentiles)
    rows = [mid]
    for target in (lo, hi):
        cand = np.flatnonzero(usable & ~np.isin(idx_cosmo, idx_cosmo[rows]))
        rows.append(int(cand[np.argmin(np.abs(ngs[cand] - target))]))
    return [rows[1], rows[0], rows[2]]


def dm_missing(dm_dir):
    return [fn for fn in DM_FILES if not os.path.isfile(os.path.join(dm_dir, fn))
            or os.path.getsize(os.path.join(dm_dir, fn)) == 0]


def run_alpt(cosmo, dm_dir, seed):
    """ALPT DM fields for one cosmology, with the settings of the training set (alpt_nlb.py).
    Returns False, without running, if dm_dir already holds them."""
    if not dm_missing(dm_dir):
        print('  ALPT fields found in %s' % dm_dir, flush=True)
        return False
    from hodalpt.sims import alpt as CS
    t0 = time.time()
    cwd = os.getcwd()
    try:  # CSbox_alpt changes directory
        CS.CSbox_alpt(dict(zip(COSMO_KEYS, map(float, cosmo))), dm_dir, seed=seed, dgrowth_short=5.,
                      ngrid=NGRID, lbox=LBOX, zsnap=ZSNAP, lambdath_tweb=0., lambdath_twebdelta=0.,
                      Nmesh_ic=512, Nsample_ic=256, subgrid=True, return_pos=False, silent=True)
    finally:
        os.chdir(cwd)
    if dm_missing(dm_dir):
        raise RuntimeError('ALPT outputs incomplete in %s: missing %s' % (dm_dir, dm_missing(dm_dir)))
    print('  ALPT done in %.0f s' % (time.time() - t0), flush=True)
    return True


def simulate_ppc(theta80, dm_dir, seed0):
    """CSbox_galaxy + stats.measure for each row of theta80 (n, 80) on the fields in dm_dir.
    Returns dict of (n, ...) arrays; a sample whose bias model or measurement fails is NaN."""
    from hodalpt import stats
    from hodalpt.sims import alpt as CS
    out = None
    for s, th in enumerate(theta80):
        theta_gal = dict(zip(NLB_KEYS, th.reshape(5, 4, 4)))
        try:
            t0 = time.time()
            xyz = CS.CSbox_galaxy(theta_gal, None, os.path.join(dm_dir, ''), Ngrid=NGRID, Lbox=LBOX,
                                  zsnap=ZSNAP, bias_model='nonlocal2', subgrid=True, silent=True,
                                  rsd=False, seed=seed0 + s * 1000)
            res, _ = stats.measure(xyz, Lbox=LBOX)
            print('  sample %i/%i: ngal = %i  (%.0f s)' % (s + 1, len(theta80), res['ngs'], time.time() - t0),
                  flush=True)
        except Exception:
            print('  sample %i/%i FAILED:' % (s + 1, len(theta80)), flush=True)
            traceback.print_exc()
            continue
        if out is None:
            out = {key: np.full((len(theta80),) + np.shape(res[key]), np.nan)
                   for key in ('ngs', 'p0', 'q123', 'cic_pdf')}
            out.update({key: np.asarray(res[key]) for key in ('k', 'i_k1', 'i_k2', 'i_k3')})
        for key in ('ngs', 'p0', 'q123', 'cic_pdf'):
            out[key][s] = res[key]
    if out is None:
        raise RuntimeError('every PPC sample failed')
    return out


def run_ppc(args, qphi, trial, test_name, device, cache):
    """Fill the PPC cache: one group per panel, written when its samples are all simulated."""
    norm = np.load(os.path.join(args.studies_dir, test_name + 'x_norm.npz'))
    active_idx = np.load(os.path.join(args.studies_dir, test_name))['active_idx']
    with h5py.File(args.hod_evalset, 'r') as f:
        x_hod = build_x_hod(f, norm, args.kmin, args.kmax)
        hod = {key: f[key][...] for key in ('cosmo', 'ngs', 'p0', 'q123', 'cic_pdf', 'idx_cosmo',
                                             'idx_real', 'i_lhc', 'k', 'i_k1', 'i_k2', 'i_k3')}
    usable = np.isfinite(x_hod).all(axis=1)
    rows = select_x_hod(hod['ngs'], hod['cosmo'], hod['idx_cosmo'], usable, args.ngs_percentiles, args.ngs_fid)

    dm_root = args.dm_root or (os.path.join(os.environ['SCRATCH'], 'nlb_flow_ppc_dm')
                               if 'SCRATCH' in os.environ else
                               os.path.join(args.studies_dir, args.study_name, 'ppc_dm'))
    dm_root = os.path.abspath(dm_root)

    for p, row in enumerate(rows):
        i_lhc = int(hod['i_lhc'][row])
        print('PPC panel %i (%s): evalset row %i, LHC %i, HOD draw %i, ngs = %i'
              % (p, PPC_LABELS[p], row, i_lhc, hod['idx_real'][row], hod['ngs'][row]), flush=True)
        with h5py.File(cache, 'a') as f:
            g = f.get('panel%i' % p)
            if g is not None and g.attrs['row'] == row and g['theta80'].shape[0] == args.n_ppc:
                print('  already in %s' % cache, flush=True)
                continue
            if g is not None:
                del f['panel%i' % p]   # made for another selection or n_ppc

        torch.manual_seed(args.seed + p)
        samples_t = qphi.sample((args.n_ppc,), x=torch.from_numpy(x_hod[row:row + 1]).to(device),
                                show_progress_bars=False).cpu().numpy()
        theta80 = nlb_samples_to_theta80(samples_t, active_idx)

        dm_dir = os.path.join(dm_root, str(i_lhc))
        made_dm = run_alpt(hod['cosmo'][row], dm_dir, seed=SEED_IC + i_lhc)
        sim = simulate_ppc(theta80, dm_dir, seed0=SEED_GAL + p * args.n_ppc * 1000)
        for key in ('i_k1', 'i_k2', 'i_k3'):
            assert np.array_equal(sim[key], hod[key]), 'PPC and HOD triangles differ'
        assert np.allclose(sim['k'], hod['k']), 'PPC and HOD k bins differ'

        with h5py.File(cache, 'a') as f:
            g = f.create_group('panel%i' % p)
            g.attrs.update(row=row, i_lhc=i_lhc, idx_real=int(hod['idx_real'][row]), label=PPC_LABELS[p])
            g['cosmo'] = hod['cosmo'][row]
            g['theta80'] = theta80
            for key in ('ngs', 'p0', 'q123', 'cic_pdf'):
                g[key] = sim[key]
                g[key + '_hod'] = hod[key][row]
            for key in ('k', 'i_k1', 'i_k2', 'i_k3'):
                if key not in f:
                    f[key] = hod[key]
            f.attrs.update(kmin=args.kmin, kmax=args.kmax, study=args.study_name, trial=trial)
        if made_dm and not args.keep_dm:   # never delete fields this run did not make
            for fn in os.listdir(dm_dir):
                if fn.endswith('.dat') or fn.endswith('.DAT'):
                    os.remove(os.path.join(dm_dir, fn))


def ppc_complete(cache, n_ppc):
    if not os.path.isfile(cache):
        return False
    with h5py.File(cache, 'r') as f:
        return all('panel%i' % p in f and f['panel%i/theta80' % p].shape[0] == n_ppc for p in range(3))


def load_ppc(cache):
    with h5py.File(cache, 'r') as f:
        shared = {key: f[key][...] for key in ('k', 'i_k1', 'i_k2', 'i_k3')}
        shared['kmax'] = float(f.attrs['kmax'])
        panels = []
        for p in range(3):
            g = f['panel%i' % p]
            d = {key: g[key][...] for key in g}
            d.update({key: g.attrs[key] for key in g.attrs})
            panels.append(d)
    return shared, panels


def _panel_title(d):
    ok = np.isfinite(d['ngs'])
    c = d['cosmo']
    return ('%s:  LHC %i,  $\\Omega_m$ = %.3f,  $\\sigma_8$ = %.3f\n'
            '$n_g^{\\rm HOD}$ = %.2e,   $n_g^{\\rm PPC}$ = %.2e $\\pm$ %.1e   (%i samples)'
            % (d['label'], d['i_lhc'], c[0], c[4], d['ngs_hod'], np.median(d['ngs'][ok]),
               np.std(d['ngs'][ok]), ok.sum()))


def _draw_ppc(ax, ax_r, x, sims, obs, color, kmax_x, ylabel, rlabel):
    """Main panel: the PPC samples, their median and x_hod. Residual panel: (PPC - HOD) / HOD,
    each sample, the median and the 16-84% band."""
    sims = sims[np.isfinite(sims).all(axis=1)]
    for y in sims:
        ax.plot(x, y, color=color, lw=0.4, alpha=0.3)
    ax.plot(x, np.median(sims, axis=0), color=color, lw=1.5, label=r"median of $\theta'_{\rm NLB}\sim q_\phi$")
    ax.plot([], [], color=color, lw=0.6, alpha=0.6, label='%i posterior samples' % len(sims))
    ax.plot(x, obs, color='k', lw=1.5, label=r'$x_{\rm HOD}$')
    if kmax_x is not None:
        ax.axvline(kmax_x, color='k', ls='--', lw=1, alpha=0.6, label=r'$k_{\rm max}$ of the flow')
    ax.set_ylabel(ylabel)
    ax.tick_params(labelbottom=False)

    resid = (sims - obs) / obs
    lo, med, hi = np.percentile(resid, [16, 50, 84], axis=0)
    ax_r.fill_between(x, lo, hi, color=color, alpha=0.3, lw=0)
    ax_r.plot(x, med, color=color, lw=1.2)
    ax_r.axhline(0, color='k', lw=0.8, ls=':')
    if kmax_x is not None:
        ax_r.axvline(kmax_x, color='k', ls='--', lw=1, alpha=0.6)
    ax_r.set_ylim(-1, 1)
    ax_r.set_ylabel(rlabel)


def plot_ppc_p0(shared, panels, out_path):
    """P0(k): the three x_hod side by side, residuals underneath each."""
    k = shared['k']
    fig, axes = plt.subplots(2, 3, figsize=(16, 6), sharex=True,
                             gridspec_kw=dict(height_ratios=[3, 1]))
    for p, d in enumerate(panels):
        ax, ax_r = axes[0, p], axes[1, p]
        _draw_ppc(ax, ax_r, k, d['p0'], d['p0_hod'], 'C0', shared['kmax'],
                  r'$P_0(k)\;[({\rm Mpc}/h)^3]$', r'$\Delta P_0 / P_0^{\rm HOD}$')
        ax.set_xscale('log'); ax.set_yscale('log')
        ax.set_xlim(k[0], k[-1])
        ticks = [t for t in (0.02, 0.05, 0.1, 0.2, 0.4, 0.8) if k[0] <= t <= k[-1]]
        ax_r.set_xticks(ticks)
        ax_r.set_xticklabels(['%g' % t for t in ticks])
        ax_r.minorticks_off()
        ax.set_title(_panel_title(d), fontsize=9)
        ax_r.set_xlabel(r'$k\;[h\,{\rm Mpc}^{-1}]$')
        if p == 0:
            ax.legend(loc='lower left', fontsize=8, frameon=False)
    plt.tight_layout()
    fig.subplots_adjust(hspace=0.06)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_ppc_q123(shared, panels, out_path, kmax_plot):
    """Q(k1, k2, k3): the three x_hod stacked, residuals underneath each. Triangles are
    ordered by their largest side k1 (then k2, k3), so the triangles the flow saw
    (all sides <= kmax, i.e. k1 <= kmax) are a contiguous block at the left: by default
    only those are shown; with kmax_plot > kmax a dashed line marks where they end."""
    kf = 2 * np.pi / LBOX
    k1, k2, k3 = (shared[key] * kf for key in ('i_k1', 'i_k2', 'i_k3'))   # k1 >= k2 >= k3
    order = np.lexsort((k3, k2, k1))
    order = order[k1[order] <= kmax_plot]
    k1s = k1[order]
    x = np.arange(len(order))
    n_flow = np.searchsorted(k1s, shared['kmax'], side='right')   # triangles the flow saw
    x_kmax = n_flow - 0.5 if n_flow < len(x) else None
    # ticks: the first triangle of each round value of k1
    tick_k = np.arange(0.05, kmax_plot + 1e-6, 0.05)
    tick_x = np.searchsorted(k1s, tick_k - 0.5 * kf)
    keep = []   # from the right, drop ticks closer than 4% of the axis to the one kept before
    for i in range(len(tick_k) - 1, -1, -1):
        if tick_x[i] < len(x) and (not keep or tick_x[keep[-1]] - tick_x[i] > 0.04 * len(x)):
            keep.append(i)
    tick_x, tick_k = tick_x[keep[::-1]], tick_k[keep[::-1]]

    fig, axes = plt.subplots(6, 1, figsize=(13, 15),
                             gridspec_kw=dict(height_ratios=[3, 1, 3, 1, 3, 1]))
    for p, d in enumerate(panels):
        ax, ax_r = axes[2 * p], axes[2 * p + 1]
        _draw_ppc(ax, ax_r, x, d['q123'][:, order], d['q123_hod'][order], 'C3', x_kmax,
                  r'$Q(k_1, k_2, k_3)$', r'$\Delta Q / Q^{\rm HOD}$')
        lo, hi = np.nanpercentile(np.vstack([d['q123'][:, order], d['q123_hod'][order][None]]), [0.5, 99.5])
        ax.set_ylim(lo - 0.1 * (hi - lo), hi + 0.1 * (hi - lo))
        ax.set_title(_panel_title(d), fontsize=9, loc='left')
        for a in (ax, ax_r):
            a.set_xlim(x[0], x[-1])
            a.set_xticks(tick_x)
        ax_r.set_xticklabels(['%.2f' % t for t in tick_k])
        ax_r.set_xlabel(r'%i triangle configurations, ordered by largest side $k_1\;[h\,{\rm Mpc}^{-1}]$' % len(x))
        if p == 0:
            ax.legend(loc='lower right', bbox_to_anchor=(1., 1.), fontsize=8, frameon=False, ncol=4)   # above the axes
    plt.tight_layout()
    # pull each residual panel up against its main panel
    for p in range(3):
        top, bot = axes[2 * p].get_position(), axes[2 * p + 1].get_position()
        axes[2 * p + 1].set_position([bot.x0, bot.y0, bot.width, top.y0 - bot.y0 - 0.004])
    fig.savefig(out_path, dpi=150)
    plt.close(fig)



if __name__ == '__main__':
    args = parse_args()
    args.studies_dir = os.path.abspath(args.studies_dir)   # CSbox_alpt changes directory
    device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)  # tarp draws its reference points and bootstrap with numpy

    qphi, trial, test_name = load_trial(args.studies_dir, args.study_name, args.trial, device)
    study_dir = os.path.join(args.studies_dir, args.study_name)

    if not args.no_tarp:
        test_npz = args.test_npz or (test_name and os.path.join(args.studies_dir, test_name))
        if not test_npz or not os.path.isfile(test_npz):
            raise SystemExit('test file not found (%s): pass --test-npz' % test_npz)

        test = np.load(test_npz)
        x_test = torch.from_numpy(test['x_test'])[:args.n_test]
        y_test = test['y_test'][:args.n_test]          # (N_test, 45) Gaussianized
        print('study %s, trial %i: %i test sims from %s' % (args.study_name, trial, len(y_test), test_npz))

        samples = sample_test(qphi, x_test, args.n_posterior, args.batch, device)

        # norm=False: the Gaussianized parameters already share a scale
        ecp, alpha = tarp.get_tarp_coverage(samples, y_test, norm=False, bootstrap=True)
        med = np.median(ecp, axis=0)
        print('max |ECP - alpha| = %.3f (ECP above the diagonal: under-confident; below: over-confident)'
              % np.abs(med - alpha).max())

        np.savez(os.path.join(study_dir, 'tarp.%i.npz' % trial), ecp=ecp, alpha=alpha)
        out_png = os.path.join(study_dir, 'tarp.%i.png' % trial)
        plot_tarp(ecp, alpha, '%s  trial %i' % (args.study_name, trial), out_png)
        print('wrote', out_png)

    if args.ppc:
        if test_name is None:
            raise SystemExit('the study does not record its test file (older train_nlb.py)')
        cache = os.path.join(study_dir, 'ppc.%i.h5' % trial)
        if args.reselect or not ppc_complete(cache, args.n_ppc):
            run_ppc(args, qphi, trial, test_name, device, cache)
        shared, panels = load_ppc(cache)
        for name, plot in (('ppc_p0', lambda o: plot_ppc_p0(shared, panels, o)),
                           ('ppc_q123', lambda o: plot_ppc_q123(shared, panels, o, args.q_kmax_plot or shared['kmax']))):
            out_png = os.path.join(study_dir, '%s.%i.png' % (name, trial))
            plot(out_png)
            print('wrote', out_png)
