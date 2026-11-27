'''
bk_threaded.py: multi-threaded drop-in for hodalpt.stats.B0_periodic
(= pyspectrum.Bk_periodic with Ngrid=360, step=3, Ncut=3, Nmax=40).

Same estimator and same outputs; what changes is how the work is done:

  * the k-shell FFTs use `nthreads` FFTW threads
  * the shells are stored as float32 (their values already are: they come out
    of a complex64 FFT), halving the memory to ~7.5 GB
  * the sum over triangles is done in numba, in parallel over blocks of the
    grid, visiting each cache-sized chunk of cells once for all triangles
    instead of sweeping three full 360^3 arrays per triangle. Products and
    sums are accumulated in float64, as in the original.

    python bk_threaded.py [nthreads] [--compare] [--dm <ALPT dir>]

times it, and with --compare checks it against the original; --dm runs the test on
a clustered NLB galaxy catalog built from that directory's ALPT fields.
'''
import time

import numba
import numpy as np
import pyfftw
from numba import njit, prange
from pyspectrum import pyspectrum as PyS

CHUNK = 2048  # cells per chunk: 40 shells x 2048 x 4 bytes = 330 KB, fits in L2
NBLOCK = 256  # blocks the grid is split into for the triangle sums. Fixed, NOT tied to the
              # thread count: each block is summed in order by one thread and the blocks are
              # then added in order, so the result is the same for any number of threads


@njit(parallel=True, fastmath=True, cache=True)
def _shell_sumsq(shells):
    '''sum over cells of shell^2, for each shell (float64 accumulation).'''
    nsh, ncell = shells.shape
    out = np.zeros(nsh)
    for s in prange(nsh):
        acc = 0.0
        for x in range(ncell):
            v = np.float64(shells[s, x])
            acc += v * v
        out[s] = acc
    return out


@njit(parallel=True, fastmath=True, cache=True)
def _triangle_sums(shells, ti, tj, tl, nblock):
    '''sum over cells of shells[ti] * shells[tj] * shells[tl], for each triangle.

    shells : (nshell, ncell) float32
    ti, tj, tl : shell row of each triangle side; triangles sharing (ti, tj) must be contiguous
    nblock : number of independent blocks the cells are split into; the result depends on
             it at the rounding level, so keep it fixed (NBLOCK)
    '''
    ncell = shells.shape[1]
    ntri = ti.size
    out = np.zeros((nblock, ntri))
    for b in prange(nblock):
        lo = b * ncell // nblock
        hi = (b + 1) * ncell // nblock
        buf = np.empty(CHUNK)
        c0 = lo
        while c0 < hi:
            n = min(CHUNK, hi - c0)
            t = 0
            while t < ntri:
                i = ti[t]; j = tj[t]
                for x in range(n):  # shared by every triangle with this (i, j)
                    buf[x] = np.float64(shells[i, c0 + x]) * np.float64(shells[j, c0 + x])
                while t < ntri and ti[t] == i and tj[t] == j:
                    l = tl[t]
                    acc = 0.0
                    for x in range(n):
                        acc += buf[x] * np.float64(shells[l, c0 + x])
                    out[b, t] += acc
                    t += 1
            c0 += n
    return out.sum(axis=0)


def _delta_shells(delta, Nmax, Ncut, step, nthreads):
    '''FFT of delta(k) restricted to each k-shell; row j-1 holds shell j. Returns
    (shells (Nmax, Ngrid^3) float32, Nk).'''
    Ngrid = delta.shape[0]
    a = np.array([min(i, Ngrid - i) for i in range(Ngrid)])
    rk = np.sqrt(a[:, None, None]**2 + a[None, :, None]**2 + a[None, None, :]**2)
    irk = (rk / step + 0.5).astype(int)  # binning operation
    del rk
    Nk = np.bincount(irk.ravel(), minlength=Nmax + 1)[:Nmax + 1]

    tempK = pyfftw.empty_aligned((Ngrid, Ngrid, Ngrid), dtype='complex64')
    fftw_ob = pyfftw.builders.fftn(tempK, planner_effort='FFTW_ESTIMATE', threads=nthreads)

    shells = np.zeros((Nmax, Ngrid**3), dtype=np.float32)
    for j in range(Ncut // step, Nmax + 1):
        m = irk == j
        tempK[:] = 0.
        tempK[m] = delta[m]
        shells[j - 1] = fftw_ob(tempK).real.ravel()
    return shells, Nk


def Bk_periodic_threaded(xyz, w=None, Lbox=1000., Ngrid=360, step=3, Ncut=3, Nmax=40,
                         nthreads=None, silent=True, timing=None):
    '''Bispectrum monopole for a periodic box. Same inputs and outputs as
    pyspectrum.Bk_periodic(..., fft='pyfftw'); xyz is (3, N).

    nthreads : threads for the FFTs and the triangle sums (default: numba's current setting)
    timing   : optional dict, filled with the seconds spent in each stage
    '''
    assert Ngrid == 360, "pyspectrum only supports Ngrid=360"
    if nthreads is None:
        nthreads = numba.get_num_threads()
    T = {} if timing is None else timing

    N = xyz.shape[1]
    if w is None:
        w = np.ones(N)
    nbar = np.sum(w) / Lbox**3
    kf = 2 * np.pi / Lbox

    t0 = time.time()
    delta = PyS.FFT_periodic(xyz, w=w, Lbox=Lbox, Ngrid=Ngrid, fft='pyfftw', silent=silent)
    delta = PyS.reflect_delta(delta, Ngrid=Ngrid)
    T['grid+fft'] = time.time() - t0

    t0 = time.time()
    shells, Nk = _delta_shells(delta, Nmax, Ncut, step, nthreads)
    del delta
    T['shells'] = time.time() - t0

    counts = PyS._counts_Bk123(Ngrid=Ngrid, Nmax=Nmax, Ncut=Ncut, step=step, fft='pyfftw', silent=silent)

    # triangles, in the order of pyspectrum._Bk_periodic
    jmin = Ncut // step
    tri = np.array([(i, j, l) for i in range(jmin, Nmax + 1) for j in range(jmin, i + 1)
                    for l in range(max(i - j, jmin), j + 1)])
    cnt = counts[tri[:, 0] - 1, tri[:, 1] - 1, tri[:, 2] - 1]
    # pyspectrum's output arrays only line up if every triangle has modes
    assert np.all(cnt > 0), 'triangle with zero counts'

    t0 = time.time()
    old_threads = numba.get_num_threads()
    numba.set_num_threads(nthreads)
    try:
        p0k = _shell_sumsq(shells) / Ngrid**3 / Nk[1:]          # p0k[j-1] <-> shell j
        rows = np.ascontiguousarray(tri - 1)
        bsum = _triangle_sums(shells, rows[:, 0].copy(), rows[:, 1].copy(), rows[:, 2].copy(),
                              NBLOCK)
    finally:
        numba.set_num_threads(old_threads)
    del shells
    T['triangles'] = time.time() - t0

    i, j, l = tri.T
    fac = np.ones(len(tri))
    fac[(j == l) & (i == j)] = 6.
    fac[(i == j) & (j != l)] = 2.
    fac[(i == l) & (l != j)] = 2.
    fac[(j == l) & (l != i)] = 2.

    p1, p2, p3 = p0k[i - 1], p0k[j - 1], p0k[l - 1]
    b123 = bsum / cnt

    # units and shot-noise correction, as in pyspectrum.Bk_periodic
    p1, p2, p3 = (p * (2 * np.pi)**3 / kf**3 - 1. / nbar for p in (p1, p2, p3))
    b_sn = (p1 + p2 + p3) / nbar + 1. / nbar**2
    b123 = b123 * (2 * np.pi)**6 / kf**6 - b_sn

    return {
        'i_k1': i * step, 'i_k2': j * step, 'i_k3': l * step,
        'p0k1': p1, 'p0k2': p2, 'p0k3': p3, 'p0k_sn': 1. / nbar,
        'b123': b123, 'b123_sn': b_sn,
        'q123': b123 / (p1 * p2 + p1 * p3 + p2 * p3),
        'counts': cnt / (fac * float(Ngrid**3)),
        'meta': {'Lbox': Lbox, 'Ngrid': Ngrid, 'step': step, 'Ncut': Ncut, 'Nmax': Nmax,
                 'N': N, 'nbar': nbar, 'kf': kf},
    }


def _nlb_catalog(dm_dir, seed=3):
    '''A clustered test catalog: one conservative-prior NLB draw applied to the ALPT
    fields in dm_dir (nonlocal2, real space), as in the training set. Returns xyz (3, N).'''
    import os
    from hodalpt.sims import alpt as CS
    from hodalpt.priors import sample_bias_realspace_conservative
    theta = sample_bias_realspace_conservative(seed)
    xyz = CS.CSbox_galaxy(theta, None, os.path.join(dm_dir, ''), Ngrid=256, Lbox=1000., zsnap=0.5,
                          bias_model='nonlocal2', subgrid=True, silent=True, rsd=False)
    return xyz.T


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser(description='time the threaded bispectrum and compare it with pyspectrum')
    ap.add_argument('nthreads', type=int, nargs='?', default=numba.get_num_threads())
    ap.add_argument('--compare', action='store_true', help='also run the original and print the differences')
    ap.add_argument('--dm', type=str, default=None,
                    help='ALPT output directory: test on a clustered NLB galaxy catalog built from it '
                         '(default: 600,000 uniform random points)')
    args = ap.parse_args()
    nthreads = args.nthreads

    if args.dm is not None:
        xyz = _nlb_catalog(args.dm)
        print('clustered NLB catalog from %s: ngal = %i' % (args.dm, xyz.shape[1]), flush=True)
    else:
        xyz = np.random.default_rng(0).uniform(0., 1000., size=(3, 600_000))
        print('uniform random catalog: n = %i (q123 is ill-conditioned here: P - shot noise ~ 0)'
              % xyz.shape[1], flush=True)

    Bk_periodic_threaded(xyz[:, :1000], nthreads=nthreads)  # compile
    for _ in range(2):
        T = {}
        t0 = time.time()
        new = Bk_periodic_threaded(xyz, nthreads=nthreads, timing=T)
        print('threaded (%i threads): %.1f s  %s' % (nthreads, time.time() - t0,
              {k: round(v, 1) for k, v in T.items()}), flush=True)

    if args.compare:
        t0 = time.time()
        old = PyS.Bk_periodic(xyz, Lbox=1000., Ngrid=360, step=3, Ncut=3, Nmax=40, fft='pyfftw')
        print('original: %.1f s' % (time.time() - t0), flush=True)
        for key in ('i_k1', 'i_k2', 'i_k3', 'counts', 'p0k1', 'p0k2', 'p0k3', 'b123_sn', 'b123', 'q123'):
            a, b = np.asarray(old[key], float), np.asarray(new[key], float)
            assert a.shape == b.shape, (key, a.shape, b.shape)
            if np.array_equal(a, b):
                print('%-8s identical' % key)
            else:
                rel = np.abs(a - b) / np.abs(a)
                print('%-8s per-triangle relative difference: max = %.1e, median = %.1e'
                      % (key, rel.max(), np.median(rel)))
