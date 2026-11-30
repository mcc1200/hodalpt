'''

module for calculating summary statistics given DM particles, halos, or
galaxies in a box 


'''
from pyspectrum import pyspectrum as PyS


def Pk_periodic(xyz, w=None, Lbox=1000, Ngrid=360, rsd=False, Nmubin=10, fft='pyfftw', silent=True):  
    ''' calculate the powerspectrum given xyz positions 

    Parameters
    ----------
    xyz : 2d array 
        3xN array of object positions. 
    
    w : 1d array, optional 
        N-dim array of weights for objects (default: None) 

    Lbox : float, optional 
        box size in Mpc/h (default: 1000) 

    Ngrid : int, optional 
        FFT grid size (default:360)  

    rsd : bool or int, optional 
        If rsd == False, assumes there are no redshift-space distoritons and
        calculates the power spectrum monopole. 
        If rsd == 0, 1, 2, assumes there are redshift-space distortions and
        calculates power specturm multipoles along `rsd` axes. The value
        specifies the redshift-space LOS direction {0: 'x', 1: 'y', 2: 'z'}.
        (default: False) 

    Nmubin : int, optional
        number of Mu bins for (k, mu) binning. (default: 10)

    fft : string optional 
        fftw version to use. Options are 'pyfftw' and 'fortran'. (default: pyfftw) 

    silent : boolean, optional 
        if True nothing is printed. 


    Return
    ------
    spec : dictionary containing 
        * k : average k in k bin
        * p0k : monopole
        * p2k : quadrupole
        * p4k : hexadecapole
        * counts : number of modes in k bin
        * k_kmu : average k of (k,mu) bin
        * mu_kmu : average mu of (k,mu) bin
        * p_kmu : P(k,mu)
        * counts_kmu : number of modes in (k, mu) bin
    '''
    if isinstance(rsd, bool): 
        if rsd: 
            raise ValueError("If you want RSD, specify the LOS direction {0: 'x', 1: 'y', 2: 'z'}.")
        else: 
            # calculate power spectrum monopole using pyspectrum
            spec = PyS.Pk_periodic(xyz, w=w, Lbox=Lbox, Ngrid=Ngrid, fft=fft, silent=silent)
    else: 
        spec = PyS.Pk_periodic_rsd(xyz, w=w, Lbox=Lbox, Ngrid=Ngrid, rsd=rsd,
                            Nmubin=Nmubin, fft=fft, 
                            code='fortran', # by default uses the wrapped fortran code. 
                            silent=silent)
    return spec 


def B0_periodic(xyz, w=None, Lbox=2600, fft='pyfftw', silent=True):
    ''' calculate the bispectrum monopole for periodic box. 

    This function wraps `pyspectrum.Bk_periodic` with hardcoded choices 
    (Ngrid=360, step=3, Ncut=3, Nmax=40). Do not modify these choices as it
    will require recomputing the triangle counts which take forever. 

    :param xyz: 
        3xN dimensional array of the positions of objects (e.g. DM, halos,
        galaxies) 

    :param w: 
        N dimensional array of weights

    :param Lbox: (default: 2600.)
        box size 

    :param Ngrid: (default: Ngrid) 
        grid size 
    
    :return bispec: 
        dictionary containing the bispectrum. 
        bispec.keys() = 'meta', 'i_k1','i_k2','i_k3','p0k1','p0k2','p0k3','b123','q123','counts'
        bispec['meta'] is a dictionary with meta data regarding how the bispectrum is calculated
        and such.  i_k1, i_k2, i_k3 are the triangle side lenghts in units of fundmental mode
        p0k1, p0k2, p0k3 are corresponding powerspectrum values shot noise corrected. b123 is 
        the bispectrum also shot noise corrected and q123 is the reduced bispectrum (where both
        b123 and pk1pk2pk3 are shot noise corrected. 'counts' are the number of modes. 
    '''
    return PyS.Bk_periodic(xyz, w=w, Lbox=Lbox, Ngrid=360, step=3, Ncut=3, Nmax=40, fft=fft)

# ---------------------------------------------------------------------------
# multi-threaded bispectrum
# ---------------------------------------------------------------------------
import time

import numba
import numpy as np
import pyfftw
from numba import njit, prange

_B0_CHUNK = 2048   # cells per chunk: 40 shells x 2048 x 4 bytes = 330 KB, fits in L2
_B0_NBLOCK = 256   # blocks the grid is split into for the triangle sums. Fixed, NOT tied to
                   # the thread count: each block is summed in order by one thread and the
                   # blocks are then added in order, so the result is the same for any
                   # number of threads


@njit(parallel=True, fastmath=True, cache=True)
def _b0_shell_sumsq(shells):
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
def _b0_triangle_sums(shells, ti, tj, tl, nblock):
    '''sum over cells of shells[ti] * shells[tj] * shells[tl], for each triangle.

    shells : (nshell, ncell) float32
    ti, tj, tl : shell row of each triangle side; triangles sharing (ti, tj) must be contiguous
    nblock : number of independent blocks the cells are split into; the result depends on
             it at the rounding level, so keep it fixed (_B0_NBLOCK)
    '''
    ncell = shells.shape[1]
    ntri = ti.size
    out = np.zeros((nblock, ntri))
    for b in prange(nblock):
        lo = b * ncell // nblock
        hi = (b + 1) * ncell // nblock
        buf = np.empty(_B0_CHUNK)
        c0 = lo
        while c0 < hi:
            n = min(_B0_CHUNK, hi - c0)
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


def _b0_delta_shells(delta, Nmax, Ncut, step, nthreads):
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


def B0_periodic_threaded(xyz, w=None, Lbox=1000, nthreads=None, silent=True, timing=None):
    ''' multi-threaded version of `B0_periodic`: bispectrum monopole for a
    periodic box with the same hardcoded choices (Ngrid=360, step=3, Ncut=3,
    Nmax=40) and the same outputs as `pyspectrum.Bk_periodic(..., fft='pyfftw')`.

    Differences from `B0_periodic` are in how the work is done, not the estimator:
      * the k-shell FFTs use `nthreads` FFTW threads
      * the shells are stored as float32 (the values come out of a complex64 FFT)
      * the sum over triangles is done in numba, in parallel over fixed blocks of
        the grid, with products and sums accumulated in float64

    The result is bit-identical between runs and between thread counts on a given
    machine. It agrees with a double-precision pyspectrum to ~1e-12; a pyspectrum
    that stores the shells as float32 sums in single precision and is less accurate.

    :param xyz:
        3xN dimensional array of the positions of objects

    :param w:
        N dimensional array of weights

    :param Lbox: (default: 2600.)
        box size

    :param nthreads: (default: numba's current thread count)
        threads for the FFTs and the triangle sums

    :param timing:
        optional dict, filled with the seconds spent in each stage

    :return bispec:
        dictionary with 'meta', 'i_k1', 'i_k2', 'i_k3', 'p0k1', 'p0k2', 'p0k3',
        'p0k_sn', 'b123', 'b123_sn', 'q123', 'counts', as in `B0_periodic`
    '''
    Ngrid, step, Ncut, Nmax = 360, 3, 3, 40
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
    shells, Nk = _b0_delta_shells(delta, Nmax, Ncut, step, nthreads)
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
        p0k = _b0_shell_sumsq(shells) / Ngrid**3 / Nk[1:]          # p0k[j-1] <-> shell j
        rows = np.ascontiguousarray(tri - 1)
        bsum = _b0_triangle_sums(shells, rows[:, 0].copy(), rows[:, 1].copy(),
                                 rows[:, 2].copy(), _B0_NBLOCK)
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

def measure(xyz, Lbox=1000., nthreads=None):
    ''' summary statistics of one real-space galaxy catalog in a periodic box,
    with the fixed choices of the NLB flow training set: P0(k) (nbodykit FFTPower,
    Nmesh=256, dk=0.005, kmin=0.008, shot noise subtracted), the CIC count PDF
    (Nmesh=40, counts 0..84) and the bispectrum (`B0_periodic_threaded`).

    :param xyz:
        Nx3 dimensional array of the positions of objects (note: `B0_periodic_threaded`
        itself takes 3xN)

    :param Lbox: (default: 1000.)
        box size

    :param nthreads: (default: numba's current thread count)
        threads for the bispectrum

    :return res, T:
        res is a dictionary with 'ngs', 'k', 'nmodes', 'p0', 'shotnoise', 'cic_pdf',
        'cic_pdf_edges', 'i_k1', 'i_k2', 'i_k3', 'b123', 'q123'; T is a dictionary
        of the seconds spent in each stage
    '''
    from nbodykit.lab import ArrayCatalog, FFTPower
    pk_nmesh, pk_dk, pk_kmin = 256, 0.005, 0.008
    pdf_nmesh = 40
    pdf_bins = np.arange(-0.5, 85.5, 1)
    T = {}

    t0 = time.time()
    cat = ArrayCatalog({'Position': xyz}, BoxSize=Lbox)
    r   = FFTPower(cat, mode='2d', Nmesh=pk_nmesh, dk=pk_dk, kmin=pk_kmin,
                   Nmu=10, los=[0, 0, 1], poles=[0])
    poles = r.poles
    T['pk'] = time.time() - t0

    t0 = time.time()
    mesh  = cat.to_mesh(Nmesh=pdf_nmesh, BoxSize=Lbox, resampler='cic',
                        compensated=False, interlaced=False)
    field = mesh.paint(mode='real')
    counts = field.value.ravel() * (cat.csize / Lbox**3) * (Lbox / pdf_nmesh)**3
    pdf, edges = np.histogram(counts, bins=pdf_bins, density=False)
    T['pdf'] = time.time() - t0

    t0 = time.time()
    T_bk = {}
    bispec = B0_periodic_threaded(xyz.T, Lbox=Lbox, nthreads=nthreads, timing=T_bk)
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
