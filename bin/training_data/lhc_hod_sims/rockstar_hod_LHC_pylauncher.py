'''
rockstar_hod_LHC_pylauncher.py

Runs rockstar_hod_LHC.py (Rockstar halos + the N_REAL HOD draws of one LHC
cosmology) for the cosmologies in the paramlist file across TACC nodes
with pylauncher. One task = one cosmology. i0, i1 are ROW indices (idx_cosmo in
[i0, i1), clipped to the number of rows), not LHC indices.

    1. python rockstar_hod_LHC_pylauncher.py check 0 100
    2. python rockstar_hod_LHC_pylauncher.py run   0 3 --nodes 1 --time 1 --queue development --measure
    3. python rockstar_hod_LHC_pylauncher.py run   0 100 --nodes 2 --time 2
    4. python rockstar_hod_LHC_pylauncher.py check 0 100

Add --paramfn paramlist_hod_senseflow.hdf5 to every call for the sense flow test set
(900 cosmologies; default is paramlist_hod_nlbflow.h5, the NLB flow test set).

`run` skips cosmologies whose block file (<i_lhc>/bias/HOD/spec.noRSD.<i_lhc>.h5,
new layout, all N_REAL realizations) is already written. Spec files from the old
pipeline count as not done and are replaced. An interrupted cosmology resumes from
its .partial checkpoint when `run` is called again.

Each task gets --cores-per-task cores (tasks/node = 128 // cores-per-task), which
the threaded bispectrum uses. Use --measure on the smoke test to get the peak
memory and wall time of a task before choosing --nodes and --time.

Do NOT call the 'launch' subcommand directly; the SLURM script invokes it.
'''
import os
import sys
import numpy as np

from rockstar_hod_LHC import PARAMFN, hod_complete, load_params, n_cosmo, partial_path, lhc_paths

SCRIPTDIR = os.path.dirname(os.path.abspath(__file__))
WORKER = os.path.join(SCRIPTDIR, 'rockstar_hod_LHC.py')


def cosmo_batch(i0, i1, paramfn):
    '''Cosmology indices [i0, i1) (rows of the paramlist file), clipped to its length.'''
    return list(range(i0, min(i1, n_cosmo(paramfn))))


def _i_lhc(idx_cosmo, paramfn):
    return load_params(idx_cosmo, paramfn)[0]


def run_rockstar_hod_LHC_pylauncher(idx_batch, tag, paramfn, nodes=2, time=2., queue='normal',
                                    cores=10, measure=False):
    '''Submit rockstar_hod_LHC.py for each cosmology index in idx_batch via pylauncher.

    measure : wrap each task in `/usr/bin/time -v`, so its log ends with the
        task's peak memory ("Maximum resident set size") and wall time. sacct
        does not see pylauncher tasks, so this is the only way to get them.'''
    workdir = os.environ.get('WORK', os.getcwd())
    scratch = os.environ.get('SCRATCH', workdir)

    todo = [i for i in idx_batch if not hod_complete(_i_lhc(i, paramfn))]
    print('%i in batch: %i already complete, %i to run'
          % (len(idx_batch), len(idx_batch) - len(todo), len(todo)))
    if not todo:
        print('nothing to submit')
        return None

    hr = int(np.floor(time))
    mn = int((time * 60) % 60)

    logdir = os.path.join(scratch, 'rockstar_hod_LHC_logs_%s' % tag)
    os.makedirs(logdir, exist_ok=True)
    cmdfile = os.path.join(scratch, 'rockstar_hod_LHC_cmds_%s.txt' % tag)
    with open(cmdfile, 'w') as f:
        prefix = '/usr/bin/time -v ' if measure else ''
        for i in todo:
            f.write('%spython %s %i --paramfn %s > %s/cosmo_%i.log 2>&1\n'
                    % (prefix, WORKER, i, paramfn, logdir, i))
    print('wrote %i commandlines to %s' % (len(todo), cmdfile))

    pyl_workdir_base = os.path.join(scratch, 'pylauncher_rockstar_hod_LHC_%s' % tag)

    slurm = '\n'.join([
        '#!/bin/bash',
        '#SBATCH -J rockstar_hod_LHC.%s' % tag,
        '#SBATCH -o %s/rockstar_hod_LHC.%s.%%j.out' % (workdir, tag),
        '#SBATCH -e %s/rockstar_hod_LHC.%s.%%j.err' % (workdir, tag),
        '#SBATCH -p %s' % queue,
        '#SBATCH -N %i' % nodes,
        '#SBATCH -n %i' % (nodes * 128),
        '#SBATCH --time=%s:%s:00' % (str(hr).zfill(2), str(mn).zfill(2)),
        '#SBATCH -A AST25023',
        '',
        'module purge',
        'module load intel',
        'module load impi',
        'module load fftw3/3.3.10',
        'module load gsl',
        '',
        'unset PYTHONPATH',
        'source ~/.bashrc',
        '',
        'conda activate simbig',
        'module load pylauncher',
        '',
        '# the cores pylauncher reserves per task are this task\'s own, so let',
        '# the threaded bispectrum use them',
        'export OMP_NUM_THREADS=%i' % cores,
        '# numba otherwise sizes its thread pool to the whole node, in each task',
        'export NUMBA_NUM_THREADS=%i' % cores,
        'export HDF5_USE_FILE_LOCKING=FALSE',
        '',
        'python %s launch %s %s_${SLURM_JOB_ID} %i'
        % (os.path.abspath(__file__), cmdfile, pyl_workdir_base, cores),
        '',
    ])

    slurmfile = os.path.join(workdir, 'rockstar_hod_LHC_pylauncher_%s.slurm' % tag)
    with open(slurmfile, 'w') as f:
        f.write(slurm)
    print('submitting %s' % slurmfile)
    os.system('sbatch %s' % slurmfile)
    return None


def check_rockstar_hod_LHC(idx_batch, paramfn):
    '''Print status counts for idx_batch.'''
    done, partial, old, todo = [], [], [], []
    for i in idx_batch:
        i_lhc = _i_lhc(i, paramfn)
        fname = lhc_paths(i_lhc)['fname_HOD']
        if hod_complete(i_lhc):
            done.append(i)
        elif os.path.isfile(partial_path(fname)):
            partial.append(i)
        elif fname.is_file():
            old.append(i)
        else:
            todo.append(i)
    print('%i in batch: %i complete, %i interrupted (checkpoint present), '
          '%i with only an old-pipeline spec file, %i not started'
          % (len(idx_batch), len(done), len(partial), len(old), len(todo)))
    if partial:
        print('interrupted idx_cosmo:', partial[:20])
    return None


if __name__ == '__main__':
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)

    if sys.argv[1] == 'launch':
        import pylauncher
        cmdfile, pyl_workdir, cores = sys.argv[2], sys.argv[3], int(sys.argv[4])
        pylauncher.ClassicLauncher(cmdfile, workdir=pyl_workdir, debug='job', delay=0.01, cores=cores)
        sys.exit(0)

    import argparse
    p = argparse.ArgumentParser()
    p.add_argument('cmd', choices=['run', 'check'])
    p.add_argument('i0', type=int)
    p.add_argument('i1', type=int)
    p.add_argument('--paramfn', default=str(PARAMFN), help='paramlist file: which test set to run')
    p.add_argument('--nodes', type=int, default=2)
    p.add_argument('--time', type=float, default=2.)
    p.add_argument('--queue', type=str, default='normal')
    p.add_argument('--cores-per-task', type=int, default=10)
    p.add_argument('--measure', action='store_true',
                   help='log per-task peak memory and wall time via /usr/bin/time -v')
    args = p.parse_args()

    paramfn = os.path.abspath(args.paramfn)   # the tasks run from another directory
    batch = cosmo_batch(args.i0, args.i1, paramfn)
    if args.cmd == 'run':
        tag = '%s_%i_%i' % (os.path.basename(paramfn).split('.')[0], args.i0, args.i1)
        run_rockstar_hod_LHC_pylauncher(batch, tag, paramfn, nodes=args.nodes,
                                        time=args.time, queue=args.queue, cores=args.cores_per_task,
                                        measure=args.measure)
    else:
        check_rockstar_hod_LHC(batch, paramfn)
