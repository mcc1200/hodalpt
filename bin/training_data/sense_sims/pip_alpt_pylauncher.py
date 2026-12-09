'''
pip_alpt_pylauncher.py

Runs pip_alpt.py (ALPT + the N_REAL physically-informed-prior NLB realizations of one cosmology) for
batches of the cosmologies in paramlist_alpt.h5 across TACC nodes with pylauncher.
One task = one cosmology. i0, i1 are ROW indices (idx_cosmo in [i0, i1),
clipped to the number of rows). Per batch:

    1. python pip_alpt_pylauncher.py check 0 280            # status
    2. python pip_alpt_pylauncher.py run   0 280 --nodes 4 --time 4
    3. python pip_alpt_pylauncher.py check 0 280            # all blocks complete?

`run` skips cosmologies whose block file (spec/spec.noRSD.<i>.h5, all N_REAL
realizations) is already written. If the ALPT outputs are complete (all files
CSbox_galaxy reads, at the right size) but the block is missing, only the bias
stage is rerun (--bias). DM files are pruned by the worker once its block is
verified, so a complete cosmology normally has no DM files left.

Memory per task limits tasks/node (128 // cores-per-task). Default 10 -> 12
tasks/node, the setting that worked for the single-realization sense runs.
Each task here runs N_REAL bias + bispectrum measurements after ALPT, so it is
much longer than a sense task: time one cosmology before choosing --time, e.g.
`run 0 3 --nodes 1 --time 2 --queue development --measure`.

Do NOT call the 'launch' subcommand directly; the SLURM script invokes it.
'''
import os
import sys
import numpy as np

from pip_alpt import DM_FILES, alpt_missing, alpt_complete, bias_complete, n_cosmo

SCRIPTDIR = os.path.dirname(os.path.abspath(__file__))
WORKER = os.path.join(SCRIPTDIR, 'pip_alpt.py')


def cosmo_batch(i0, i1):
    '''Cosmology indices [i0, i1) (rows of paramlist_alpt.h5), clipped to its length.'''
    return list(range(i0, min(i1, n_cosmo())))


def run_pip_alpt_pylauncher(idx_batch, tag, nodes=4, time=4., queue='normal', cores=10,
                              measure=False):
    '''Submit pip_alpt.py for each cosmology index in idx_batch via pylauncher.

    measure : wrap each task in `/usr/bin/time -v`, so its log ends with the
        task's peak memory ("Maximum resident set size") and wall time. sacct
        does not see pylauncher tasks, so this is the only way to get them.'''
    workdir = os.environ.get('WORK', os.getcwd())
    scratch = os.environ.get('SCRATCH', workdir)

    # a cosmology is done once its block file is written; if only the DM stage
    # is done, run just the bias stage (--bias) instead of redoing ALPT
    todo = [i for i in idx_batch if not bias_complete(i)]
    n_bias_only = sum(alpt_complete(i) for i in todo)
    print('%i in batch: %i already complete, %i to run (%i bias stage only)'
          % (len(idx_batch), len(idx_batch) - len(todo), len(todo), n_bias_only))
    if not todo:
        print('nothing to submit')
        return None

    hr = int(np.floor(time))
    mn = int((time * 60) % 60)

    logdir = os.path.join(scratch, 'pip_alpt_logs_%s' % tag)
    os.makedirs(logdir, exist_ok=True)
    cmdfile = os.path.join(scratch, 'pip_alpt_cmds_%s.txt' % tag)
    with open(cmdfile, 'w') as f:
        prefix = '/usr/bin/time -v ' if measure else ''
        for i in todo:
            stage = ' --bias' if alpt_complete(i) else ''
            f.write('%spython %s %i%s > %s/cosmo_%i.log 2>&1\n' % (prefix, WORKER, i, stage, logdir, i))
    print('wrote %i commandlines to %s' % (len(todo), cmdfile))

    pyl_workdir_base = os.path.join(scratch, 'pylauncher_pip_alpt_%s' % tag)

    slurm = '\n'.join([
        '#!/bin/bash',
        '#SBATCH -J pip.alpt.%s' % tag,
        '#SBATCH -o %s/pip_alpt.%s.%%j.out' % (workdir, tag),
        '#SBATCH -e %s/pip_alpt.%s.%%j.err' % (workdir, tag),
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
        '# webonx (if OpenMP), numpy and the threaded bispectrum use them',
        'export OMP_NUM_THREADS=%i' % cores,
        '# numba otherwise sizes its thread pool to the whole node, in each task',
        'export NUMBA_NUM_THREADS=%i' % cores,
        'export HDF5_USE_FILE_LOCKING=FALSE',
        '',
        'python %s launch %s %s_${SLURM_JOB_ID} %i'
        % (os.path.abspath(__file__), cmdfile, pyl_workdir_base, cores),
        '',
    ])

    slurmfile = os.path.join(workdir, 'pip_alpt_pylauncher_%s.slurm' % tag)
    with open(slurmfile, 'w') as f:
        f.write(slurm)
    print('submitting %s' % slurmfile)
    os.system('sbatch %s' % slurmfile)
    return None


def check_pip_alpt(idx_batch):
    '''Print status counts for idx_batch.'''
    done, bias_todo, partial, todo = [], [], [], []
    for i in idx_batch:
        # a verified block means done, whether or not the DM files were pruned afterwards
        if bias_complete(i):
            done.append(i)
            continue
        bad = alpt_missing(i)
        if not bad:
            bias_todo.append(i)
        elif len(bad) < len(DM_FILES):  # some outputs written, some not
            partial.append(i)
            if len(partial) <= 10:
                print('cosmo %i: partial ALPT outputs, missing %s' % (i, bad))
        else:
            todo.append(i)
    print('%i in batch: %i fully complete, %i ALPT done but no block file, '
          '%i partial ALPT, %i not started'
          % (len(idx_batch), len(done), len(bias_todo), len(partial), len(todo)))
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
    p.add_argument('--nodes', type=int, default=4)
    p.add_argument('--time', type=float, default=4.)
    p.add_argument('--queue', type=str, default='normal')
    p.add_argument('--cores-per-task', type=int, default=10)
    p.add_argument('--measure', action='store_true',
                   help='log per-task peak memory and wall time via /usr/bin/time -v')
    args = p.parse_args()

    batch = cosmo_batch(args.i0, args.i1)
    if args.cmd == 'run':
        run_pip_alpt_pylauncher(batch, '%i_%i' % (args.i0, args.i1), nodes=args.nodes,
                                  time=args.time, queue=args.queue, cores=args.cores_per_task,
                                  measure=args.measure)
    else:
        check_pip_alpt(batch)
