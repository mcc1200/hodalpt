'''
Collect the rockstar+HOD block files of the sense flow test set (the 900 LHC
cosmologies x N_REAL HOD draws of paramlist_hod_senseflow.hdf5, written by
paramlist_sense_eval.py) into sense_flow_hod_evalset.hdf5, next to this script.

    python collect_sensetest.py

Same layout and k cuts as collect.py (the NLB flow test set), which does the work.
'''
from pathlib import Path

from collect import collect

SCRIPTDIR = Path(__file__).resolve().parent

if __name__ == '__main__':
    collect(str(SCRIPTDIR / 'sense_flow_hod_evalset.hdf5'),
            paramfn=SCRIPTDIR / 'paramlist_hod_senseflow.hdf5')
