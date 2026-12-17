import os, sys
import numpy as np
import h5py
import torch
from torch import nn
# from torch.utils.tensorboard.writer import SummaryWriter
import optuna
# from npe_utils.py (in hodalpt/bin/npe)
# from scipy.special import erf, erfinv
from npe_utils import (nlb_theta_to_gauss, load_data, get_pruned_indices, get_nlb_bounds_conservative,
                       get_nlb_bounds_widened, NMEAN_IDX, LOG_IDX_WIDENED)
from sbi import utils as Ut
from sbi.neural_nets import posterior_nn
from sbi import inference as Inference

import matplotlib.pyplot as plt

# change for TACC
output_dir = '/Users/mcc3842/CosmicSim2025/hodalpt/bin/npe' # local
studies_dir   = os.path.join(output_dir, 'studies')
WIDENED_NLB_PRIOR = True
COMBINE_PRIORS    = True   # with WIDENED_NLB_PRIOR: train on the conservative set as well

suffixes = ['_wide', ''] if WIDENED_NLB_PRIOR and COMBINE_PRIORS else ['_wide'] if WIDENED_NLB_PRIOR else ['']
infns_NLB = [os.path.join(output_dir, 'data', f'nlb_flow_trainset{s}.hdf5') for s in suffixes]
sumstat     = 'pdf+p0'#+q123'# 'pdf+p0+q123' # sys.argv[1] # use p0, p2, q123

exp         = 1
kmin        = 0.01
kmax        = 0.4  # float(sys.argv[2])
nf_model    = 'maf'
emb         = True # embedding network
n_trials    = 100
n_startup_trials = 15

ngs_zscore        = True   # z-score log1p(ngs); False = log1p only
spec_zscore       = False  # z-score log-transformed spectra; False = log1p only (preserves amplitude)

nolog             = False  # if True, skip log1p transform on ngs/spectra (ablation: test if logging causes inference artifacts)
run_tarp_ppc      = False   # auto-run tarp_ppc.py on the best trial once the study finishes

##################################################################################
cuda = torch.cuda.is_available()
device = ("cuda:0" if cuda else "cpu")

seed = 12387
torch.manual_seed(seed)
if cuda:
    torch.cuda.manual_seed(seed)
##################################################################################
# load/split data 
##################################################################################



zscore_str = '.zscore' if spec_zscore else ''
nolog_str = '.nolog' if nolog else ''
wide_str = {1: '.wide', 2: '.wide+cons'}[len(infns_NLB)] if WIDENED_NLB_PRIOR else ''
test_name = 'test_data.NLB.exp%s.%s.%s.%s%s%s%s.npz' % (
    exp, sumstat, kmax, ['noemb', 'emb'][emb], zscore_str, nolog_str, wide_str,
)

files = [h5py.File(fn) for fn in infns_NLB]
data  = [load_data(f, kmin, kmax, has_p2=False, has_pdf=True) for f in files]
theta, cosmo, ngs, p0, q123, pdf = [np.concatenate([d[i] for d in data]) for i in (0, 1, 2, 3, 5, 6)]
klim  = data[0][7]   # triangle cut, the same for every file
idx_cosmo = np.concatenate([f['idx_cosmo'][...] for f in files])   # (N,) cosmology of each row; 25 rows share one DM field
idx_real  = np.concatenate([f['idx_real'][...] for f in files])
assert len(np.unique(idx_cosmo)) == sum(len(np.unique(f['idx_cosmo'][...])) for f in files), \
    'the datasets share idx_cosmo values: recollect the wide set with the offset of collect.py'


# prior the training set was sampled from (training_data/nlb_sims/paramlist.py); the widened
# bounds contain the conservative ones, so they also hold for the combined set
if WIDENED_NLB_PRIOR:
    bounds, log_idx = get_nlb_bounds_widened(), LOG_IDX_WIDENED
else:
    bounds, log_idx = get_nlb_bounds_conservative(), NMEAN_IDX
_, active_idx = get_pruned_indices()           # 49 active columns (35 void/4th-col dropped)
active_idx = active_idx[active_idx < 80]   # (45,)

# (N, 45), no infs; log-uniform columns (log_idx) go through log10. Invert with
# npe_utils.gauss_to_nlb_theta(theta_t, active_idx, bounds, log_idx)
theta_t = nlb_theta_to_gauss(theta[:, active_idx], active_idx, bounds, log_idx)


test_data_path = os.path.join(studies_dir, test_name)

######## data preparation ########################################
ngs_log  = np.abs(ngs.reshape(-1, 1)) if nolog else np.log1p(np.abs(ngs.reshape(-1, 1)))           # (N, 1)
ngs_mean = float(ngs_log.mean())
ngs_std  = float(ngs_log.std())
ngs_col  = (ngs_log - ngs_mean) / (ngs_std + 1e-8) if ngs_zscore else ngs_log

# --- single-summary branches (ablation runs) ---
if sumstat == 'p0':
    x_spec = p0
if sumstat == 'q123':
    x_spec = q123
if sumstat == 'p0+q123':
    x_spec = np.hstack([p0, q123])
if sumstat == 'pdf+p0':
    x_spec = np.hstack([pdf, p0])
if sumstat == 'pdf+p0+q123':
    x_spec = np.hstack([pdf, p0, q123])

x_spec_t = x_spec if nolog else np.sign(x_spec) * np.log1p(np.abs(x_spec))
x_mean   = x_spec_t.mean(axis=0)
x_std    = x_spec_t.std(axis=0)
X_spec_t = (x_spec_t - x_mean) / (x_std + 1e-8) if spec_zscore else x_spec_t
X_t      = np.hstack([cosmo, ngs_col, X_spec_t])

# save norm stats and whitening flags for PPC/TARP
np.savez(os.path.join(studies_dir, str(test_name)+'x_norm.npz'),
         mean=x_mean, std=x_std, klim=klim,
         ngs_mean=ngs_mean, ngs_std=ngs_std,
         ngs_zscore=ngs_zscore, spec_zscore=spec_zscore, nolog=nolog)

# hold out whole cosmologies: the realizations of one cosmology share a DM field, so
# a row-wise split would put siblings of every test row in the training set
n_test_cosmo = 200
rng = np.random.default_rng(seed)   # seeded: the same split on every (re)run of the study
test_cosmo = np.sort(rng.choice(np.unique(idx_cosmo), n_test_cosmo, replace=False))
is_test = np.isin(idx_cosmo, test_cosmo)
itrain  = rng.permutation(np.flatnonzero(~is_test))
itest   = np.flatnonzero(is_test)

y_train = torch.tensor(theta_t[itrain].astype(np.float32))
x_train = torch.tensor(X_t[itrain].astype(np.float32))

y_test = torch.tensor(theta_t[itest].astype(np.float32))
x_test = torch.tensor(X_t[itest].astype(np.float32))

# active_idx: columns of the (80,) NLB theta that the flow models, in y order
# bounds (80, 2), log_cols (45,): the prior theta was Gaussianized with; read by npe_utils.load_nlb_prior
np.savez(test_data_path, x_test=x_test, y_test=y_test,
         active_idx=active_idx, bounds=bounds, log_cols=np.isin(active_idx, log_idx),
         test_cosmo=test_cosmo,
         idx_cosmo_test=idx_cosmo[itest], idx_real_test=idx_real[itest])
print('reserving %i cosmologies (%i sims) for testing at %s' % (n_test_cosmo, len(itest), test_data_path))

# --- smoke test diagnostics ---
print('X_t shape:    ', X_t.shape)
print('NaN in X_t:   ', np.isnan(X_t).sum())
print('Inf in X_t:   ', np.isinf(X_t).sum())
print('ngs col range: %.3f  %.3f' % (X_t[:, cosmo.shape[1]].min(), X_t[:, cosmo.shape[1]].max()))
print('theta_t finite:', np.isfinite(theta_t).all())
print('x_train shape:', x_train.shape, '  y_train shape:', y_train.shape)
# ---
##################################################################################
# set prior 
##################################################################################
# om, ob, h, ns, s8, alpha, beta, nmean, rsd
# prior = get_prior()
##################################################################################
# OPTUNA
##################################################################################
# Optuna Parameters

study_name = 'qphi.NLB.exp%s.%s.%s.%s%s%s%s%s.noRSD' % (
    exp, nf_model, sumstat, kmax, ['noemb', 'emb'][emb], zscore_str, nolog_str, wide_str
)
n_jobs     = 1
os.makedirs(os.path.join(studies_dir, study_name), exist_ok=True)
storage    = 'sqlite:///%s/%s/%s.db' % (studies_dir, study_name, study_name)
n_startup_trials = 15

n_blocks_min, n_blocks_max = 2, 6    # high n_blocks consistently underperformed; cap at 6
n_transf_min, n_transf_max = 6, 14   # best trials used n_transf 8-10; skip low end
n_hidden_min, n_hidden_max = 128, 1024  # raise ceiling: single-layer context compression needs more width
n_lr_min,     n_lr_max     = 1e-4, 5e-3

if emb == True:
    n_emb_min,    n_emb_max    = 128, 512   # embedding output dim; keep > n_params (84)

# prior in transformed (Gaussian) theta space; theta_t ~ N(0,1) so ±10 covers all support
n_params = y_train.shape[1]
n_obs    = x_train.shape[1]   # 3993
prior = Ut.BoxUniform(
    low =-10. * torch.ones(n_params),
    high= 10. * torch.ones(n_params)
)


def Objective(trial):
    ''' objective function for optuna
    '''
    # Generate the model
    n_blocks   = trial.suggest_int("n_blocks", n_blocks_min, n_blocks_max)
    n_transf   = trial.suggest_int("n_transf", n_transf_min,  n_transf_max)
    n_hidden   = trial.suggest_int("n_hidden", n_hidden_min, n_hidden_max, log=True)
    lr         = trial.suggest_float("lr", n_lr_min, n_lr_max, log=True)
    batch_size = trial.suggest_int("batch_size", 50, 1000, log=True)
    p_drop     = trial.suggest_float("p_drop", 0., 0.3)
    use_bn     = trial.suggest_categorical("use_batch_norm", [True, False])
    # if emb == True:
    #     emb_dim  = trial.suggest_int("emb_dim", n_emb_min, n_emb_max, log=True)

    #     # compress 3993 → emb_dim before the flow; LeakyReLU passes negative bispectrum values
    #     mlp = nn.Sequential(
    #         nn.Linear(n_obs, 512), nn.LeakyReLU(),
    #         nn.Linear(512, emb_dim),
    #     )
    if emb == True:
        emb_dim    = trial.suggest_int("emb_dim", n_emb_min, n_emb_max, log=True)
        emb_hidden = trial.suggest_int("emb_hidden", 256, 1024, log=True)
        emb_layers = trial.suggest_int("emb_layers", 1, 3)   # hidden layers before the final projection to emb_dim

        # compress n_obs → emb_dim before the flow; LeakyReLU passes negative bispectrum values
        layers = [nn.Linear(n_obs, emb_hidden), nn.LeakyReLU()]
        for _ in range(emb_layers - 1):
            layers += [nn.Linear(emb_hidden, emb_hidden), nn.LeakyReLU()]
        layers.append(nn.Linear(emb_hidden, emb_dim))
        mlp = nn.Sequential(*layers)

    # no-embedding fallback (slow but lossless):
    if emb == False:
        emb_dim = n_obs
        mlp = nn.Identity()

    neural_posterior = posterior_nn(nf_model,
            embedding_net=mlp,
            hidden_features=n_hidden,
            num_transforms=n_transf,
            num_blocks=n_blocks,
            dropout_probability=p_drop,
            use_batch_norm=use_bn,
            )

    anpe = Inference.NPE(prior=prior,
            density_estimator=neural_posterior,
            device=device)

    anpe.append_simulations(y_train.to(device), x_train.to(device))

    p_theta_x_est = anpe.train(
            validation_fraction=0.08,
            training_batch_size=batch_size,
            learning_rate=lr, #clip_max_norm=clip_max,
            stop_after_epochs=30,
            show_train_summary=True)

    
    # save trained NPE  
    qphi    = anpe.build_posterior(p_theta_x_est)
    fqphi   = os.path.join(studies_dir, study_name, '%s.%i.pt' % (study_name, trial.number))
    torch.save(qphi, fqphi)
        
    best_validation_loss = anpe._summary['best_validation_loss'][0]

    return best_validation_loss


sampler     = optuna.samplers.TPESampler(n_startup_trials=n_startup_trials, multivariate=True)
study       = optuna.create_study(study_name=study_name, sampler=sampler, storage=storage, directions=["minimize"], load_if_exists=True) # , "minimize", "minimize"
study.set_user_attr('test_data', test_name)   # read by validate_nlb_flow.py

# ====== FIXED-HPARAMS ABLATION MODE (comment out this block to revert to search) ======
# JOINT_STUDY  =  'qphi.exp11.maf.pdf+p0+q123.0.4.emb.noRSD.NLB'  #'qphi.exp6.maf.p+q123.0.5.emb.NLB'
# _joint_storage = 'sqlite:///%s/%s/%s.db' % (studies_dir, JOINT_STUDY, JOINT_STUDY)
# _joint = optuna.load_study(study_name=JOINT_STUDY, storage=_joint_storage)
# _best = _joint.best_trial                      # lowest val loss among COMPLETE trials
# fixed_params = dict(_best.params)
# print('ABLATION MODE: fixing hyperparams to %s best trial %i (val loss %.4f):'
#       % (JOINT_STUDY, _best.number, _best.value))
# print('  ', fixed_params)
# study.enqueue_trial(fixed_params)
# n_trials = 1
# =======================================================================================

study.optimize(Objective, n_trials=n_trials, n_jobs=n_jobs)
print("  Number of finished trials: %i" % len(study.trials))

# if run_tarp_ppc:
#     import subprocess
#     print('\nRunning tarp_ppc.py on best trial for study %s ...' % study_name)
#     cmd = [sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'tarp_ppc.py'),
#            '--study-name', study_name, '--trial', 'best',
#            '--cmass-fid', '--no-rsd', '--ppc-idx']#, '--bispec', '--n-bispec', '3']

#     cmd += [str(i) for i in active_idx.tolist()]
#         # print('marg_unconstrained=True -> --ppc-idx %s' % ' '.join(str(i) for i in constrained_idx.tolist()))
#         # marg_unconstrained is now `not no_rsd`, so this branch is always taken;
#         # for un-marginalized --no-rsd runs constrained_idx is the full 45-column
#         # range, making --ppc-idx a no-op (nothing gets fiducial-filled) rather
#         # than a real restriction -- say so explicitly instead of a hardcoded
#         # "marg_unconstrained=True" that would now be wrong half the time.

#     subprocess.run(cmd, check=True)

