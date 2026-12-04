'''
train_emu.py: emulator flow q_phi(theta_NLB | cosmo, theta_HOD).

Distills the NLB flow q_phi(theta_NLB | cosmo, x_hod) of train_nlb.py into a flow that
conditions on the 5 cosmological + first 6 HOD parameters instead of the summary statistics,
trained on the samples of training_data/emu_trainset/emu_thetaset.py
(data/emu_flow_trainset.hdf5: 100 cosmologies x 20 theta_HOD x 100 theta_NLB).

    conda activate simbig
    python train_emu.py

Split by cosmology: whole cosmologies are held out for testing and for validation, so
both measure the flow at (cosmo, theta_HOD) it never saw. The optuna objective is the loss
on the validation cosmologies; sbi's own validation split (early stopping) is row-wise and
only sees conditions that are also in the training set.

Writes, in studies/:
    <study>/<study>.db, <study>/<study>.<trial>.pt   optuna study, posterior of each trial
    test_data.EMU.*.npz             x_test, y_test, active_idx of the test cosmologies
                                    (same layout as train_nlb.py: validate_nlb_flow.py runs TARP on it)
    test_data.EMU.*.npzx_norm.npz   z-score of the condition [cosmo, theta_HOD]
'''
import os

import h5py
import numpy as np
import optuna
import torch
from torch import nn
from sbi import inference as Inference
from sbi import utils as Ut
from sbi.neural_nets import posterior_nn

HERE = os.path.dirname(os.path.abspath(__file__))
studies_dir = os.path.join(HERE, 'studies')
infn = os.path.join(HERE, 'data', 'emu_flow_trainset.hdf5')

exp       = 1
nf_model  = 'maf'
emb       = True    # embedding network on [cosmo, theta_HOD] before the flow
n_hod     = 6       # first 6 HOD parameters; the last 3 (eta_conc, eta_cen, eta_sat) are not used without RSD
n_trials  = 50
n_startup_trials = 15
n_test_cosmo = 10   # cosmologies held out for testing (TARP)
n_val_cosmo  = 10   # cosmologies held out for the optuna objective

##################################################################################
cuda = torch.cuda.is_available()
device = 'cuda:0' if cuda else 'cpu'

seed = 12387
torch.manual_seed(seed)
if cuda:
    torch.cuda.manual_seed(seed)
##################################################################################
# load data
##################################################################################
with h5py.File(infn, 'r') as f:
    theta_t    = f['theta_nlb_gauss'][...]    # (N, 45) Gaussianized, as the NLB flow samples them
    cosmo      = f['cosmo'][...]              # (N, 5)
    theta_hod  = f['theta_hod'][:, :n_hod]    # (N, 6)
    idx_cosmo  = f['idx_cosmo'][...]
    idx_row    = f['idx_row'][...]            # HOD sim (row of nlb_flow_hod_evalset.hdf5) of each sample
    active_idx = f['active_idx'][...]         # columns of the (80,) NLB theta, in y order
    source     = '%s.%i' % (f.attrs['study'], f.attrs['trial'])
    x_keys     = list(f.attrs['COSMO_KEYS']) + list(f.attrs['HOD_KEYS'][:n_hod])
X = np.hstack([cosmo, theta_hod])             # (N, 11)

##################################################################################
# split by cosmology: all theta_HOD and theta_NLB of a cosmology go to the same set
##################################################################################
rng = np.random.default_rng(seed)   # seeded: the same split on every (re)run of the study
held_out   = rng.choice(np.unique(idx_cosmo), n_test_cosmo + n_val_cosmo, replace=False)
test_cosmo = np.sort(held_out[:n_test_cosmo])
val_cosmo  = np.sort(held_out[n_test_cosmo:])
itest  = rng.permutation(np.flatnonzero(np.isin(idx_cosmo, test_cosmo)))
ival   = np.flatnonzero(np.isin(idx_cosmo, val_cosmo))
itrain = rng.permutation(np.flatnonzero(~np.isin(idx_cosmo, held_out)))

# z-score the condition with the training statistics (the parameters have very different scales)
x_mean, x_std = X[itrain].mean(axis=0), X[itrain].std(axis=0)
X_t = (X - x_mean) / (x_std + 1e-8)

x_train, y_train = (torch.tensor(a[itrain].astype(np.float32)) for a in (X_t, theta_t))
x_val,   y_val   = (torch.tensor(a[ival].astype(np.float32))   for a in (X_t, theta_t))
x_test,  y_test  = (torch.tensor(a[itest].astype(np.float32))  for a in (X_t, theta_t))
print('train: %i cosmologies, %i rows;  validation: %i, %i;  test: %i, %i'
      % (100 - len(held_out), len(itrain), n_val_cosmo, len(ival), n_test_cosmo, len(itest)))
print('x_train:', x_train.shape, ' y_train:', y_train.shape, ' finite:',
      bool(torch.isfinite(x_train).all() and torch.isfinite(y_train).all()))

study_name = 'qphi.EMU.exp%s.%s.%s' % (exp, nf_model, ['noemb', 'emb'][emb])
test_name  = 'test_data.EMU.exp%s.%s.npz' % (exp, ['noemb', 'emb'][emb])
os.makedirs(os.path.join(studies_dir, study_name), exist_ok=True)

np.savez(os.path.join(studies_dir, test_name), x_test=x_test, y_test=y_test, active_idx=active_idx,
         test_cosmo=test_cosmo, val_cosmo=val_cosmo, idx_cosmo_test=idx_cosmo[itest], idx_row_test=idx_row[itest])
np.savez(os.path.join(studies_dir, test_name + 'x_norm.npz'), mean=x_mean, std=x_std, x_keys=x_keys, source=source)
print('test data in', os.path.join(studies_dir, test_name))

##################################################################################
# OPTUNA
##################################################################################
storage = 'sqlite:///%s/%s/%s.db' % (studies_dir, study_name, study_name)

n_blocks_min, n_blocks_max = 1, 8        # MADE blocks per transform
n_transf_min, n_transf_max = 2, 20       # number of flow transforms
n_hidden_min, n_hidden_max = 32, 1024    # hidden units per layer (log-scale)
n_lr_min,     n_lr_max     = 1e-4, 1e-2
n_batch_min,  n_batch_max  = 256, 4096   # 160k training rows
n_emb_min,    n_emb_max    = 8, 512      # embedding output dim (log-scale)

# prior in the Gaussianized theta space: theta_t ~ N(0,1), so +-10 covers all support
n_params = y_train.shape[1]
n_obs    = x_train.shape[1]   # 11
prior = Ut.BoxUniform(low=-10. * torch.ones(n_params), high=10. * torch.ones(n_params))


def Objective(trial):
    ''' objective function for optuna: loss on the validation cosmologies
    '''
    n_blocks   = trial.suggest_int("n_blocks", n_blocks_min, n_blocks_max)
    n_transf   = trial.suggest_int("n_transf", n_transf_min, n_transf_max)
    n_hidden   = trial.suggest_int("n_hidden", n_hidden_min, n_hidden_max, log=True)
    lr         = trial.suggest_float("lr", n_lr_min, n_lr_max, log=True)
    batch_size = trial.suggest_int("batch_size", n_batch_min, n_batch_max, log=True)
    p_drop     = trial.suggest_float("p_drop", 0., 0.5)
    use_bn     = trial.suggest_categorical("use_batch_norm", [True, False])
    if emb:
        emb_dim = trial.suggest_int("emb_dim", n_emb_min, n_emb_max, log=True)
        mlp = nn.Sequential(nn.Linear(n_obs, 512), nn.LeakyReLU(), nn.Linear(512, emb_dim))
    else:
        mlp = nn.Identity()

    neural_posterior = posterior_nn(nf_model,
            embedding_net=mlp,
            hidden_features=n_hidden,
            num_transforms=n_transf,
            num_blocks=n_blocks,
            dropout_probability=p_drop,
            use_batch_norm=use_bn,
            )

    anpe = Inference.NPE(prior=prior, density_estimator=neural_posterior, device=device)
    anpe.append_simulations(y_train.to(device), x_train.to(device))

    p_theta_x_est = anpe.train(
            validation_fraction=0.08,
            training_batch_size=batch_size,
            learning_rate=lr,
            stop_after_epochs=30,
            max_num_epochs=300,
            show_train_summary=True)

    # save trained NPE
    qphi  = anpe.build_posterior(p_theta_x_est)
    fqphi = os.path.join(studies_dir, study_name, '%s.%i.pt' % (study_name, trial.number))
    torch.save(qphi, fqphi)

    # -log q(theta_NLB | cosmo, theta_HOD) on the held-out validation cosmologies
    p_theta_x_est.eval()
    with torch.no_grad():
        val_loss = p_theta_x_est.loss(y_val.to(device), condition=x_val.to(device)).mean().item()
    trial.set_user_attr('sbi_validation_loss', anpe._summary['best_validation_loss'][0])   # row-wise split
    return val_loss


sampler = optuna.samplers.TPESampler(n_startup_trials=n_startup_trials, multivariate=True)
study   = optuna.create_study(study_name=study_name, sampler=sampler, storage=storage,
                              directions=["minimize"], load_if_exists=True)
study.set_user_attr('test_data', test_name)   # read by validate_nlb_flow.py

study.optimize(Objective, n_trials=n_trials, n_jobs=1)
print("  Number of finished trials: %i" % len(study.trials))
