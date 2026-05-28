import numpy as np
import warnings

class ComplexWarning(Warning):
    """Re-create the old NumPy ComplexWarning class."""
    pass

np.ComplexWarning = ComplexWarning
warnings.simplefilter('ignore', ComplexWarning)

import os
import argparse

from model.flow_jax import *
from model.qae_utils import *
from utils.loginit import get_module_logger
from utils.utils import *
from model.train_utils import *

import optuna


if __name__ == "__main__":
  # Check for command line arguments
  parser = argparse.ArgumentParser()
  parser.add_argument('--save_dir', type=str, default='../results/del_qdm_test1')

  # For model
  parser.add_argument('--n_layers', type=int, default=3, help='Number of layers in the ansatz')
  parser.add_argument('--d_latent', type=int, default=4, help='Dimension of the latent space')
  parser.add_argument('--hidden_dim', type=int, default=32, help='Hidden dimension for MLPs')
  parser.add_argument('--hidden_layers', type=int, default=2, help='Number of hidden layers for MLPs')
  parser.add_argument('--n_qubits', type=int, default=4, help='Number of data qubits')
  parser.add_argument('--n_ancilla', type=int, default=2, help='Number of ancilla qubits')
  parser.add_argument('--activ', type=str, default='tanh', help='Activation function for MLPs: tanh, relu, gelu')

  # For data
  parser.add_argument('--dat_name', type=str, default='fixed_multi_cluster', help='name of the data: fixed_multi_cluster, qm9')
  parser.add_argument('--n_data', type=int, default=2048, help='Number of data, for qm9, filtered by n_atoms and n_rings (7_2_488)')
  parser.add_argument('--n_atoms', type=int, default=7, help='Number of atoms to filter molecules')
  parser.add_argument('--n_rings', type=int, default=2, help='Number of rings to filter molecules')

  # For  training
  parser.add_argument('--n_outer_epochs', type=int, default=1000, help='Number of outer training epoch')
  parser.add_argument('--batch_size', type=int, default=32, help='Batch size for training')
  parser.add_argument('--eval_every', type=int, default=5, help='Number of epochs to evaluate')
  parser.add_argument('--dist_type', type=str, default='wass', help='Type of distance: wass or mmd') 
  parser.add_argument('--vendi_lambda', type=float, default=0.0, help='Vendi loss lambda')
  parser.add_argument('--hyper_trials', type=int, default=-1, help='Number of hyperparameter tuning trials')
  parser.add_argument('--epoch_trials', type=int, default=50, help='Number of hyperparameter tuning trials')
  parser.add_argument('--metric', type=str, default='superfidelity', help='Metric for distance: superfidelity or shadows_kernel')

  # For prior and experts
  parser.add_argument('--N_experts', type=int, default=1, help='Number of experts')
  parser.add_argument('--n_modes', type=int, default=1, help='Number of mixture modes in prior')
  parser.add_argument('--train_prior', type=int, default=0, help='Train prior or not, 1 for True, 0 for False')
  parser.add_argument('--use_prior', type=int, default=1, help='0: no prior, 1: use normal prior, 2: use uniform prior, 3: use beta prior')
  parser.add_argument('--use_flow_prior', type=int, default=0, help='0: no flow prior, 1: use flow prior')
  parser.add_argument('--flow_layers', type=int, default=4, help = 'Number of layers in flow')
  parser.add_argument('--flow_hidden', type=int, default=64, help = 'Number of hidden nodes in flow')
  

  # For QAE
  parser.add_argument('--use_qae', type=int, default=0, help='Use QAE or not, 1 for True, 0 for False')
  parser.add_argument('--qae_latent', type=int, default=2, help='Number of latent qubits for QAE')
  parser.add_argument('--qae_layers', type=int, default=5, help='Number of layers for QAE')
  parser.add_argument('--qae_epochs', type=int, default=1000, help='Number of training epochs for QAE')
  parser.add_argument('--qae_lr', type=float, default=0.001, help='Learning rate for QAE')

  # For system
  parser.add_argument('--rseed', type=int, default=0, help='Random seed')
  parser.add_argument('--threads', type=int, default=1, help='Number of threads')
  parser.add_argument('--n_shots', type=int, default=-1, help='Number of shots for generation, -1 for inf')

  args = parser.parse_args()

  save_dir, n_layers, d_latent = args.save_dir, args.n_layers, args.d_latent
  n_data, n_outer_epochs = args.n_data, args.n_outer_epochs
  dat_name, n_qubits, n_ancilla, rseed = args.dat_name, args.n_qubits, args.n_ancilla, args.rseed
  n_threads, n_shots, metric = args.threads, args.n_shots, args.metric
  batch_size, eval_every = args.batch_size, args.eval_every
  hyper_trials, epoch_trials = args.hyper_trials, args.epoch_trials
  hidden_dim, hidden_layers = args.hidden_dim, args.hidden_layers
  flow_layers, flow_hidden = args.flow_layers, args.flow_hidden
  activ = args.activ

  dist_type, vendi_lambda = args.dist_type, args.vendi_lambda
  use_qae, qae_latent, qae_layers, qae_epochs, qae_lr = args.use_qae, args.qae_latent, args.qae_layers, args.qae_epochs, args.qae_lr
  N_experts, n_modes, train_prior, use_prior, use_flow_prior = args.N_experts, args.n_modes, args.train_prior, args.use_prior, args.use_flow_prior
  n_atoms, n_rings = args.n_atoms, args.n_rings

  n_rand_layers = 0
  if use_prior == -1:
    # Harcode the random layers here
    n_rand_layers = n_layers // 2

  if use_prior == 0 and use_flow_prior > 0:
    raise ValueError('Cannot have flow prior if use prior is not enabled')
  
  if use_prior == 0 and n_modes > 1 and train_prior == 0:
    raise ValueError('Cannot have multiple modes when not using prior and not train prior for \theta !')
  
  if use_prior == 0 and N_experts > 1:
    raise ValueError('Cannot have multiple experts when not using prior!')
  
  if metric == 'shadows_kernel' and n_shots < 0:
    raise ValueError('Must use finite shots when using shadows kernel metric!')
  
  # Create folder to save results
  log_dir = os.path.join(save_dir,'log' )
  res_dir = os.path.join(save_dir,'res')

  os.makedirs(log_dir, exist_ok=True)
  os.makedirs(res_dir, exist_ok=True)

  basename = f'{dat_name}'
  if dat_name == 'qm9':
    basename += f'_atoms_{n_atoms}_rings_{n_rings}'

  if use_qae == 1:
    qae_str = f'qae_latent_{qae_latent}_lays_{qae_layers}_epoch_{qae_epochs}_lr_{qae_lr}'
    scramb_str = f'{basename}_{qae_str}'
    qae_save_file = os.path.join(res_dir, f'{dat_name}_{qae_str}_qubits_{n_qubits}_dat_{n_data}_seed_{rseed}')

    qae_model = QAEModel(n_qubits=n_qubits, n_latent=qae_latent, n_layers=qae_layers, n_epochs=qae_epochs, lr=qae_lr, save_file=qae_save_file)
    n_input_qubits = qae_latent
  else:
    qae_model = None
    n_input_qubits = n_qubits

  basename = f'{basename}_qubits_{n_qubits}_{n_ancilla}_lays_{n_layers}_{dist_type}'
  if activ != 'tanh':
    basename += f'_{activ}'
  basename += f'_dlatent_{d_latent}_hid_{hidden_dim}_{hidden_layers}_dat_{n_data}_prior_{use_prior}_train_{train_prior}_modes_{n_modes}_experts_{N_experts}_epoch_{n_outer_epochs}_{batch_size}'
  basename += f'_{metric}_shots_{n_shots}_seed_{rseed}'
  
  log_filename = os.path.join(log_dir, f'{basename}.log')
  logger = get_module_logger(__name__, log_filename, level='info')
  
  logger.info(log_filename)
  logger.info(args)
  
  # set random seed
  np.random.seed(rseed)

  # Generate data
  logger.info('Generating data...')
  if dat_name == 'fixed_multi_cluster':
    target_rhos = generate_fixed_multi_clustered_densities(n_qubits, n_ancilla, rseed, n_data)
  elif dat_name == 'rand_multi_cluster':
    N_clusters = 10
    target_rhos = generate_rand_multi_clustered_densities(n_qubits, n_ancilla, rseed, n_data, N_clusters)
  elif dat_name == 'qm9':
    # state vectors data
    target_rhos = load_qm9_data(dat_name, n_qubits, n_rings, n_atoms, n_data, rseed, file_path='../datasets/mol/')
  else:
    raise ValueError(f'Unknown data name: {dat_name}')
  
  logger.info(f'{dat_name} Data shape: {target_rhos.shape}')

  if dat_name == 'qm9' and n_atoms == 7 and n_rings == 2:
    train_rhos = target_rhos[:200]
    test_rhos = target_rhos
  elif dat_name == 'qm9' and n_atoms == 8 and n_rings == 2:
    train_rhos = target_rhos[:2000]
    test_rhos = target_rhos
  else:
    # Split into train/test (50/50)
    split_idx = int(0.5 * target_rhos.shape[0])
    train_rhos = target_rhos[:split_idx]
    test_rhos = target_rhos[split_idx:]

  train_prior = True if train_prior == 1 else False

  check_dir = os.path.join(save_dir, 'checkpoints')
  res_dir = os.path.join(save_dir, 'res')
  os.makedirs(check_dir, exist_ok=True)
  os.makedirs(res_dir, exist_ok=True)
  checkpoint_path = os.path.join(check_dir, f'params_{basename}.pkl')
  loss_file = os.path.join(res_dir, f'loss_{basename}.csv')

  mlp_hidden = (hidden_dim,)*hidden_layers

  if os.path.exists(checkpoint_path):
    logger.info(f'Loading model parameters from {checkpoint_path}...')
    model = FlowBasedPQC(n_qubits, n_ancilla, n_layers=n_layers, n_rand_layers = n_rand_layers, d_latent=d_latent, \
            N_experts=N_experts, n_modes=n_modes, train_prior=train_prior, use_prior=use_prior, rseed=rseed, mlp_hidden=mlp_hidden, activ=activ,
            use_flow_prior=use_flow_prior, flow_layers=flow_layers, flow_hidden=flow_hidden)
    model.params = load_params(checkpoint_path)

    if False:
      test_loss = evaluate_model(model, test_rhos, n_shots = n_shots, visualize=False, save_path=checkpoint_path.replace('.pkl', '_eval'))
      logger.info(f'Loaded model test loss: {test_loss}')

    if dat_name == 'qm9':
      qm9_smile_file = '../datasets/mol/qm9_smiles_list.txt'
      target_bond_dist_file = f'../datasets/mol/target_bond_lengths_qm9_atoms_{n_atoms}_rings_{n_rings}.pkl'
      if os.path.isfile(qm9_smile_file) and os.path.isfile(target_bond_dist_file):
        qm9_smiles = [line.strip() for line in open(qm9_smile_file, 'r')]
        qm9_smiles = list(set(qm9_smiles))
        with open(target_bond_dist_file, "rb") as f:
            target_bond_dist = pickle.load(f)
        gen_batch_size = test_rhos.shape[0]
        for atoms_t in [n_atoms]:
          for encoded_scaled in [True]:
            evaluate_model_QM9(logger, model, gen_batch_size, max_atoms=12, threshold=0.2, qm9_smiles=qm9_smiles, 
                               target_bond_dist=target_bond_dist, n_atoms=atoms_t, encoded_scaled=encoded_scaled, print_smiles=True)
    if os.path.exists(loss_file):
      plot_loss_file(loss_file, loss_file.replace('.csv', '_curve'))
  else:

    if hyper_trials > 0:
      logger.info('Tuning hyperparameters with Optuna...')
      model = FlowBasedPQC(n_qubits, n_ancilla, n_layers=n_layers, n_rand_layers = n_rand_layers, d_latent=d_latent, \
                N_experts=N_experts, n_modes=n_modes, train_prior=train_prior, use_prior=use_prior, rseed=rseed, mlp_hidden=mlp_hidden, activ=activ,
                use_flow_prior=use_flow_prior, flow_layers=flow_layers, flow_hidden=flow_hidden)
      study = optuna.create_study(direction='minimize')  # Minimize W1 loss
      study.optimize(lambda trial: objective(trial, model, target_rhos=train_rhos, batch_size=batch_size, max_epochs=epoch_trials, n_shots=n_shots, metric=metric), n_trials=hyper_trials) 

      logger.info(f"Best hyperparameters: {study.best_params}")
      logger.info(f"Best loss: {study.best_value}")

      # Retrain with best params
      best_lr = study.best_params['lr']
      best_lambda_prior_base = 0.0
      best_lambda_expert_base = 0.0 # No expert reg by default

      if n_modes > 1 and use_prior and train_prior:
        best_lambda_prior_base = study.best_params['lambda_prior_base']
      if use_prior and N_experts > 1:
        best_lambda_expert_base = study.best_params['lambda_expert_base']
    else:
      
      best_lr = 0.001
      best_lambda_prior_base = 0.0
      best_lambda_expert_base = 0.0

      if n_modes > 1 and use_prior and train_prior:
        best_lambda_prior_base = 0.01
      if use_prior and N_experts > 1:
        best_lambda_expert_base = 0.01

      logger.info(f'Using default hyperparameters...best_lr={best_lr}, best_lambda_prior_base={best_lambda_prior_base}, best_lambda_expert_base={best_lambda_expert_base}')


    model = FlowBasedPQC(n_qubits, n_ancilla, n_layers=n_layers, n_rand_layers = n_rand_layers, d_latent=d_latent, \
              N_experts=N_experts, n_modes=n_modes, train_prior=train_prior, use_prior=use_prior, rseed=rseed, mlp_hidden=mlp_hidden, activ=activ,
              use_flow_prior=use_flow_prior, flow_layers=flow_layers, flow_hidden=flow_hidden)

    train_model(logger, model, train_rhos=train_rhos, test_rhos=test_rhos, batch_size=batch_size, \
        max_epochs=n_outer_epochs, eval_every=eval_every, lr=best_lr, lambda_prior_base=best_lambda_prior_base, lambda_expert_base=best_lambda_expert_base, \
        checkpoint_path=checkpoint_path, loss_file=loss_file, metric=metric, n_shots=n_shots)