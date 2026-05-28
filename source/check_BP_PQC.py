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

import jax
import jax.numpy as jnp
from jax import config
config.update("jax_enable_x64", False)

if __name__ == "__main__":
  # Check for command line arguments
  parser = argparse.ArgumentParser()
  parser.add_argument('--save_dir', type=str, default='../results/del_check_BP_PQC', help='Directory to save results')

  # For model
  parser.add_argument('--n_layers', type=int, default=3, help='Number of layers in the ansatz')
  parser.add_argument('--d_latent', type=int, default=4, help='Dimension of the latent space')
  parser.add_argument('--hidden_dim', type=int, default=32, help='Hidden dimension for MLPs')
  parser.add_argument('--hidden_layers', type=int, default=2, help='Number of hidden layers for MLPs')
  parser.add_argument('--n_qubits', type=int, default=4, help='Number of data qubits')
  parser.add_argument('--n_ancilla', type=int, default=2, help='Number of ancilla qubits')
  parser.add_argument('--activ', type=str, default='tanh', help='Activation function for MLPs: tanh, relu, gelu, linear')
  
  # For data
  parser.add_argument('--dat_name', type=str, default='fixed_multi_cluster', help='name of the data: fixed_multi_cluster')
  parser.add_argument('--n_data', type=int, default=2048, help='Number of data')

  # For  training
  parser.add_argument('--batch_size', type=int, default=128, help='Batch size for training')
  parser.add_argument('--dist_type', type=str, default='wass', help='Type of distance: wass or mmd') 
  parser.add_argument('--vendi_lambda', type=float, default=0.0, help='Vendi loss lambda')
  parser.add_argument('--metric', type=str, default='superfidelity', help='Metric for distance: superfidelity or shadows_kernel')

  # For prior and experts
  parser.add_argument('--N_experts', type=int, default=1, help='Number of experts')
  parser.add_argument('--n_modes', type=int, default=1, help='Number of mixture modes in prior')
  parser.add_argument('--use_prior', type=int, default=1, help='-1: random with HEA, 0: no prior, 1: use normal prior, 2: use uniform prior, 3: use beta prior')

  # For system
  parser.add_argument('--n_shots', type=int, default=-1, help='Number of shots for generation, -1 for inf')
  parser.add_argument('--n_init', type=int, default=10, help='Number of random inits to try')
  parser.add_argument('--n_grad_comps', type=int, default=10, help='Number of gradient components to use')
  parser.add_argument('--chunk_size', type=int, default=128, help='Chunk size for parallelization over inits')
  args = parser.parse_args()

  save_dir, n_layers, d_latent = args.save_dir, args.n_layers, args.d_latent
  n_data = args.n_data
  dat_name, n_qubits, n_ancilla = args.dat_name, args.n_qubits, args.n_ancilla
  n_shots, metric = args.n_shots, args.metric
  batch_size = args.batch_size
  hidden_dim, hidden_layers = args.hidden_dim, args.hidden_layers
  dist_type, vendi_lambda = args.dist_type, args.vendi_lambda
  N_experts, n_modes, use_prior = args.N_experts, args.n_modes, args.use_prior
  num_inits, num_components, chunk_size = args.n_init, args.n_grad_comps, args.chunk_size
  activ = args.activ

  n_rand_layers = 0
  if use_prior == -1:
     n_rand_layers = n_layers // 2  # Use half random layers, half trained layers

  if use_prior == 0 and n_modes > 1:
    raise ValueError('Cannot have multiple modes when not using prior!')
  
  if use_prior == 0 and N_experts > 1:
    raise ValueError('Cannot have multiple experts when not using prior!')
  
  if metric == 'shadows_kernel' and n_shots < 0:
    raise ValueError('Must use finite shots when using shadows kernel metric!')
  
  # Create folder to save results
  log_dir = os.path.join(save_dir,'log' )
  os.makedirs(log_dir, exist_ok=True)

  basename = f'{dat_name}_qubits_{n_qubits}_{n_ancilla}_lays_{n_layers}_{dist_type}'
  if activ != 'tanh':
    basename += f'_{activ}'
  basename += f'_dlatent_{d_latent}_hid_{hidden_dim}_{hidden_layers}_dat_{n_data}_prior_{use_prior}_modes_{n_modes}_experts_{N_experts}_{batch_size}'
  basename += f'_{metric}_shots_{n_shots}_init_{num_inits}_grads_{num_components}'
  
  log_filename = os.path.join(log_dir, f'{basename}.log')
  logger = get_module_logger(__name__, log_filename, level='info')
  
  logger.info(log_filename)
  logger.info(args)
  
  # Generate data
  logger.info('Generating data...')
  rseed = 42
  if dat_name == 'fixed_multi_cluster':
    target_rhos = generate_fixed_multi_clustered_densities(n_qubits, n_ancilla, rseed, n_data)
  elif dat_name == 'rand_multi_cluster':
    N_clusters = 10
    target_rhos = generate_rand_multi_clustered_densities(n_qubits, n_ancilla, rseed, n_data, N_clusters)
  else:
    raise ValueError(f'Unknown data name: {dat_name}')
  
  target_rhos = jnp.asarray(target_rhos, dtype=jnp.complex64)
  logger.info(f'{dat_name} Data shape: {target_rhos.shape}')

  # Split into train/test (50/50)
  split_idx = int(0.5 * target_rhos.shape[0])
  train_rhos = target_rhos[:split_idx]
  test_rhos = target_rhos[split_idx:]

  mlp_hidden = (hidden_dim,)*hidden_layers

  # Precompute component indices for gradient estimation
  model = FlowBasedPQC(n_qubits, n_ancilla, n_layers=n_layers, d_latent=d_latent, \
            N_experts=N_experts, n_modes=n_modes, use_prior=use_prior, rseed=rseed, mlp_hidden=mlp_hidden, activ=activ)
  total_dim = model.num_pqc_params
  return_mode = 'first'
  if num_components > total_dim:
      num_components = total_dim
      return_mode = 'all'
      logger.info(f'num_components {num_components} exceeds total model params {total_dim}, using all components instead.')
  elif num_components > 0:
    component_indices = jax.random.choice(jax.random.PRNGKey(0), total_dim, (num_components,), replace=False)
    return_mode = 'selected'
    logger.info(f'Selected {num_components} out of {total_dim} Total model params as {component_indices}')
  else:
    component_indices = -1  # Special flag to indicate all components (mean squared grad)
    return_mode = 'mean_sq'
    logger.info(f'Using mean squared gradient over all {total_dim} components.')
  
  # component_grads_over_inits = []  # List of [num_inits, num_components]
  # for init in range(num_inits):
  #   model = FlowBasedPQC(n_qubits, n_ancilla, n_layers=n_layers, d_latent=d_latent, \
  #           N_experts=N_experts, n_modes=n_modes, use_prior=use_prior, rseed=rseed + init, mlp_hidden=mlp_hidden, activ=activ)
  #   selected_components = train_model(logger, model, train_rhos=train_rhos, test_rhos=test_rhos, batch_size=batch_size, metric=metric, n_shots=n_shots, grad_only=True, component_indices=component_indices)
  #   component_grads_over_inits.append(selected_components)
  
  component_grads_chunks = []
  target_data = target_rhos[:batch_size]  # Slice to match batch

  # Parallelize over inits with vmap
  def single_init(seed):
      model = FlowBasedPQC(n_qubits, n_ancilla, n_layers=n_layers, d_latent=d_latent, \
              N_experts=N_experts, n_modes=n_modes, use_prior=use_prior, rseed=rseed + seed, mlp_hidden=mlp_hidden, activ=activ, n_rand_layers=n_rand_layers)
      z, _ = model.sample_z(batch_size)
      batch_theta = model.get_theta(z)  # theta from NN f(z; w)
      rand_theta = model.get_rand_theta(batch_size) 
      selected = compute_pqc_grad_components(batch_theta, rand_theta, n_qubits, n_ancilla, n_layers, n_rand_layers, target_data, metric, component_indices, return_mode)
      return selected

  vmapped_chunk = jax.vmap(single_init)
  
  for start in range(0, num_inits, chunk_size):
      end = min(start + chunk_size, num_inits)
      seeds_chunk = jnp.arange(start, end)

      # chunk_results = vmapped_chunk(seeds_chunk)          # shape: (chunk_len, num_components)
      # component_grads_chunks.append(chunk_results)

      chunk_results = jax.block_until_ready(vmapped_chunk(seeds_chunk))
      component_grads_chunks.append(jax.device_get(chunk_results))
      component_grads_over_inits = jnp.concatenate(component_grads_chunks, axis=0)  # (num_inits, num_components)
      mean_sqs = component_grads_over_inits[:,0]  # [num_inits]
      avg_mean_sq = jnp.mean(mean_sqs)
      std_mean_sq = jnp.std(mean_sqs)

      logger.info(f'Processed inits {start} to {end-1} inits: {avg_mean_sq} +/- {std_mean_sq}')
      
  component_grads_over_inits = jnp.concatenate(component_grads_chunks, axis=0)  # (num_inits, num_components)
  
  if component_indices == -1:
      logger.info(f'Computed mean squared gradient over all {total_dim} components.')
      # Compute mean squared grad over inits
      mean_sqs = component_grads_over_inits[:,0]  # [num_inits]
      avg_mean_sq = jnp.mean(mean_sqs)
      std_mean_sq = jnp.std(mean_sqs)
      logger.info(f'Avg mean squared gradient over {num_inits} inits: {avg_mean_sq} +/- {std_mean_sq}')
  else:
      logger.info(f'Computed selected gradient components: {component_indices}')
      # Compute var over inits, per component, then average
      vars_per_component = jnp.var(component_grads_over_inits, axis=0)  # [num_components]
      avg_var = jnp.mean(vars_per_component)
      std_var = jnp.std(vars_per_component) if num_components > 1 else 0.0
      
      logger.info(f'Avg variance of selected gradient components over {num_inits} inits: {avg_var} +/- {std_var}')