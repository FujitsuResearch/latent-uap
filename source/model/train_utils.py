import optax
import jax
import pickle
from utils.distance_jax import wass_distance_density_ott_super, wass_distance_density_ott_uhlmann_fidelity, wass_distance_ott
import csv
import matplotlib.pyplot as plt
from utils.plot_utils import *
import optuna
import jax.tree_util as tree_util
from utils.cs_shadows import *
from utils.utils import hea_pqc, plot_density_matrices
from mol_utils.eval_validity import calculate_metric
from mol_utils.qm9_utils import update_reconstruct_func, reconstruct_func

from functools import partial
import jax
import jax.numpy as jnp

def save_params(params, filepath='model_params.pkl'):
    with open(filepath, 'wb') as f:
        pickle.dump(params, f)

def load_params(filepath='model_params.pkl'):
    with open(filepath, 'rb') as f:
        return pickle.load(f)

def plot_loss_curve(loss_logs, save_path):
    epochs = [log[0] for log in loss_logs]
    train_losses = [log[1] for log in loss_logs]
    eval_losses = [log[2] for log in loss_logs]

    setPlot()
    fig, axs = plt.subplots(1, 1, figsize=(12,8), squeeze=False, sharey=True)
    axs = axs.ravel()
    ax = axs[0]
    
    ax.plot(epochs, train_losses, label=f'Train: {train_losses[-1]:.5f}', color=BLUE_m)
    ax.plot(epochs, eval_losses, label=f'Test: {eval_losses[-1]:.5f}', color=RED_m)
    ax.set_xlabel('Epochs')
    ax.set_ylabel('Loss')
    ax.set_yscale('log')
    ax.legend()
    set_axes_tick1([ax], xlabel='Epochs', ylabel='Loss', legend=True, w=1, tick_minor=True, alpha=0.8, top_right_spine=True, grid=True)
    plt.tight_layout()
    for ftype in ['pdf']:
        plt.savefig(f'{save_path}.{ftype}', bbox_inches='tight')
    plt.close()

def plot_loss_file(loss_file, save_path):
    loss_logs = []
    with open(loss_file, 'r') as f:
        reader = csv.reader(f)
        next(reader)  # Skip header
        for row in reader:
            loss_logs.append([int(row[0]), float(row[1]), float(row[2])])
    plot_loss_curve(loss_logs, save_path)

def train_model(logger, model, train_rhos, test_rhos, batch_size=32, max_epochs=100, lr=0.01, lambda_prior_base=0.0, lambda_expert_base=0.0, \
                eval_every=10, checkpoint_path='checkpoints', loss_file='losses.csv', metric='superfidelity', n_shots = -1, tau=1.0, gamma=1.0,\
                component_indices=None, grad_only=False):
    optimizer = optax.adam(lr)
    opt_state = optimizer.init(model.params)
    
    train_sk = None  # We'll use this for shadows kernel case
    if metric == 'shadows_kernel':
        logger.info("Using shadows kernel metric for training.")
        # Convert train_rhos to batched ClassicalSK PyTree
        train_sk = generate_classical_sk_rhos(jax.random.PRNGKey(42), n_shots, train_rhos, tau, gamma)
    else:
        # For other metrics, keep train_rhos as-is (assuming it's a jnp.array of rhos)
        pass

    @jax.value_and_grad
    def grad_wrapper(params, batch_rhos, epoch):
        return model.loss_fn(params, batch_rhos, batch_size, epoch, max_epochs, lambda_prior_base, lambda_expert_base, metric=metric, n_shots=n_shots)

    if grad_only:
        _, grads = grad_wrapper(model.params, train_rhos[:batch_size] if train_sk is None else jax.tree.map(lambda x: x[:batch_size], train_sk), 0)
    
        # Flatten the grad tree to a 1D array
        flat_grads, treedef = tree_util.tree_flatten(grads)
        flat_grad_array = jnp.concatenate([g.ravel() for g in flat_grads])
        
        if component_indices is None:
            # Default: First component
            return flat_grad_array[0:1]  # Return as array for stacking
        else:
            # Sample specific components
            return flat_grad_array[component_indices]
    
    # Loss log file
    loss_logs = []  # List of [epoch, train_loss, test_w1]
    with open(loss_file, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['epoch', 'train_loss', 'eval_loss'])

    shuffle_key = jax.random.PRNGKey(0)  # Initial key for shuffling

    # We evaluate first at epoch 0
    eval_loss = evaluate_model(model, test_rhos)

    for epoch in range(max_epochs):
        # Shuffle train_rhos at the start of each epoch
        shuffle_key, subkey = jax.random.split(shuffle_key)
        num_train = train_rhos.shape[0] if train_sk is None else train_sk.CS_x.shape[0]  # Get effective 'batch' size from a leaf
        indices = jax.random.permutation(subkey, num_train)

        if train_sk is not None:
            # Shuffle the batched ClassicalSK PyTree by permuting each array leaf
            shuffled_train_data = jax.tree.map(lambda x: x[indices], train_sk)
        else:
            # For non-shadows, shuffle the array directly
            shuffled_train_data = train_rhos[indices]
        
        epoch_loss = 0.0
        num_batches = num_train // batch_size
        
        for batch_idx in range(num_batches):
            start = batch_idx * batch_size
            end = start + batch_size

            if train_sk is not None:
                # Slice the batched ClassicalSK PyTree for this batch
                batch_data = jax.tree.map(lambda x: x[start:end], shuffled_train_data)
            else:
                batch_data = shuffled_train_data[start:end]

            loss, grads = grad_wrapper(model.params, batch_data, epoch)
            if epoch == 0 and batch_idx == 0:
                logger.info(f"Epoch 0, Train Loss: {loss}, Test Loss: {eval_loss}")
                loss_logs.append([0, float(loss), float(eval_loss)])
                with open(loss_file, 'a', newline='') as f:
                    writer = csv.writer(f)
                    writer.writerow([0, float(loss), float(eval_loss)]) 
            
            updates, opt_state = optimizer.update(grads, opt_state)
            model.params = optax.apply_updates(model.params, updates)
            epoch_loss += loss
        
        epoch_loss /= num_batches if num_batches > 0 else 1  # Average train loss
        
        if epoch % eval_every == 0:
            eval_loss = evaluate_model(model, test_rhos)
            logger.info(f"Epoch {epoch+1}, Train Loss: {epoch_loss}, Test Loss: {eval_loss}")
            loss_logs.append([epoch+1, float(epoch_loss), float(eval_loss)])

            # Append eval_loss to the last row (or overwrite if needed; here append new with test_w1)
            with open(loss_file, 'a', newline='') as f:
                writer = csv.writer(f)
                writer.writerow([epoch+1, float(epoch_loss), float(eval_loss)])  # New row for eval

            # Save params
            save_params(model.params, checkpoint_path)

            # Plot loss curve
            plot_loss_curve(loss_logs, loss_file.replace('.csv', '_curve'))
    
    eval_loss = evaluate_model(model, test_rhos)
    logger.info(f"Final Epoch {max_epochs}, Train Loss: {epoch_loss}, Test Loss: {eval_loss}")
    loss_logs.append([max_epochs, float(epoch_loss), float(eval_loss)])
    # Plot loss curve
    plot_loss_curve(loss_logs, loss_file.replace('.csv', '_curve'))
    
    # Append eval_loss to the last row (or overwrite if needed; here append new with test_w1)
    with open(loss_file, 'a', newline='') as f:
        writer = csv.writer(f)
        writer.writerow([max_epochs, float(epoch_loss), float(eval_loss)])  # New row for eval

    save_params(model.params, checkpoint_path)

def evaluate_model(model, test_rhos, gen_batch_size = None, n_shots = -1, visualize = False, save_path = 'eval'):
    if gen_batch_size is None:
        gen_batch_size = test_rhos.shape[0]
    gen_rhos, _ = model.generate_rhos(gen_batch_size, n_shots)
    if visualize:
        plot_density_matrices(gen_rhos, title='Generated Density Matrices', save_path=f'{save_path}_generated_DM')
        plot_density_matrices(test_rhos, title='Test Density Matrices', save_path=f'{save_path}_test_DM')

    if model.n_ancilla == 0:
        # State vectors case
        test_loss = wass_distance_ott(gen_rhos, test_rhos)
    else:
        # We fix the metric here to superfidelity for fast evaluation
        test_loss = wass_distance_density_ott_super(gen_rhos, test_rhos)

        # JUST FOR TESTING, fix true fidelity for evaluation
        # test_loss = wass_distance_density_ott_uhlmann_fidelity(gen_rhos, test_rhos)  
    return test_loss

def evaluate_model_QM9(logger, model, gen_batch_size, max_atoms, threshold, qm9_smiles, target_bond_dist, n_shots = -1, n_atoms=None, encoded_scaled=True, print_smiles=False):
    #gen_batch_size = target_rhos.shape[0]
    gen_rhos, _ = model.generate_rhos(gen_batch_size, n_shots)

    atom_type, positions = [], []
    for rho in gen_rhos:
        x_decoded = jnp.abs(rho)
        x_decoded = jnp.real(x_decoded)
        atom_type_one, position_one = update_reconstruct_func(x_decoded, max_atoms, threshold, known_n_atoms=n_atoms, encoded_scaled=encoded_scaled)
        #atom_type_one, position_one = reconstruct_func(x_decoded, max_atoms, threshold)
        
        if atom_type_one is not None:
            atom_type.append(atom_type_one)
            positions.append(position_one)
    drug_dict = {"number": atom_type, "position": positions}

    valid_ratio, unique_ratio, novel_ratio, uniq_valid, novel_valid, avg_n_atoms, avg_n_rings, bond_mmds, _, _ = calculate_metric(
        logger,
        qm9_smiles,
        drug_dict,
        target_bond_dist=target_bond_dist,
        print_smiles=print_smiles
    )
    logger.info(f"Thres={threshold}, known_atoms = {n_atoms}, encoded_scaled = {encoded_scaled} | Validity: {valid_ratio*100 :.2f} %, Unique x Valid: {uniq_valid*100 :.2f} %, Novelty x Valid: {novel_valid*100 :.2f} %, #Atoms: {avg_n_atoms :.2f}, #Rings: {avg_n_rings :.2f}, Unique: {unique_ratio*100 :.2f} %, Novelty: {novel_ratio*100 :.2f} %")
    if len(bond_mmds) > 0:
        for key, value in bond_mmds.items():
            logger.info(f"Bond MMD {key}: {value}")

def objective(trial, model, target_rhos, batch_size=32, max_epochs=100, metric='superfidelity', n_shots = -1, tau=1.0, gamma=1.0):
    # Suggest hyperparameters to tune
    lr = trial.suggest_float('lr', 1e-4, 1e-1, log=True)  # Log scale for lr
    lambda_prior_base, lambda_expert_base = 0.0, 0.0
    if model.n_modes > 1 and model.use_prior and model.train_prior:
        lambda_prior_base = trial.suggest_float('lambda_prior_base', 1e-3, 1e-1, log=True)

    # We do not add the entropy regularization for experts here
    # Enable it if desired
    if model.use_prior and model.N_experts > 1:
        lambda_expert_base = trial.suggest_float('lambda_expert_base', 1e-3, 1e-1, log=True)
    # Optionally tune others, e.g.:
    # batch_size = trial.suggest_int('batch_size', 16, 128)
    # n_layers = trial.suggest_int('n_layers', 1, 5)
    
    target_sk = None  # For shadows kernel case
    if metric == 'shadows_kernel':
        # We first convert target_rhos to classical shadows
        keys = jax.random.split(jax.random.PRNGKey(432), target_rhos.shape[0])
        target_sk = generate_classical_sk_vmap_rho(keys, n_shots, target_rhos, tau, gamma)
    else:
        # For other metrics, keep target_rhos as-is (assuming it's a jnp.array of rhos)
        pass

    optimizer = optax.adam(lr)
    opt_state = optimizer.init(model.params)
    
    @jax.value_and_grad
    def grad_wrapper(params, batch_rhos, epoch):
        return model.loss_fn(params, batch_rhos, batch_size, epoch, max_epochs, lambda_prior_base, lambda_expert_base, metric=metric, n_shots=n_shots)
    
    shuffle_key = jax.random.PRNGKey(0)  # Initial key for shuffling
    num_dat = target_rhos.shape[0] if target_sk is None else target_sk.CS_x.shape[0]  # Get effective 'batch' size from a leaf
    
    for epoch in range(max_epochs):
        # Shuffle target_rhos at the start of each epoch
        shuffle_key, subkey = jax.random.split(shuffle_key)
        indices = jax.random.permutation(subkey, num_dat)

        if target_sk is not None:
            # Shuffle the batched ClassicalSK PyTree by permuting each array leaf
            shuffled_target_data = jax.tree.map(lambda x: x[indices], target_sk)
        else:
            # For non-shadows, shuffle the array directly
            shuffled_target_data = target_rhos[indices]

        epoch_loss = 0.0
        num_batches = num_dat // batch_size
        
        for batch_idx in range(num_batches):
            start = batch_idx * batch_size
            end = start + batch_size
            if target_sk is not None:
                # Slice the batched ClassicalSK PyTree for this batch
                batch_data = jax.tree.map(lambda x: x[start:end], shuffled_target_data)
            else:
                batch_data = shuffled_target_data[start:end]

            loss, grads = grad_wrapper(model.params, batch_data, epoch)
            updates, opt_state = optimizer.update(grads, opt_state)
            model.params = optax.apply_updates(model.params, updates)
            epoch_loss += loss
        
        epoch_loss /= num_batches if num_batches > 0 else 1  # Average loss
        
        # Report average epoch loss to Optuna for pruning (every 10 epochs or so)
        if epoch % 10 == 0:
            trial.report(epoch_loss, epoch)
            if trial.should_prune():
                raise optuna.TrialPruned()
    
    # Objective: Final loss but we evaluate on the full target set
    if target_sk is not None:
        # Use shadows for evaluation
        final_loss = model.loss_fn(model.params, target_sk, num_dat, max_epochs, max_epochs, lambda_prior_base, lambda_expert_base, metric=metric, n_shots=n_shots)
    else:
        final_loss = model.loss_fn(model.params, target_rhos, num_dat, max_epochs, max_epochs, lambda_prior_base, lambda_expert_base, metric=metric, n_shots=n_shots)
    return final_loss

def compute_grad_components(model, target_data, batch_size, epoch, max_epochs, lambda_prior_base, lambda_expert_base, metric, n_shots, component_indices=None):
    @jax.value_and_grad
    def wrapped_loss(params):
        return model.loss_fn(params, target_data, batch_size, epoch, max_epochs, lambda_prior_base, lambda_expert_base, metric=metric, n_shots=n_shots)
    
    _, grads = wrapped_loss(model.params)
    
    # Flatten the grad tree to a 1D array
    flat_grads, treedef = tree_util.tree_flatten(grads)
    flat_grad_array = jnp.concatenate([g.ravel() for g in flat_grads])
    
    if component_indices is None:
        # Default: First component
        return flat_grad_array[0:1]  # Return as array for stacking
    else:
        # Sample specific components
        return flat_grad_array[component_indices]


def pqc_loss(theta_batch, rand_theta, n_qubits, n_ancilla, n_layers, n_rand_layers, target_data, metric):
    rhos = hea_pqc(None, theta_batch, rand_theta, n_qubits, n_ancilla, n_layers, n_rand_layers)
    if metric == 'superfidelity':
        return wass_distance_density_ott_super(rhos, target_data)
    elif metric == 'fidelity':
        return wass_distance_density_ott_uhlmann_fidelity(rhos, target_data)
    elif metric == 'shadows_kernel':
        raise NotImplementedError("Shadows kernel not implemented in this snippet")
    else:
        raise NotImplementedError(f"Unknown metric: {metric}")

pqc_loss_and_grad = jax.value_and_grad(pqc_loss)

#@partial(jax.jit, static_argnames=('n_qubits', 'n_ancilla', 'n_layers', 'n_rand_layers', 'metric', 'return_mode'))
def compute_pqc_grad_components(theta, rand_theta, n_qubits, n_ancilla, n_layers, n_rand_layers, target_data, metric, component_indices, return_mode):
    _, grads = pqc_loss_and_grad(
        theta, rand_theta, n_qubits, n_ancilla, n_layers, n_rand_layers, target_data, metric
    )
    
    # Flatten the grad (grads is array of shape [batch_size, num_pqc_params])
    flat_grad_array = grads.ravel()
    
    if return_mode == 'first':
        return flat_grad_array[0:1]
    elif return_mode == 'mean_sq':
        return jnp.array([jnp.mean(flat_grad_array ** 2)])
    elif return_mode == 'selected':
        return flat_grad_array[component_indices]
    elif return_mode == 'all':
        return flat_grad_array
    else:
        raise ValueError(f"Unknown return_mode: {return_mode}")
    