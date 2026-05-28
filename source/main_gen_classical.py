import numpy as np
import warnings

class ComplexWarning(Warning):
    pass

np.ComplexWarning = ComplexWarning
warnings.simplefilter('ignore', ComplexWarning)

import os
import argparse

from utils.loginit import get_module_logger
from utils.utils import *
from model.train_utils import *
from model.classical_latent import ClassicalLatentDensityGenerator

import optuna


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--save_dir', type=str, default='../results/classical_baseline')

    # Model
    parser.add_argument('--d_latent', type=int, default=4, help='Latent dimension')
    parser.add_argument('--hidden_dim', type=int, default=64, help='MLP hidden dimension')
    parser.add_argument('--hidden_layers', type=int, default=2, help='Number of MLP hidden layers')
    parser.add_argument('--n_qubits', type=int, default=4, help='Number of data qubits')
    parser.add_argument('--n_ancilla', type=int, default=2, help='Number of ancilla qubits (in creating data)')
    parser.add_argument('--activ', type=str, default='tanh', help='MLP activation')
    parser.add_argument('--classical_complex_output', type=int, default=1,
                        help='1: complex matrix output, 0: real matrix output')

    # Prior
    parser.add_argument('--n_modes', type=int, default=1, help='Number of mixture modes in prior')
    parser.add_argument('--train_prior', type=int, default=0, help='1: train prior, 0: fixed prior')
    parser.add_argument('--use_prior', type=int, default=1, help='1: normal, 2: uniform, 3: beta')

    # Data
    parser.add_argument('--dat_name', type=str, default='fixed_multi_cluster',
                        help='fixed_multi_cluster, rand_multi_cluster, qm9')
    parser.add_argument('--n_data', type=int, default=2048, help='Number of samples')
    parser.add_argument('--n_atoms', type=int, default=7, help='QM9 atom filter')
    parser.add_argument('--n_rings', type=int, default=2, help='QM9 ring filter')

    # Training
    parser.add_argument('--dist_type', type=str, default='wass', help='Type of distance: wass or mmd') 
    parser.add_argument('--n_outer_epochs', type=int, default=1000, help='Training epochs')
    parser.add_argument('--batch_size', type=int, default=32, help='Batch size')
    parser.add_argument('--eval_every', type=int, default=5, help='Evaluation frequency')
    parser.add_argument('--metric', type=str, default='superfidelity',
                        help='superfidelity or shadows_kernel')
    parser.add_argument('--hyper_trials', type=int, default=-1, help='Optuna trials')
    parser.add_argument('--epoch_trials', type=int, default=50, help='Epochs per Optuna trial')

    # System
    parser.add_argument('--rseed', type=int, default=0, help='Random seed')

    args = parser.parse_args()

    save_dir = args.save_dir
    d_latent = args.d_latent
    hidden_dim = args.hidden_dim
    hidden_layers = args.hidden_layers
    n_qubits = args.n_qubits
    n_ancilla = args.n_ancilla
    activ = args.activ
    classical_complex_output = bool(args.classical_complex_output)

    n_modes = args.n_modes
    train_prior = bool(args.train_prior)
    use_prior = args.use_prior

    dat_name = args.dat_name
    n_data = args.n_data
    n_atoms = args.n_atoms
    n_rings = args.n_rings

    n_outer_epochs = args.n_outer_epochs
    batch_size = args.batch_size
    eval_every = args.eval_every
    dist_type = args.dist_type
    metric = args.metric
    hyper_trials = args.hyper_trials
    epoch_trials = args.epoch_trials

    rseed = args.rseed

    if use_prior not in [1, 2, 3]:
        raise ValueError('For the classical baseline, use_prior must be one of {1, 2, 3}.')

    log_dir = os.path.join(save_dir, 'log')
    res_dir = os.path.join(save_dir, 'res')
    ckpt_dir = os.path.join(save_dir, 'checkpoints')
    os.makedirs(log_dir, exist_ok=True)
    os.makedirs(res_dir, exist_ok=True)
    os.makedirs(ckpt_dir, exist_ok=True)

    basename = f'{dat_name}'
    if dat_name == 'qm9':
        basename += f'_atoms_{n_atoms}_rings_{n_rings}'
    basename += f'_classical_qubits_{n_qubits}'
    basename += f'_dlatent_{d_latent}_hid_{hidden_dim}_{hidden_layers}'
    basename += f'_dat_{n_data}_prior_{use_prior}_train_{int(train_prior)}_modes_{n_modes}'
    basename += f'_epoch_{n_outer_epochs}_batch_{batch_size}'
    basename += f'_{activ}_complex_{int(classical_complex_output)}'
    basename += f'_{metric}_seed_{rseed}'

    log_filename = os.path.join(log_dir, f'{basename}.log')
    logger = get_module_logger(__name__, log_filename, level='info')
    logger.info(log_filename)
    logger.info(args)

    np.random.seed(rseed)

    logger.info('Generating data...')
    if dat_name == 'fixed_multi_cluster':
        target_rhos = generate_fixed_multi_clustered_densities(n_qubits, n_ancilla, rseed, n_data)
    elif dat_name == 'rand_multi_cluster':
        target_rhos = generate_rand_multi_clustered_densities(n_qubits, n_ancilla, rseed, n_data, 10)
    elif dat_name == 'qm9':
        target_rhos = load_qm9_data(
            dat_name, n_qubits, n_rings, n_atoms, n_data, rseed,
            file_path='../datasets/mol/'
        )
    else:
        raise ValueError(f'Unknown data name: {dat_name}')

    logger.info(f'{dat_name} data shape: {target_rhos.shape}')

    if dat_name == 'qm9' and n_atoms == 7 and n_rings == 2:
        train_rhos = target_rhos[:200]
        test_rhos = target_rhos
    elif dat_name == 'qm9' and n_atoms == 8 and n_rings == 2:
        train_rhos = target_rhos[:2000]
        test_rhos = target_rhos
    else:
        split_idx = int(0.5 * target_rhos.shape[0])
        train_rhos = target_rhos[:split_idx]
        test_rhos = target_rhos[split_idx:]

    checkpoint_path = os.path.join(ckpt_dir, f'params_{basename}.pkl')
    loss_file = os.path.join(res_dir, f'loss_{basename}.csv')

    mlp_hidden = (hidden_dim,) * hidden_layers

    def build_model():
        return ClassicalLatentDensityGenerator(
            n_qubits=n_qubits,
            n_ancilla=n_ancilla,
            d_latent=d_latent,
            n_modes=n_modes,
            train_prior=train_prior,
            use_prior=use_prior,
            mlp_hidden=mlp_hidden,
            activ=activ,
            rseed=rseed,
            complex_output=classical_complex_output,
        )

    if os.path.exists(checkpoint_path):
        logger.info(f'Loading model parameters from {checkpoint_path}...')
        model = build_model()
        model.params = load_params(checkpoint_path)

        if False:  # Set to True to re-evaluate loaded model
            test_loss = evaluate_model(
                model,
                test_rhos,
                visualize=False,
                save_path=checkpoint_path.replace('.pkl', '_eval')
            )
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
                                        target_bond_dist=target_bond_dist, n_atoms=atoms_t, encoded_scaled=encoded_scaled)

        if os.path.exists(loss_file):
            plot_loss_file(loss_file, loss_file.replace('.csv', '_curve'))
        
    else:
        if hyper_trials > 0:
            logger.info('Tuning hyperparameters with Optuna...')
            model = build_model()
            study = optuna.create_study(direction='minimize')
            study.optimize(
                lambda trial: objective(
                    trial,
                    model,
                    target_rhos=train_rhos,
                    batch_size=batch_size,
                    max_epochs=epoch_trials,
                    n_shots=-1,
                    metric=metric
                ),
                n_trials=hyper_trials
            )

            logger.info(f'Best hyperparameters: {study.best_params}')
            logger.info(f'Best loss: {study.best_value}')

            best_lr = study.best_params['lr']
            best_lambda_prior_base = 0.0
            if n_modes > 1 and use_prior > 0 and train_prior:
                best_lambda_prior_base = study.best_params.get('lambda_prior_base', 0.0)
        else:
            best_lr = 1e-3
            best_lambda_prior_base = 0.0
            if n_modes > 1 and use_prior > 0 and train_prior:
                best_lambda_prior_base = 0.01

            logger.info(
                f'Using default hyperparameters: '
                f'best_lr={best_lr}, best_lambda_prior_base={best_lambda_prior_base}'
            )

        model = build_model()

        train_model(
            logger,
            model,
            train_rhos=train_rhos,
            test_rhos=test_rhos,
            batch_size=batch_size,
            max_epochs=n_outer_epochs,
            eval_every=eval_every,
            lr=best_lr,
            lambda_prior_base=best_lambda_prior_base,
            lambda_expert_base=0.0,
            checkpoint_path=checkpoint_path,
            loss_file=loss_file,
            metric=metric,
            n_shots=-1,
        )