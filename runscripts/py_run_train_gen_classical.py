#!/usr/bin/env python
# # -*- coding: utf-8 -*-

import numpy as np 
import os 
import multiprocessing as mp
import argparse


# Network params
class NParams():
    def __init__(self, n_qubits, n_ancilla, d_latent, hidden_dim, hidden_layers, activ):
        self.n_qubits = n_qubits
        self.n_ancilla = n_ancilla
        self.d_latent = d_latent
        self.hidden_dim = hidden_dim
        self.hidden_layers = hidden_layers
        self.activ = activ

# Data params
class DParams():
    def __init__(self, dat_name, n_data, n_atoms=None, n_rings=None):
        self.dat_name = dat_name
        self.n_data = n_data
        self.n_atoms = n_atoms
        self.n_rings = n_rings

# Optimizer params
class OParams():
    def __init__(self, n_outer_epochs, batch_size, dist_type, hyper_trials, eval_every):        
        self.n_outer_epochs = n_outer_epochs
        self.batch_size = batch_size
        self.dist_type = dist_type
        self.hyper_trials = hyper_trials
        self.eval_every = eval_every

# For prior and experts
class PParams():
    def __init__(self, n_modes, train_prior, use_prior):
        self.n_modes = n_modes
        self.train_prior = train_prior
        self.use_prior = use_prior

def execute_job(bin, nparams, dparams, oparams, pparams, save_dir, rseed, n_threads):
    print(f'Start process with rseed={rseed}')
    cmd = f'python {bin} \
            --n_qubits {nparams.n_qubits} \
            --n_ancilla {nparams.n_ancilla} \
            --d_latent {nparams.d_latent} \
            --hidden_dim {nparams.hidden_dim} \
            --hidden_layers {nparams.hidden_layers} \
            --activ {nparams.activ} \
            --dat_name {dparams.dat_name} \
            --n_data {dparams.n_data} \
            --n_atoms {dparams.n_atoms} \
            --n_rings {dparams.n_rings} \
            --n_outer_epochs {oparams.n_outer_epochs} \
            --batch_size {oparams.batch_size} \
            --dist_type {oparams.dist_type} \
            --hyper_trials {oparams.hyper_trials} \
            --eval_every {oparams.eval_every} \
            --n_modes {pparams.n_modes} \
            --train_prior {pparams.train_prior} \
            --use_prior {pparams.use_prior} \
            --rseed {rseed} \
            --save_dir {save_dir}'
    os.system(cmd)
    print(f'Finish process with rseed={rseed}')

    
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--save_dir', type=str, default='../results/del_qdm_test1')
    parser.add_argument('--bin', type=str, default='../source/main_gen_classical.py')
    # For model
    parser.add_argument('--d_latent', type=int, default=4, help='Dimension of the latent space')
    parser.add_argument('--hidden_dim', type=int, default=32, help='Hidden dimension for MLPs')
    parser.add_argument('--hidden_layers', type=int, default=2, help='Number of hidden layers for MLPs')
    parser.add_argument('--n_qubits', type=int, default=4, help='Number of data qubits')
    parser.add_argument('--n_ancilla', type=int, default=2, help='Number of ancilla qubits')
    parser.add_argument('--activ', type=str, default='tanh', help='Activation function for MLPs: relu, tanh, sigmoid, gelu')

    # For data
    parser.add_argument('--dat_name', type=str, default='fixed_multi_cluster', help='name of the data: fixed_multi_cluster')
    parser.add_argument('--n_data', type=int, default=2048, help='Number of data')
    parser.add_argument('--n_atoms', type=int, default=-1, help='Number of atoms')
    parser.add_argument('--n_rings', type=int, default=-1, help='Number of rings')

    # For  training
    parser.add_argument('--n_outer_epochs', type=int, default=1000, help='Number of outer training epoch')
    parser.add_argument('--batch_size', type=int, default=32, help='Batch size for training')
    parser.add_argument('--eval_every', type=int, default=5, help='Number of epochs to evaluate')
    parser.add_argument('--dist_type', type=str, default='wass', help='Type of distance: wass or mmd') 
    parser.add_argument('--hyper_trials', type=int, default=50, help='Number of hyperparameter tuning trials')

    # For prior
    parser.add_argument('--n_modes', type=int, default=1, help='Number of mixture modes in prior')
    parser.add_argument('--train_prior', type=int, default=0, help='Train prior or not, 1 for True, 0 for False')
    parser.add_argument('--use_prior', type=int, default=0, help='Use prior or not, 1 for True, 0 for False (if 0, directly learn thetas)')

    # For system
    parser.add_argument('--rseed', type=str, default='0', help='Random seed')
    parser.add_argument('--threads', type=int, default=1, help='Number of threads')

    args = parser.parse_args()

    save_dir, d_latent = args.save_dir, args.d_latent
    n_data, n_outer_epochs = args.n_data, args.n_outer_epochs
    dat_name, n_qubits, n_ancilla, rseed = args.dat_name, args.n_qubits, args.n_ancilla, args.rseed
    n_threads = args.threads
    batch_size, eval_every = args.batch_size, args.eval_every
    hidden_dim, hidden_layers, activ = args.hidden_dim, args.hidden_layers, args.activ

    n_modes, train_prior, use_prior = args.n_modes, args.train_prior, args.use_prior
    n_atoms, n_rings = args.n_atoms, args.n_rings

    rseeds = [int(x) for x in args.rseed.split(',')]
    dat_names = [str(x) for x in args.dat_name.split(',')]
    dist_types = [str(x) for x in args.dist_type.split(',')]


    pparams = PParams(n_modes=n_modes, train_prior=train_prior, use_prior=use_prior)
    args_list = []
    for dat_name in dat_names:
      dparams = DParams(dat_name, n_data, n_atoms=n_atoms, n_rings=n_rings)
    # Create the network parameters
    nparams = NParams(n_qubits=n_qubits, n_ancilla=n_ancilla, d_latent=d_latent, hidden_dim=hidden_dim, hidden_layers=hidden_layers, activ=activ)
    for dist_type in dist_types:
        oparams = OParams(n_outer_epochs=n_outer_epochs, batch_size=batch_size, dist_type=dist_type, \
                            hyper_trials=args.hyper_trials, eval_every=eval_every)
        
        for rseed in rseeds:
            args_list.append((
                args.bin,
                nparams,
                dparams,
                oparams,
                pparams,
                save_dir,
                rseed,
                n_threads
            ))
    n_workers = min(mp.cpu_count(), len(args_list))

    with mp.Pool(processes=n_workers) as pool:
        # starmap will call execute_job(*args_tuple) for each entry in job_args
        pool.starmap(execute_job, args_list, chunksize=1)