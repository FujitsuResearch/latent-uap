import numpy as np
import os
import argparse
import matplotlib.pyplot as plt

import sys
sys.path.insert(1, '../source/utils/')
import plot_utils as putils
import csv

def load_loss_file(loss_file, n_epoch=None):
    loss_logs = []
    if n_epoch is not None:
        loss_file_epoch_1 = loss_file.replace(f'_epoch_{n_epoch}_', '_epoch_1_')
        if os.path.exists(loss_file_epoch_1):
            with open(loss_file_epoch_1, 'r') as f:
                reader = csv.reader(f)
                next(reader)  # Skip header
                for row in reader:
                    loss_logs.append([int(row[0]), float(row[1]), float(row[2])])
        
    with open(loss_file, 'r') as f:
        reader = csv.reader(f)
        next(reader)  # Skip header
        for row in reader:
            loss_logs.append([int(row[0]), float(row[1]), float(row[2])])
    epochs = [log[0] for log in loss_logs]
    train_losses = [log[1] for log in loss_logs]
    eval_losses = [log[2] for log in loss_logs]
    return epochs, train_losses, eval_losses

if __name__ == "__main__":
    # Check for command line arguments
    parser = argparse.ArgumentParser()

    parser.add_argument('--parents', type=str, default='../results')
    parser.add_argument('--folder', type=str, default='20260121_check_BP_PQC')
    parser.add_argument('--base', type=str, default='fixed_multi_cluster_qubits_4_2_lays_L_wass_dlatent_4_hid_32_2_dat_2048_prior_P_modes_M_experts_E_BATCH_superfidelity_shots_-1_init_I_grads_G')
    parser.add_argument('--n_grads', type=int, default=0)
    parser.add_argument('--lays', type=int, default=10)
    parser.add_argument('--batch_size', type=int, default=128)
    parser.add_argument('--init_size', type=int, default=1024)

    args = parser.parse_args()
    folder, base, n_grads, lays, batch_size, init_size = args.folder, args.base, args.n_grads, args.lays, args.batch_size, args.init_size
    base = base.replace('grads_G', f'grads_{n_grads}').replace('_BATCH_', f'_{batch_size}_').replace('init_I_', f'init_{init_size}_')
    
    qubits = [4, 6, 8, 10, 12]
    prior_lb = ['No Latent', 'Rand', 'Gauss-linear', 'Gauss-tanh']
    
    #labels = ['No Latent', f'{prior_lb[prior]}, M=1, E=1', f'{prior_lb[prior]}, M=4, E=1', f'{prior_lb[prior]}, M=1, E=4']
    tmps = [f'prior_0_modes_1_experts_1', f'prior_-1_modes_1_experts_1', f'prior_1_modes_1_experts_1', f'prior_1_modes_1_experts_1']
    colors = [putils.PURPLE_m, putils.BLUE_2, putils.ORANGE_2, putils.GREEN_2]
    style = ['-', '--', '-.', ':']

    fig_dir = os.path.join(args.parents, folder, 'figs')
    os.makedirs(fig_dir, exist_ok=True)
    save_path = os.path.join(fig_dir, f'check_BP_qubits_{base}')
    putils.setPlot()
    fig, axs = plt.subplots(1, 1, figsize=(8,6), squeeze=False, sharey=True)
    axs = axs.ravel()
    ax = axs[0]

    ax.set_yscale('log')
    #ax.set_xscale('log')
    for i in range(len(tmps)):
        tmp = tmps[i]
        label = prior_lb[i]

        mean_val_grads, std_val_grads = [], []
        xs = []
        for nq in qubits:
            base_tmp = base.replace(f'prior_P_modes_M_experts_E', tmp).replace('lays_L_', f'lays_{lays}_').replace('qubits_4_', f'qubits_{nq}_')
            if label == 'Gauss-linear':
                base_tmp = base_tmp.replace('wass_dlatent', 'wass_linear_dlatent')
            #if nq == 12:
            #    base_tmp = base_tmp.replace(f'init_{init_size}_', f'init_128_')
            log_file = os.path.join(args.parents, folder, 'log', f'{base_tmp}.log')
            if os.path.exists(log_file) == False:
                #print(f'File not found: {log_file}')
                continue
            with open(log_file, 'r') as f:
                lines = f.readlines()
                for line in lines:
                    if 'Avg variance of selected gradient components over' in line:
                        parts = line.strip().split('Avg variance of selected gradient components over')[1]
                        var_part = parts.split('inits:')[1].strip()
                        var_value = float(var_part.split('+/-')[0].strip())
                        mean_val_grads.append(var_value)
                        xs.append(nq)
                        ylabel = r'$\mathrm{Var}_{\theta} \left[ \frac{\partial L}{\partial \theta} \right]$'
                        break
                    if 'Avg mean squared gradient over' in line:
                        parts = line.strip().split('Avg mean squared gradient over')[1]
                        mean_sq_part = parts.split('inits:')[1].strip()
                        mean_sq_value = float(mean_sq_part.split('+/-')[0].strip())
                        std_sq_value = float(mean_sq_part.split('+/-')[1].strip())
                        mean_val_grads.append(mean_sq_value)
                        std_val_grads.append(std_sq_value)
                        xs.append(nq)
                        ylabel = r'$\mathrm{E}_{\boldsymbol{\theta}} \left[ \| \nabla_{\boldsymbol{\theta}} \mathcal{L} \|^2 / \mathrm{dim}(\boldsymbol{\theta}) \right]$'
                        break
            
            print(f'{label} - n={nq}: Mean = {mean_val_grads[-1]:.4e}, Std = {std_val_grads[-1]:.4e}')
        alpha = 1.0 - 0.1 * (i % 10)
        ax.plot(xs, mean_val_grads, marker='o', label=label, color=colors[i], alpha=alpha, linewidth=2, markersize=8, markerfacecolor='white', linestyle=style[i])
        ax.errorbar(xs, mean_val_grads, yerr=np.array(std_val_grads), fmt='o', color=colors[i], alpha=alpha, linewidth=2, markersize=8, markerfacecolor='white', capsize=5)

        
    putils.set_axes_tick1(axs, xlabel='Num. qubits', legend=True, w=1, tick_minor=True, alpha=0.8, top_right_spine=True, grid=True)
    axs[0].set_ylabel(ylabel)
    plt.tight_layout()
    for ftype in ['png', 'pdf', 'svg']:
        plt.savefig(f'{save_path}.{ftype}', bbox_inches='tight')
    plt.close()