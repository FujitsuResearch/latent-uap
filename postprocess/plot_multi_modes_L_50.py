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

    parser.add_argument('--parents', type=str, default='../results/20260121_multi_cluster')
    parser.add_argument('--folder', type=str, default='fixed_multi_cluster_qubits_4_dat_2048_npj_2_prior_0_train_0_modes_1_experts_1')
    parser.add_argument('--base', type=str, default='loss_fixed_multi_cluster_qubits_4_2_lays_10_wass_dlatent_4_hid_32_2_dat_2048_prior_0_train_0_modes_1_experts_1_epoch_2000_128_superfidelity_shots_-1')

    parser.add_argument('--experts', type=int, default=1)
    parser.add_argument('--epochs', type=int, default=2000)
    parser.add_argument('--shots', type=int, default=-1)
    parser.add_argument('--xmax', type=int, default=2000)
    parser.add_argument('--plot', type=str, default='Test', help='which loss to plot: train or val')

    args = parser.parse_args()
    folder, base, experts = args.folder, args.base, args.experts
    shots, n_epoch = args.shots, args.epochs
    plot_type = args.plot

    base = base.replace('epoch_2000_', f'epoch_{n_epoch}_').replace('shots_-1', f'shots_{shots}')
    

    colors = ['k', putils.BROWN, putils.BLUE_2, putils.ORANGE_2, putils.GREEN_2, putils.PURPLE_m]
    styls = ['-', '--', ':','-.','--','-']
    labels = ['No latent', 'Linear', 'Gaussian $(M=1)$', 'Uniform $(M=1)$', 'Gaussian $(M=4)$', 'Uniform $(M=4)$']
    fig_dir = os.path.join(args.parents, 'figs')
    os.makedirs(fig_dir, exist_ok=True)
    save_path = os.path.join(fig_dir, f'multi_modes_L_{base}')
    putils.setPlot(fontsize=28, labelsize=28)
    fig, axs = plt.subplots(1, 2, figsize=(13,7), squeeze=False, sharey=True)
    axs = axs.ravel()
    axs[0].set_title('$n=4, L=50$', fontsize=28)
    axs[1].set_title('$n=8, L=10$', fontsize=28)
    nqubit_ls = [4, 8]
    lay_ls = [50, 10] 

    for i in range(2):
        ax = axs[i]
        nqubits = nqubit_ls[i]
        layers = lay_ls[i]
        base_2 = base.replace('qubits_4_', f'qubits_{nqubits}_').replace('lays_10_', f'lays_{layers}_')
        folder_2 = folder.replace('qubits_4_', f'qubits_{nqubits}_')
        cl_index = 0

        for prior in [0, -1, 1, 2]:
            for modes in [1, 4]:
                tmp = f'prior_{prior}_train_0_modes_{modes}_experts_1'
                if prior == 0:
                    tmp = f'prior_{prior}_train_1_modes_{modes}_experts_1'
                if prior <= 0 and modes > 1:
                    continue
                color = colors[cl_index]
                style = styls[cl_index]
                epochs = []
                train_stack, eval_stack = [], []
                base_tmp = base_2.replace(f'prior_0_train_0_modes_1_experts_1', tmp)
                folder_tmp = folder_2.replace(f'prior_0_train_0_modes_1_experts_1', tmp)
                for rseed in range(10):
                    log_file = os.path.join(args.parents, folder_tmp, 'res', f'{base_tmp}_seed_{rseed}.csv')
                    if os.path.exists(log_file):
                        epochs, train_losses, eval_losses = load_loss_file(log_file, n_epoch)
                        train_stack.append(train_losses)
                        eval_stack.append(eval_losses)
                
                train_stack = np.array(train_stack)
                eval_stack = np.array(eval_stack)
                if plot_type == 'Train':
                    avg_eval = np.mean(train_stack, axis=0)
                    std_eval = np.std(train_stack, axis=0)
                else:
                    avg_eval = np.mean(eval_stack, axis=0)
                    std_eval = np.std(eval_stack, axis=0)
                if epochs is None or len(epochs) == 0:
                    continue

                ax.plot(epochs, avg_eval, alpha=0.9, label=labels[cl_index], color=color, lw=2, linestyle=style)
                ax.fill_between(epochs, avg_eval - std_eval, avg_eval + std_eval, alpha=0.2, color=color)
                cl_index += 1
    
    for ax in axs:
        ax.set_yscale('log')
        ax.set_ylim(bottom=1e-3, top=1.1)
        ax.set_xlim([-10, args.xmax])
    putils.set_axes_tick1(axs, xlabel='Epochs', ylabel=f'{plot_type} Loss', legend=False, w=3, tick_minor=True, alpha=0.8, top_right_spine=True, grid=True)
    plt.tight_layout()
    for ftype in ['png', 'pdf', 'svg']:
        plt.savefig(f'{save_path}.{ftype}', bbox_inches='tight')
    plt.close()