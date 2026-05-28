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

    parser.add_argument('--parents', type=str, default='../results/20260125_QM9')
    parser.add_argument('--folder', type=str, default='qm9_qubits_7_dat_488_npj_0_prior_0_train_0_modes_1_experts_1')
    parser.add_argument('--base', type=str, default='loss_qm9_atoms_7_rings_2_qubits_7_0_lays_10_wass_dlatent_4_hid_32_2_dat_488_prior_0_train_0_modes_1_experts_1_epoch_5000_100_superfidelity_shots_-1')

    parser.add_argument('--experts', type=int, default=1)
    parser.add_argument('--modes', type=int, default=4)
    parser.add_argument('--qubits', type=int, default=7)
    parser.add_argument('--epochs', type=int, default=5000)
    parser.add_argument('--shots', type=int, default=-1)
    parser.add_argument('--plot', type=str, default='Test', help='which loss to plot: train or val')

    args = parser.parse_args()
    folder, base, experts, modes = args.folder, args.base, args.experts, args.modes
    qubits, shots, n_epoch = args.qubits, args.shots, args.epochs
    plot_type = args.plot

    base = base.replace('qubits_7_', f'qubits_{qubits}_').replace('epoch_2000_', f'epoch_{n_epoch}_').replace('shots_-1', f'shots_{shots}')
    base = base.replace('experts_1', f'experts_{experts}').replace('modes_1_', f'modes_{modes}_')
    folder = folder.replace('qubits_7_', f'qubits_{qubits}_').replace('experts_1', f'experts_{experts}').replace('modes_1_', f'modes_{modes}_')
    
    layers = [1, 2, 5, 10, 20, 50, 100]
    colors = [putils.BLUE_2, putils.ORANGE_2, putils.GREEN_2, putils.PURPLE_m]
    style = ['-', ':','-.','--','-']

    fig_dir = os.path.join(args.parents, 'figs')
    os.makedirs(fig_dir, exist_ok=True)
    save_path = os.path.join(fig_dir, f'compare_layers_{base}')
    putils.setPlot(fontsize=28, labelsize=28)
    fig, axs = plt.subplots(1, 1, figsize=(12,8), squeeze=False, sharey=True)
    axs = axs.ravel()
    ax = axs[0]

    mpe_lays = [1, 2, 5, 10, 20, 50, 100] 
    mpe_avg = [0.9837398539543385, 0.9779230834702688, 0.8986959332687672, 0.7300820398938275, 0.5184900480998332, 0.9515058207201742, 0.9449938883504506] 
    mpe_std = [0.000504744953283291, 0.008643496629149676, 0.06210824278379728, 0.14817301851694253, 0.14777312502248105, 0.0025202219026054743, 0.0028389183829517065]

    ax.errorbar(mpe_lays, mpe_avg, yerr=mpe_std, color=putils.BLUE_m, fmt='d', linestyle='-', capsize=8, alpha=1.0, markerfacecolor='white', label='Inc. MPE', markeredgewidth=3, markersize=12, linewidth=3)

    prior_labels = ['Inc. MPE', 'Gaussian', 'Uniform', 'Beta']
    for prior in [1]:
        xs, avg_eval_ls_1, std_eval_ls_1 = [], [], []
        avg_eval_ls_2, std_eval_ls_2 = [], []
        avg_eval_ls_3, std_eval_ls_3 = [], []
        avg_eval_ls_4, std_eval_ls_4 = [], []

        folder_tmp = folder.replace('prior_0_', f'prior_{prior}_')
        for i, layer in enumerate(layers):
            train_stack_1, eval_stack_1 = [], []
            train_stack_2, eval_stack_2 = [], []
            train_stack_3, eval_stack_3 = [], []
            train_stack_4, eval_stack_4 = [], []

            base_tmp = base.replace(f'lays_10_', f'lays_{layer}_').replace('prior_0_', f'prior_{prior}_')
            for rseed in range(10):
                log_file = os.path.join(args.parents, folder_tmp, 'res', f'{base_tmp}_seed_{rseed}.csv')
                if os.path.exists(log_file):
                    epochs, train_losses, eval_losses = load_loss_file(log_file, n_epoch)
                    train_stack_1.append(train_losses[5])
                    eval_stack_1.append(eval_losses[5])

                    train_stack_2.append(train_losses[50])
                    eval_stack_2.append(eval_losses[50])

                    train_stack_3.append(train_losses[500])
                    eval_stack_3.append(eval_losses[500])

                    train_stack_4.append(train_losses[-1])
                    eval_stack_4.append(eval_losses[-1])

            if len(eval_stack_1) == 0:
                continue
            train_stack_1, eval_stack_1 = np.array(train_stack_1), np.array(eval_stack_1)
            train_stack_2, eval_stack_2 = np.array(train_stack_2), np.array(eval_stack_2)
            train_stack_3, eval_stack_3 = np.array(train_stack_3), np.array(eval_stack_3)
            train_stack_4, eval_stack_4 = np.array(train_stack_4), np.array(eval_stack_4)

            if plot_type == 'Train':
                avg_eval_1, std_eval_1 = np.mean(train_stack_1, axis=0), np.std(train_stack_1, axis=0)
                avg_eval_2, std_eval_2 = np.mean(train_stack_2, axis=0), np.std(train_stack_2, axis=0)
                avg_eval_3, std_eval_3 = np.mean(train_stack_3, axis=0), np.std(train_stack_3, axis=0)
                avg_eval_4, std_eval_4 = np.mean(train_stack_4, axis=0), np.std(train_stack_4, axis=0)
            else:
                avg_eval_1, std_eval_1 = np.mean(eval_stack_1, axis=0), np.std(eval_stack_1, axis=0)
                avg_eval_2, std_eval_2 = np.mean(eval_stack_2, axis=0), np.std(eval_stack_2, axis=0)
                avg_eval_3, std_eval_3 = np.mean(eval_stack_3, axis=0), np.std(eval_stack_3, axis=0)
                avg_eval_4, std_eval_4 = np.mean(eval_stack_4, axis=0), np.std(eval_stack_4, axis=0)

            xs.append(layer)
            avg_eval_ls_1.append(avg_eval_1)
            std_eval_ls_1.append(std_eval_1)
            avg_eval_ls_2.append(avg_eval_2)
            std_eval_ls_2.append(std_eval_2)
            avg_eval_ls_3.append(avg_eval_3)
            std_eval_ls_3.append(std_eval_3)
            avg_eval_ls_4.append(avg_eval_4)
            std_eval_ls_4.append(std_eval_4)
        
        avg_eval_ls_1, std_eval_ls_1 = np.array(avg_eval_ls_1), np.array(std_eval_ls_1)
        avg_eval_ls_2, std_eval_ls_2 = np.array(avg_eval_ls_2), np.array(std_eval_ls_2)
        avg_eval_ls_3, std_eval_ls_3 = np.array(avg_eval_ls_3), np.array(std_eval_ls_3)
        avg_eval_ls_4, std_eval_ls_4 = np.array(avg_eval_ls_4), np.array(std_eval_ls_4)

        print(avg_eval_ls_1)
        ax.errorbar(xs, avg_eval_ls_1, yerr=std_eval_ls_1, color=colors[prior], fmt='^', linestyle=':', capsize=8, alpha=0.4, markerfacecolor='white', label='Epoch = 5', markeredgewidth=3, markersize=12, linewidth=3)
        ax.errorbar(xs, avg_eval_ls_2, yerr=std_eval_ls_2, color=colors[prior], fmt='v', linestyle='-.', capsize=8, alpha=0.6, markerfacecolor='white', label='Epoch = 50', markeredgewidth=3, markersize=12, linewidth=3)
        ax.errorbar(xs, avg_eval_ls_3, yerr=std_eval_ls_3, color=colors[prior], fmt='s', linestyle='--', capsize=8, alpha=0.8, markerfacecolor='white', label='Epoch = 500', markeredgewidth=3, markersize=12, linewidth=3)
        ax.errorbar(xs, avg_eval_ls_4, yerr=std_eval_ls_4, color=colors[prior], fmt='o', linestyle='-', capsize=8, alpha=1.0, markerfacecolor='white', label='Epoch = 5000', markeredgewidth=3, markersize=12, linewidth=3)

         
    ax.set_yscale('log')
    ax.set_xscale('log')
    #ax.set_ylim(bottom=1e-2, top=1)
    ax.legend()
    putils.set_axes_tick1([ax], xlabel='Layers', ylabel=f'{plot_type} Loss', legend=False, w=1, tick_minor=True, alpha=0.8, top_right_spine=True, grid=True)
    plt.tight_layout()
    for ftype in ['png', 'pdf', 'svg']:
        plt.savefig(f'{save_path}.{ftype}', bbox_inches='tight')
    plt.close()