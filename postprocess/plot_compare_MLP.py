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

    parser.add_argument('--prior', type=int, default=1)
    parser.add_argument('--experts', type=int, default=1)
    parser.add_argument('--modes', type=int, default=1)
    parser.add_argument('--layers', type=int, default=10)
    parser.add_argument('--qubits', type=int, default=4)
    parser.add_argument('--epochs', type=int, default=2000)
    parser.add_argument('--shots', type=int, default=-1)
    parser.add_argument('--xmax', type=int, default=2000)
    parser.add_argument('--plot', type=str, default='Test', help='which loss to plot: train or val')

    args = parser.parse_args()
    folder, base, experts = args.folder, args.base, args.experts
    prior, modes, layers, qubits, shots, n_epoch = args.prior, args.modes, args.layers, args.qubits, args.shots, args.epochs
    plot_type = args.plot

    base = base.replace('lays_10_', f'lays_{layers}_').replace('qubits_4_', f'qubits_{qubits}_').replace('epoch_2000_', f'epoch_{n_epoch}_').replace('shots_-1', f'shots_{shots}')
    base = base.replace('prior_0_', f'prior_{prior}_').replace('modes_1_', f'modes_{modes}_').replace('experts_1_', f'experts_{experts}_')
    folder = folder.replace('qubits_4_', f'qubits_{qubits}_').replace('prior_0_', f'prior_{prior}_').replace('modes_1_', f'modes_{modes}_').replace('experts_1_', f'experts_{experts}_')
    

    colors = [ putils.BLUE_2, putils.ORANGE_2, putils.GREEN_2, putils.PURPLE_m]
    styls = ['-', '--','-.',':']
    #styls = ['-', '-','-','-']
    

    fig_dir = os.path.join(args.parents, 'figs')
    os.makedirs(fig_dir, exist_ok=True)
    save_path = os.path.join(fig_dir, f'multi_MLP_{base}')
    putils.setPlot(fontsize=28, labelsize=28)
    fig, axs = plt.subplots(1, 4, figsize=(24,7), squeeze=False, sharey=True)
    axs = axs.ravel()
    axs[0].set_title('(a) Hidden Layers', fontsize=28)
    axs[1].set_title('(b) Hidden Dim.', fontsize=28)
    axs[2].set_title('(c) Latent Dim.', fontsize=28)
    axs[3].set_title('(d) Activation', fontsize=28)

    for i, hid_lays in enumerate([2, 4, 8, 16]):
        for j, hid_dims in enumerate([8, 16, 32, 64]):
            for k, latent_dim in enumerate([1, 2, 4, 8]):
                if (hid_lays !=2 and hid_dims != 32) or (hid_dims !=32 and latent_dim !=4) or (latent_dim !=4 and hid_lays !=2):
                    continue
                for h, activation in enumerate(['tanh', 'relu', 'gelu', 'linear']):
                    if activation != 'tanh' and (hid_lays !=2 or hid_dims !=32 or latent_dim !=4):
                        continue
                    epochs = []
                    train_stack, eval_stack = [], []
                    base_tmp = base.replace(f'dlatent_4_hid_32_2_', f'dlatent_{latent_dim}_hid_{hid_dims}_{hid_lays}_')
                    if activation != 'tanh':
                        base_tmp = base_tmp.replace('wass_dlatent', f'wass_{activation}_dlatent')
                    for rseed in range(10):
                        log_file = os.path.join(args.parents, folder, 'res', f'{base_tmp}_seed_{rseed}.csv')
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
                    if hid_lays ==2 and hid_dims == 32 and activation == 'tanh':
                        axs[2].plot(epochs, avg_eval, alpha=0.9, label=f'$d={latent_dim}$', color=colors[k], lw=2, linestyle=styls[k])
                        #axs[2].fill_between(epochs, avg_eval - std_eval, avg_eval + std_eval, alpha=0.2, color=colors[k])
                    if hid_dims ==32 and latent_dim ==4 and activation == 'tanh':
                        axs[0].plot(epochs, avg_eval, alpha=0.9, label=f'$h={hid_lays}$', color=colors[i], lw=2, linestyle=styls[i])
                        #axs[0].fill_between(epochs, avg_eval - std_eval, avg_eval + std_eval, alpha=0.2, color=colors[i])
                    if latent_dim ==4 and hid_lays ==2 and activation == 'tanh':
                        axs[1].plot(epochs, avg_eval, alpha=0.9, label=f'$D={hid_dims}$', color=colors[j], lw=2, linestyle=styls[j])
                        #axs[1].fill_between(epochs, avg_eval - std_eval, avg_eval + std_eval, alpha=0.2, color=colors[j])
                    if hid_lays ==2 and hid_dims ==32 and latent_dim ==4:
                        axs[3].plot(epochs, avg_eval, alpha=0.9, label=f'{activation}', color=colors[h], lw=2, linestyle=styls[h])
                        #axs[3].fill_between(epochs, avg_eval - std_eval, avg_eval + std_eval, alpha=0.2, color=colors[h])
    for ax in axs:
        ax.set_yscale('log')
        ax.set_ylim(bottom=1e-3, top=1e0)
        ax.set_xlim([-10, args.xmax])
    
    putils.set_axes_tick1(axs, xlabel='Epochs', ylabel=f'{plot_type} Loss', legend=True, w=3, tick_minor=True, alpha=0.8, top_right_spine=True, grid=True)
    plt.tight_layout()
    for ftype in ['png', 'pdf', 'svg']:
        plt.savefig(f'{save_path}.{ftype}', bbox_inches='tight')
    plt.close()