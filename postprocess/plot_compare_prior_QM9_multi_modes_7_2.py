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
    parser.add_argument('--base', type=str, default='loss_qm9_atoms_7_rings_2_qubits_7_0_lays_10_wass_dlatent_4_hid_32_2_dat_488_prior_0_train_0_modes_1_experts_1_epoch_2000_100_superfidelity_shots_-1')

    parser.add_argument('--experts', type=int, default=1)
    parser.add_argument('--layers', type=int, default=10)
    parser.add_argument('--qubits', type=int, default=7)
    parser.add_argument('--reg', type=int, default=0)
    parser.add_argument('--epochs', type=int, default=5000)
    parser.add_argument('--batch_size', type=int, default=128)
    parser.add_argument('--shots', type=int, default=-1)
    parser.add_argument('--xmax', type=int, default=2000)
    parser.add_argument('--plot', type=str, default='Test', help='which loss to plot: train or val')

    args = parser.parse_args()
    folder, base, reg, experts = args.folder, args.base, args.reg, args.experts
    layers, qubits, shots, n_epoch, batch_size = args.layers, args.qubits, args.shots, args.epochs, args.batch_size
    plot_type = args.plot

    base = base.replace('lays_10_', f'lays_{layers}_').replace('qubits_7_', f'qubits_{qubits}_').replace('epoch_2000_', f'epoch_{n_epoch}_').replace('reg_0_', f'reg_{reg}_').replace('shots_-1', f'shots_{shots}')
    base = base.replace('experts_1', f'experts_{experts}').replace('batch_128', f'batch_{batch_size}')
    folder = folder.replace('qubits_7_', f'qubits_{qubits}_').replace('experts_1', f'experts_{experts}')
    
    tmps = [f'prior_0_train_1_modes_1_experts_{experts}', f'prior_1_train_0_modes_1_experts_{experts}', f'prior_2_train_0_modes_1_experts_{experts}', f'prior_1_train_0_modes_4_experts_{experts}', f'prior_2_train_0_modes_4_experts_{experts}']
    labels = ['No latent', 'Gaussian $(M=1)$', 'Uniform $(M=1)$', 'Gaussian $(M=4)$', 'Uniform $(M=4)$']
    colors = ['k', putils.BLUE_2, putils.GREEN_2, putils.ORANGE_2, putils.PURPLE_m]
    style = ['-', ':','-.','--','-']

    fig_dir = os.path.join(args.parents, 'figs')
    os.makedirs(fig_dir, exist_ok=True)
    save_path = os.path.join(fig_dir, f'compare_prior_modes_{base}')
    putils.setPlot(fontsize=28, labelsize=28)
    fig, axs = plt.subplots(1, 1, figsize=(12,8), squeeze=False, sharey=True)
    axs = axs.ravel()
    ax = axs[0]
    
    for i, tmp in enumerate(tmps):
        epochs = []
        train_stack, eval_stack = [], []
        base_tmp = base.replace(f'prior_0_train_0_modes_1_experts_{experts}', tmp)
        folder_tmp = folder.replace(f'prior_0_train_0_modes_1_experts_{experts}', tmp)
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
        ax.plot(epochs, avg_eval, label=f'{labels[i]}', color=colors[i], linewidth=3, linestyle=style[i], alpha=0.9)
        ax.fill_between(epochs, avg_eval - std_eval, avg_eval + std_eval, color=colors[i], alpha=0.2)

    ax.set_yscale('log')
    ax.set_ylim(bottom=5e-2, top=1.1)
    ax.set_xlim([-10, args.xmax])
    ax.legend()
    putils.set_axes_tick1([ax], xlabel='Epochs', ylabel=f'{plot_type} Loss', legend=True, w=1, tick_minor=True, alpha=0.8, top_right_spine=True, grid=True)
    plt.tight_layout()
    for ftype in ['png', 'pdf', 'svg']:
        plt.savefig(f'{save_path}.{ftype}', bbox_inches='tight')
    plt.close()