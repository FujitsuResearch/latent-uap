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
    parser.add_argument('--base', type=str, default='loss_fixed_multi_cluster_qubits_4_2_lays_5_wass_dlatent_4_hid_32_2_dat_2048_prior_0_train_0_modes_1_experts_1_epoch_1000_128_superfidelity_shots_-1')

    parser.add_argument('--prior', type=int, default=1)
    parser.add_argument('--modes', type=int, default=1)
    parser.add_argument('--layers', type=int, default=10)
    parser.add_argument('--qubits', type=int, default=4)
    parser.add_argument('--reg', type=int, default=0)
    parser.add_argument('--epochs', type=int, default=2000)

    parser.add_argument('--shots', type=int, default=-1)
    parser.add_argument('--xmax', type=int, default=2000)

    args = parser.parse_args()
    folder, base, reg, prior = args.folder, args.base, args.reg, args.prior
    layers, qubits, shots, n_epoch, modes = args.layers, args.qubits, args.shots, args.epochs, args.modes
    base = base.replace('lays_5_', f'lays_{layers}_').replace('qubits_4_', f'qubits_{qubits}_').replace('epoch_1000_', f'epoch_{n_epoch}_').replace('modes_1_', f'modes_{modes}_')
    base = base.replace('prior_0_', f'prior_{prior}_')
    folder = folder.replace('qubits_4_', f'qubits_{qubits}_').replace('modes_1_', f'modes_{modes}_').replace('prior_0_', f'prior_{prior}_')

    tmps = [f'prior_{prior}_train_0_modes_{modes}_experts_1', f'prior_{prior}_train_0_modes_{modes}_experts_4', f'prior_{prior}_train_0_modes_{modes}_experts_8', f'prior_{prior}_train_0_modes_{modes}_experts_16']
    tmps = [f'prior_{prior}_train_0_modes_{modes}_experts_1', f'prior_{prior}_train_0_modes_{modes}_experts_4', f'prior_{prior}_train_0_modes_{modes}_experts_8', f'prior_{prior}_train_0_modes_{modes}_experts_16']
    
    labels = [f'$E=1$', f'$E=4$', f'$E=8$', f'$E=16$']
    colors = [putils.BLUE_2, putils.ORANGE_2, putils.GREEN_2, putils.PURPLE_m]
    style = [':', '-.', '--', '-']

    fig_dir = os.path.join(args.parents, 'figs')
    os.makedirs(fig_dir, exist_ok=True)
    save_path = os.path.join(fig_dir, f'compare_multi_experts_{base}')
    putils.setPlot(fontsize=28, labelsize=28)
    fig, axs = plt.subplots(1, 1, figsize=(12,8), squeeze=False, sharey=True)
    axs = axs.ravel()
    ax = axs[0]
    
    for i, tmp in enumerate(tmps[:2]):
        train_stack, eval_stack = [], []
        base_tmp = base.replace(f'prior_{prior}_train_0_modes_{modes}_experts_1', tmp)
        folder_tmp = folder.replace(f'prior_{prior}_train_0_modes_{modes}_experts_1', tmp)

        for rseed in range(10):
            log_file = os.path.join(args.parents, folder_tmp, 'res', f'{base_tmp}_seed_{rseed}.csv')
            epochs, train_losses, eval_losses = load_loss_file(log_file, n_epoch=n_epoch)
            train_stack.append(train_losses)
            eval_stack.append(eval_losses)
    
        train_stack = np.array(train_stack)
        eval_stack = np.array(eval_stack)
        avg_train = np.mean(train_stack, axis=0)
        std_train = np.std(train_stack, axis=0)
        avg_eval = np.mean(eval_stack, axis=0)
        std_eval = np.std(eval_stack, axis=0)

        ax.plot(epochs, avg_eval, label=f'{labels[i]}', color=colors[i], linewidth=3, linestyle=style[i])
        ax.fill_between(epochs, avg_eval - std_eval, avg_eval + std_eval, color=colors[i], alpha=0.2)

    ax.set_xlabel('Epochs')
    ax.set_ylabel('Test Loss')
    ax.set_yscale('log')
    ax.set_ylim(bottom=1e-3, top=1e0)
    ax.set_xlim([-5, args.xmax])
    ax.legend()
    putils.set_axes_tick1([ax], xlabel='Epochs', ylabel='Test Loss', legend=True, w=1, tick_minor=True, alpha=0.8, top_right_spine=True, grid=True)
    plt.tight_layout()
    for ftype in ['png', 'pdf', 'svg']:
        plt.savefig(f'{save_path}.{ftype}', bbox_inches='tight')
    plt.close()