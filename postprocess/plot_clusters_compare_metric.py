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
    val_losses = [log[2] for log in loss_logs]
    return epochs, train_losses, val_losses

if __name__ == "__main__":
    # Check for command line arguments
    parser = argparse.ArgumentParser()

    parser.add_argument('--parents', type=str, default='../results_ICML_rebut/20260331_multi_cluster')
    parser.add_argument('--folder', type=str, default='fixed_multi_cluster_qubits_4_dat_2048_npj_2_prior_1_train_0_modes_4_experts_1')
    parser.add_argument('--base', type=str, default='loss_fixed_multi_cluster_qubits_4_2_lays_10_wass_dlatent_4_hid_32_2_dat_2048_prior_1_train_0_modes_4_experts_1_epoch_2000_128_METRIC_shots_-1')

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

    colors = [ putils.BLUE_2, putils.ORANGE_2, putils.GREEN_2, putils.PURPLE_m]
    styls = ['-', '--', ':','-.']
    fig_dir = os.path.join(args.parents, 'figs')
    os.makedirs(fig_dir, exist_ok=True)
    save_path = os.path.join(fig_dir, f'compare_metric_{base}')
    putils.setPlot(fontsize=28, labelsize=28)
    fig, axs = plt.subplots(1, 2, figsize=(13,7), squeeze=False, sharey=True)
    axs = axs.ravel()
    
    nqubit_ls = [4, 8]

    parents = args.parents

    for i in range(2):
        ax = axs[i]
        nqubits = nqubit_ls[i]
        ax.set_title(f'$n = {nqubits}$', fontsize=32)   
        base_2 = base.replace('qubits_4_', f'qubits_{nqubits}_')
        folder_2 = folder.replace('qubits_4_', f'qubits_{nqubits}_')
        cl_index = 0

        for metric in ['fidelity', 'superfidelity']:     
                color = colors[cl_index]
                style = styls[cl_index]
                epochs = []
                train_stack, eval_stack = [], []
                base_tmp = base_2.replace(f'_METRIC_', f'_{metric}_')
                folder_tmp = folder_2

                for rseed in range(10):
                    log_file = os.path.join(parents, folder_tmp, 'res', f'{base_tmp}_seed_{rseed}.csv')
                    if os.path.exists(log_file):
                        epochs, train_losses, eval_losses = load_loss_file(log_file, n_epoch)
                        nidx = -1
                        train_losses = train_losses[:nidx]
                        eval_losses = eval_losses[:nidx]
                        epochs = epochs[:nidx]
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

                ax.plot(epochs, avg_eval, alpha=0.9, label=f'Train w. {metric}', color=color, lw=2, linestyle=style)
                ax.fill_between(epochs, avg_eval - std_eval, avg_eval + std_eval, alpha=0.2, color=color)
                cl_index += 1
    
    for ax in axs:
        ax.set_yscale('log')
        ax.set_ylim(bottom=1e-3, top=1.1)
        ax.set_xlim([-10, args.xmax])
    putils.set_axes_tick1(axs, xlabel='Epochs', ylabel=f'{plot_type} Loss', legend=True, w=3, tick_minor=True, alpha=0.8, top_right_spine=True, grid=True)
    # disable legend
    axs[1].legend().set_visible(False)

    plt.tight_layout()
    for ftype in ['png', 'pdf', 'svg']:
        plt.savefig(f'{save_path}.{ftype}', bbox_inches='tight')
    plt.close()