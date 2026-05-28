# Implementation for "QVAE-MOLE: The Quantum VAE with Spherical Latent Variable Learning for 3-D Molecule Generation" (NeurIPS2024)
# Adapted from https://github.com/wuhuaijin/QVAE/tree/main

# @inproceedings{wu2024qvae,
#  title={QVAE-Mole: The Quantum VAE with Spherical Latent Variable Learning for 3-D Molecule Generation},
#  author={Wu, Huaijin and Ye, Xinyu and Yan, Junchi},
#  booktitle={The Thirty-eighth Annual Conference on Neural Information Processing Systems},
#  year={2024}
# }

import torch
import numpy as np
import pickle
import sys
from .eval_validity import *
import random
import json


def compute_mmd(source, target, batch_size=1000, kernel_mul=2.0, kernel_num=5, fix_sigma=None):
    n_source = int(source.size()[0])
    n_target = int(target.size()[0])
    if n_source == 0 or n_target == 0:
        return float('inf')
    
    n_samples = n_source + n_target
    
    total = torch.cat([source, target], dim=0)
    total0 = total.unsqueeze(0)
    total1 = total.unsqueeze(1)

    if fix_sigma:
        bandwidth = fix_sigma
    else:
        bandwidth, id = 0.0, 0
        while id < n_samples:
            bandwidth += torch.sum((total0-total1[id:id+batch_size])**2)
            id += batch_size
        bandwidth /= n_samples ** 2 - n_samples
    
    bandwidth /= kernel_mul ** (kernel_num // 2)
    bandwidth_list = [bandwidth * (kernel_mul**i) for i in range(kernel_num)]
    
    XX_kernel_val = [0 for _ in range(kernel_num)]
    for i in range(kernel_num):
        XX_kernel_val[i] += torch.sum(torch.exp(-((total0[:,:n_source] - total1[:n_source,:])**2) / bandwidth_list[i]))
    XX = sum(XX_kernel_val) / (n_source * n_source)

    YY_kernel_val = [0 for _ in range(kernel_num)]
    id = n_source
    while id < n_samples:
        for i in range(kernel_num):
            YY_kernel_val[i] += torch.sum(torch.exp(-((total0[:,n_source:] - total1[id:id+batch_size,:])**2) / bandwidth_list[i]))
        id += batch_size
    YY = sum(YY_kernel_val) / (n_target * n_target)

    XY_kernel_val = [0 for _ in range(kernel_num)]
    id = n_source
    while id < n_samples:
        for i in range(kernel_num):
            XY_kernel_val[i] += torch.sum(torch.exp(-((total0[:,id:id+batch_size] - total1[:n_source,:])**2) / bandwidth_list[i]))
        id += batch_size
    XY = sum(XY_kernel_val) / (n_source * n_target)
    
    return XX.item() + YY.item() - 2 * XY.item()


def compute_bonds_mmd(logger, source_bond_dist, target_bond_dist, file_name=None):
    for key, value in target_bond_dist.items():
        random.shuffle(value)
        lens = int(len(value) * 0.1)
        target_bond_dist[key] = value[:lens]
    # print(target_bond_dist)
    # print(source_bond_dist)

    # bond_types = [(1,8,1),(1,7,1),(6,7,1),(6,8,1),(6,6,1),(1,6,1)]
    # bond_types = [(6,7,1),(6,8,1),(6,6,1),(7,7,2),(6,9,1),(7,8,1),(7,7,1),(6,7,3),(6,6,3),(6,7,2),(6,6,2),(6,8,2)]

    # list of bond types to evaluate, e.g. [(6,7,1),(6,8,1),(6,6,1)] (min_atomic_num, max_atomic_num, bond_order)
    bond_types = list(target_bond_dist.keys())  
    bond_mmds = {}
    for bond_type in bond_types:
        if bond_type in source_bond_dist:
            source = torch.tensor(source_bond_dist[bond_type])
            target = torch.tensor(target_bond_dist[bond_type])
            mmd = compute_mmd(source, target)
            logger.info('The MMD of bond {} : {}'.format(bond_type, mmd))
            if file_name is not None:
                f = open(file_name, 'a')
                f.write('The MMD of bond {} : {}\n'.format(bond_type, mmd))
                f.close()
            bond_mmds[bond_type] = mmd
    return bond_mmds