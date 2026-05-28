# Implementation for "QVAE-MOLE: The Quantum VAE with Spherical Latent Variable Learning for 3-D Molecule Generation" (NeurIPS2024)
# Adapted from https://github.com/wuhuaijin/QVAE/tree/main

# @inproceedings{wu2024qvae,
#  title={QVAE-Mole: The Quantum VAE with Spherical Latent Variable Learning for 3-D Molecule Generation},
#  author={Wu, Huaijin and Ye, Xinyu and Yan, Junchi},
#  booktitle={The Thirty-eighth Annual Conference on Neural Information Processing Systems},
#  year={2024}
# }

import numpy as np
from pyscf import gto, dft
# from pyscf.prop.polarizability.rhf import dipole
from rdkit import Chem
from scipy.constants import physical_constants
EH2EV = physical_constants['Hartree energy in eV'][0]
import pickle
from rdkit.Contrib.SA_Score import sascorer
from rdkit.Chem.QED import qed
from rdkit.Chem import AllChem, Crippen
from .eval_validity import *
# from eval_validity import *

def geom2gap(geom):
    mol = gto.Mole()
    mol.atom = geom
    mol.basis = '6-31G(2df,p)' #QM9
    mol.nelectron += mol.nelectron % 2 # Make it full shell? Otherwise the density matrix will be 3D
    mol.build(0, 0)

    mf = dft.RKS(mol)
    mf.xc = 'b3lyp'
    mf.kernel()

    nocc = mol.nelectron // 2
    homo = mf.mo_energy[nocc - 1] * EH2EV
    lumo = mf.mo_energy[nocc] * EH2EV
    gap = lumo - homo
    return gap


def compute_homo_lumo_gap(mol_dict, valid_list):
    ptb = Chem.GetPeriodicTable()
    gap_list = []

    id = 0
    for n_atoms in mol_dict:
        numbers, positions = mol_dict[n_atoms]['_atomic_numbers'], mol_dict[n_atoms]['_positions']
        for pos, num in zip(positions, numbers):
            if not valid_list[id]:
                id += 1
                continue

            geom = [[ptb.GetElementSymbol(int(z)), pos[i]] for i, z in enumerate(num)]
            gap = geom2gap(geom)
            gap_list.append(gap)
            id += 1
    
    mean, median = np.mean(gap_list), np.median(gap_list)
    best = np.min(gap_list)
    good_per = np.sum(np.array(gap_list) <= 4.5) / len(gap_list)

    return {'mean': mean, 'median': median, 'best': best, 'good_per': good_per}, gap_list
