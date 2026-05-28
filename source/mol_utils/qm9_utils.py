# Implementation for "QVAE-MOLE: The Quantum VAE with Spherical Latent Variable Learning for 3-D Molecule Generation" (NeurIPS2024)
# Adapted from https://github.com/wuhuaijin/QVAE/tree/main

# @inproceedings{wu2024qvae,
#  title={QVAE-Mole: The Quantum VAE with Spherical Latent Variable Learning for 3-D Molecule Generation},
#  author={Wu, Huaijin and Ye, Xinyu and Yan, Junchi},
#  booktitle={The Thirty-eighth Annual Conference on Neural Information Processing Systems},
#  year={2024}
# }

import numpy as np
import os
from mol_utils.mol_data import QDrugDataset, filter_dataset_by_properties
from collections import defaultdict

def reconstruct_func(x, max_atoms, threshold):

    for i in range(max_atoms):
        if x[7*i+3:7*i+7].sum() <= threshold:
            break
    num_vertices = i

    if num_vertices == 0 or num_vertices ==1:
        return None, None
    if hasattr(x, "detach"):
        x = x.detach().cpu().numpy()
    min_val = np.array([-3.92718444, -4.54352093, -5.10957203])
    diff_minmax = 10.36
    atomic_type_dict = {0:6, 1:7, 2:8, 3:9, 4:16, 5:17, 6:36, 7:53, 8:5}
    atom_type = np.zeros((num_vertices), dtype=int)
    position = np.zeros((num_vertices, 3))
    
    for i in range(num_vertices):
        atom_type[i] = np.argmax(x[i*7+3:i*7+7])
        atom_type[i] = atomic_type_dict[atom_type[i]]
        position[i] = x[i*7:i*7+3] * 2 * diff_minmax + min_val

    return atom_type, position

def update_reconstruct_func(x, max_atoms, threshold, diff_minmax=10.36, min_val=None,
                     encoded_scaled=True, known_n_atoms=None):
    """
    Reconstruct molecule from encoded QM9 vector.

    Expected per-atom layout in the first 7 * max_atoms entries:
        [x, y, z, onehot_C, onehot_N, onehot_O, onehot_F]

    Forward encoding in QDrugDataset._process_data():
        position_norm = (position - min_val) / diff_minmax
        tmp = concat([position_norm, atom_onehot], axis=1).flatten()
        dataset[i] /= (2 * sqrt(n_atoms))

    So here we undo that global scaling before reconstruction.

    Args:
        x: input vector (torch/jax/numpy), shape [D]
        max_atoms: maximum number of atoms to parse
        threshold: threshold to decide whether an atom slot is occupied
        diff_minmax: same value returned by dataset processing
        min_val: same min_val returned by dataset processing
        encoded_scaled: whether x came from the encoded dataset and should be unscaled

    Returns:
        atom_type: np.ndarray of atomic numbers, shape [num_vertices]
        position: np.ndarray of coordinates, shape [num_vertices, 3]
    """

    if min_val is None:
        min_val = np.array([-3.92718444, -4.54352093, -5.10957203], dtype=np.float32)
    else:
        min_val = np.asarray(min_val, dtype=np.float32)

    if hasattr(x, "detach"):
        x = x.detach().cpu().numpy()
    else:
        x = np.asarray(x)

    x = np.real(x).reshape(-1).astype(np.float32)

    atomic_type_dict = {0: 6, 1: 7, 2: 8, 3: 9}

    if known_n_atoms is not None:
        num_vertices = int(known_n_atoms)
    else:
        num_vertices = max_atoms
        for i in range(max_atoms):
            atom_slice = x[7 * i + 3 : 7 * i + 7]
            if atom_slice.shape[0] < 4 or float(atom_slice.sum()) <= threshold:
                num_vertices = i
                break

    if num_vertices == 0:
        return None, None

    if encoded_scaled:
        x = x * (2.0 * np.sqrt(num_vertices))

    atom_type = np.zeros((num_vertices,), dtype=np.int64)
    position = np.zeros((num_vertices, 3), dtype=np.float32)

    for i in range(num_vertices):
        atom_logits = x[7 * i + 3 : 7 * i + 7]
        atom_idx = int(np.argmax(atom_logits))
        atom_type[i] = atomic_type_dict[atom_idx]

        pos_norm = x[7 * i : 7 * i + 3]
        position[i] = pos_norm * 2 * diff_minmax + min_val

    return atom_type, position

def load_qm9_data(dat_name: str, n_qubits: int, n_rings: int, n_atoms: int, n_dat: int, file_path='../datasets/mol/'):
    full_dataset = QDrugDataset(dat_name, n_qubits, load_from_cache=True, file_path=file_path, n_atoms=n_atoms)
    bond_dist_save_path = os.path.join(file_path, f"target_bond_lengths_{dat_name}_atoms_{n_atoms}_rings_{n_rings}.pkl")

    dataset, _, _ = filter_dataset_by_properties(full_dataset, target_num_rings=n_rings, target_n_atoms=n_atoms, min_mol_weight=None, max_mol_weight=None, bond_dist_save_path=bond_dist_save_path)
    indices = np.random.choice(dataset.shape[0], n_dat, replace=False)
    dataset = dataset[indices]
    pure_states = dataset[:, :-1]  # Exclude the last column which is not part of the quantum state
    return pure_states



def extract_bond_length_distribution(
    dataset: QDrugDataset,
    bond_type_filter: str = None,
    return_numpy: bool = True,
):
    """
    Extract bond lengths from dataset.raw_data.

    Args:
        dataset: QDrugDataset instance
        bond_type_filter: optional bond type filter
            one of {'SINGLE', 'DOUBLE', 'TRIPLE', 'AROMATIC'} or None
        return_numpy: if True, convert lists to np.ndarray

    Returns:
        dict with:
            - 'all': all bond lengths
            - one entry per bond type
            - 'pairs': atom-type pair grouped lengths, e.g. 'C-O'
    """
    idx_to_symbol = {
        0: "C",
        1: "N",
        2: "O",
        3: "F",
        4: "S",
        5: "Cl",
        6: "Br",
        7: "I",
        8: "P",
    }

    out_by_type = defaultdict(list)
    out_by_pair = defaultdict(list)
    all_lengths = []

    for item in dataset.raw_data:
        if "bond_index" not in item or "bond_type" not in item:
            raise ValueError(
                "Bond information not found in dataset.raw_data. "
                "Please modify _load_data to save 'bond_index' and 'bond_type'."
            )

        pos = item["position"]              # [n_atoms, 3]
        atom_type = item["atom_type"].reshape(-1)

        for (a, b), btype in zip(item["bond_index"], item["bond_type"]):
            if bond_type_filter is not None and btype != bond_type_filter:
                continue

            pa = pos[a]
            pb = pos[b]
            dist = np.linalg.norm(pa - pb)

            sym_a = idx_to_symbol[int(atom_type[a])]
            sym_b = idx_to_symbol[int(atom_type[b])]
            pair = "-".join(sorted([sym_a, sym_b]))

            all_lengths.append(dist)
            out_by_type[btype].append(dist)
            out_by_pair[pair].append(dist)

    result = {"all": all_lengths}
    result.update(dict(out_by_type))
    result["pairs"] = dict(out_by_pair)

    if return_numpy:
        result["all"] = np.asarray(result["all"], dtype=np.float64)
        for k in list(out_by_type.keys()):
            result[k] = np.asarray(result[k], dtype=np.float64)
        result["pairs"] = {
            k: np.asarray(v, dtype=np.float64) for k, v in result["pairs"].items()
        }

    return result

def summarize_bond_length_distribution(bond_dist: dict):
    """
    Summarize output of extract_bond_length_distribution().
    """
    summary = {}

    for key, vals in bond_dist.items():
        if key == "pairs":
            continue
        vals = np.asarray(vals)
        if len(vals) == 0:
            summary[key] = {
                "count": 0,
                "mean": None,
                "std": None,
                "min": None,
                "max": None,
            }
        else:
            summary[key] = {
                "count": len(vals),
                "mean": float(np.mean(vals)),
                "std": float(np.std(vals)),
                "min": float(np.min(vals)),
                "max": float(np.max(vals)),
            }

    return summary