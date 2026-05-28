from asyncio.log import logger
import os
import pickle
from collections import defaultdict
from typing import Dict, List, Tuple, Union, Optional

import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors, rdMolDescriptors
from torch.utils.data import Dataset


def check_state_norms(real_states: np.ndarray, tolerance: float = 1e-10) -> tuple:
    n_molecules = real_states.shape[0]
    norms = np.zeros(n_molecules)
    is_valid = []
    normalized_states = np.zeros_like(real_states)

    for i in range(n_molecules):
        try:
            vector = real_states[i]
            norm = np.linalg.norm(vector)
            norms[i] = norm
            is_valid.append(abs(norm - 1.0) < tolerance)
        except Exception as e:
            logger.warning(f"Error processing molecule {i}: {str(e)}")
            is_valid.append(False)
            normalized_states[i] = np.zeros_like(vector)

    return is_valid, norms, normalized_states


class QDrugDataset(Dataset):
    CACHE_VERSION = "v2_bonds"

    def __init__(
        self,
        dat_name,
        n_qubits,
        load_from_cache: bool = False,
        file_path: str = "./data/mol/",
        n_atoms: int = -1,
    ):
        self.dat_name = dat_name
        self.n_qubits = n_qubits
        self.file_path = file_path
        os.makedirs(file_path, exist_ok=True)

        self.atom_dict = {
            "C": 0, "N": 1, "O": 2, "F": 3,
            "S": 4, "Cl": 5, "Br": 6, "I": 7, "P": 8
        }
        self.atomic_num_to_type = {6: 0, 7: 1, 8: 2, 9: 3}
        self.atom_types = 4 if dat_name == "qm9" else None
        self.n_atoms = n_atoms

        self.raw_data = self._load_data(load_from_cache)

        if not self.raw_data:
            raise ValueError("No valid molecular data found. Check the SDF file or processing logic.")

        self.dataset, self.info, self.diff_minmax, self.min_val = self._process_data()

    def _cache_file(self) -> str:
        return os.path.join(
            self.file_path,
            f"raw_information_atoms_{self.n_atoms}_{self.CACHE_VERSION}.pkl"
        )

    def _load_data(self, load_from_cache: bool) -> List[Dict[str, Union[np.ndarray, str, list]]]:
        cache_file = self._cache_file()

        if load_from_cache and os.path.exists(cache_file):
            with open(cache_file, "rb") as f:
                return pickle.load(f)

        if self.dat_name != "qm9":
            raise ValueError(f"Unsupported dataset: {self.dat_name}")

        molecular_information = []
        sdf_path = os.path.join(self.file_path, "gdb9.sdf")
        mols = Chem.SDMolSupplier(sdf_path, removeHs=True, sanitize=True)

        for i, mol in enumerate(mols):
            if mol is None:
                continue

            try:
                n_atoms = mol.GetNumAtoms()
                if n_atoms > 9:
                    continue
                if self.n_atoms > 0 and n_atoms != self.n_atoms:
                    continue

                conf = mol.GetConformer()
                pos = np.array(
                    [
                        [conf.GetAtomPosition(j).x, conf.GetAtomPosition(j).y, conf.GetAtomPosition(j).z]
                        for j in range(n_atoms)
                    ],
                    dtype=np.float64,
                )

                pos = self._determine_position(pos)

                if np.isnan(pos).any():
                    continue

                atomic_nums = np.array([atom.GetAtomicNum() for atom in mol.GetAtoms()], dtype=np.int64)

                if any(z not in self.atomic_num_to_type for z in atomic_nums):
                    continue

                atom_type = np.array(
                    [self.atomic_num_to_type[z] for z in atomic_nums],
                    dtype=np.int64
                ).reshape(-1, 1)

                bond_index = []
                bond_type = []

                for bond in mol.GetBonds():
                    a = bond.GetBeginAtomIdx()
                    b = bond.GetEndAtomIdx()
                    bo = bond.GetBondTypeAsDouble()

                    if bo not in (1.0, 2.0, 3.0):
                        continue

                    bond_index.append((a, b))
                    bond_type.append(int(bo))

                molecular_information.append(
                    {
                        "position": pos,
                        "atom_type": atom_type,
                        "atomic_num": atomic_nums,
                        "bond_index": bond_index,
                        "bond_type": bond_type,
                        "smi": Chem.MolToSmiles(mol),
                    }
                )

            except Exception as e:
                print(f"Error processing molecule {i}: {str(e)}")
                continue

        with open(cache_file, "wb") as f:
            pickle.dump(molecular_information, f)

        return molecular_information

    def _determine_position(self, points: np.ndarray) -> np.ndarray:
        centroid = np.mean(points, axis=0)
        translated_points = points - centroid

        first_point = translated_points[0]
        x, y, z = first_point

        norm_xz = np.sqrt(x ** 2 + z ** 2)
        sin_angle_1 = -x / norm_xz if norm_xz != 0 else 0
        cos_angle_1 = z / norm_xz if norm_xz != 0 else 1

        norm_xyz = np.sqrt(x ** 2 + y ** 2 + z ** 2)
        sin_angle_2 = y / norm_xyz if norm_xyz != 0 else 0
        cos_angle_2 = np.sqrt(x ** 2 + z ** 2) / norm_xyz if norm_xyz != 0 else 1

        rotation_matrix = np.array(
            [
                [cos_angle_1, 0, sin_angle_1],
                [sin_angle_2 * sin_angle_1, cos_angle_2, -sin_angle_2 * cos_angle_1],
                [-cos_angle_2 * sin_angle_1, sin_angle_2, cos_angle_2 * cos_angle_1],
            ]
        )

        return np.dot(rotation_matrix, translated_points.T).T

    def _process_data(self) -> Tuple[np.ndarray, List[Dict[str, Union[np.ndarray, str]]], float, np.ndarray]:
        positions = []
        valid_raw_data = []

        for item in self.raw_data:
            if np.isnan(item["position"]).any():
                print(f"NaN in position data for molecule, skipping: {item['smi']}")
                continue
            positions.append(item["position"])
            valid_raw_data.append(item)

        self.raw_data = valid_raw_data

        positions = np.concatenate(positions, axis=0)
        min_val = np.min(positions, axis=0)
        max_val = np.max(positions, axis=0)
        diff_minmax = np.max(max_val - min_val)

        dataset = np.zeros((len(self.raw_data), 2 ** self.n_qubits + 1), dtype=np.float32)
        info = []

        for i, item in enumerate(self.raw_data):
            position = (item["position"] - min_val) / diff_minmax
            atom_type = np.eye(self.atom_types, dtype=np.float32)[item["atom_type"].astype(int)].squeeze(1)

            aux_vec = np.array(
                [np.sqrt(max(0.0, 3 - np.sum(position[j] ** 2))) for j in range(len(position))],
                dtype=np.float32,
            )

            tmp = np.concatenate((position, atom_type), axis=1).astype(np.float32).flatten()

            if len(tmp) + len(position) > 2 ** self.n_qubits:
                raise ValueError(
                    f"Encoded feature length {len(tmp) + len(position)} exceeds 2**n_qubits = {2 ** self.n_qubits}. "
                    f"Increase n_qubits."
                )

            dataset[i, :len(tmp)] = tmp
            dataset[i, len(tmp):len(tmp) + len(position)] = aux_vec
            dataset[i] = dataset[i] / (2 * np.sqrt(len(position)))
            dataset[i, -1] = len(position)

            info.append(
                {
                    "x": dataset[i],
                    "smi": item["smi"],
                    "n_atoms": len(position),
                    "atomic_num": item["atomic_num"],
                    "bond_index": item["bond_index"],
                    "bond_type": item["bond_type"],
                }
            )

        return dataset, info, diff_minmax, min_val

    def _match_properties(
        self,
        item_idx: int,
        target_num_rings: Optional[int] = None,
        target_n_atoms: Optional[int] = None,
        min_mol_weight: Optional[float] = None,
        max_mol_weight: Optional[float] = None,
    ) -> bool:
        item = self.info[item_idx]

        if target_n_atoms is not None and item["n_atoms"] != target_n_atoms:
            return False

        mol = Chem.MolFromSmiles(item["smi"])
        if mol is None:
            return False

        if target_num_rings is not None:
            if rdMolDescriptors.CalcNumRings(mol) != target_num_rings:
                return False

        if min_mol_weight is not None or max_mol_weight is not None:
            mol_weight = Descriptors.MolWt(mol)
            if min_mol_weight is not None and mol_weight < min_mol_weight:
                return False
            if max_mol_weight is not None and mol_weight > max_mol_weight:
                return False

        return True

    def get_filtered_indices(
        self,
        target_num_rings: Optional[int] = None,
        target_n_atoms: Optional[int] = None,
        min_mol_weight: Optional[float] = None,
        max_mol_weight: Optional[float] = None,
    ) -> List[int]:
        filtered_indices = []
        for i in range(len(self.info)):
            if self._match_properties(
                i,
                target_num_rings=target_num_rings,
                target_n_atoms=target_n_atoms,
                min_mol_weight=min_mol_weight,
                max_mol_weight=max_mol_weight,
            ):
                filtered_indices.append(i)
        return filtered_indices

    def extract_bond_length_distribution(
        self,
        bond_type_filter: Optional[int] = None,
        target_num_rings: Optional[int] = None,
        target_n_atoms: Optional[int] = None,
        min_mol_weight: Optional[float] = None,
        max_mol_weight: Optional[float] = None,
        filtered_indices: Optional[List[int]] = None,
    ) -> Dict[Tuple[int, int, int], List[float]]:
        """
        Returns:
            {
                (6, 8, 1): [1.23, 1.25, ...],
                (6, 7, 1): [...],
            }
        """
        bond_dist = defaultdict(list)

        if filtered_indices is None:
            filtered_indices = self.get_filtered_indices(
                target_num_rings=target_num_rings,
                target_n_atoms=target_n_atoms,
                min_mol_weight=min_mol_weight,
                max_mol_weight=max_mol_weight,
            )

        for idx in filtered_indices:
            item = self.raw_data[idx]
            pos = item["position"]
            atomic_num = item["atomic_num"]

            for (a, b), btype in zip(item["bond_index"], item["bond_type"]):
                if bond_type_filter is not None and int(btype) != int(bond_type_filter):
                    continue

                dist = float(np.linalg.norm(pos[a] - pos[b]))
                z1 = int(atomic_num[a])
                z2 = int(atomic_num[b])
                key = (min(z1, z2), max(z1, z2), int(btype))
                bond_dist[key].append(dist)

        return dict(bond_dist)

    def save_bond_length_distribution(
        self,
        save_path: str,
        bond_type_filter: Optional[int] = None,
        target_num_rings: Optional[int] = None,
        target_n_atoms: Optional[int] = None,
        min_mol_weight: Optional[float] = None,
        max_mol_weight: Optional[float] = None,
        filtered_indices: Optional[List[int]] = None,
    ) -> Dict[Tuple[int, int, int], List[float]]:
        bond_dist = self.extract_bond_length_distribution(
            bond_type_filter=bond_type_filter,
            target_num_rings=target_num_rings,
            target_n_atoms=target_n_atoms,
            min_mol_weight=min_mol_weight,
            max_mol_weight=max_mol_weight,
            filtered_indices=filtered_indices,
        )
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        with open(save_path, "wb") as f:
            pickle.dump(bond_dist, f)
        return bond_dist

    def __getitem__(self, index: int) -> Dict[str, Union[np.ndarray, str]]:
        return self.info[index]

    def __len__(self) -> int:
        return len(self.dataset)


def filter_dataset_by_properties(
    dataset: QDrugDataset,
    target_num_rings: int = None,
    target_n_atoms: int = None,
    min_mol_weight: float = None,
    max_mol_weight: float = None,
    save_path: str = None,
    bond_dist_save_path: str = None,
):
    if target_n_atoms is not None and not 1 <= target_n_atoms <= 9:
        target_n_atoms = None
    if target_num_rings is not None and target_num_rings < 0:
        target_num_rings = None

    filtered_indices = dataset.get_filtered_indices(
        target_num_rings=target_num_rings,
        target_n_atoms=target_n_atoms,
        min_mol_weight=min_mol_weight,
        max_mol_weight=max_mol_weight,
    )

    if not filtered_indices:
        raise ValueError(
            f"No molecules found with num_rings={target_num_rings or 'any'}, "
            f"n_atoms={target_n_atoms or 'any'}, "
            f"mol_weight=[{min_mol_weight or '-inf'}, {max_mol_weight or 'inf'}]"
        )

    filtered_dataset = dataset.dataset[filtered_indices]
    filtered_info = [dataset.info[i] for i in filtered_indices]

    norms = np.linalg.norm(filtered_dataset[:, :-1], axis=1)
    print(f"Filtered {len(filtered_indices)} molecules")
    print(
        f"Norm statistics: mean={np.mean(norms):.6f}, std={np.std(norms):.6f}, "
        f"min={np.min(norms):.6f}, max={np.max(norms):.6f}"
    )

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        with open(save_path, "wb") as f:
            pickle.dump(
                {
                    "dataset": filtered_dataset,
                    "info": filtered_info,
                    "diff_minmax": dataset.diff_minmax,
                    "min_val": dataset.min_val,
                },
                f,
            )
        print(f"Saved filtered dataset to {save_path}")

    filtered_bond_dist = dataset.extract_bond_length_distribution(
        filtered_indices=filtered_indices
    )

    if bond_dist_save_path:
        os.makedirs(os.path.dirname(bond_dist_save_path), exist_ok=True)
        with open(bond_dist_save_path, "wb") as f:
            pickle.dump(filtered_bond_dist, f)
        print(f"Saved filtered bond distribution to {bond_dist_save_path}")

    return filtered_dataset, filtered_info, filtered_bond_dist