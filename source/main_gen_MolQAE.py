import os
import random
import argparse
import pickle
import numpy as np
import torch
import torch.nn.functional as F

from model.qvae_mole import MolQAE_TC
from mol_utils.qm9_utils import reconstruct_func, load_qm9_data, update_reconstruct_func
from mol_utils.eval_validity import calculate_metric
from mol_utils.mol_data import QDrugDataset   # adjust path if needed
from utils.loginit import get_module_logger
from utils.distance_jax import wass_distance_ott

import jax
from jax import numpy as jnp

torch_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(torch_device)

qm9_smiles = [line.strip() for line in open('../datasets/mol/qm9_smiles_list.txt', 'r')]
qm9_smiles = list(set(qm9_smiles))


def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def fidelity_loss_batch(x, y, normalize=True):
    x = x.to(dtype=torch.float32)
    y = y.to(dtype=torch.float32)

    if normalize:
        x = F.normalize(x, p=2, dim=-1)
        y = F.normalize(y, p=2, dim=-1)

    overlaps = torch.sum(x * y, dim=-1)
    loss = 1.0 - overlaps.pow(2)
    return loss.mean()


def build_target_bond_dist(args, logger):
    """
    Build or load target bond length distribution from QDrugDataset
    using the same filtering conditions as the experiment.
    """
    bond_dist_dir = args.data_file_path
    os.makedirs(bond_dist_dir, exist_ok=True)

    bond_dist_file = os.path.join(
        bond_dist_dir,
        f"target_bond_lengths_{args.dataset}_atoms_{args.n_atoms}_rings_{args.n_rings}.pkl"
    )

    if os.path.exists(bond_dist_file):
        logger.info(f"Loading target bond distribution from {bond_dist_file}")
        with open(bond_dist_file, "rb") as f:
            target_bond_dist = pickle.load(f)
        return target_bond_dist

    logger.info("Building target bond distribution from QDrugDataset")

    qdrug_dataset = QDrugDataset(
        dat_name=args.dataset,
        n_qubits=args.n_qubits,
        load_from_cache=True,
        file_path=args.data_file_path,
        n_atoms=-1,   # load broadly, then filter below
    )

    target_bond_dist = qdrug_dataset.extract_bond_length_distribution(
        target_num_rings=args.n_rings,
        target_n_atoms=args.n_atoms,
    )

    with open(bond_dist_file, "wb") as f:
        pickle.dump(target_bond_dist, f)

    logger.info(f"Saved target bond distribution to {bond_dist_file}")
    for k, v in sorted(target_bond_dist.items()):
        logger.info(f"Target bond {k}: count={len(v)}")

    return target_bond_dist


@torch.no_grad()
def generate(model, n_qubits, n_latent_qubits, n_samples):
    model.eval()
    latent_dim = 2 ** (n_qubits - n_latent_qubits)

    predict_rhos = []
    for _ in range(n_samples):
        z_sample = np.abs(np.random.randn(1, latent_dim)).astype(np.float32)
        z_sample = torch.from_numpy(z_sample).to(torch_device)
        z_sample = z_sample / torch.linalg.norm(z_sample, dim=-1, keepdim=True).clamp_min(1e-12)

        x_decoded = model.generate(z_sample)
        predict_rhos.append(x_decoded.cpu().numpy())

    predict_rhos = jnp.array(predict_rhos).reshape(n_samples, -1)
    return predict_rhos

@torch.no_grad()
def gen_eval_downstream(logger, model, n_qubits, n_latent_qubits, n_samples, max_atoms, threshold, target_bond_dist=None, n_atoms=None, encoded_scaled=True, print_smiles=False):
    model.eval()

    atom_type, positions = [], []
    latent_dim = 2 ** (n_qubits - n_latent_qubits)

    predict_rhos = []
    for _ in range(n_samples):
        z_sample = np.abs(np.random.randn(1, latent_dim)).astype(np.float32)
        z_sample = torch.from_numpy(z_sample).to(torch_device)
        z_sample = z_sample / torch.linalg.norm(z_sample, dim=-1, keepdim=True).clamp_min(1e-12)

        x_decoded = model.generate(z_sample)
        predict_rhos.append(x_decoded.cpu().numpy())

        #atom_type_one, position_one = update_reconstruct_func(x_decoded[0], max_atoms, threshold, known_n_atoms=n_atoms, encoded_scaled=True)
        atom_type_one, position_one = reconstruct_func(x_decoded[0], max_atoms, threshold)
        
        if atom_type_one is not None:
            atom_type.append(atom_type_one)
            positions.append(position_one)

    drug_dict = {"number": atom_type, "position": positions}

    valid_ratio, unique_ratio, novel_ratio, uniq_valid, novel_valid, avg_n_atoms, avg_n_rings, bond_mmds, _, _ = calculate_metric(
        logger,
        qm9_smiles,
        drug_dict,
        target_bond_dist=target_bond_dist,
        print_smiles=print_smiles
    )

    logger.info(f"Thres={threshold}, known_atoms = {n_atoms}, encoded_scaled = {encoded_scaled} | Validity: {valid_ratio*100 :.2f} %, Unique x Valid: {uniq_valid*100 :.2f} %, Novelty x Valid: {novel_valid*100 :.2f} %, #Atoms: {avg_n_atoms :.2f}, #Rings: {avg_n_rings :.2f}, Unique: {unique_ratio*100 :.2f} %, Novelty: {novel_ratio*100 :.2f} %")
    
    for key, value in bond_mmds.items():
        logger.info(f"Bond MMD {key}: {value}")
    predict_rhos = jnp.array(predict_rhos).reshape(n_samples, -1)
    return predict_rhos

def prepare_data(args):
    target_rhos = load_qm9_data(dat_name=args.dataset, n_qubits=args.n_qubits, n_rings=args.n_rings, n_atoms=args.n_atoms,
        n_dat=args.n_samples, file_path=args.data_file_path)

    if isinstance(target_rhos, np.ndarray):
        target_rhos = torch.from_numpy(target_rhos)

    target_rhos = target_rhos.to(torch.float32)

    if args.dataset == "qm9" and args.n_atoms == 7 and args.n_rings == 2:
        train_rhos = target_rhos[:200]
        test_rhos = target_rhos
    elif args.dataset == "qm9" and args.n_atoms == 8 and args.n_rings == 2:
        train_rhos = target_rhos[:2000]
        test_rhos = target_rhos
    else:
        n_train = max(1, int(0.8 * len(target_rhos)))
        train_rhos = target_rhos[:n_train]
        test_rhos = target_rhos[n_train:]

    return train_rhos, test_rhos


def build_optimizer(args, model):
    if args.optim == "adam":
        return torch.optim.Adam( model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    elif args.optim == "sgd":
        return torch.optim.SGD(model.parameters(), lr=args.lr, weight_decay=args.weight_decay, momentum=0.9)
    else:
        raise ValueError(f"Unsupported optimizer: {args.optim}")


def main(args):
    dat_name = args.dataset
    n_qubits = args.n_qubits
    n_latent_qubits = args.n_latent_qubits
    
    n_atoms = args.n_atoms
    n_rings = args.n_rings
    n_samples = args.n_samples

    if dat_name == "qm9":
        args.atom_weight = [0.3, 0.8, 0.5, 1.2]

    setup_seed(args.seed)

    save_dir = args.save_dir
    log_dir = os.path.join(save_dir, "log")
    res_dir = os.path.join(save_dir, "res")
    os.makedirs(save_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)
    os.makedirs(res_dir, exist_ok=True)


    train_rhos, test_rhos = prepare_data(args)
    test_rhos = jnp.array(test_rhos.cpu())

    n_train, n_test = train_rhos.shape[0], test_rhos.shape[0]
    basename = (
        f"{dat_name}_atoms_{n_atoms}_rings_{n_rings}_dat_{n_train}_test_{n_test}"
        f"_gen_{n_samples}_q_{n_qubits}_bl_{args.n_blocks}"
        f"_kap_{args.kappa}_lr_{args.lr}_thres_{args.threshold}_max_{args.max_atoms}_seed_{args.seed}"
    )
    log_filename = os.path.join(log_dir, f"{basename}.log")
    logger = get_module_logger(__name__, log_filename, level="info")

    logger.info(log_filename)
    logger.info(args)

    # Build/load target bond distribution once
    target_bond_dist = build_target_bond_dist(args, logger)

    train_dl = torch.utils.data.DataLoader(
        train_rhos, batch_size=args.batch_size,
        shuffle=True, drop_last=False,
    )

    model = MolQAE_TC(
        n_qubits=n_qubits, n_blocks=args.n_blocks,
        n_latent_qubits=n_latent_qubits, use_sigmoid=args.use_sigmoid, kappa=args.kappa, 
        use_MLP=args.use_MLP, input_dim=args.input_dim,
    ).to(torch_device)

    optimizer = build_optimizer(args, model)

    losses = []
    epochs = args.num_epochs

    param_file = os.path.join(res_dir, f"{basename}_model_{epochs}.pth")
    if os.path.exists(param_file):
        logger.info(f"Loading model parameters from {param_file}")
        model.load_state_dict(torch.load(param_file, map_location=torch_device))
    else:
        for epoch in range(epochs):
            model.train()
            running_loss = 0.0
            batches = 0

            for batch_states in train_dl:
                x = batch_states.to(torch_device, dtype=torch.float32)

                _, reconstruct = model(x)
                reconstruct = reconstruct.to(dtype=torch.float32)

                if x.shape != reconstruct.shape:
                    raise ValueError(
                        f"Shape mismatch: x.shape={x.shape}, reconstruct.shape={reconstruct.shape}"
                    )

                loss = fidelity_loss_batch(x, reconstruct)

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                running_loss += loss.item()
                batches += 1

            epoch_loss = running_loss / max(batches, 1)
            losses.append(epoch_loss)

            logger.info(f"Epoch {epoch+1}, Train Loss: {epoch_loss}")

            if (epoch + 1) % 50 == 0 or epoch == epochs - 1 or epoch == 0:
                save_file = os.path.join(res_dir, f"{basename}_model_{epoch+1}.pth")
                torch.save(model.state_dict(), save_file)

            predict_rhos = generate(model, n_qubits, n_latent_qubits, n_samples)
            # Compute the Wasserstein distance between the generated samples and the target distribution
            wass_dist = wass_distance_ott(predict_rhos, test_rhos)
            logger.info(f'Epoch {epoch+1}, Train Loss: {epoch_loss}, Test Loss: {wass_dist}')

    gen_eval_downstream(logger, model, n_qubits, n_latent_qubits, n_samples, args.max_atoms, args.threshold, target_bond_dist, n_atoms=None, print_smiles=True)
    logger.info("Training finished.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Qdrug')
    parser.add_argument('--save_dir', type=str, default='../results/202603_qvae_mol', help='save dir')
    parser.add_argument("--dataset", type=str, default='qm9', help='dataset')
    parser.add_argument("--data_file_path", type=str, default='../datasets/mol/')
    parser.add_argument('--seed', type=int, default=0, help='random seed')

    # network options
    parser.add_argument("--n_qubits", type=int, default=7, help='number of qubits in the QAE')
    parser.add_argument("--n_latent_qubits", type=int, default=2, help='number of latent qubits')
    parser.add_argument("--n_blocks", type=int, default=10, help='no of blocks in the QAE')
    parser.add_argument("--use_MLP", type=int, default=0, help='use MLP')
    parser.add_argument("--input_dim", type=int, default=73, help='input dim') # qm9 : 9 * (3+4+1), zinc : x * (3+9+1)
    parser.add_argument("--use_sigmoid", type=int, default=0, help='use sigmoid')
    parser.add_argument("--kappa", type=float, default=20, help='kappa value')
    parser.add_argument("--hidden_dim", type=int, default=512, help='hidden dimension')

    # training options
    parser.add_argument("--num_epochs", type=int, default=100, help='number of epochs to run')
    parser.add_argument("--lr", type=float, default=0.01, help='initial learning rate')
    parser.add_argument("--batch_size", type=int, default=100, help='batch size')
    
    parser.add_argument("--optim", type=str, default='adam', help='optimizer to use')
    parser.add_argument("--weight_decay", type=float, default=0.0001, help='weight decay')
    parser.add_argument("--focal_gamma", type=float, default=2, help='focal gamma')

    # data options
    parser.add_argument("--atom_weight", type=list, default=[], help='atom weight')
    parser.add_argument("--postprecess", type=int, default=0, help='postprocess')
    parser.add_argument("--threshold", type=float, default=0.2, help='threshold for reconstruct_func')
    parser.add_argument("--max_atoms", type=int, default=12, help='max_atoms')
    parser.add_argument("--num_condition", type=int, default=0)
    parser.add_argument("--property_index", type=int, default=0)

    parser.add_argument("--n_rings", type=int, default=2, help='Number of rings to consider for ring condition')
    parser.add_argument("--n_atoms", type=int, default=8, help='Number of atoms in molecule')
    parser.add_argument("--n_samples", type=int, default=100, help='Number of samples to generate for evaluation')
    args = parser.parse_args()

    main(args)