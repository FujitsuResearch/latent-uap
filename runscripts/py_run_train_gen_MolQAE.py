#!/usr/bin/env python
# -*- coding: utf-8 -*-

import sys
import argparse
import subprocess
import multiprocessing as mp
from dataclasses import dataclass


@dataclass
class JobParams:
    save_dir: str
    dataset: str
    data_file_path: str
    seed: int

    n_qubits: int
    n_latent_qubits: int
    n_blocks: int
    use_MLP: int
    input_dim: int
    use_sigmoid: int
    kappa: float
    hidden_dim: int

    num_epochs: int
    lr: float
    batch_size: int
    optim: str
    weight_decay: float
    focal_gamma: float

    atom_weight: str
    postprecess: int
    threshold: float
    max_atoms: int
    num_condition: int
    property_index: int
    n_rings: int
    n_atoms: int
    n_samples: int


def execute_job(bin_path: str, p: JobParams):
    print(f"Start process with seed={p.seed}")

    cmd = [
        sys.executable, bin_path,
        "--save_dir", str(p.save_dir),
        "--dataset", str(p.dataset),
        "--data_file_path", str(p.data_file_path),
        "--seed", str(p.seed),

        "--n_qubits", str(p.n_qubits),
        "--n_latent_qubits", str(p.n_latent_qubits),
        "--n_blocks", str(p.n_blocks),
        "--use_MLP", str(p.use_MLP),
        "--input_dim", str(p.input_dim),
        "--use_sigmoid", str(p.use_sigmoid),
        "--kappa", str(p.kappa),
        "--hidden_dim", str(p.hidden_dim),

        "--num_epochs", str(p.num_epochs),
        "--lr", str(p.lr),
        "--batch_size", str(p.batch_size),
        "--optim", str(p.optim),
        "--weight_decay", str(p.weight_decay),
        "--focal_gamma", str(p.focal_gamma),

        "--atom_weight", str(p.atom_weight),
        "--postprecess", str(p.postprecess),
        "--threshold", str(p.threshold),
        "--max_atoms", str(p.max_atoms),
        "--num_condition", str(p.num_condition),
        "--property_index", str(p.property_index),
        "--n_rings", str(p.n_rings),
        "--n_atoms", str(p.n_atoms),
        "--n_samples", str(p.n_samples),
    ]

    subprocess.run(cmd, check=True)
    print(f"Finish process with seed={p.seed}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Launcher for MolQAE jobs")
    parser.add_argument("--bin", type=str, default="../source/main_gen_MolQAE.py")

    parser.add_argument("--save_dir", type=str, default="../results/202603_qvae_mol")
    parser.add_argument("--dataset", type=str, default="qm9")
    parser.add_argument("--data_file_path", type=str, default="../datasets/mol/")
    parser.add_argument("--seed", type=str, default="0", help="Comma-separated random seeds")

    parser.add_argument("--n_qubits", type=int, default=7)
    parser.add_argument("--n_latent_qubits", type=int, default=2)
    parser.add_argument("--n_blocks", type=str, default="10", help="Comma-separated n_blocks")
    parser.add_argument("--use_MLP", type=int, default=0, help='use MLP')
    parser.add_argument("--input_dim", type=int, default=73)
    parser.add_argument("--use_sigmoid", type=int, default=0, help='use sigmoid')
    parser.add_argument("--kappa", type=float, default=20.0)
    parser.add_argument("--hidden_dim", type=int, default=512)

    parser.add_argument("--num_epochs", type=int, default=100)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--batch_size", type=int, default=100)
    parser.add_argument("--optim", type=str, default="adam")
    parser.add_argument("--weight_decay", type=float, default=0.0001)
    parser.add_argument("--focal_gamma", type=float, default=2.0)

    parser.add_argument("--atom_weight", type=str, default="")
    parser.add_argument("--postprecess", type=int, default=0)
    parser.add_argument("--threshold", type=float, default=0.2)
    parser.add_argument("--max_atoms", type=int, default=12)
    parser.add_argument("--num_condition", type=int, default=0)
    parser.add_argument("--property_index", type=int, default=0)
    parser.add_argument("--n_rings", type=int, default=2)
    parser.add_argument("--n_atoms", type=int, default=8)
    parser.add_argument("--n_samples", type=int, default=100)

    args = parser.parse_args()

    seeds = [int(x.strip()) for x in args.seed.split(",") if x.strip()]
    n_blocks_list = [int(x.strip()) for x in args.n_blocks.split(",") if x.strip()]

    jobs = []
    for seed in seeds:
        for n_blocks in n_blocks_list:
            jobs.append((
                args.bin,
                JobParams(
                    save_dir=args.save_dir,
                    dataset=args.dataset,
                    data_file_path=args.data_file_path,
                    seed=seed,

                    n_qubits=args.n_qubits,
                    n_latent_qubits=args.n_latent_qubits,
                    n_blocks=n_blocks,
                    use_MLP=args.use_MLP,
                    input_dim=args.input_dim,
                    use_sigmoid=args.use_sigmoid,
                    kappa=args.kappa,
                    hidden_dim=args.hidden_dim,

                    num_epochs=args.num_epochs,
                    lr=args.lr,
                    batch_size=args.batch_size,
                    optim=args.optim,
                    weight_decay=args.weight_decay,
                    focal_gamma=args.focal_gamma,

                    atom_weight=args.atom_weight,
                    postprecess=args.postprecess,
                    threshold=args.threshold,
                    max_atoms=args.max_atoms,
                    num_condition=args.num_condition,
                    property_index=args.property_index,
                    n_rings=args.n_rings,
                    n_atoms=args.n_atoms,
                    n_samples=args.n_samples,
                )
            ))

    n_workers = min(len(jobs), mp.cpu_count())
    print(f"Launching {len(jobs)} jobs with {n_workers} workers")

    with mp.Pool(processes=n_workers) as pool:
        pool.starmap(execute_job, jobs, chunksize=1)