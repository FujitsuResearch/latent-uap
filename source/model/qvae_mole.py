# Implementation for "QVAE-MOLE: The Quantum VAE with Spherical Latent Variable Learning for 3-D Molecule Generation" (NeurIPS2024)
# Referenced from https://github.com/wuhuaijin/QVAE/tree/main

# @inproceedings{wu2024qvae,
#  title={QVAE-Mole: The Quantum VAE with Spherical Latent Variable Learning for 3-D Molecule Generation},
#  author={Wu, Huaijin and Ye, Xinyu and Yan, Junchi},
#  booktitle={The Thirty-eighth Annual Conference on Neural Information Processing Systems},
#  year={2024}
# }


import math
import numpy as np
from types import SimpleNamespace
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import tensorcircuit as tc

# Recommended for simplest interoperability with Torch pipeline.
# TensorCircuit-NG can wrap other backends too, but this is the least surprising setup.
K = tc.set_backend("pytorch")


class MolQAE_TC(nn.Module):
    """
    TensorCircuit-NG version of MolQAE with:
    - no Python batch loop in the quantum forward path
    - TensorCircuit vmap batching
    - TensorCircuit torch_interface wrapping

    Main training path corresponds to measure=False in the original code.
    """

    def __init__(
        self,
        n_qubits: int = 10,
        n_blocks: int = 1,
        n_latent_qubits: int = 2,
        use_sigmoid: bool = False,
        use_jit: bool = True,
        kappa: float = 1.0,
        use_MLP: bool = False,
        input_dim: int = 1024,

    ):
        super().__init__()
        self.n_qubits = n_qubits
        self.n_blocks = n_blocks
        self.n_latent_qubits = n_latent_qubits
        self.use_sigmoid = use_sigmoid
        self.kappa = float(kappa)

        self.full_dim = 2 ** self.n_qubits
        self.latent_dim = 2 ** (self.n_qubits - self.n_latent_qubits)

        self.use_MLP = bool(use_MLP)
        self.input_dim = int(input_dim)

        # Classical front/back layers
        self.MLP_in = nn.Linear(self.input_dim, self.full_dim)
        self.MLP_out = nn.Linear(self.full_dim, self.input_dim)

        # Quantum trainable parameters
        self.enc_rz1 = nn.Parameter(torch.randn(n_blocks + 1, n_qubits) * 0.01)
        self.enc_ry  = nn.Parameter(torch.randn(n_blocks + 1, n_qubits) * 0.01)
        self.enc_rz2 = nn.Parameter(torch.randn(n_blocks + 1, n_qubits) * 0.01)
        self.enc_crx = nn.Parameter(torch.randn(n_blocks, n_qubits) * 0.01)

        self.dec_rz1 = nn.Parameter(torch.randn(n_blocks + 1, n_qubits) * 0.01)
        self.dec_ry  = nn.Parameter(torch.randn(n_blocks + 1, n_qubits) * 0.01)
        self.dec_rz2 = nn.Parameter(torch.randn(n_blocks + 1, n_qubits) * 0.01)
        self.dec_crx = nn.Parameter(torch.randn(n_blocks, n_qubits) * 0.01)

        # Build batched differentiable quantum functions
        self._build_quantum_functions(use_jit=use_jit)

    def _build_quantum_functions(self, use_jit: bool = True) -> None:
        # 1) Encode input amplitudes -> encoded state
        def encode_qfunc(x_state, enc_rz1, enc_ry, enc_rz2, enc_crx):
            c = tc.Circuit(self.n_qubits, inputs=x_state)
            for k in range(self.n_blocks + 1):
                for i in range(self.n_qubits):
                    c.rz(i, theta=enc_rz1[k, i])
                    c.ry(i, theta=enc_ry[k, i])
                    c.rz(i, theta=enc_rz2[k, i])
                if k != self.n_blocks:
                    for i in range(self.n_qubits):
                        c.crx(i, (i + 1) % self.n_qubits, theta=enc_crx[k, i])
            # complex statevector, shape [2**n]
            return c.state()

        # 2) Decode latent amplitudes -> reconstructed state
        def decode_qfunc(z_state, dec_rz1, dec_ry, dec_rz2, dec_crx):
            c = tc.Circuit(self.n_qubits, inputs=z_state)
            for k in range(self.n_blocks, -1, -1):
                if k == self.n_blocks:
                    for i in range(self.n_qubits):
                        c.rz(i, theta=dec_rz2[k, i])
                        c.ry(i, theta=dec_ry[k, i])
                        c.rz(i, theta=dec_rz1[k, i])
                else:
                    for i in range(self.n_qubits - 1, -1, -1):
                        c.crx(i, (i + 1) % self.n_qubits, theta=dec_crx[k, i])
                    for i in range(self.n_qubits):
                        c.rz(i, theta=dec_rz2[k, i])
                        c.ry(i, theta=dec_ry[k, i])
                        c.rz(i, theta=dec_rz1[k, i])
            return c.state()

        # Batch over input state only; weights are shared across batch
        encode_batched = tc.backend.vmap(encode_qfunc, vectorized_argnums=0)
        decode_batched = tc.backend.vmap(decode_qfunc, vectorized_argnums=0)

        # Make them torch-differentiable functions
        self.encode_torch = tc.interfaces.torch_interface(
            encode_batched, jit=use_jit
        )
        self.decode_torch = tc.interfaces.torch_interface(
            decode_batched, jit=use_jit
        )

    @staticmethod
    def _normalize_amplitudes(x: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
        norm = torch.linalg.norm(x, dim=-1, keepdim=True).clamp_min(eps)
        x = x / norm
        return x.to(torch.complex64)

    def digits_to_binary_approx(self, x: torch.Tensor) -> torch.Tensor:
        return 1.0 / (1.0 + torch.exp(-50.0 * (x - 0.5)))

    def _state_to_bottleneck(self, state_batch: torch.Tensor) -> torch.Tensor:
        """
        state_batch: [B, 2**n], complex
        Returns:
            output1: [B, 2**(n-bottleneck)]
        """
        probs = torch.abs(state_batch) ** 2
        probs = probs.reshape(
            probs.shape[0],
            2 ** (self.n_qubits - self.n_latent_qubits),
            2 ** self.n_latent_qubits,
        )
        output1 = probs.sum(dim=-1).sqrt()
        return output1.real

    def _embed_latent_to_full_state(self, z: torch.Tensor) -> torch.Tensor:
        """
        z: [B, latent_dim]
        return: [B, 2**n] complex
        """
        z = self._normalize_amplitudes(z)
        full = torch.zeros(
            z.shape[0],
            self.full_dim,
            dtype=torch.complex64,
            device=z.device,
        )
        full[:, : self.latent_dim] = z
        return full

    def sampling_vmf(self, mu: torch.Tensor, kappa: float) -> torch.Tensor:
        """
        mu: [B, latent_dim]
        returns: [B, latent_dim]
        """
        dims = mu.shape[-1]

        epsilon = 1e-7
        x = np.arange(-1 + epsilon, 1, epsilon)
        y = kappa * x + np.log(1 - x**2) * (dims - 3) / 2
        y = np.cumsum(np.exp(y - y.max()))
        y = y / y[-1]

        rand_nums = np.interp(torch.rand(10**6).cpu().numpy(), y, x)
        W = torch.tensor(rand_nums, device=mu.device, dtype=mu.dtype)

        idx = torch.randint(0, 10**6, (mu.size(0), 1), device=mu.device, dtype=torch.int64)
        w = torch.gather(W, 0, idx.squeeze()).unsqueeze(1)

        eps = torch.randn_like(mu)
        nu = eps - torch.sum(eps * mu, dim=1, keepdim=True) * mu
        nu = F.normalize(nu, p=2, dim=-1)

        return w * mu + torch.sqrt(torch.clamp(1 - w**2, min=1e-12)) * nu

    def encode(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Returns:
            encoded_state: [B, 2**n] complex
            bottleneck:    [B, latent_dim] real
        """
        if self.use_MLP:
            x = self.MLP_in(x)

        x_state = self._normalize_amplitudes(x)

        encoded_state = self.encode_torch(
            x_state,
            self.enc_rz1,
            self.enc_ry,
            self.enc_rz2,
            self.enc_crx,
        )

        bottleneck = self._state_to_bottleneck(encoded_state)
        return encoded_state, bottleneck

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """
        z: [B, latent_dim]
        Returns:
            reconstructed amplitude magnitudes: [B, 2**n]
        """
        z_full = self._embed_latent_to_full_state(z)

        decoded_state = self.decode_torch(
            z_full,
            self.dec_rz1,
            self.dec_ry,
            self.dec_rz2,
            self.dec_crx,
        )

        recon = torch.abs(decoded_state)

        if self.use_MLP:
            recon = self.MLP_out(recon.real)
        else:
            recon = recon.real

        return recon

    def forward(self, x: torch.Tensor):
        """
        Training path:
          x -> amplitude encode -> encoder circuit -> bottleneck
            -> vMF sample -> decoder circuit -> reconstruction
        Returns:
            bottleneck_mean: [B, latent_dim]
            reconstruction:  [B, input_dim] if use_MLP else [B, 2**n]
        """
        _, bottleneck_mean = self.encode(x)
        z = self.sampling_vmf(bottleneck_mean, self.kappa)
        reconstruction = self.decode(z)
        return bottleneck_mean, reconstruction

    @torch.no_grad()
    def generate(self, z: torch.Tensor) -> torch.Tensor:
        """
        z: [B, latent_dim]
        """
        return self.decode(z)


# ----------------------------
# Example loss and train step
# ----------------------------

def molqae_loss(
    x: torch.Tensor,
    bottleneck_mean: torch.Tensor,
    reconstruction: torch.Tensor,
    recon_weight: float = 1.0,
    sphere_weight: float = 1e-3,
):
    """
    Example objective:
    - reconstruction MSE
    - soft unit-sphere penalty on bottleneck mean
    """
    recon_loss = F.mse_loss(reconstruction, x)

    sphere_penalty = ((torch.linalg.norm(bottleneck_mean, dim=-1) - 1.0) ** 2).mean()

    loss = recon_weight * recon_loss + sphere_weight * sphere_penalty
    return loss, {
        "loss": float(loss.detach().cpu()),
        "recon_loss": float(recon_loss.detach().cpu()),
        "sphere_penalty": float(sphere_penalty.detach().cpu()),
    }


def train_one_epoch(model, loader, optimizer, device):
    model.train()
    stats = []

    for x in loader:
        if isinstance(x, (tuple, list)):
            x = x[0]
        x = x.to(device)

        optimizer.zero_grad()
        bottleneck_mean, reconstruction = model(x)
        loss, info = molqae_loss(x, bottleneck_mean, reconstruction)
        loss.backward()
        optimizer.step()

        stats.append(info["loss"])

    return sum(stats) / max(len(stats), 1)


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    stats = []

    for x in loader:
        if isinstance(x, (tuple, list)):
            x = x[0]
        x = x.to(device)

        bottleneck_mean, reconstruction = model(x)
        loss, info = molqae_loss(x, bottleneck_mean, reconstruction)
        stats.append(info["loss"])

    return sum(stats) / max(len(stats), 1)