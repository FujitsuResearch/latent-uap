# Optimal transfort Tools
# https://ott-jax.readthedocs.io/en/latest/
# from ott.geometry import pointcloud
# from ott.solvers.linear import solve
# from ott.geometry.costs import CostFn

import jax.numpy as jnp
import numpy as np
from opt_einsum import contract

import jax
from jax import numpy as jnp

# POT: Python Optimal Transport
# open source Python library provides several solvers for optimization problems related to Optimal Transport for signal, image processing and machine learning.
# Website and documentation: https://PythonOT.github.io/


import ot

######## JAX FUNCTION ####################
@jax.jit
def natural_distance_jax(Set1, Set2):
    r11 = 1. - jnp.mean(jnp.abs(contract('mi,ni->mn', jnp.conj(Set1), Set1))**2)
    r22 = 1. - jnp.mean(jnp.abs(contract('mi,ni->mn', jnp.conj(Set2), Set2))**2)
    r12 = 1. - jnp.mean(jnp.abs(contract('mi,ni->mn', jnp.conj(Set1), Set2))**2)
    return 2.0 * r12 - r11 - r22


# If you don’t need JIT for OT‐distance:
def wass_distance_jax(Set1, Set2):
    overlap = jnp.conj(Set1) @ jnp.transpose(Set2)
    D = 1.0 - jnp.abs(overlap)**2
    D_np = np.array(D, dtype=np.float32) 
    return ot.emd2([], [], D_np)


# (If you want the JIT‐compatible OT version, install ott: pip install ott-jax)
from ott.geometry import geometry
# from ott.solvers.linear import sinkhorn

from ott.problems.linear import linear_problem
from ott.solvers.linear import sinkhorn, sinkhorn_lr
from utils.cs_shadows import *

@jax.jit
def wass_distance_ott(Set1: jnp.ndarray,
                      Set2: jnp.ndarray,
                      epsilon: float = 1e-4) -> jnp.ndarray:
    """
    JIT‐able OT cost between two uniform discrete measures on quantum states.

    Args:
      Set1: [m, d] complex64 or complex128  (each row is a normalized state |ψ_i⟩)
      Set2: [n, d] complex64 or complex128  (each row is a normalized state |φ_j⟩)
      epsilon: entropic regularization strength (0.0 => exact OT)

    Returns:
      A scalar JAX DeviceArray = the OT cost ⟨π*, C⟩.
    """
    # Build the cost matrix C_{i,j} = 1 − |⟨ψ_i | φ_j⟩|²
    overlap = jnp.conj(Set1) @ jnp.transpose(Set2)   # shape [m, n]
    C = 1.0 - jnp.abs(overlap) ** 2                  # shape [m, n]
    
    geom = geometry.Geometry(cost_matrix=C, epsilon=epsilon)
    
    # Uniform weights a, b
    m, n = C.shape
    a = jnp.ones((m,)) / m
    b = jnp.ones((n,)) / n

    ot_prob = linear_problem.LinearProblem(a=a, b=b, geom=geom)
    
    # Call sinkhorn.sinkhorn directly (no LinearProblem needed)
    solver = sinkhorn.Sinkhorn()
    out = solver(ot_prob)  # <-- this returns a SinkhornOutput object
    res = out.reg_ot_cost
    return res


@jax.jit
def super_fidelity(rho: jnp.ndarray, sigma: jnp.ndarray) -> jnp.ndarray:
    """
    Compute superfidelity between two density matrices.
    
    Args:
      rho: Density matrix [d, d]
      sigma: Density matrix [d, d]
    
    Returns:
      Superfidelity scalar.
    """
    tr_rho_sigma = jnp.trace(rho @ sigma)
    tr_rho2 = jnp.trace(rho @ rho)
    tr_sigma2 = jnp.trace(sigma @ sigma)
    arg = (1 - tr_rho2) * (1 - tr_sigma2) + 1e-10
    return jnp.real(tr_rho_sigma + jnp.sqrt(jnp.maximum(0.0, arg)))

super_fid_vmap_rho = jax.vmap(super_fidelity, in_axes=(0, None))
super_fid_vmap = jax.vmap(super_fid_vmap_rho, in_axes=(None, 0))

# @jax.jit
# def wass_distance_density_ott_super(Rho1: jnp.ndarray,
#                       Rho2: jnp.ndarray,
#                       epsilon: float = 1e-4) -> jnp.ndarray:
#     """
#     JIT-able OT cost between two uniform discrete measures on quantum states (density matrices).

#     Args:
#       Rho1: [m, d, d] complex64 or complex64  (each is a density matrix ρ_i)
#       Rho2: [n, d, d] complex64 or complex64  (each is a density matrix σ_j)
#       epsilon: entropic regularization strength (0.0 => exact OT)

#     Returns:
#       A scalar JAX DeviceArray = the OT cost ⟨π*, C⟩ where C = 1 - superfidelity(ρ_i, σ_j)
#     """
#     S = super_fid_vmap(Rho1, Rho2)  # shape [m, n]
#     # Build the cost matrix C_{i,j}
#     C = 1.0 - S
    
#     geom = geometry.Geometry(cost_matrix=C, epsilon=epsilon)
    
#     # Uniform weights a, b
#     m, n = C.shape
#     a = jnp.ones((m,)) / m
#     b = jnp.ones((n,)) / n

#     ot_prob = linear_problem.LinearProblem(geom=geom, a=a, b=b)
    
#     solver = sinkhorn.Sinkhorn()
#     out = solver(ot_prob)
#     res = out.reg_ot_cost
#     return res

@jax.jit
def wass_distance_density_ott_super(
    Rho1: jnp.ndarray,      # [m, d, d] complex
    Rho2: jnp.ndarray,      # [n, d, d] complex
    epsilon: float = 1e-4
) -> jnp.ndarray:
    """
    JIT-able entropic OT cost between two uniform discrete measures on density matrices.
    Optimized version: O(m n d² + m d³ + n d³) instead of O(m n d³).
    """
    m, n = Rho1.shape[0], Rho2.shape[0]

    # 1. Precompute the quadratic terms (once)
    tr_rho2 = jax.vmap(lambda rho: jnp.trace(rho @ rho).real)(Rho1)   # [m]
    tr_sigma2 = jax.vmap(lambda sigma: jnp.trace(sigma @ sigma).real)(Rho2)  # [n]

    # 2. Compute pairwise tr(ρ_i σ_j) efficiently with einsum → O(m n d²)
    def trace_rho_sigma(rho, sigma):
        return jnp.einsum('ij,ji->', rho, sigma).real

    vmap_inner = jax.vmap(trace_rho_sigma, in_axes=(0, None))          # vmap over Rho1
    vmap_outer = jax.vmap(vmap_inner, in_axes=(None, 0))               # vmap over Rho2
    tr_rho_sigma = vmap_outer(Rho1, Rho2)                             # [m, n]

    # 3. Superfidelity = tr(ρσ) + sqrt( (1-trρ²)(1-trσ²) )
    arg = (1.0 - tr_rho2[:, None]) * (1.0 - tr_sigma2[None, :]) + 1e-10
    S = tr_rho_sigma + jnp.sqrt(jnp.maximum(0.0, arg))                # [m, n]

    # 4. Cost matrix
    C = 1.0 - S

    # 5. OTT Sinkhorn 
    geom = geometry.Geometry(cost_matrix=C, epsilon=epsilon)
    a = jnp.ones((m,)) / m
    b = jnp.ones((n,)) / n
    ot_prob = linear_problem.LinearProblem(geom=geom, a=a, b=b)
    solver = sinkhorn.Sinkhorn()
    out = solver(ot_prob)
    return out.reg_ot_cost


@jax.jit
def wass_distance_density_ott_uhlmann_fidelity(
    Rho1: jnp.ndarray,      # [m, d, d] complex
    Rho2: jnp.ndarray,      # [n, d, d] complex
    epsilon: float = 1e-4,
    tol: float = 1e-12,     # threshold for clipping tiny negatives
) -> jnp.ndarray:
    """
    Robust version of entropic OT with true Uhlmann-Jozsa fidelity.
    Prevents NaNs from negative eigenvalues and numerical noise.
    """
    m, n, d = Rho1.shape[0], Rho2.shape[0], Rho1.shape[1]

    def safe_sqrtm_hermitian(rho: jnp.ndarray) -> jnp.ndarray:
        """Stable square root for (approximately) Hermitian PSD matrix."""
        # Force Hermitian (helps with accumulated float error)
        rho = (rho + rho.conj().T) / 2.0
        
        evals, evecs = jnp.linalg.eigh(rho)
        # Clip tiny negative eigenvalues (common source of NaN)
        evals = jnp.maximum(evals, tol)
        sqrt_evals = jnp.sqrt(evals)
        
        # Reconstruct sqrt(rho)
        sqrt_rho = evecs @ jnp.diag(sqrt_evals) @ evecs.conj().T
        return sqrt_rho

    # Precompute √ρ_i safely
    sqrt_rho1 = jax.vmap(safe_sqrtm_hermitian)(Rho1)   # [m, d, d]

    def fidelity_pair(sqrt_rho: jnp.ndarray, sigma: jnp.ndarray) -> jnp.ndarray:
        # Make sigma Hermitian too
        sigma = (sigma + sigma.conj().T) / 2.0
        
        # Intermediate: √ρ σ √ρ
        temp = sqrt_rho @ sigma @ sqrt_rho
        temp = (temp + temp.conj().T) / 2.0   # re-Hermitianize

        evals_temp, _ = jnp.linalg.eigh(temp)
        # Again clip negatives
        evals_temp = jnp.maximum(evals_temp, tol)
        tr_sqrt = jnp.sum(jnp.sqrt(evals_temp))

        fid = tr_sqrt ** 2
        # Fidelity must be in [0, 1]; clip for safety
        return jnp.clip(fid, 0.0, 1.0)

    # Vectorized pairwise fidelity
    fidelity_vmapped = jax.vmap(
        jax.vmap(fidelity_pair, in_axes=(None, 0)),
        in_axes=(0, None)
    )
    F = fidelity_vmapped(sqrt_rho1, Rho2)          # [m, n]

    # Cost matrix — several safe options
    C = 1.0 - F                                    # simple (original style)
    # C = -jnp.log(jnp.maximum(F, 1e-12))          # information-geometric
    # C = (jnp.arccos(jnp.sqrt(jnp.maximum(F, 1e-12)))) ** 2   # Bures angle

    # Optional: normalize cost to improve Sinkhorn stability
    C = C / (jnp.max(C) + 1e-12)

    # OTT Sinkhorn
    geom = geometry.Geometry(cost_matrix=C, epsilon=epsilon)
    a = jnp.ones((m,)) / m
    b = jnp.ones((n,)) / n
    ot_prob = linear_problem.LinearProblem(geom=geom, a=a, b=b)
    solver = sinkhorn.Sinkhorn()   # you can add max_iter=10_000, threshold=1e-8 if needed
    out = solver(ot_prob)
    
    return out.reg_ot_cost


@jax.jit
def wass_distance_density_ott_sk(cs1s: jnp.ndarray,
                      cs2s: jnp.ndarray,
                      epsilon: float = 1e-4) -> jnp.ndarray:
    S = cs_sk_vmap(cs1s, cs2s)  # shape [m, n]
    # Normalize kernel S such the diagonal elements are 1
    S = S / jnp.sqrt(jnp.outer(jnp.diag(S), jnp.diag(S)) + 1e-10)
    
    # Build the cost matrix C_{i,j}
    C = 1.0 - S
    
    geom = geometry.Geometry(cost_matrix=C, epsilon=epsilon)
    
    # Uniform weights a, b
    m, n = C.shape
    a = jnp.ones((m,)) / m
    b = jnp.ones((n,)) / n

    ot_prob = linear_problem.LinearProblem(geom=geom, a=a, b=b)
    
    solver = sinkhorn.Sinkhorn()
    out = solver(ot_prob)
    res = out.reg_ot_cost
    return res