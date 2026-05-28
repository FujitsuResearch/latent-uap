import tensorcircuit as tc
import jax
import jax.numpy as jnp
from functools import partial
from mol_utils.mol_data import QDrugDataset, filter_dataset_by_properties

import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

from utils.plot_utils import *

tc.set_backend('jax')
tc.set_dtype('complex64')

# @partial(jax.jit, static_argnames=('n_qubits', 'n_ancilla', 'n_layers'))
# Do not use nested two separate 'jit'
# Start by jitting only the outer function, or only the inner batched function, not both.
def hea_pqc_combine(input_psi: jnp.ndarray, theta: jnp.ndarray, rand_theta: jnp.ndarray,
                    n_qubits: int, n_ancilla: int, n_layers: int, n_rand_layers: int) -> jnp.ndarray:
    """
    Hardware-efficient ansatz PQC: Per layer, single-qubit RY, RZ rotations on each qubit, followed by linear chain of CNOT_{p,p+1}, 
    and finally RY, RZ on each qubit.
    Applies to |0> state on n_qubits + n_ancilla, then traces out ancilla to return density matrices.
    
    Parameters:
    - input_psi: Input state vector (shape=(batch, 2**(n_qubits + n_ancilla))).
    - theta: Parameters (shape=(batch, num_params)), with num_params = (n_layers + 1) * 2 * (n_qubits + n_ancilla).
    - n_qubits: System qubits.
    - n_ancilla: Ancilla qubits.
    - n_layers: Number of layers.
    - n_rand_layers: Number of random layers (with random thetas) at the beginning of the circuit.
    
    Returns:
    - wf: Wavefunctions (shape=(batch, 2**(n_qubits + n_ancilla))).
    """
    n_tot = n_qubits + n_ancilla
    num_params = (n_layers + 1) * 2 * n_tot
    assert theta.shape[1] == num_params, f"Expected theta shape (batch, {num_params}), got {theta.shape}"
    if n_rand_layers > 0:
        num_rand_params = n_rand_layers * 2 * n_tot
        assert rand_theta.shape[1] == num_rand_params, f"Expected rand_theta shape (batch, {num_rand_params},), got {rand_theta.shape}"

    def single_circuit(single_theta, single_rand_theta):
        c = tc.Circuit(n_tot, inputs=input_psi)

        # Add n_rand_layers with random thetas at the beginning
        if n_rand_layers > 0:
            idx_rand = 0
            for l in range(n_rand_layers):
                for q in range(n_tot):
                    c.ry(q, theta=single_rand_theta[idx_rand])
                    c.rz(q, theta=single_rand_theta[idx_rand + 1])
                    idx_rand += 2
                for q in range(n_tot - 1):
                    c.cnot(q, q + 1)
        
        idx = 0
        for l in range(n_layers):
            for q in range(n_tot):
                c.ry(q, theta=single_theta[idx])
                c.rz(q, theta=single_theta[idx + 1])
                idx += 2
            for q in range(n_tot - 1):
                c.cnot(q, q + 1)
        for q in range(n_tot):
            c.ry(q, theta=single_theta[idx])
            c.rz(q, theta=single_theta[idx + 1])
            idx += 2
        return c.state()
    
    wf = jax.vmap(single_circuit, in_axes=(0, 0))(theta, rand_theta)

    return wf

@partial(jax.jit, static_argnames=('n_qubits', 'n_ancilla', 'n_layers', 'n_rand_layers'))
def hea_pqc(input_psi: jnp.ndarray, theta: jnp.ndarray, rand_theta: jnp.ndarray,
            n_qubits: int, n_ancilla: int, n_layers: int, n_rand_layers: int) -> jnp.ndarray:
    """
    Hardware-efficient ansatz PQC: Per layer, single-qubit RY, RZ rotations on each qubit, followed by linear chain of CNOT_{p,p+1}, 
    and finally RY, RZ on each qubit.
    Applies to |0> state on n_qubits + n_ancilla, then traces out ancilla to return density matrices.
    
    Parameters:
    - input_psi: Input state vector (shape=(batch, 2**(n_qubits + n_ancilla))).
    - theta: Parameters (shape=(batch, num_params)), with num_params = (n_layers + 1) * 2 * (n_qubits + n_ancilla).
    - n_qubits: System qubits.
    - n_ancilla: Ancilla qubits.
    - n_layers: Number of layers.
    - n_rand_layers: Number of random layers.
    Returns:
    - rho: Density matrices (shape=(batch, 2**n_qubits, 2**n_qubits)).
    """
    n_tot = n_qubits + n_ancilla
    num_params = (n_layers + 1) * 2 * n_tot
    assert theta.shape[1] == num_params, f"Expected theta shape (batch, {num_params}), got {theta.shape}"
    
    wf = hea_pqc_combine(input_psi, theta, rand_theta, n_qubits, n_ancilla, n_layers, n_rand_layers)
    if n_ancilla == 0:
        # No ancilla, return state vector
        return wf
    
    # Trace out ancilla
    dim_sys = 2 ** n_qubits
    dim_anc = 2 ** n_ancilla
    wf_reshaped = wf.reshape(-1, dim_sys, dim_anc)
    rho = jnp.einsum('bik,bjk->bij', wf_reshaped, jnp.conj(wf_reshaped))

    return rho

@partial(jax.jit, static_argnames=('n_qubits'))
def random_pure_state(key: jax.random.PRNGKey, n_qubits: int) -> jnp.ndarray:
    dim = 2 ** n_qubits
    real = jax.random.normal(key, (dim,))
    imag = jax.random.normal(key, (dim,))
    state = real + 1j * imag
    return state / jnp.linalg.norm(state)

@partial(jax.jit, static_argnames=('n_qubits', 'n_ancilla'))
def perturb_to_mixed(center_psi: jnp.ndarray, key: jax.random.PRNGKey, n_qubits: int, n_ancilla: int, scale: float) -> jnp.ndarray:
    n_tot = n_qubits + n_ancilla
    # Tensor with |0> on ancilla
    dim_anc = 2 ** n_ancilla
    zero_anc = jnp.zeros(dim_anc, dtype=jnp.complex64).at[0].set(1.0)
    full_psi = jnp.kron(center_psi, zero_anc)  # [2**n_tot]

    num_params = (1 + 1) * 2 * n_tot  # For n_layers=1
    theta = scale * jax.random.normal(key, (num_params,))
    return hea_pqc(full_psi, theta[None, :], None, n_qubits, n_ancilla, 1, 0)[0]

perturb_vmap = jax.vmap(perturb_to_mixed, in_axes=(None, 0, None, None, None))

def generate_rand_multi_clustered_densities(n_qubits: int, n_ancilla: int, seed: int, N_samples: int = 3000, N_clusters: int = 3, scale: float = 0.05) -> jnp.ndarray:
    key = jax.random.PRNGKey(seed)
    keys = jax.random.split(key, N_clusters + 1)
    
    # Random pure centers
    center_keys = keys[1:]
    centers = jax.vmap(lambda k: random_pure_state(k, n_qubits))(center_keys)
    
    # Samples per cluster
    samples_per_cluster = N_samples // N_clusters
    remaining = N_samples % N_clusters
    cluster_sizes = [samples_per_cluster + (1 if i < remaining else 0) for i in range(N_clusters)]
    
    # Generate perturbed mixed states for each cluster
    rhos_list = []
    for i in range(N_clusters):
        perturb_keys = jax.random.split(keys[0], cluster_sizes[i])
        cluster_rhos = perturb_vmap(centers[i], perturb_keys, n_qubits, n_ancilla, scale)
        rhos_list.append(cluster_rhos)
    
    rhos = jnp.vstack(rhos_list)
    
    # Shuffle
    shuffle_key = jax.random.PRNGKey(seed + 100)
    indices = jax.random.permutation(shuffle_key, N_samples)
    return rhos[indices]

def generate_fixed_multi_clustered_densities(n_qubits: int, n_ancilla: int, seed: int, N_samples: int = 3000, scale: float = 0.05) -> jnp.ndarray:
    key = jax.random.PRNGKey(seed)
    
    dim = 2 ** n_qubits
    # Fixed centers: |0...0>, |1...1>, GHZ+, GHZ-
    zero_state = jnp.zeros(dim, dtype=jnp.complex64).at[0].set(1.0)
    one_state = jnp.zeros(dim, dtype=jnp.complex64).at[-1].set(1.0)
    ghz_plus = (zero_state + one_state) / jnp.sqrt(2.0)
    ghz_minus = (zero_state - one_state) / jnp.sqrt(2.0)
    
    # pure states
    centers = jnp.stack([zero_state, one_state, ghz_plus, ghz_minus])
    
    N_clusters = centers.shape[0]
    keys = jax.random.split(key, N_clusters + 1)
    
    # Samples per cluster
    samples_per_cluster = N_samples // N_clusters
    remaining = N_samples % N_clusters
    cluster_sizes = [samples_per_cluster + (1 if i < remaining else 0) for i in range(N_clusters)]
    
    # Generate perturbed mixed states for each cluster
    rhos_list = []
    for i in range(N_clusters):
        perturb_keys = jax.random.split(keys[0], cluster_sizes[i])
        cluster_rhos = perturb_vmap(centers[i], perturb_keys, n_qubits, n_ancilla, scale)
        rhos_list.append(cluster_rhos)
    
    rhos = jnp.vstack(rhos_list)
    
    # Shuffle
    shuffle_key = jax.random.PRNGKey(seed + 100)
    indices = jax.random.permutation(shuffle_key, N_samples)
    return rhos[indices]


def load_qm9_data(dat_name: str, n_qubits: int, n_rings: int, n_atoms: int, n_dat: int, rseed: int, file_path='../datasets/mol/') -> jnp.ndarray:
    full_dataset = QDrugDataset(dat_name, n_qubits, load_from_cache=True, file_path=file_path, n_atoms=n_atoms)
    dataset, _, _ = filter_dataset_by_properties(full_dataset, target_num_rings=n_rings, target_n_atoms=n_atoms, min_mol_weight=None, max_mol_weight=None)
    # randomly choose n_indices
    key = jax.random.PRNGKey(rseed)
    indices = jax.random.permutation(key, dataset.shape[0])[:n_dat]
    dataset = dataset[indices]
    pure_states = dataset[:, :-1]  # Exclude the last column which is not part of the quantum state
    return pure_states

def plot_density_matrices(rhos: jnp.ndarray, title: str = 'Density Matrices', save_path: str = 'density_matrices'):

    # Vectorize density matrices for dimensionality reduction
    vectorized = []
    for rho in rhos:
        if hasattr(rho, 'full'):  # For QuTiP Qobj
            mat = rho.full()
        else:  # For raw JAX/NumPy array
            mat = jnp.asarray(rho) if 'jax' in str(type(rho)) else np.asarray(rho)
        vec = mat.flatten()  # Complex flatten (dim**2 elements)
        real_imag = np.hstack([np.real(vec), np.imag(vec)])  # Real vector (2 * dim**2)
        vectorized.append(real_imag)
    X = np.array(vectorized)  # Shape: (Ns, 2 * (2**n_qubits)**2)

    # Apply PCA to reduce to 2D
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X)

    setPlot(fontsize=20, labelsize=18, lw=2)

    fig, axs = plt.subplots(1, 2, figsize=(12, 5))

    axs[0].scatter(X_pca[:, 0], X_pca[:, 1], alpha=0.7, s=30, color=RED_m, edgecolors='k', linewidths=0.2)
    axs[0].set_title('PCA')
    axs[0].set_xlabel('PC1')
    axs[0].set_ylabel('PC2')
    
    # Apply t-SNE to reduce to 2D
    tsne = TSNE(n_components=2, perplexity=30, random_state=42)
    X_tsne = tsne.fit_transform(X)

    # Plot 2D scatter for t-SNE
    axs[1].scatter(X_tsne[:, 0], X_tsne[:, 1], alpha=0.7, s=30, color=ORANGE_2, edgecolors='k', linewidths=0.2)
    axs[1].set_title('t-SNE')
    axs[1].set_xlabel('Dim 1')
    axs[1].set_ylabel('Dim 2')
    set_axes_tick1(axs, legend=False, w=2, tick_length_unit=4, tick_direction='in', tick_minor=True, alpha=0.8, top_right_spine=True, grid=True)
    
    for ftype in ['png', 'pdf', 'svg']:
        plt.savefig(f'{save_path}.{ftype}', bbox_inches='tight', dpi=300)
    plt.close()