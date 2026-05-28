import jax
import jax.numpy as jnp
from jax.tree_util import register_pytree_node_class

@register_pytree_node_class
class ClassicalShadow:
    def __init__(self, paulis, vals, n_qubits, n_samples):
        self.paulis = paulis          # (n_samples, n_qubits) int32, 1=X, 2=Y, 3=Z
        self.vals = vals              # (n_samples, n_qubits) int32, 1 → +1 eigenvalue, 2 → -1
        self.n_qubits = n_qubits
        self.n_samples = n_samples

    def tree_flatten(self):
        return (self.paulis, self.vals), (self.n_qubits, self.n_samples)

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        return cls(*children, *aux_data)
    
# ------------------------------------------------------------------
# Single shadow (one set of measurements on one ρ)
# ------------------------------------------------------------------
def single_shadow(key, rho):
    d = rho.shape[0]
    n_qubits = int(jnp.log2(d))
    # make sure rho really is a pure power of 2
    assert 1 << n_qubits == d, "rho dimension must be a power of 2"

    # Pauli rotation gates
    H    = jnp.array([[1, 1], [1, -1]], dtype=jnp.complex64) / jnp.sqrt(2)
    Sdag = jnp.array([[1, 0], [0, -1j]], dtype=jnp.complex64)
    I    = jnp.eye(2, dtype=jnp.complex64)

    basis_key, sample_key = jax.random.split(key)

    # choose random bases for every qubit
    qs_keys = jax.random.split(basis_key, n_qubits)
    def choose(k):
        r = jax.random.randint(k, (), 1, 4)            # 1,2,3
        g = jax.lax.cond(r == 1, lambda: H,
                lambda: jax.lax.cond(r == 2, lambda: H @ Sdag, lambda: I))
        return r, g
    paulis, gates = jax.vmap(choose)(qs_keys)      # (n_qubits,), (n_qubits,2,2)

    # Build full unitary U by successive kron (Python loop → static unroll)
    U = gates[0]
    for i in range(1, n_qubits):
        U = jnp.kron(U, gates[i])

    # Rotate the density matrix
    rho_rot = U @ rho @ U.conj().T

    # Probabilities on the diagonal
    probs = jnp.real(jnp.diag(rho_rot))
    probs = jnp.clip(probs, 0.0)
    probs = probs / probs.sum()

    # Sample one computational-basis outcome
    outcome = jax.random.choice(sample_key, jnp.arange(d), p=probs)

    # Turn the integer into a bitstring → eigenvalue label (1 ≡ +1, 2 ≡ -1)
    bitstr = ((outcome >> jnp.arange(n_qubits)) & 1).astype(jnp.int32)
    vals   = bitstr + 1

    return paulis, vals

# ------------------------------------------------------------------
# Generate many shadows (vectorised over keys and optionally over ρ)
# ------------------------------------------------------------------
def generate_classical_shadow(key, n_samples, rho):
    keys = jax.random.split(key, n_samples)
    paulis, vals = jax.vmap(single_shadow, in_axes=(0, None))(keys, rho)
    # paulis: (n_samples, n_qubits), vals: (n_samples, n_qubits)
    n_qubits = int(jnp.log2(rho.shape[0]))
    return ClassicalShadow(paulis, vals, n_qubits, n_samples)

generate_classical_shadow_vmap_rho = jax.vmap(generate_classical_shadow, in_axes=(0, None, 0))

def pauli_epval(cs, obs):
    obs = jnp.array(obs)
    filter_ = (obs != 0).astype(jnp.int32)
    weight = jnp.sum(filter_)
    
    def check_sample(i):
        paul_i = cs.paulis[i]
        match = jnp.all(filter_ * paul_i == obs)
        sum_vals = jnp.sum(filter_ * (cs.vals[i] - 1))
        contrib = jax.lax.select(match, ((-1) ** sum_vals) * (3 ** weight), 0.0)
        return contrib
    
    contribs = jax.vmap(check_sample)(jnp.arange(cs.n_samples))
    epval = jnp.sum(contribs) / cs.n_samples
    return epval

@register_pytree_node_class
class ClassicalSK:
    def __init__(self, paulis, vals, CS_x, CS_y, CS_z, n_qubits, n_samples,
                 tau, gamma, norm=1.0):
        self.paulis = paulis
        self.vals   = vals
        self.CS_x = CS_x
        self.CS_y = CS_y
        self.CS_z = CS_z
        self.n_qubits = n_qubits
        self.n_samples = n_samples
        self.tau = tau
        self.gamma = gamma
        self.norm = norm

    def tree_flatten(self):
        return ((self.paulis, self.vals, self.CS_x, self.CS_y, self.CS_z),
                (self.n_qubits, self.n_samples, self.tau, self.gamma, self.norm))

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        return cls(*children, *aux_data)

def single_classical_sk(cs, tau, gamma):
    paulis = cs.paulis
    vals = cs.vals
    n_qubits = cs.n_qubits
    n_samples = cs.n_samples
    
    x_list = (paulis == 1).astype(jnp.int32)
    y_list = (paulis == 2).astype(jnp.int32)
    z_list = (paulis == 3).astype(jnp.int32)
    
    sign = (-1) ** vals
    
    # CS_x[t, i] = o_i^{(t)} if basis for qubit i in shadow t was X, else 0. (Similarly for Y, Z.) 
    # Here, o_i^{(t)} = ±1 is the signed outcome (adjusted in code as sign = (-1)^{vals}
    CS_x = sign * x_list 
    CS_y = sign * y_list
    CS_z = sign * z_list
    
    # Force norm to 1.0 first
    norm = 1.0
    cs_sk = ClassicalSK(paulis, vals, CS_x, CS_y, CS_z, n_qubits, n_samples, tau, gamma, norm)

    return cs_sk

def generate_classical_sk(key, n_samples, rho, tau, gamma):
    cs = generate_classical_shadow(key, n_samples, rho)
    cs_sk = single_classical_sk(cs, tau, gamma)
    return cs_sk

generate_classical_sk_vmap_rho = jax.vmap(generate_classical_sk, in_axes=(0, None, 0, None, None))

def generate_classical_sk_rhos(key, n_samples, rhos, tau, gamma):
    keys = jax.random.split(key, rhos.shape[0])
    tmps = generate_classical_sk_vmap_rho(keys, n_samples, rhos, tau, gamma)
    cs_sks = []
    for i in range(rhos.shape[0]):
        cs_sk = ClassicalSK(tmps.paulis[i], tmps.vals[i], tmps.CS_x[i], tmps.CS_y[i], tmps.CS_z[i], tmps.n_qubits, tmps.n_samples, tmps.tau, tmps.gamma, tmps.norm)
        cs_sks.append(cs_sk)
    batched_sk = jax.tree.map(lambda *xs: jnp.stack(xs), *cs_sks)
    return batched_sk

def shadow_kernel(cs1, cs2):
    n_qubits = cs1.n_qubits
    n_samples = cs1.n_samples
    tau = cs1.tau
    gamma = cs1.gamma
    
    cs1_x = cs1.CS_x
    cs1_y = cs1.CS_y
    cs1_z = cs1.CS_z
    cs2_x = cs2.CS_x
    cs2_y = cs2.CS_y
    cs2_z = cs2.CS_z
    
    mat = (4.5 * (cs1_x @ cs2_x.T + cs1_y @ cs2_y.T + cs1_z @ cs2_z.T)) + (0.5 * n_qubits)
    # Why 4.5 and 0.5: From the single-qubit trace: Tr(σ_i^{(t)} σ_i^{(t')}) = 4.5 \cdot o_i^{(t)} o_i^{(t')} \cdot \delta_{W_i^{(t)}, W_i^{(t')}} + 0.5
    # See Eq. (C8) in Huang et al. 2020[](https://arxiv.org/abs/2106.12627) for derivation.
    # See Github from Chinzei et al. https://github.com/FujitsuResearch/Geometrically-Local-Quantum-Kernel/

    exps = jnp.sum(jnp.exp(mat * gamma / n_qubits), axis=(-2, -1))
    unnorm_k = jnp.exp(exps * tau / (n_samples ** 2))
    return unnorm_k / (cs1.norm * cs2.norm)

cs_sk_vmap_cs = jax.vmap(shadow_kernel, in_axes=(None, 0))
cs_sk_vmap = jax.vmap(cs_sk_vmap_cs, in_axes=(0, None))