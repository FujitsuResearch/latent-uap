import jax
import jax.numpy as jnp
from functools import partial
from jax.scipy.special import logsumexp

from utils.distance_jax import (
    wass_distance_density_ott_super,
    wass_distance_ott,
)


@partial(jax.jit, static_argnames=('hidden_sizes', 'activ'))
def mlp(z: jnp.ndarray, params: dict, hidden_sizes: tuple, activ='tanh') -> jnp.ndarray:
    h = z
    for i, _ in enumerate(hidden_sizes):
        x = jnp.matmul(h, params[f'W{i}']) + params[f'b{i}']
        if activ == 'relu':
            h = jax.nn.relu(x)
        elif activ == 'tanh':
            h = jnp.tanh(x)
        elif activ == 'gelu':
            h = jax.nn.gelu(x)
        elif activ == 'swish':
            h = jax.nn.swish(x)
        elif activ == 'leaky_relu':
            h = jax.nn.leaky_relu(x)
        elif activ == 'elu':
            h = jax.nn.elu(x)
        elif activ == 'linear':
            h = x
        else:
            raise ValueError(f'Unsupported activation: {activ}')
    return jnp.matmul(h, params['Wout']) + params['bout']


class ClassicalLatentDensityGenerator:
    """
    Classical baseline:
      z -> MLP -> A -> rho = A A^dagger / Tr(A A^dagger)

    If complex_output=False:
      A is real, rho = A A^T / Tr(A A^T)

    If complex_output=True:
      A is complex, rho = A A^dagger / Tr(A A^dagger)
    """

    def __init__(
        self,
        n_qubits,
        d_latent,
        n_modes=1,
        n_ancilla=1, #0 for state vector, 1 for density matrix
        train_prior=False,
        use_prior=1,          # 1: normal, 2: uniform, 3: beta
        mlp_hidden=(32, 32),
        activ='tanh',
        rseed=0,
        complex_output=False,
        eps_trace=1e-8,
    ):
        self.n_qubits = n_qubits
        self.n_ancilla = n_ancilla
        self.d_latent = d_latent
        self.n_modes = n_modes
        self.train_prior = train_prior
        self.use_prior = use_prior
        self.mlp_hidden = mlp_hidden
        self.activ = activ
        self.complex_output = complex_output
        self.eps_trace = eps_trace

        self.dim = 2 ** self.n_qubits
        self.mat_size = self.dim * self.dim

        if self.n_ancilla == 0:
            self.num_out = 2 * self.dim if complex_output else self.dim
        else:
            self.num_out = 2 * self.mat_size if complex_output else self.mat_size

        key = jax.random.PRNGKey(rseed)
        self.orig_key = key

        num_prior_keys = 3 if n_modes > 1 and train_prior and use_prior > 0 else 2 if train_prior and use_prior > 0 else 0
        num_mlp_keys = len(mlp_hidden) + 1
        keys = jax.random.split(key, max(num_prior_keys + num_mlp_keys + 8, 24))

        self.params = {}
        idx = 0

        # Prior parameters
        if self.use_prior in (1, 2):  # normal or uniform
            if self.train_prior:
                if self.n_modes > 1:
                    self.params['prior'] = {
                        'logits': jax.random.normal(keys[idx], (self.n_modes,)),
                        'mu': jax.random.normal(keys[idx + 1], (self.n_modes, d_latent)),
                        'log_sig': jnp.zeros((self.n_modes, d_latent))
                    }
                    idx += 3
                else:
                    self.params['prior'] = {
                        'mu': jnp.zeros(d_latent),
                        'log_sig': jnp.zeros(d_latent)
                    }
                    idx += 2

        elif self.use_prior == 3:  # beta
            if self.train_prior:
                if self.n_modes > 1:
                    self.params['prior'] = {
                        'logits': jax.random.normal(keys[idx], (self.n_modes,)),
                        'log_alpha': jax.random.normal(keys[idx + 1], (self.n_modes, d_latent)),
                        'log_beta': jax.random.normal(keys[idx + 2], (self.n_modes, d_latent))
                    }
                    idx += 3
                else:
                    self.params['prior'] = {
                        'log_alpha': jnp.zeros(d_latent),
                        'log_beta': jnp.zeros(d_latent)
                    }
                    idx += 2

        # Generator MLP
        self.params['generator'] = {}
        sizes = [d_latent] + list(mlp_hidden) + [self.num_out]
        for l in range(len(sizes) - 1):
            in_size, out_size = sizes[l], sizes[l + 1]
            if l < len(mlp_hidden):
                self.params['generator'][f'W{l}'] = (
                    jax.random.normal(keys[idx], (in_size, out_size)) / jnp.sqrt(in_size)
                )
                self.params['generator'][f'b{l}'] = jnp.zeros(out_size)
            else:
                self.params['generator']['Wout'] = (
                    jax.random.normal(keys[idx], (in_size, out_size)) / jnp.sqrt(in_size)
                )
                self.params['generator']['bout'] = jnp.zeros(out_size)
            idx += 1

        self._key = jax.random.split(key)[-1]

    def get_total_params(self):
        total = 0
        for _, value in self.params.items():
            if value is None:
                continue
            if isinstance(value, dict):
                for _, subvalue in value.items():
                    total += subvalue.size
            else:
                total += value.size
        return total

    def sample_z(self, batch_size):
        key, subkey = jax.random.split(self._key)
        self._key = key
        log_det = None

        if self.use_prior in (1, 2):  # normal or uniform
            if self.n_modes > 1:
                if self.train_prior:
                    logits = self.params['prior']['logits']
                    mu = self.params['prior']['mu']
                    log_sig = self.params['prior']['log_sig']
                else:
                    logits = jnp.zeros(self.n_modes)
                    mu = jax.random.normal(self.orig_key, (self.n_modes, self.d_latent))
                    log_sig = jnp.full((self.n_modes, self.d_latent), -1.0)

                log_probs = logits - logsumexp(logits)
                cats = jax.random.categorical(subkey, log_probs, shape=(batch_size,))
                mu_selected = mu[cats]
                sig = jnp.exp(log_sig[cats])
            else:
                if self.train_prior:
                    mu_selected = jnp.tile(self.params['prior']['mu'], (batch_size, 1))
                    sig = jnp.tile(jnp.exp(self.params['prior']['log_sig']), (batch_size, 1))
                else:
                    mu_selected = jnp.zeros((batch_size, self.d_latent))
                    sig = jnp.ones((batch_size, self.d_latent))

            if self.use_prior == 1:
                eps = jax.random.normal(subkey, (batch_size, self.d_latent))
            else:
                u = jax.random.uniform(subkey, (batch_size, self.d_latent))
                eps = 2 * u - 1.0

            z = mu_selected + sig * eps
            return z, log_det

        elif self.use_prior == 3:  # beta
            if self.n_modes > 1:
                if self.train_prior:
                    logits = self.params['prior']['logits']
                    log_alpha = self.params['prior']['log_alpha']
                    log_beta = self.params['prior']['log_beta']
                else:
                    logits = jnp.zeros(self.n_modes)
                    key1, key2 = jax.random.split(self.orig_key)
                    alpha = 0.5 + jax.random.uniform(key1, shape=(self.n_modes, self.d_latent)) * 4.5
                    beta_ = 0.5 + jax.random.uniform(key2, shape=(self.n_modes, self.d_latent)) * 4.5
                    log_alpha = jnp.log(alpha)
                    log_beta = jnp.log(beta_)

                log_probs = logits - logsumexp(logits)
                cats = jax.random.categorical(subkey, log_probs, shape=(batch_size,))
                alpha_selected = jnp.exp(log_alpha[cats])
                beta_selected = jnp.exp(log_beta[cats])
            else:
                if self.train_prior:
                    alpha_selected = jnp.tile(jnp.exp(self.params['prior']['log_alpha']), (batch_size, 1))
                    beta_selected = jnp.tile(jnp.exp(self.params['prior']['log_beta']), (batch_size, 1))
                else:
                    alpha_selected = jnp.zeros((batch_size, self.d_latent)) + 0.5
                    beta_selected = jnp.zeros((batch_size, self.d_latent)) + 0.5

            z = jax.random.beta(subkey, alpha_selected, beta_selected)
            return z, log_det

        else:
            raise ValueError(f"Unsupported use_prior={self.use_prior}")

    def latent_to_density(self, z):
        out = mlp(z, self.params['generator'], self.mlp_hidden, self.activ)

        B = z.shape[0]
        D = self.dim

        # Case 1: no ancilla -> return normalized state vectors
        if self.n_ancilla == 0:
            if self.complex_output:
                out_re = out[:, :D]
                out_im = out[:, D:]
                psi = out_re + 1j * out_im
            else:
                psi = out[:, :D]

            norm = jnp.linalg.norm(psi, axis=1, keepdims=True)
            norm = jnp.maximum(norm, self.eps_trace)
            psi = psi / norm
            return psi

        # Case 2: with ancilla -> return density matrices
        if self.complex_output:
            out_re = out[:, :self.mat_size]
            out_im = out[:, self.mat_size:]
            A = out_re.reshape(B, D, D) + 1j * out_im.reshape(B, D, D)
            rho_unnorm = jnp.einsum('bij,bkj->bik', A, jnp.conj(A))
        else:
            A = out.reshape(B, D, D)
            rho_unnorm = jnp.einsum('bij,bkj->bik', A, A)

        tr = jnp.real(jnp.trace(rho_unnorm, axis1=1, axis2=2))
        tr = jnp.maximum(tr, self.eps_trace)
        rho = rho_unnorm / tr[:, None, None]

        # numerical symmetrization
        rho = 0.5 * (rho + jnp.conj(jnp.swapaxes(rho, -1, -2)))
        return rho

    def generate_rhos(self, batch_size, n_shots=-1):
        z, log_det = self.sample_z(batch_size)
        rhos = self.latent_to_density(z)
        return rhos, log_det

    def loss_fn(
        self,
        params,
        target_rhos,
        batch_size,
        epoch,
        max_epochs,
        lambda_prior_base=0.0,
        lambda_expert_base=0.0,
        metric='superfidelity',
        n_shots=-1,
        lambda_flow_reg = 0.01
    ):
        old_params = self.params
        self.params = params
        gen_rhos, _ = self.generate_rhos(batch_size, n_shots)

        if metric == 'superfidelity':
            if self.n_ancilla == 0:
                # State vectors case
                w1_loss = wass_distance_ott(gen_rhos, target_rhos)
            else:
                w1_loss = wass_distance_density_ott_super(gen_rhos, target_rhos)
        else:
            raise NotImplementedError(f"Metric {metric} is not implemented.")

        anneal_factor = 1 - (epoch / max_epochs) * 0.9
        lambda_prior = lambda_prior_base * anneal_factor

        prior_reg = 0.0
        if self.n_modes > 1 and self.use_prior > 0 and self.train_prior and lambda_prior > 0.0:
            logits = self.params['prior']['logits']
            probs = jax.nn.softmax(logits)
            prior_reg = -jnp.sum(probs * jnp.log(probs + 1e-10))

        loss = w1_loss + lambda_prior * prior_reg

        self.params = old_params
        return loss