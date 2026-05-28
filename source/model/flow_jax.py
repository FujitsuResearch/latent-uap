import jax
import jax.numpy as jnp
from functools import partial
from jax.scipy.special import logsumexp
from utils.distance_jax import wass_distance_density_ott_super, wass_distance_density_ott_sk, wass_distance_ott, wass_distance_density_ott_uhlmann_fidelity
from utils.utils import hea_pqc, hea_pqc_combine
from utils.cs_shadows import generate_classical_sk_vmap_rho

@partial(jax.jit, static_argnames=('hidden_sizes', 'activ'))
def mlp(z: jnp.ndarray, params: dict, hidden_sizes: tuple, activ = 'tanh') -> jnp.ndarray:
    h = z
    for i, size in enumerate(hidden_sizes):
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
    output = jnp.matmul(h, params['Wout']) + params['bout']
    return output

class FlowBasedPQC:
    def __init__(self, n_qubits, n_ancilla, d_latent, N_experts=1, n_modes=1, n_layers=2, train_prior=False, use_prior=1, mlp_hidden=(32, 32), activ='tanh', rseed=0,
                use_flow_prior = 0, flow_layers = 4, flow_hidden = 64, n_rand_layers = 0):
        self.n_qubits = n_qubits
        self.n_ancilla = n_ancilla
        self.d_latent = d_latent
        self.N_experts = N_experts
        self.n_modes = n_modes 
        self.n_layers = n_layers
        self.n_rand_layers = n_rand_layers
        self.train_prior = train_prior
        self.use_prior = use_prior  
        self.mlp_hidden = mlp_hidden
        self.use_flow_prior = use_flow_prior
        self.activ = activ
        key = jax.random.PRNGKey(rseed)
        self.orig_key = key
        num_prior_keys = 3 if n_modes > 1 and train_prior and use_prior > 0 else 2 if train_prior and use_prior > 0 else 0        
        keys = jax.random.split(key, num_prior_keys + (2 if N_experts > 1 else 0) + self.N_experts * (len(mlp_hidden) + 1))

        self.params = {}
        self.num_pqc_params = 2 * (n_layers + 1) * (n_qubits + n_ancilla)
        idx = 0

        if self.use_prior == 1 or self.use_prior == 2: #normal or uniform distribution (share parameters)
            if self.train_prior:
                if self.n_modes > 1:
                    self.params['prior'] = {
                        'logits': jax.random.normal(keys[idx], (self.n_modes,)),
                        'mu': jax.random.normal(keys[idx+1], (self.n_modes, d_latent)),
                        'log_sig': jnp.zeros((self.n_modes, d_latent))
                    }
                    idx += 3
                else:
                    self.params['prior'] = {
                        'mu': jnp.zeros(d_latent),
                        'log_sig': jnp.zeros(d_latent)
                    }
                    idx += 2
        elif self.use_prior == 3: #beta distribution
            if self.train_prior:
                if self.n_modes > 1:
                    self.params['prior'] = {
                        'logits': jax.random.normal(keys[idx], (self.n_modes,)),
                        'log_alpha': jax.random.normal(keys[idx+1], (self.n_modes, d_latent)),
                        'log_beta': jax.random.normal(keys[idx+2], (self.n_modes, d_latent))
                    }
                    idx += 3
                else:
                    self.params['prior'] = {
                        'log_alpha': jnp.zeros(d_latent),
                        'log_beta': jnp.zeros(d_latent)
                    }
                    idx += 2
            # If not train_prior, no prior params in self.params; sampling is fixed below
        elif self.use_prior <= 0: # No prior, but possibly trainable p(theta) as GMM
            if self.use_prior == -1: # Random fixed layers first before trainable theta
                rand_theta_dim = self.n_rand_layers * 2 * (self.n_qubits + self.n_ancilla)
                if self.n_modes > 1:
                    self.prior_rand_theta = {
                        'logits': jnp.zeros((self.n_modes,)),
                        'mu': jax.random.normal(keys[idx], (self.n_modes, rand_theta_dim)),
                        'log_sig': -0.5 * jnp.ones((self.n_modes, rand_theta_dim))
                    }
                    idx += 1
                else:
                    self.prior_rand_theta = {
                        'mu': jnp.zeros((rand_theta_dim,)),
                        'log_sig': -0.5 * jnp.ones((rand_theta_dim,))
                    }

            if self.train_prior:
                # Model p(theta) as GMM
                if  self.n_modes > 1:
                    self.params['prior_theta'] = {
                        'logits': jax.random.normal(keys[idx], (self.n_modes,)),
                        'mu': jax.random.normal(keys[idx+1], (self.n_modes, self.num_pqc_params)),
                        'log_sig': jnp.zeros((self.n_modes, self.num_pqc_params))
                    }
                    idx += 3
                else:
                    self.params['prior_theta'] = {
                        'mu': jnp.zeros(self.num_pqc_params),
                        'log_sig': jnp.zeros(self.num_pqc_params)
                    }
                    idx += 2
            else:
                # For no prior: Learn mixing logits for experts if N_experts > 1
                if N_experts > 1:
                    self.params['expert_logits'] = jax.random.normal(keys[idx], (N_experts,))
                    idx += 1
                # Direct thetas for experts
                self.params['experts'] = [jax.random.normal(keys[idx + e], (self.num_pqc_params,)) for e in range(N_experts)]
                idx += N_experts
                self._key = jax.random.split(key)[-1]
                return  # Skip the rest


        if N_experts > 1:
            attn_hidden = 32
            self.params['attn'] = {
                'W1': jax.random.normal(keys[idx], (d_latent, attn_hidden)) / jnp.sqrt(d_latent),
                'b1': jnp.zeros(attn_hidden),
                'W2': jax.random.normal(keys[idx+1], (attn_hidden, N_experts)) / jnp.sqrt(attn_hidden),
                'b2': jnp.zeros(N_experts)
            }
            idx += 2
        else:
            self.params['attn'] = None

        # MLP for each expert: params['experts'][i] = dict of MLP weights
        self.num_pqc_params = 2 * (n_layers + 1) * (n_qubits + n_ancilla) 
        self.params['experts'] = []
        sizes = [d_latent] + list(mlp_hidden) + [self.num_pqc_params]
        for e in range(N_experts):
            expert_params = {}
            for l in range(len(sizes) - 1):
                in_size, out_size = sizes[l], sizes[l+1]
                if l < len(mlp_hidden):
                    expert_params[f'W{l}'] = jax.random.normal(keys[idx], (in_size, out_size)) / jnp.sqrt(in_size)
                    expert_params[f'b{l}'] = jnp.zeros(out_size)
                else:
                    expert_params['Wout'] = jax.random.normal(keys[idx], (in_size, out_size)) / jnp.sqrt(in_size)
                    expert_params['bout'] = jnp.zeros(out_size)
                idx += 1
            self.params['experts'].append(expert_params)

        # RealNVP flow for prior if enabled
        self.flow_params = None
        if self.use_flow_prior:
            self.flow_params = {}
            base_mask0 = (jnp.arange(self.d_latent) % 2).astype(jnp.float32)
            base_mask1 = 1.0 - base_mask0
            self.masks = [base_mask0, base_mask1] * (flow_layers // 2)

            Din = self.d_latent // 2
            Dout = self.d_latent // 2  # transformed half size is also D/2

            for l in range(flow_layers):
                # shared hidden for both scale and trans (optional but common)
                self.flow_params[f'hid_W{l}'] = (
                    jax.random.normal(keys[idx], (Din, flow_hidden)) / jnp.sqrt(Din)
                ); idx += 1
                self.flow_params[f'hid_b{l}'] = jnp.zeros((flow_hidden,))

                # scale head: hidden -> Dout
                self.flow_params[f'scale_W{l}'] = (
                    jax.random.normal(keys[idx], (flow_hidden, Dout)) / jnp.sqrt(flow_hidden)
                ); idx += 1
                self.flow_params[f'scale_b{l}'] = jnp.zeros((Dout,))

                # trans head: hidden -> Dout
                self.flow_params[f'trans_W{l}'] = (
                    jax.random.normal(keys[idx], (flow_hidden, Dout)) / jnp.sqrt(flow_hidden)
                ); idx += 1
                self.flow_params[f'trans_b{l}'] = jnp.zeros((Dout,))
        self._key = jax.random.split(key)[-1]

    def flow_forward(self, z_base):
        B, D = z_base.shape
        log_det = jnp.zeros((B,))
        z = z_base

        for l, mask in enumerate(self.masks):
            # boolean indices for splitting
            in_idx = mask.astype(bool)      # conditioned half
            out_idx = (~in_idx)             # transformed half

            z_in = z[:, in_idx]             # (B, D/2)
            z_out = z[:, out_idx]           # (B, D/2)

            # hidden
            h = jnp.tanh(z_in @ self.flow_params[f'hid_W{l}'] + self.flow_params[f'hid_b{l}'])  # (B, H)

            # heads -> (B, D/2)
            scale = jnp.tanh(h @ self.flow_params[f'scale_W{l}'] + self.flow_params[f'scale_b{l}'])
            trans = h @ self.flow_params[f'trans_W{l}'] + self.flow_params[f'trans_b{l}']

            # transform only out part
            z_out_new = z_out * jnp.exp(scale) + trans
            z = z.at[:, out_idx].set(z_out_new)

            log_det = log_det + jnp.sum(scale, axis=1)

        return z, log_det

    def get_total_params(self):
        total = 0
        for key, value in self.params.items():
            if value is None:
                continue
            if isinstance(value, dict):
                for subkey, subvalue in value.items():
                    total += subvalue.size
            elif isinstance(value, list):
                for item in value:
                    if isinstance(item, dict):
                        for subkey, subvalue in item.items():
                            total += subvalue.size
                    else:
                        total += item.size
            else:
                total += value.size
        return total
    
    def sample_z(self, batch_size):
        key, subkey = jax.random.split(self._key)
        self._key = key
        log_det = None
        if self.use_prior not in (1, 2, 3):
            # No prior: Return dummy z=0 (not used)
            z = jnp.zeros((batch_size, self.d_latent))
            return z, log_det
        if self.use_flow_prior:
            if self.use_prior == 1:
                z_base = jax.random.normal(subkey, (batch_size, self.d_latent))
            elif self.use_prior == 2:
                u = jax.random.uniform(subkey, (batch_size, self.d_latent))
                z_base = 2 * u - 1.0
            z, log_det = self.flow_forward(z_base)
            return z, log_det
        if self.use_prior == 1 or self.use_prior == 2:  # normal or uniform
            if self.n_modes > 1:
                if self.train_prior:
                    logits = self.params['prior']['logits']
                    mu = self.params['prior']['mu']
                    log_sig = self.params['prior']['log_sig']
                else:
                    # Random center and Fixed std=exp(-1)≈0.37 for less noise 
                    logits = jnp.zeros(self.n_modes)  # Fixed uniform
                    mu = jax.random.normal(self.orig_key, (self.n_modes, self.d_latent))  # Random centers
                    log_sig = jnp.full((self.n_modes, self.d_latent), -1.0)  # Fixed std=exp(-1)≈0.37 for less noise
                log_probs = logits - logsumexp(logits)
                cats = jax.random.categorical(subkey, log_probs, shape=(batch_size,))
                mu_selected = mu[cats]
                sig = jnp.exp(log_sig[cats])
            else:
                if self.train_prior:
                    mu_selected = jnp.tile(self.params['prior']['mu'], (batch_size, 1))
                    sig = jnp.tile(jnp.exp(self.params['prior']['log_sig']), (batch_size, 1))
                else:
                    # Fix normal distribution at mode 1
                    mu_selected = jnp.zeros((batch_size, self.d_latent))
                    sig = jnp.ones((batch_size, self.d_latent))
            if self.use_prior == 1:
                eps = jax.random.normal(subkey, (batch_size, self.d_latent))
            else:  # uniform
                u = jax.random.uniform(subkey, (batch_size, self.d_latent))
                eps = 2 * u - 1
            z = mu_selected + sig * eps
            return z, log_det
        elif self.use_prior == 3:  # beta
            if self.n_modes > 1:
                if self.train_prior:
                    logits = self.params['prior']['logits']
                    log_alpha = self.params['prior']['log_alpha']
                    log_beta = self.params['prior']['log_beta']
                else:
                    # (\alpha, beta) are sampled uniformly from ~[0.5, 5],
                    logits = jnp.zeros(self.n_modes)  # Fixed uniform
                    key1, key2 = jax.random.split(self.orig_key)
                    alpha = 0.5 + jax.random.uniform(key1, shape=(self.n_modes, self.d_latent)) * 4.5  # ~0.5 to 5
                    beta_ = 0.5 + jax.random.uniform(key2, shape=(self.n_modes, self.d_latent)) * 4.5  # Diverse shapes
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
                    # Beta(0.5, 0.5) fixed
                    alpha_selected = jnp.zeros((batch_size, self.d_latent)) + 0.5  # Fixed alpha=0.5
                    beta_selected = jnp.zeros((batch_size, self.d_latent)) + 0.5  # Fixed beta=0.5
            z = jax.random.beta(subkey, alpha_selected, beta_selected)
            return z, log_det

    def get_pi_z(self, z):
        h = jnp.tanh(jnp.matmul(z, self.params['attn']['W1']) + self.params['attn']['b1'])
        logits = jnp.matmul(h, self.params['attn']['W2']) + self.params['attn']['b2']
        pi = jax.nn.softmax(logits, axis=-1)
        return pi

    def get_theta(self, z, batch_size=None):
        if batch_size is None:
            batch_size = z.shape[0]
        if self.use_prior <= 0:
            if self.train_prior:
                # Sample from learned GMM for p(theta)
                if self.n_modes > 1:
                    logits = self.params['prior_theta']['logits']
                    mu = self.params['prior_theta']['mu']
                    log_sig = self.params['prior_theta']['log_sig']
                    log_probs = logits - logsumexp(logits)
                    cats = jax.random.categorical(self._key, log_probs, shape=(batch_size,))
                    mu_selected = mu[cats]
                    sig = jnp.exp(log_sig[cats])
                else:
                    mu_selected = jnp.tile(self.params['prior_theta']['mu'], (batch_size, 1))
                    sig = jnp.tile(jnp.exp(self.params['prior_theta']['log_sig']), (batch_size, 1))
                eps = jax.random.normal(self._key, (batch_size, self.num_pqc_params))
                theta = mu_selected + sig * eps
            else:
                if self.N_experts > 1:
                    # Sample from experts with learned logits
                    logits = self.params['expert_logits']
                    log_probs = logits - logsumexp(logits)
                    cats = jax.random.categorical(self._key, log_probs, shape=(batch_size,))
                    theta = jnp.stack(self.params['experts'], axis=0)[cats]
                else:
                    theta = self.params['experts'][0][None, :].repeat(batch_size, axis=0)
            return theta
        
        # Original with prior
        if self.N_experts > 1:
            pi = self.get_pi_z(z)
            # Compute theta from each expert MLP, then blend
            thetas = jnp.stack([mlp(z, exp_params, self.mlp_hidden, self.activ) for exp_params in self.params['experts']], axis=1)
            theta = jnp.einsum('bi,bij->bj', pi, thetas)
        else:
            # Single MLP
            theta = mlp(z, self.params['experts'][0], self.mlp_hidden, self.activ)
        return theta

    def get_rand_theta(self, batch_size):
        if self.n_rand_layers > 0:
            rand_theta_dim = self.n_rand_layers * 2 * (self.n_qubits + self.n_ancilla)
            if self.use_prior == -1:
                if self.n_modes > 1:
                    logits = self.prior_rand_theta['logits']
                    log_probs = logits - logsumexp(logits)
                    cats = jax.random.categorical(self._key, log_probs, shape=(batch_size,))
                    mu_selected = self.prior_rand_theta['mu'][cats]
                    sig_selected = jnp.exp(self.prior_rand_theta['log_sig'][cats])
                else:
                    mu_selected = jnp.tile(self.prior_rand_theta['mu'], (batch_size, 1))
                    sig_selected = jnp.tile(jnp.exp(self.prior_rand_theta['log_sig']), (batch_size, 1))
                eps = jax.random.normal(self._key, (batch_size, rand_theta_dim))
                rand_theta = mu_selected + sig_selected * eps
            else:
                rand_theta = jax.random.normal(self.orig_key, (batch_size, rand_theta_dim)) * 0.1
            return rand_theta
    
    def generate_rhos(self, batch_size, n_shots = -1):
        z, log_det = self.sample_z(batch_size)
        theta = self.get_theta(z, batch_size)
        rand_theta = self.get_rand_theta(batch_size)
        if False and n_shots > 0:
            wf = hea_pqc_combine(None, theta, rand_theta, self.n_qubits, self.n_ancilla, self.n_layers, self.n_rand_layers)
            # Finite shots: Vectorized sampling
            probs = jnp.abs(wf)**2  # [batch, 2**n_tot]
            
            # Sample n_shots outcomes per wf (vectorized)
            keys = jax.random.split(jax.random.PRNGKey(0), batch_size)
            def sample_single(key, prob):
                outcomes = jax.random.choice(key, jnp.arange(prob.shape[0]), shape=(n_shots,), p=prob)
                hist = jnp.bincount(outcomes, length=2**(self.n_qubits + self.n_ancilla)) / n_shots  # Hist over full space
                # Project to system by summing over ancilla bins
                hist_sys = jnp.sum(hist.reshape(2**self.n_qubits, 2**self.n_ancilla), axis=1)  # Diagonal approx for rho
                rho_diag = jnp.diag(hist_sys)  # Approximate diagonal rho (off-diag zero for basic impl)
                return rho_diag
            
            rhos = jax.vmap(sample_single)(keys, probs)  # [batch, 2**n_qubits, 2**n_qubits]
            return rhos
        else:
            rhos = hea_pqc(None, theta, rand_theta, self.n_qubits, self.n_ancilla, self.n_layers, self.n_rand_layers)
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
            n_shots = -1, 
            lambda_flow_reg = 0.01
    ):
        old_params = self.params
        self.params = params
        gen_rhos, log_det = self.generate_rhos(batch_size, n_shots)
        
        if metric == 'superfidelity' or metric == 'fidelity':
            if self.n_ancilla == 0:
                # State vectors case
                w1_loss = wass_distance_ott(gen_rhos, target_rhos)
            else:
                if metric == 'fidelity':
                    w1_loss = wass_distance_density_ott_uhlmann_fidelity(gen_rhos, target_rhos)
                else:
                    w1_loss = wass_distance_density_ott_super(gen_rhos, target_rhos)
        elif metric == 'shadows_kernel':
            # gen_rhos and target_rhos should be ClassicalShadow objects
            # we only need to convert gen_rhos here
            keys = jax.random.split(jax.random.PRNGKey(epoch), batch_size)
            tau = 1.0
            gamma = 1.0
            gen_shadows = generate_classical_sk_vmap_rho(keys, n_shots, gen_rhos, tau, gamma)
            w1_loss = wass_distance_density_ott_sk(gen_shadows, target_rhos)
        else:
            raise NotImplementedError(f"Metric {metric} is not implemented.")
        
        # Anneal lambdas (linear decay to 0.1*base by end)
        anneal_factor = 1 - (epoch / max_epochs) * 0.9
        lambda_prior = lambda_prior_base * anneal_factor
        lambda_expert = lambda_expert_base * anneal_factor

        # Entropy reg (if multi-mode and training prior)
        prior_reg = 0.0
        if self.n_modes > 1 and self.use_prior > 0 and self.train_prior and lambda_prior > 0.0:
            logits = self.params['prior']['logits']
            probs = jax.nn.softmax(logits)
            # uniform = jnp.ones(self.n_modes) / self.n_modes
            # prior_reg = jnp.sum(uniform * jnp.log(uniform / (probs + 1e-10)))  # KL(uniform || probs)
            prior_reg = -jnp.sum(probs * jnp.log(probs + 1e-10))  # Negative entropy (maximize diversity)
        
        expert_reg = 0.0
        if self.N_experts > 1 and lambda_expert > 0.0:
            z, _ = self.sample_z(batch_size)
            pi = self.get_pi_z(z)
            # uniform_pi = jnp.ones_like(pi) / self.N_experts
            # expert_reg = jnp.mean(jnp.sum(uniform_pi * jnp.log(uniform_pi / (pi + 1e-10)), axis=-1))  # KL(uniform || pi)
            expert_reg = -jnp.mean(jnp.sum(pi * jnp.log(pi + 1e-10), axis=-1))  # Max avg entropy for experts
        
        loss = w1_loss + lambda_prior * prior_reg + lambda_expert * expert_reg

        if log_det is not None: # We use density flow here and add log-det to span the density of z
            density_reg = -jnp.mean(log_det) / self.d_latent
            loss = loss + lambda_flow_reg * density_reg
        self.params = old_params
        return loss

