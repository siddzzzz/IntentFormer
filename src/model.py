import math
import random
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint


class CausalSelfAttention(nn.Module):
    """Standard causal multi-head self-attention with upper-triangular masking."""

    def __init__(self, d_model=256, n_heads=8, seq_len=256, dropout=0.1):
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.seq_len = seq_len

        # Projections
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)

        # Causal mask (lower triangular)
        # Register as buffer so it moves with the model to devices
        self.register_buffer(
            "bias",
            torch.tril(torch.ones(seq_len, seq_len)).view(1, 1, seq_len, seq_len),
        )
        self.last_alpha_goal = None

    def forward(self, x):
        B, N, d = x.shape

        # Compute Q, K, V
        q = self.q_proj(x).view(B, N, self.n_heads, self.d_head).transpose(1, 2)
        k = self.k_proj(x).view(B, N, self.n_heads, self.d_head).transpose(1, 2)
        v = self.v_proj(x).view(B, N, self.n_heads, self.d_head).transpose(1, 2)

        # Fused Flash/SDPA causal self-attention (saves VRAM & boosts T4/L4/A100 throughput)
        dropout_p = self.attn_dropout.p if self.training else 0.0
        out = F.scaled_dot_product_attention(q, k, v, dropout_p=dropout_p, is_causal=True)
        out = out.transpose(1, 2).contiguous().view(B, N, d)

        # Projection and residual dropout
        out = self.resid_dropout(self.out_proj(out))
        return out


class IntentGuidedSelfAttention(nn.Module):
    """Causal self-attention augmented with a goal key-value slot and log-gate decay.

    Supports both the mathematically principled log-gate formulation
    (``decay_mode="log_gate"``):
        S_tilde_goal = S_goal + log(gamma) + M_g
    which guarantees strict monotonicity wrt gamma regardless of the sign of S_goal
    and exact zero attention (alpha_goal == 0) when gamma == 0, as well as the legacy
    multiplicative formulation (``decay_mode="legacy_mul"``) for loading older
    checkpoints.
    """

    VALID_DECAY_MODES = ("log_gate", "legacy_mul")
    VALID_SCHEDULES = ("linear", "constant", "cosine", "increasing", "learned", "none")

    def __init__(
        self,
        d_model=256,
        n_heads=8,
        seq_len=256,
        prompt_len=128,
        decay_horizon=128,
        dropout=0.1,
        decay_mode="log_gate",
        decay_schedule="linear",
    ):
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        assert decay_mode in self.VALID_DECAY_MODES, f"Invalid decay_mode: {decay_mode}"
        assert decay_schedule in self.VALID_SCHEDULES, f"Invalid decay_schedule: {decay_schedule}"

        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.seq_len = seq_len
        self.prompt_len = prompt_len
        self.decay_horizon = decay_horizon
        self.decay_mode = decay_mode
        self.decay_schedule = decay_schedule

        # Standard projections
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

        # Goal projections (specialized subspace)
        self.k_goal_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_goal_proj = nn.Linear(d_model, d_model, bias=False)

        if self.decay_schedule == "learned":
            self.gate_proj = nn.Linear(d_model, 1, bias=True)

        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)

        # Causal mask (lower triangular)
        self.register_buffer(
            "bias",
            torch.tril(torch.ones(seq_len, seq_len)).view(1, 1, seq_len, seq_len),
        )

        # Legacy static buffers retained for backward-compatible state_dict loading
        goal_mask = torch.zeros(seq_len, 1)
        goal_mask[: max(0, self.prompt_len - 1), 0] = float("-inf")
        self.register_buffer("goal_mask", goal_mask.view(1, 1, seq_len, 1))

        gamma = torch.zeros(seq_len, 1)
        for i in range(seq_len):
            if i >= self.prompt_len - 1:
                t = i - (self.prompt_len - 1) + 1
                if self.decay_horizon is not None and self.decay_horizon > 0:
                    gamma[i, 0] = max(0.0, 1.0 - t / self.decay_horizon)
                else:
                    gamma[i, 0] = 1.0
            else:
                gamma[i, 0] = 0.0
        self.register_buffer("gamma", gamma.view(1, 1, seq_len, 1))
        self.last_alpha_goal = None

    def _compute_schedule_and_mask(self, x, N, prompt_len, device, dtype):
        """Returns active prompt mask M_g (float '-inf' on masked prefix) and gamma in [0, 1]."""
        p_len = self.prompt_len if prompt_len is None else int(prompt_len)
        p_len = max(1, min(p_len, N))

        # 0-based position p_len - 1 predicts the first response token (index p_len).
        # All positions i < p_len - 1 predict prompt tokens and are masked out.
        pos_idx = torch.arange(N, device=device, dtype=torch.float32)
        active = pos_idx >= float(p_len - 1)
        mask_vec = torch.where(
            active,
            torch.zeros(N, device=device, dtype=dtype),
            torch.full((N,), float("-inf"), device=device, dtype=dtype),
        ).view(1, 1, N, 1)

        if self.decay_schedule == "learned":
            # Sigmoid gate conditioned on current hidden states: (B, N, 1) -> (B, 1, N, 1)
            raw_gamma = torch.sigmoid(self.gate_proj(x)).clamp(min=1e-6, max=1.0)
            gamma = raw_gamma.unsqueeze(1)  # (B, 1, N, 1)
            gamma = gamma * active.view(1, 1, N, 1).to(gamma.dtype)
            return mask_vec, gamma.to(dtype)

        # Deterministic step-based schedules: t = 0 at first generated token (pos p_len - 1)
        t = (pos_idx - float(p_len - 1)).clamp(min=0.0)
        H = float(self.decay_horizon) if (self.decay_horizon is not None and self.decay_horizon > 0) else 0.0

        if self.decay_schedule == "linear":
            if H > 0.0:
                gamma_1d = (1.0 - t / H).clamp(min=0.0, max=1.0)
            else:
                gamma_1d = torch.ones_like(t)
        elif self.decay_schedule == "cosine":
            if H > 0.0:
                clipped = (t / H).clamp(min=0.0, max=1.0)
                gamma_1d = 0.5 * (1.0 + torch.cos(math.pi * clipped))
                gamma_1d = torch.where(t >= H, torch.zeros_like(gamma_1d), gamma_1d)
            else:
                gamma_1d = torch.ones_like(t)
        elif self.decay_schedule == "constant":
            gamma_1d = torch.ones_like(t)
        elif self.decay_schedule == "increasing":
            if H > 0.0:
                gamma_1d = ((t + 1.0) / H).clamp(min=1.0 / H, max=1.0)
            else:
                gamma_1d = torch.ones_like(t)
        elif self.decay_schedule == "none":
            gamma_1d = torch.zeros_like(t)
        else:
            raise ValueError(f"Unsupported decay_schedule: {self.decay_schedule}")

        gamma_1d = torch.where(active, gamma_1d, torch.zeros_like(gamma_1d))
        gamma = gamma_1d.to(dtype).view(1, 1, N, 1)
        return mask_vec, gamma

    def forward(self, x, goal=None, prompt_len=None, goal_attn_scale=None, clamp_alpha_goal=None):
        """
        Args:
            x: shape (B, N, d_model)
            goal: shape (B, d_model) or None
            prompt_len: optional dynamic prompt length override
            goal_attn_scale: optional multiplicative scalar on post-softmax goal attention
                (0.0 disables goal attention identically with token renormalization)
            clamp_alpha_goal: optional target constant probability mass in [0, 1] assigned
                to active goal positions for causal clamping interventions
        """
        B, N, d = x.shape

        # Compute Q, K, V
        q = self.q_proj(x).view(B, N, self.n_heads, self.d_head).transpose(1, 2)
        k = self.k_proj(x).view(B, N, self.n_heads, self.d_head).transpose(1, 2)
        v = self.v_proj(x).view(B, N, self.n_heads, self.d_head).transpose(1, 2)

        if goal is not None:
            # Compute token attention scores only when augmenting with the goal slot
            s_tokens = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_head)
            s_tokens = s_tokens.masked_fill(self.bias[:, :, :N, :N] == 0, float("-inf"))

            k_g = self.k_goal_proj(goal).view(B, self.n_heads, 1, self.d_head)
            v_g = self.v_goal_proj(goal).view(B, self.n_heads, 1, self.d_head)

            s_goal = torch.matmul(q, k_g.transpose(-2, -1)) / math.sqrt(self.d_head)

            if self.decay_mode == "legacy_mul" and prompt_len is None and self.decay_schedule == "linear":
                gamma = self.gamma[:, :, :N, :]
                mask_vec = self.goal_mask[:, :, :N, :]
                s_goal = s_goal * gamma + mask_vec
            else:
                mask_vec, gamma = self._compute_schedule_and_mask(x, N, prompt_len, x.device, s_goal.dtype)
                if self.decay_mode == "legacy_mul":
                    s_goal = s_goal * gamma + mask_vec
                else:
                    # Log-gate additive bias: log(0) -> -inf => exact zero attention after softmax
                    log_gamma = torch.where(
                        gamma > 0.0,
                        torch.log(gamma.clamp_min(1e-12)),
                        torch.full_like(gamma, float("-inf")),
                    )
                    s_goal = s_goal + log_gamma + mask_vec

            scores = torch.cat([s_tokens, s_goal], dim=-1)  # (B, n_heads, N, N + 1)
            weights = F.softmax(scores, dim=-1)

            alpha_tokens = weights[..., :N]
            alpha_goal = weights[..., N:]

            # Optional causal clamping interventions on post-softmax attention mass
            if clamp_alpha_goal is not None:
                c_val = max(0.0, min(1.0, float(clamp_alpha_goal)))
                active_mask = (mask_vec > float("-inf")).to(alpha_goal.dtype)  # (1, 1, N, 1)
                new_goal = active_mask * c_val
                token_sum = alpha_tokens.sum(dim=-1, keepdim=True).clamp_min(1e-12)
                alpha_tokens = torch.where(
                    active_mask > 0.0,
                    alpha_tokens * ((1.0 - c_val) / token_sum),
                    alpha_tokens,
                )
                alpha_goal = new_goal
            elif goal_attn_scale is not None:
                scale = float(goal_attn_scale)
                new_goal = (alpha_goal * scale).clamp(0.0, 1.0)
                token_sum = alpha_tokens.sum(dim=-1, keepdim=True).clamp_min(1e-12)
                alpha_tokens = alpha_tokens * ((1.0 - new_goal) / token_sum)
                alpha_goal = new_goal

            self.last_alpha_goal = alpha_goal.detach()

            alpha_tokens = self.attn_dropout(alpha_tokens)
            alpha_goal = self.attn_dropout(alpha_goal)

            out = torch.matmul(alpha_tokens, v) + alpha_goal * v_g
        else:
            # Fast fused SDPA path when goal slot is disabled (Pass 1 & prompt encoding)
            dropout_p = self.attn_dropout.p if self.training else 0.0
            out = F.scaled_dot_product_attention(q, k, v, dropout_p=dropout_p, is_causal=True)
            self.last_alpha_goal = None

        out = out.transpose(1, 2).contiguous().view(B, N, d)
        out = self.resid_dropout(self.out_proj(out))
        return out


class MLP(nn.Module):
    def __init__(self, d_model=256, d_ff=1024, dropout=0.1):
        super().__init__()
        self.c_fc = nn.Linear(d_model, d_ff, bias=True)
        self.gelu = nn.GELU()
        self.c_proj = nn.Linear(d_ff, d_model, bias=True)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        x = self.c_fc(x)
        x = self.gelu(x)
        x = self.c_proj(x)
        x = self.dropout(x)
        return x


class TransformerBlock(nn.Module):
    def __init__(
        self,
        d_model=256,
        n_heads=8,
        seq_len=256,
        prompt_len=128,
        decay_horizon=128,
        dropout=0.1,
        use_intent=False,
        decay_mode="log_gate",
        decay_schedule="linear",
    ):
        super().__init__()
        self.use_intent = use_intent
        self.ln_1 = nn.LayerNorm(d_model)

        if use_intent:
            self.attn = IntentGuidedSelfAttention(
                d_model=d_model,
                n_heads=n_heads,
                seq_len=seq_len,
                prompt_len=prompt_len,
                decay_horizon=decay_horizon,
                dropout=dropout,
                decay_mode=decay_mode,
                decay_schedule=decay_schedule,
            )
        else:
            self.attn = CausalSelfAttention(
                d_model=d_model, n_heads=n_heads, seq_len=seq_len, dropout=dropout
            )

        self.ln_2 = nn.LayerNorm(d_model)
        self.mlp = MLP(d_model=d_model, d_ff=d_model * 4, dropout=dropout)

    def forward(self, x, goal=None, prompt_len=None, goal_attn_scale=None, clamp_alpha_goal=None):
        if self.use_intent:
            x = x + self.attn(
                self.ln_1(x),
                goal=goal,
                prompt_len=prompt_len,
                goal_attn_scale=goal_attn_scale,
                clamp_alpha_goal=clamp_alpha_goal,
            )
        else:
            x = x + self.attn(self.ln_1(x))

        x = x + self.mlp(self.ln_2(x))
        return x


class GoalPredictor(nn.Module):
    """Deterministic MLP mapping pooled prompt representations to a continuous goal vector."""

    def __init__(self, d_model=256, d_ff=1024, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
        )

    def forward(self, x):
        return self.net(x)

    def compute_loss(self, h_pool, target_goal):
        pred = self.forward(h_pool)
        mse = F.mse_loss(pred, target_goal)
        return pred, {"loss": mse, "mse": mse, "kl_loss": mse.new_zeros(())}


class MDNGoalPredictor(nn.Module):
    """Mixture Density Network predictor modeling multimodal distributions p(g* | prompt)."""

    def __init__(self, d_model=256, d_ff=1024, num_modes=4, dropout=0.1):
        super().__init__()
        self.d_model = d_model
        self.num_modes = num_modes
        self.trunk = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.GELU(),
        )
        self.logits_head = nn.Linear(d_model, num_modes)
        self.means_head = nn.Linear(d_model, num_modes * d_model)
        self.log_std_head = nn.Linear(d_model, num_modes)

    def forward_params(self, h_pool):
        B = h_pool.size(0)
        h = self.trunk(h_pool)
        pi_logits = self.logits_head(h)  # (B, K)
        mu = self.means_head(h).view(B, self.num_modes, self.d_model)  # (B, K, d)
        log_sigma = self.log_std_head(h).clamp(-3.0, 1.0)  # (B, K)
        return pi_logits, mu, log_sigma

    def predict(self, h_pool, mode="sample"):
        pi_logits, mu, _ = self.forward_params(h_pool)
        probs = F.softmax(pi_logits, dim=-1)  # (B, K)
        if mode == "mean":
            return (probs.unsqueeze(-1) * mu).sum(dim=1)
        elif mode == "argmax":
            idx = probs.argmax(dim=-1)
            return mu[torch.arange(mu.size(0), device=mu.device), idx]
        elif mode == "sample":
            idx = torch.multinomial(probs, num_samples=1).squeeze(-1)
            return mu[torch.arange(mu.size(0), device=mu.device), idx]
        else:
            raise ValueError(f"Unknown MDN inference mode: {mode}")

    def forward(self, h_pool, mode="sample"):
        return self.predict(h_pool, mode=mode)

    def compute_loss(self, h_pool, target_goal, mode="sample"):
        pi_logits, mu, log_sigma = self.forward_params(h_pool)
        # Compute Gaussian log-likelihood in float32 for mixed-precision stability
        tgt = target_goal.float().unsqueeze(1)  # (B, 1, d)
        mu_f = mu.float()
        log_s = log_sigma.float().unsqueeze(-1)  # (B, K, 1)
        inv_var = torch.exp(-2.0 * log_s)

        # Average over feature dimension so loss scale is comparable to MSE
        sq_err = (tgt - mu_f) ** 2  # (B, K, d)
        log_prob_per_mode = -0.5 * (sq_err * inv_var + 2.0 * log_s + math.log(2.0 * math.pi)).mean(dim=-1)  # (B, K)
        log_pi = F.log_softmax(pi_logits.float(), dim=-1)
        log_mix = torch.logsumexp(log_pi + log_prob_per_mode, dim=-1)
        nll = -log_mix.mean()

        probs = log_pi.exp()
        entropy = -(probs * log_pi).sum(dim=-1).mean()
        loss = nll - 0.01 * entropy

        mean_pred = (probs.unsqueeze(-1) * mu_f).sum(dim=1).to(h_pool.dtype)
        best_of_k_mse = sq_err.mean(dim=-1).min(dim=-1).values.mean().to(h_pool.dtype)
        pred = self.predict(h_pool, mode=mode)
        return pred, {
            "loss": loss.to(h_pool.dtype),
            "mse": best_of_k_mse,
            "mean_mse": F.mse_loss(mean_pred, target_goal),
            "kl_loss": loss.new_zeros(()).to(h_pool.dtype),
        }


class CVAEGoalPredictor(nn.Module):
    """Conditional VAE goal predictor modeling stochastic multimodal future trajectories."""

    def __init__(self, d_model=256, d_ff=1024, latent_dim=128, dropout=0.1):
        super().__init__()
        self.d_model = d_model
        self.latent_dim = latent_dim
        self.prior_net = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, 2 * latent_dim),
        )
        self.post_net = nn.Sequential(
            nn.Linear(2 * d_model, d_ff // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff // 2, 2 * latent_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(d_model + latent_dim, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
        )

    def _split_stats(self, out):
        mu, logvar = out.chunk(2, dim=-1)
        return mu, logvar.clamp(-6.0, 2.0)

    def forward(self, h_pool, mode="sample"):
        mu_p, logvar_p = self._split_stats(self.prior_net(h_pool))
        if mode == "mean":
            z = mu_p
        else:
            std = torch.exp(0.5 * logvar_p)
            z = mu_p + std * torch.randn_like(std)
        return self.decoder(torch.cat([h_pool, z], dim=-1))

    def compute_loss(self, h_pool, target_goal, kl_weight=0.1, mode="sample"):
        mu_p, logvar_p = self._split_stats(self.prior_net(h_pool))
        mu_q, logvar_q = self._split_stats(self.post_net(torch.cat([h_pool, target_goal], dim=-1)))
        std_q = torch.exp(0.5 * logvar_q)
        z = mu_q + std_q * torch.randn_like(std_q)
        recon = self.decoder(torch.cat([h_pool, z], dim=-1))
        mse = F.mse_loss(recon, target_goal)

        # KL(q || p) computed in fp32 with 0.02 free-bits per latent dim
        kl_elem = 0.5 * (
            logvar_p.float() - logvar_q.float()
            + (logvar_q.float().exp() + (mu_q.float() - mu_p.float()) ** 2) / logvar_p.float().exp().clamp_min(1e-8)
            - 1.0
        )
        kl = kl_elem.clamp(min=0.02).mean()
        total = mse + kl_weight * kl.to(h_pool.dtype)
        return recon, {"loss": total, "mse": mse, "kl_loss": kl.to(h_pool.dtype)}


class BaseGPTBackbone(nn.Module):
    """Shared explicit initialization and checkpointing utilities per explicit N(0, 0.02)."""

    def _apply_explicit_init(self, n_layers):
        self.apply(self._init_weights)
        for pn, p in self.named_parameters():
            if pn.endswith("out_proj.weight") or pn.endswith("c_proj.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * n_layers))

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    def gradient_checkpointing_enable(self):
        self.gradient_checkpointing = True

    def gradient_checkpointing_disable(self):
        self.gradient_checkpointing = False


class BaselineTransformer(BaseGPTBackbone):
    def __init__(self, vocab_size, d_model=256, n_heads=8, seq_len=256, n_layers=6, dropout=0.1):
        super().__init__()
        self.seq_len = seq_len
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_layers = n_layers

        self.wte = nn.Embedding(vocab_size, d_model)
        self.wpe = nn.Embedding(seq_len, d_model)
        self.drop = nn.Dropout(dropout)

        self.blocks = nn.ModuleList(
            [
                TransformerBlock(
                    d_model=d_model, n_heads=n_heads, seq_len=seq_len, dropout=dropout, use_intent=False
                )
                for _ in range(n_layers)
            ]
        )

        self.ln_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.wte.weight

        self._apply_explicit_init(n_layers)
        self.gradient_checkpointing = False

    def forward(self, input_ids, attention_mask=None, return_hidden=False):
        B, N = input_ids.shape
        assert N <= self.seq_len, f"Cannot forward sequence of length {N}, maximum length is {self.seq_len}"

        device = input_ids.device
        pos = torch.arange(0, N, dtype=torch.long, device=device).unsqueeze(0)

        x = self.wte(input_ids) + self.wpe(pos)
        x = self.drop(x)

        for block in self.blocks:
            if self.gradient_checkpointing and self.training:
                x = torch.utils.checkpoint.checkpoint(block, x, use_reentrant=False)
            else:
                x = block(x)

        x = self.ln_f(x)
        logits = self.lm_head(x)
        if return_hidden:
            return logits, x
        return logits, None


class IntentFormer(BaseGPTBackbone):
    VALID_TARGETS = ("last_token", "mean_completion", "multi_anchor")
    VALID_PREDICTORS = ("mlp", "mdn", "cvae")

    def __init__(
        self,
        vocab_size,
        d_model=256,
        n_heads=8,
        seq_len=256,
        prompt_len=128,
        decay_horizon=128,
        n_layers=6,
        dropout=0.1,
        decay_mode="log_gate",
        decay_schedule="linear",
        goal_target="last_token",
        goal_predictor_type="mlp",
        num_goal_modes=4,
        goal_layers="all",
        num_anchors=4,
    ):
        super().__init__()
        assert goal_target in self.VALID_TARGETS, f"Invalid goal_target: {goal_target}"
        assert goal_predictor_type in self.VALID_PREDICTORS, f"Invalid goal_predictor_type: {goal_predictor_type}"

        self.seq_len = seq_len
        self.prompt_len = prompt_len
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_layers = n_layers
        self.decay_mode = decay_mode
        self.decay_schedule = decay_schedule
        self.goal_target = goal_target
        self.goal_predictor_type = goal_predictor_type
        self.num_anchors = num_anchors

        if goal_layers == "all":
            self.goal_layer_indices = list(range(n_layers))
        elif goal_layers == "late":
            k_late = max(1, n_layers // 3)
            self.goal_layer_indices = list(range(n_layers - k_late, n_layers))
        elif isinstance(goal_layers, (list, tuple, set)):
            self.goal_layer_indices = sorted(list(goal_layers))
        else:
            raise ValueError(f"Unsupported goal_layers: {goal_layers}")

        self.wte = nn.Embedding(vocab_size, d_model)
        self.wpe = nn.Embedding(seq_len, d_model)
        self.drop = nn.Dropout(dropout)

        goal_layer_set = set(self.goal_layer_indices)
        self.blocks = nn.ModuleList(
            [
                TransformerBlock(
                    d_model=d_model,
                    n_heads=n_heads,
                    seq_len=seq_len,
                    prompt_len=prompt_len,
                    decay_horizon=decay_horizon,
                    dropout=dropout,
                    use_intent=(i in goal_layer_set),
                    decay_mode=decay_mode,
                    decay_schedule=decay_schedule,
                )
                for i in range(n_layers)
            ]
        )

        self.ln_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

        if goal_predictor_type == "mlp":
            self.goal_predictor = GoalPredictor(d_model=d_model, d_ff=d_model * 4, dropout=dropout)
        elif goal_predictor_type == "mdn":
            self.goal_predictor = MDNGoalPredictor(
                d_model=d_model, d_ff=d_model * 4, num_modes=num_goal_modes, dropout=dropout
            )
        else:
            self.goal_predictor = CVAEGoalPredictor(
                d_model=d_model, d_ff=d_model * 4, latent_dim=min(128, d_model // 2), dropout=dropout
            )

        # Weight tying
        self.lm_head.weight = self.wte.weight

        self._apply_explicit_init(n_layers)
        self.gradient_checkpointing = False

    def count_parameters_breakdown(self):
        """Returns exact non-tied parameter counts broken down by architectural role."""
        total = sum(p.numel() for p in self.parameters())
        predictor = sum(p.numel() for p in self.goal_predictor.parameters())
        goal_kv = sum(
            p.numel()
            for n, p in self.named_parameters()
            if "k_goal_proj" in n or "v_goal_proj" in n or "gate_proj" in n
        )
        backbone = total - predictor - goal_kv
        return {
            "total_params": total,
            "backbone_params": backbone,
            "goal_predictor_params": predictor,
            "goal_kv_proj_params": goal_kv,
        }

    def forward_prompt_only(self, input_ids_prompt, mode="sample"):
        """Runs only the prompt portion to extract the predicted goal vector."""
        B, N_p = input_ids_prompt.shape
        device = input_ids_prompt.device

        pos = torch.arange(0, N_p, dtype=torch.long, device=device).unsqueeze(0)
        x = self.wte(input_ids_prompt) + self.wpe(pos)
        x = self.drop(x)

        for block in self.blocks:
            if self.gradient_checkpointing and self.training:
                x = torch.utils.checkpoint.checkpoint(block, x, None, None, None, None, use_reentrant=False)
            else:
                x = block(x, goal=None)

        x = self.ln_f(x)
        h_prompt_pool = x.mean(dim=1)
        if self.goal_predictor_type == "mlp":
            return self.goal_predictor(h_prompt_pool)
        return self.goal_predictor(h_prompt_pool, mode=mode)

    @staticmethod
    def _masked_mean(x_causal, mask_1d):
        """Static-shape masked mean over sequence dimension (dim=1) to avoid Dynamo slice recompiles."""
        w = mask_1d.view(1, -1, 1).to(x_causal.dtype)
        return (x_causal * w).sum(dim=1) / w.sum(dim=1).clamp_min(1.0)

    def _extract_target(self, x_causal, p_len):
        N = x_causal.size(1)
        if self.goal_target == "last_token":
            return x_causal[:, -1, :].detach()
        elif self.goal_target in ("mean_completion", "multi_anchor"):
            if p_len < N:
                pos = torch.arange(N, device=x_causal.device)
                comp_mask = pos >= p_len
                return self._masked_mean(x_causal, comp_mask).detach()
            return x_causal[:, -1, :].detach()
        raise ValueError(f"Unsupported goal_target: {self.goal_target}")

    def _compute_predictor_and_loss(self, x_causal, p_len, goal_mode="sample", kl_weight=0.1):
        N = x_causal.size(1)
        pos = torch.arange(N, device=x_causal.device)
        prompt_mask = pos < p_len
        h_prompt_pool = self._masked_mean(x_causal, prompt_mask)
        target_goal = self._extract_target(x_causal, p_len)

        def _run_one(hp, tgt):
            if self.goal_predictor_type == "cvae":
                return self.goal_predictor.compute_loss(hp, tgt, kl_weight=kl_weight, mode=goal_mode)
            elif self.goal_predictor_type == "mdn":
                return self.goal_predictor.compute_loss(hp, tgt, mode=goal_mode)
            return self.goal_predictor.compute_loss(hp, tgt)

        predicted_goal, loss_info = _run_one(h_prompt_pool, target_goal)

        if self.goal_target == "multi_anchor" and N >= 48:
            anchor_losses = [loss_info["loss"]]
            anchor_mses = [loss_info["mse"]]
            for _ in range(max(1, self.num_anchors - 1)):
                a = random.randint(16, max(16, N - 32))
                max_h = max(16, N - a)
                h = random.randint(16, max_h) if max_h > 16 else max_h
                hp_a = self._masked_mean(x_causal, pos < a)
                tgt_a = self._masked_mean(x_causal, (pos >= a) & (pos < (a + h))).detach()
                _, info_a = _run_one(hp_a, tgt_a)
                anchor_losses.append(info_a["loss"])
                anchor_mses.append(info_a["mse"])
            loss_info["loss"] = torch.stack(anchor_losses).mean()
            loss_info["mse"] = torch.stack(anchor_mses).mean()

        return predicted_goal, target_goal, loss_info

    def forward(
        self,
        input_ids,
        attention_mask=None,
        goal=None,
        prompt_len=None,
        active_layers=None,
        use_oracle_goal=False,
        goal_mode="sample",
        kl_weight=0.1,
        goal_attn_scale=None,
        clamp_alpha_goal=None,
    ):
        B, N = input_ids.shape

        if goal is None:
            logits_causal, x_causal = self.forward_with_goal(
                input_ids, goal=None, prompt_len=prompt_len, active_layers=active_layers
            )

            if prompt_len is not None:
                p_len = int(prompt_len)
            elif self.training:
                upper = min(self.prompt_len, max(8, N - 16))
                lower = min(16, upper)
                p_len = random.randint(lower, upper)
            else:
                p_len = min(self.prompt_len, max(1, N - 1))

            predicted_goal, target_goal, loss_info = self._compute_predictor_and_loss(
                x_causal, p_len, goal_mode=goal_mode, kl_weight=kl_weight
            )
            pass2_goal = target_goal if use_oracle_goal else predicted_goal

            logits, _ = self.forward_with_goal(
                input_ids,
                goal=pass2_goal,
                prompt_len=p_len,
                active_layers=active_layers,
                goal_attn_scale=goal_attn_scale,
                clamp_alpha_goal=clamp_alpha_goal,
            )

            return logits, {
                "predicted_goal": predicted_goal,
                "target_goal": target_goal,
                "logits_causal": logits_causal,
                "goal_loss": loss_info["loss"],
                "goal_mse": loss_info["mse"],
                "kl_loss": loss_info["kl_loss"],
                "prompt_len": p_len,
            }
        else:
            p_len = prompt_len if prompt_len is not None else min(self.prompt_len, N)
            logits, _ = self.forward_with_goal(
                input_ids,
                goal=goal,
                prompt_len=p_len,
                active_layers=active_layers,
                goal_attn_scale=goal_attn_scale,
                clamp_alpha_goal=clamp_alpha_goal,
            )
            return logits, None

    def forward_with_goal(
        self,
        input_ids,
        goal,
        prompt_len=None,
        active_layers=None,
        goal_attn_scale=None,
        clamp_alpha_goal=None,
    ):
        B, N = input_ids.shape
        device = input_ids.device

        pos = torch.arange(0, N, dtype=torch.long, device=device).unsqueeze(0)
        x = self.wte(input_ids) + self.wpe(pos)
        x = self.drop(x)

        for i, block in enumerate(self.blocks):
            g = goal if (active_layers is None or i in active_layers) else None
            if self.gradient_checkpointing and self.training:
                x = torch.utils.checkpoint.checkpoint(
                    block, x, g, prompt_len, goal_attn_scale, clamp_alpha_goal, use_reentrant=False
                )
            else:
                x = block(
                    x,
                    goal=g,
                    prompt_len=prompt_len,
                    goal_attn_scale=goal_attn_scale,
                    clamp_alpha_goal=clamp_alpha_goal,
                )

        x = self.ln_f(x)
        logits = self.lm_head(x)
        return logits, x


if __name__ == "__main__":
    B, N = 4, 256
    vocab_size = 50257
    x = torch.randint(0, vocab_size, (B, N))

    model = IntentFormer(
        vocab_size=vocab_size,
        d_model=768,
        n_heads=12,
        seq_len=N,
        prompt_len=128,
        n_layers=9,
        decay_mode="log_gate",
        goal_target="mean_completion",
    )
    print("Parameter breakdown (9L all-layers):", model.count_parameters_breakdown())
    model_late = IntentFormer(
        vocab_size=vocab_size,
        d_model=768,
        n_heads=12,
        seq_len=N,
        prompt_len=128,
        n_layers=11,
        goal_layers="late",
        decay_mode="log_gate",
    )
    print("Parameter breakdown (11L late-layers):", model_late.count_parameters_breakdown())
