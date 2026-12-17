import math
import time
import random
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.model import (
    BaseGPTBackbone,
    GoalPredictor,
    TransformerBlock,
)
from src.generate import apply_repetition_penalty, sample_next_token


class PooledPromptTransformer(BaseGPTBackbone):
    """Prompt-only KV conditioning baseline trained purely with LM loss (alpha_goal = 0).

    Matches IntentFormer's exact GoalPredictor MLP and KV slot projection capacity,
    but removes all future-state target supervision (g* = h_N) to isolate whether
    future regression drives steering beyond transforming pooled prompt features.
    """

    def __init__(
        self,
        vocab_size,
        d_model=256,
        n_heads=8,
        seq_len=256,
        prompt_len=128,
        decay_horizon=128,
        n_layers=9,
        dropout=0.1,
        decay_mode="log_gate",
        decay_schedule="linear",
        goal_layers="all",
    ):
        super().__init__()
        self.seq_len = seq_len
        self.prompt_len = prompt_len
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_layers = n_layers

        if goal_layers == "all":
            self.goal_layer_indices = list(range(n_layers))
        elif goal_layers == "late":
            k_late = max(1, n_layers // 3)
            self.goal_layer_indices = list(range(n_layers - k_late, n_layers))
        else:
            self.goal_layer_indices = sorted(list(goal_layers))

        self.wte = nn.Embedding(vocab_size, d_model)
        self.wpe = nn.Embedding(seq_len, d_model)
        self.drop = nn.Dropout(dropout)

        layer_set = set(self.goal_layer_indices)
        self.blocks = nn.ModuleList(
            [
                TransformerBlock(
                    d_model=d_model,
                    n_heads=n_heads,
                    seq_len=seq_len,
                    prompt_len=prompt_len,
                    decay_horizon=decay_horizon,
                    dropout=dropout,
                    use_intent=(i in layer_set),
                    decay_mode=decay_mode,
                    decay_schedule=decay_schedule,
                )
                for i in range(n_layers)
            ]
        )

        self.ln_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.goal_predictor = GoalPredictor(d_model=d_model, d_ff=d_model * 4, dropout=dropout)

        self.lm_head.weight = self.wte.weight
        self._apply_explicit_init(n_layers)
        self.gradient_checkpointing = False

    def forward_prompt_only(self, input_ids_prompt):
        B, N_p = input_ids_prompt.shape
        device = input_ids_prompt.device
        pos = torch.arange(0, N_p, dtype=torch.long, device=device).unsqueeze(0)
        x = self.drop(self.wte(input_ids_prompt) + self.wpe(pos))
        for block in self.blocks:
            x = block(x, goal=None)
        x = self.ln_f(x)
        return self.goal_predictor(x.mean(dim=1))

    def forward_with_goal(self, input_ids, goal, prompt_len=None):
        B, N = input_ids.shape
        device = input_ids.device
        pos = torch.arange(0, N, dtype=torch.long, device=device).unsqueeze(0)
        x = self.drop(self.wte(input_ids) + self.wpe(pos))
        for block in self.blocks:
            if self.gradient_checkpointing and self.training:
                x = torch.utils.checkpoint.checkpoint(block, x, goal, prompt_len, None, None, use_reentrant=False)
            else:
                x = block(x, goal=goal, prompt_len=prompt_len)
        x = self.ln_f(x)
        return self.lm_head(x), x

    def forward(self, input_ids, goal=None, prompt_len=None):
        B, N = input_ids.shape
        if goal is None:
            if prompt_len is not None:
                p_len = int(prompt_len)
            elif self.training:
                upper = min(self.prompt_len, max(16, N - 16))
                p_len = random.randint(min(16, upper), upper)
            else:
                p_len = min(self.prompt_len, max(1, N - 1))

            prompt_ids = input_ids[:, :p_len]
            pred_goal = self.forward_prompt_only(prompt_ids)
            logits, _ = self.forward_with_goal(input_ids, goal=pred_goal, prompt_len=p_len)
            return logits, {"predicted_goal": pred_goal, "prompt_len": p_len}
        else:
            p_len = prompt_len if prompt_len is not None else min(self.prompt_len, N)
            logits, _ = self.forward_with_goal(input_ids, goal=goal, prompt_len=p_len)
            return logits, None

    def generate(self, prompt_ids, max_gen_len=128, temperature=0.7, top_k=50, repetition_penalty=1.2):
        self.eval()
        p_len = min(prompt_ids.size(1), self.seq_len - 1)
        prompt_ids = prompt_ids[:, :p_len]
        with torch.no_grad():
            goal = self.forward_prompt_only(prompt_ids)
            input_ids = prompt_ids.clone()
            response_tokens = []
            for _ in range(max_gen_len):
                if input_ids.size(1) >= self.seq_len:
                    break
                logits, _ = self.forward(input_ids, goal=goal, prompt_len=p_len)
                next_logits = apply_repetition_penalty(logits[:, -1, :], response_tokens, repetition_penalty)
                next_tok = sample_next_token(next_logits, temperature=temperature, top_k=top_k)
                input_ids = torch.cat([input_ids, next_tok], dim=1)
                response_tokens.append(next_tok.item())
        return list(prompt_ids[0].cpu().numpy()) + response_tokens


class ActivationSteeringWrapper(nn.Module):
    """Training-free ActAdd / Contrastive Activation Steering baseline on BaselineTransformer.

    Computes a prompt-anchored contrast vector at ``target_layer``:
        v_steer = h_prompt_pool^(l) - h_corpus_mean^(l)
    and adds ``+steer_alpha * v_steer`` to residual states at ``target_layer`` during decoding.
    """

    def __init__(self, baseline_model, target_layer=None, steer_alpha=1.0):
        super().__init__()
        self.baseline = baseline_model
        for p in self.baseline.parameters():
            p.requires_grad = False
        self.n_layers = len(baseline_model.blocks)
        self.d_model = baseline_model.wte.weight.shape[1]
        self.target_layer = target_layer if target_layer is not None else max(0, self.n_layers - 2)
        self.steer_alpha = steer_alpha
        self.register_buffer("corpus_mean", torch.zeros(1, self.d_model))

    def fit_corpus_mean(self, dataloader, max_batches=16, device="cpu"):
        """Estimates mean residual activation at target_layer over calibration batches."""
        self.baseline.eval()
        total = torch.zeros(1, self.d_model, device=device)
        count = 0
        with torch.no_grad():
            for b_idx, batch in enumerate(dataloader):
                if b_idx >= max_batches:
                    break
                input_ids = batch["input_ids"].to(device)
                _, acts = self._forward_up_to_layer(input_ids, self.target_layer)
                total += acts.mean(dim=(0, 1), keepdim=False).unsqueeze(0)
                count += 1
        if count > 0:
            self.corpus_mean.copy_(total / count)

    def _forward_up_to_layer(self, input_ids, layer_idx):
        B, N = input_ids.shape
        device = input_ids.device
        pos = torch.arange(0, N, dtype=torch.long, device=device).unsqueeze(0)
        x = self.baseline.drop(self.baseline.wte(input_ids) + self.baseline.wpe(pos))
        for i in range(layer_idx + 1):
            x = self.baseline.blocks[i](x)
        return None, x

    def compute_steering_vector(self, prompt_ids):
        self.baseline.eval()
        with torch.no_grad():
            _, h_layer = self._forward_up_to_layer(prompt_ids, self.target_layer)
            h_prompt = h_layer.mean(dim=1)  # (B, d_model)
            return h_prompt - self.corpus_mean.to(h_prompt.device)

    def forward_steered(self, input_ids, steer_vec, prompt_len):
        B, N = input_ids.shape
        device = input_ids.device
        pos = torch.arange(0, N, dtype=torch.long, device=device).unsqueeze(0)
        x = self.baseline.drop(self.baseline.wte(input_ids) + self.baseline.wpe(pos))

        for i, block in enumerate(self.baseline.blocks):
            x = block(x)
            if i == self.target_layer and steer_vec is not None:
                # Apply only on response-predicting positions >= prompt_len - 1
                mask = torch.zeros((1, N, 1), device=device, dtype=x.dtype)
                mask[:, max(0, prompt_len - 1):, :] = 1.0
                x = x + self.steer_alpha * steer_vec.unsqueeze(1) * mask

        x = self.baseline.ln_f(x)
        return self.baseline.lm_head(x)

    def generate(self, prompt_ids, max_gen_len=128, temperature=0.7, top_k=50, repetition_penalty=1.2):
        self.baseline.eval()
        p_len = min(prompt_ids.size(1), self.baseline.seq_len - 1)
        prompt_ids = prompt_ids[:, :p_len]
        with torch.no_grad():
            steer_vec = self.compute_steering_vector(prompt_ids)
            input_ids = prompt_ids.clone()
            response_tokens = []
            for _ in range(max_gen_len):
                if input_ids.size(1) >= self.baseline.seq_len:
                    break
                logits = self.forward_steered(input_ids, steer_vec, p_len)
                next_logits = apply_repetition_penalty(logits[:, -1, :], response_tokens, repetition_penalty)
                next_tok = sample_next_token(next_logits, temperature=temperature, top_k=top_k)
                input_ids = torch.cat([input_ids, next_tok], dim=1)
                response_tokens.append(next_tok.item())
        return list(prompt_ids[0].cpu().numpy()) + response_tokens


class DecodingGuidanceWrapper(nn.Module):
    """Training-free FUDGE / embedding-guided top-K reranking baseline on BaselineTransformer.

    At each decoding step, scores top-K next-token candidates against the prompt's semantic
    anchor and shifts candidate logits by ``guidance_beta * cos_sim``, logging added latency.
    """

    def __init__(self, baseline_model, candidate_k=24, guidance_beta=3.0):
        super().__init__()
        self.baseline = baseline_model
        for p in self.baseline.parameters():
            p.requires_grad = False
        self.candidate_k = candidate_k
        self.guidance_beta = guidance_beta

    def generate(self, prompt_ids, max_gen_len=128, temperature=0.7, top_k=50, repetition_penalty=1.2):
        self.baseline.eval()
        p_len = min(prompt_ids.size(1), self.baseline.seq_len - 1)
        prompt_ids = prompt_ids[:, :p_len]
        extra_guidance_ms = 0.0

        with torch.no_grad():
            prompt_emb = F.normalize(self.baseline.wte(prompt_ids).mean(dim=1), dim=-1)  # (1, d)
            input_ids = prompt_ids.clone()
            response_tokens = []

            for _ in range(max_gen_len):
                if input_ids.size(1) >= self.baseline.seq_len:
                    break
                logits, _ = self.baseline(input_ids)
                next_logits = apply_repetition_penalty(logits[:, -1, :], response_tokens, repetition_penalty)

                t0 = time.perf_counter()
                k_cand = min(self.candidate_k, next_logits.size(-1))
                top_vals, top_idx = torch.topk(next_logits, k_cand, dim=-1)
                cand_embs = F.normalize(self.baseline.wte(top_idx.squeeze(0)), dim=-1)  # (K, d)
                sim_scores = torch.matmul(cand_embs, prompt_emb.squeeze(0))  # (K,)
                guided_logits = next_logits.clone()
                guided_logits[0, top_idx.squeeze(0)] = top_vals.squeeze(0) + self.guidance_beta * sim_scores
                extra_guidance_ms += (time.perf_counter() - t0) * 1000.0

                next_tok = sample_next_token(guided_logits, temperature=temperature, top_k=top_k)
                input_ids = torch.cat([input_ids, next_tok], dim=1)
                response_tokens.append(next_tok.item())

        self.last_guidance_ms_per_tok = extra_guidance_ms / max(1, len(response_tokens))
        return list(prompt_ids[0].cpu().numpy()) + response_tokens


class PrefixTuningWrapper(nn.Module):
    """Unified Prefix-Tuning (P=10) / Memory-Token (P=1) wrapper over frozen BaselineTransformer."""

    def __init__(self, baseline_model, prefix_len=10):
        super().__init__()
        self.baseline = baseline_model
        for p in self.baseline.parameters():
            p.requires_grad = False

        self.prefix_len = prefix_len
        self.d_model = baseline_model.wte.weight.shape[1]
        self.n_heads = baseline_model.blocks[0].attn.n_heads
        self.d_head = self.d_model // self.n_heads
        self.n_layers = len(baseline_model.blocks)

        self.prefix_params = nn.Parameter(
            torch.randn(self.n_layers, 2, self.n_heads, prefix_len, self.d_head) * 0.02
        )

    def _prefix_attn(self, attn_module, x, pk, pv):
        B, N, d = x.shape
        q = attn_module.q_proj(x).view(B, N, self.n_heads, self.d_head).transpose(1, 2)
        k = attn_module.k_proj(x).view(B, N, self.n_heads, self.d_head).transpose(1, 2)
        v = attn_module.v_proj(x).view(B, N, self.n_heads, self.d_head).transpose(1, 2)

        k = torch.cat([pk, k], dim=-2)
        v = torch.cat([pv, v], dim=-2)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_head)

        mask_prefix = torch.ones((1, 1, N, pk.size(-2)), device=x.device)
        mask_tokens = attn_module.bias[:, :, :N, :N]
        mask = torch.cat([mask_prefix, mask_tokens], dim=-1)
        scores = scores.masked_fill(mask == 0, float("-inf"))

        weights = attn_module.attn_dropout(F.softmax(scores, dim=-1))
        out = torch.matmul(weights, v).transpose(1, 2).contiguous().view(B, N, d)
        return attn_module.resid_dropout(attn_module.out_proj(out))

    def forward(self, input_ids):
        B, N = input_ids.shape
        device = input_ids.device
        pos = torch.arange(0, N, dtype=torch.long, device=device).unsqueeze(0)
        x = self.baseline.drop(self.baseline.wte(input_ids) + self.baseline.wpe(pos))

        for i, block in enumerate(self.baseline.blocks):
            pk = self.prefix_params[i, 0].unsqueeze(0).expand(B, -1, -1, -1)
            pv = self.prefix_params[i, 1].unsqueeze(0).expand(B, -1, -1, -1)
            x = x + self._prefix_attn(block.attn, block.ln_1(x), pk, pv)
            x = x + block.mlp(block.ln_2(x))

        x = self.baseline.ln_f(x)
        return self.baseline.lm_head(x), None

    def generate(self, prompt_ids, max_gen_len=128, temperature=0.7, top_k=50, repetition_penalty=1.2):
        self.eval()
        p_len = min(prompt_ids.size(1), self.baseline.seq_len - 1)
        prompt_ids = prompt_ids[:, :p_len]
        input_ids = prompt_ids.clone()
        response_tokens = []

        with torch.no_grad():
            for _ in range(max_gen_len):
                if input_ids.size(1) >= self.baseline.seq_len:
                    break
                logits, _ = self.forward(input_ids)
                next_logits = apply_repetition_penalty(logits[:, -1, :], response_tokens, repetition_penalty)
                next_tok = sample_next_token(next_logits, temperature=temperature, top_k=top_k)
                input_ids = torch.cat([input_ids, next_tok], dim=1)
                response_tokens.append(next_tok.item())

        return list(prompt_ids[0].cpu().numpy()) + response_tokens


class MemoryTokenWrapper(PrefixTuningWrapper):
    """Single-slot global Memory Token baseline (P=1 per layer)."""

    def __init__(self, baseline_model):
        super().__init__(baseline_model, prefix_len=1)
