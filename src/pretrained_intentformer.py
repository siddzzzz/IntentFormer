import os
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
os.environ.setdefault("USE_TF", "0")

import math
import time
import random
import argparse
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.model import GoalPredictor, MDNGoalPredictor, CVAEGoalPredictor


class PretrainedIntentAttention(nn.Module):
    """Wraps a HuggingFace GPT2Attention module with a log-gate goal KV slot."""

    def __init__(
        self,
        base_attn,
        d_model,
        n_heads,
        decay_horizon=128,
        decay_schedule="linear",
    ):
        super().__init__()
        self.base_attn = base_attn
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.decay_horizon = decay_horizon
        self.decay_schedule = decay_schedule

        self.k_goal_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_goal_proj = nn.Linear(d_model, d_model, bias=False)
        nn.init.normal_(self.k_goal_proj.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.v_goal_proj.weight, mean=0.0, std=0.02)

        # Runtime state configured by PretrainedIntentFormer before forward
        self.active_goal = None
        self.active_prompt_len = None
        self.last_alpha_goal = None

    def _compute_log_gate_and_mask(self, N, prompt_len, device, dtype):
        p_len = max(1, min(int(prompt_len), N))
        pos_idx = torch.arange(N, device=device, dtype=torch.float32)
        active = pos_idx >= float(p_len - 1)
        mask_vec = torch.where(
            active,
            torch.zeros(N, device=device, dtype=dtype),
            torch.full((N,), float("-inf"), device=device, dtype=dtype),
        ).view(1, 1, N, 1)

        t = (pos_idx - float(p_len - 1)).clamp(min=0.0)
        H = float(self.decay_horizon) if (self.decay_horizon is not None and self.decay_horizon > 0) else 0.0
        if self.decay_schedule == "linear":
            gamma_1d = (1.0 - t / H).clamp(min=0.0, max=1.0) if H > 0 else torch.ones_like(t)
        elif self.decay_schedule == "cosine":
            if H > 0:
                clipped = (t / H).clamp(min=0.0, max=1.0)
                gamma_1d = 0.5 * (1.0 + torch.cos(math.pi * clipped))
                gamma_1d = torch.where(t >= H, torch.zeros_like(gamma_1d), gamma_1d)
            else:
                gamma_1d = torch.ones_like(t)
        elif self.decay_schedule == "constant":
            gamma_1d = torch.ones_like(t)
        elif self.decay_schedule == "none":
            gamma_1d = torch.zeros_like(t)
        else:
            raise ValueError(f"Unsupported decay_schedule: {self.decay_schedule}")

        gamma_1d = torch.where(active, gamma_1d, torch.zeros_like(gamma_1d))
        log_gamma = torch.where(
            gamma_1d > 0.0,
            torch.log(gamma_1d.clamp_min(1e-12)),
            torch.full_like(gamma_1d, float("-inf")),
        ).to(dtype).view(1, 1, N, 1)
        return mask_vec + log_gamma

    def forward(
        self,
        hidden_states,
        past_key_values=None,
        cache_position=None,
        attention_mask=None,
        head_mask=None,
        encoder_hidden_states=None,
        encoder_attention_mask=None,
        output_attentions=False,
        **kwargs,
    ):
        if self.active_goal is None:
            self.last_alpha_goal = None
            return self.base_attn(
                hidden_states,
                past_key_values=past_key_values,
                cache_position=cache_position,
                attention_mask=attention_mask,
                head_mask=head_mask,
                encoder_hidden_states=encoder_hidden_states,
                encoder_attention_mask=encoder_attention_mask,
                output_attentions=output_attentions,
                **kwargs,
            )

        B, N, d = hidden_states.shape
        qkv = self.base_attn.c_attn(hidden_states)
        q, k, v = qkv.split(d, dim=2)
        q = q.view(B, N, self.n_heads, self.d_head).transpose(1, 2)
        k = k.view(B, N, self.n_heads, self.d_head).transpose(1, 2)
        v = v.view(B, N, self.n_heads, self.d_head).transpose(1, 2)

        s_tokens = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_head)
        causal_mask = torch.tril(torch.ones((N, N), device=hidden_states.device, dtype=torch.bool)).view(1, 1, N, N)
        s_tokens = s_tokens.masked_fill(~causal_mask, float("-inf"))

        k_g = self.k_goal_proj(self.active_goal).view(B, self.n_heads, 1, self.d_head)
        v_g = self.v_goal_proj(self.active_goal).view(B, self.n_heads, 1, self.d_head)
        s_goal = torch.matmul(q, k_g.transpose(-2, -1)) / math.sqrt(self.d_head)

        p_len = self.active_prompt_len if self.active_prompt_len is not None else max(1, N // 2)
        bias = self._compute_log_gate_and_mask(N, p_len, hidden_states.device, s_goal.dtype)
        s_goal = s_goal + bias

        scores = torch.cat([s_tokens, s_goal], dim=-1)
        weights = F.softmax(scores, dim=-1)
        weights = self.base_attn.attn_dropout(weights)

        alpha_tokens = weights[..., :N]
        alpha_goal = weights[..., N:]
        self.last_alpha_goal = alpha_goal.detach()

        out = torch.matmul(alpha_tokens, v) + alpha_goal * v_g
        out = out.transpose(1, 2).contiguous().view(B, N, d)
        out = self.base_attn.resid_dropout(self.base_attn.c_proj(out))

        attn_weights = weights if output_attentions else None
        return out, attn_weights


class PretrainedIntentFormer(nn.Module):
    """Wraps pretrained GPT-2 backbones (124M / 355M / 774M) with IntentFormer adapters."""

    def __init__(
        self,
        backbone_model,
        prompt_len=128,
        decay_horizon=128,
        decay_schedule="linear",
        goal_target="mean_completion",
        goal_predictor_type="mlp",
        num_goal_modes=4,
        goal_layers="late",
        freeze_backbone=False,
    ):
        super().__init__()
        self.backbone = backbone_model
        self.config = backbone_model.config
        self.d_model = int(self.config.n_embd)
        self.n_heads = int(self.config.n_head)
        self.n_layers = int(self.config.n_layer)
        self.seq_len = int(self.config.n_positions)
        self.prompt_len = prompt_len
        self.goal_target = goal_target
        self.goal_predictor_type = goal_predictor_type

        if freeze_backbone:
            for p in self.backbone.parameters():
                p.requires_grad = False

        if goal_layers == "all":
            self.goal_layer_indices = list(range(self.n_layers))
        elif goal_layers == "late":
            k_late = max(1, self.n_layers // 3)
            self.goal_layer_indices = list(range(self.n_layers - k_late, self.n_layers))
        else:
            self.goal_layer_indices = sorted(list(goal_layers))

        self.adapted_attns = []
        for idx in self.goal_layer_indices:
            block = self.backbone.transformer.h[idx]
            adapter = PretrainedIntentAttention(
                base_attn=block.attn,
                d_model=self.d_model,
                n_heads=self.n_heads,
                decay_horizon=decay_horizon,
                decay_schedule=decay_schedule,
            )
            block.attn = adapter
            self.adapted_attns.append(adapter)

        if goal_predictor_type == "mlp":
            self.goal_predictor = GoalPredictor(d_model=self.d_model, d_ff=self.d_model * 4)
        elif goal_predictor_type == "mdn":
            self.goal_predictor = MDNGoalPredictor(
                d_model=self.d_model, d_ff=self.d_model * 4, num_modes=num_goal_modes
            )
        else:
            self.goal_predictor = CVAEGoalPredictor(
                d_model=self.d_model, d_ff=self.d_model * 4, latent_dim=min(128, self.d_model // 2)
            )

        for module in self.goal_predictor.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    @classmethod
    def from_pretrained(cls, model_name_or_path="gpt2-medium", **kwargs):
        from transformers import GPT2LMHeadModel
        backbone = GPT2LMHeadModel.from_pretrained(model_name_or_path)
        return cls(backbone, **kwargs)

    def _set_goal_context(self, goal, prompt_len):
        for attn in self.adapted_attns:
            attn.active_goal = goal
            attn.active_prompt_len = prompt_len

    def forward_prompt_only(self, prompt_ids, mode="sample"):
        self._set_goal_context(None, None)
        out = self.backbone(input_ids=prompt_ids, output_hidden_states=True, use_cache=False)
        h_prompt_pool = out.hidden_states[-1].mean(dim=1)
        if self.goal_predictor_type == "mlp":
            return self.goal_predictor(h_prompt_pool)
        return self.goal_predictor(h_prompt_pool, mode=mode)

    def forward(self, input_ids, goal=None, prompt_len=None, goal_mode="sample", kl_weight=0.1):
        B, N = input_ids.shape
        if goal is None:
            self._set_goal_context(None, None)
            out_causal = self.backbone(input_ids=input_ids, output_hidden_states=True, use_cache=False)
            x_causal = out_causal.hidden_states[-1]
            logits_causal = out_causal.logits

            if prompt_len is not None:
                p_len = int(prompt_len)
            elif self.training:
                upper = min(self.prompt_len, max(16, N - 32))
                p_len = random.randint(min(16, upper), upper)
            else:
                p_len = min(self.prompt_len, max(1, N - 1))

            h_prompt_pool = x_causal[:, :p_len, :].mean(dim=1)
            if self.goal_target == "last_token" or p_len >= N:
                target_goal = x_causal[:, -1, :].detach()
            else:
                target_goal = x_causal[:, p_len:, :].mean(dim=1).detach()

            if self.goal_predictor_type == "cvae":
                pred_goal, loss_info = self.goal_predictor.compute_loss(
                    h_prompt_pool, target_goal, kl_weight=kl_weight, mode=goal_mode
                )
            elif self.goal_predictor_type == "mdn":
                pred_goal, loss_info = self.goal_predictor.compute_loss(h_prompt_pool, target_goal, mode=goal_mode)
            else:
                pred_goal, loss_info = self.goal_predictor.compute_loss(h_prompt_pool, target_goal)

            self._set_goal_context(pred_goal, p_len)
            out_steered = self.backbone(input_ids=input_ids, use_cache=False)
            self._set_goal_context(None, None)

            return out_steered.logits, {
                "predicted_goal": pred_goal,
                "target_goal": target_goal,
                "logits_causal": logits_causal,
                "goal_loss": loss_info["loss"],
                "goal_mse": loss_info["mse"],
                "kl_loss": loss_info["kl_loss"],
                "prompt_len": p_len,
            }
        else:
            p_len = prompt_len if prompt_len is not None else min(self.prompt_len, N)
            self._set_goal_context(goal, p_len)
            out_steered = self.backbone(input_ids=input_ids, use_cache=False)
            self._set_goal_context(None, None)
            return out_steered.logits, None

    def generate_continuation(self, prompt_ids, max_gen_len=256, temperature=0.7, top_k=50, repetition_penalty=1.2, goal_mode="sample"):
        from src.generate import apply_repetition_penalty, sample_next_token

        self.eval()
        actual_p_len = min(prompt_ids.size(1), self.seq_len - 1)
        prompt_ids = prompt_ids[:, :actual_p_len]

        with torch.no_grad():
            goal = self.forward_prompt_only(prompt_ids, mode=goal_mode)
            input_ids = prompt_ids.clone()
            response_tokens = []

            for _ in range(max_gen_len):
                if input_ids.size(1) >= self.seq_len:
                    break
                logits, _ = self.forward(input_ids, goal=goal, prompt_len=actual_p_len)
                next_logits = apply_repetition_penalty(logits[:, -1, :], response_tokens, repetition_penalty)
                next_tok = sample_next_token(next_logits, temperature=temperature, top_k=top_k)
                input_ids = torch.cat([input_ids, next_tok], dim=1)
                response_tokens.append(next_tok.item())

        return list(prompt_ids[0].cpu().numpy()) + response_tokens


def eval_long_horizon(model, val_loader, device, prompt_len=128, max_gen_len=384, num_samples=500, eval_output="diagnostics/results/gpt2_medium_long_horizon.json"):
    """Compares unadapted pretrained GPT-2 vs PretrainedIntentFormer up to 384 tokens (>H=128)."""
    import json
    import tiktoken
    import numpy as np
    from rouge_score import rouge_scorer
    from sentence_transformers import SentenceTransformer
    from src.generate import apply_repetition_penalty, sample_next_token
    from src.train import atomic_json_save
    from diagnostics.icml_eval_suite import (
        calculate_distinct_n,
        calculate_self_bleu,
        compute_entity_hallucination,
        compute_ols_drift_slope,
        paired_bootstrap,
        _cosine_np,
    )

    model.eval()
    enc = tiktoken.get_encoding("gpt2")
    sbert = SentenceTransformer("all-MiniLM-L6-v2", device=str(device))
    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)

    def embed(text):
        return sbert.encode(text, convert_to_numpy=True, show_progress_bar=False)

    prompts, gts = [], []
    for batch in val_loader:
        if len(prompts) >= num_samples:
            break
        ids = batch["input_ids"]
        lbls = batch["labels"]
        for b in range(ids.size(0)):
            gt = list(lbls[b][lbls[b] != -100].cpu().numpy())
            if len(gt) >= 32:
                prompts.append(ids[b : b + 1, :prompt_len].cpu())
                gts.append(gt)
            if len(prompts) >= num_samples:
                break

    steps = [s for s in (32, 64, 96, 128, 192, 256, 320, 384) if s <= max_gen_len]

    def _gen_base(p_dev):
        inp = p_dev.clone()
        resp = []
        with torch.no_grad():
            model._set_goal_context(None, None)
            for _ in range(max_gen_len):
                if inp.size(1) >= model.seq_len:
                    break
                out = model.backbone(input_ids=inp, use_cache=False)
                nxt = apply_repetition_penalty(out.logits[:, -1, :], resp, 1.2)
                tok = sample_next_token(nxt, temperature=0.7, top_k=50)
                inp = torch.cat([inp, tok], dim=1)
                resp.append(tok.item())
        return resp

    res = {}
    for label in ("pretrained_baseline", "pretrained_intentformer"):
        sberts, rouges, dist2s, sbleus, ents = [], [], [], [], []
        step_sims = {s: [] for s in steps}
        for idx, p in enumerate(prompts):
            p_dev = p.to(device)
            if label == "pretrained_baseline":
                gen_toks = _gen_base(p_dev)
            else:
                gen_toks = model.generate_continuation(p_dev, max_gen_len=max_gen_len)[p.size(1):]

            p_txt = enc.decode(p[0].numpy())
            gt_txt = enc.decode(gts[idx])
            g_txt = enc.decode(gen_toks)
            emb_p = embed(p_txt)
            emb_gt = embed(gt_txt)
            sberts.append(_cosine_np(embed(g_txt), emb_gt))
            rouges.append(scorer.score(gt_txt, g_txt)["rougeL"].fmeasure)
            dist2s.append(calculate_distinct_n(gen_toks, 2))
            sbleus.append(calculate_self_bleu(gen_toks, enc, 2))
            ents.append(compute_entity_hallucination(p_txt, g_txt, len(gen_toks))["novel_entities_per_100tok"])
            for s in steps:
                step_sims[s].append(_cosine_np(embed(enc.decode(gen_toks[:s])), emb_p))
            if (idx + 1) % 25 == 0 or (idx + 1) == len(prompts):
                print(f"[{label}] {idx + 1}/{len(prompts)}", flush=True)

        curve = [float(np.mean(step_sims[s])) for s in steps]
        res[label] = {
            "sbert": float(np.mean(sberts)),
            "rouge_l": float(np.mean(rouges)),
            "distinct_2": float(np.mean(dist2s)),
            "self_bleu_2": float(np.mean(sbleus)),
            "novel_entities_per_100tok": float(np.mean(ents)),
            "prompt_coherence_by_step": {str(s): float(np.mean(step_sims[s])) for s in steps},
            "ols_drift_slope": compute_ols_drift_slope(steps, curve),
            "_sberts": sberts,
            "_last_step": step_sims[steps[-1]] if steps else [],
        }

    out_summary = {
        "model_name": model.config._name_or_path if hasattr(model.config, "_name_or_path") else "gpt2",
        "num_samples": len(prompts),
        "max_gen_len": max_gen_len,
        "models": {
            k: {mk: mv for mk, mv in v.items() if not mk.startswith("_")} for k, v in res.items()
        },
        "significance_sbert": paired_bootstrap(res["pretrained_baseline"]["_sberts"], res["pretrained_intentformer"]["_sberts"]),
        "significance_last_step_coherence": paired_bootstrap(
            res["pretrained_baseline"]["_last_step"], res["pretrained_intentformer"]["_last_step"]
        ),
    }
    atomic_json_save(out_summary, eval_output)
    print(f"Saved long-horizon pretrained evaluation to {eval_output}", flush=True)
    return out_summary


def main():
    parser = argparse.ArgumentParser(description="Train/Finetune/Eval PretrainedIntentFormer (e.g., GPT2-Medium)")
    parser.add_argument("--model_name", type=str, default="gpt2-medium")
    parser.add_argument("--dataset", type=str, default="slimpajama", choices=["wikitext-103", "slimpajama", "writingprompts"])
    parser.add_argument("--data_dir", type=str, default="data")
    parser.add_argument("--seq_len", type=int, default=512)
    parser.add_argument("--prompt_len", type=int, default=128)
    parser.add_argument("--decay_horizon", type=int, default=128)
    parser.add_argument("--decay_schedule", type=str, default="linear")
    parser.add_argument("--goal_target", type=str, default="mean_completion")
    parser.add_argument("--goal_predictor_type", type=str, default="mlp")
    parser.add_argument("--freeze_backbone", action="store_true")
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=4)
    parser.add_argument("--max_steps", type=int, default=5000)
    parser.add_argument("--warmup_steps", type=int, default=200)
    parser.add_argument("--checkpoint_steps", type=int, default=500)
    parser.add_argument("--keep_last_step_ckpts", type=int, default=2)
    parser.add_argument("--auto_resume", action="store_true")
    parser.add_argument("--dtype", type=str, default="bfloat16", choices=["bfloat16", "float16"])
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--min_lr", type=float, default=1e-5)
    parser.add_argument("--lambda_goal", type=float, default=1.0)
    parser.add_argument("--save_dir", type=str, default="checkpoints/pretrained_gpt2_medium_intent")
    parser.add_argument("--eval_only", action="store_true")
    parser.add_argument("--num_eval_samples", type=int, default=500)
    parser.add_argument("--max_gen_len", type=int, default=384)
    parser.add_argument("--eval_output", type=str, default="diagnostics/results/gpt2_medium_long_horizon.json")
    args = parser.parse_args()

    import json
    from src.data import get_dataloaders
    from src.train import atomic_torch_save, atomic_json_save, clean_old_step_checkpoints, get_cosine_lr

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
    os.makedirs(args.save_dir, exist_ok=True)

    dataloaders, _ = get_dataloaders(
        data_dir=args.data_dir,
        dataset_name=args.dataset,
        batch_size=args.batch_size,
        seq_len=args.seq_len,
        prompt_len=args.prompt_len,
        splits=["val"] if args.eval_only else ["train", "val"],
    )

    model = PretrainedIntentFormer.from_pretrained(
        args.model_name,
        prompt_len=args.prompt_len,
        decay_horizon=args.decay_horizon,
        decay_schedule=args.decay_schedule,
        goal_target=args.goal_target,
        goal_predictor_type=args.goal_predictor_type,
        freeze_backbone=args.freeze_backbone,
    ).to(device)

    best_path = os.path.join(args.save_dir, "best.pt")
    latest_path = os.path.join(args.save_dir, "latest.pt")
    metrics_path = os.path.join(args.save_dir, "metrics.json")

    if args.eval_only:
        load_target = best_path if os.path.isfile(best_path) else latest_path
        if os.path.isfile(load_target):
            print(f"Loading pretrained adapter from {load_target}...")
            ckpt = torch.load(load_target, map_location=device, weights_only=False)
            model.load_state_dict(ckpt["model_state_dict"])
        eval_long_horizon(
            model,
            dataloaders["val"],
            device,
            prompt_len=args.prompt_len,
            max_gen_len=args.max_gen_len,
            num_samples=args.num_eval_samples,
            eval_output=args.eval_output,
        )
        return

    trainable = [p for p in model.parameters() if p.requires_grad]
    print(f"Loaded {args.model_name} | Trainable params: {sum(p.numel() for p in trainable):,}")
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.05)
    criterion = nn.CrossEntropyLoss(ignore_index=-100)
    amp_dtype = torch.bfloat16 if args.dtype == "bfloat16" else torch.float16
    scaler = torch.amp.GradScaler(enabled=(device.type == "cuda" and args.dtype == "float16"))

    step = 0
    best_val_loss = float("inf")
    metrics_history = []
    if args.auto_resume and os.path.isfile(latest_path):
        ckpt = torch.load(latest_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        if "optimizer_state_dict" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        step = ckpt.get("global_step", 0)
        best_val_loss = ckpt.get("best_val_loss", float("inf"))
        if os.path.isfile(metrics_path):
            with open(metrics_path, "r", encoding="utf-8") as f:
                metrics_history = json.load(f)
        print(f"Auto-resumed PretrainedIntentFormer from step {step}.")
        if step >= args.max_steps:
            print(f"Already reached max_steps={args.max_steps}. Skipping training cleanly.")
            return

    def _eval_and_save():
        nonlocal best_val_loss
        model.eval()
        val_loss_sum, val_goal_sum, val_batches = 0.0, 0.0, 0
        with torch.no_grad():
            with torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                for vb in dataloaders["val"]:
                    if val_batches >= 50:
                        break
                    vi = vb["input_ids"].to(device)
                    vl = vb["labels"].to(device)
                    v_logits, v_aux = model(vi)
                    val_loss_sum += criterion(v_logits.view(-1, v_logits.size(-1)), vl.view(-1)).item()
                    val_goal_sum += v_aux["goal_loss"].item()
                    val_batches += 1
        avg_vloss = val_loss_sum / max(1, val_batches)
        avg_vg = val_goal_sum / max(1, val_batches)
        ppl = math.exp(min(avg_vloss, 100))
        print(f"[Step {step}] Val LM: {avg_vloss:.4f} (PPL {ppl:.2f}) | GoalLoss: {avg_vg:.4f}", flush=True)

        state = {
            "global_step": step,
            "best_val_loss": best_val_loss,
            "config": vars(args),
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
        }
        atomic_torch_save(state, os.path.join(args.save_dir, f"checkpoint_step_{step}.pt"))
        atomic_torch_save(state, latest_path)
        if avg_vloss < best_val_loss:
            best_val_loss = avg_vloss
            state["best_val_loss"] = best_val_loss
            atomic_torch_save(state, best_path)
            print(f"Saved new best PretrainedIntentFormer (val_loss={best_val_loss:.4f})", flush=True)
        clean_old_step_checkpoints(args.save_dir, keep_last=args.keep_last_step_ckpts)
        metrics_history.append({"global_step": step, "val_loss_lm": avg_vloss, "val_ppl": ppl, "val_loss_goal": avg_vg})
        atomic_json_save(metrics_history, metrics_path)
        model.train()

    accum = max(1, args.gradient_accumulation_steps)
    micro_step = 0
    last_saved = step
    model.train()
    optimizer.zero_grad()

    while step < args.max_steps:
        for batch in dataloaders["train"]:
            if step >= args.max_steps:
                break
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)
            with torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                logits, aux = model(input_ids)
                loss_lm = criterion(logits.view(-1, logits.size(-1)), labels.view(-1))
                if args.freeze_backbone:
                    loss = (loss_lm + args.lambda_goal * aux["goal_loss"]) / accum
                else:
                    loss_causal = criterion(aux["logits_causal"].view(-1, logits.size(-1)), labels.view(-1))
                    loss = (loss_lm + 0.5 * loss_causal + args.lambda_goal * aux["goal_loss"]) / accum
            scaler.scale(loss).backward()
            micro_step += 1

            if micro_step % accum == 0:
                lr_now = get_cosine_lr(step, args.max_steps, args.lr, args.min_lr, args.warmup_steps)
                for pg in optimizer.param_groups:
                    pg["lr"] = lr_now
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
                step += 1

                if step % 100 == 0:
                    print(f"Step {step}/{args.max_steps} | LM: {loss_lm.item():.4f} | Goal: {aux['goal_loss'].item():.4f}", flush=True)
                if args.checkpoint_steps > 0 and step % args.checkpoint_steps == 0:
                    _eval_and_save()
                    last_saved = step

    if last_saved != step:
        _eval_and_save()
    print(f"PretrainedIntentFormer training complete at step {step}. Saved to {args.save_dir}")


if __name__ == "__main__":
    main()
