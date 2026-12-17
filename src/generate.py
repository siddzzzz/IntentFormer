import os
import argparse
import random
from collections import Counter
import numpy as np
import torch
import torch.nn.functional as F
import tiktoken
from src.model import BaselineTransformer, IntentFormer


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def sample_next_token(logits, temperature=0.7, top_k=50):
    """Applies temperature and top-k filtering to logits, and samples the next token."""
    if temperature > 0:
        logits = logits / temperature
    else:
        return torch.argmax(logits, dim=-1, keepdim=True)

    if top_k > 0:
        v, indices = torch.topk(logits, min(top_k, logits.size(-1)))
        logits_fill = torch.full_like(logits, float("-inf"))
        logits_fill.scatter_(-1, indices, v)
        logits = logits_fill

    probs = F.softmax(logits, dim=-1)
    return torch.multinomial(probs, num_samples=1)


def apply_repetition_penalty(logits, generated_tokens, penalty=1.2):
    """Applies standard Keskar et al. (2019) multiplicative repetition penalty."""
    if penalty == 1.0 or not generated_tokens:
        return logits

    logits = logits.clone()
    for token in set(generated_tokens):
        if logits[0, token] > 0:
            logits[0, token] /= penalty
        else:
            logits[0, token] *= penalty
    return logits


def generate_baseline(model, prompt_ids, max_gen_len, temperature, top_k, repetition_penalty, device):
    model.eval()
    generated = list(prompt_ids[0].cpu().numpy())
    input_ids = prompt_ids.clone()
    response_tokens = []

    with torch.no_grad():
        for _ in range(max_gen_len):
            if input_ids.size(1) >= model.seq_len:
                break

            logits, _ = model(input_ids)
            next_token_logits = apply_repetition_penalty(logits[:, -1, :], response_tokens, repetition_penalty)
            next_token = sample_next_token(next_token_logits, temperature, top_k)

            input_ids = torch.cat([input_ids, next_token], dim=1)
            tok = next_token.item()
            response_tokens.append(tok)
            generated.append(tok)

    return generated


def generate_intentformer(
    model,
    prompt_ids,
    max_gen_len,
    temperature,
    top_k,
    repetition_penalty,
    device,
    goal_mode="sample",
    goal_attn_scale=None,
    clamp_alpha_goal=None,
):
    """Generates continuation using dynamic prompt_len without artificial EOS padding."""
    model.eval()
    if prompt_ids.size(1) > model.seq_len - 1:
        prompt_ids = prompt_ids[:, : model.seq_len - 1]

    orig_prompt_tokens = list(prompt_ids[0].cpu().numpy())
    actual_prompt_len = prompt_ids.size(1)

    with torch.no_grad():
        predicted_goal = model.forward_prompt_only(prompt_ids, mode=goal_mode)

    input_ids = prompt_ids.clone()
    response_tokens = []

    with torch.no_grad():
        for _ in range(max_gen_len):
            if input_ids.size(1) >= model.seq_len:
                break

            logits, _ = model(
                input_ids,
                goal=predicted_goal,
                prompt_len=actual_prompt_len,
                goal_attn_scale=goal_attn_scale,
                clamp_alpha_goal=clamp_alpha_goal,
            )
            next_token_logits = apply_repetition_penalty(logits[:, -1, :], response_tokens, repetition_penalty)
            next_token = sample_next_token(next_token_logits, temperature, top_k)
            input_ids = torch.cat([input_ids, next_token], dim=1)
            response_tokens.append(next_token.item())

    return orig_prompt_tokens + response_tokens


def main():
    parser = argparse.ArgumentParser(description="Generate text using Baseline vs IntentFormer")
    parser.add_argument("--prompt", type=str, default="The future of artificial intelligence in scientific research is")
    parser.add_argument("--baseline_ckpt", type=str, default=None)
    parser.add_argument("--intentformer_ckpt", type=str, default=None)
    parser.add_argument("--max_len", type=int, default=128)
    parser.add_argument("--repetition_penalty", type=float, default=1.2)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top_k", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--d_model", type=int, default=256)
    parser.add_argument("--n_heads", type=int, default=8)
    parser.add_argument("--n_layers", type=int, default=6)
    parser.add_argument("--baseline_n_layers", type=int, default=None)
    parser.add_argument("--intentformer_n_layers", type=int, default=None)
    parser.add_argument("--decay_mode", type=str, default="log_gate", choices=["log_gate", "legacy_mul"])
    args = parser.parse_args()

    set_seed(args.seed)

    def clean_state_dict(state_dict):
        new_state_dict = {}
        for k, v in state_dict.items():
            if k.startswith("_orig_mod."):
                k = k[len("_orig_mod."):]
            if k.startswith("module."):
                k = k[len("module."):]
            new_state_dict[k] = v
        return new_state_dict

    def safe_print(text):
        import sys
        try:
            print(text)
        except UnicodeEncodeError:
            encoding = sys.stdout.encoding or "utf-8"
            print(text.encode(encoding, errors="replace").decode(encoding))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    enc = tiktoken.get_encoding("gpt2")

    prompt_tokens = enc.encode(args.prompt)
    prompt_tensor = torch.tensor([prompt_tokens], dtype=torch.long, device=device)

    baseline_layers = args.baseline_n_layers if args.baseline_n_layers is not None else args.n_layers
    intentformer_layers = args.intentformer_n_layers if args.intentformer_n_layers is not None else args.n_layers

    if args.baseline_ckpt and os.path.exists(args.baseline_ckpt):
        ckpt = torch.load(args.baseline_ckpt, map_location=device, weights_only=False)
        state_dict = clean_state_dict(ckpt["model_state_dict"])
        vocab_size = state_dict["wte.weight"].shape[0]

        baseline = BaselineTransformer(
            vocab_size=vocab_size, d_model=args.d_model, n_heads=args.n_heads, seq_len=256, n_layers=baseline_layers
        ).to(device)
        baseline.load_state_dict(state_dict)
        baseline_tokens = generate_baseline(
            baseline, prompt_tensor, args.max_len, args.temperature, args.top_k, args.repetition_penalty, device
        )
        print("BASELINE GENERATED TEXT:")
        safe_print(enc.decode(baseline_tokens))

    if args.intentformer_ckpt and os.path.exists(args.intentformer_ckpt):
        ckpt = torch.load(args.intentformer_ckpt, map_location=device, weights_only=False)
        state_dict = clean_state_dict(ckpt["model_state_dict"])
        vocab_size = state_dict["wte.weight"].shape[0]

        intentformer = IntentFormer(
            vocab_size=vocab_size,
            d_model=args.d_model,
            n_heads=args.n_heads,
            seq_len=256,
            prompt_len=128,
            decay_horizon=128,
            n_layers=intentformer_layers,
            decay_mode=args.decay_mode,
        ).to(device)
        intentformer.load_state_dict(state_dict)
        intentformer_tokens = generate_intentformer(
            intentformer, prompt_tensor, args.max_len, args.temperature, args.top_k, args.repetition_penalty, device
        )
        print("INTENTFORMER GENERATED TEXT:")
        safe_print(enc.decode(intentformer_tokens))


if __name__ == "__main__":
    main()
