import os
import math
import argparse
import torch
import torch.nn as nn

from src.data import get_dataloaders
from src.model import BaselineTransformer
from src.baselines import MemoryTokenWrapper, PrefixTuningWrapper
from src.train import atomic_torch_save, set_seed


def clean_state_dict(sd):
    return {k.replace("_orig_mod.", "").replace("module.", ""): v for k, v in sd.items()}


def train_adapter(wrapper, train_loader, val_loader, device, steps, lr, save_path, dtype="bfloat16", checkpoint_steps=500):
    optimizer = torch.optim.AdamW([wrapper.prefix_params], lr=lr, weight_decay=0.01)
    criterion = nn.CrossEntropyLoss(ignore_index=-100)
    amp_dtype = torch.bfloat16 if dtype == "bfloat16" else torch.float16
    scaler = torch.amp.GradScaler(enabled=(device.type == "cuda" and dtype == "float16"))

    step = 0
    wrapper.train()
    while step < steps:
        for batch in train_loader:
            if step >= steps:
                break
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)
            with torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                logits, _ = wrapper(input_ids)
                loss = criterion(logits.view(-1, logits.size(-1)), labels.view(-1))
            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            step += 1

            if step % 500 == 0 or step == steps:
                wrapper.eval()
                val_loss, val_n = 0.0, 0
                with torch.no_grad():
                    with torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                        for vb in val_loader:
                            if val_n >= 50:
                                break
                            vl_logits, _ = wrapper(vb["input_ids"].to(device))
                            val_loss += criterion(
                                vl_logits.view(-1, vl_logits.size(-1)), vb["labels"].to(device).view(-1)
                            ).item()
                            val_n += 1
                avg_vl = val_loss / max(1, val_n)
                ppl = math.exp(min(avg_vl, 100))
                print(f"  [P={wrapper.prefix_len}] Step {step}/{steps} | Val Loss: {avg_vl:.4f} | PPL: {ppl:.2f}", flush=True)
                atomic_torch_save(
                    {
                        "prefix_len": wrapper.prefix_len,
                        "step": step,
                        "val_loss": avg_vl,
                        "val_ppl": ppl,
                        "prefix_params": wrapper.prefix_params.detach().cpu(),
                    },
                    save_path,
                )
                wrapper.train()


def main():
    parser = argparse.ArgumentParser(description="Train Memory-Token (P=1) and Prefix-Tuning (P=10) baselines")
    parser.add_argument("--baseline_ckpt", type=str, required=True)
    parser.add_argument("--dataset", type=str, default="slimpajama", choices=["wikitext-2", "wikitext-103", "slimpajama", "writingprompts"])
    parser.add_argument("--data_dir", type=str, default="data")
    parser.add_argument("--save_dir", type=str, default="checkpoints/prefix_memory_baselines")
    parser.add_argument("--d_model", type=int, default=768)
    parser.add_argument("--n_heads", type=int, default=12)
    parser.add_argument("--n_layers", type=int, default=11)
    parser.add_argument("--seq_len", type=int, default=256)
    parser.add_argument("--prompt_len", type=int, default=128)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--dtype", type=str, default="bfloat16", choices=["bfloat16", "float16"])
    parser.add_argument("--auto_resume", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    os.makedirs(args.save_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    dataloaders, vocab_size = get_dataloaders(
        data_dir=args.data_dir,
        dataset_name=args.dataset,
        batch_size=args.batch_size,
        seq_len=args.seq_len,
        prompt_len=args.prompt_len,
        splits=["train", "val"],
    )

    ckpt = torch.load(args.baseline_ckpt, map_location=device, weights_only=False)
    sd = clean_state_dict(ckpt["model_state_dict"])
    vocab_size = sd["wte.weight"].shape[0]
    baseline = BaselineTransformer(
        vocab_size=vocab_size,
        d_model=args.d_model,
        n_heads=args.n_heads,
        seq_len=args.seq_len,
        n_layers=args.n_layers,
    ).to(device)
    baseline.load_state_dict(sd)
    baseline.eval()

    mem_path = os.path.join(args.save_dir, "memory_p1.pt")
    if args.auto_resume and os.path.isfile(mem_path):
        print(f"Found existing {mem_path}, skipping Memory Token (P=1).")
    else:
        print("Training Memory Token baseline (P=1)...")
        mem = MemoryTokenWrapper(baseline).to(device)
        train_adapter(mem, dataloaders["train"], dataloaders["val"], device, args.steps, args.lr, mem_path, args.dtype)

    pre_path = os.path.join(args.save_dir, "prefix_p10.pt")
    if args.auto_resume and os.path.isfile(pre_path):
        print(f"Found existing {pre_path}, skipping Prefix-Tuning (P=10).")
    else:
        print("Training Prefix-Tuning baseline (P=10)...")
        pre = PrefixTuningWrapper(baseline, prefix_len=10).to(device)
        train_adapter(pre, dataloaders["train"], dataloaders["val"], device, args.steps, args.lr, pre_path, args.dtype)

    print(f"Done! Saved adapters to {args.save_dir}")


if __name__ == "__main__":
    main()
