import json
import os
import zipfile


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.splitlines(True)}


def code(text):
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": text.splitlines(True)}


def build_notebook(nb_path="notebooks/IntentFormer_ICML_Colab.ipynb"):
    os.makedirs(os.path.dirname(nb_path), exist_ok=True)
    cells = [
        md(
            "# IntentFormer — Credit-Efficient ICML Suite (Google Colab: CPU + T4 + L4 + A100)\n"
            "\n"
            "This notebook is tuned to finish **every single ICML training run, ablation, competitor baseline, "
            "causal intervention, and GPT-2 Medium (355M) experiment** using only **~90–110 Colab Compute Units out of your 300 credits** "
            "(leaving ~190–210 credits spare for multi-seed runs or extra scaling!).\n"
            "\n"
            "### 300-Credit Smart GPU Switching Strategy\n"
            "| Step | Best Runtime | Est. Credits | Why |\n"
            "| :--- | :---: | :---: | :--- |\n"
            "| **Cells 1–3 (Data Prep)** | **CPU** (Free!) | **~0 CU** | Tokenizing SlimPajama uses zero GPU — never burn GPU credits downloading/tokenizing! |\n"
            "| **Phase A (Core 30k models)** | **L4 GPU** (~4 CU/hr) | **~52 CU** *(+9–19 CU if retraining baselines)* | L4 + fused SDPA + `bf16` + `torch.compile` gives the best FLOPs/credit in Colab. |\n"
            "| **Phase B (5k-step Ablations + Prefix/Mem)** | **L4 GPU** | **~16.5 CU** | Controlled apples-to-apples 5k-step grid (control, MDN, `last_token`, `constant`, `learned`). |\n"
            "| **Phase C (GPT-2 Medium 355M, 384 tok)** | **T4 or L4** | **~4.5 CU** | Frozen backbone adapter uses minimal VRAM and finishes fast on T4 (~1.8 CU/hr). |\n"
            "| **Phase D (WikiText-103 6k steps)** | **T4 or L4** | **~5.5 CU** | Small dataset — runs cheaply on T4. |\n"
            "| **Phase E (N=500 Evals, Probing, Tables)** | **T4 GPU** (~1.8 CU/hr) | **~2.5 CU** | Inference + SBERT scoring needs zero expensive VRAM. |\n"
            "| **Total** | | **~81–100 CU / 300 CU** | **Saves ~200 credits!** |\n"
            "\n"
            "### Zero-Loss Google Drive Checkpointing\n"
            "- Every training job writes **atomically** (`.tmp` → `os.replace`) directly to **Google Drive** every **500 steps**.\n"
            "- Rolling cleanup retains `latest.pt`, `best.pt`, `metrics.json`, and the last 2 step checkpoints so Drive stays clean.\n"
            "- `--profile auto` detects T4 / L4 / A100 automatically and sets optimal batch size, `dtype`, and gradient checkpointing.\n"
            "- `--auto_resume` skips completed jobs and resumes interrupted ones from the exact step.\n"
            "\n"
            "### Quick Start\n"
            "1. Upload `IntentFormer_ICML_Code.zip` to Google Drive at `MyDrive/IntentFormer_ICML/IntentFormer_ICML_Code.zip`.\n"
            "2. Open this notebook on a **CPU runtime** first and run Cells 1–3 to cache data in Drive for **0 credits**.\n"
            "3. Switch to **L4 GPU** for Phases A & B, then **T4 GPU** for Phases C, D, & E!"
        ),
        md("## 1. Detect Runtime & Mount Google Drive"),
        code(
            "import os, torch\n"
            "from google.colab import drive\n"
            "\n"
            "drive.mount('/content/drive')\n"
            "if torch.cuda.is_available():\n"
            "    !nvidia-smi\n"
            "    gpu_name = torch.cuda.get_device_name(0)\n"
            "else:\n"
            "    gpu_name = 'CPU (free data-prep mode)'\n"
            "print('Detected hardware:', gpu_name)\n"
            "\n"
            "DRIVE_ROOT = '/content/drive/MyDrive/IntentFormer_ICML'\n"
            "CKPT_DIR = f'{DRIVE_ROOT}/checkpoints'\n"
            "RESULTS_DIR = f'{DRIVE_ROOT}/results'\n"
            "DATA_CACHE = f'{DRIVE_ROOT}/data_cache'\n"
            "LOCAL_DATA = '/content/IntentFormer/data'\n"
            "PROFILE = 'auto'\n"
            "\n"
            "for d in (DRIVE_ROOT, CKPT_DIR, RESULTS_DIR, DATA_CACHE):\n"
            "    os.makedirs(d, exist_ok=True)\n"
            "print(f'Checkpoints -> {CKPT_DIR} | Results -> {RESULTS_DIR}')\n"
        ),
        md("## 2. Unpack Code Bundle, Install Dependencies & Run Pre-Flight Unit Tests"),
        code(
            "import os, zipfile\n"
            "\n"
            "WORK_DIR = '/content/IntentFormer'\n"
            "ZIP_PATH = f'{DRIVE_ROOT}/IntentFormer_ICML_Code.zip'\n"
            "\n"
            "if os.path.isfile(ZIP_PATH):\n"
            "    os.makedirs(WORK_DIR, exist_ok=True)\n"
            "    with zipfile.ZipFile(ZIP_PATH, 'r') as zf:\n"
            "        zf.extractall(WORK_DIR)\n"
            "    print(f'Unpacked {ZIP_PATH} -> {WORK_DIR}')\n"
            "elif not os.path.isdir(WORK_DIR):\n"
            "    !git clone https://github.com/siddzzzz/IntentFormer.git /content/IntentFormer\n"
            "\n"
            "%cd /content/IntentFormer\n"
            "!pip install -q tiktoken datasets transformers sentence-transformers rouge-score nltk\n"
            "!python -m unittest discover -s tests -p 'test_icml_upgrades.py' -v\n"
        ),
        md(
            "## 3. Prepare SlimPajama (1.98B train + 20M val) & WikiText-103 *(Run on CPU to Save Credits!)*\n"
            "First run writes `.bin` files to local SSD and caches them in Drive `data_cache/`. "
            "Future GPU sessions restore from Drive in ~30 seconds."
        ),
        code(
            "import os, shutil\n"
            "\n"
            "local_sp = f'{LOCAL_DATA}/slimpajama'\n"
            "drive_sp = f'{DATA_CACHE}/slimpajama'\n"
            "os.makedirs(local_sp, exist_ok=True)\n"
            "os.makedirs(drive_sp, exist_ok=True)\n"
            "\n"
            "for fname in ('train.bin', 'val.bin'):\n"
            "    lp, dp = f'{local_sp}/{fname}', f'{drive_sp}/{fname}'\n"
            "    if not os.path.isfile(lp) and os.path.isfile(dp):\n"
            "        print(f'Restoring {fname} from Drive cache to local SSD...')\n"
            "        shutil.copy2(dp, lp)\n"
            "\n"
            "if not (os.path.isfile(f'{local_sp}/train.bin') and os.path.isfile(f'{local_sp}/val.bin')):\n"
            "    print('Tokenizing SlimPajama (1.98B train + 20M val tokens)...')\n"
            "    !python -m src.prepare_slimpajama --data_dir {LOCAL_DATA}/slimpajama --train_tokens 1980000000 --val_tokens 20000000\n"
            "    for fname in ('train.bin', 'val.bin'):\n"
            "        print(f'Backing up {fname} to Drive cache...')\n"
            "        shutil.copy2(f'{local_sp}/{fname}', f'{drive_sp}/{fname}')\n"
            "else:\n"
            "    print('SlimPajama train.bin & val.bin ready on local SSD!')\n"
            "\n"
            "!python -c \"from src.data import get_or_prepare_data; get_or_prepare_data(data_dir='/content/IntentFormer/data', dataset_name='wikitext-103', splits=['train','val']); print('WikiText-103 ready!')\"\n"
        ),
        md(
            "## 4. (Optional Credit Saver) Reuse Your Existing 11L Baseline & Preview Matrix\n"
            "If you upload your existing AAAI `baseline_slimpajama_117m/best.pt` as `MyDrive/IntentFormer_ICML/existing_baseline_11l_best.pt`, "
            "uncomment the copy block below to save ~10 credits!"
        ),
        code(
            "# import shutil, os\n"
            "# src_b11 = f'{DRIVE_ROOT}/existing_baseline_11l_best.pt'\n"
            "# dst_dir = f'{CKPT_DIR}/baseline_11l_slimpajama'\n"
            "# if os.path.isfile(src_b11):\n"
            "#     os.makedirs(dst_dir, exist_ok=True)\n"
            "#     shutil.copy2(src_b11, f'{dst_dir}/best.pt')\n"
            "#     print('Reused existing 11L baseline checkpoint!')\n"
            "!python -m scripts.icml_train_matrix --profile {PROFILE} --checkpoint_dir {CKPT_DIR} --results_dir {RESULTS_DIR} --data_dir {LOCAL_DATA} --list\n"
        ),
        md(
            "## 5. Phase A — Core 30k-Step Models *(Recommended: L4 GPU, ~52 CU total)*\n"
            "Trains `T2_intent_loggate_9l`, `T2b_intent_late_11l` (depth-matched 11L), and `T4_pooled_prompt_9l` ($\\alpha_{\\mathrm{goal}}=0$). "
            "Saves atomically to Google Drive every 500 steps."
        ),
        code(
            "!python -m scripts.icml_train_matrix --profile {PROFILE} --checkpoint_dir {CKPT_DIR} --results_dir {RESULTS_DIR} --data_dir {LOCAL_DATA} --phase A\n"
        ),
        md(
            "## 5b. Phase A_base — SlimPajama Baselines *(Recommended: L4 GPU, ~9–19 CU)*\n"
            "Run `T1b_depth_baseline_9l` for depth-matched 9L comparison. Only run `T1_baseline_11l` if you did NOT reuse your existing 11L checkpoint in Cell 4."
        ),
        code(
            "# Run both 11L and 9L baselines:\n"
            "!python -m scripts.icml_train_matrix --profile {PROFILE} --checkpoint_dir {CKPT_DIR} --results_dir {RESULTS_DIR} --data_dir {LOCAL_DATA} --phase A_base\n"
            "# Or to run ONLY the 9L depth-matched baseline (saves ~10 CU):\n"
            "# !python -m scripts.icml_train_matrix --profile {PROFILE} --checkpoint_dir {CKPT_DIR} --results_dir {RESULTS_DIR} --data_dir {LOCAL_DATA} --run T1b_depth_baseline_9l\n"
        ),
        md(
            "## 6. Phase B — Controlled 5k-Step Ablation Grid + Prefix/Memory *(Recommended: L4 GPU, ~16.5 CU)*\n"
            "Strictly apples-to-apples 5k-step comparison: control (`mean_completion`+`linear`), MDN ($K=4$)+`multi_anchor`, `last_token` ($h_N$), `constant` ($\\gamma=1$), `learned` gate, plus `Prefix P=10` & `Memory P=1`."
        ),
        code(
            "!python -m scripts.icml_train_matrix --profile {PROFILE} --checkpoint_dir {CKPT_DIR} --results_dir {RESULTS_DIR} --data_dir {LOCAL_DATA} --phase B\n"
        ),
        md(
            "## 7. Phase C — Pretrained GPT-2 Medium (355M) Scaling & 384-Token Drift *(T4 or L4, ~4.5 CU)*\n"
            "Tests transfer to a larger pretrained model and continuations **well beyond $H=128$** (384 generated tokens)."
        ),
        code(
            "!python -m scripts.icml_train_matrix --profile {PROFILE} --checkpoint_dir {CKPT_DIR} --results_dir {RESULTS_DIR} --data_dir {LOCAL_DATA} --phase C\n"
        ),
        md(
            "## 8. Phase D — WikiText-103 Matched Training *(T4 or L4, ~5.5 CU)*"
        ),
        code(
            "!python -m scripts.icml_train_matrix --profile {PROFILE} --checkpoint_dir {CKPT_DIR} --results_dir {RESULTS_DIR} --data_dir {LOCAL_DATA} --phase D\n"
        ),
        md(
            "## 9. Phase E — Full $N=500$ ICML Evaluations, Probing, Overhead & LaTeX Tables *(T4 GPU, ~2.5 CU)*\n"
            "Switch to **T4 GPU** here to save credits! Writes paste-ready `icml_paper_tables.txt` directly to Google Drive."
        ),
        code(
            "!python -m scripts.icml_train_matrix --profile {PROFILE} --checkpoint_dir {CKPT_DIR} --results_dir {RESULTS_DIR} --data_dir {LOCAL_DATA} --phase E\n"
        ),
        md("## 10. Optional: Position-Debiased Pairwise LLM-as-a-Judge Evaluation ($N=100$)"),
        code(
            "# os.environ['OPENAI_API_KEY'] = 'sk-...'\n"
            "if os.environ.get('OPENAI_API_KEY'):\n"
            "    !python -m diagnostics.llm_judge_eval --input_file {RESULTS_DIR}/icml_eval_slimpajama_500.json --output_file {RESULTS_DIR}/llm_judge_100.json --num_samples 100\n"
            "else:\n"
            "    print('OPENAI_API_KEY not set — skipping live LLM judge call.')\n"
        ),
        md("## 11. Live Checkpoint & Results Status Monitor"),
        code(
            "import json, glob, os\n"
            "\n"
            "print('=== CHECKPOINTS IN GOOGLE DRIVE ===')\n"
            "for run_name in sorted(os.listdir(CKPT_DIR)):\n"
            "    rdir = os.path.join(CKPT_DIR, run_name)\n"
            "    if not os.path.isdir(rdir):\n"
            "        continue\n"
            "    mpath = os.path.join(rdir, 'metrics.json')\n"
            "    if os.path.isfile(mpath):\n"
            "        hist = json.load(open(mpath))\n"
            "        last = hist[-1] if hist else {}\n"
            "        ppl = last.get('val_perplexity', last.get('val_ppl', '--'))\n"
            "        print(f'  {run_name:38s} | step={last.get(\"global_step\", 0):6} | val_ppl={ppl}')\n"
            "    else:\n"
            "        print(f'  {run_name:38s} | files={os.listdir(rdir)}')\n"
            "\n"
            "print('\\n=== RESULT FILES ===')\n"
            "for p in sorted(glob.glob(f'{RESULTS_DIR}/*')):\n"
            "    print(f'  {os.path.basename(p):45s} ({os.path.getsize(p)/1024:.1f} KB)')\n"
        ),
    ]

    nb = {
        "cells": cells,
        "metadata": {
            "accelerator": "GPU",
            "colab": {"gpuType": "L4", "provenance": []},
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.10.0"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }

    with open(nb_path, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=2)
    print(f"Wrote {nb_path} ({os.path.getsize(nb_path)/1024:.1f} KB)")


def build_zip(zip_path="colab_bundle/IntentFormer_ICML_Code.zip"):
    os.makedirs(os.path.dirname(zip_path), exist_ok=True)
    include_dirs = ["src", "scripts", "tests"]
    include_files = ["requirements.txt", "ICML_TRAINING_PLAN.md", "ICML_REVISION_CHECKLIST.md"]
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for d in include_dirs:
            for root, dirs, files in os.walk(d):
                dirs[:] = [x for x in dirs if x != "__pycache__"]
                for fn in files:
                    if fn.endswith(".py"):
                        fp = os.path.join(root, fn)
                        zf.write(fp, arcname=fp.replace("\\", "/"))
        for fn in os.listdir("diagnostics"):
            fp = os.path.join("diagnostics", fn)
            if os.path.isfile(fp) and fn.endswith(".py"):
                zf.write(fp, arcname=fp.replace("\\", "/"))
        for fp in include_files:
            if os.path.isfile(fp):
                zf.write(fp, arcname=fp)

    with zipfile.ZipFile(zip_path, "r") as zf:
        bad = zf.testzip()
        assert bad is None, f"Corrupt zip entry: {bad}"
        print(f"Wrote {zip_path} ({os.path.getsize(zip_path)/1024:.1f} KB, {len(zf.namelist())} files)")


if __name__ == "__main__":
    build_notebook()
    build_zip()
