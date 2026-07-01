# IntentFormer: Goal-Guided Attention Mechanism

IntentFormer is an experimental transformer architecture that incorporates a sequence-level "Goal Vector" to nudge autoregressive generation towards a target semantic endpoint, mimicking goal-oriented human writing.

This repository implements both **IntentFormer** (Goal-Guided Attention) and a standard **Baseline Causal Transformer** to evaluate language modeling performance, perplexity, and repetition rates.

---

## 1. Directory Structure

```
IntentFormer/
├── data/
│   ├── raw/                  <- Raw WikiText-2 splits
│   └── cached/               <- Tokenized and cached tensors (.pt files)
├── checkpoints/              <- Checkpoints and {model_type}_metrics.json files
├── src/
│   ├── data.py               <- Auto-downloader, BPE tokenization, and DataLoaders
│   ├── model.py              <- Model graphs (Baseline vs IntentFormer) and weight init
│   ├── train.py              <- Unified train, validate, and checkpoint loop
│   └── generate.py           <- Autoregressive text generator with repetition penalty
├── README.md
└── requirements.txt
```

---

## 2. Core Concepts

### 2.1 Intent-Guided Self-Attention (IGA)
In addition to standard causal attention queries attending to past keys ($q_i k_j^T$), IntentFormer projects the sequence goal vector $g$ into a **Goal Key** $k_g$ and **Goal Value** $v_g$:
$$k_g = g W_{K,g}, \quad v_g = g W_{V,g}$$

The combined attention scores are computed as:
$$s_{ij} = \frac{q_i k_j^T}{\sqrt{d_{head}}} \quad (j \le i), \quad s_{i,g} = \gamma(t) \cdot \frac{q_i k_g^T}{\sqrt{d_{head}}}$$
where $\gamma(t)$ is a decay factor scaling the goal's influence as generation approaches completion.

### 2.2 Training Objectives
The network optimizes a joint loss function:
$$\mathcal{L}_{total} = \mathcal{L}_{lm} + \lambda \mathcal{L}_{goal}$$
- $\mathcal{L}_{lm}$: Autoregressive language modeling cross-entropy loss computed strictly over the response tokens.
- $\mathcal{L}_{goal}$: Mean Squared Error (MSE) between the predicted goal vector $\hat{g} = \text{MLP}_{goal}(h_{N_p}^L)$ and the detached target sequence representation $g_{target} = h_{N}^L$.

---

## 3. Getting Started

### 3.1 Installation
Install the necessary requirements (PyTorch, tiktoken, transformers):
```bash
pip install -r requirements.txt
```
*(Optional: If your local environment defaults to CPU, install PyTorch with CUDA support to leverage your GPU: `pip install torch --index-url https://download.pytorch.org/whl/cu121 --force-reinstall`)*

### 3.2 Running Training
- **Train Baseline**:
  ```bash
  python -m src.train --model_type baseline --epochs 10 --batch_size 16 --lr 3e-4
  ```
- **Train IntentFormer**:
  ```bash
  python -m src.train --model_type intentformer --epochs 10 --batch_size 16 --lr 3e-4 --lambda_goal 1.0
  ```
- **Resume Training**:
  ```bash
  python -m src.train --model_type intentformer --epochs 10 --batch_size 16 --resume checkpoints/intentformer_latest.pt
  ```

### 3.3 Generating Text
Generate text using your trained checkpoints:
```bash
python -m src.generate --prompt "The future of artificial intelligence in scientific research is" --baseline_ckpt checkpoints/baseline_best.pt --intentformer_ckpt checkpoints/intentformer_best.pt --temperature 0.7 --repetition_penalty 1.2
```
