import os
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
os.environ.setdefault("USE_TF", "0")

import re
import math
import unittest
import numpy as np
import torch

from src.model import (
    CausalSelfAttention,
    IntentGuidedSelfAttention,
    GoalPredictor,
    BaselineTransformer,
    IntentFormer,
)
from src.baselines import (
    PooledPromptTransformer,
    ActivationSteeringWrapper,
    DecodingGuidanceWrapper,
    PrefixTuningWrapper,
    MemoryTokenWrapper,
)
from src.generate import generate_intentformer, generate_baseline
from src.pretrained_intentformer import PretrainedIntentFormer
from diagnostics.icml_eval_suite import (
    compute_ols_drift_slope,
    evaluate_drift_subset,
    compute_entity_hallucination,
    run_counterfactual_interpolation,
    run_midstream_drift_recovery,
    run_causal_clamping_sweep,
    run_goal_ablation_unified,
)
from diagnostics.llm_judge_eval import aggregate_position_debiased


class TestICMLUpgrades(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)

    def test_exact_goal_predictor_param_count(self):
        gp = GoalPredictor(d_model=768, d_ff=3072)
        total = sum(p.numel() for p in gp.parameters())
        self.assertEqual(total, 4_722_432)

    def test_log_gate_exact_zero_and_equivalence_to_causal(self):
        d_model, n_heads, seq_len, prompt_len, H = 64, 4, 40, 10, 12
        causal = CausalSelfAttention(d_model=d_model, n_heads=n_heads, seq_len=seq_len, dropout=0.0)
        intent = IntentGuidedSelfAttention(
            d_model=d_model,
            n_heads=n_heads,
            seq_len=seq_len,
            prompt_len=prompt_len,
            decay_horizon=H,
            dropout=0.0,
            decay_mode="log_gate",
            decay_schedule="linear",
        )
        # Copy identical attention weights
        with torch.no_grad():
            intent.q_proj.weight.copy_(causal.q_proj.weight)
            intent.k_proj.weight.copy_(causal.k_proj.weight)
            intent.v_proj.weight.copy_(causal.v_proj.weight)
            intent.out_proj.weight.copy_(causal.out_proj.weight)

        causal.eval()
        intent.eval()
        x = torch.randn(2, seq_len, d_model)
        goal = torch.randn(2, d_model)

        out_causal = causal(x)
        out_intent = intent(x, goal=goal, prompt_len=prompt_len)

        alpha = intent.last_alpha_goal  # (2, 4, 40, 1)
        # Masked prefix i < prompt_len - 1 must have exact zero attention
        self.assertEqual(float(alpha[:, :, : prompt_len - 1, :].abs().max().item()), 0.0)
        # Tail steps t >= H => i >= prompt_len - 1 + H must also have exact zero attention
        tail_start = (prompt_len - 1) + H
        self.assertEqual(float(alpha[:, :, tail_start:, :].abs().max().item()), 0.0)
        # At masked positions and tail positions, output must match CausalSelfAttention identically
        max_prefix_diff = float((out_intent[:, : prompt_len - 1, :] - out_causal[:, : prompt_len - 1, :]).abs().max().item())
        max_tail_diff = float((out_intent[:, tail_start:, :] - out_causal[:, tail_start:, :]).abs().max().item())
        self.assertLess(max_prefix_diff, 1e-6)
        self.assertLess(max_tail_diff, 1e-6)

        # Schedule 'none' must yield alpha_goal == 0 everywhere and match CausalSelfAttention across whole sequence
        intent_none = IntentGuidedSelfAttention(
            d_model=d_model, n_heads=n_heads, seq_len=seq_len, prompt_len=prompt_len, dropout=0.0, decay_schedule="none"
        )
        with torch.no_grad():
            intent_none.q_proj.weight.copy_(causal.q_proj.weight)
            intent_none.k_proj.weight.copy_(causal.k_proj.weight)
            intent_none.v_proj.weight.copy_(causal.v_proj.weight)
            intent_none.out_proj.weight.copy_(causal.out_proj.weight)
        intent_none.eval()
        out_none = intent_none(x, goal=goal, prompt_len=prompt_len)
        self.assertEqual(float(intent_none.last_alpha_goal.abs().max().item()), 0.0)
        self.assertLess(float((out_none - out_causal).abs().max().item()), 1e-6)

    def test_log_gate_monotonicity_under_negative_logits(self):
        # Construct negative S_goal by setting k_goal_proj output antiparallel to queries
        d_model, n_heads, seq_len, prompt_len = 32, 2, 16, 4
        x = torch.ones(1, seq_len, d_model)
        goal = torch.ones(1, d_model)

        alphas = []
        for horizon in (1, 4, 16, 10000):  # larger H => larger gamma at step t=1
            attn = IntentGuidedSelfAttention(
                d_model=d_model,
                n_heads=n_heads,
                seq_len=seq_len,
                prompt_len=prompt_len,
                decay_horizon=horizon,
                dropout=0.0,
                decay_mode="log_gate",
                decay_schedule="linear",
            )
            with torch.no_grad():
                attn.q_proj.weight.copy_(torch.eye(d_model))
                attn.k_proj.weight.copy_(torch.eye(d_model))
                attn.v_proj.weight.copy_(torch.eye(d_model))
                attn.k_goal_proj.weight.copy_(-2.0 * torch.eye(d_model))  # guarantees S_goal < 0
            attn.eval()
            _ = attn(x, goal=goal, prompt_len=prompt_len)
            # Check step t = 1 (position i = prompt_len)
            alphas.append(float(attn.last_alpha_goal[0, :, prompt_len, 0].mean().item()))

        # For strictly increasing gamma (0.0 -> 0.75 -> 0.9375 -> ~1.0), alpha_goal must strictly increase even when S_goal < 0
        self.assertEqual(alphas[0], 0.0)
        self.assertLess(alphas[0], alphas[1])
        self.assertLess(alphas[1], alphas[2])
        self.assertLess(alphas[2], alphas[3])

    def test_all_schedules_targets_predictors_and_late_layers(self):
        vocab_size, d_model, n_heads, seq_len, prompt_len = 128, 32, 4, 64, 24
        x = torch.randint(0, vocab_size, (2, seq_len))

        for sched in ("linear", "constant", "cosine", "increasing", "learned", "none"):
            m = IntentFormer(
                vocab_size=vocab_size,
                d_model=d_model,
                n_heads=n_heads,
                seq_len=seq_len,
                prompt_len=prompt_len,
                decay_horizon=16,
                n_layers=3,
                decay_mode="log_gate",
                decay_schedule=sched,
                goal_target="mean_completion",
                goal_predictor_type="mlp",
                goal_layers="late",
            )
            logits, aux = m(x)
            loss = logits.mean() + aux["goal_loss"]
            loss.backward()
            self.assertEqual(len(m.goal_layer_indices), 1)
            self.assertEqual(logits.shape, (2, seq_len, vocab_size))

        for target in ("last_token", "mean_completion", "multi_anchor"):
            for pred in ("mlp", "mdn", "cvae"):
                m = IntentFormer(
                    vocab_size=vocab_size,
                    d_model=d_model,
                    n_heads=n_heads,
                    seq_len=seq_len,
                    prompt_len=prompt_len,
                    decay_horizon=16,
                    n_layers=3,
                    goal_target=target,
                    goal_predictor_type=pred,
                    num_goal_modes=3,
                )
                logits, aux = m(x, goal_mode="sample")
                (logits.mean() + aux["goal_loss"]).backward()
                if pred == "mdn":
                    g_sample = m.forward_prompt_only(x[:, :12], mode="sample")
                    g_mean = m.forward_prompt_only(x[:, :12], mode="mean")
                    self.assertEqual(g_sample.shape, (2, d_model))
                    self.assertEqual(g_mean.shape, (2, d_model))

        # Verify oracle path runs and short unpadded prompt generation works
        m_oracle = IntentFormer(vocab_size=vocab_size, d_model=d_model, n_heads=n_heads, seq_len=seq_len, prompt_len=prompt_len, n_layers=3)
        logits_or, _ = m_oracle(x, use_oracle_goal=True)
        self.assertEqual(logits_or.shape, (2, seq_len, vocab_size))

        short_prompt = torch.randint(0, vocab_size, (1, 9))
        gen = generate_intentformer(m_oracle, short_prompt, max_gen_len=10, temperature=0.7, top_k=10, repetition_penalty=1.2, device="cpu")
        self.assertEqual(len(gen), 19)
        self.assertNotIn(50256, gen[:9])  # No artificial EOS padding injected

    def test_backward_compatibility_with_legacy_117m_checkpoint(self):
        ckpt_path = "checkpoints/intentformer_slimpajama_117m/best.pt"
        if not os.path.exists(ckpt_path):
            self.skipTest("Legacy checkpoint not on disk")
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        sd_keys = set(k.replace("_orig_mod.", "").replace("module.", "") for k in ckpt["model_state_dict"].keys())
        m = IntentFormer(
            vocab_size=50257,
            d_model=768,
            n_heads=12,
            seq_len=256,
            prompt_len=128,
            decay_horizon=128,
            n_layers=9,
            decay_mode="legacy_mul",
            goal_layers="all",
        )
        self.assertEqual(set(m.state_dict().keys()), sd_keys)

    def test_competitor_baselines_and_pretrained_adapter(self):
        vocab_size, d_model, n_heads, seq_len = 128, 32, 4, 48
        base = BaselineTransformer(vocab_size=vocab_size, d_model=d_model, n_heads=n_heads, seq_len=seq_len, n_layers=4)
        pooled = PooledPromptTransformer(vocab_size=vocab_size, d_model=d_model, n_heads=n_heads, seq_len=seq_len, prompt_len=16, n_layers=4)
        actadd = ActivationSteeringWrapper(base, steer_alpha=1.0)
        decode_g = DecodingGuidanceWrapper(base, candidate_k=8, guidance_beta=2.0)
        prefix = PrefixTuningWrapper(base, prefix_len=4)
        mem = MemoryTokenWrapper(base)

        p = torch.randint(0, vocab_size, (1, 12))
        x = torch.randint(0, vocab_size, (2, seq_len))

        logits_p, _ = pooled(x)
        logits_p.mean().backward()
        self.assertEqual(len(pooled.generate(p, max_gen_len=8)), 20)
        self.assertEqual(len(actadd.generate(p, max_gen_len=8)), 20)
        self.assertEqual(len(decode_g.generate(p, max_gen_len=8)), 20)
        self.assertEqual(len(prefix.generate(p, max_gen_len=8)), 20)
        self.assertEqual(len(mem.generate(p, max_gen_len=8)), 20)

        # Tiny offline GPT2LMHeadModel test for PretrainedIntentFormer
        from transformers import GPT2Config, GPT2LMHeadModel

        cfg = GPT2Config(vocab_size=128, n_positions=64, n_embd=32, n_layer=4, n_head=4)
        hf_gpt2 = GPT2LMHeadModel(cfg)
        pt_intent = PretrainedIntentFormer(hf_gpt2, prompt_len=16, decay_horizon=16, goal_layers="late", freeze_backbone=True)
        logits_hf, aux_hf = pt_intent(x)
        (logits_hf.mean() + aux_hf["goal_loss"]).backward()
        out_seq = pt_intent.generate_continuation(p, max_gen_len=10)
        self.assertEqual(len(out_seq), 22)

    def test_icml_diagnostics_and_llm_judge(self):
        vocab_size, d_model, n_heads, seq_len, prompt_len = 128, 32, 4, 64, 16
        base = BaselineTransformer(vocab_size=vocab_size, d_model=d_model, n_heads=n_heads, seq_len=seq_len, n_layers=3)
        intent = IntentFormer(vocab_size=vocab_size, d_model=d_model, n_heads=n_heads, seq_len=seq_len, prompt_len=prompt_len, n_layers=3)

        def decode_fn(toks):
            return " ".join(f"w{t}" for t in toks)

        def embed_fn(text):
            rng = np.random.default_rng(abs(hash(text)) % (2 ** 31))
            return rng.standard_normal(16)

        # Slope & subset
        slope = compute_ols_drift_slope([32, 64, 96, 128], [0.5, 0.45, 0.4, 0.35])
        self.assertAlmostEqual(slope, -0.0015625, places=6)
        sub = evaluate_drift_subset([0.1, 0.2, 0.8, 0.9], [0.4, 0.5, 0.85, 0.9], bottom_quantile=0.25)
        self.assertEqual(sub["count"], 1)
        self.assertGreater(sub["gain"], 0.2)

        # Entity hallucination
        eh = compute_entity_hallucination(
            "CRISPR research at Stanford University",
            "According to Dr. Eustace D. at Cornell University, 42% of CRISPR assays succeed.",
            gen_token_count=20,
        )
        self.assertGreater(eh["novel_entities"], 0)
        self.assertGreater(eh["novel_entities_per_100tok"], 0.0)

        # Counterfactual interpolation, clamping, recovery, unified ablation
        pa = torch.randint(0, vocab_size, (1, 12))
        pb = torch.randint(0, vocab_size, (1, 12))
        dist = torch.randint(0, vocab_size, (1, 10))
        full = torch.randint(0, vocab_size, (1, 32))

        traj = run_counterfactual_interpolation(intent, pa, pb, "topic b text", decode_fn, embed_fn, max_gen_len=6)
        self.assertEqual(len(traj), 5)

        rec = run_midstream_drift_recovery(base, intent, pa, dist, decode_fn, embed_fn, recovery_len=8)
        self.assertIn("recovery_gain", rec)

        cl = run_causal_clamping_sweep(intent, pa, scales=(0.0, 1.0, 2.0), max_gen_len=6)
        self.assertEqual(cl["0.0"]["mean_alpha_goal"], 0.0)
        self.assertGreater(cl["2.0"]["mean_alpha_goal"], cl["1.0"]["mean_alpha_goal"])

        abl = run_goal_ablation_unified(intent, pa, full, pb, [1, 2, 3, 4], decode_fn, embed_fn, max_gen_len=6)
        self.assertIn("ORACLE", abl)
        self.assertEqual(abl["DISABLED"]["mean_alpha_goal"], 0.0)

        # Judge debiasing logic
        self.assertEqual(aggregate_position_debiased({"winner": "B"}, {"winner": "A"}), "intentformer")
        self.assertEqual(aggregate_position_debiased({"winner": "A"}, {"winner": "A"}), "tie")

    def test_bib_and_paper_icml_lint(self):
        with open("paper/icml_refs.bib", "r", encoding="utf-8") as f:
            bib_txt = f.read()
        for bad in ("correct laalallalala", "anonymous2026concurrent"):
            self.assertNotIn(bad, bib_txt)
        for line in bib_txt.splitlines():
            self.assertNotEqual(line.strip(), "correct")

        bib_keys = set(re.findall(r"@\w+\{([^,\s]+)\s*,", bib_txt))
        self.assertGreaterEqual(len(bib_keys), 35)

        with open("paper/paper_icml.tex", "r", encoding="utf-8") as f:
            tex_txt = f.read()
        self.assertNotIn("`", tex_txt)
        self.assertNotIn("**", tex_txt)

        cite_groups = re.findall(r"\\cite[tp]?\{([^}]+)\}", tex_txt)
        cited_keys = set()
        for grp in cite_groups:
            for k in grp.split(","):
                cited_keys.add(k.strip())
        missing = cited_keys - bib_keys
        self.assertEqual(missing, set(), f"Missing BibTeX keys: {missing}")

    def test_static_masked_pooling_matches_slice_pooling(self):
        x = torch.randn(3, 64, 32)
        pos = torch.arange(64)
        for p_len in (8, 24, 48):
            m_prompt = IntentFormer._masked_mean(x, pos < p_len)
            s_prompt = x[:, :p_len, :].mean(dim=1)
            self.assertLess(float((m_prompt - s_prompt).abs().max().item()), 1e-6)

            m_comp = IntentFormer._masked_mean(x, pos >= p_len)
            s_comp = x[:, p_len:, :].mean(dim=1)
            self.assertLess(float((m_comp - s_comp).abs().max().item()), 1e-6)

    def test_atomic_checkpointing_and_rolling_cleanup(self):
        import json
        import tempfile
        from src.train import atomic_torch_save, atomic_json_save, clean_old_step_checkpoints

        with tempfile.TemporaryDirectory() as tmpdir:
            for step in (500, 1000, 1500, 2000):
                p = os.path.join(tmpdir, f"checkpoint_step_{step}.pt")
                atomic_torch_save({"global_step": step}, p)
                self.assertTrue(os.path.isfile(p))
                self.assertFalse(os.path.exists(f"{p}.tmp"))
            clean_old_step_checkpoints(tmpdir, keep_last=2)
            remaining = sorted(fn for fn in os.listdir(tmpdir) if fn.startswith("checkpoint_step_"))
            self.assertEqual(remaining, ["checkpoint_step_1500.pt", "checkpoint_step_2000.pt"])

            jpath = os.path.join(tmpdir, "metrics.json")
            atomic_json_save([{"global_step": 2000, "val_ppl": 30.1}], jpath)
            self.assertFalse(os.path.exists(f"{jpath}.tmp"))
            loaded = json.load(open(jpath, "r", encoding="utf-8"))
            self.assertEqual(loaded[0]["global_step"], 2000)

    def test_matrix_summary_and_prefix_trainer_imports(self):
        import json
        import tempfile
        from scripts.icml_train_matrix import build_training_jobs
        from scripts.summarize_icml_results import build_latex_summary
        import scripts.train_prefix_memory  # noqa: F401

        for prof, exp_bs, exp_ga, exp_dt in (("t4", "16", "16", "float16"), ("l4", "64", "4", "bfloat16"), ("a100", "128", "2", "bfloat16")):
            jobs = build_training_jobs(profile=prof, checkpoint_dir="/tmp/ck", results_dir="/tmp/rs", data_dir="/tmp/data")
            for expected in ("T1_baseline_11l", "T1b_depth_baseline_9l", "T2_intent_loggate_9l", "T2b_intent_late_11l",
                             "T4_pooled_prompt_9l", "T3f_control_meancomp_linear", "T3a_mdn_multianchor", "T3e_prefix_and_memory",
                             "T5_gpt2_medium_512", "T5_eval_gpt2_medium_384", "E1_eval_slimpajama_500", "E5_summarize_tables"):
                self.assertIn(expected, jobs)
                cmd_str = " ".join(jobs[expected]["cmd"])
                if expected.startswith("T") and "eval" not in expected:
                    self.assertIn("--auto_resume", cmd_str)
            t2_cmd = jobs["T2_intent_loggate_9l"]["cmd"]
            self.assertEqual(t2_cmd[t2_cmd.index("--batch_size") + 1], exp_bs)
            self.assertEqual(t2_cmd[t2_cmd.index("--gradient_accumulation_steps") + 1], exp_ga)
            self.assertEqual(t2_cmd[t2_cmd.index("--dtype") + 1], exp_dt)

        with tempfile.TemporaryDirectory() as tmpdir:
            sample = {
                "num_samples": 500,
                "models": {
                    "baseline_11l": {"val_ppl": 30.5, "sbert": 0.38, "rouge_l": 0.13, "naive_wte": 0.58,
                                     "distinct_2": 0.89, "self_bleu_2": 0.17, "novel_entities_per_100tok": 1.2,
                                     "ols_drift_slope": -0.0001, "prompt_coherence_by_step": {"32": 0.42, "128": 0.47}},
                    "intentformer": {"val_ppl": 30.3, "sbert": 0.41, "rouge_l": 0.14, "naive_wte": 0.72,
                                     "distinct_2": 0.90, "self_bleu_2": 0.16, "novel_entities_per_100tok": 1.1,
                                     "ols_drift_slope": 0.0002, "prompt_coherence_by_step": {"32": 0.45, "128": 0.51}},
                },
                "strongest_baseline_name": "baseline_11l",
                "significance_vs_baseline": {"diff": 0.03, "p_value": 0.001, "ci_95": [0.01, 0.05]},
                "significance_vs_strongest_baseline": {"diff": 0.03, "p_value": 0.001, "ci_95": [0.01, 0.05]},
                "bottom_25pct_drift_subset": {"count": 125, "baseline_mean": 0.30, "intent_mean": 0.38, "gain": 0.08, "win_rate": 0.72},
                "interventions": {},
            }
            with open(os.path.join(tmpdir, "icml_eval_slimpajama_500.json"), "w", encoding="utf-8") as f:
                json.dump(sample, f)
            out = build_latex_summary(tmpdir)
            self.assertIn("SlimPajama (N=500)", out)
            self.assertIn("baseline\\_11l", out)

    def test_sdpa_matches_explicit_causal_attention(self):
        d_model, n_heads, seq_len = 64, 4, 32
        attn = CausalSelfAttention(d_model=d_model, n_heads=n_heads, seq_len=seq_len, dropout=0.0)
        attn.eval()
        x = torch.randn(2, seq_len, d_model)
        with torch.no_grad():
            out_sdpa = attn(x)
            q = attn.q_proj(x).view(2, seq_len, n_heads, d_model // n_heads).transpose(1, 2)
            k = attn.k_proj(x).view(2, seq_len, n_heads, d_model // n_heads).transpose(1, 2)
            v = attn.v_proj(x).view(2, seq_len, n_heads, d_model // n_heads).transpose(1, 2)
            scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(d_model // n_heads)
            scores = scores.masked_fill(attn.bias[:, :, :seq_len, :seq_len] == 0, float("-inf"))
            out_ref = torch.matmul(torch.softmax(scores, dim=-1), v).transpose(1, 2).contiguous().view(2, seq_len, d_model)
            out_ref = attn.out_proj(out_ref)
        self.assertLess(float((out_sdpa - out_ref).abs().max().item()), 1e-5)

    def test_colab_notebook_and_zip_bundle_valid(self):
        import json
        import zipfile

        nb_path = "notebooks/IntentFormer_ICML_Colab.ipynb"
        self.assertTrue(os.path.isfile(nb_path))
        with open(nb_path, "r", encoding="utf-8") as f:
            nb = json.load(f)
        self.assertEqual(nb.get("nbformat"), 4)
        code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
        self.assertGreaterEqual(len(code_cells), 9)
        for c in code_cells:
            self.assertGreater(len("".join(c["source"]).strip()), 0)

        zip_path = "colab_bundle/IntentFormer_ICML_Code.zip"
        self.assertTrue(os.path.isfile(zip_path))
        self.assertLess(os.path.getsize(zip_path), 5 * 1024 * 1024)
        with zipfile.ZipFile(zip_path, "r") as zf:
            self.assertIsNone(zf.testzip())
            names = set(zf.namelist())
            for req in ("src/model.py", "src/train.py", "src/baselines.py", "src/pretrained_intentformer.py",
                        "diagnostics/icml_eval_suite.py", "scripts/icml_train_matrix.py", "scripts/train_prefix_memory.py",
                        "scripts/summarize_icml_results.py", "tests/test_icml_upgrades.py"):
                self.assertIn(req, names)


if __name__ == "__main__":
    unittest.main()
