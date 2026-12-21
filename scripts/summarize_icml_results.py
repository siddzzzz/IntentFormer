import os
import json
import argparse


def _fmt(val, digits=4):
    if val is None:
        return "--"
    if isinstance(val, (int, float)):
        return f"{val:.{digits}f}"
    return str(val)


def build_latex_summary(results_dir):
    lines = ["% Auto-generated ICML LaTeX Tables from Colab Evaluation JSONs", ""]

    # 1. SlimPajama main benchmark
    sp_path = os.path.join(results_dir, "icml_eval_slimpajama_500.json")
    if os.path.isfile(sp_path):
        d = json.load(open(sp_path, "r", encoding="utf-8"))
        lines.append(f"% === SlimPajama (N={d.get('num_samples')}) ===")
        lines.append("\\begin{tabular}{lccccccc}")
        lines.append("\\toprule")
        lines.append("Model & PPL & SBERT & ROUGE-L & WTE & Distinct-2 & Self-BLEU-2 & NovEnt/100tok \\\\")
        lines.append("\\midrule")
        for m, v in d.get("models", {}).items():
            lines.append(
                f"{m.replace('_', '\\_')} & {_fmt(v.get('val_ppl'), 2)} & {_fmt(v.get('sbert'))} & "
                f"{_fmt(v.get('rouge_l'))} & {_fmt(v.get('naive_wte'))} & {_fmt(v.get('distinct_2'))} & "
                f"{_fmt(v.get('self_bleu_2'))} & {_fmt(v.get('novel_entities_per_100tok'), 2)} \\\\"
            )
        lines.append("\\bottomrule")
        lines.append("\\end{tabular}")
        if "significance_vs_baseline" in d:
            s = d["significance_vs_baseline"]
            lines.append(f"% Sig vs Baseline: diff={s['diff']:+.4f}, p={s['p_value']:.4f}, CI={s['ci_95']}")
        if "significance_vs_strongest_baseline" in d:
            s = d["significance_vs_strongest_baseline"]
            lines.append(
                f"% Sig vs Strongest ({d.get('strongest_baseline_name')}): diff={s['diff']:+.4f}, p={s['p_value']:.4f}, CI={s['ci_95']}"
            )
        if "bottom_25pct_drift_subset" in d:
            sub = d["bottom_25pct_drift_subset"]
            lines.append(
                f"% Bottom-25% Drift Subset: n={sub['count']}, base={sub['baseline_mean']:.4f}, intent={sub['intent_mean']:.4f}, gain={sub['gain']:+.4f}, win={sub['win_rate']:.2%}"
            )
        lines.append("")

        # Drift slopes
        lines.append("% === Prompt Coherence & OLS Drift Slopes ===")
        for m, v in d.get("models", {}).items():
            lines.append(f"% {m}: slope={_fmt(v.get('ols_drift_slope'), 6)} | steps={v.get('prompt_coherence_by_step')}")
        lines.append("")

        # Interventions
        itv = d.get("interventions", {})
        if "goal_ablation_unified" in itv:
            lines.append("% === Unified Goal Ablation (SBERT + WTE + alpha_goal) ===")
            for cfg, vals in itv["goal_ablation_unified"].items():
                lines.append(
                    f"{cfg} & {_fmt(vals.get('sbert'))} & {_fmt(vals.get('wte_sim'))} & "
                    f"{_fmt(vals.get('mean_alpha_goal'), 5)} & {_fmt(vals.get('distinct_2'))} \\\\"
                )
            lines.append("")
        if "causal_clamping" in itv:
            lines.append("% === Causal Clamping Sweep ===")
            for sc, vals in itv["causal_clamping"].items():
                lines.append(f"scale={sc} & SBERT={_fmt(vals.get('sbert'))} & alpha={_fmt(vals.get('alpha_goal'), 5)} \\\\")
            lines.append("")
        if "counterfactual_interpolation" in itv:
            lines.append("% === Counterfactual Interpolation ===")
            for row in itv["counterfactual_interpolation"]:
                lines.append(
                    f"lambda={row['lambda']:.2f} & simA={row['mean_sim_to_prompt_a']:.4f} & simB={row['mean_sim_to_topic_b']:.4f} \\\\"
                )
            lines.append("")
        if "midstream_drift_recovery" in itv:
            r = itv["midstream_drift_recovery"]
            lines.append(
                f"% Mid-Stream Recovery (n={r['num_prompts']}): base={r['baseline_mean']:.4f}, intent={r['intent_mean']:.4f}, gain={r['mean_gain']:+.4f}, win={r['win_rate']:.2%}"
            )
            lines.append("")

    # 2. WikiText-103
    wt_path = os.path.join(results_dir, "icml_eval_wikitext103_500.json")
    if os.path.isfile(wt_path):
        d = json.load(open(wt_path, "r", encoding="utf-8"))
        lines.append(f"% === WikiText-103 (N={d.get('num_samples')}) ===")
        for m, v in d.get("models", {}).items():
            lines.append(
                f"{m} & PPL={_fmt(v.get('val_ppl'), 2)} & SBERT={_fmt(v.get('sbert'))} & WTE={_fmt(v.get('naive_wte'))} & ROUGE-L={_fmt(v.get('rouge_l'))} \\\\"
            )
        lines.append("")

    # 3. Probing
    pr_path = os.path.join(results_dir, "probing_loggate_500.json")
    if os.path.isfile(pr_path):
        d = json.load(open(pr_path, "r", encoding="utf-8"))
        lines.append(f"% === Frozen LM-Head Probing (N={d.get('num_samples')}) ===")
        for off in ("offset_1", "offset_10", "offset_30", "offset_60", "offset_90", "offset_120"):
            if off in d:
                c = d[off]["cosine_sim"]
                h = d[off]["top50_hit_rate"]
                lines.append(
                    f"{off}: CosSim(h_last={c['h_last']:.4f}, h_pool={c['h_pool']:.4f}, g={c['goal_g']:.4f}, g*={c['target_g_star']:.4f}) | "
                    f"Top50(h_last={h['h_last']:.2f}, h_pool={h['h_pool']:.2f}, g={h['goal_g']:.2f}, g*={h['target_g_star']:.2f})"
                )
        lines.append("")

    # 4. Pretrained GPT-2 Medium 384-token drift
    gpt_path = os.path.join(results_dir, "gpt2_medium_long_horizon.json")
    if os.path.isfile(gpt_path):
        d = json.load(open(gpt_path, "r", encoding="utf-8"))
        lines.append(f"% === GPT-2 Medium Long-Horizon (N={d.get('num_samples')}, max_gen={d.get('max_gen_len')}) ===")
        for m, v in d.get("models", {}).items():
            lines.append(f"% {m}: SBERT={_fmt(v.get('sbert'))}, slope={_fmt(v.get('ols_drift_slope'), 6)}, steps={v.get('prompt_coherence_by_step')}")
        lines.append("")

    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Export LaTeX summary tables from ICML evaluation JSONs")
    parser.add_argument("--results_dir", type=str, default="diagnostics/results")
    parser.add_argument("--output_file", type=str, default=None)
    args = parser.parse_args()

    out_text = build_latex_summary(args.results_dir)
    out_path = args.output_file or os.path.join(args.results_dir, "icml_paper_tables.txt")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(out_text)
    print(out_text)
    print(f"\nSaved summary tables to {out_path}")


if __name__ == "__main__":
    main()
