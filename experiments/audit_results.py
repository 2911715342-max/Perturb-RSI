"""Print a complete, verified audit summary of all 5 Perturb-RSI experiments."""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def main() -> None:
    d12 = json.loads((RESULTS / "exp1_exp2_summary.json").read_text(encoding="utf-8"))
    d3 = json.loads((RESULTS / "exp3_model_collapse_summary.json").read_text(encoding="utf-8"))
    d4 = json.loads((RESULTS / "exp4_meta_transfer_summary.json").read_text(encoding="utf-8"))
    d5 = json.loads((RESULTS / "exp5_mechanism_audit.json").read_text(encoding="utf-8"))
    traj = pd.read_csv(RESULTS / "exp1_exp2_trajectories.csv")
    ood = pd.read_csv(RESULTS / "exp5_per_perturbation_ood.csv")

    print("=== EXP 1 & 2 SUMMARY TABLE (5 seeds, Sealed Test-OOD) ===")
    order = [
        "Control-Mean",
        "Systematic-Shift",
        "Ridge-Linear",
        "Seed-H0",
        "unguarded_rsi",
        "greedy_single_loop",
        "random_search",
        "archive_no_meta",
        "perturb_rsi",
    ]
    for name in order:
        row = d12["summary_table"][name]
        val_s = row.get("best_val_score", {}).get("mean", float("nan"))
        print(
            f"{name:18s} | Val={val_s:6.4f} | AllG={row['all_gene_pearson']['mean']:.4f}±{row['all_gene_pearson']['std']:.4f} | "
            f"DE-r={row['de_pearson']['mean']:.4f}±{row['de_pearson']['std']:.4f} | "
            f"Combo={row['combo_de_pearson']['mean']:.4f} | "
            f"Sys-r={row['systema_pearson']['mean']:.4f}±{row['systema_pearson']['std']:.4f} | "
            f"Epi-r={row['epistasis_pearson']['mean']:.4f} | "
            f"Dir={row['de_dir_acc']['mean']:.4f} | MSE={row['de_mse']['mean']:.4f}"
        )

    print("\n=== BOOTSTRAP 95% CI (Seed 42, perturbation-cluster resampling) ===")
    print(json.dumps(d12["bootstrap_cis_seed42"], indent=2))

    print("\n=== EVOLVED PERTURB-RSI CONFIGS ACROSS 5 SEEDS ===")
    for i, c in enumerate(d12["all_seed_best_configs"]):
        print(
            f"Seed {42+i}: donor={c['donor_centering']}, esc={c['escape_filter']}, hops={c['graph_hops']}, "
            f"denoise={c['graph_denoising']}, svd={c['feature_mode']}, arch={c['arch_family']}, "
            f"epi={c['epistasis_mode']}, loss={c['loss_fn']}, kd={c['use_target_knockdown_prior']}, "
            f"st={c['self_train_mode']}({c['self_train_rounds']}), ens={c['ensemble_k']}"
        )

    print("\n=== UNGUARDED-RSI SEED 42 & MEAN SHRINKAGE / LEAKAGE CHECK ===")
    u_sub = traj[(traj["mode"] == "unguarded_rsi") & (traj["is_new_best"])]
    print("Unguarded winning operators:", u_sub["operator"].value_counts().to_dict())
    print("Unguarded Seed 42 best config:", json.dumps(d12["unguarded_seed42_best_config"], indent=2))

    print("\n=== LEARNED META-POLICY SUMMARY ACROSS 5 SEEDS ===")
    ops = d12["all_seed_meta_policies"][0]["operators"]
    mean_priors = {op: float(np.mean([mp["op_prior"][op] for mp in d12["all_seed_meta_policies"]])) for op in ops}
    for op, val in sorted(mean_priors.items(), key=lambda x: x[1], reverse=True):
        print(f"  {op:30s}: mean_op_prior = {val:+.4f}")
    for i, mp in enumerate(d12["all_seed_meta_policies"]):
        print(
            f"  Seed {42+i}: updates={mp['meta_updates_performed']}, rollbacks={mp['meta_rollbacks']}, "
            f"macros={list(mp['macro_library'].keys())}"
        )

    print("\n=== EXP 3 MODEL COLLAPSE (Gen 0, 1, 3, 5, 7) ===")
    for m in ["replace_collapse", "accumulate_filtered_em"]:
        print(f"  Mode: {m}")
        for g in ["0", "1", "3", "5", "7"]:
            r = d3[m][g]
            print(
                f"    Gen {g}: DE-r={r['test_de_pearson_mean']:.4f}±{r['test_de_pearson_std']:.4f}, "
                f"Sys-r={r['test_systema_pearson_mean']:.4f}, Epi-r={r['test_epistasis_pearson_mean']:+.4f}, "
                f"MSE={r['test_de_mse_mean']:.4f}, Tail={r['pred_tail_spread_mean']:.4f}"
            )

    print("\n=== EXP 4 META-POLICY TRANSFER (Domain A -> Domain B, 5 seeds) ===")
    print(f"Domain B Ridge-Linear DE-r mean: {d4['domain_b_ridge_de_pearson_mean']:.4f}")
    for label, row in d4["modes"].items():
        print(
            f"  {label:24s} | Early12 DE-r={row['early12_test_de_pearson_mean']:.4f}±{row['early12_test_de_pearson_std']:.4f} | "
            f"Steps->0.72={row['steps_to_072_mean']:.2f} | HitRate={row['positive_improvement_rate_mean']:.3f} | "
            f"Final DE-r={row['final_test_de_pearson']['mean']:.4f}±{row['final_test_de_pearson']['std']:.4f} | "
            f"Sys-r={row['final_test_systema_pearson']['mean']:.4f}"
        )

    print("\n=== EXP 5 PER-PERTURBATION SEALED OOD WIN RATE (Seed 42) ===")
    s0 = ood[ood["stage"] == "S0_Seed_H0"].set_index("pert")
    s4 = ood[ood["stage"] == "S4_Evolved_PerturbRSI_Champion"].set_index("pert")
    diff_de = s4["de_pearson"] - s0["de_pearson"]
    diff_sys = s4["systema_pearson"] - s0["systema_pearson"]
    print(f"  Total unseen test perturbations: {len(s0)} (singles={(~s0['is_combo']).sum()}, combos={s0['is_combo'].sum()})")
    print(f"  Improved DE-Pearson: {(diff_de > 0).sum()}/{len(s0)} ({100*(diff_de > 0).mean():.1f}%), mean delta={diff_de.mean():+.4f}")
    print(f"  Improved Systema-r:  {(diff_sys > 0).sum()}/{len(s0)} ({100*(diff_sys > 0).mean():.1f}%), mean delta={diff_sys.mean():+.4f}")


if __name__ == "__main__":
    main()
