"""Master reproducible experiment runner for Perturb-RSI.

Executes all 5 rigorous experiments and saves complete raw JSON + CSV logs to results/:
  Exp 1: Main Benchmark & 5-Seed Full Ablation Study (Baselines vs. Search vs. Single-Loop vs. QD-NoMeta vs. Perturb-RSI)
  Exp 2: Goodhart's Law & Reward-Hacking Counter-Experiment (Unguarded-RSI vs. Guarded Perturb-RSI)
  Exp 3: Inner-Loop Model Collapse Counter-Experiment (No-ST vs. Replacement Collapse vs. Accumulation Filtered-EM)
  Exp 4: Second-Order Recursion Direct Proof (Domain A -> Domain B Meta-Policy Transfer: M_0 vs. M_T)
  Exp 5: Detailed Trajectory, Biological Mechanism Audit & Per-Perturbation Sealed Test Predictions
"""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
import sys
import time
from typing import Dict, List
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from perturb_rsi.baselines import ControlMeanBaseline, RidgeLinearBaseline, SystematicShiftBaseline
from perturb_rsi.benchmark import generate_perturb_benchmark
from perturb_rsi.engine import PerturbRSIEngine, RSIRunResult
from perturb_rsi.harness import BioHarnessConfig, HarnessExecutor, create_seed_harness
from perturb_rsi.meta_policy import RecursiveMetaPolicy
from perturb_rsi.verifier import GuardedBioVerifier, donor_cluster_bootstrap_ci, evaluate_predictions


RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

SEEDS = [42, 43, 44, 45, 46]
MAIN_BUDGET = 32
TRANSFER_BUDGET = 24


def _aggregate_metric(dicts: List[Dict[str, float]], key: str) -> Dict[str, float]:
    vals = [float(d[key]) for d in dicts]
    return {
        "mean": float(np.mean(vals)),
        "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
        "values": vals,
    }


def run_exp1_and_exp2() -> Dict[str, object]:
    """Exp 1 (Main Ablations) + Exp 2 (Goodhart / Unguarded-RSI Counter-Experiment)."""
    print("=" * 72)
    print("Running Exp 1 (Main Ablations, 5 seeds) & Exp 2 (Goodhart Counter-Exp)")
    print("=" * 72)

    verifier = GuardedBioVerifier()
    modes = ["random_search", "greedy_single_loop", "archive_no_meta", "perturb_rsi", "unguarded_rsi"]
    baseline_records: Dict[str, List[Dict[str, float]]] = {
        "Control-Mean": [],
        "Systematic-Shift": [],
        "Ridge-Linear": [],
        "Seed-H0": [],
    }
    mode_results: Dict[str, List[RSIRunResult]] = {m: [] for m in modes}
    trajectories_rows: List[Dict[str, object]] = []
    bootstrap_cis: Dict[str, Dict[str, List[float]]] = {}

    for s_idx, seed in enumerate(SEEDS):
        bm = generate_perturb_benchmark(seed=seed, domain_name="DomainA_K562_Immune")
        # Fixed baselines
        ctrl_means_tr = {d: bm.control_cells[d].mean(axis=0) for d in bm.train_donors}
        train_mean_delta = np.mean([s.cells.mean(axis=0) - ctrl_means_tr[s.donor] for s in bm.train_samples], axis=0)

        for b_cls in [ControlMeanBaseline, SystematicShiftBaseline, RidgeLinearBaseline]:
            b = b_cls().fit(bm)
            preds = b.predict_samples(bm.test_samples)
            m = evaluate_predictions(
                samples=bm.test_samples,
                preds=preds,
                control_cells=bm.control_cells,
                train_mean_delta=train_mean_delta,
                use_ground_truth=True,
                single_pred_fn=lambda p, _b=b: _b.predict_delta(p, bm.test_donors[0]),
            )
            baseline_records[b.name].append(m)
            if s_idx == 0 and b.name == "Ridge-Linear":
                ci = donor_cluster_bootstrap_ci(bm.test_samples, preds, bm.control_cells, train_mean_delta, use_ground_truth=True)
                bootstrap_cis["Ridge-Linear"] = {k: list(v) for k, v in ci.items()}

        # Run all 5 evolutionary / RSI modes
        for mode in modes:
            t0 = time.perf_counter()
            eng = PerturbRSIEngine(benchmark=bm, mode=mode, budget=MAIN_BUDGET, seed=seed * 10 + 1)
            res = eng.run()
            dt = time.perf_counter() - t0
            mode_results[mode].append(res)
            if mode == "perturb_rsi":
                baseline_records["Seed-H0"].append(res.seed_test_metrics)
                if s_idx == 0:
                    # Re-fit best harness on seed 0 for bootstrap CI and saved Python spec
                    ex = HarnessExecutor()
                    best_tr = ex.fit(res.best_config, bm, seed=seed * 10 + 1)
                    best_preds = best_tr.predict_samples(bm.test_samples)
                    ci = donor_cluster_bootstrap_ci(
                        bm.test_samples, best_preds, bm.control_cells, best_tr.train_mean_delta, use_ground_truth=True
                    )
                    bootstrap_cis["Perturb-RSI"] = {k: list(v) for k, v in ci.items()}
                    # Save exported executable Python spec of evolved champion Harness!
                    (RESULTS_DIR / "evolved_champion_harness.py").write_text(
                        res.best_config.to_python_spec("evolved_champion_harness") + "\n", encoding="utf-8"
                    )

            for rec in res.history:
                trajectories_rows.append(
                    {
                        "seed": seed,
                        "mode": mode,
                        "step": rec.step,
                        "operator": rec.operator,
                        "mutation_desc": rec.mutation_desc,
                        "audit_passed": rec.audit_passed,
                        "val_score": rec.val_score,
                        "best_val_score": rec.best_val_score,
                        "accepted": rec.accepted,
                        "is_new_best": rec.is_new_best,
                        "archive_coverage": rec.archive_coverage,
                        "policy_entropy": rec.policy_entropy,
                        "num_macros": rec.num_macros,
                        "val_de_pearson": rec.val_de_pearson,
                        "val_systema_pearson": rec.val_systema_pearson,
                        "val_all_gene_pearson": rec.val_all_gene_pearson,
                        "test_de_pearson": rec.champion_test_de_pearson,
                        "test_systema_pearson": rec.champion_test_systema_pearson,
                        "test_epistasis_pearson": rec.champion_test_epistasis_pearson,
                        "test_de_dir_acc": rec.champion_test_de_dir_acc,
                        "test_de_mse": rec.champion_test_de_mse,
                        "test_all_gene_pearson": rec.champion_test_all_gene_pearson,
                    }
                )
            print(
                f"  [seed={seed}] {mode:18s} | Val={res.best_val_score:.4f} | "
                f"Test DE-r={res.best_test_metrics['de_pearson']:.4f} | "
                f"Sys-r={res.best_test_metrics['systema_pearson']:.4f} | "
                f"Epi-r={res.best_test_metrics['epistasis_pearson']:.4f} | "
                f"AllG-r={res.best_test_metrics['all_gene_pearson']:.4f} | "
                f"DE-MSE={res.best_test_metrics['de_mse']:.4f} ({dt:.1f}s)"
            )

    # Save trajectory CSV
    traj_df = pd.DataFrame(trajectories_rows)
    traj_df.to_csv(RESULTS_DIR / "exp1_exp2_trajectories.csv", index=False)

    # Build summary table across all baselines & modes
    summary_table: Dict[str, Dict[str, object]] = {}
    metric_keys = [
        "all_gene_pearson",
        "de_pearson",
        "single_de_pearson",
        "combo_de_pearson",
        "systema_pearson",
        "epistasis_pearson",
        "de_dir_acc",
        "de_mse",
    ]
    for b_name, recs in baseline_records.items():
        summary_table[b_name] = {k: _aggregate_metric(recs, k) for k in metric_keys}

    for mode in modes:
        res_list = mode_results[mode]
        test_dicts = [r.best_test_metrics for r in res_list]
        summary_table[mode] = {
            **{k: _aggregate_metric(test_dicts, k) for k in metric_keys},
            "best_val_score": {
                "mean": float(np.mean([r.best_val_score for r in res_list])),
                "std": float(np.std([r.best_val_score for r in res_list], ddof=1)),
            },
            "accepted_count_mean": float(np.mean([r.accepted_count for r in res_list])),
            "improvement_count_mean": float(np.mean([r.improvement_count for r in res_list])),
            "rejected_audit_count_mean": float(np.mean([r.rejected_audit_count for r in res_list])),
        }

    # Extract representative seed-0 Perturb-RSI meta-policy + evolved config + lineage for Exp 4 & Exp 5
    rep_rsi = mode_results["perturb_rsi"][0]
    all_meta_states = [r.meta_policy_state for r in mode_results["perturb_rsi"]]

    out = {
        "seeds": SEEDS,
        "budget": MAIN_BUDGET,
        "summary_table": summary_table,
        "bootstrap_cis_seed42": bootstrap_cis,
        "representative_seed42_best_config": asdict(rep_rsi.best_config),
        "representative_seed42_meta_policy": rep_rsi.meta_policy_state,
        "all_seed_meta_policies": all_meta_states,
        "all_seed_best_configs": [asdict(r.best_config) for r in mode_results["perturb_rsi"]],
        "unguarded_seed42_best_config": asdict(mode_results["unguarded_rsi"][0].best_config),
    }
    (RESULTS_DIR / "exp1_exp2_summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def run_exp3_model_collapse() -> Dict[str, object]:
    """Exp 3: Inner-Loop Model Collapse (Replacement vs. Accumulation Filtered-EM over 7 generations)."""
    print("\n" + "=" * 72)
    print("Running Exp 3 (Inner-Loop Model Collapse: Replacement vs. Accumulation)")
    print("=" * 72)

    executor = HarnessExecutor()
    verifier = GuardedBioVerifier()
    max_gen = 7
    rows: List[Dict[str, object]] = []

    base_cfg = BioHarnessConfig(
        donor_centering="donor_residualized",
        escape_filter="em_posterior",
        escape_threshold=0.55,
        graph_hops=2,
        graph_denoising="adaptive_shrink",
        graph_prune_quantile=0.35,
        feature_mode="prior_plus_grn_svd",
        arch_family="graph_epistatic_net",
        epistasis_mode="low_rank_bilinear",
        loss_fn="systema_residual_loss",
        use_target_knockdown_prior=True,
        hidden_dim=64,
        epi_dim=24,
        lr=0.012,
        weight_decay=0.025,
        epochs=115,
        self_train_mode="off",
        self_train_rounds=0,
        ensemble_k=2,
    )

    for seed in SEEDS:
        bm = generate_perturb_benchmark(seed=seed, domain_name="DomainA_K562_Immune")
        for st_mode in ["replace_collapse", "accumulate_filtered_em"]:
            for gen in range(0, max_gen + 1):
                cfg = BioHarnessConfig(**asdict(base_cfg))
                cfg.self_train_mode = "off" if gen == 0 else st_mode
                cfg.self_train_rounds = gen
                trained = executor.fit(cfg, bm, seed=seed * 17 + 3)
                test_m = verifier.evaluate_sealed_test(trained, bm)
                preds_test = trained.predict_samples(bm.test_samples)
                # Tail gene variance (95th-5th percentile spread across predicted shifts)
                tail_spread = float(np.quantile(preds_test, 0.95) - np.quantile(preds_test, 0.05))
                rows.append(
                    {
                        "seed": seed,
                        "st_mode": st_mode,
                        "generation": gen,
                        "test_de_pearson": test_m["de_pearson"],
                        "test_systema_pearson": test_m["systema_pearson"],
                        "test_epistasis_pearson": test_m["epistasis_pearson"],
                        "test_de_mse": test_m["de_mse"],
                        "pred_tail_spread": tail_spread,
                        "target_std": trained.self_train_diagnostics["target_tail_std"][-1],
                    }
                )
        print(f"  [seed={seed}] completed generations 0..{max_gen}")

    df = pd.DataFrame(rows)
    df.to_csv(RESULTS_DIR / "exp3_model_collapse.csv", index=False)

    summary = (
        df.groupby(["st_mode", "generation"])[
            ["test_de_pearson", "test_systema_pearson", "test_epistasis_pearson", "test_de_mse", "pred_tail_spread"]
        ]
        .agg(["mean", "std"])
    )
    summary_json: Dict[str, Dict[str, Dict[str, float]]] = {}
    for (mode, gen), row in summary.iterrows():
        summary_json.setdefault(str(mode), {})[str(gen)] = {
            f"{col}_{stat}": float(row[(col, stat)])
            for col in ["test_de_pearson", "test_systema_pearson", "test_epistasis_pearson", "test_de_mse", "pred_tail_spread"]
            for stat in ["mean", "std"]
        }
    (RESULTS_DIR / "exp3_model_collapse_summary.json").write_text(json.dumps(summary_json, indent=2), encoding="utf-8")
    for st_mode in ["replace_collapse", "accumulate_filtered_em"]:
        g0 = summary_json[st_mode]["0"]
        g7 = summary_json[st_mode][str(max_gen)]
        print(
            f"  {st_mode:24s} | Gen0 DE-r={g0['test_de_pearson_mean']:.4f}, Tail={g0['pred_tail_spread_mean']:.3f} -> "
            f"Gen{max_gen} DE-r={g7['test_de_pearson_mean']:.4f}, Tail={g7['pred_tail_spread_mean']:.3f}"
        )
    return summary_json


def run_exp4_meta_transfer(exp1_data: Dict[str, object]) -> Dict[str, object]:
    """Exp 4: Direct Proof of Second-Order Recursion via Domain A -> Domain B Meta-Policy Transfer.

    Domain B has a completely independent GRN topology, higher escaping-cell rate (0.31),
    noisier prior graph (missing=0.33, spurious=0.42), and stronger combinatorial epistasis.
    We compare:
      - Fresh M_0 (scratch Perturb-RSI on Domain B)
      - Transferred M_T (frozen): Meta-policy learned on Domain A, frozen on Domain B
      - Transferred M_T (continuing): Meta-policy learned on Domain A, continuing recursive updates on Domain B
    """
    print("\n" + "=" * 72)
    print("Running Exp 4 (Second-Order Recursion Proof: Meta-Policy Transfer A -> B)")
    print("=" * 72)

    all_meta_dicts = exp1_data["all_seed_meta_policies"]
    rows: List[Dict[str, object]] = []
    ridge_scores_b: List[float] = []

    transfer_modes = [
        ("fresh_M0", None, False),
        ("transferred_MT_frozen", True, True),
        ("transferred_MT_adapt", True, False),
    ]
    per_mode_final: Dict[str, List[Dict[str, float]]] = {m: [] for m, _, _ in transfer_modes}
    steps_to_threshold: Dict[str, List[int]] = {m: [] for m, _, _ in transfer_modes}
    early_auc: Dict[str, List[float]] = {m: [] for m, _, _ in transfer_modes}
    hit_rates: Dict[str, List[float]] = {m: [] for m, _, _ in transfer_modes}

    for i, seed in enumerate(SEEDS):
        bm_b = generate_perturb_benchmark(
            seed=seed + 500,
            domain_name="DomainB_PrimaryPBMC_Hard",
            escape_rate=0.31,
            prior_missing_rate=0.33,
            prior_spurious_rate=0.42,
            epistasis_strength=0.95,
        )
        ctrl_means_tr = {d: bm_b.control_cells[d].mean(axis=0) for d in bm_b.train_donors}
        train_mean_delta = np.mean([s.cells.mean(axis=0) - ctrl_means_tr[s.donor] for s in bm_b.train_samples], axis=0)
        ridge = RidgeLinearBaseline().fit(bm_b)
        ridge_m = evaluate_predictions(
            bm_b.test_samples, ridge.predict_samples(bm_b.test_samples), bm_b.control_cells, train_mean_delta, use_ground_truth=True
        )
        ridge_scores_b.append(ridge_m["de_pearson"])

        # Pool meta-policy from matching seed on Domain A
        learned_mp = RecursiveMetaPolicy.from_dict(all_meta_dicts[i], frozen=False)  # type: ignore[index]

        for label, use_mt, freeze_mt in transfer_modes:
            init_mp = learned_mp if use_mt else None
            eng = PerturbRSIEngine(
                benchmark=bm_b,
                mode="perturb_rsi",
                budget=TRANSFER_BUDGET,
                seed=seed * 23 + 7,
                initial_meta_policy=init_mp,
                freeze_meta_policy=freeze_mt,
            )
            res = eng.run()
            per_mode_final[label].append(res.best_test_metrics)
            hit_rates[label].append(res.improvement_count / TRANSFER_BUDGET)

            # Iterations needed to reach Test DE-Pearson >= 0.72 (or budget+1 if never)
            hit_step = TRANSFER_BUDGET + 1
            for rec in res.history:
                if rec.champion_test_de_pearson >= 0.72 and hit_step > TRANSFER_BUDGET:
                    hit_step = rec.step
                rows.append(
                    {
                        "seed": seed,
                        "transfer_mode": label,
                        "step": rec.step,
                        "best_val_score": rec.best_val_score,
                        "test_de_pearson": rec.champion_test_de_pearson,
                        "test_systema_pearson": rec.champion_test_systema_pearson,
                        "test_epistasis_pearson": rec.champion_test_epistasis_pearson,
                        "accepted": rec.accepted,
                        "is_new_best": rec.is_new_best,
                    }
                )
            steps_to_threshold[label].append(hit_step)
            # Area under Test DE-Pearson curve over first 12 steps (sample efficiency!)
            early_vals = [r.champion_test_de_pearson for r in res.history if 1 <= r.step <= 12]
            early_auc[label].append(float(np.mean(early_vals)))

        print(
            f"  [seed={seed}] DomainB Ridge DE-r={ridge_m['de_pearson']:.4f} | "
            f"fresh_M0={per_mode_final['fresh_M0'][-1]['de_pearson']:.4f} (early={early_auc['fresh_M0'][-1]:.4f}) | "
            f"M_T_frozen={per_mode_final['transferred_MT_frozen'][-1]['de_pearson']:.4f} (early={early_auc['transferred_MT_frozen'][-1]:.4f}) | "
            f"M_T_adapt={per_mode_final['transferred_MT_adapt'][-1]['de_pearson']:.4f} (early={early_auc['transferred_MT_adapt'][-1]:.4f})"
        )

    pd.DataFrame(rows).to_csv(RESULTS_DIR / "exp4_meta_transfer.csv", index=False)
    summary = {
        "domain_b_ridge_de_pearson_mean": float(np.mean(ridge_scores_b)),
        "modes": {},
    }
    for label, _, _ in transfer_modes:
        summary["modes"][label] = {
            "final_test_de_pearson": _aggregate_metric(per_mode_final[label], "de_pearson"),
            "final_test_systema_pearson": _aggregate_metric(per_mode_final[label], "systema_pearson"),
            "final_test_epistasis_pearson": _aggregate_metric(per_mode_final[label], "epistasis_pearson"),
            "early12_test_de_pearson_mean": float(np.mean(early_auc[label])),
            "early12_test_de_pearson_std": float(np.std(early_auc[label], ddof=1)),
            "steps_to_072_mean": float(np.mean(steps_to_threshold[label])),
            "positive_improvement_rate_mean": float(np.mean(hit_rates[label])),
        }
    (RESULTS_DIR / "exp4_meta_transfer_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def run_exp5_mechanism_audit(exp1_data: Dict[str, object]) -> Dict[str, object]:
    """Exp 5: Component-by-component ablation & per-perturbation OOD scatter audit on seed 42."""
    print("\n" + "=" * 72)
    print("Running Exp 5 (Biological Mechanism & Per-Perturbation OOD Audit)")
    print("=" * 72)

    bm = generate_perturb_benchmark(seed=42, domain_name="DomainA_K562_Immune")
    executor = HarnessExecutor()
    verifier = GuardedBioVerifier()

    # Stepwise biological upgrade ladder matching autonomous evolution stages
    stages = [
        ("S0_Seed_H0", create_seed_harness()),
        (
            "S1_+DonorCenter+EscapeEM",
            BioHarnessConfig(
                **{**asdict(create_seed_harness()), "donor_centering": "donor_residualized", "escape_filter": "em_posterior"}
            ),
        ),
        (
            "S2_+DenoisedGraph2Hop",
            BioHarnessConfig(
                **{
                    **asdict(create_seed_harness()),
                    "donor_centering": "donor_residualized",
                    "escape_filter": "em_posterior",
                    "graph_hops": 2,
                    "graph_denoising": "adaptive_shrink",
                    "feature_mode": "prior_plus_grn_svd",
                    "arch_family": "graph_residual_mlp",
                    "use_target_knockdown_prior": True,
                    "weight_decay": 0.025,
                    "lr": 0.012,
                }
            ),
        ),
        (
            "S3_+BilinearEpistasis+SystemaLoss",
            BioHarnessConfig(
                **{
                    **asdict(create_seed_harness()),
                    "donor_centering": "donor_residualized",
                    "escape_filter": "em_posterior",
                    "graph_hops": 2,
                    "graph_denoising": "adaptive_shrink",
                    "feature_mode": "prior_plus_grn_svd",
                    "arch_family": "graph_epistatic_net",
                    "epistasis_mode": "low_rank_bilinear",
                    "loss_fn": "systema_residual_loss",
                    "use_target_knockdown_prior": True,
                    "weight_decay": 0.025,
                    "lr": 0.012,
                }
            ),
        ),
        (
            "S4_Evolved_PerturbRSI_Champion",
            BioHarnessConfig(**exp1_data["representative_seed42_best_config"]),  # type: ignore[arg-type]
        ),
    ]

    stage_results: List[Dict[str, object]] = []
    scatter_rows: List[Dict[str, object]] = []

    for name, cfg in stages:
        tr = executor.fit(cfg, bm, seed=421)
        val_r = verifier.evaluate_val(tr, bm)
        test_m = verifier.evaluate_sealed_test(tr, bm)
        stage_results.append(
            {
                "stage": name,
                "val_score": val_r.verifier_score,
                "pruned_prior_edge_frac": tr.trace.pruned_prior_edge_frac,
                "mean_escape_weight": tr.trace.mean_escape_weight,
                **test_m,
            }
        )
        print(
            f"  {name:34s} | Val={val_r.verifier_score:.4f} | "
            f"DE-r={test_m['de_pearson']:.4f} | Sys-r={test_m['systema_pearson']:.4f} | "
            f"Epi-r={test_m['epistasis_pearson']:.4f} | DE-MSE={test_m['de_mse']:.4f}"
        )

        if name in ("S0_Seed_H0", "S4_Evolved_PerturbRSI_Champion"):
            preds = tr.predict_samples(bm.test_samples)
            for i, s in enumerate(bm.test_samples):
                t = s.true_delta
                p = preds[i]
                de_idx = np.argsort(np.abs(t))[-25:]
                r_de = float(np.corrcoef(p[de_idx], t[de_idx])[0, 1])
                r_sys = float(np.corrcoef(p - tr.train_mean_delta, t - tr.train_mean_delta)[0, 1])
                scatter_rows.append(
                    {
                        "stage": name,
                        "pert": "+".join(bm.gene_names[g] for g in s.pert),
                        "is_combo": len(s.pert) == 2,
                        "de_pearson": r_de,
                        "systema_pearson": r_sys,
                        "de_mse": float(np.mean((p[de_idx] - t[de_idx]) ** 2)),
                    }
                )

    pd.DataFrame(scatter_rows).to_csv(RESULTS_DIR / "exp5_per_perturbation_ood.csv", index=False)
    out = {"stage_ladder": stage_results}
    (RESULTS_DIR / "exp5_mechanism_audit.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def main() -> None:
    t_start = time.perf_counter()
    exp1_data = run_exp1_and_exp2()
    run_exp3_model_collapse()
    run_exp4_meta_transfer(exp1_data)
    run_exp5_mechanism_audit(exp1_data)
    print(f"\nAll 5 experiments completed in {time.perf_counter() - t_start:.1f}s! Results saved in {RESULTS_DIR}")


if __name__ == "__main__":
    main()
