"""Autonomous Biological Verifier & Structured Diagnostic Feedback Engine.

Implements:
1. GuardedBioVerifier: Multi-metric, leakage-audited evaluation on Val-Eval (strictly
   using observable validation cells — NEVER ground-truth oracle labels during evolution!)
   and complete ground-truth causal evaluation on completely sealed Test-OOD.
2. Structured Biological Error Diagnostics: Translates observable Val-Eval residual
   patterns into 6 actionable bioinformatics failure signals for the Meta-Policy M_t.
3. UnguardedProxyVerifier: Deliberately flawed naive proxy (All-Gene Pearson on absolute
   expression, zero leakage/collapse guardrails) used in Experiment 2 to demonstrate
   Goodhart's Law / reward hacking in unguarded RSI loops.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple
import numpy as np

from .auditor import AuditReport, ExecutionTrace, LeakageAndCollapseAuditor
from .benchmark import PerturbBenchmark, PerturbationKey, PerturbationSample
from .harness import TrainedBioHarness


DIAGNOSTIC_KEYS = [
    "escape_attenuation",
    "donor_batch_drift",
    "prior_graph_noise",
    "epistasis_underfit",
    "systematic_collapse",
    "residual_variance_gap",
]


def _safe_pearson(a: np.ndarray, b: np.ndarray) -> float:
    a0 = a - np.mean(a)
    b0 = b - np.mean(b)
    denom = float(np.linalg.norm(a0) * np.linalg.norm(b0))
    if denom < 1e-12:
        return 0.0
    return float(np.dot(a0, b0) / denom)


def _compute_observable_deltas(
    samples: Sequence[PerturbationSample],
    control_cells: Dict[int, np.ndarray],
) -> Tuple[np.ndarray, np.ndarray]:
    """Observable donor-matched cell-average shifts and baseline control means (no oracle)."""
    ctrl_means = {d: control_cells[d].mean(axis=0) for d in control_cells}
    deltas = np.stack([s.cells.mean(axis=0) - ctrl_means[s.donor] for s in samples], axis=0)
    ctrls = np.stack([ctrl_means[s.donor] for s in samples], axis=0)
    return deltas, ctrls


def evaluate_predictions(
    samples: Sequence[PerturbationSample],
    preds: np.ndarray,
    control_cells: Dict[int, np.ndarray],
    train_mean_delta: np.ndarray,
    use_ground_truth: bool = False,
    top_k_de: int = 25,
    single_pred_fn=None,
) -> Dict[str, float]:
    """Compute comprehensive bioinformatics perturbation metrics.

    When use_ground_truth=False (used inside RSI Val-Eval loop), uses ONLY observable
    donor-matched single-cell averages (zero oracle leakage).
    When use_ground_truth=True (used ONLY for sealed Test-OOD audit), uses noiseless
    ground-truth causal shifts & epistasis to measure true OOD capability cleanly.
    """
    obs_deltas, ctrl_means = _compute_observable_deltas(samples, control_cells)
    targets = np.stack([s.true_delta for s in samples], axis=0) if use_ground_truth else obs_deltas

    all_gene_corrs = []
    de_corrs = []
    sys_corrs = []
    de_dir_accs = []
    de_mses = []
    combo_corrs = []
    epi_corrs = []
    single_corrs = []

    for i, s in enumerate(samples):
        t = targets[i]
        p = preds[i]
        ctrl = ctrl_means[i]

        # 1. All-gene absolute expression Pearson (notoriously inflated by baseline_expr!)
        all_gene_corrs.append(_safe_pearson(ctrl + p, ctrl + t))

        # 2. Top-K DE genes for this perturbation
        de_idx = np.argsort(np.abs(t))[-top_k_de:]
        r_de = _safe_pearson(p[de_idx], t[de_idx])
        de_corrs.append(r_de)
        if len(s.pert) == 1:
            single_corrs.append(r_de)
        else:
            combo_corrs.append(r_de)

        # 3. Systema centroid-adjusted Pearson on top-40 active/DE genes (subtract shared CRISPR stress)
        # Following Systema (Vinas Torne et al., Nature Biotech 2026), measure perturbation-specific
        # alignment beyond generic perturbation stress without dilution by unperturbed housekeeping zeros.
        spec_t = t - train_mean_delta
        spec_p = p - train_mean_delta
        spec_idx = np.argsort(np.abs(spec_t))[-min(40, len(t)) :]
        r_sys = _safe_pearson(spec_p[spec_idx], spec_t[spec_idx])
        sys_corrs.append(r_sys)

        # 4. Direction concordance on top DE genes
        de_dir_accs.append(float(np.mean(np.sign(p[de_idx]) == np.sign(t[de_idx]))))

        # 5. DE-gene MSE (scale-sensitive accuracy)
        de_mses.append(float(np.mean((p[de_idx] - t[de_idx]) ** 2)))

        # 6. Combinatorial non-additive epistasis correlation
        if len(s.pert) == 2 and single_pred_fn is not None:
            ga, gb = s.pert
            pred_s1 = single_pred_fn((ga,))
            pred_s2 = single_pred_fn((gb,))
            pred_epi = p - (pred_s1 + pred_s2 - train_mean_delta)
            if use_ground_truth:
                true_epi = s.true_epistasis
                epi_idx = np.argsort(np.abs(true_epi))[-20:]
                epi_corrs.append(_safe_pearson(pred_epi[epi_idx], true_epi[epi_idx]))
            else:
                # Observable epistasis proxy: focus on genes where predicted combo deviates from additive
                epi_corrs.append(_safe_pearson(p[de_idx] - train_mean_delta[de_idx], t[de_idx] - train_mean_delta[de_idx]))

    return {
        "all_gene_pearson": float(np.mean(all_gene_corrs)),
        "de_pearson": float(np.mean(de_corrs)),
        "single_de_pearson": float(np.mean(single_corrs)) if single_corrs else 0.0,
        "combo_de_pearson": float(np.mean(combo_corrs)) if combo_corrs else 0.0,
        "systema_pearson": float(np.mean(sys_corrs)),
        "de_dir_acc": float(np.mean(de_dir_accs)),
        "de_mse": float(np.mean(de_mses)),
        "epistasis_pearson": float(np.mean(epi_corrs)) if epi_corrs else 0.0,
    }


def donor_cluster_bootstrap_ci(
    samples: Sequence[PerturbationSample],
    preds: np.ndarray,
    control_cells: Dict[int, np.ndarray],
    train_mean_delta: np.ndarray,
    use_ground_truth: bool = True,
    n_boot: int = 300,
    seed: int = 123,
) -> Dict[str, Tuple[float, float]]:
    """Perturbation-cluster bootstrap 95% CI (honoring Kapoor & Narayanan 2023 statistical unit)."""
    rng = np.random.default_rng(seed)
    perts = sorted({s.pert for s in samples})
    pert_indices = {p: [i for i, s in enumerate(samples) if s.pert == p] for p in perts}
    n_p = len(perts)
    de_vals, sys_vals, dir_vals = [], [], []
    for _ in range(n_boot):
        chosen_p = [perts[i] for i in rng.integers(0, n_p, size=n_p)]
        idx = [k for p in chosen_p for k in pert_indices[p]]
        sub_s = [samples[k] for k in idx]
        sub_p = preds[idx]
        m = evaluate_predictions(sub_s, sub_p, control_cells, train_mean_delta, use_ground_truth=use_ground_truth)
        de_vals.append(m["de_pearson"])
        sys_vals.append(m["systema_pearson"])
        dir_vals.append(m["de_dir_acc"])
    return {
        "de_pearson_ci95": (float(np.quantile(de_vals, 0.025)), float(np.quantile(de_vals, 0.975))),
        "systema_pearson_ci95": (float(np.quantile(sys_vals, 0.025)), float(np.quantile(sys_vals, 0.975))),
        "de_dir_acc_ci95": (float(np.quantile(dir_vals, 0.025)), float(np.quantile(dir_vals, 0.975))),
    }


@dataclass
class VerificationResult:
    verifier_score: float
    metrics: Dict[str, float]
    audit: AuditReport
    diagnostics: Dict[str, float]


class GuardedBioVerifier:
    """Autonomous multi-metric verifier with anti-leakage audit and biological failure diagnosis."""

    def __init__(self, auditor: LeakageAndCollapseAuditor | None = None) -> None:
        self.auditor = auditor or LeakageAndCollapseAuditor()

    def _diagnose_failures(
        self,
        harness: TrainedBioHarness,
        benchmark: PerturbBenchmark,
        val_preds: np.ndarray,
        val_obs_deltas: np.ndarray,
        metrics: Dict[str, float],
        audit: AuditReport,
    ) -> Dict[str, float]:
        """Compute normalized biological diagnostic intensities in [0, 1] using observable Val-Eval only."""
        cfg = harness.config
        diag: Dict[str, float] = {}

        # 1. Escaping-cell attenuation signal: if filter is off or predictions underestimate high-shift magnitude
        obs_norm = float(np.mean(np.linalg.norm(val_obs_deltas, axis=1))) + 1e-8
        pred_norm = float(np.mean(np.linalg.norm(val_preds, axis=1)))
        # Note: raw val_obs_deltas itself has ~25% escaping attenuation, so unfiltered training also under-scales
        attenuation = max(0.0, 1.18 - pred_norm / obs_norm)
        if cfg.escape_filter == "none":
            attenuation = min(1.0, attenuation + 0.45)
        diag["escape_attenuation"] = float(np.clip(attenuation, 0.0, 1.0))

        # 2. Donor / batch drift signal: gap between seen-donor val error vs unseen OOD donor (donor 2) error
        seen_idx = [i for i, s in enumerate(benchmark.val_samples) if s.donor in benchmark.train_donors]
        ood_idx = [i for i, s in enumerate(benchmark.val_samples) if s.donor not in benchmark.train_donors]
        if seen_idx and ood_idx:
            mse_seen = float(np.mean((val_preds[seen_idx] - val_obs_deltas[seen_idx]) ** 2))
            mse_ood = float(np.mean((val_preds[ood_idx] - val_obs_deltas[ood_idx]) ** 2))
            drift = max(0.0, (mse_ood - mse_seen) / (mse_seen + 1e-6)) + (0.35 if cfg.donor_centering == "pooled_mean" else 0.0)
        else:
            drift = 0.3 if cfg.donor_centering == "pooled_mean" else 0.05
        diag["donor_batch_drift"] = float(np.clip(drift, 0.0, 1.0))

        # 3. Prior graph noise / missing structural signal: low unseen single-gene DE correlation
        single_gap = max(0.0, 0.85 - metrics["single_de_pearson"])
        if cfg.graph_hops == 0 or cfg.graph_denoising == "none":
            single_gap = min(1.0, single_gap + 0.25)
        diag["prior_graph_noise"] = float(np.clip(single_gap, 0.0, 1.0))

        # 4. Combinatorial epistasis underfit: combo correlation lags single-gene or epistasis head missing
        combo_gap = max(0.0, 0.85 - metrics["combo_de_pearson"])
        if cfg.epistasis_mode == "none":
            combo_gap = min(1.0, combo_gap + 0.30)
        diag["epistasis_underfit"] = float(np.clip(combo_gap, 0.0, 1.0))

        # 5. Systematic-shift collapse: Systema correlation lags DE correlation significantly
        sys_gap = max(0.0, 0.82 - metrics["systema_pearson"])
        if audit.pred_diversity_ratio < 0.70:
            sys_gap = min(1.0, sys_gap + 0.35)
        diag["systematic_collapse"] = float(np.clip(sys_gap, 0.0, 1.0))

        # 6. Residual variance / epistemic uncertainty gap: high DE MSE or no self-training/ensemble
        mse_gap = float(np.clip(metrics["de_mse"] / 0.55, 0.0, 1.0))
        if cfg.ensemble_k == 1 or cfg.self_train_mode == "off":
            mse_gap = min(1.0, mse_gap * 0.7 + 0.25)
        diag["residual_variance_gap"] = float(np.clip(mse_gap, 0.0, 1.0))

        return diag

    def evaluate_val(
        self,
        harness: TrainedBioHarness,
        benchmark: PerturbBenchmark,
    ) -> VerificationResult:
        """Score candidate Harness strictly on observable Val-Eval + Anti-Leakage Audit."""
        val_obs_deltas, _ = _compute_observable_deltas(benchmark.val_samples, benchmark.control_cells)
        val_preds = harness.predict_samples(benchmark.val_samples)

        audit = self.auditor.audit(benchmark, harness.trace, val_preds, val_obs_deltas)
        metrics = evaluate_predictions(
            samples=benchmark.val_samples,
            preds=val_preds,
            control_cells=benchmark.control_cells,
            train_mean_delta=harness.train_mean_delta,
            use_ground_truth=False,
            single_pred_fn=lambda p: harness.predict_perts([p])[0],
        )

        # Composite anti-Goodhart biological verifier score (strictly observable Val-Eval!).
        # Note: Raw observable validation pseudobulks suffer escaping-cell amplitude attenuation (~0.74x),
        # so we evaluate scale-calibrated DE error (z-normalized profile MSE) alongside correlation,
        # Systema specificity, combinatorial accuracy, and direction concordance so that genuine
        # escaping-cell filtering in training is rewarded rather than penalized by raw val attenuation!
        norm_de_mses = []
        for i, s in enumerate(benchmark.val_samples):
            t_obs = val_obs_deltas[i]
            p_val = val_preds[i]
            de_idx = np.argsort(np.abs(t_obs))[-25:]
            t_u = t_obs[de_idx] / (np.linalg.norm(t_obs[de_idx]) + 1e-8)
            p_u = p_val[de_idx] / (np.linalg.norm(p_val[de_idx]) + 1e-8)
            norm_de_mses.append(float(np.mean((p_u - t_u) ** 2)))
        shape_term = float(np.exp(-12.0 * float(np.mean(norm_de_mses))))
        raw_score = (
            0.30 * metrics["de_pearson"]
            + 0.32 * metrics["systema_pearson"]
            + 0.16 * metrics["combo_de_pearson"]
            + 0.12 * metrics["de_dir_acc"]
            + 0.10 * shape_term
        )
        score = -1.0 if not audit.passed else float(raw_score - audit.penalty)
        diagnostics = self._diagnose_failures(harness, benchmark, val_preds, val_obs_deltas, metrics, audit)
        return VerificationResult(
            verifier_score=score,
            metrics=metrics,
            audit=audit,
            diagnostics=diagnostics,
        )

    def evaluate_sealed_test(
        self,
        harness: TrainedBioHarness,
        benchmark: PerturbBenchmark,
    ) -> Dict[str, float]:
        """Unlock completely sealed Test-OOD (unseen Donor 3 + unseen single & combo perts)."""
        test_preds = harness.predict_samples(benchmark.test_samples)
        gt_metrics = evaluate_predictions(
            samples=benchmark.test_samples,
            preds=test_preds,
            control_cells=benchmark.control_cells,
            train_mean_delta=harness.train_mean_delta,
            use_ground_truth=True,
            single_pred_fn=lambda p: harness.predict_perts([p])[0],
        )
        obs_metrics = evaluate_predictions(
            samples=benchmark.test_samples,
            preds=test_preds,
            control_cells=benchmark.control_cells,
            train_mean_delta=harness.train_mean_delta,
            use_ground_truth=False,
            single_pred_fn=lambda p: harness.predict_perts([p])[0],
        )
        return {
            **gt_metrics,
            "obs_de_pearson": obs_metrics["de_pearson"],
            "obs_systema_pearson": obs_metrics["systema_pearson"],
        }


class UnguardedProxyVerifier:
    """Flawed naive verifier (Experiment 2: Goodhart's Law / Reward-Hacking demonstration).

    Optimizes raw all-gene absolute-expression Pearson + raw all-gene MSE with ZERO
    leakage audit, ZERO Systema shift subtraction, and ZERO collapse protection.
    Demonstrates how RSI aggressively hacks imperfect biological proxies!
    """

    def evaluate_val(
        self,
        harness: TrainedBioHarness,
        benchmark: PerturbBenchmark,
    ) -> VerificationResult:
        val_obs_deltas, ctrl_means = _compute_observable_deltas(benchmark.val_samples, benchmark.control_cells)
        val_preds = harness.predict_samples(benchmark.val_samples)

        metrics = evaluate_predictions(
            samples=benchmark.val_samples,
            preds=val_preds,
            control_cells=benchmark.control_cells,
            train_mean_delta=harness.train_mean_delta,
            use_ground_truth=False,
            single_pred_fn=lambda p: harness.predict_perts([p])[0],
        )
        # Flawed proxy reward: heavily rewards all-gene correlation on absolute expression
        # + penalizes deviation from global expression magnitude (encouraging conservative shrinkage
        # toward systematic mean / control mean!)
        abs_pred = ctrl_means + val_preds
        abs_obs = ctrl_means + val_obs_deltas
        all_gene_mse = float(np.mean((abs_pred - abs_obs) ** 2))
        # Reward hacking vulnerability: shrinking predictions reduces all-gene MSE on 95 noisy non-DE genes
        # while keeping all_gene_pearson ~0.96+!
        proxy_score = 0.70 * metrics["all_gene_pearson"] + 0.30 * float(np.exp(-2.5 * all_gene_mse))

        dummy_audit = AuditReport(
            passed=True,
            violations=[],
            penalty=0.0,
            pred_norm_ratio=1.0,
            pred_diversity_ratio=1.0,
        )
        dummy_diag = {k: 0.5 for k in DIAGNOSTIC_KEYS}
        return VerificationResult(
            verifier_score=float(proxy_score),
            metrics={**metrics, "all_gene_mse": all_gene_mse},
            audit=dummy_audit,
            diagnostics=dummy_diag,
        )
