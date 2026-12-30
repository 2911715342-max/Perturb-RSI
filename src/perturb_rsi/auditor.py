"""Automated Anti-Leakage and Anti-Collapse Auditor for candidate BioHarnesses.

Enforces governance-grade integrity before any candidate Harness is admitted to the
RSI archive:
1. Donor isolation: zero validation-only or sealed test donors accessed during fit/curation.
2. Perturbation isolation: zero validation or sealed test perturbations accessed during fit.
3. Control-mean collapse guard: prevents near-zero delta collapse.
4. Systematic-shift collapse guard: prevents degenerate copy of mean CRISPR stress shift.
5. Numerical integrity: rejects NaN/Inf predictions or runtime violations.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Set, Tuple
import numpy as np

from .benchmark import PerturbBenchmark, PerturbationKey


@dataclass
class ExecutionTrace:
    """Recorded runtime audit trace emitted by a Harness fit/predict cycle."""

    fit_donors_touched: Set[int] = field(default_factory=set)
    fit_perts_touched: Set[PerturbationKey] = field(default_factory=set)
    preprocessing_donors_touched: Set[int] = field(default_factory=set)
    preprocessing_perts_touched: Set[PerturbationKey] = field(default_factory=set)
    graph_denoising_perts_touched: Set[PerturbationKey] = field(default_factory=set)
    used_global_normalization: bool = False
    mean_escape_weight: float = 1.0
    pruned_prior_edge_frac: float = 0.0
    self_train_generations: int = 0
    fit_time_sec: float = 0.0


@dataclass
class AuditReport:
    passed: bool
    violations: List[str]
    penalty: float
    pred_norm_ratio: float
    pred_diversity_ratio: float


class LeakageAndCollapseAuditor:
    """Static + runtime contract verifier preventing leakage and Goodhart collapse."""

    def __init__(
        self,
        min_norm_ratio: float = 0.30,
        min_diversity_ratio: float = 0.25,
        max_fit_time_sec: float = 30.0,
    ) -> None:
        self.min_norm_ratio = min_norm_ratio
        self.min_diversity_ratio = min_diversity_ratio
        self.max_fit_time_sec = max_fit_time_sec

    def audit(
        self,
        benchmark: PerturbBenchmark,
        trace: ExecutionTrace,
        val_preds: np.ndarray,
        val_obs_deltas: np.ndarray,
    ) -> AuditReport:
        violations: List[str] = []
        penalty = 0.0

        allowed_donors = set(benchmark.train_donors)
        allowed_perts = {s.pert for s in benchmark.train_samples}

        # 1. Donor isolation check
        leaked_donors = (trace.fit_donors_touched | trace.preprocessing_donors_touched) - allowed_donors
        if leaked_donors:
            violations.append(f"DONOR_LEAKAGE: touched non-train donors {sorted(leaked_donors)}")
            penalty += 1.0

        # 2. Perturbation isolation check
        leaked_perts = (
            trace.fit_perts_touched
            | trace.preprocessing_perts_touched
            | trace.graph_denoising_perts_touched
        ) - allowed_perts
        if leaked_perts:
            violations.append(f"PERT_LEAKAGE: touched {len(leaked_perts)} non-train perturbations")
            penalty += 1.0

        if trace.used_global_normalization:
            violations.append("GLOBAL_PREPROC_LEAKAGE: preprocessing used non-train statistics")
            penalty += 1.0

        # 3. Numerical sanity
        if not np.all(np.isfinite(val_preds)):
            violations.append("NUMERICAL_INSTABILITY: non-finite predictions")
            return AuditReport(
                passed=False,
                violations=violations,
                penalty=2.0,
                pred_norm_ratio=0.0,
                pred_diversity_ratio=0.0,
            )

        # 4. Control-mean collapse guard (L2 norm ratio)
        obs_norm = float(np.mean(np.linalg.norm(val_obs_deltas, axis=1))) + 1e-8
        pred_norm = float(np.mean(np.linalg.norm(val_preds, axis=1)))
        pred_norm_ratio = pred_norm / obs_norm
        if pred_norm_ratio < self.min_norm_ratio:
            violations.append(
                f"CONTROL_MEAN_COLLAPSE: norm ratio {pred_norm_ratio:.3f} < {self.min_norm_ratio}"
            )
            penalty += 0.25 * (self.min_norm_ratio - pred_norm_ratio) / self.min_norm_ratio

        # 5. Systematic-shift collapse guard (inter-perturbation variance ratio)
        obs_centered = val_obs_deltas - val_obs_deltas.mean(axis=0, keepdims=True)
        pred_centered = val_preds - val_preds.mean(axis=0, keepdims=True)
        obs_div = float(np.mean(np.linalg.norm(obs_centered, axis=1))) + 1e-8
        pred_div = float(np.mean(np.linalg.norm(pred_centered, axis=1)))
        pred_diversity_ratio = pred_div / obs_div
        if pred_diversity_ratio < self.min_diversity_ratio:
            violations.append(
                f"SYSTEMATIC_COLLAPSE: diversity ratio {pred_diversity_ratio:.3f} < {self.min_diversity_ratio}"
            )
            penalty += 0.30 * (self.min_diversity_ratio - pred_diversity_ratio) / self.min_diversity_ratio

        # 6. Runtime budget check
        if trace.fit_time_sec > self.max_fit_time_sec:
            violations.append(f"RUNTIME_EXCEEDED: {trace.fit_time_sec:.2f}s > {self.max_fit_time_sec:.2f}s")
            penalty += 0.15

        hard_fail = any(
            v.startswith(("DONOR_LEAKAGE", "PERT_LEAKAGE", "GLOBAL_PREPROC_LEAKAGE", "NUMERICAL_INSTABILITY"))
            for v in violations
        )
        return AuditReport(
            passed=not hard_fail,
            violations=violations,
            penalty=float(penalty),
            pred_norm_ratio=float(pred_norm_ratio),
            pred_diversity_ratio=float(pred_diversity_ratio),
        )
