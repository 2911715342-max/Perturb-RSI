"""Mandatory fixed bioinformatics baselines for leakage-free benchmarking.

Implements the three essential reference baselines advocated by Ahlmann-Eltze et al.
(Nature Methods, 2025) and Vinas Torne et al. (Nature Biotechnology, 2026 Systema):
1. Control-Mean Baseline: predicts zero perturbation shift (delta = 0).
2. Systematic-Shift Baseline: predicts the average training perturbation shift.
3. Ridge Linear Baseline: L2-regularized linear map from additive gene prior embeddings
   to donor-centered perturbation deltas (strictly fitted on training data only).
"""

from __future__ import annotations

from typing import Dict, List, Sequence
import numpy as np

from .benchmark import PerturbBenchmark, PerturbationKey, PerturbationSample


class BasePerturbPredictor:
    """Common interface for fixed baselines and evolved neural harnesses."""

    name: str = "base"

    def fit(self, benchmark: PerturbBenchmark) -> "BasePerturbPredictor":
        raise NotImplementedError

    def predict_delta(self, pert: PerturbationKey, donor: int) -> np.ndarray:
        raise NotImplementedError

    def predict_samples(self, samples: Sequence[PerturbationSample]) -> np.ndarray:
        return np.stack([self.predict_delta(s.pert, s.donor) for s in samples], axis=0)


class ControlMeanBaseline(BasePerturbPredictor):
    """Predicts zero shift relative to unperturbed control cells."""

    name = "Control-Mean"

    def __init__(self) -> None:
        self.n_genes = 0

    def fit(self, benchmark: PerturbBenchmark) -> "ControlMeanBaseline":
        self.n_genes = benchmark.n_genes
        return self

    def predict_delta(self, pert: PerturbationKey, donor: int) -> np.ndarray:
        return np.zeros(self.n_genes, dtype=np.float64)


class SystematicShiftBaseline(BasePerturbPredictor):
    """Predicts the training-set mean perturbation delta (captures non-specific CRISPR stress)."""

    name = "Systematic-Shift"

    def __init__(self) -> None:
        self.mean_delta: np.ndarray = np.zeros(1)

    def fit(self, benchmark: PerturbBenchmark) -> "SystematicShiftBaseline":
        ctrl_means = {d: benchmark.control_cells[d].mean(axis=0) for d in benchmark.train_donors}
        deltas = [s.cells.mean(axis=0) - ctrl_means[s.donor] for s in benchmark.train_samples]
        self.mean_delta = np.mean(deltas, axis=0)
        return self

    def predict_delta(self, pert: PerturbationKey, donor: int) -> np.ndarray:
        return self.mean_delta.copy()


class RidgeLinearBaseline(BasePerturbPredictor):
    """Additive prior-embedding Ridge regression baseline (Ahlmann-Eltze et al., 2025 style)."""

    name = "Ridge-Linear"

    def __init__(self, alpha: float = 15.0) -> None:
        self.alpha = alpha
        self.W: np.ndarray = np.zeros((1, 1))
        self.bias: np.ndarray = np.zeros(1)
        self.prior_emb: np.ndarray = np.zeros((1, 1))

    def _featurize(self, pert: PerturbationKey) -> np.ndarray:
        # Additive sum of target gene prior embeddings
        return np.sum([self.prior_emb[g] for g in pert], axis=0)

    def fit(self, benchmark: PerturbBenchmark) -> "RidgeLinearBaseline":
        self.prior_emb = benchmark.prior_embeddings
        ctrl_means = {d: benchmark.control_cells[d].mean(axis=0) for d in benchmark.train_donors}
        X = np.stack([self._featurize(s.pert) for s in benchmark.train_samples], axis=0)
        Y = np.stack([s.cells.mean(axis=0) - ctrl_means[s.donor] for s in benchmark.train_samples], axis=0)
        self.bias = Y.mean(axis=0)
        Yc = Y - self.bias
        # Closed-form Ridge: (X^T X + alpha I)^{-1} X^T Yc
        d = X.shape[1]
        A = X.T @ X + self.alpha * np.eye(d)
        self.W = np.linalg.solve(A, X.T @ Yc)
        return self

    def predict_delta(self, pert: PerturbationKey, donor: int) -> np.ndarray:
        x = self._featurize(pert)
        return x @ self.W + self.bias
