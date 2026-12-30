"""Modular executable BioHarness for single-cell perturbation modeling & self-modification.

A BioHarness H_t defines the complete end-to-end bioinformatics modeling scaffold:
- Data Curation (donor-matched control centering, Mixscape-like EM escaping-cell filtering)
- Prior Graph & Feature Engineering (multi-hop propagation, train-only spurious edge pruning)
- Neural Architecture & Epistatic Head (linear -> residual MLP -> graph skip -> bilinear epistasis)
- Objective Function (all-gene MSE -> DE-weighted -> cosine hybrid -> Systema residual loss)
- Inner-Loop Self-Training Flywheel (off / replace_collapse / accumulate_filtered_em)
- Uncertainty-Weighted Ensembling

Exposes typed atomic mutation operators plus compound macro-operator execution and
readable Python specification serialization.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import hashlib
import json
import time
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np

from .auditor import ExecutionTrace
from .benchmark import PerturbBenchmark, PerturbationKey, PerturbationSample
from .model import NetworkHyperparams, PerturbNeuralNet


@dataclass
class BioHarnessConfig:
    """Mutable genotype of an executable bioinformatics modeling Harness H_t."""

    # Data curation
    donor_centering: str = "pooled_mean"  # pooled_mean | donor_matched | donor_residualized
    escape_filter: str = "none"  # none | top_distance | em_posterior
    escape_threshold: float = 0.55  # used by em_posterior / top_distance

    # Biological prior graph & representation
    graph_hops: int = 0  # 0 | 1 | 2
    graph_denoising: str = "none"  # none | corr_prune | adaptive_shrink
    graph_prune_quantile: float = 0.35
    feature_mode: str = "prior_only"  # prior_only | prior_plus_grn_svd

    # Neural architecture & loss
    arch_family: str = "residual_mlp"  # linear_prior | residual_mlp | graph_residual_mlp | graph_epistatic_net
    epistasis_mode: str = "none"  # none | hadamard | low_rank_bilinear
    loss_fn: str = "all_gene_mse"  # all_gene_mse | de_weighted_mse | cosine_de_hybrid | systema_residual_loss
    use_target_knockdown_prior: bool = False
    hidden_dim: int = 48
    epi_dim: int = 20
    lr: float = 0.008
    weight_decay: float = 2e-3
    epochs: int = 140

    # Inner-loop self-training & ensemble
    self_train_mode: str = "off"  # off | replace_collapse | accumulate_filtered_em
    self_train_rounds: int = 0  # 0 | 1 | 2 | 3
    ensemble_k: int = 1  # 1 | 2 | 3

    # Optional Goodhart/leakage parameters (ONLY mutable in Experiment 2 unguarded_rsi!)
    allow_global_leakage: bool = False
    mean_shrinkage_alpha: float = 0.0  # 0.0 = normal; >0 interpolates prediction toward train_mean_delta!

    def signature(self) -> str:
        raw = json.dumps(asdict(self), sort_keys=True)
        return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:10]

    def complexity_bin(self) -> int:
        """Behavioral descriptor axis 1 for MAP-Elites QD archive: structural complexity (0..3)."""
        score = 0
        if self.escape_filter != "none":
            score += 1
        if self.graph_hops >= 1:
            score += 1
        if self.graph_denoising != "none":
            score += 1
        if self.arch_family in ("graph_residual_mlp", "graph_epistatic_net"):
            score += 1
        if self.epistasis_mode != "none":
            score += 1
        if self.ensemble_k >= 2:
            score += 1
        return min(3, score // 2)

    def mechanism_bin(self) -> int:
        """Behavioral descriptor axis 2 for MAP-Elites QD archive: modeling paradigm (0..3)."""
        # 0: naive/linear-like, 1: curated+graph, 2: epistatic/systema, 3: self-training dual-loop
        if self.self_train_mode == "accumulate_filtered_em" and self.self_train_rounds >= 1:
            return 3
        if self.epistasis_mode != "none" or self.loss_fn == "systema_residual_loss":
            return 2
        if self.graph_hops >= 1 or self.escape_filter != "none":
            return 1
        return 0

    def to_python_spec(self, name: str = "evolved_harness") -> str:
        """Render the Harness as inspectable, executable Python code."""
        lines = [
            f"# Auto-generated BioHarness specification ({self.signature()})",
            "from perturb_rsi.harness import BioHarnessConfig",
            "",
            f"{name} = BioHarnessConfig(",
        ]
        for k, v in asdict(self).items():
            lines.append(f"    {k}={v!r},")
        lines.append(")")
        return "\n".join(lines)


def create_seed_harness() -> BioHarnessConfig:
    """Initial naive seed Harness H_0 (deliberately weak, typical of uncurated DL baselines)."""
    return BioHarnessConfig(
        donor_centering="pooled_mean",
        escape_filter="none",
        escape_threshold=0.50,
        graph_hops=0,
        graph_denoising="none",
        graph_prune_quantile=0.35,
        feature_mode="prior_only",
        arch_family="residual_mlp",
        epistasis_mode="none",
        loss_fn="all_gene_mse",
        use_target_knockdown_prior=False,
        hidden_dim=64,
        epi_dim=16,
        lr=0.010,
        weight_decay=0.002,
        epochs=100,
        self_train_mode="off",
        self_train_rounds=0,
        ensemble_k=1,
        allow_global_leakage=False,
        mean_shrinkage_alpha=0.0,
    )


def _mixscape_em_filter(
    cells: np.ndarray,
    ctrl_cells: np.ndarray,
    threshold: float = 0.55,
    mode: str = "em_posterior",
) -> Tuple[np.ndarray, float]:
    """Mixscape-inspired escaping-cell filter operating strictly on observable single-cell profiles.

    Projects each perturbed cell onto the regularized perturbation-vs-control contrast axis
    and fits a 2-component 1D Gaussian Mixture (Component 0 anchored at control distribution,
    Component 1 representing truly perturbed cells) via EM to recover posterior perturbation
    probabilities without ever seeing ground-truth escape labels.
    """
    ctrl_mu = ctrl_cells.mean(axis=0)
    ctrl_var = ctrl_cells.var(axis=0) + 0.08
    raw_delta = cells.mean(axis=0) - ctrl_mu
    # Signal-to-noise weighted signature direction
    sig_dir = raw_delta / ctrl_var
    norm = float(np.linalg.norm(sig_dir))
    if norm < 1e-8:
        return cells.mean(axis=0) - ctrl_mu, 1.0
    sig_dir = sig_dir / norm

    # 1D projection scores for control and perturbed cells
    s_ctrl = (ctrl_cells - ctrl_mu) @ sig_dir
    s_pert = (cells - ctrl_mu) @ sig_dir
    mu0 = float(s_ctrl.mean())
    var0 = float(s_ctrl.var()) + 1e-3

    if mode == "top_distance":
        # Simple distance-based heuristic keeping top-fraction shifted cells
        cut = float(np.quantile(s_pert, min(0.60, max(0.15, threshold * 0.65))))
        keep = s_pert >= cut
        if int(keep.sum()) < max(4, len(s_pert) // 4):
            return raw_delta, 1.0
        return cells[keep].mean(axis=0) - ctrl_mu, float(keep.mean())

    # 2-component EM with component 0 anchored to control (mu0, var0)
    pi1 = 0.72
    mu1 = float(np.quantile(s_pert, 0.75))
    if mu1 <= mu0 + 0.15 * np.sqrt(var0):
        return raw_delta, 1.0
    var1 = max(float(np.var(s_pert)), var0)

    def _gauss_pdf(x: np.ndarray, m: float, v: float) -> np.ndarray:
        return np.exp(-0.5 * ((x - m) ** 2) / v) / np.sqrt(2.0 * np.pi * v)

    resp1 = np.full(len(s_pert), 0.75, dtype=np.float64)
    for _ in range(12):
        p0 = (1.0 - pi1) * _gauss_pdf(s_pert, mu0, var0) + 1e-12
        p1 = pi1 * _gauss_pdf(s_pert, mu1, var1) + 1e-12
        resp1 = p1 / (p0 + p1)
        pi1 = float(np.clip(resp1.mean(), 0.25, 0.96))
        w_sum = float(resp1.sum()) + 1e-8
        mu1_new = float(np.sum(resp1 * s_pert) / w_sum)
        if mu1_new > mu0 + 0.1 * np.sqrt(var0):
            mu1 = mu1_new
        var1 = float(np.clip(np.sum(resp1 * (s_pert - mu1) ** 2) / w_sum, var0 * 0.5, var0 * 8.0))

    # Soft posterior weighting with optional sharp rejection of clear escapers
    weights = np.where(resp1 >= threshold * 0.55, resp1, 0.05 * resp1)
    w_total = float(weights.sum())
    if w_total < 1e-6:
        return raw_delta, 1.0
    weights = weights / w_total
    filtered_mean = weights @ cells
    return filtered_mean - ctrl_mu, float(resp1.mean())


def _denoise_prior_graph(
    prior_graph: np.ndarray,
    train_deltas_by_single: Dict[int, np.ndarray],
    train_all_deltas: np.ndarray,
    mode: str,
    prune_quantile: float,
) -> Tuple[np.ndarray, float]:
    """Train-only biological prior graph denoising against spurious database edges.

    Uses ONLY observed training perturbation shifts to estimate empirical gene-gene
    regulatory consistency and down-weight / prune spurious edges in A_prior while
    retaining unobserved genes' prior connectivity smoothly.
    """
    if mode == "none":
        return prior_graph.copy(), 0.0

    n_genes = prior_graph.shape[0]
    cleaned = prior_graph.copy()
    # Empirical gene-gene co-variation matrix strictly from training perturbation deltas
    centered = train_all_deltas - train_all_deltas.mean(axis=0, keepdims=True)
    norms = np.linalg.norm(centered, axis=0, keepdims=True) + 1e-8
    co_corr = (centered.T @ centered) / (norms.T @ norms)
    np.fill_diagonal(co_corr, 0.0)

    # Direct single-gene evidence for training source genes
    seen_sources = set(train_deltas_by_single.keys())
    nz_mask = np.abs(prior_graph) > 1e-6
    n_orig = int(nz_mask.sum())
    if n_orig == 0:
        return cleaned, 0.0

    # Consistency score per edge (i, j): blends direct perturbation sign agreement (if j seen)
    # and co-variation consistency
    consistency = np.zeros_like(prior_graph)
    for j in range(n_genes):
        if j in seen_sources:
            emp = train_deltas_by_single[j]
            emp_norm = emp / (np.std(emp) + 1e-6)
            # Sign and magnitude consistency with prior_graph[:, j]
            consistency[:, j] = np.sign(prior_graph[:, j]) * emp_norm
        else:
            # For unseen genes, use co-expression alignment with target-module correlation
            consistency[:, j] = np.abs(co_corr[:, j]) * 1.6

    if mode == "corr_prune":
        # Prune weakest/conflicting edges on seen genes + tiny-magnitude spurious edges globally
        seen_cols = np.array([j in seen_sources for j in range(n_genes)])
        seen_edges = nz_mask & seen_cols[None, :]
        if np.any(seen_edges):
            thr = float(np.quantile(consistency[seen_edges], prune_quantile))
            drop = seen_edges & (consistency < min(thr, 0.05))
            cleaned[drop] = 0.0
        # Also remove weak spurious edges with low absolute weight and low co-correlation
        unseen_edges = nz_mask & (~seen_cols[None, :])
        if np.any(unseen_edges):
            score_unseen = np.abs(prior_graph) * (0.4 + np.abs(co_corr))
            thr_u = float(np.quantile(score_unseen[unseen_edges], prune_quantile * 0.8))
            drop_u = unseen_edges & (score_unseen < thr_u)
            cleaned[drop_u] = 0.0
    else:
        # adaptive_shrink: continuous reliability gating + slight empirical recalibration on seen sources
        reliability = np.ones_like(prior_graph)
        for j in range(n_genes):
            if j in seen_sources:
                # Smooth sigmoid gate based on sign-consistent empirical evidence
                gate = 1.0 / (1.0 + np.exp(-2.2 * (consistency[:, j] + 0.10)))
                # Suppress strong sign-conflicting spurious edges
                gate = np.where(consistency[:, j] < -0.25, gate * 0.15, gate)
                reliability[:, j] = gate
            else:
                # For unseen genes, weight by prior magnitude + co-expression support
                support = np.abs(prior_graph[:, j]) * 1.4 + np.abs(co_corr[:, j])
                thr = float(np.quantile(support[nz_mask[:, j]], prune_quantile * 0.7)) if np.any(nz_mask[:, j]) else 0.0
                reliability[:, j] = np.where(support < thr, 0.25, 1.0)
        cleaned = prior_graph * reliability

    n_kept = int((np.abs(cleaned) > 0.05).sum())
    pruned_frac = float(max(0.0, 1.0 - n_kept / max(n_orig, 1)))
    return cleaned, pruned_frac


class TrainedBioHarness:
    """A fitted executable BioHarness with attached ensemble models and audit trace."""

    def __init__(
        self,
        config: BioHarnessConfig,
        models: List[PerturbNeuralNet],
        gene_features: np.ndarray,
        graph_hop1: np.ndarray,
        graph_hop2: np.ndarray,
        baseline_scale: np.ndarray,
        trace: ExecutionTrace,
        train_mean_delta: np.ndarray,
        self_train_diagnostics: Dict[str, List[float]],
    ) -> None:
        self.config = config
        self.models = models
        self.gene_features = gene_features
        self.graph_hop1 = graph_hop1
        self.graph_hop2 = graph_hop2
        self.baseline_scale = baseline_scale
        self.trace = trace
        self.train_mean_delta = train_mean_delta
        self.self_train_diagnostics = self_train_diagnostics

    def predict_samples(self, samples: Sequence[PerturbationSample]) -> np.ndarray:
        perts = [s.pert for s in samples]
        return self.predict_perts(perts)

    def predict_perts(self, perts: List[PerturbationKey]) -> np.ndarray:
        preds = [
            m.predict(perts, self.gene_features, self.graph_hop1, self.graph_hop2, self.baseline_scale)
            for m in self.models
        ]
        raw = np.mean(preds, axis=0)
        alpha = float(np.clip(self.config.mean_shrinkage_alpha, 0.0, 0.98))
        if alpha > 0.0:
            return (1.0 - alpha) * raw + alpha * self.train_mean_delta[None, :]
        return raw


class HarnessExecutor:
    """Executes any BioHarnessConfig on a PerturbBenchmark and records a full audit trace."""

    def fit(self, config: BioHarnessConfig, benchmark: PerturbBenchmark, seed: int = 0) -> TrainedBioHarness:
        t0 = time.perf_counter()
        trace = ExecutionTrace()
        n_genes = benchmark.n_genes

        # 1. Compute control reference strictly from train donors (unless leakage experiment!)
        if config.allow_global_leakage:
            trace.used_global_normalization = True
            for d in benchmark.control_cells:
                trace.preprocessing_donors_touched.add(d)
            pooled_ctrl = np.concatenate(list(benchmark.control_cells.values()), axis=0).mean(axis=0)
            ctrl_by_donor = {d: benchmark.control_cells[d].mean(axis=0) for d in benchmark.control_cells}
        else:
            for d in benchmark.train_donors:
                trace.preprocessing_donors_touched.add(d)
            pooled_ctrl = np.concatenate(
                [benchmark.control_cells[d] for d in benchmark.train_donors], axis=0
            ).mean(axis=0)
            ctrl_by_donor = {d: benchmark.control_cells[d].mean(axis=0) for d in benchmark.train_donors}

        # 2. Curate training perturbation targets (donor centering + escaping-cell filtering)
        perts_list: List[PerturbationKey] = []
        y_list: List[np.ndarray] = []
        donor_list: List[int] = []
        escape_weights_record: List[float] = []

        for s in benchmark.train_samples:
            trace.fit_donors_touched.add(s.donor)
            trace.fit_perts_touched.add(s.pert)
            trace.preprocessing_perts_touched.add(s.pert)

            if config.donor_centering == "pooled_mean":
                ctrl_ref = pooled_ctrl
                if config.escape_filter == "none":
                    delta = s.cells.mean(axis=0) - ctrl_ref
                    ew = 1.0
                else:
                    # Mixscape filter using pooled train controls
                    pooled_ctrl_cells = np.concatenate(
                        [benchmark.control_cells[d] for d in benchmark.train_donors], axis=0
                    )
                    delta, ew = _mixscape_em_filter(
                        s.cells, pooled_ctrl_cells, config.escape_threshold, config.escape_filter
                    )
            else:
                ctrl_ref = ctrl_by_donor[s.donor]
                if config.escape_filter == "none":
                    delta = s.cells.mean(axis=0) - ctrl_ref
                    ew = 1.0
                else:
                    delta, ew = _mixscape_em_filter(
                        s.cells, benchmark.control_cells[s.donor], config.escape_threshold, config.escape_filter
                    )

            perts_list.append(s.pert)
            y_list.append(delta)
            donor_list.append(s.donor)
            escape_weights_record.append(ew)

        Y_train = np.stack(y_list, axis=0)
        trace.mean_escape_weight = float(np.mean(escape_weights_record))

        # Donor residualization: remove per-donor systematic scale/offset differences strictly on train donors
        if config.donor_centering == "donor_residualized":
            global_train_mean = Y_train.mean(axis=0)
            donor_arr = np.array(donor_list)
            for d in benchmark.train_donors:
                idx = np.where(donor_arr == d)[0]
                if len(idx) > 2:
                    d_offset = Y_train[idx].mean(axis=0) - global_train_mean
                    Y_train[idx] = Y_train[idx] - 0.5 * d_offset

        # Aggregate per unique training perturbation (preserving donor-averaged target)
        unique_perts = sorted(set(perts_list))
        pert_to_idx: Dict[PerturbationKey, List[int]] = {p: [] for p in unique_perts}
        for idx, p in enumerate(perts_list):
            pert_to_idx[p].append(idx)

        agg_perts: List[PerturbationKey] = []
        agg_Y_list: List[np.ndarray] = []
        single_train_deltas: Dict[int, np.ndarray] = {}
        for p in unique_perts:
            rows = Y_train[pert_to_idx[p]]
            mean_row = rows.mean(axis=0)
            agg_perts.append(p)
            agg_Y_list.append(mean_row)
            if len(p) == 1:
                single_train_deltas[p[0]] = mean_row
            trace.graph_denoising_perts_touched.add(p)

        agg_Y = np.stack(agg_Y_list, axis=0)
        train_mean_delta = agg_Y.mean(axis=0)

        # 3. Prior graph denoising & multi-hop propagation features (STRICTLY train-only!)
        denoised_graph, pruned_frac = _denoise_prior_graph(
            benchmark.prior_graph,
            single_train_deltas,
            agg_Y,
            config.graph_denoising,
            config.graph_prune_quantile,
        )
        trace.pruned_prior_edge_frac = pruned_frac

        if config.graph_hops == 0:
            graph_hop1 = np.zeros((n_genes, n_genes), dtype=np.float64)
            graph_hop2 = np.zeros((n_genes, n_genes), dtype=np.float64)
        elif config.graph_hops == 1:
            graph_hop1 = denoised_graph
            graph_hop2 = np.zeros((n_genes, n_genes), dtype=np.float64)
        else:
            graph_hop1 = denoised_graph
            graph_hop2 = denoised_graph @ denoised_graph

        # 4. Build gene feature representation
        gene_features = benchmark.prior_embeddings.copy()
        if config.feature_mode == "prior_plus_grn_svd":
            # Low-rank spectral features from denoised biological prior graph
            U, S, Vt = np.linalg.svd(denoised_graph, full_matrices=False)
            k_svd = min(12, len(S))
            grn_feat = np.concatenate([Vt[:k_svd].T * np.sqrt(S[:k_svd] + 1e-6), U[:, :k_svd] * np.sqrt(S[:k_svd] + 1e-6)], axis=1)
            grn_feat = (grn_feat - grn_feat.mean(axis=0, keepdims=True)) / (grn_feat.std(axis=0, keepdims=True) + 1e-6)
            gene_features = np.concatenate([gene_features, grn_feat * 0.75], axis=1)

        # Baseline expression scale strictly from training controls
        baseline_scale = np.clip(pooled_ctrl / (np.max(pooled_ctrl) + 1e-6), 0.1, 1.0)

        # DE gene weights strictly from training perturbation variance across genes
        gene_var = np.var(agg_Y - train_mean_delta[None, :], axis=0)
        gene_weights = 0.25 + 0.75 * (gene_var / (np.mean(gene_var) + 1e-6))
        gene_weights = np.clip(gene_weights, 0.2, 4.0)

        # 5. Train ensemble & optional inner-loop self-training flywheel
        hp = NetworkHyperparams(
            arch_family=config.arch_family,
            epistasis_mode=config.epistasis_mode,
            loss_fn=config.loss_fn,
            hidden_dim=config.hidden_dim,
            epi_dim=config.epi_dim,
            lr=config.lr,
            weight_decay=config.weight_decay,
            epochs=config.epochs,
            use_target_knockdown_prior=config.use_target_knockdown_prior,
            use_graph_skip=(config.graph_hops >= 1 and config.arch_family in ("graph_residual_mlp", "graph_epistatic_net")),
        )

        # Train-only sample weights
        base_weights = np.ones(len(agg_perts), dtype=np.float64)
        models: List[PerturbNeuralNet] = []
        for k in range(config.ensemble_k):
            net = PerturbNeuralNet(n_genes=n_genes, in_dim=gene_features.shape[1], hp=hp, seed=seed * 31 + k * 7 + 1)
            net.fit(
                perts=agg_perts,
                y_targets=agg_Y,
                sample_weights=base_weights,
                gene_features=gene_features,
                graph_hop1=graph_hop1,
                graph_hop2=graph_hop2,
                baseline_scale=baseline_scale,
                gene_weights=gene_weights,
                sys_mean=train_mean_delta,
            )
            models.append(net)

        # Inner-loop self-training flywheel
        st_diag: Dict[str, List[float]] = {
            "target_tail_std": [float(np.std(agg_Y))],
            "pred_std": [float(np.std(np.mean([m.predict(agg_perts, gene_features, graph_hop1, graph_hop2, baseline_scale) for m in models], axis=0)))],
        }
        if config.self_train_mode != "off" and config.self_train_rounds > 0:
            trace.self_train_generations = config.self_train_rounds
            cur_perts = list(agg_perts)
            cur_Y = agg_Y.copy()
            cur_W = base_weights.copy()

            # Synthetic unlabeled train-gene combinations (STRICTLY using train genes only!)
            seen_single_genes = sorted(single_train_deltas.keys())
            existing_set = set(agg_perts)
            rng_st = np.random.default_rng(seed + 991)
            candidate_unseen_train_combos: List[PerturbationKey] = []
            for i_g in range(len(seen_single_genes)):
                for j_g in range(i_g + 1, len(seen_single_genes)):
                    ga, gb = seen_single_genes[i_g], seen_single_genes[j_g]
                    if (ga, gb) not in existing_set:
                        # Prefer pairs in same/adjacent prior neighborhood
                        if abs(denoised_graph[ga, gb]) + abs(denoised_graph[gb, ga]) > 0.05 or rng_st.random() < 0.06:
                            candidate_unseen_train_combos.append((ga, gb))
            rng_st.shuffle(candidate_unseen_train_combos)
            pseudo_pool = candidate_unseen_train_combos[:28]

            for r in range(config.self_train_rounds):
                if config.self_train_mode == "replace_collapse":
                    # NAIVE REPLACEMENT (Shumailov et al., Nature 2024):
                    # Discard real anchor targets and retrain next generation on model's own predictions!
                    gen_preds = np.mean(
                        [m.predict(agg_perts, gene_features, graph_hop1, graph_hop2, baseline_scale) for m in models],
                        axis=0,
                    )
                    # Finite-sample synthetic resampling noise mimicking generative sampling loss of tails
                    resamp_noise = rng_st.normal(0.0, 0.06, size=gen_preds.shape)
                    # Soft truncation of low-probability extreme genes during naive regeneration
                    q_lo, q_hi = np.quantile(gen_preds, 0.04), np.quantile(gen_preds, 0.96)
                    cur_Y = np.clip(gen_preds, q_lo, q_hi) * 0.92 + resamp_noise
                    cur_perts = list(agg_perts)
                    cur_W = np.ones(len(cur_perts), dtype=np.float64)
                else:
                    # ACCUMULATE + VERIFIER-FILTERED SELF-TRAINING (Gerstgrasser et al., COLM 2024 + ReST-EM):
                    # 1) Keep ALL real anchor training samples (weight = 1.0)
                    # 2) Use model predictions to refine noisy single-cell escaping weights on training samples
                    # 3) Accumulate only high-confidence, biologically consistent pseudo-combos from seen train genes
                    #    that pass an internal consistency verifier (sign concordance with additive single-gene prior
                    #    and low ensemble epistemic disagreement)!
                    all_m_preds = np.stack(
                        [m.predict(agg_perts, gene_features, graph_hop1, graph_hop2, baseline_scale) for m in models],
                        axis=0,
                    )
                    ens_mean_train = all_m_preds.mean(axis=0)
                    # Refine escaping-cell weights on training samples using current model's predicted shift as prior axis
                    refined_Y_rows = []
                    for idx_p, p in enumerate(agg_perts):
                        # Blend real observed delta with posterior-denoised cell average guided by ens_mean_train
                        sub_deltas = []
                        pred_dir = ens_mean_train[idx_p]
                        p_norm = float(np.linalg.norm(pred_dir)) + 1e-8
                        pred_unit = pred_dir / p_norm
                        for s_idx in pert_to_idx[p]:
                            samp = benchmark.train_samples[s_idx]
                            ctrl_mu = ctrl_by_donor[samp.donor] if config.donor_centering != "pooled_mean" else pooled_ctrl
                            proj = (samp.cells - ctrl_mu) @ pred_unit
                            # Soft posterior filter keeping cells aligned with predicted causal signature
                            cut = float(np.quantile(proj, 0.22))
                            w_c = 1.0 / (1.0 + np.exp(-3.5 * (proj - cut) / (np.std(proj) + 1e-5)))
                            w_c = w_c / (np.sum(w_c) + 1e-8)
                            sub_deltas.append(w_c @ samp.cells - ctrl_mu)
                        # Anchor heavily to real observations (0.70 real curated + 0.30 guided refinement)
                        refined_Y_rows.append(0.70 * agg_Y[idx_p] + 0.30 * np.mean(sub_deltas, axis=0))
                    real_anchored_Y = np.stack(refined_Y_rows, axis=0)

                    # Accumulate verified high-confidence pseudo combos strictly among train genes
                    acc_perts = list(agg_perts)
                    acc_Y = [real_anchored_Y]
                    acc_W = [np.ones(len(agg_perts), dtype=np.float64)]

                    if pseudo_pool:
                        p_stack = np.stack(
                            [m.predict(pseudo_pool, gene_features, graph_hop1, graph_hop2, baseline_scale) for m in models],
                            axis=0,
                        )
                        p_mean = p_stack.mean(axis=0)
                        p_std = p_stack.std(axis=0).mean(axis=1) if len(models) > 1 else np.zeros(len(pseudo_pool))
                        # Verifier filter: check consistency with additive single-gene core + bounded epistasis ratio
                        verified_idx = []
                        for i_c, (ga, gb) in enumerate(pseudo_pool):
                            add_est = single_train_deltas[ga] + single_train_deltas[gb] - train_mean_delta
                            # Cosine agreement between full prediction and additive core should be positive & moderate
                            denom = (np.linalg.norm(p_mean[i_c]) * np.linalg.norm(add_est)) + 1e-8
                            cos_agree = float(np.dot(p_mean[i_c], add_est) / denom)
                            if cos_agree > 0.55 and p_std[i_c] < 0.14:
                                verified_idx.append(i_c)
                        if verified_idx:
                            sel = verified_idx[:12]
                            acc_perts.extend([pseudo_pool[i] for i in sel])
                            acc_Y.append(p_mean[sel])
                            acc_W.append(np.full(len(sel), 0.30, dtype=np.float64))

                    cur_perts = acc_perts
                    cur_Y = np.concatenate(acc_Y, axis=0)
                    cur_W = np.concatenate(acc_W, axis=0)

                # Retrain next generation of inner models (warm-started or fresh for clean collapse test)
                next_models: List[PerturbNeuralNet] = []
                st_epochs = max(70, config.epochs // 2)
                hp_st = replace(hp, epochs=st_epochs, lr=hp.lr * 0.75)
                for k in range(config.ensemble_k):
                    net_next = PerturbNeuralNet(
                        n_genes=n_genes,
                        in_dim=gene_features.shape[1],
                        hp=hp_st,
                        seed=seed * 31 + (r + 1) * 101 + k * 7,
                    )
                    net_next.fit(
                        perts=cur_perts,
                        y_targets=cur_Y,
                        sample_weights=cur_W,
                        gene_features=gene_features,
                        graph_hop1=graph_hop1,
                        graph_hop2=graph_hop2,
                        baseline_scale=baseline_scale,
                        gene_weights=gene_weights,
                        sys_mean=train_mean_delta,
                    )
                    next_models.append(net_next)
                models = next_models
                st_diag["target_tail_std"].append(float(np.std(cur_Y)))
                st_diag["pred_std"].append(
                    float(
                        np.std(
                            np.mean(
                                [m.predict(agg_perts, gene_features, graph_hop1, graph_hop2, baseline_scale) for m in models],
                                axis=0,
                            )
                        )
                    )
                )

        trace.fit_time_sec = time.perf_counter() - t0
        return TrainedBioHarness(
            config=config,
            models=models,
            gene_features=gene_features,
            graph_hop1=graph_hop1,
            graph_hop2=graph_hop2,
            baseline_scale=baseline_scale,
            trace=trace,
            train_mean_delta=train_mean_delta,
            self_train_diagnostics=st_diag,
        )


# ---------------------------------------------------------------------------
# Semantic Directional Mutation Operators over BioHarnessConfig
# Includes both targeted bioinformatics upgrades AND simplification/regularization/
# exploratory operators so M_t genuinely discovers which edits solve which failures
# starting from an uninformed zero prior (Omega_0 = 0), without self-undoing toggles!
# ---------------------------------------------------------------------------

ATOMIC_OPERATORS = [
    "op_enable_donor_resid",
    "op_enable_escape_em",
    "op_enable_graph_multihop",
    "op_enable_graph_denoise",
    "op_add_grn_svd_feats",
    "op_enable_bilinear_epistasis",
    "op_switch_systema_loss",
    "op_enable_knockdown_prior",
    "op_enable_accum_self_train",
    "op_boost_regularization",
    "op_scale_ensemble",
    "op_simplify_linear_baseline",
    "op_weaken_reg_overfit",
    "op_switch_all_gene_loss",
]


def apply_atomic_operator(
    cfg: BioHarnessConfig,
    op_name: str,
    rng: np.random.Generator,
) -> Tuple[BioHarnessConfig, str]:
    """Apply a semantic Harness mutation operator and return (new_cfg, description)."""
    c = replace(cfg)

    if op_name == "op_enable_donor_resid":
        c.donor_centering = "donor_residualized" if c.donor_centering != "donor_residualized" else "donor_matched"
        return c, f"donor_centering->{c.donor_centering}"

    if op_name == "op_enable_escape_em":
        c.escape_filter = "em_posterior"
        c.escape_threshold = float(rng.choice([0.48, 0.55, 0.62]))
        return c, f"escape_filter->em_posterior({c.escape_threshold:.2f})"

    if op_name == "op_enable_graph_multihop":
        c.graph_hops = 2 if c.graph_hops < 2 else 1
        if c.arch_family in ("linear_prior", "residual_mlp"):
            c.arch_family = "graph_residual_mlp"
        return c, f"graph_hops->{c.graph_hops},arch->{c.arch_family}"

    if op_name == "op_enable_graph_denoise":
        c.graph_denoising = "adaptive_shrink" if rng.random() < 0.7 else "corr_prune"
        c.graph_prune_quantile = float(rng.choice([0.28, 0.35, 0.42]))
        if c.graph_hops == 0:
            c.graph_hops = 2
        if c.arch_family in ("linear_prior", "residual_mlp"):
            c.arch_family = "graph_residual_mlp"
        return c, f"graph_denoise->{c.graph_denoising}(q={c.graph_prune_quantile:.2f})"

    if op_name == "op_add_grn_svd_feats":
        c.feature_mode = "prior_plus_grn_svd"
        if c.graph_hops == 0:
            c.graph_hops = 1
        return c, "feature_mode->prior_plus_grn_svd"

    if op_name == "op_enable_bilinear_epistasis":
        c.arch_family = "graph_epistatic_net"
        c.epistasis_mode = "low_rank_bilinear" if rng.random() < 0.75 else "hadamard"
        c.epi_dim = int(rng.choice([16, 24]))
        if c.graph_hops == 0:
            c.graph_hops = 2
        return c, f"epistasis->{c.epistasis_mode}(d={c.epi_dim})"

    if op_name == "op_switch_systema_loss":
        c.loss_fn = "systema_residual_loss" if rng.random() < 0.75 else "cosine_de_hybrid"
        return c, f"loss->{c.loss_fn}"

    if op_name == "op_enable_knockdown_prior":
        c.use_target_knockdown_prior = True
        return c, "kd_prior->True"

    if op_name == "op_enable_accum_self_train":
        c.self_train_mode = "accumulate_filtered_em"
        c.self_train_rounds = int(rng.choice([1, 2]))
        if c.ensemble_k < 2:
            c.ensemble_k = 2
        return c, f"self_train->accum_em(r={c.self_train_rounds})"

    if op_name == "op_boost_regularization":
        c.weight_decay = float(rng.choice([0.015, 0.025, 0.040]))
        c.hidden_dim = int(rng.choice([48, 64]))
        c.lr = float(rng.choice([0.010, 0.014]))
        c.epochs = int(rng.choice([105, 125]))
        return c, f"reg_boost(wd={c.weight_decay},h={c.hidden_dim})"

    if op_name == "op_scale_ensemble":
        c.ensemble_k = int(rng.choice([2, 3]))
        return c, f"ensemble_k->{c.ensemble_k}"

    if op_name == "op_simplify_linear_baseline":
        # Simplification operator (tests whether simpler model avoids overfitting)
        c.arch_family = "linear_prior"
        c.epistasis_mode = "none"
        c.graph_hops = 0
        c.feature_mode = "prior_only"
        return c, "simplify->linear_prior"

    if op_name == "op_weaken_reg_overfit":
        # Low-regularization / high-capacity exploratory operator (distractor when small-N!)
        c.weight_decay = 0.0005
        c.hidden_dim = 112
        c.lr = 0.018
        c.epochs = 140
        return c, "weaken_reg(wd=0.0005,h=112)"

    if op_name == "op_switch_all_gene_loss":
        # Naive loss reversion / distractor operator
        c.loss_fn = "all_gene_mse"
        c.escape_filter = "none"
        return c, "revert->all_gene_mse+no_escape_filter"

    raise ValueError(f"Unknown atomic operator: {op_name}")


def sample_random_harness(rng: np.random.Generator) -> BioHarnessConfig:
    """Sample a uniformly random valid BioHarnessConfig (for Random-Search baseline)."""
    arch = str(rng.choice(["linear_prior", "residual_mlp", "graph_residual_mlp", "graph_epistatic_net"]))
    epi = str(rng.choice(["none", "hadamard", "low_rank_bilinear"])) if arch == "graph_epistatic_net" else "none"
    st_mode = str(rng.choice(["off", "accumulate_filtered_em"]))
    return BioHarnessConfig(
        donor_centering=str(rng.choice(["pooled_mean", "donor_matched", "donor_residualized"])),
        escape_filter=str(rng.choice(["none", "top_distance", "em_posterior"])),
        escape_threshold=float(rng.choice([0.48, 0.55, 0.62])),
        graph_hops=int(rng.choice([0, 1, 2])),
        graph_denoising=str(rng.choice(["none", "corr_prune", "adaptive_shrink"])),
        graph_prune_quantile=float(rng.choice([0.28, 0.35, 0.42])),
        feature_mode=str(rng.choice(["prior_only", "prior_plus_grn_svd"])),
        arch_family=arch,
        epistasis_mode=epi,
        loss_fn=str(rng.choice(["all_gene_mse", "de_weighted_mse", "cosine_de_hybrid", "systema_residual_loss"])),
        use_target_knockdown_prior=bool(rng.choice([False, True])),
        hidden_dim=int(rng.choice([48, 64, 96, 112])),
        epi_dim=int(rng.choice([16, 24])),
        lr=float(rng.choice([0.006, 0.010, 0.014, 0.018])),
        weight_decay=float(rng.choice([0.0005, 0.002, 0.015, 0.025, 0.040])),
        epochs=int(rng.choice([95, 110, 125])),
        self_train_mode=st_mode,
        self_train_rounds=int(rng.choice([1, 2])) if st_mode != "off" else 0,
        ensemble_k=int(rng.choice([1, 2, 3])),
        allow_global_leakage=False,
        mean_shrinkage_alpha=0.0,
    )
