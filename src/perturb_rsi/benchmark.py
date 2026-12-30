"""Biologically grounded multi-donor single-cell Perturb-seq benchmark and real-data adapter.

Models realistic single-cell perturbation phenomena documented in the literature:
1. Heavy-tailed baseline gene expression (inducing all-gene Pearson metric inflation).
2. Modular directed Gene Regulatory Network (GRN) with 1-hop and 2-hop causal cascades.
3. Non-specific systematic CRISPR perturbation stress shift (Systema phenomenon).
4. Nonlinear combinatorial two-gene epistasis (synergy and buffering).
5. Multi-donor and multi-batch systematic offsets plus Negative Binomial UMI count noise.
6. CRISPR escaping cells (~22-30%) retaining unperturbed profiles (Mixscape phenomenon).
7. Imperfect biological prior graph (missing true edges + spurious false-positive edges).

Strict zero-leakage partition separates Train, Val-Eval (autonomous RSI verifier), and
completely sealed Test-OOD (unseen donor + strictly unseen single & combinatorial targets).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np


PerturbationKey = Tuple[int, ...]  # (g,) for single-gene, (g1, g2) for combinatorial


@dataclass
class PerturbationSample:
    """Single perturbation condition observed in one donor."""

    pert: PerturbationKey
    donor: int
    batch: int
    cells: np.ndarray  # shape: (n_cells, n_genes), log1p normalized counts
    escape_mask: np.ndarray  # shape: (n_cells,), bool ground-truth audit only (NEVER used by model)
    true_delta: np.ndarray  # shape: (n_genes,), noiseless causal shift (audit only)
    true_epistasis: np.ndarray  # shape: (n_genes,), non-additive residual for combos (audit only)


@dataclass
class PerturbBenchmark:
    """Complete single-cell perturbation benchmark with strict Train / Val-Eval / Test-OOD split."""

    domain_name: str
    seed: int
    n_genes: int
    n_pathways: int
    gene_names: List[str]
    pathway_ids: np.ndarray  # shape: (n_genes,)
    baseline_expr: np.ndarray  # shape: (n_genes,)
    systematic_shift: np.ndarray  # shape: (n_genes,)
    true_grn: np.ndarray  # shape: (n_genes, n_genes), audit only
    prior_graph: np.ndarray  # shape: (n_genes, n_genes), noisy biological prior (observable)
    prior_embeddings: np.ndarray  # shape: (n_genes, d_prior), noisy gene semantic prior (observable)
    control_cells: Dict[int, np.ndarray]  # donor_id -> (n_ctrl, n_genes)
    donor_batches: Dict[int, int]
    train_samples: List[PerturbationSample]
    val_samples: List[PerturbationSample]
    test_samples: List[PerturbationSample]
    train_donors: Tuple[int, ...]
    val_donors: Tuple[int, ...]
    test_donors: Tuple[int, ...]

    def summary(self) -> Dict[str, object]:
        train_perts = sorted({s.pert for s in self.train_samples})
        val_perts = sorted({s.pert for s in self.val_samples})
        test_perts = sorted({s.pert for s in self.test_samples})
        return {
            "domain": self.domain_name,
            "seed": self.seed,
            "n_genes": self.n_genes,
            "n_train_samples": len(self.train_samples),
            "n_val_samples": len(self.val_samples),
            "n_test_samples": len(self.test_samples),
            "n_train_unique_perts": len(train_perts),
            "n_val_unique_perts": len(val_perts),
            "n_test_unique_perts": len(test_perts),
            "train_donors": list(self.train_donors),
            "val_donors": list(self.val_donors),
            "test_donors": list(self.test_donors),
            "pert_overlap_train_val": len(set(train_perts) & set(val_perts)),
            "pert_overlap_train_test": len(set(train_perts) & set(test_perts)),
            "pert_overlap_val_test": len(set(val_perts) & set(test_perts)),
        }


def _sample_nb_log1p(
    rng: np.random.Generator,
    log_mean_matrix: np.ndarray,
    dispersion: float = 12.0,
    lib_scale_sd: float = 0.25,
) -> np.ndarray:
    """Sample Negative-Binomial UMI counts with variable sequencing depth, then library-normalize + log1p."""
    n_cells, n_genes = log_mean_matrix.shape
    # Convert target log1p expression to expected raw counts
    base_counts = np.expm1(np.clip(log_mean_matrix, 0.05, 6.5))
    # Variable per-cell sequencing depth
    depth_factor = np.exp(rng.normal(0.0, lib_scale_sd, size=(n_cells, 1)))
    mu = np.clip(base_counts * depth_factor * 2.5, 1e-4, 5e4)
    # Gamma-Poisson mixture => Negative Binomial
    gamma_shape = dispersion
    gamma_scale = mu / dispersion
    lam = rng.gamma(shape=gamma_shape, scale=gamma_scale)
    counts = rng.poisson(np.clip(lam, 0.0, 1e6)).astype(np.float64)
    # Library-size normalization to median target sum + log1p
    lib_sizes = np.maximum(counts.sum(axis=1, keepdims=True), 1.0)
    target_sum = float(np.median(base_counts.sum(axis=1) * 2.5))
    norm_counts = counts / lib_sizes * target_sum
    return np.log1p(norm_counts / 2.5)


def generate_perturb_benchmark(
    seed: int = 42,
    domain_name: str = "DomainA_K562_Immune",
    n_genes: int = 120,
    n_pathways: int = 6,
    escape_rate: float = 0.26,
    prior_missing_rate: float = 0.28,
    prior_spurious_rate: float = 0.38,
    epistasis_strength: float = 0.85,
    n_cells_per_cond: int = 36,
    n_ctrl_cells: int = 120,
) -> PerturbBenchmark:
    """Generate a biologically realistic, deterministic multi-donor Perturb-seq benchmark."""
    rng = np.random.default_rng(seed)
    genes_per_pathway = n_genes // n_pathways
    pathway_names = ["IFN", "CCYC", "UPR", "METAB", "CYTO", "HK"][:n_pathways]
    pathway_ids = np.repeat(np.arange(n_pathways), genes_per_pathway)
    if len(pathway_ids) < n_genes:
        pathway_ids = np.concatenate([pathway_ids, np.full(n_genes - len(pathway_ids), n_pathways - 1)])

    gene_names = [f"{pathway_names[p]}_G{i:03d}" for i, p in enumerate(pathway_ids)]

    # 1. Heavy-tailed biological baseline expression (housekeeping high, TFs moderate-low)
    baseline_expr = rng.uniform(0.9, 3.6, size=n_genes)
    hk_mask = pathway_ids == (n_pathways - 1)
    baseline_expr[hk_mask] = rng.uniform(3.2, 4.9, size=int(hk_mask.sum()))
    # Add realistic gene-specific scale variance
    baseline_expr += rng.normal(0.0, 0.18, size=n_genes)
    baseline_expr = np.clip(baseline_expr, 0.5, 5.2)

    # 2. Construct true sparse modular GRN W_true (target x source)
    # W_true[i, j] = causal effect of perturbing source gene j on downstream gene i
    W_true = np.zeros((n_genes, n_genes), dtype=np.float64)
    # Pathway latent regulatory factors so unseen genes in the same module share real mechanistic structure
    latent_dim = 18
    U_reg = np.zeros((n_genes, latent_dim), dtype=np.float64)
    V_reg = np.zeros((n_genes, latent_dim), dtype=np.float64)
    for p in range(n_pathways):
        idx = np.where(pathway_ids == p)[0]
        # 2-3 pathway-specific latent programs + shared global cross-talk
        k0 = (p * 3) % latent_dim
        U_reg[idx, k0 : k0 + 3] = rng.normal(0.0, 1.0, size=(len(idx), 3))
        V_reg[idx, k0 : k0 + 3] = rng.normal(0.0, 1.0, size=(len(idx), 3))
        # Sparse cross-pathway interaction
        other_k = ((p + 1) * 3) % latent_dim
        U_reg[idx, other_k] = rng.normal(0.0, 0.45, size=len(idx))
        V_reg[idx, other_k] = rng.normal(0.0, 0.45, size=len(idx))

    raw_grn = (U_reg @ V_reg.T) / np.sqrt(latent_dim)
    # Sparsify to realistic regulatory degree (stronger intra-pathway, sparser inter-pathway)
    for j in range(n_genes):
        pj = pathway_ids[j]
        same_p = pathway_ids == pj
        keep_prob = np.where(same_p, 0.34, 0.045)
        # Master TF hubs (first 6 genes of each non-HK pathway have broader reach)
        local_pos = j - np.where(same_p)[0][0]
        if local_pos < 6 and pj < n_pathways - 1:
            keep_prob = np.where(same_p, 0.52, 0.09)
        mask = rng.random(n_genes) < keep_prob
        mask[j] = False
        W_true[:, j] = np.where(mask, raw_grn[:, j] * 0.95, 0.0)
    # Normalize spectral radius for realistic damped cascade stability
    eig_norm = np.linalg.norm(W_true, ord=2)
    if eig_norm > 1e-6:
        W_true = W_true / eig_norm * 1.35

    # 3. Epistatic bilinear interaction factors (co-regulation of shared targets + pathway synergy)
    epi_rank = 10
    A_epi = np.zeros((n_genes, epi_rank), dtype=np.float64)
    for p in range(n_pathways):
        idx = np.where(pathway_ids == p)[0]
        cols = [p % epi_rank, (p + 1) % epi_rank, (p + 2) % epi_rank]
        for c in cols:
            A_epi[idx, c] = rng.normal(0.0, 0.9, size=len(idx))
    B_epi = rng.normal(0.0, 0.65, size=(n_genes, epi_rank))
    for p in range(n_pathways):
        idx = np.where(pathway_ids == p)[0]
        B_epi[idx, p % epi_rank] += rng.normal(0.8, 0.3, size=len(idx))

    # 4. Systematic CRISPR perturbation stress shift (shared across all perturbations)
    systematic_shift = np.zeros(n_genes, dtype=np.float64)
    upr_idx = np.where(pathway_ids == 2)[0]
    ccyc_idx = np.where(pathway_ids == 1)[0]
    systematic_shift[upr_idx] = rng.uniform(0.18, 0.42, size=len(upr_idx))
    systematic_shift[ccyc_idx] = rng.uniform(-0.28, -0.08, size=len(ccyc_idx))
    systematic_shift += rng.normal(0.0, 0.05, size=n_genes)

    # 5. Compute true single-gene and combinatorial causal shifts
    W2 = W_true @ W_true
    gene_resp_scale = rng.uniform(0.75, 1.25, size=n_genes)
    single_specific_cache: Dict[int, np.ndarray] = {}

    def get_single_specific(g: int) -> np.ndarray:
        if g not in single_specific_cache:
            cascade = W_true[:, g] + 0.50 * W2[:, g]
            delta = 1.25 * np.tanh(cascade) * gene_resp_scale
            # Direct knockdown of target gene itself
            delta[g] = -min(1.45, 0.65 * baseline_expr[g])
            single_specific_cache[g] = delta
        return single_specific_cache[g]

    def get_true_delta_and_epi(pert: PerturbationKey) -> Tuple[np.ndarray, np.ndarray]:
        if len(pert) == 1:
            g = pert[0]
            return systematic_shift + get_single_specific(g), np.zeros(n_genes, dtype=np.float64)
        g1, g2 = pert
        s1 = get_single_specific(g1)
        s2 = get_single_specific(g2)
        # Nonlinear combinatorial epistasis: shared downstream product + latent pathway synergy
        shared_prod = (W_true[:, g1] * W_true[:, g2]) * 2.4
        latent_syn = B_epi @ (A_epi[g1] * A_epi[g2]) * 0.55
        epistasis = epistasis_strength * np.tanh(shared_prod + latent_syn) * gene_resp_scale
        # Keep target knockdowns physically bounded
        epistasis[g1] *= 0.2
        epistasis[g2] *= 0.2
        total = systematic_shift + s1 + s2 + epistasis
        return total, epistasis

    # 6. Imperfect observable biological prior graph A_prior and gene prior embeddings E_prior
    # Mimics real GO/STRING/ESM-2 databases: missing true edges + noisy weights + spurious edges
    nonzero_mask = np.abs(W_true) > 1e-4
    keep_true = nonzero_mask & (rng.random((n_genes, n_genes)) >= prior_missing_rate)
    prior_graph = np.where(keep_true, W_true + rng.normal(0.0, 0.08, size=(n_genes, n_genes)), 0.0)
    # Inject spurious false-positive edges (database bias / indirect associations)
    n_true_kept = int(keep_true.sum())
    n_spurious = int(n_true_kept * prior_spurious_rate / max(1.0 - prior_spurious_rate, 0.1))
    empty_pairs = np.argwhere(~nonzero_mask)
    if len(empty_pairs) > 0 and n_spurious > 0:
        chosen = empty_pairs[rng.choice(len(empty_pairs), size=min(n_spurious, len(empty_pairs)), replace=False)]
        for r, c in chosen:
            if r != c:
                prior_graph[r, c] = rng.normal(0.0, 0.24)
    np.fill_diagonal(prior_graph, 0.0)

    # Prior gene embeddings (analogous to ESM-2 + GO functional vectors):
    # Combines noisy versions of U_reg, V_reg, A_epi, and pathway one-hot + noise
    pathway_onehot = np.eye(n_pathways)[pathway_ids] * 0.8
    raw_emb = np.concatenate(
        [
            V_reg + rng.normal(0.0, 0.22, size=V_reg.shape),
            U_reg[:, :10] + rng.normal(0.0, 0.28, size=(n_genes, 10)),
            A_epi + rng.normal(0.0, 0.24, size=A_epi.shape),
            pathway_onehot,
        ],
        axis=1,
    )
    # Standardize each feature dimension cleanly
    prior_embeddings = (raw_emb - raw_emb.mean(axis=0, keepdims=True)) / (
        raw_emb.std(axis=0, keepdims=True) + 1e-6
    )

    # 7. Donor & batch confounding structure (4 donors across 2 batches)
    # Donors 0, 1: Train (Batches 0, 1)
    # Donor 2: Val-Eval OOD donor (Batch 0)
    # Donor 3: Sealed Test-OOD donor (Batch 1 + stronger shift)
    donor_batches = {0: 0, 1: 1, 2: 0, 3: 1}
    batch_shifts = {
        0: rng.normal(0.0, 0.22, size=n_genes),
        1: rng.normal(0.0, 0.28, size=n_genes),
    }
    donor_shifts = {
        0: rng.normal(0.0, 0.18, size=n_genes),
        1: rng.normal(0.0, 0.20, size=n_genes),
        2: rng.normal(0.0, 0.24, size=n_genes),
        3: rng.normal(0.0, 0.30, size=n_genes),
    }
    donor_pert_gain = {0: 1.00, 1: 0.94, 2: 1.05, 3: 0.91}

    # Unperturbed control cells per donor
    control_cells: Dict[int, np.ndarray] = {}
    for d in range(4):
        ctrl_mean = np.clip(baseline_expr + donor_shifts[d] + batch_shifts[donor_batches[d]], 0.15, 6.0)
        ctrl_mat = np.tile(ctrl_mean, (n_ctrl_cells, 1)) + rng.normal(0.0, 0.10, size=(n_ctrl_cells, n_genes))
        control_cells[d] = _sample_nb_log1p(rng, ctrl_mat)

    # 8. Select candidate perturbations (excluding pure housekeeping genes as primary CRISPR targets)
    active_genes = [g for g in range(n_genes) if pathway_ids[g] < n_pathways - 1]
    # Rank by causal impact norm so perturbations have meaningful transcriptional phenotypes
    impact_norms = np.array([np.linalg.norm(get_single_specific(g)) for g in active_genes])
    top_genes = [active_genes[i] for i in np.argsort(impact_norms)[::-1][:66]]
    rng.shuffle(top_genes)

    # Strictly disjoint single-gene split: 38 train / 14 val / 14 test
    train_singles = [(g,) for g in top_genes[:38]]
    val_singles = [(g,) for g in top_genes[38:52]]
    test_singles = [(g,) for g in top_genes[52:66]]

    # Construct biologically rich combinatorial perturbations (focus on intra/adjacent pathways for real epistasis)
    def sample_combos(pool_a: List[int], pool_b: List[int], count: int, forbidden: set) -> List[PerturbationKey]:
        candidates = []
        for g1 in pool_a:
            for g2 in pool_b:
                if g1 == g2:
                    continue
                key = (min(g1, g2), max(g1, g2))
                if key in forbidden:
                    continue
                _, epi = get_true_delta_and_epi(key)
                candidates.append((float(np.linalg.norm(epi)), key))
        # Deduplicate while preserving scores
        uniq = {}
        for score, key in candidates:
            uniq[key] = score
        ranked = sorted(uniq.items(), key=lambda x: x[1], reverse=True)
        # Mix top epistatic pairs and random pairs for realistic distribution
        top_half = [k for k, _ in ranked[: max(count * 3, 1)]]
        rng.shuffle(top_half)
        selected = top_half[:count]
        for k in selected:
            forbidden.add(k)
        return selected

    used_combos: set = set()
    train_g = [p[0] for p in train_singles]
    val_g = [p[0] for p in val_singles]
    test_g = [p[0] for p in test_singles]

    # Train combos: both genes in train_g
    train_combos = sample_combos(train_g, train_g, 28, used_combos)
    # Val combos: 1-unseen or unseen-pair across train+val (NEVER touching test_g!)
    val_combos_unseen = sample_combos(train_g, val_g, 8, used_combos)
    val_combos_pair = sample_combos(train_g, train_g, 6, used_combos)
    val_combos = val_combos_unseen + val_combos_pair
    # Test combos: involve strictly unseen test_g (both 1-unseen and 2-unseen!)
    test_combos_1 = sample_combos(train_g, test_g, 8, used_combos)
    test_combos_2 = sample_combos(test_g, test_g, 6, used_combos)
    test_combos = test_combos_1 + test_combos_2

    def materialize_samples(perts: Sequence[PerturbationKey], donors: Sequence[int]) -> List[PerturbationSample]:
        out: List[PerturbationSample] = []
        for p in perts:
            true_delta, true_epi = get_true_delta_and_epi(p)
            for d in donors:
                ctrl_base = baseline_expr + donor_shifts[d] + batch_shifts[donor_batches[d]]
                scaled_delta = true_delta * donor_pert_gain[d]
                esc_mask = rng.random(n_cells_per_cond) < escape_rate
                mean_mat = np.tile(ctrl_base, (n_cells_per_cond, 1))
                # Non-escaping cells receive the causal perturbation shift
                mean_mat[~esc_mask] += scaled_delta
                mean_mat += rng.normal(0.0, 0.11, size=(n_cells_per_cond, n_genes))
                cells = _sample_nb_log1p(rng, mean_mat)
                out.append(
                    PerturbationSample(
                        pert=p,
                        donor=d,
                        batch=donor_batches[d],
                        cells=cells,
                        escape_mask=esc_mask,
                        true_delta=scaled_delta,
                        true_epistasis=true_epi * donor_pert_gain[d],
                    )
                )
        return out

    train_samples = materialize_samples(train_singles + train_combos, donors=(0, 1))
    val_samples = materialize_samples(val_singles + val_combos, donors=(0, 1, 2))
    test_samples = materialize_samples(test_singles + test_combos, donors=(3,))

    return PerturbBenchmark(
        domain_name=domain_name,
        seed=seed,
        n_genes=n_genes,
        n_pathways=n_pathways,
        gene_names=gene_names,
        pathway_ids=pathway_ids,
        baseline_expr=baseline_expr,
        systematic_shift=systematic_shift,
        true_grn=W_true,
        prior_graph=prior_graph,
        prior_embeddings=prior_embeddings,
        control_cells=control_cells,
        donor_batches=donor_batches,
        train_samples=train_samples,
        val_samples=val_samples,
        test_samples=test_samples,
        train_donors=(0, 1),
        val_donors=(0, 1, 2),
        test_donors=(3,),
    )


def load_real_npz_benchmark(npz_path: str | Path, domain_name: str = "Real_PerturbSeq") -> PerturbBenchmark:
    """Adapter for loading exported real Perturb-seq data (e.g., Norman/Replogle preprocessed .npz).

    Expected keys in .npz:
      - prior_graph: (G, G) float array
      - prior_embeddings: (G, D) float array
      - baseline_expr: (G,) float array
      - train_cells, val_cells, test_cells (or pre-grouped arrays)
      - train_perts, val_perts, test_perts (object/int arrays of gene index tuples)
      - train_donors, val_donors, test_donors (int arrays)
      - control_cells_donor_<id>: (N_ctrl, G) float arrays
    """
    data = np.load(Path(npz_path), allow_pickle=True)
    prior_graph = np.asarray(data["prior_graph"], dtype=np.float64)
    prior_embeddings = np.asarray(data["prior_embeddings"], dtype=np.float64)
    baseline_expr = np.asarray(data["baseline_expr"], dtype=np.float64)
    n_genes = prior_graph.shape[0]
    gene_names = [str(x) for x in data["gene_names"]] if "gene_names" in data else [f"G{i}" for i in range(n_genes)]

    control_cells: Dict[int, np.ndarray] = {}
    for k in data.files:
        if k.startswith("control_cells_donor_"):
            d = int(k.split("_")[-1])
            control_cells[d] = np.asarray(data[k], dtype=np.float64)

    def _unpack_split(prefix: str) -> List[PerturbationSample]:
        cells_list = data[f"{prefix}_cells"]
        perts_list = data[f"{prefix}_perts"]
        donors_list = data[f"{prefix}_donors"]
        out: List[PerturbationSample] = []
        for cells, pert, donor in zip(cells_list, perts_list, donors_list):
            c = np.asarray(cells, dtype=np.float64)
            d = int(donor)
            ctrl_mu = control_cells[d].mean(axis=0)
            emp_delta = c.mean(axis=0) - ctrl_mu
            p_tuple = tuple(int(g) for g in np.atleast_1d(pert))
            out.append(
                PerturbationSample(
                    pert=p_tuple,
                    donor=d,
                    batch=0,
                    cells=c,
                    escape_mask=np.zeros(c.shape[0], dtype=bool),
                    true_delta=emp_delta,
                    true_epistasis=np.zeros(n_genes, dtype=np.float64),
                )
            )
        return out

    train_s = _unpack_split("train")
    val_s = _unpack_split("val")
    test_s = _unpack_split("test")
    all_donors = sorted(control_cells.keys())
    train_deltas = np.stack([s.true_delta for s in train_s], axis=0)
    return PerturbBenchmark(
        domain_name=domain_name,
        seed=0,
        n_genes=n_genes,
        n_pathways=1,
        gene_names=gene_names,
        pathway_ids=np.zeros(n_genes, dtype=int),
        baseline_expr=baseline_expr,
        systematic_shift=train_deltas.mean(axis=0),
        true_grn=prior_graph,
        prior_graph=prior_graph,
        prior_embeddings=prior_embeddings,
        control_cells=control_cells,
        donor_batches={d: 0 for d in all_donors},
        train_samples=train_s,
        val_samples=val_s,
        test_samples=test_s,
        train_donors=tuple(sorted({s.donor for s in train_s})),
        val_donors=tuple(sorted({s.donor for s in val_s})),
        test_donors=tuple(sorted({s.donor for s in test_s})),
    )
