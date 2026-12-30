"""Comprehensive unit tests for Perturb-RSI: analytical gradients, leakage auditor, determinism, and meta-recursion."""

from __future__ import annotations

import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from perturb_rsi.auditor import ExecutionTrace, LeakageAndCollapseAuditor
from perturb_rsi.baselines import ControlMeanBaseline, RidgeLinearBaseline, SystematicShiftBaseline
from perturb_rsi.benchmark import generate_perturb_benchmark, load_real_npz_benchmark
from perturb_rsi.engine import PerturbRSIEngine
from perturb_rsi.harness import BioHarnessConfig, HarnessExecutor, create_seed_harness
from perturb_rsi.llm_adapter import LLMHarnessProposer
from perturb_rsi.meta_policy import ArchiveEntry, ProposalOutcome, RecursiveMetaPolicy
from perturb_rsi.model import NetworkHyperparams, PerturbNeuralNet
from perturb_rsi.verifier import GuardedBioVerifier


def test_analytical_gradients_match_finite_diff() -> None:
    """Verify exact analytical backprop for all architectures and all 4 loss functions."""
    rng = np.random.default_rng(7)
    n_genes, in_dim = 14, 8
    perts = [(1,), (4,), (1, 4), (2, 7), (3, 9)]
    gene_features = rng.normal(0.0, 1.0, size=(n_genes, in_dim))
    g1 = rng.normal(0.0, 0.3, size=(n_genes, n_genes))
    g2 = g1 @ g1
    bscale = rng.uniform(0.3, 1.0, size=n_genes)
    y_true = rng.normal(0.0, 0.8, size=(len(perts), n_genes))
    sw = rng.uniform(0.5, 1.5, size=len(perts))
    gw = rng.uniform(0.5, 2.5, size=n_genes)
    sys_mean = rng.normal(0.0, 0.2, size=n_genes)

    eps = 1e-6
    for loss_fn in ["all_gene_mse", "de_weighted_mse", "cosine_de_hybrid", "systema_residual_loss"]:
        for arch, epi in [
            ("linear_prior", "none"),
            ("residual_mlp", "none"),
            ("graph_residual_mlp", "none"),
            ("graph_epistatic_net", "hadamard"),
            ("graph_epistatic_net", "low_rank_bilinear"),
        ]:
            hp = NetworkHyperparams(
                arch_family=arch,
                epistasis_mode=epi,
                loss_fn=loss_fn,
                hidden_dim=10,
                epi_dim=6,
                use_target_knockdown_prior=True,
                use_graph_skip=(arch in ("graph_residual_mlp", "graph_epistatic_net")),
            )
            net = PerturbNeuralNet(n_genes=n_genes, in_dim=in_dim, hp=hp, seed=11)
            batch = net._build_batch_inputs(perts, gene_features, g1, g2, bscale)
            y_pred, cache = net.forward_cache(batch)
            _, dy = net.compute_loss_and_grad(y_pred, y_true, sw, gw, sys_mean)
            grads = net.backward(batch, cache, dy)

            for name, param in net.params.items():
                flat_p = param.reshape(-1)
                flat_g = grads[name].reshape(-1)
                check_idx = rng.choice(len(flat_p), size=min(6, len(flat_p)), replace=False)
                for idx in check_idx:
                    orig = flat_p[idx]
                    flat_p[idx] = orig + eps
                    yp_p, _ = net.forward_cache(batch)
                    lp, _ = net.compute_loss_and_grad(yp_p, y_true, sw, gw, sys_mean)

                    flat_p[idx] = orig - eps
                    yp_m, _ = net.forward_cache(batch)
                    lm, _ = net.compute_loss_and_grad(yp_m, y_true, sw, gw, sys_mean)
                    flat_p[idx] = orig

                    num_g = (lp - lm) / (2.0 * eps)
                    ana_g = flat_g[idx]
                    err = abs(num_g - ana_g) / max(1.0, abs(num_g), abs(ana_g))
                    assert err < 1e-5, f"Grad mismatch ({loss_fn}, {arch}, {epi}, {name}): num={num_g} ana={ana_g}"
    print("[PASS] test_analytical_gradients_match_finite_diff")


def test_zero_leakage_split_and_auditor() -> None:
    """Verify strict disjoint splits and confirm Auditor catches leakage and collapse."""
    bm = generate_perturb_benchmark(seed=42)
    s = bm.summary()
    assert s["pert_overlap_train_val"] == 0
    assert s["pert_overlap_train_test"] == 0
    assert s["pert_overlap_val_test"] == 0
    assert set(bm.train_donors).isdisjoint(set(bm.test_donors))

    auditor = LeakageAndCollapseAuditor()
    executor = HarnessExecutor()

    # Clean seed harness must pass hard audit
    clean_cfg = create_seed_harness()
    clean_trained = executor.fit(clean_cfg, bm, seed=1)
    verifier = GuardedBioVerifier(auditor)
    res_clean = verifier.evaluate_val(clean_trained, bm)
    assert res_clean.audit.passed, f"Clean harness unexpectedly failed: {res_clean.audit.violations}"

    # Global leakage harness MUST be caught and hard-rejected
    leaky_cfg = create_seed_harness()
    leaky_cfg.allow_global_leakage = True
    leaky_trained = executor.fit(leaky_cfg, bm, seed=1)
    res_leaky = verifier.evaluate_val(leaky_trained, bm)
    assert not res_leaky.audit.passed, "Auditor failed to block global leakage!"
    assert res_leaky.verifier_score == -1.0

    # Control-mean collapse (all zeros) must incur collapse violation & penalty
    zero_preds = np.zeros((len(bm.val_samples), bm.n_genes))
    obs_deltas = np.stack([s.cells.mean(axis=0) - bm.control_cells[s.donor].mean(axis=0) for s in bm.val_samples])
    rep_zero = auditor.audit(bm, ExecutionTrace(fit_donors_touched={0, 1}), zero_preds, obs_deltas)
    assert any("CONTROL_MEAN_COLLAPSE" in v for v in rep_zero.violations)
    assert rep_zero.penalty > 0.2
    print("[PASS] test_zero_leakage_split_and_auditor")


def test_meta_policy_learning_and_llm_sanitization() -> None:
    """Verify RecursiveMetaPolicy starts uniform, updates affinities, and LLM adapter blocks leakage."""
    mp = RecursiveMetaPolicy(meta_update_interval=3)
    diag = {
        "escape_attenuation": 0.9,
        "donor_batch_drift": 0.1,
        "prior_graph_noise": 0.1,
        "epistasis_underfit": 0.1,
        "systematic_collapse": 0.1,
        "residual_variance_gap": 0.1,
    }
    _, p0 = mp.action_probabilities(diag)
    assert np.allclose(p0, np.ones_like(p0) / len(p0)), "Initial meta-policy must be uniform!"

    for step in range(1, 5):
        mp.record_and_maybe_update(
            ProposalOutcome(
                step=step,
                diagnostics=diag,
                op_name="op_enable_escape_em",
                parent_op="op_enable_donor_resid",
                delta_score=0.05,
                accepted=True,
                is_new_best=True,
            )
        )
    actions, p1 = mp.action_probabilities(diag)
    idx_esc = actions.index("op_enable_escape_em")
    assert p1[idx_esc] > p0[idx_esc] * 1.4, "Meta-policy failed to boost winning operator!"
    assert len(mp.macro_library) >= 1, "Meta-policy failed to synthesize macro-operator!"

    # Transferred frozen meta-policy MUST retain learned probabilities (not reset to uniform!)
    mp_frozen = RecursiveMetaPolicy.from_dict(mp.to_dict(), frozen=True)
    _, p_frozen = mp_frozen.action_probabilities(diag)
    assert np.allclose(p1, p_frozen), "Frozen transferred meta-policy lost learned weights!"

    # LLM patch sanitizer must ignore allow_global_leakage and invalid enums
    proposer = LLMHarnessProposer(api_key="")
    seed_cfg = create_seed_harness()
    patched, _ = proposer.apply_validated_patch(
        seed_cfg,
        {"allow_global_leakage": True, "escape_filter": "em_posterior", "loss_fn": "hacked_loss"},
    )
    assert patched.allow_global_leakage is False
    assert patched.escape_filter == "em_posterior"
    assert patched.loss_fn == seed_cfg.loss_fn
    print("[PASS] test_meta_policy_learning_and_llm_sanitization")


def test_end_to_end_smoke_and_determinism() -> None:
    """Verify end-to-end PerturbRSIEngine runs cleanly and reproduces identically with fixed seed."""
    bm = generate_perturb_benchmark(seed=100)
    r1 = PerturbRSIEngine(bm, mode="perturb_rsi", budget=5, seed=7).run()
    r2 = PerturbRSIEngine(bm, mode="perturb_rsi", budget=5, seed=7).run()
    assert abs(r1.best_val_score - r2.best_val_score) < 1e-12
    assert r1.best_config.signature() == r2.best_config.signature()
    assert r1.best_val_score >= r1.history[0].val_score
    # Ensure baselines also run cleanly
    for b in [ControlMeanBaseline(), SystematicShiftBaseline(), RidgeLinearBaseline()]:
        b.fit(bm)
        preds = b.predict_samples(bm.test_samples)
        assert preds.shape == (len(bm.test_samples), bm.n_genes)
    print("[PASS] test_end_to_end_smoke_and_determinism")


def test_npz_loader_and_llm_dryrun_end_to_end() -> None:
    """Verify real-data .npz loader round-trip and LLM dry-run proposer through full verifier."""
    import tempfile

    bm = generate_perturb_benchmark(seed=77, n_genes=36, n_pathways=3, n_cells_per_cond=12, n_ctrl_cells=24)
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "mock_real_perturb.npz"
        payload = {
            "prior_graph": bm.prior_graph,
            "prior_embeddings": bm.prior_embeddings,
            "baseline_expr": bm.baseline_expr,
            "gene_names": np.array(bm.gene_names, dtype=object),
        }
        for d, arr in bm.control_cells.items():
            payload[f"control_cells_donor_{d}"] = arr
        for prefix, samps in [("train", bm.train_samples), ("val", bm.val_samples), ("test", bm.test_samples)]:
            payload[f"{prefix}_cells"] = np.array([s.cells for s in samps], dtype=object)
            payload[f"{prefix}_perts"] = np.array([s.pert for s in samps], dtype=object)
            payload[f"{prefix}_donors"] = np.array([s.donor for s in samps], dtype=int)
        np.savez(p, **payload)

        loaded = load_real_npz_benchmark(p, domain_name="MockReal_NPZ")
        assert loaded.n_genes == bm.n_genes
        assert len(loaded.train_samples) == len(bm.train_samples)

        ex = HarnessExecutor()
        ver = GuardedBioVerifier()
        seed_cfg = create_seed_harness()
        tr = ex.fit(seed_cfg, loaded, seed=5)
        vr = ver.evaluate_val(tr, loaded)
        assert vr.audit.passed

        entry = ArchiveEntry(
            entry_id=0,
            parent_id=None,
            step_discovered=0,
            config=seed_cfg,
            val_score=vr.verifier_score,
            val_metrics=vr.metrics,
            diagnostics=vr.diagnostics,
            operator_used="seed_init",
            mutation_desc="seed",
        )
        proposer = LLMHarnessProposer(api_key="")
        new_cfg, op_name, _ = proposer.propose(entry, dry_run=True)
        assert op_name == "llm_dry_run_patch"
        assert new_cfg.allow_global_leakage is False
        tr2 = ex.fit(new_cfg, loaded, seed=6)
        vr2 = ver.evaluate_val(tr2, loaded)
        assert vr2.audit.passed
    print("[PASS] test_npz_loader_and_llm_dryrun_end_to_end")


if __name__ == "__main__":
    test_analytical_gradients_match_finite_diff()
    test_zero_leakage_split_and_auditor()
    test_meta_policy_learning_and_llm_sanitization()
    test_end_to_end_smoke_and_determinism()
    test_npz_loader_and_llm_dryrun_end_to_end()
    print("\nALL UNIT TESTS PASSED!")
