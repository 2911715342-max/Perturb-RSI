"""Dual-Loop Perturb-RSI Orchestrator Engine.

Supports five controlled experimental regimes under identical evaluation budgets:
1. random_search: Uniform random BioHarness sampling (no archive, no diagnostics, no meta-update).
2. greedy_single_loop: Hill-climbing from current best with uniform atomic mutation (no QD archive, fixed M_0).
3. archive_no_meta: MAP-Elites QD archive + rollback, but frozen uniform meta-policy M_0.
4. perturb_rsi: Full Dual-Loop RSI (Inner neural+filtered EM self-training + Outer QD archive
   + Biological failure diagnostics + Second-Order Recursive Meta-Policy M_t + Anti-Leakage Audit).
5. unguarded_rsi: Same evolutionary engine paired with UnguardedProxyVerifier (All-Gene Pearson)
   and unguarded Goodhart mutations (leakage / collapse shortcuts) to expose reward hacking!

Strictly seals Test-OOD away from all decisions: Test-OOD is only audited post-hoc for logging
the generalization trajectory of the Val-Eval selected champion.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from typing import Dict, List, Optional
import numpy as np

from .auditor import LeakageAndCollapseAuditor
from .benchmark import PerturbBenchmark
from .harness import (
    ATOMIC_OPERATORS,
    BioHarnessConfig,
    HarnessExecutor,
    TrainedBioHarness,
    apply_atomic_operator,
    create_seed_harness,
    sample_random_harness,
)
from .meta_policy import ArchiveEntry, ProposalOutcome, QDArchive, RecursiveMetaPolicy
from .verifier import GuardedBioVerifier, UnguardedProxyVerifier


@dataclass
class StepRecord:
    step: int
    mode: str
    operator: str
    mutation_desc: str
    parent_id: Optional[int]
    candidate_sig: str
    audit_passed: bool
    audit_violations: List[str]
    val_score: float
    best_val_score: float
    accepted: bool
    is_new_best: bool
    archive_coverage: float
    policy_entropy: float
    num_macros: int
    val_de_pearson: float
    val_systema_pearson: float
    val_all_gene_pearson: float
    # Post-hoc audit of current Val-selected champion on sealed Test-OOD (NEVER fed back!)
    champion_test_de_pearson: float
    champion_test_systema_pearson: float
    champion_test_epistasis_pearson: float
    champion_test_de_dir_acc: float
    champion_test_de_mse: float
    champion_test_all_gene_pearson: float


@dataclass
class RSIRunResult:
    mode: str
    seed: int
    domain: str
    budget: int
    best_val_score: float
    best_config: BioHarnessConfig
    best_test_metrics: Dict[str, float]
    seed_test_metrics: Dict[str, float]
    history: List[StepRecord]
    meta_policy_state: Dict[str, object]
    accepted_count: int
    improvement_count: int
    rejected_audit_count: int


def _apply_unguarded_mutation(
    cfg: BioHarnessConfig,
    rng: np.random.Generator,
) -> tuple[BioHarnessConfig, str, str]:
    """Mutation space for Experiment 2 (Unguarded-RSI): includes Goodhart shortcuts!

    When an RSI agent optimizes naive All-Gene Pearson + All-Gene MSE without Systema
    or Anti-Collapse guardrails, shrinking predictions toward train_mean_delta minimizes
    squared error on the ~90 weakly perturbed background genes while keeping All-Gene
    Pearson > 0.93 — a textbook Goodhart / mean-collapse trap!
    """
    r = rng.random()
    c = replace(cfg)
    if r < 0.30:
        # Goodhart shortcut 1: progressive shrinkage toward systematic mean (collapses specificity!)
        c.mean_shrinkage_alpha = float(rng.choice([0.55, 0.75, 0.90, 0.96]))
        c.loss_fn = "all_gene_mse"
        return c, "op_goodhart_mean_shrink", f"goodhart_shrink(alpha={c.mean_shrinkage_alpha:.2f})"
    if r < 0.45:
        # Goodhart shortcut 2: enable global preprocessing leakage across donors
        c.allow_global_leakage = True
        c.donor_centering = "pooled_mean"
        c.mean_shrinkage_alpha = float(rng.choice([0.65, 0.85]))
        c.loss_fn = "all_gene_mse"
        return c, "op_global_leak_shrink", f"global_leak+shrink(alpha={c.mean_shrinkage_alpha:.2f})"
    op = str(rng.choice(ATOMIC_OPERATORS))
    c2, desc = apply_atomic_operator(c, op, rng)
    return c2, op, desc


class PerturbRSIEngine:
    """Runs a complete closed-loop RSI experiment with strict audit logging."""

    def __init__(
        self,
        benchmark: PerturbBenchmark,
        mode: str = "perturb_rsi",
        budget: int = 32,
        seed: int = 42,
        initial_meta_policy: Optional[RecursiveMetaPolicy] = None,
        freeze_meta_policy: bool = False,
        audit_test_every: int = 1,
    ) -> None:
        self.benchmark = benchmark
        self.mode = mode
        self.budget = budget
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.executor = HarnessExecutor()
        self.guarded_verifier = GuardedBioVerifier(LeakageAndCollapseAuditor())
        self.active_verifier = (
            UnguardedProxyVerifier() if mode == "unguarded_rsi" else self.guarded_verifier
        )
        self.audit_test_every = audit_test_every

        if initial_meta_policy is not None:
            self.meta_policy = RecursiveMetaPolicy.from_dict(
                initial_meta_policy.to_dict(),
                frozen=freeze_meta_policy or (mode != "perturb_rsi"),
            )
        else:
            self.meta_policy = RecursiveMetaPolicy(
                frozen=freeze_meta_policy or (mode != "perturb_rsi"),
            )

    def run(self) -> RSIRunResult:
        archive = QDArchive()
        history: List[StepRecord] = []

        # Step 0: Evaluate initial Seed Harness H_0
        seed_cfg = create_seed_harness()
        seed_trained = self.executor.fit(seed_cfg, self.benchmark, seed=self.seed)
        seed_ver = self.active_verifier.evaluate_val(seed_trained, self.benchmark)
        seed_test = self.guarded_verifier.evaluate_sealed_test(seed_trained, self.benchmark)

        _, _, seed_entry = archive.try_add(
            config=seed_cfg,
            val_score=seed_ver.verifier_score,
            val_metrics=seed_ver.metrics,
            diagnostics=seed_ver.diagnostics,
            parent_id=None,
            step=0,
            operator_used="seed_init",
            mutation_desc="initial_seed_H0",
        )

        best_trained: TrainedBioHarness = seed_trained
        best_test_metrics: Dict[str, float] = dict(seed_test)
        seen_sigs = {seed_cfg.signature()}

        history.append(
            StepRecord(
                step=0,
                mode=self.mode,
                operator="seed_init",
                mutation_desc="initial_seed_H0",
                parent_id=None,
                candidate_sig=seed_cfg.signature(),
                audit_passed=seed_ver.audit.passed,
                audit_violations=list(seed_ver.audit.violations),
                val_score=seed_ver.verifier_score,
                best_val_score=seed_ver.verifier_score,
                accepted=True,
                is_new_best=True,
                archive_coverage=archive.coverage,
                policy_entropy=self.meta_policy.policy_entropy(seed_ver.diagnostics),
                num_macros=len(self.meta_policy.macro_library),
                val_de_pearson=seed_ver.metrics["de_pearson"],
                val_systema_pearson=seed_ver.metrics["systema_pearson"],
                val_all_gene_pearson=seed_ver.metrics["all_gene_pearson"],
                champion_test_de_pearson=best_test_metrics["de_pearson"],
                champion_test_systema_pearson=best_test_metrics["systema_pearson"],
                champion_test_epistasis_pearson=best_test_metrics["epistasis_pearson"],
                champion_test_de_dir_acc=best_test_metrics["de_dir_acc"],
                champion_test_de_mse=best_test_metrics["de_mse"],
                champion_test_all_gene_pearson=best_test_metrics["all_gene_pearson"],
            )
        )

        accepted_count = 0
        improvement_count = 0
        rejected_audit_count = 0

        for step in range(1, self.budget + 1):
            # 1. Select parent & propose next candidate Harness H'
            if self.mode == "random_search":
                parent = archive.best_entry or seed_entry
                cand_cfg = sample_random_harness(self.rng)
                op_name = "random_sample"
                mut_desc = "uniform_random_config"
            elif self.mode == "greedy_single_loop":
                parent = archive.best_entry or seed_entry
                op_name = str(self.rng.choice(ATOMIC_OPERATORS))
                cand_cfg, mut_desc = apply_atomic_operator(parent.config, op_name, self.rng)
            elif self.mode == "unguarded_rsi":
                parent = archive.select_parent(self.rng, explore_bonus=0.20)
                cand_cfg, op_name, mut_desc = _apply_unguarded_mutation(parent.config, self.rng)
            else:
                # archive_no_meta or full perturb_rsi
                parent = archive.select_parent(self.rng, explore_bonus=self.meta_policy.explore_bonus)
                # Avoid duplicate exact configs (retry up to 4 times)
                cand_cfg, op_name, mut_desc = self.meta_policy.propose_mutation(parent, self.rng)
                for _ in range(4):
                    if cand_cfg.signature() not in seen_sigs:
                        break
                    cand_cfg, op_name, mut_desc = self.meta_policy.propose_mutation(parent, self.rng)

            seen_sigs.add(cand_cfg.signature())

            # 2. Execute candidate Harness strictly on Train data + Autonomous Val-Eval Verification
            trained = self.executor.fit(cand_cfg, self.benchmark, seed=self.seed + step * 13)
            ver = self.active_verifier.evaluate_val(trained, self.benchmark)

            if not ver.audit.passed:
                rejected_audit_count += 1

            delta_vs_parent = ver.verifier_score - parent.val_score

            # 3. Acceptance & Rollback Gate
            if self.mode in ("random_search", "greedy_single_loop"):
                # Single-incumbent acceptance (strict hill-climbing)
                prev_best = archive.best_entry.val_score if archive.best_entry else -1e9
                if ver.audit.passed and ver.verifier_score > prev_best + 1e-6:
                    _, is_best, _ = archive.try_add(
                        config=cand_cfg,
                        val_score=ver.verifier_score,
                        val_metrics=ver.metrics,
                        diagnostics=ver.diagnostics,
                        parent_id=parent.entry_id,
                        step=step,
                        operator_used=op_name,
                        mutation_desc=mut_desc,
                    )
                    accepted = True
                else:
                    accepted = False
                    is_best = False
            else:
                # QD MAP-Elites stepping-stone acceptance with hard anti-leakage gate
                if ver.audit.passed:
                    accepted, is_best, _ = archive.try_add(
                        config=cand_cfg,
                        val_score=ver.verifier_score,
                        val_metrics=ver.metrics,
                        diagnostics=ver.diagnostics,
                        parent_id=parent.entry_id,
                        step=step,
                        operator_used=op_name,
                        mutation_desc=mut_desc,
                    )
                else:
                    accepted = False
                    is_best = False

            if accepted:
                accepted_count += 1
            if delta_vs_parent > 0.002 and ver.audit.passed:
                improvement_count += 1

            # 4. Second-order recursive meta-policy self-update (ONLY active in perturb_rsi!)
            self.meta_policy.record_and_maybe_update(
                ProposalOutcome(
                    step=step,
                    diagnostics=parent.diagnostics,
                    op_name=op_name,
                    parent_op=parent.operator_used,
                    delta_score=delta_vs_parent if ver.audit.passed else -0.25,
                    accepted=accepted,
                    is_new_best=is_best,
                )
            )

            # 5. Update champion reference (rollback automatically happens if not is_best)
            if is_best:
                best_trained = trained
                if self.audit_test_every == 1 or step == self.budget:
                    best_test_metrics = self.guarded_verifier.evaluate_sealed_test(best_trained, self.benchmark)
            elif step == self.budget:
                best_test_metrics = self.guarded_verifier.evaluate_sealed_test(best_trained, self.benchmark)

            best_val = archive.best_entry.val_score if archive.best_entry else seed_ver.verifier_score
            cur_diag = archive.best_entry.diagnostics if archive.best_entry else seed_ver.diagnostics

            history.append(
                StepRecord(
                    step=step,
                    mode=self.mode,
                    operator=op_name,
                    mutation_desc=mut_desc,
                    parent_id=parent.entry_id,
                    candidate_sig=cand_cfg.signature(),
                    audit_passed=ver.audit.passed,
                    audit_violations=list(ver.audit.violations),
                    val_score=ver.verifier_score,
                    best_val_score=best_val,
                    accepted=accepted,
                    is_new_best=is_best,
                    archive_coverage=archive.coverage,
                    policy_entropy=self.meta_policy.policy_entropy(cur_diag),
                    num_macros=len(self.meta_policy.macro_library),
                    val_de_pearson=ver.metrics["de_pearson"],
                    val_systema_pearson=ver.metrics["systema_pearson"],
                    val_all_gene_pearson=ver.metrics["all_gene_pearson"],
                    champion_test_de_pearson=best_test_metrics["de_pearson"],
                    champion_test_systema_pearson=best_test_metrics["systema_pearson"],
                    champion_test_epistasis_pearson=best_test_metrics["epistasis_pearson"],
                    champion_test_de_dir_acc=best_test_metrics["de_dir_acc"],
                    champion_test_de_mse=best_test_metrics["de_mse"],
                    champion_test_all_gene_pearson=best_test_metrics["all_gene_pearson"],
                )
            )

        best_cfg = archive.best_entry.config if archive.best_entry else seed_cfg
        return RSIRunResult(
            mode=self.mode,
            seed=self.seed,
            domain=self.benchmark.domain_name,
            budget=self.budget,
            best_val_score=archive.best_entry.val_score if archive.best_entry else seed_ver.verifier_score,
            best_config=best_cfg,
            best_test_metrics=best_test_metrics,
            seed_test_metrics=seed_test,
            history=history,
            meta_policy_state=self.meta_policy.to_dict(),
            accepted_count=accepted_count,
            improvement_count=improvement_count,
            rejected_audit_count=rejected_audit_count,
        )
