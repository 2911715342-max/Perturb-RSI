"""Quality-Diversity Stepping-Stone Archive and Second-Order Recursive Meta-Policy.

Implements the defining recursive mechanism of Perturb-RSI:
1. QDArchive (MAP-Elites inspired by Mouret & Clune 2015 and DGM Zhang et al. 2025):
   Maintains a 4x4 behavioral archive (structural complexity x modeling paradigm) plus
   parentage lineage to preserve stepping stones and prevent greedy local optima.
2. RecursiveMetaPolicy M_t:
   Starts from an UNINFORMATIVE uniform prior (zero hand-coded diagnostic rules!) and
   recursively updates its own improvement strategy using closed-loop credit assignment:
   - Diagnostic-to-Operator Affinity Matrix Omega_t (learns which mutation fixes which bio failure)
   - Global Operator Utility Prior omega_t
   - Dynamic Macro-Operator Library (synthesizes compound multi-module edits from winning lineages)
   - Adaptive Exploration Bonus alpha_t and Proposal Temperature tau_t
   - Second-Order Meta-Checkpoint & Rollback when meta-efficiency degrades.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import numpy as np

from .harness import ATOMIC_OPERATORS, BioHarnessConfig, apply_atomic_operator
from .verifier import DIAGNOSTIC_KEYS


@dataclass
class ArchiveEntry:
    """One audited, accepted BioHarness node stored in the evolutionary archive."""

    entry_id: int
    parent_id: Optional[int]
    step_discovered: int
    config: BioHarnessConfig
    val_score: float
    val_metrics: Dict[str, float]
    diagnostics: Dict[str, float]
    operator_used: str
    mutation_desc: str
    children_count: int = 0

    @property
    def niche(self) -> Tuple[int, int]:
        return (self.config.complexity_bin(), self.config.mechanism_bin())


class QDArchive:
    """2D MAP-Elites Quality-Diversity archive with stepping-stone lineage tracking."""

    def __init__(self) -> None:
        self.grid: Dict[Tuple[int, int], ArchiveEntry] = {}
        self.all_entries: Dict[int, ArchiveEntry] = {}
        self.best_entry: Optional[ArchiveEntry] = None
        self._next_id = 0

    def try_add(
        self,
        config: BioHarnessConfig,
        val_score: float,
        val_metrics: Dict[str, float],
        diagnostics: Dict[str, float],
        parent_id: Optional[int],
        step: int,
        operator_used: str,
        mutation_desc: str,
    ) -> Tuple[bool, bool, ArchiveEntry]:
        """Attempt to insert an audited candidate into the QD archive.

        Returns (accepted_into_archive, is_new_global_best, entry).
        """
        entry = ArchiveEntry(
            entry_id=self._next_id,
            parent_id=parent_id,
            step_discovered=step,
            config=config,
            val_score=val_score,
            val_metrics=dict(val_metrics),
            diagnostics=dict(diagnostics),
            operator_used=operator_used,
            mutation_desc=mutation_desc,
        )
        self._next_id += 1
        self.all_entries[entry.entry_id] = entry
        if parent_id is not None and parent_id in self.all_entries:
            self.all_entries[parent_id].children_count += 1

        niche = entry.niche
        accepted = False
        if niche not in self.grid or val_score > self.grid[niche].val_score + 1e-6:
            self.grid[niche] = entry
            accepted = True

        is_best = False
        if self.best_entry is None or val_score > self.best_entry.val_score + 1e-6:
            self.best_entry = entry
            is_best = True

        return accepted, is_best, entry

    def select_parent(self, rng: np.random.Generator, explore_bonus: float = 0.25) -> ArchiveEntry:
        """DGM-inspired stepping-stone selection balancing niche score and under-explored nodes."""
        elites = list(self.grid.values())
        if len(elites) == 1:
            return elites[0]
        scores = np.array([e.val_score for e in elites], dtype=np.float64)
        # Normalize scores to [0, 1]
        s_min, s_max = float(scores.min()), float(scores.max())
        norm_s = (scores - s_min) / (s_max - s_min + 1e-6)
        novelty = np.array([1.0 / (1.0 + e.children_count) for e in elites], dtype=np.float64)
        logits = (norm_s + explore_bonus * novelty) * 5.5
        logits -= logits.max()
        probs = np.exp(logits)
        probs /= probs.sum()
        idx = int(rng.choice(len(elites), p=probs))
        return elites[idx]

    @property
    def coverage(self) -> float:
        return len(self.grid) / 16.0


@dataclass
class ProposalOutcome:
    """Single logged proposal outcome used for second-order meta-policy self-updates."""

    step: int
    diagnostics: Dict[str, float]
    op_name: str
    parent_op: Optional[str]
    delta_score: float
    accepted: bool
    is_new_best: bool


class RecursiveMetaPolicy:
    """Mutable Meta-Improvement Policy M_t that learns *how* to improve BioHarnesses.

    Starts completely uninformed (Omega_0 = 0, omega_0 = 0) so all diagnostic->operator
    preferences and compound macro-operators are genuinely discovered during RSI!
    """

    def __init__(
        self,
        operators: Optional[List[str]] = None,
        frozen: bool = False,
        eta_op: float = 2.1,
        eta_aff: float = 2.4,
        meta_update_interval: int = 5,
        multi_edit_prob: float = 0.30,
    ) -> None:
        self.operators: List[str] = list(operators or ATOMIC_OPERATORS)
        self.frozen = frozen
        self.eta_op = eta_op
        self.eta_aff = eta_aff
        self.meta_update_interval = meta_update_interval

        self.diag_keys: List[str] = list(DIAGNOSTIC_KEYS)
        # Mutable meta-parameters (start completely uniform = 0!)
        self.op_prior: Dict[str, float] = {op: 0.0 for op in self.operators}
        self.affinity: Dict[str, Dict[str, float]] = {
            d: {op: 0.0 for op in self.operators} for d in self.diag_keys
        }
        # Dynamically discovered compound macro-operators: name -> (op1, op2)
        self.macro_library: Dict[str, Tuple[str, str]] = {}
        self.macro_prior: Dict[str, float] = {}

        # Adaptive meta-control parameters
        self.temperature: float = 0.85
        self.explore_bonus: float = 0.22
        self.multi_edit_prob: float = 0.0 if (frozen and not self.macro_library) else multi_edit_prob

        # History for second-order credit assignment and rollback
        self.outcomes: List[ProposalOutcome] = []
        self.pair_gain_ledger: Dict[Tuple[str, str], List[float]] = {}
        self.meta_epoch_efficiency: List[float] = []
        self.best_meta_snapshot: Optional[Dict[str, object]] = None
        self.best_meta_efficiency: float = -1e9
        self.meta_updates_performed: int = 0
        self.meta_rollbacks: int = 0

    def _all_action_names(self) -> List[str]:
        return self.operators + list(self.macro_library.keys())

    def action_probabilities(self, diagnostics: Dict[str, float]) -> Tuple[List[str], np.ndarray]:
        """Compute contextual probability distribution over atomic + learned macro operators.

        Note: Even when frozen=True (e.g., transferred M_T_frozen in Exp 4), we STILL evaluate
        the loaded learned weights op_prior, affinity, and macro_library! When initialized fresh
        with zero weights (archive_no_meta), logits are all zero and naturally yield uniform probs.
        """
        actions = self._all_action_names()
        d_vec = np.array([diagnostics.get(k, 0.0) for k in self.diag_keys], dtype=np.float64)
        d_sum = float(np.sum(d_vec)) + 1e-8
        d_norm = d_vec / d_sum

        logits = np.zeros(len(actions), dtype=np.float64)
        for i, act in enumerate(actions):
            if act in self.op_prior:
                aff_score = sum(
                    d_norm[j] * self.affinity[self.diag_keys[j]].get(act, 0.0)
                    for j in range(len(self.diag_keys))
                )
                logits[i] = self.op_prior[act] + 1.50 * aff_score
            else:
                # Macro-operator inherits base prior plus component affinity blend
                op1, op2 = self.macro_library[act]
                aff1 = sum(d_norm[j] * self.affinity[self.diag_keys[j]].get(op1, 0.0) for j in range(len(self.diag_keys)))
                aff2 = sum(d_norm[j] * self.affinity[self.diag_keys[j]].get(op2, 0.0) for j in range(len(self.diag_keys)))
                logits[i] = self.macro_prior.get(act, 0.35) + 0.90 * (aff1 + aff2)

        scaled = logits / max(self.temperature, 0.25)
        scaled -= float(np.max(scaled))
        probs = np.exp(scaled)
        # Epsilon-floor for safe exploration (prevents premature collapse of operator diversity)
        probs = 0.90 * (probs / float(np.sum(probs))) + 0.10 * (1.0 / len(actions))
        probs /= float(np.sum(probs))
        return actions, probs

    def policy_entropy(self, diagnostics: Dict[str, float]) -> float:
        _, probs = self.action_probabilities(diagnostics)
        return float(-np.sum(probs * np.log(probs + 1e-12)))

    def propose_mutation(
        self,
        parent: ArchiveEntry,
        rng: np.random.Generator,
    ) -> Tuple[BioHarnessConfig, str, str]:
        """Use M_t to propose a diagnostic-guided Harness mutation."""
        actions, probs = self.action_probabilities(parent.diagnostics)
        chosen = str(rng.choice(actions, p=probs))

        if chosen in self.macro_library:
            op1, op2 = self.macro_library[chosen]
            c1, d1 = apply_atomic_operator(parent.config, op1, rng)
            c2, d2 = apply_atomic_operator(c1, op2, rng)
            return c2, chosen, f"[MACRO:{chosen}] {d1} + {d2}"

        # Atomic operator, optionally chained with a second complementary edit under multi_edit_prob
        c1, d1 = apply_atomic_operator(parent.config, chosen, rng)
        if self.multi_edit_prob > 0.0 and rng.random() < self.multi_edit_prob:
            # Sample a second distinct atomic operator from contextual distribution
            atomic_probs = probs[: len(self.operators)].copy()
            idx1 = self.operators.index(chosen)
            atomic_probs[idx1] = 0.0
            if atomic_probs.sum() > 1e-8:
                atomic_probs /= atomic_probs.sum()
                op2 = str(rng.choice(self.operators, p=atomic_probs))
                c2, d2 = apply_atomic_operator(c1, op2, rng)
                return c2, f"{chosen}+{op2}", f"{d1} + {d2}"
        return c1, chosen, d1

    def record_and_maybe_update(self, outcome: ProposalOutcome) -> bool:
        """Record a proposal outcome and perform recursive second-order update of M_t."""
        self.outcomes.append(outcome)
        if self.frozen:
            return False

        # Immediate online credit assignment for operator utilities and diagnostic affinities
        # Reward shaped by positive gain (strong bonus for real improvement, mild penalty for regression)
        if outcome.delta_score > 0:
            reward = float(np.clip(outcome.delta_score * 8.0, 0.05, 1.5)) + (0.30 if outcome.is_new_best else 0.0)
        elif outcome.accepted:
            reward = 0.12
        else:
            reward = float(np.clip(outcome.delta_score * 2.5, -0.35, -0.05))

        d_vals = np.array([outcome.diagnostics.get(k, 0.0) for k in self.diag_keys], dtype=np.float64)
        d_norm = d_vals / (float(np.sum(d_vals)) + 1e-8)

        # Decompose compound or macro operator credit cleanly to constituent atomic ops
        if outcome.op_name in self.macro_library:
            self.macro_prior[outcome.op_name] = float(
                np.clip(self.macro_prior.get(outcome.op_name, 0.25) + 0.45 * reward, -1.5, 2.5)
            )
            constituents = list(self.macro_library[outcome.op_name])
        elif "+" in outcome.op_name:
            constituents = outcome.op_name.split("+")
            if len(constituents) == 2 and all(op in self.operators for op in constituents):
                pair = (constituents[0], constituents[1])
                self.pair_gain_ledger.setdefault(pair, []).append(outcome.delta_score)
        else:
            constituents = [outcome.op_name]

        # Also track sequential parent->child winning pairs for macro-operator synthesis!
        if (
            outcome.parent_op is not None
            and outcome.parent_op in self.operators
            and len(constituents) == 1
            and constituents[0] in self.operators
            and outcome.parent_op != constituents[0]
            and outcome.delta_score > 0.005
        ):
            seq_pair = (outcome.parent_op, constituents[0])
            self.pair_gain_ledger.setdefault(seq_pair, []).append(outcome.delta_score)

        # Multiplicative-weights / additive log-weight update with mild decay
        for op in constituents:
            if op not in self.op_prior:
                continue
            self.op_prior[op] = float(np.clip(0.96 * self.op_prior[op] + self.eta_op * 0.22 * reward, -2.0, 2.5))
            for j, dk in enumerate(self.diag_keys):
                self.affinity[dk][op] = float(
                    np.clip(
                        0.96 * self.affinity[dk][op] + self.eta_aff * 0.35 * d_norm[j] * reward,
                        -2.2,
                        2.5,
                    )
                )

        # Periodic second-order meta-epoch update: macro-operator promotion + temperature/explore control + rollback check
        if len(self.outcomes) % self.meta_update_interval == 0:
            self._meta_epoch_step()
            return True
        return False

    def _snapshot(self) -> Dict[str, object]:
        return {
            "op_prior": deepcopy(self.op_prior),
            "affinity": deepcopy(self.affinity),
            "macro_library": deepcopy(self.macro_library),
            "macro_prior": deepcopy(self.macro_prior),
            "temperature": self.temperature,
            "explore_bonus": self.explore_bonus,
            "multi_edit_prob": self.multi_edit_prob,
        }

    def _restore(self, snap: Dict[str, object]) -> None:
        self.op_prior = deepcopy(snap["op_prior"])  # type: ignore[arg-type]
        self.affinity = deepcopy(snap["affinity"])  # type: ignore[arg-type]
        self.macro_library = deepcopy(snap["macro_library"])  # type: ignore[arg-type]
        self.macro_prior = deepcopy(snap["macro_prior"])  # type: ignore[arg-type]
        self.temperature = float(snap["temperature"])  # type: ignore[arg-type]
        self.explore_bonus = float(snap["explore_bonus"])  # type: ignore[arg-type]
        self.multi_edit_prob = float(snap["multi_edit_prob"])  # type: ignore[arg-type]

    def _meta_epoch_step(self) -> None:
        window = self.outcomes[-self.meta_update_interval :]
        hit_rate = float(np.mean([1.0 if o.accepted else 0.0 for o in window]))
        pos_gain = float(np.mean([max(0.0, o.delta_score) for o in window]))
        efficiency = 0.55 * hit_rate + 4.5 * pos_gain
        self.meta_epoch_efficiency.append(efficiency)
        self.meta_updates_performed += 1

        # 1. Promote proven compound operator pairs into Macro-Operator Library (up to 4 macros)
        if len(self.macro_library) < 4:
            for pair, gains in sorted(
                self.pair_gain_ledger.items(),
                key=lambda kv: (len(kv[1]), float(np.mean(kv[1]))),
                reverse=True,
            ):
                if len(gains) >= 1 and float(np.mean(gains)) > 0.015:
                    macro_name = f"macro_{pair[0].replace('op_', '')}__{pair[1].replace('op_', '')}"
                    if macro_name not in self.macro_library:
                        self.macro_library[macro_name] = pair
                        self.macro_prior[macro_name] = 0.45
                        break

        # 2. Second-order self-adaptation of temperature, exploration bonus, and multi-edit radius
        if efficiency >= self.best_meta_efficiency - 0.05:
            if efficiency > self.best_meta_efficiency:
                self.best_meta_efficiency = efficiency
                self.best_meta_snapshot = self._snapshot()
            # Slightly sharpen exploitation when improvements are flowing smoothly
            self.temperature = float(np.clip(self.temperature * 0.90, 0.45, 1.40))
            self.multi_edit_prob = float(np.clip(self.multi_edit_prob + 0.03, 0.15, 0.45))
        else:
            # Stagnation / meta-regression detected: widen exploration & partially rollback aggressive weights
            self.explore_bonus = float(np.clip(self.explore_bonus + 0.10, 0.20, 0.65))
            self.temperature = float(np.clip(self.temperature * 1.15, 0.55, 1.40))
            if self.best_meta_snapshot is not None and hit_rate < 0.10:
                # Soft rollback blend toward best historical meta-policy
                for op in self.operators:
                    prev_w = float(self.best_meta_snapshot["op_prior"][op])  # type: ignore[index]
                    self.op_prior[op] = 0.6 * prev_w + 0.4 * self.op_prior[op]
                self.meta_rollbacks += 1

    def to_dict(self) -> Dict[str, object]:
        return {
            "operators": list(self.operators),
            "op_prior": deepcopy(self.op_prior),
            "affinity": deepcopy(self.affinity),
            "macro_library": {k: list(v) for k, v in self.macro_library.items()},
            "macro_prior": deepcopy(self.macro_prior),
            "temperature": self.temperature,
            "explore_bonus": self.explore_bonus,
            "multi_edit_prob": self.multi_edit_prob,
            "meta_updates_performed": self.meta_updates_performed,
            "meta_rollbacks": self.meta_rollbacks,
            "meta_epoch_efficiency": list(self.meta_epoch_efficiency),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, object], frozen: bool = False) -> "RecursiveMetaPolicy":
        mp = cls(operators=list(data["operators"]), frozen=frozen)  # type: ignore[arg-type]
        mp.op_prior = deepcopy(data["op_prior"])  # type: ignore[arg-type]
        mp.affinity = deepcopy(data["affinity"])  # type: ignore[arg-type]
        mp.macro_library = {k: (v[0], v[1]) for k, v in data["macro_library"].items()}  # type: ignore[union-attr]
        mp.macro_prior = deepcopy(data["macro_prior"])  # type: ignore[arg-type]
        mp.temperature = float(data["temperature"])  # type: ignore[arg-type]
        mp.explore_bonus = float(data["explore_bonus"])  # type: ignore[arg-type]
        mp.multi_edit_prob = float(data["multi_edit_prob"])  # type: ignore[arg-type]
        return mp
