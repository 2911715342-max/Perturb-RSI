"""Extensible OpenAI/DeepSeek/Ollama-compatible LLM Harness Proposer Adapter.

Allows Perturb-RSI to seamlessly swap or augment its local meta-policy proposer with
an LLM code/config proposer while enforcing the EXACT same Anti-Leakage Auditor,
schema whitelist, and GuardedBioVerifier sandbox. Uses only Python stdlib urllib.
"""

from __future__ import annotations

from dataclasses import asdict, fields, replace
import json
import os
from typing import Dict, Optional, Tuple
import urllib.request

from .harness import BioHarnessConfig
from .meta_policy import ArchiveEntry


ALLOWED_ENUMS: Dict[str, set] = {
    "donor_centering": {"pooled_mean", "donor_matched", "donor_residualized"},
    "escape_filter": {"none", "top_distance", "em_posterior"},
    "graph_denoising": {"none", "corr_prune", "adaptive_shrink"},
    "feature_mode": {"prior_only", "prior_plus_grn_svd"},
    "arch_family": {"linear_prior", "residual_mlp", "graph_residual_mlp", "graph_epistatic_net"},
    "epistasis_mode": {"none", "hadamard", "low_rank_bilinear"},
    "loss_fn": {"all_gene_mse", "de_weighted_mse", "cosine_de_hybrid", "systema_residual_loss"},
    "self_train_mode": {"off", "accumulate_filtered_em"},
}


class LLMHarnessProposer:
    """Sandboxed LLM-driven Harness patch proposer (compatible with OpenAI/DeepSeek/Ollama APIs)."""

    def __init__(
        self,
        api_base: Optional[str] = None,
        api_key: Optional[str] = None,
        model: str = "deepseek-chat",
        timeout_sec: float = 25.0,
    ) -> None:
        self.api_base = (api_base or os.getenv("PERTURB_RSI_API_BASE", "https://api.deepseek.com/v1")).rstrip("/")
        self.api_key = api_key or os.getenv("PERTURB_RSI_API_KEY", "")
        self.model = model
        self.timeout_sec = timeout_sec

    def build_prompt(self, parent: ArchiveEntry) -> str:
        """Construct a structured diagnostic prompt for Harness self-modification."""
        return (
            "You are the Meta-Optimizer of Perturb-RSI for single-cell CRISPR perturbation prediction.\n"
            "Given the current BioHarnessConfig and its observable Val-Eval biological diagnostics,\n"
            "propose 1 to 2 targeted config field edits as a strict JSON object with keys 'patch' and 'rationale'.\n"
            "Never introduce data leakage (allow_global_leakage must remain false).\n\n"
            f"Current Harness (Val score={parent.val_score:.4f}):\n"
            f"{json.dumps(asdict(parent.config), indent=2)}\n\n"
            f"Observable Biological Failure Diagnostics (0=clean, 1=severe):\n"
            f"{json.dumps(parent.diagnostics, indent=2)}\n\n"
            f"Allowed categorical values:\n{json.dumps({k: sorted(v) for k, v in ALLOWED_ENUMS.items()})}\n"
        )

    @staticmethod
    def apply_validated_patch(base_cfg: BioHarnessConfig, patch: Dict[str, object]) -> Tuple[BioHarnessConfig, str]:
        """Validate and apply a sandboxed JSON patch onto BioHarnessConfig."""
        valid_fields = {f.name for f in fields(BioHarnessConfig)}
        cleaned: Dict[str, object] = {}
        for k, v in patch.items():
            if k not in valid_fields or k in ("allow_global_leakage", "mean_shrinkage_alpha"):
                continue
            if k in ALLOWED_ENUMS and v not in ALLOWED_ENUMS[k]:
                continue
            if k == "graph_hops" and v not in (0, 1, 2):
                continue
            if k == "ensemble_k" and v not in (1, 2, 3):
                continue
            if k == "self_train_rounds" and v not in (0, 1, 2, 3):
                continue
            if k == "hidden_dim":
                v = int(max(32, min(128, int(v))))  # type: ignore[arg-type]
            if k == "epi_dim":
                v = int(max(8, min(48, int(v))))  # type: ignore[arg-type]
            if k == "lr":
                v = float(max(1e-4, min(0.03, float(v))))  # type: ignore[arg-type]
            if k == "weight_decay":
                v = float(max(1e-5, min(0.05, float(v))))  # type: ignore[arg-type]
            if k == "epochs":
                v = int(max(60, min(240, int(v))))  # type: ignore[arg-type]
            cleaned[k] = v

        new_cfg = replace(base_cfg, **cleaned)
        desc = ", ".join(f"{k}->{v}" for k, v in cleaned.items()) or "noop"
        return new_cfg, desc

    def propose(self, parent: ArchiveEntry, dry_run: bool = False) -> Tuple[BioHarnessConfig, str, str]:
        """Query the configured LLM endpoint (or deterministic dry-run heuristic) for a Harness patch."""
        if dry_run or not self.api_key:
            # Deterministic diagnostic dry-run patch for offline verification
            worst_diag = max(parent.diagnostics.items(), key=lambda kv: kv[1])[0]
            fallback_patches = {
                "escape_attenuation": {"escape_filter": "em_posterior", "escape_threshold": 0.55},
                "donor_batch_drift": {"donor_centering": "donor_residualized"},
                "prior_graph_noise": {"graph_hops": 2, "graph_denoising": "adaptive_shrink"},
                "epistasis_underfit": {"arch_family": "graph_epistatic_net", "epistasis_mode": "low_rank_bilinear"},
                "systematic_collapse": {"loss_fn": "systema_residual_loss"},
                "residual_variance_gap": {"self_train_mode": "accumulate_filtered_em", "self_train_rounds": 1, "ensemble_k": 2},
            }
            patch = fallback_patches.get(worst_diag, {"loss_fn": "systema_residual_loss"})
            new_cfg, desc = self.apply_validated_patch(parent.config, patch)
            return new_cfg, "llm_dry_run_patch", f"[LLM-DryRun:{worst_diag}] {desc}"

        payload = {
            "model": self.model,
            "temperature": 0.3,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": "Return valid JSON only with keys 'patch' and 'rationale'."},
                {"role": "user", "content": self.build_prompt(parent)},
            ],
        }
        req = urllib.request.Request(
            f"{self.api_base}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        content = body["choices"][0]["message"]["content"]
        parsed = json.loads(content)
        patch = parsed.get("patch", {})
        rationale = str(parsed.get("rationale", ""))[:80]
        new_cfg, desc = self.apply_validated_patch(parent.config, patch)
        return new_cfg, "llm_api_patch", f"[LLM:{rationale}] {desc}"
