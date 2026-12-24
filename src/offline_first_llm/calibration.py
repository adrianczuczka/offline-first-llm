"""Pure-Python (< 1 ms) companion uncertainty calibrator for offline-first drafts.

Combines model-reported uncertainty, structural check signals, lexical freshness cues,
and optional token-entropy statistics using L2-regularized logistic regression fit via
deterministic Newton-Raphson (IRLS), with strictly out-of-fold stratified K-fold CV.
"""

from __future__ import annotations

import json
import math
import random
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from offline_first_llm.contracts import OfflineDraftResponse
from offline_first_llm.uncertainty import (
    UncertaintyStats,
    adaptive_ece,
    brier_score,
    expected_calibration_error,
    log_loss,
    roc_auc,
)

CALIBRATOR_SCHEMA_VERSION = "1.0"

FEATURE_NAMES: tuple[str, ...] = (
    "offline_uncertainty",
    "offline_uncertainty_logit",
    "has_pending_checks",
    "num_pending_checks_norm",
    "max_check_uncertainty",
    "has_premise_critical",
    "grounding_deferred",
    "grounding_mixed",
    "grounding_memory",
    "max_token_entropy",
    "prefix8_entropy",
    "has_entropy",
    "prompt_freshness_cue",
)

ENTROPY_FEATURE_NAMES: frozenset[str] = frozenset(
    {"max_token_entropy", "prefix8_entropy", "has_entropy"}
)

NO_ENTROPY_FEATURE_NAMES: tuple[str, ...] = tuple(
    name for name in FEATURE_NAMES if name not in ENTROPY_FEATURE_NAMES
)

_FRESHNESS_CUE_RE = re.compile(
    r"\b(?:today|tonight|now|right now|current|currently|latest|newest|live|"
    r"this week|this month|yesterday|tomorrow|forecast|weather|price|stock|"
    r"exchange rate|interest rate|status|outage|release|version|hours|open now|"
    r"schedule|departing|flight|train|score|standings)\b",
    re.IGNORECASE,
)


def _clip_prob(p: float, eps: float = 1e-3) -> float:
    return min(1.0 - eps, max(eps, float(p)))


def _sigmoid(z: float) -> float:
    if z >= 0.0:
        ez = math.exp(-min(z, 60.0))
        return 1.0 / (1.0 + ez)
    ez = math.exp(max(z, -60.0))
    return ez / (1.0 + ez)


def _logit(p: float) -> float:
    pc = _clip_prob(p, eps=1e-3)
    return math.log(pc / (1.0 - pc))


def extract_calibration_features(
    draft: OfflineDraftResponse,
    user_prompt: str = "",
    uncertainty: UncertaintyStats | None = None,
    max_entropy: float | None = None,
    prefix8_entropy: float | None = None,
) -> dict[str, float]:
    """Extract lightweight (< 0.1 ms) calibration features from a validated draft and prompt."""
    checks = draft.pending_checks
    has_checks = 1.0 if checks else 0.0
    num_checks_norm = min(len(checks), 3) / 3.0
    max_check_unc = max((float(c.model_uncertainty) for c in checks), default=0.0)
    has_premise_crit = (
        1.0 if any(c.invalidation_scope == "premise_critical" for c in checks) else 0.0
    )

    if uncertainty is not None:
        max_ent_val: float | None = float(uncertainty.max_entropy)
        p8_ent_val: float | None = float(uncertainty.prefix8_entropy)
    else:
        max_ent_val = float(max_entropy) if max_entropy is not None else None
        p8_ent_val = float(prefix8_entropy) if prefix8_entropy is not None else None

    has_ent = 1.0 if (max_ent_val is not None or p8_ent_val is not None) else 0.0
    freshness_cue = 1.0 if (user_prompt and _FRESHNESS_CUE_RE.search(user_prompt)) else 0.0

    return {
        "offline_uncertainty": float(draft.offline_uncertainty),
        "offline_uncertainty_logit": _logit(draft.offline_uncertainty),
        "has_pending_checks": has_checks,
        "num_pending_checks_norm": num_checks_norm,
        "max_check_uncertainty": max_check_unc,
        "has_premise_critical": has_premise_crit,
        "grounding_deferred": 1.0 if draft.answer_grounding == "deferred_to_checks" else 0.0,
        "grounding_mixed": 1.0 if draft.answer_grounding == "mixed_memory_and_checks" else 0.0,
        "grounding_memory": 1.0 if draft.answer_grounding == "unverified_memory" else 0.0,
        "max_token_entropy": max_ent_val if max_ent_val is not None else 0.0,
        "prefix8_entropy": p8_ent_val if p8_ent_val is not None else 0.0,
        "has_entropy": has_ent,
        "prompt_freshness_cue": freshness_cue,
    }


def _vectorize(
    feature_map: Mapping[str, float],
    feature_names: Sequence[str] = FEATURE_NAMES,
) -> list[float]:
    return [float(feature_map.get(name, 0.0)) for name in feature_names]


def _solve_linear_system(matrix: list[list[float]], rhs: list[float]) -> list[float]:
    """Solve Ax = b using Gaussian elimination with partial pivoting (pure Python)."""
    n = len(rhs)
    aug = [list(matrix[i]) + [rhs[i]] for i in range(n)]

    for col in range(n):
        pivot_row = max(range(col, n), key=lambda r: abs(aug[r][col]))
        if abs(aug[pivot_row][col]) < 1e-12:
            aug[pivot_row][col] = 1e-12
        if pivot_row != col:
            aug[col], aug[pivot_row] = aug[pivot_row], aug[col]

        pivot = aug[col][col]
        for j in range(col, n + 1):
            aug[col][j] /= pivot

        for r in range(n):
            if r == col:
                continue
            factor = aug[r][col]
            if factor == 0.0:
                continue
            for j in range(col, n + 1):
                aug[r][j] -= factor * aug[col][j]

    return [aug[i][n] for i in range(n)]


@dataclass(frozen=True)
class CalibrationDecision:
    raw_probability: float
    calibrated_probability: float
    action: str
    latency_ms: float


@dataclass(frozen=True)
class CalibratedUncertaintyScorer:
    """Portable < 1 ms L2-regularized logistic calibrator for turn-level p_needs_check."""

    feature_names: tuple[str, ...]
    means: tuple[float, ...]
    stds: tuple[float, ...]
    weights: tuple[float, ...]
    bias: float
    l2_reg: float = 1.0
    background_verify_threshold: float = 0.25
    defer_threshold: float = 0.65
    metadata: Mapping[str, Any] | None = None
    fallback_no_entropy: CalibratedUncertaintyScorer | None = None

    def predict_proba_from_features(self, feature_map: Mapping[str, float]) -> float:
        uses_entropy = any(name in ENTROPY_FEATURE_NAMES for name in self.feature_names)
        missing_entropy = uses_entropy and float(feature_map.get("has_entropy", 0.0)) < 0.5
        if missing_entropy and self.fallback_no_entropy is not None:
            return self.fallback_no_entropy.predict_proba_from_features(feature_map)

        z = self.bias
        for name, mean, std, weight in zip(
            self.feature_names, self.means, self.stds, self.weights
        ):
            if missing_entropy and name in ENTROPY_FEATURE_NAMES:
                # Neutralize missing entropy features instead of injecting out-of-distribution 0.0.
                continue
            val = float(feature_map.get(name, 0.0))
            z += weight * ((val - mean) / std)
        return _clip_prob(_sigmoid(z), eps=1e-4)

    def predict_proba(
        self,
        draft: OfflineDraftResponse,
        user_prompt: str = "",
        uncertainty: UncertaintyStats | None = None,
        max_entropy: float | None = None,
        prefix8_entropy: float | None = None,
    ) -> float:
        feats = extract_calibration_features(
            draft=draft,
            user_prompt=user_prompt,
            uncertainty=uncertainty,
            max_entropy=max_entropy,
            prefix8_entropy=prefix8_entropy,
        )
        return self.predict_proba_from_features(feats)

    def score_draft(
        self,
        draft: OfflineDraftResponse,
        user_prompt: str = "",
        uncertainty: UncertaintyStats | None = None,
        max_entropy: float | None = None,
        prefix8_entropy: float | None = None,
    ) -> CalibrationDecision:
        start = time.perf_counter()
        p_cal = self.predict_proba(
            draft=draft,
            user_prompt=user_prompt,
            uncertainty=uncertainty,
            max_entropy=max_entropy,
            prefix8_entropy=prefix8_entropy,
        )
        latency_ms = (time.perf_counter() - start) * 1000.0
        if p_cal >= self.defer_threshold:
            action = "defer_to_checks"
        elif p_cal >= self.background_verify_threshold:
            action = "background_verify"
        else:
            action = "accept_offline"
        return CalibrationDecision(
            raw_probability=float(draft.offline_uncertainty),
            calibrated_probability=p_cal,
            action=action,
            latency_ms=latency_ms,
        )

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "schema_version": CALIBRATOR_SCHEMA_VERSION,
            "feature_names": list(self.feature_names),
            "means": [round(m, 8) for m in self.means],
            "stds": [round(s, 8) for s in self.stds],
            "weights": [round(w, 8) for w in self.weights],
            "bias": round(self.bias, 8),
            "l2_reg": float(self.l2_reg),
            "background_verify_threshold": float(self.background_verify_threshold),
            "defer_threshold": float(self.defer_threshold),
            "metadata": dict(self.metadata) if self.metadata else {},
        }
        if self.fallback_no_entropy is not None:
            out["fallback_no_entropy"] = self.fallback_no_entropy.to_dict()
        return out

    def save_json(self, path: str | Path) -> Path:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")
        return out_path

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> CalibratedUncertaintyScorer:
        feature_names = tuple(str(x) for x in data["feature_names"])
        means = tuple(float(x) for x in data["means"])
        stds = tuple(float(x) if float(x) > 1e-8 else 1.0 for x in data["stds"])
        weights = tuple(float(x) for x in data["weights"])
        if not (len(feature_names) == len(means) == len(stds) == len(weights)):
            raise ValueError("Calibrator arrays must have identical lengths.")
        raw_fallback = data.get("fallback_no_entropy")
        fallback_model = (
            cls.from_dict(raw_fallback) if isinstance(raw_fallback, Mapping) else None
        )
        return cls(
            feature_names=feature_names,
            means=means,
            stds=stds,
            weights=weights,
            bias=float(data["bias"]),
            l2_reg=float(data.get("l2_reg", 1.0)),
            background_verify_threshold=float(data.get("background_verify_threshold", 0.25)),
            defer_threshold=float(data.get("defer_threshold", 0.65)),
            metadata=dict(data.get("metadata", {})),
            fallback_no_entropy=fallback_model,
        )

    @classmethod
    def from_json(cls, path: str | Path) -> CalibratedUncertaintyScorer:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(payload)


def fit_logistic_calibrator(
    feature_rows: Sequence[Mapping[str, float]],
    labels: Sequence[int],
    feature_names: Sequence[str] = FEATURE_NAMES,
    l2_reg: float = 1.0,
    max_iters: int = 35,
    tol: float = 1e-7,
    background_verify_threshold: float = 0.25,
    defer_threshold: float = 0.65,
    metadata: Mapping[str, Any] | None = None,
) -> CalibratedUncertaintyScorer:
    """Fit an L2-regularized logistic calibrator via exact Newton-Raphson (IRLS)."""
    n = len(feature_rows)
    if n == 0 or n != len(labels):
        raise ValueError("feature_rows and labels must be non-empty and of equal length.")

    names = tuple(feature_names)
    d = len(names)
    raw_x = [_vectorize(row, names) for row in feature_rows]
    y = [1.0 if int(lbl) > 0 else 0.0 for lbl in labels]

    # Z-score standardization with degenerate-feature guard:
    # Near-constant features (e.g., prefix8_entropy on deterministic Plan-First
    # JSON keys where sd ~ 1e-5) must not be amplified by 1/sd into spurious
    # weights that explode out-of-distribution on mobile GPU backends.
    min_feature_std = 1e-3
    means = [sum(raw_x[i][j] for i in range(n)) / n for j in range(d)]
    stds: list[float] = []
    degenerate_cols: list[bool] = []
    for j in range(d):
        var = sum((raw_x[i][j] - means[j]) ** 2 for i in range(n)) / n
        sd = math.sqrt(var)
        is_degenerate = sd < min_feature_std
        degenerate_cols.append(is_degenerate)
        stds.append(1.0 if is_degenerate else sd)

    x_std = [
        [
            0.0 if degenerate_cols[j] else (raw_x[i][j] - means[j]) / stds[j]
            for j in range(d)
        ]
        for i in range(n)
    ]

    # Parameter vector theta = [w_0, ..., w_{d-1}, bias]
    p_dim = d + 1
    pos_rate = _clip_prob(sum(y) / n, eps=1e-3)
    theta = [0.0] * d + [math.log(pos_rate / (1.0 - pos_rate))]

    for _ in range(max_iters):
        grad = [0.0] * p_dim
        hess = [[0.0] * p_dim for _ in range(p_dim)]

        for i in range(n):
            xi = x_std[i]
            z = theta[d] + sum(theta[j] * xi[j] for j in range(d))
            pi = _sigmoid(z)
            err = pi - y[i]
            w_ii = max(pi * (1.0 - pi), 1e-6)

            for j in range(d):
                grad[j] += err * xi[j]
            grad[d] += err

            for j in range(d):
                xj_w = xi[j] * w_ii
                for k in range(j, d):
                    hess[j][k] += xj_w * xi[k]
                hess[j][d] += xj_w
            hess[d][d] += w_ii

        # Average over N and apply L2 regularization to weights (not bias)
        inv_n = 1.0 / n
        for j in range(p_dim):
            grad[j] *= inv_n
            for k in range(j, p_dim):
                hess[j][k] *= inv_n
                hess[k][j] = hess[j][k]

        for j in range(d):
            grad[j] += l2_reg * theta[j]
            hess[j][j] += l2_reg + 1e-6
        hess[d][d] += 1e-6

        delta = _solve_linear_system(hess, grad)
        max_step = 0.0
        for j in range(p_dim):
            theta[j] -= delta[j]
            if abs(delta[j]) > max_step:
                max_step = abs(delta[j])
        if max_step < tol:
            break

    return CalibratedUncertaintyScorer(
        feature_names=names,
        means=tuple(means),
        stds=tuple(stds),
        weights=tuple(theta[:d]),
        bias=float(theta[d]),
        l2_reg=float(l2_reg),
        background_verify_threshold=float(background_verify_threshold),
        defer_threshold=float(defer_threshold),
        metadata=dict(metadata) if metadata else None,
    )


def _stratified_kfold_indices(labels: Sequence[int], k: int = 5, seed: int = 42) -> list[list[int]]:
    rng = random.Random(seed)
    pos = [i for i, y in enumerate(labels) if int(y) > 0]
    neg = [i for i, y in enumerate(labels) if int(y) <= 0]
    rng.shuffle(pos)
    rng.shuffle(neg)
    folds: list[list[int]] = [[] for _ in range(k)]
    for idx, i in enumerate(pos):
        folds[idx % k].append(i)
    for idx, i in enumerate(neg):
        folds[idx % k].append(i)
    return folds


def _calibration_summary(probs: Sequence[float], labels: Sequence[int]) -> dict[str, float | None]:
    return {
        "adaptive_ece": round(adaptive_ece(probs, labels, n_bins=10), 6),
        "uniform_ece": round(expected_calibration_error(probs, labels, n_bins=10), 6),
        "brier_score": round(brier_score(probs, labels), 6),
        "log_loss": round(log_loss(probs, labels), 6),
        "auroc": (
            round(roc_auc(probs, labels), 6)
            if len(set(int(y) for y in labels)) == 2
            else None
        ),
    }


FEATURE_SETS: dict[str, tuple[str, ...]] = {
    "platt_1f": ("offline_uncertainty_logit",),
    "compact_4f": (
        "offline_uncertainty_logit",
        "has_pending_checks",
        "max_token_entropy",
        "prompt_freshness_cue",
    ),
    "no_entropy_10f": NO_ENTROPY_FEATURE_NAMES,
    "full_13f": FEATURE_NAMES,
}

NO_ENTROPY_FEATURE_SETS: dict[str, tuple[str, ...]] = {
    "platt_1f": ("offline_uncertainty_logit",),
    "no_entropy_10f": NO_ENTROPY_FEATURE_NAMES,
}


def evaluate_calibrator_cv(
    feature_rows: Sequence[Mapping[str, float]],
    labels: Sequence[int],
    raw_probs: Sequence[float],
    k_folds: int = 5,
    l2_grid: Sequence[float] = (0.001, 0.01, 0.05, 0.2, 1.0, 3.0),
    feature_sets: Mapping[str, Sequence[str]] | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Run strictly out-of-fold stratified K-fold CV across feature sets and L2 penalties."""
    n = len(feature_rows)
    if n < 4:
        raise ValueError("Need at least 4 calibration examples for cross-validation.")
    eff_k = min(k_folds, n)
    folds = _stratified_kfold_indices(labels, k=eff_k, seed=seed)
    candidate_sets = feature_sets or FEATURE_SETS

    best_set_name = "platt_1f"
    best_feature_names: tuple[str, ...] = FEATURE_SETS["platt_1f"]
    best_l2 = float(l2_grid[0])
    best_oof: list[float] | None = None
    best_ll = float("inf")
    grid_results: list[dict[str, Any]] = []

    for set_name, f_names in candidate_sets.items():
        f_tuple = tuple(f_names)
        for l2 in l2_grid:
            oof_probs = [0.5] * n
            for fold_idx in range(eff_k):
                val_set = set(folds[fold_idx])
                train_x = [feature_rows[i] for i in range(n) if i not in val_set]
                train_y = [int(labels[i]) for i in range(n) if i not in val_set]
                if len(set(train_y)) < 2:
                    fallback = sum(train_y) / max(len(train_y), 1)
                    for i in val_set:
                        oof_probs[i] = _clip_prob(fallback, eps=1e-4)
                    continue
                model = fit_logistic_calibrator(
                    train_x,
                    train_y,
                    feature_names=f_tuple,
                    l2_reg=float(l2),
                )
                for i in val_set:
                    oof_probs[i] = model.predict_proba_from_features(feature_rows[i])

            metrics = _calibration_summary(oof_probs, labels)
            grid_results.append({"feature_set": set_name, "l2_reg": float(l2), **metrics})
            ll = float(metrics["log_loss"] or 999.0)
            if ll < best_ll:
                best_ll = ll
                best_set_name = set_name
                best_feature_names = f_tuple
                best_l2 = float(l2)
                best_oof = oof_probs

    assert best_oof is not None
    raw_summary = _calibration_summary(raw_probs, labels)
    cal_summary = _calibration_summary(best_oof, labels)

    # Also fit a dedicated no-entropy companion branch on the exact same folds so runtimes
    # without token logprobs (e.g. LiteRT-LM) never suffer entropy feature-shift collapse.
    fallback_model: CalibratedUncertaintyScorer | None = None
    no_ent_cal_summary: dict[str, float | None] | None = None
    if any(name in ENTROPY_FEATURE_NAMES for name in best_feature_names):
        best_ne_name = "platt_1f"
        best_ne_features: tuple[str, ...] = NO_ENTROPY_FEATURE_SETS["platt_1f"]
        best_ne_l2 = float(l2_grid[0])
        best_ne_oof: list[float] | None = None
        best_ne_ll = float("inf")
        for set_name, f_names in NO_ENTROPY_FEATURE_SETS.items():
            f_tuple = tuple(f_names)
            for l2 in l2_grid:
                oof_probs = [0.5] * n
                for fold_idx in range(eff_k):
                    val_set = set(folds[fold_idx])
                    train_x = [feature_rows[i] for i in range(n) if i not in val_set]
                    train_y = [int(labels[i]) for i in range(n) if i not in val_set]
                    if len(set(train_y)) < 2:
                        fallback = sum(train_y) / max(len(train_y), 1)
                        for i in val_set:
                            oof_probs[i] = _clip_prob(fallback, eps=1e-4)
                        continue
                    m_ne = fit_logistic_calibrator(
                        train_x,
                        train_y,
                        feature_names=f_tuple,
                        l2_reg=float(l2),
                    )
                    for i in val_set:
                        oof_probs[i] = m_ne.predict_proba_from_features(feature_rows[i])
                ne_metrics = _calibration_summary(oof_probs, labels)
                ll = float(ne_metrics["log_loss"] or 999.0)
                if ll < best_ne_ll:
                    best_ne_ll = ll
                    best_ne_name = set_name
                    best_ne_features = f_tuple
                    best_ne_l2 = float(l2)
                    best_ne_oof = oof_probs
        assert best_ne_oof is not None
        no_ent_cal_summary = _calibration_summary(best_ne_oof, labels)
        fallback_model = fit_logistic_calibrator(
            feature_rows,
            labels,
            feature_names=best_ne_features,
            l2_reg=best_ne_l2,
            metadata={
                "examples": n,
                "k_folds": eff_k,
                "feature_set": best_ne_name,
                "oof_calibrated_metrics": no_ent_cal_summary,
            },
        )

    # Fit final portable calibrator using the CV-selected feature set and L2 penalty
    final_model = fit_logistic_calibrator(
        feature_rows,
        labels,
        feature_names=best_feature_names,
        l2_reg=best_l2,
        metadata={
            "examples": n,
            "k_folds": eff_k,
            "feature_set": best_set_name,
            "raw_metrics": raw_summary,
            "oof_calibrated_metrics": cal_summary,
            **(
                {"no_entropy_oof_calibrated_metrics": no_ent_cal_summary}
                if no_ent_cal_summary is not None
                else {}
            ),
        },
    )
    if fallback_model is not None:
        final_model = CalibratedUncertaintyScorer(
            feature_names=final_model.feature_names,
            means=final_model.means,
            stds=final_model.stds,
            weights=final_model.weights,
            bias=final_model.bias,
            l2_reg=final_model.l2_reg,
            background_verify_threshold=final_model.background_verify_threshold,
            defer_threshold=final_model.defer_threshold,
            metadata=final_model.metadata,
            fallback_no_entropy=fallback_model,
        )
    t0 = time.perf_counter()
    for row in feature_rows:
        final_model.predict_proba_from_features(row)
    avg_latency_ms = ((time.perf_counter() - t0) * 1000.0) / n

    return {
        "best_feature_set": best_set_name,
        "best_l2_reg": best_l2,
        "examples": n,
        "k_folds": eff_k,
        "raw_metrics": raw_summary,
        "oof_calibrated_metrics": cal_summary,
        "avg_inference_latency_ms": round(avg_latency_ms, 6),
        "grid_results": grid_results,
        "calibrator": final_model,
    }
