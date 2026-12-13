"""Uncertainty, token entropy, proper scoring (Brier/log-loss), adaptive ECE, ROC-AUC, and bootstrap CIs."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Mapping, Sequence


@dataclass(frozen=True)
class UncertaintyStats:
    token_count: int
    mean_nll: float
    prefix8_nll: float
    mean_entropy: float
    prefix8_entropy: float
    max_entropy: float
    p90_entropy: float


@dataclass(frozen=True)
class BootstrapCI:
    mean: float
    low: float
    high: float
    n: int


def token_entropy(top_logprobs: Mapping[str, float]) -> float:
    """Compute Shannon entropy (in nats) over normalized top-k token log-probabilities."""
    if not top_logprobs:
        return 0.0
    max_lp = max(top_logprobs.values())
    weights = [math.exp(lp - max_lp) for lp in top_logprobs.values() if math.isfinite(lp)]
    total = sum(weights)
    if total <= 0.0:
        return 0.0
    entropy = 0.0
    for w in weights:
        p = w / total
        if p > 0.0:
            entropy -= p * math.log(p)
    return max(0.0, entropy)


def _quantile(sorted_vals: Sequence[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    pos = q * (len(sorted_vals) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return sorted_vals[lo]
    frac = pos - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def sequence_uncertainty_stats(
    token_records: Sequence[Mapping[str, object]],
) -> UncertaintyStats | None:
    """Compute NLL and entropy summary stats from OpenAI-style logprobs content records."""
    nlls: list[float] = []
    entropies: list[float] = []

    for rec in token_records:
        lp = rec.get("logprob")
        if not isinstance(lp, (int, float)) or isinstance(lp, bool) or not math.isfinite(lp):
            continue
        nlls.append(max(0.0, -float(lp)))

        raw_top = rec.get("top_logprobs")
        if isinstance(raw_top, Mapping):
            top_map = {
                str(k): float(v)
                for k, v in raw_top.items()
                if isinstance(v, (int, float)) and not isinstance(v, bool)
            }
            entropies.append(token_entropy(top_map))
        elif isinstance(raw_top, list):
            top_map = {}
            for entry in raw_top:
                if isinstance(entry, Mapping):
                    tok = entry.get("token")
                    tlp = entry.get("logprob")
                    if (
                        isinstance(tok, str)
                        and isinstance(tlp, (int, float))
                        and not isinstance(tlp, bool)
                    ):
                        top_map[tok] = float(tlp)
            entropies.append(token_entropy(top_map))
        else:
            entropies.append(0.0)

    if not nlls:
        return None

    prefix_nlls = nlls[:8]
    prefix_ents = entropies[:8]
    sorted_ents = sorted(entropies)

    return UncertaintyStats(
        token_count=len(nlls),
        mean_nll=sum(nlls) / len(nlls),
        prefix8_nll=sum(prefix_nlls) / len(prefix_nlls),
        mean_entropy=sum(entropies) / len(entropies),
        prefix8_entropy=sum(prefix_ents) / len(prefix_ents),
        max_entropy=sorted_ents[-1],
        p90_entropy=_quantile(sorted_ents, 0.90),
    )


def brier_score(probs: Sequence[float], labels: Sequence[int]) -> float:
    """Compute mean squared error between predicted probabilities and binary labels."""
    if len(probs) != len(labels):
        raise ValueError("probs and labels must have the same length.")
    if not probs:
        return 0.0
    return sum((float(p) - float(y)) ** 2 for p, y in zip(probs, labels)) / len(probs)


def log_loss(probs: Sequence[float], labels: Sequence[int], eps: float = 1e-7) -> float:
    """Compute binary cross-entropy (strictly proper scoring rule)."""
    if len(probs) != len(labels):
        raise ValueError("probs and labels must have the same length.")
    if not probs:
        return 0.0
    total = 0.0
    for p_raw, y in zip(probs, labels):
        p = min(max(float(p_raw), eps), 1.0 - eps)
        total += -(math.log(p) if y == 1 else math.log(1.0 - p))
    return total / len(probs)


def expected_calibration_error(
    probs: Sequence[float],
    labels: Sequence[int],
    n_bins: int = 10,
) -> float:
    """Compute uniform-width Expected Calibration Error (ECE)."""
    if len(probs) != len(labels):
        raise ValueError("probs and labels must have the same length.")
    n = len(probs)
    if n == 0:
        return 0.0

    ece = 0.0
    for b in range(n_bins):
        lo = b / n_bins
        hi = (b + 1) / n_bins
        indices = [
            i
            for i, p in enumerate(probs)
            if (lo <= p <= hi if b == n_bins - 1 else lo <= p < hi)
        ]
        if not indices:
            continue
        avg_conf = sum(probs[i] for i in indices) / len(indices)
        avg_acc = sum(labels[i] for i in indices) / len(indices)
        ece += (len(indices) / n) * abs(avg_conf - avg_acc)
    return ece


def adaptive_ece(
    probs: Sequence[float],
    labels: Sequence[int],
    n_bins: int = 10,
) -> float:
    """Compute equal-mass (adaptive quantile) Expected Calibration Error."""
    if len(probs) != len(labels):
        raise ValueError("probs and labels must have the same length.")
    n = len(probs)
    if n == 0:
        return 0.0

    pairs = sorted(zip((float(p) for p in probs), (int(y) for y in labels)), key=lambda t: t[0])
    actual_bins = min(max(1, n_bins), n)
    ece = 0.0
    for b in range(actual_bins):
        start = (b * n) // actual_bins
        end = ((b + 1) * n) // actual_bins
        chunk = pairs[start:end]
        if not chunk:
            continue
        avg_conf = sum(p for p, _ in chunk) / len(chunk)
        avg_acc = sum(y for _, y in chunk) / len(chunk)
        ece += (len(chunk) / n) * abs(avg_conf - avg_acc)
    return ece


def roc_auc(scores: Sequence[float], labels: Sequence[int]) -> float | None:
    """Compute exact tie-aware ROC-AUC using average ranks (Mann-Whitney U)."""
    if len(scores) != len(labels):
        raise ValueError("scores and labels must have the same length.")
    n_pos = sum(1 for y in labels if y == 1)
    n_neg = sum(1 for y in labels if y == 0)
    if n_pos == 0 or n_neg == 0:
        return None

    indexed = sorted(enumerate(scores), key=lambda x: x[1])
    ranks = [0.0] * len(scores)
    i = 0
    while i < len(indexed):
        j = i
        while j + 1 < len(indexed) and indexed[j + 1][1] == indexed[i][1]:
            j += 1
        avg_rank = (i + j + 2) / 2.0
        for k in range(i, j + 1):
            ranks[indexed[k][0]] = avg_rank
        i = j + 1

    sum_pos_ranks = sum(r for r, y in zip(ranks, labels) if y == 1)
    return (sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def bootstrap_ci(
    values: Sequence[float],
    n_resamples: int = 1000,
    alpha: float = 0.05,
    seed: int = 42,
) -> BootstrapCI:
    """Compute a deterministic percentile bootstrap confidence interval for the sample mean."""
    n = len(values)
    if n == 0:
        return BootstrapCI(mean=0.0, low=0.0, high=0.0, n=0)

    vals = [float(v) for v in values]
    mean = sum(vals) / n
    if n == 1:
        return BootstrapCI(mean=mean, low=mean, high=mean, n=1)

    rng = random.Random(seed)
    means: list[float] = []
    for _ in range(n_resamples):
        sample_sum = sum(vals[rng.randrange(n)] for _ in range(n))
        means.append(sample_sum / n)
    means.sort()
    low = _quantile(means, alpha / 2.0)
    high = _quantile(means, 1.0 - alpha / 2.0)
    return BootstrapCI(mean=mean, low=low, high=high, n=n)
