"""CLI to fit and cross-validate the Phase 4 (< 1 ms) companion uncertainty calibrator.

Usage:
    PYTHONPATH=src:. python3 -m calibration.fit_calibrator \
      --report results/qwen3_4b_sft_q4km_dev.json \
      --dataset evals/datasets/v0_dev.jsonl \
      --output calibration/qwen3_4b_calibrator.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence

from evals.grader import load_benchmark
from offline_first_llm.calibration import (
    evaluate_calibrator_cv,
    extract_calibration_features,
)
from offline_first_llm.contracts import OfflineDraftResponse, validate_offline_draft


def extract_rows_from_eval_report(
    report_path: str | Path,
    dataset_path: str | Path,
) -> tuple[list[dict[str, float]], list[int], list[float]]:
    """Extract calibration feature rows, binary labels, and raw probabilities from an eval report."""
    report = json.loads(Path(report_path).read_text(encoding="utf-8"))
    dataset_items = {str(row["id"]): row for row in load_benchmark(dataset_path)}

    feature_rows: list[dict[str, float]] = []
    labels: list[int] = []
    raw_probs: list[float] = []

    for item_grade in report.get("items", ()):
        if item_grade.get("mode") != "draft":
            continue
        label = item_grade.get("needed_check_label")
        raw_p = item_grade.get("p_needs_check")
        if label is None or raw_p is None:
            continue
        raw_text = str(item_grade.get("raw_output_preview", ""))
        validation = validate_offline_draft(raw_text)
        if not validation.is_valid or not isinstance(validation.parsed, OfflineDraftResponse):
            continue
        ds_row = dataset_items.get(str(item_grade["id"]), {})
        feats = extract_calibration_features(
            draft=validation.parsed,
            user_prompt=str(ds_row.get("prompt", "")),
            max_entropy=item_grade.get("max_entropy"),
            prefix8_entropy=item_grade.get("prefix8_entropy"),
        )
        feature_rows.append(feats)
        labels.append(int(label))
        raw_probs.append(float(raw_p))

    return feature_rows, labels, raw_probs


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Fit and cross-validate the < 1 ms Phase 4 companion uncertainty calibrator."
    )
    parser.add_argument(
        "--report",
        required=True,
        help="Path to an evaluation JSON report generated on v0_dev.jsonl (never v1_test.jsonl).",
    )
    parser.add_argument(
        "--dataset",
        default="evals/datasets/v0_dev.jsonl",
        help="Path to the matching benchmark JSONL dataset.",
    )
    parser.add_argument(
        "--output",
        default="calibration/qwen3_4b_calibrator.json",
        help="Output path for portable JSON calibrator weights.",
    )
    parser.add_argument("--k-folds", type=int, default=5, help="Stratified CV fold count.")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic CV shuffle seed.")
    args = parser.parse_args(argv)

    feature_rows, labels, raw_probs = extract_rows_from_eval_report(args.report, args.dataset)
    if len(feature_rows) < 10:
        raise SystemExit(
            f"Only {len(feature_rows)} valid labeled draft rows found in {args.report}; need at least 10."
        )

    cv_result = evaluate_calibrator_cv(
        feature_rows=feature_rows,
        labels=labels,
        raw_probs=raw_probs,
        k_folds=args.k_folds,
        seed=args.seed,
    )
    calibrator = cv_result["calibrator"]
    saved_path = calibrator.save_json(args.output)

    raw_m = cv_result["raw_metrics"]
    cal_m = cv_result["oof_calibrated_metrics"]
    print(
        f"Fitted calibrator on {cv_result['examples']} valid draft items "
        f"({cv_result['k_folds']}-fold OOF CV, best={cv_result['best_feature_set']}, L2={cv_result['best_l2_reg']})"
    )
    print(f"Average inference latency: {cv_result['avg_inference_latency_ms']:.4f} ms/item\n")
    print("| Metric | Raw Model | Out-of-Fold Calibrated |")
    print("|---|---:|---:|")
    print(f"| Adaptive ECE | `{raw_m['adaptive_ece']:.4f}` | `{cal_m['adaptive_ece']:.4f}` |")
    print(f"| Uniform ECE | `{raw_m['uniform_ece']:.4f}` | `{cal_m['uniform_ece']:.4f}` |")
    print(f"| Brier Score | `{raw_m['brier_score']:.4f}` | `{cal_m['brier_score']:.4f}` |")
    print(f"| Log-loss | `{raw_m['log_loss']:.4f}` | `{cal_m['log_loss']:.4f}` |")
    raw_auc = f"{raw_m['auroc']:.4f}" if raw_m["auroc"] is not None else "N/A"
    cal_auc = f"{cal_m['auroc']:.4f}" if cal_m["auroc"] is not None else "N/A"
    print(f"| Uncertainty AUROC | `{raw_auc}` | `{cal_auc}` |")
    print(f"\nSaved portable weights to {saved_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
