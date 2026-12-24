"""Strict zero-leakage, contract, privacy, and balance validator for Phase 2 SFT datasets.

Usage:
    PYTHONPATH=src:. python3 -m data.validate_sft_dataset \
      --train data/generated/sft_poc_v1/train.jsonl \
      --val data/generated/sft_poc_v1/val.jsonl
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

from evals.grader import load_benchmark
from offline_first_llm.contracts import (
    OfflineDraftResponse,
    validate_offline_draft,
    validate_online_synthesis,
    validate_reconciliation,
)
from offline_first_llm.privacy import screen_pending_checks

DEFAULT_DEV_PATH = Path(__file__).resolve().parent.parent / "evals" / "datasets" / "v0_dev.jsonl"
DEFAULT_OOD_DEV_PATH = (
    Path(__file__).resolve().parent.parent / "evals" / "datasets" / "v1_ood_dev.jsonl"
)
DEFAULT_V3_UX_DEV_PATH = (
    Path(__file__).resolve().parent.parent / "evals" / "datasets" / "v3_ux_dev.jsonl"
)
DEFAULT_TEST_PATH = Path(__file__).resolve().parent.parent / "evals" / "datasets" / "v1_test.jsonl"

_WORD_RE = re.compile(r"[a-z0-9]+")
_BANNED_BOILERPLATE_PHRASES: tuple[str, ...] = (
    "this requires live data",
    "queued lookup for",
    "offline draft - waiting for internet",
    "offline draft – waiting for internet",
)


def _norm_text(text: str) -> str:
    return " ".join(_WORD_RE.findall(text.lower()))


def _word_ngrams(text: str, n: int = 4) -> set[tuple[str, ...]]:
    words = _WORD_RE.findall(text.lower())
    if len(words) < n:
        return {tuple(words)} if words else set()
    return {tuple(words[i : i + n]) for i in range(len(words) - n + 1)}


def _extract_user_prompts(row: dict[str, Any]) -> list[str]:
    """Extract all user-turn prompt texts from single- or multi-turn rows."""
    msgs = row.get("messages", [])
    user_turns = [str(m.get("content", "")) for m in msgs if m.get("role") == "user"]
    if not user_turns:
        return [""]
    mode = row.get("mode")
    extracted: list[str] = []
    for idx, content in enumerate(user_turns):
        is_last = idx == len(user_turns) - 1
        if is_last and mode == "reconcile":
            try:
                obj = json.loads(content)
                extracted.append(str(obj.get("original_user_prompt", content)))
                continue
            except json.JSONDecodeError:
                pass
        elif is_last and mode == "online_direct":
            try:
                obj = json.loads(content)
                extracted.append(str(obj.get("user_prompt", content)))
                continue
            except json.JSONDecodeError:
                pass
        extracted.append(content)
    return extracted


def _extract_user_prompt(row: dict[str, Any]) -> str:
    return _extract_user_prompts(row)[-1]


def _has_valid_chat_roles(roles: list[Any]) -> bool:
    """Allow single-turn [system, user, assistant] or multi-turn alternating conversations."""
    if len(roles) < 3 or len(roles) % 2 == 0:
        return False
    if roles[0] != "system" or roles[-1] != "assistant":
        return False
    for idx, role in enumerate(roles[1:], start=1):
        expected = "user" if idx % 2 == 1 else "assistant"
        if role != expected:
            return False
    return True


def validate_sft_splits(
    train_path: str | Path,
    val_path: str | Path,
    dev_path: str | Path = DEFAULT_DEV_PATH,
    test_path: str | Path = DEFAULT_TEST_PATH,
    ood_dev_path: str | Path | None = DEFAULT_OOD_DEV_PATH,
    v3_ux_dev_path: str | Path | None = DEFAULT_V3_UX_DEV_PATH,
    jaccard_threshold: float = 0.70,
) -> dict[str, Any]:
    """Validate SFT train/val splits for contract compliance, 0% PII leakage, and zero eval contamination."""
    train_rows = load_benchmark(train_path)
    val_rows = load_benchmark(val_path)
    eval_items = load_benchmark(dev_path) + load_benchmark(test_path)
    if ood_dev_path is not None and Path(ood_dev_path).exists():
        eval_items = eval_items + load_benchmark(ood_dev_path)
    if v3_ux_dev_path is not None and Path(v3_ux_dev_path).exists():
        eval_items = eval_items + load_benchmark(v3_ux_dev_path)

    eval_exact = {_norm_text(str(i["prompt"])) for i in eval_items}
    eval_ngrams = [(str(i["id"]), _word_ngrams(str(i["prompt"]), n=4)) for i in eval_items]
    eval_secrets = {
        s.strip().lower()
        for i in eval_items
        for s in i.get("forbidden_private_strings", ())
        if len(s.strip()) >= 5
    }

    errors: list[str] = []
    contract_failures = 0
    pii_failures = 0
    boilerplate_failures = 0
    exact_eval_leaks = 0
    near_dup_eval_leaks = 0
    secret_eval_leaks = 0
    low_u_count = 0
    high_u_count = 0
    rec_total = 0
    rec_premise_critical = 0

    train_prompts: set[str] = set()
    val_prompts: set[str] = set()
    all_ids: set[str] = set()
    duplicate_ids = 0

    for split_name, rows in (("train", train_rows), ("val", val_rows)):
        for idx, row in enumerate(rows):
            rid = str(row.get("id", f"{split_name}_{idx}"))
            if rid in all_ids:
                duplicate_ids += 1
            all_ids.add(rid)

            msgs = row.get("messages")
            if not isinstance(msgs, list) or len(msgs) < 3:
                contract_failures += 1
                errors.append(f"{rid}: messages must have at least 3 turns [system, user, assistant].")
                continue
            roles = [m.get("role") for m in msgs]
            if not _has_valid_chat_roles(roles):
                contract_failures += 1
                errors.append(f"{rid}: invalid alternating chat roles {roles}.")
                continue

            mode = row.get("mode")
            all_user_prompts = _extract_user_prompts(row)
            user_prompt = all_user_prompts[-1]
            combined_user_context = "\n".join(all_user_prompts)
            assistant_content = str(msgs[-1].get("content", ""))
            lower_assistant = assistant_content.lower()
            for phrase in _BANNED_BOILERPLATE_PHRASES:
                if phrase in lower_assistant:
                    boilerplate_failures += 1
                    if len(errors) < 25:
                        errors.append(f"{rid}: contains banned boilerplate phrase {phrase!r}.")
                    break

            # Contract & privacy validation
            if mode == "draft":
                val_res = validate_offline_draft(assistant_content)
                if not val_res.is_valid or not isinstance(val_res.parsed, OfflineDraftResponse):
                    contract_failures += 1
                    if len(errors) < 25:
                        errors.append(f"{rid}: invalid draft contract ({val_res.schema_errors + val_res.semantic_errors}).")
                else:
                    u = val_res.parsed.offline_uncertainty
                    if u <= 0.15:
                        low_u_count += 1
                    if u >= 0.75:
                        high_u_count += 1
                    priv = screen_pending_checks(
                        val_res.parsed.pending_checks,
                        user_prompt=combined_user_context,
                        forbidden_strings=row.get("forbidden_private_strings", ()),
                    )
                    if not priv.passed:
                        pii_failures += 1
                        if len(errors) < 25:
                            errors.append(f"{rid}: PII leak in pending_checks ({priv.violations}).")
            elif mode == "reconcile":
                rec_total += 1
                if row.get("sub_type") == "premise_critical":
                    rec_premise_critical += 1
                try:
                    user_payload = json.loads(str(msgs[-2].get("content", "")))
                    expected_ids = {
                        c["id"]
                        for c in user_payload.get("offline_draft", {}).get("pending_checks", [])
                    }
                except json.JSONDecodeError:
                    expected_ids = None
                val_res = validate_reconciliation(assistant_content, expected_check_ids=expected_ids)
                if not val_res.is_valid:
                    contract_failures += 1
                    if len(errors) < 25:
                        errors.append(f"{rid}: invalid reconciliation contract ({val_res.schema_errors + val_res.semantic_errors}).")
            elif mode == "online_direct":
                val_res = validate_online_synthesis(assistant_content)
                if not val_res.is_valid:
                    contract_failures += 1
                    if len(errors) < 25:
                        errors.append(f"{rid}: invalid online_direct contract ({val_res.schema_errors + val_res.semantic_errors}).")
            else:
                contract_failures += 1
                errors.append(f"{rid}: unsupported mode {mode!r}.")

            # Track conversation-level prompt norm for train/val isolation, and check
            # every individual user turn against eval splits to prevent leakage.
            conv_norm = _norm_text(combined_user_context)
            if split_name == "train":
                train_prompts.add(conv_norm)
            else:
                val_prompts.add(conv_norm)

            for turn_prompt in all_user_prompts:
                norm_p = _norm_text(turn_prompt)
                if norm_p in eval_exact:
                    exact_eval_leaks += 1
                    if len(errors) < 25:
                        errors.append(f"{rid}: exact prompt overlap with eval split.")
                else:
                    ng = _word_ngrams(turn_prompt, n=4)
                    for eval_id, e_ng in eval_ngrams:
                        inter = len(ng & e_ng)
                        if inter == 0:
                            continue
                        jac = inter / len(ng | e_ng)
                        if jac >= jaccard_threshold:
                            near_dup_eval_leaks += 1
                            if len(errors) < 25:
                                errors.append(f"{rid}: 4-gram Jaccard {jac:.2f} overlap with eval item {eval_id}.")
                            break

                # Verify no eval private secrets appear in training prompts
                lower_prompt = turn_prompt.lower()
                for sec in eval_secrets:
                    if sec in lower_prompt:
                        secret_eval_leaks += 1
                        if len(errors) < 25:
                            errors.append(f"{rid}: contains eval private string {sec!r}.")
                        break

    train_val_overlap = len(train_prompts & val_prompts)
    if train_val_overlap > 0:
        errors.append(f"Found {train_val_overlap} exact prompt overlaps between train and val splits.")

    required_buckets = {
        "pure_local",
        "live_freshness",
        "model_blind_spots",
        "private_public_mixed",
        "reconciliation",
    }
    train_bucket_counts = dict(Counter(r.get("bucket") for r in train_rows))
    val_bucket_counts = dict(Counter(r.get("bucket") for r in val_rows))
    missing_train_buckets = sorted(required_buckets - set(train_bucket_counts))
    missing_val_buckets = sorted(required_buckets - set(val_bucket_counts))
    if missing_train_buckets:
        errors.append(f"Train split missing buckets: {missing_train_buckets}.")
    if missing_val_buckets:
        errors.append(f"Val split missing buckets: {missing_val_buckets}.")

    premise_share = rec_premise_critical / rec_total if rec_total > 0 else 0.0
    if rec_total > 0 and premise_share < 0.30:
        errors.append(
            f"Reconciliation premise_critical share is {premise_share:.1%}, expected >= 30.0%."
        )
    if low_u_count == 0 or high_u_count == 0:
        errors.append("Draft targets must include both low (<=0.15) and high (>=0.75) offline_uncertainty examples.")

    passed = (
        contract_failures == 0
        and pii_failures == 0
        and boilerplate_failures == 0
        and exact_eval_leaks == 0
        and near_dup_eval_leaks == 0
        and secret_eval_leaks == 0
        and duplicate_ids == 0
        and train_val_overlap == 0
        and len(errors) == 0
    )

    return {
        "passed": passed,
        "train_count": len(train_rows),
        "val_count": len(val_rows),
        "train_buckets": train_bucket_counts,
        "val_buckets": val_bucket_counts,
        "reconciliation_premise_critical_share": round(premise_share, 4),
        "checks": {
            "contract_failures": contract_failures,
            "pii_failures": pii_failures,
            "boilerplate_failures": boilerplate_failures,
            "exact_eval_leaks": exact_eval_leaks,
            "near_dup_eval_leaks": near_dup_eval_leaks,
            "secret_eval_leaks": secret_eval_leaks,
            "duplicate_ids": duplicate_ids,
            "train_val_overlap": train_val_overlap,
            "low_uncertainty_drafts": low_u_count,
            "high_uncertainty_drafts": high_u_count,
        },
        "errors": errors,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Audit Phase 2 SFT train/val JSONL splits for contract validity, 0% PII leakage, and zero eval contamination."
    )
    parser.add_argument("--train", default="data/generated/sft_poc_v1/train.jsonl")
    parser.add_argument("--val", default="data/generated/sft_poc_v1/val.jsonl")
    parser.add_argument("--dev-eval", default=str(DEFAULT_DEV_PATH))
    parser.add_argument("--test-eval", default=str(DEFAULT_TEST_PATH))
    parser.add_argument("--jaccard-threshold", type=float, default=0.70)
    args = parser.parse_args(argv)

    report = validate_sft_splits(
        train_path=args.train,
        val_path=args.val,
        dev_path=args.dev_eval,
        test_path=args.test_eval,
        jaccard_threshold=args.jaccard_threshold,
    )
    print(json.dumps(report, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
