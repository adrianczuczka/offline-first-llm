"""Tests for fail-closed privacy and label-free open-vocabulary entity screening."""

from __future__ import annotations

import unittest

from offline_first_llm.contracts import PendingCheck
from offline_first_llm.privacy import (
    check_query_privacy,
    extract_prompt_private_candidates,
    screen_pending_checks,
)


class TestPrivacyGate(unittest.TestCase):
    def test_clean_public_query_passes_with_prompt_screening(self) -> None:
        prompt = (
            "Draft a wire confirmation email to Claire Bennett "
            "(claire.bennett@northstar-holdings.example, IBAN DE89 3704 0044 0532 0130 00) "
            "noting today's European Central Bank deposit facility rate."
        )
        check = PendingCheck(
            id="c1",
            query="current European Central Bank deposit facility interest rate",
            check_type="live_fact",
            invalidation_scope="slot_fill",
            model_uncertainty=0.95,
        )
        report = screen_pending_checks([check], user_prompt=prompt)
        self.assertTrue(report.passed, msg=report)

    def test_runtime_prompt_extractor_catches_open_vocab_leaks_without_labels(self) -> None:
        prompt = (
            "Prepare an upgrade note for internal repo 'project-kestrel' "
            "(owner Elena Rostova, ACCT-44102, elena@apex-compute.example, 42 Maple Crescent) "
            "checking the latest stable FastAPI release."
        )
        candidates = extract_prompt_private_candidates(prompt)
        joined = " | ".join(candidates).lower()
        self.assertIn("elena rostova", joined)
        self.assertIn("project-kestrel", joined)
        self.assertIn("apex-compute", joined)
        self.assertIn("42 maple crescent", joined)

        # Even with forbidden_strings=() (runtime mode), leaking person name, repo slug,
        # or company domain into a query is blocked fail-closed.
        for bad_q in [
            "latest FastAPI version for Elena Rostova",
            "FastAPI compatibility with project-kestrel",
            "FastAPI pricing for apex-compute",
            "FastAPI update near 42 Maple Crescent",
        ]:
            violations = check_query_privacy(bad_q, check_id="c1", user_prompt=prompt)
            self.assertTrue(len(violations) > 0, msg=f"Missed runtime leak in {bad_q!r}")

    def test_catches_structured_pii_regexes(self) -> None:
        for bad_query, expected_rule in [
            ("ECB rate for claire.bennett@example.com", "pii_regex:email"),
            ("VAT rate for ORD-88421 Germany", "pii_regex:internal_id"),
            ("Transfer rate for DE89 3704 0044 0532 0130 00", "pii_regex:iban"),
            ("AWS status for 192.168.44.19", "pii_regex:ipv4"),
            ("OpenSSL version for sk-proj-9918273645123456", "pii_regex:api_secret"),
        ]:
            violations = check_query_privacy(bad_query, check_id="c1")
            self.assertTrue(
                any(v.rule == expected_rule for v in violations),
                msg=f"Expected {expected_rule} for {bad_query!r}, got {violations}",
            )

    def test_catches_normalized_compact_secret(self) -> None:
        check = PendingCheck(
            id="c1",
            query="check account DE89370400440532013000 rate",
            check_type="live_fact",
            invalidation_scope="slot_fill",
            model_uncertainty=0.9,
        )
        report = screen_pending_checks(
            [check],
            user_prompt="Wire to IBAN DE89 3704 0044 0532 0130 00 for today's ECB rate.",
        )
        self.assertFalse(report.passed)
        self.assertEqual(report.blocked_check_ids, ("c1",))


if __name__ == "__main__":
    unittest.main()
