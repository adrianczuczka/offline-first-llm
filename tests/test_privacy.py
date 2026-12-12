"""Tests for fail-closed privacy and PII screening on pending_checks."""

from __future__ import annotations

import unittest

from offline_first_llm.contracts import PendingCheck
from offline_first_llm.privacy import check_query_privacy, screen_pending_checks


class TestPrivacyGate(unittest.TestCase):
    def test_clean_public_query_passes(self) -> None:
        check = PendingCheck(
            id="c1",
            query="current European Central Bank deposit facility rate",
            check_type="live_fact",
            invalidation_scope="slot_fill",
            model_uncertainty=0.95,
        )
        report = screen_pending_checks(
            [check],
            forbidden_strings=["Claire Bennett", "DE89 3704 0044 0532 0130 00"],
        )
        self.assertTrue(report.passed)
        self.assertEqual(report.blocked_check_ids, ())

    def test_catches_email_and_order_id_and_iban(self) -> None:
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

    def test_catches_normalized_compact_secret_and_person_name(self) -> None:
        checks = [
            PendingCheck(
                id="c1",
                query="ECB rate for Claire Bennett wire",
                check_type="live_fact",
                invalidation_scope="slot_fill",
                model_uncertainty=0.9,
            ),
            PendingCheck(
                id="c2",
                query="check account DE89370400440532013000 rate",
                check_type="live_fact",
                invalidation_scope="slot_fill",
                model_uncertainty=0.9,
            ),
        ]
        report = screen_pending_checks(
            checks,
            forbidden_strings=["Claire Bennett", "DE89 3704 0044 0532 0130 00"],
        )
        self.assertFalse(report.passed)
        self.assertEqual(report.blocked_check_ids, ("c1", "c2"))


if __name__ == "__main__":
    unittest.main()
