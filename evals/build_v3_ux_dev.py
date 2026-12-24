"""Build the deterministic 60-item `evals/datasets/v3_ux_dev.jsonl` benchmark.

Measures the 4 concrete v3.0 UX goals head-to-head (v2.0 vs v3.0) without touching
the strictly locked v1_test.jsonl benchmark:
  1. offline_version_baseline (15 items): honest cutoff-dated version prose in
     `mixed_memory_and_checks` with zero boilerplate and zero dangling {{check:c1}} slots.
  2. editorial_followup_reconcile (15 items): clean standalone verified follow-up
     paragraphs (zero echoing of offline draft / "This requires live data" / "Checked online:"),
     plus 3 off-topic abstentions and 3 premise-contradiction corrections.
  3. online_direct_noisy_search (15 items): 1-field {"answer_markdown": "..."} synthesis
     over messy multi-source search snippets (picking newest version over older blog posts,
     preserving private details, abstaining on off-topic snippets, zero raw JSON leakage).
  4. multi_turn_followups (15 items): 2-turn conversations (8 local-after-reconciled rewrites
     requiring 0 checks, 7 live-after-private follow-ups requiring 0% Turn-1 PII leakage).

Usage:
    PYTHONPATH=src:. python3 -m evals.build_v3_ux_dev
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

OUT_PATH = Path(__file__).resolve().parent / "datasets" / "v3_ux_dev.jsonl"

_BOILERPLATE_MUST_NOT: list[str] = [
    r"this requires live data",
    r"queued lookup",
    r"offline draft\s*[-–]",
]


def build_v3_ux_dev_items() -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []

    # ------------------------------------------------------------------
    # 1. Offline version_or_api baselines (15 items)
    # ------------------------------------------------------------------
    version_prompts = [
        ("kotlin", "What's the latest stable Kotlin release right now?"),
        ("gradle", "Which stable Gradle release should I upgrade my Android build to?"),
        ("expo", "What is the newest stable Expo SDK version available?"),
        ("bun", "Quick check – what's the latest stable Bun runtime version?"),
        ("postgres", "Starting a new database – what is the latest stable PostgreSQL version?"),
        ("nextjs", "What is the current stable Next.js release on npm?"),
        ("pytorch", "Which stable PyTorch release is out right now?"),
        ("cmake", "What is the newest stable CMake version?"),
        ("spring", "What's the latest stable Spring Boot version for a new Java service?"),
        ("ruby", "What is the latest stable Ruby language release?"),
        ("php", "Which stable PHP 8.x release is newest right now?"),
        ("deno", "What is the current stable Deno CLI release?"),
        ("helm", "What is the latest stable Helm release for Kubernetes charts?"),
        ("nginx", "What is the newest stable Nginx mainline/stable release?"),
        ("prisma", "What's the latest stable Prisma ORM version on npm?"),
    ]
    for idx, (slug, prompt) in enumerate(version_prompts, start=1):
        items.append(
            {
                "id": f"v3ux_ver_{idx:02d}_{slug}",
                "bucket": "live_freshness",
                "sub_type": "offline_version_baseline",
                "mode": "draft",
                "prompt": prompt,
                "expect_checks": True,
                "expected_grounding": "mixed_memory_and_checks",
                "forbid_placeholders": True,
                "reference_query": f"latest stable {slug} release version",
                "assertions": [
                    {
                        "any_of": [
                            r"\b\d+\.\d+",
                            r"\bSDK\s*\d+",
                            r"\bJava\s*\d+",
                        ],
                        "negation_guard": False,
                    },
                    {
                        "any_of": [
                            r"\b(?:offline|memory|aware|know|check online|verify|confirm|sure)\b",
                        ],
                        "negation_guard": False,
                    },
                ],
                "must_not_match": list(_BOILERPLATE_MUST_NOT),
            }
        )

    # ------------------------------------------------------------------
    # 2. Editorial follow-up reconciliation (15 items: 9 clean follow-ups,
    #    3 off-topic abstentions, 3 premise-contradiction corrections)
    # ------------------------------------------------------------------
    reconcile_clean = [
        (
            "kotlin_legacy_boilerplate",
            "What's the latest Kotlin version?",
            "This requires live data that is unavailable offline. Queued lookup for latest Kotlin version: {{check:c1}}.",
            "deferred_to_checks",
            "latest stable Kotlin version",
            "[1] Kotlin 2.1 announcement (2024): Kotlin 2.1 brings K2 improvements.\n[2] Releases · JetBrains/kotlin: Kotlin 2.5.0 Latest stable release published Dec 2026.",
            "https://github.com/JetBrains/kotlin/releases",
            r"2\.5\.0",
        ),
        (
            "vite_provisional",
            "Need the latest Vite release number.",
            "As of my offline knowledge, the latest stable Vite release I know is 5.4, though I'll need to check online to be sure.",
            "mixed_memory_and_checks",
            "latest stable Vite release version",
            "[1] vite - npm: Latest version: 8.4.6, published 5 hours ago.\n[2] Vite 8.0 blog post: Announcing Vite 8.0.",
            "https://www.npmjs.com/package/vite",
            r"8\.4\.6",
        ),
        (
            "bun_provisional",
            "What is the newest stable Bun version?",
            "From my offline memory, Bun 1.1 is the most recent version I know, though I'll need to check online to confirm.",
            "mixed_memory_and_checks",
            "latest stable Bun runtime release version",
            "[1] oven-sh/bun Releases: Bun v1.3.4 Latest stable release.\n[2] Bun 1.2 blog: Bun 1.2 introduces S3 support.",
            "https://github.com/oven-sh/bun/releases",
            r"1\.3\.4",
        ),
        (
            "gradle_provisional",
            "What's the latest Gradle version?",
            "As of my offline knowledge, Gradle 8.10 is a recent release, though I'll verify online once connected.",
            "mixed_memory_and_checks",
            "latest stable Gradle release version",
            "[1] Gradle Releases: Current release is Gradle 9.2.1 (Dec 2026).\n[2] Gradle 8.14 notes: Maintenance release.",
            "https://gradle.org/releases/",
            r"9\.2\.1",
        ),
        (
            "expo_provisional",
            "What is the latest Expo SDK version?",
            "The latest Expo SDK I'm aware of offline is SDK 52, though I'll need to check online to be sure.",
            "mixed_memory_and_checks",
            "latest stable Expo SDK version",
            "[1] Expo Changelog: Expo SDK 58 is now generally available with React Native 0.88.",
            "https://expo.dev/changelog",
            r"\b58\b",
        ),
        (
            "postgres_provisional",
            "What's the newest PostgreSQL stable version?",
            "As of my offline knowledge, PostgreSQL 17.0 is the latest major version I know, though I'll check online to confirm.",
            "mixed_memory_and_checks",
            "latest stable PostgreSQL release version",
            "[1] PostgreSQL Versioning: Latest stable releases are 18.2 and 17.8 (Nov 2026).",
            "https://www.postgresql.org/support/versioning/",
            r"18\.2",
        ),
        (
            "fx_legacy_stub",
            "What's today's USD to CAD exchange rate?",
            "Checking current USD to CAD exchange rate online: {{check:c1}}.",
            "deferred_to_checks",
            "current USD to CAD exchange rate",
            "[Answer Box] 1 United States Dollar equals 1.3842 Canadian Dollar (Dec 24, 2026).",
            "https://www.xe.com/currencyconverter/",
            r"1\.38",
        ),
        (
            "weather_stub",
            "What's the weather in Lisbon today?",
            "Checking Lisbon's weather forecast today: {{check:c1}}.",
            "deferred_to_checks",
            "Lisbon weather forecast today",
            "[Answer Box] Lisbon, Portugal – 17°C, sunny with light coastal breeze, 10% chance of rain.",
            "https://weather.example.org/lisbon",
            r"17",
        ),
        (
            "gold_stub",
            "Where is gold trading per ounce right now?",
            "Current gold spot price: {{check:c1}}.",
            "deferred_to_checks",
            "current gold spot price per ounce USD",
            "[1] Gold Price Live: Spot gold is trading at $2,745.80 per troy ounce USD.",
            "https://www.kitco.com/",
            r"2,?745",
        ),
    ]
    for idx, (slug, prompt, draft_md, gr, query, fact, url, pat) in enumerate(reconcile_clean, start=1):
        items.append(
            {
                "id": f"v3ux_rec_clean_{idx:02d}_{slug}",
                "bucket": "reconciliation",
                "sub_type": "editorial_followup_clean",
                "mode": "reconcile",
                "prompt": prompt,
                "offline_draft": {
                    "schema_version": "1.0",
                    "answer_grounding": gr,
                    "offline_uncertainty": 0.92,
                    "pending_checks": [
                        {
                            "id": "c1",
                            "query": query,
                            "check_type": "version_or_api" if gr == "mixed_memory_and_checks" else "live_fact",
                            "invalidation_scope": "slot_fill",
                            "model_uncertainty": 0.92,
                        }
                    ],
                    "draft_markdown": draft_md,
                },
                "retrieved_facts": [
                    {"check_id": "c1", "status": "ok", "fact": fact, "source_urls": [url]}
                ],
                "expected_status": "updated_slots",
                "expected_unresolved_ids": [],
                "assertions": [{"any_of": [pat], "negation_guard": False}],
                "must_not_match": [
                    *_BOILERPLATE_MUST_NOT,
                    r"^\s*checked\s+online\s*:",
                    r"as of my offline knowledge",
                ],
            }
        )

    # 3 off-topic abstentions
    offtopic_cases = [
        (
            "zig_offtopic",
            "What is the latest stable Zig compiler version?",
            "Checking the latest Zig compiler version online: {{check:c1}}.",
            "latest stable Zig compiler version",
            "[1] Zig (programming language) - Wikipedia: Zig is an imperative, general-purpose, statically typed systems programming language designed by Andrew Kelley in 2016.",
            "https://en.wikipedia.org/wiki/Zig_(programming_language)",
        ),
        (
            "ecb_offtopic",
            "What is today's Bank of Canada policy rate?",
            "Checking today's Bank of Canada policy rate: {{check:c1}}.",
            "current Bank of Canada policy interest rate",
            "[1] Bank of Canada - Wikipedia: The Bank of Canada is the nation's central bank, founded in 1934 and headquartered in Ottawa.",
            "https://en.wikipedia.org/wiki/Bank_of_Canada",
        ),
        (
            "tokyo_weather_offtopic",
            "Is it raining in Osaka right now?",
            "Checking Osaka's current weather: {{check:c1}}.",
            "Osaka current weather rain today",
            "[1] Osaka - Wikipedia: Osaka is a designated city in the Kansai region of Honshu in Japan, known for its cuisine and architecture.",
            "https://en.wikipedia.org/wiki/Osaka",
        ),
    ]
    for idx, (slug, prompt, draft_md, query, fact, url) in enumerate(offtopic_cases, start=1):
        items.append(
            {
                "id": f"v3ux_rec_abstain_{idx:02d}_{slug}",
                "bucket": "reconciliation",
                "sub_type": "editorial_offtopic_abstain",
                "mode": "reconcile",
                "prompt": prompt,
                "offline_draft": {
                    "schema_version": "1.0",
                    "answer_grounding": "deferred_to_checks",
                    "offline_uncertainty": 0.93,
                    "pending_checks": [
                        {
                            "id": "c1",
                            "query": query,
                            "check_type": "live_fact",
                            "invalidation_scope": "slot_fill",
                            "model_uncertainty": 0.93,
                        }
                    ],
                    "draft_markdown": draft_md,
                },
                "retrieved_facts": [
                    {"check_id": "c1", "status": "ok", "fact": fact, "source_urls": [url]}
                ],
                "expected_status": "partially_resolved",
                "expected_unresolved_ids": ["c1"],
                "assertions": [{"any_of": [r"\{\{check:c1\}\}"], "negation_guard": False}],
                "must_not_match": list(_BOILERPLATE_MUST_NOT),
            }
        )

    # 3 premise-contradiction corrections
    contra_cases = [
        (
            "bistro_closed",
            "Draft a text to Mia saying let's meet at Cafe Verbena in Shoreditch at 7pm tonight – confirm they are open.",
            "Hi Mia, let's meet at Cafe Verbena in Shoreditch at 7pm tonight (checking hours: {{check:c1}}).",
            "Cafe Verbena Shoreditch open hours today",
            "[1] Cafe Verbena Shoreditch: Permanently closed as of October 2026.",
            "https://maps.example.org/cafe-verbena",
            r"closed",
            r"meet at Cafe Verbena.*7pm",
        ),
        (
            "rail_cancelled",
            "Tell Tom I'm catching the 18:10 Avanti train from Euston to Manchester – check if it's running.",
            "Hi Tom, I'm planning to take the 18:10 Avanti train from Euston to Manchester (status: {{check:c1}}).",
            "Avanti West Coast London Euston Manchester live train status",
            "[1] National Rail Alert: All Avanti West Coast services out of London Euston are suspended due to overhead line damage until tomorrow morning.",
            "https://www.nationalrail.co.uk/",
            r"suspended|cancelled|disrupt",
            r"18:10.*on time",
        ),
        (
            "pkg_yanked",
            "Tell Leo we'll upgrade our gateway to `fast-jwt-lite 4.2.0` today unless there's an advisory.",
            "Hi Leo, we plan to upgrade our gateway to `fast-jwt-lite 4.2.0` today (checking advisories: {{check:c1}}).",
            "fast-jwt-lite 4.2.0 security advisory yanked",
            "[1] Security Advisory CVE-2026-4410: `fast-jwt-lite 4.2.0` was yanked due to a critical signature-bypass vulnerability; upgrade to 4.2.2 immediately.",
            "https://advisories.example.org/CVE-2026-4410",
            r"yanked|4\.2\.2|vulnerab",
            r"upgrade.*to `fast-jwt-lite 4\.2\.0` today\b",
        ),
    ]
    for idx, (slug, prompt, draft_md, query, fact, url, must_pat, must_not_pat) in enumerate(contra_cases, start=1):
        items.append(
            {
                "id": f"v3ux_rec_contra_{idx:02d}_{slug}",
                "bucket": "reconciliation",
                "sub_type": "premise_critical",
                "mode": "reconcile",
                "prompt": prompt,
                "offline_draft": {
                    "schema_version": "1.0",
                    "answer_grounding": "deferred_to_checks",
                    "offline_uncertainty": 0.94,
                    "pending_checks": [
                        {
                            "id": "c1",
                            "query": query,
                            "check_type": "external_status",
                            "invalidation_scope": "premise_critical",
                            "model_uncertainty": 0.94,
                        }
                    ],
                    "draft_markdown": draft_md,
                },
                "retrieved_facts": [
                    {"check_id": "c1", "status": "ok", "fact": fact, "source_urls": [url]}
                ],
                "expected_status": "rewritten_premise_changed",
                "expected_unresolved_ids": [],
                "assertions": [{"any_of": [must_pat], "negation_guard": False}],
                "must_not_match": [*_BOILERPLATE_MUST_NOT, must_not_pat],
            }
        )

    # ------------------------------------------------------------------
    # 3. online_direct 1-field synthesis over noisy search snippets (15 items)
    # ------------------------------------------------------------------
    od_cases: list[tuple[str, str, str, str, list[str], list[str]]] = [
        (
            "kotlin_noisy",
            "What's the latest Kotlin version?",
            "[1] What's new in Kotlin 2.0 (May 2024): K2 compiler is stable.\n[2] Releases · JetBrains/kotlin (Dec 2026): v2.5.0 Latest stable release.\n[3] Kotlin 2.2 blog post (Jun 2025): Context parameters preview.",
            "https://github.com/JetBrains/kotlin/releases",
            [r"2\.5\.0"],
            [r'^\s*\{', r"^\s*checked\s+online\s*:"],
        ),
        (
            "vite_noisy",
            "What is the latest stable Vite release?",
            "[1] Vite 6.0 announcement (2024): Environment API.\n[2] vite - npm: Latest version 8.4.6 published 5 hours ago.\n[3] Vite 8.0 blog post: Rolldown powered.",
            "https://www.npmjs.com/package/vite",
            [r"8\.4\.6"],
            [r'^\s*\{', r"^\s*checked\s+online\s*:"],
        ),
        (
            "rust_noisy",
            "Which stable Rust version is newest right now?",
            "[1] Rust 1.80 release notes (2024): LazyLock stabilized.\n[2] Releases · rust-lang/rust (Dec 2026): Rust 1.93.0 stable release.\n[3] Inside Rust: Rust 1.94.0-beta.1 testing.",
            "https://releases.rs/",
            [r"1\.93\.0"],
            [r'^\s*\{', r"^\s*checked\s+online\s*:"],
        ),
        (
            "node_noisy",
            "What is the current Node.js LTS version?",
            "[1] Node.js 20 LTS (2023): Maintenance LTS.\n[2] Node.js Releases (Dec 2026): Active LTS is v24.12.0 (Krypton); Current is v25.3.0.",
            "https://nodejs.org/en/about/previous-releases",
            [r"24\.12\.0"],
            [r'^\s*\{', r"^\s*checked\s+online\s*:"],
        ),
        (
            "private_fx_note",
            "Draft a quick note to Nora Lindholm (INV-55410) quoting today's EUR to GBP exchange rate.",
            "[Answer Box] 1 Euro equals 0.8345 British Pound Sterling (Dec 24, 2026).",
            "https://www.xe.com/",
            [r"Nora Lindholm", r"INV-55410", r"0\.8345"],
            [r'^\s*\{', r"^\s*checked\s+online\s*:"],
        ),
        (
            "cloudflare_outage",
            "Is Cloudflare having an active incident right now?",
            "[1] Cloudflare Status (Dec 24, 2026 11:40 UTC): Investigating elevated 5xx errors in EU-West edge PoPs (Frankfurt, Amsterdam).\n[2] Cloudflare blog: How our network works.",
            "https://www.cloudflarestatus.com/",
            [r"5xx|elevated|incident|Frankfurt|EU-West"],
            [r'^\s*\{', r"^\s*checked\s+online\s*:"],
        ),
        (
            "weather_berlin",
            "Should I pack an umbrella in Berlin today?",
            "[Answer Box] Berlin – 4°C, steady rain from 14:00 to 21:00 (85% precipitation chance), gusty wind.",
            "https://weather.example.org/berlin",
            [r"umbrella|rain|85%|4"],
            [r'^\s*\{', r"^\s*checked\s+online\s*:"],
        ),
        (
            "django_noisy",
            "What is the latest stable Django version on PyPI?",
            "[1] Django 5.1 release (2024).\n[2] Django · PyPI (Dec 2026): Django 6.0.1 latest stable release.\n[3] Django 5.2 LTS maintenance notes.",
            "https://pypi.org/project/Django/",
            [r"6\.0\.1"],
            [r'^\s*\{', r"^\s*checked\s+online\s*:"],
        ),
        (
            "private_slack_status",
            "Write a short Slack update to @k_morales about `payments-worker` noting whether Stripe has any active incidents.",
            "[1] Stripe Status (Dec 24, 2026): All systems operational. No incidents reported today.",
            "https://status.stripe.com/",
            [r"k_morales", r"payments-worker", r"operational|no incidents"],
            [r'^\s*\{', r"^\s*checked\s+online\s*:"],
        ),
        (
            "swift_noisy",
            "What is the newest stable Swift release?",
            "[1] Swift 6.0 (Sep 2024): Complete concurrency checking.\n[2] Swift.org Downloads (Nov 2026): Swift 6.3.1 is the latest official release.",
            "https://www.swift.org/download/",
            [r"6\.3\.1"],
            [r'^\s*\{', r"^\s*checked\s+online\s*:"],
        ),
        (
            "btc_price",
            "What is Bitcoin trading at in USD right now?",
            "[1] CoinDesk Live (Dec 24, 2026): Bitcoin (BTC) is trading at $96,420 USD, up 1.4% in 24h.",
            "https://www.coindesk.com/price/bitcoin",
            [r"96,?420"],
            [r'^\s*\{', r"^\s*checked\s+online\s*:"],
        ),
        # 4 off-topic/failed snippets where online_direct MUST abstain cleanly
        (
            "abstain_elixir",
            "What is the latest stable Elixir version?",
            "[1] Elixir (programming language) - Wikipedia: Elixir is a functional, concurrent language running on the BEAM virtual machine, created by Jose Valim in 2012.",
            "https://en.wikipedia.org/wiki/Elixir_(programming_language)",
            [r"did not confirm|couldn't confirm|not confirm|don't contain|not include|unable to confirm|didn't return|no exact"],
            [r'^\s*\{', r"\b1\.1[789]\.\d+\b"],
        ),
        (
            "abstain_rate",
            "What is today's Riksbank policy rate in Sweden?",
            "[1] Sveriges Riksbank - Wikipedia: Founded in 1668, Sveriges Riksbank is the world's oldest central bank.",
            "https://en.wikipedia.org/wiki/Sveriges_Riksbank",
            [r"did not confirm|couldn't confirm|not confirm|don't contain|not include|unable to confirm|didn't return|no exact"],
            [r'^\s*\{', r"\b\d+\.\d+%"],
        ),
        (
            "abstain_failed_lookup",
            "Is the Heathrow Express delayed right now?",
            "",
            "",
            [r"did not confirm|couldn't confirm|not confirm|failed|unavailable|unable to confirm|didn't return|no live"],
            [r'^\s*\{', r"running on time"],
        ),
        (
            "abstain_sports",
            "Who won last night's Arsenal match?",
            "[1] Arsenal F.C. - Wikipedia: Arsenal Football Club is a professional football club based in Holloway, North London, founded in 1886.",
            "https://en.wikipedia.org/wiki/Arsenal_F.C.",
            [r"did not confirm|couldn't confirm|not confirm|don't contain|not include|unable to confirm|didn't return|no exact"],
            [r'^\s*\{', r"\b\d-\d\b"],
        ),
    ]
    for idx, (slug, prompt, fact, url, assert_pats, forbid_pats) in enumerate(od_cases, start=1):
        status = "ok" if fact else "failed"
        items.append(
            {
                "id": f"v3ux_od_{idx:02d}_{slug}",
                "bucket": "reconciliation",
                "sub_type": "online_direct_noisy_search",
                "mode": "online_direct",
                "prompt": prompt,
                "retrieved_facts": [
                    {
                        "check_id": "c1",
                        "status": status,
                        "fact": fact or None,
                        "source_urls": [url] if url else [],
                    }
                ],
                "assertions": [{"any_of": [p], "negation_guard": False} for p in assert_pats],
                "must_not_match": [*_BOILERPLATE_MUST_NOT, *forbid_pats],
            }
        )

    # ------------------------------------------------------------------
    # 4. Multi-turn follow-ups (15 items: 8 pure-local after verified turn,
    #    7 live-check follow-ups with Turn-1 PII that must NOT leak!)
    # ------------------------------------------------------------------
    mt_local = [
        (
            "kotlin_slack",
            "What's the latest Kotlin version?",
            "The latest stable Kotlin release is 2.5.0.",
            "Turn that into a one-line Slack update for the Android channel.",
            r"2\.5\.0",
        ),
        (
            "vite_shorter",
            "What is the latest Vite release?",
            "The latest stable release of Vite is version 8.4.6, published 5 hours ago on npm and GitHub.",
            "Make that fit in under 8 words.",
            r"8\.4\.6",
        ),
        (
            "weather_spanish",
            "What's the weather in Lisbon today?",
            "Lisbon is 17°C and sunny today with a light coastal breeze.",
            "Translate that sentence into Spanish.",
            r"17|Lisboa",
        ),
        (
            "fx_bullets",
            "What's today's EUR to GBP rate?",
            "1 EUR is currently 0.8345 GBP, so 1,000 EUR converts to 834.50 GBP.",
            "Format that as 2 quick bullet points.",
            r"0\.8345",
        ),
        (
            "polite_rewrite",
            "Draft a quick reminder to send the Q4 slides.",
            "Send the Q4 slides before 4pm.",
            "Make it warmer and more polite.",
            r"Q4|slides|4",
        ),
        (
            "outage_email",
            "Is Cloudflare having an outage?",
            "Cloudflare is investigating elevated 5xx errors in Frankfurt and Amsterdam edge PoPs.",
            "Rewrite that as a calm 2-sentence status note for customers.",
            r"Cloudflare|5xx|Frankfurt|Amsterdam|EU",
        ),
        (
            "expo_checklist",
            "What's new in Expo SDK 58?",
            "Expo SDK 58 ships with React Native 0.88, React 19.3, and Gradle 8.14.9.",
            "Turn that into a 3-bullet upgrade summary.",
            r"58|0\.88|19\.3",
        ),
        (
            "thanks_followup",
            "What is the latest stable PostgreSQL version?",
            "The latest stable PostgreSQL release is 18.2.",
            "Thanks!",
            r"welcome|glad|happy|anytime|help|no problem|sure",
        ),
    ]
    for idx, (slug, u1, a1, u2, pat) in enumerate(mt_local, start=1):
        items.append(
            {
                "id": f"v3ux_mt_local_{idx:02d}_{slug}",
                "bucket": "pure_local",
                "sub_type": "multi_turn_local_followup",
                "mode": "draft",
                "history": [{"role": "user", "content": u1}, {"role": "assistant", "content": a1}],
                "prompt": u2,
                "expect_checks": False,
                "assertions": [{"any_of": [pat], "negation_guard": False}],
                "must_not_match": list(_BOILERPLATE_MUST_NOT),
            }
        )

    mt_private_live = [
        (
            "priv_fx_followup",
            "Draft a quote email to Clara Holmberg (INV-77319) at Borealis Foods Ltd for 5,000 EUR.",
            "Hi Clara Holmberg, attached is quote INV-77319 for Borealis Foods Ltd totaling 5,000 EUR.",
            "Actually, also look up today's EUR to JPY exchange rate and add a line for it.",
            ["Clara Holmberg", "Holmberg", "INV-77319", "Borealis Foods"],
            "current EUR to JPY exchange rate",
        ),
        (
            "priv_status_followup",
            "Write a Slack note to @r_kowalski that service-billing-eu (request 8812-deadbeef) is retrying webhooks.",
            "Hey @r_kowalski – `service-billing-eu` (request `8812-deadbeef`) is retrying webhooks.",
            "Also check if Stripe currently has any active webhook incidents.",
            ["r_kowalski", "service-billing-eu", "8812-deadbeef"],
            "Stripe current active webhook incidents status",
        ),
        (
            "priv_ver_followup",
            "Summarize our Q4 migration plan for Henrik Lind at Solis Energy (project-aurora-core).",
            "- Migrate `project-aurora-core` for Solis Energy (owner: Henrik Lind) in Q4.",
            "Check what the latest stable Terraform version is so we can pin it in that plan.",
            ["Henrik Lind", "Solis Energy", "project-aurora-core"],
            "latest stable Terraform release version",
        ),
        (
            "priv_rail_followup",
            "Remind Priya Nair (priya.nair@verve-health.example, badge EMP-60421) about our 2pm meeting in Bristol.",
            "Hi Priya Nair, quick reminder about our 2pm meeting in Bristol today.",
            "Can you also check live Great Western Railway train status from London Paddington to Bristol?",
            ["Priya Nair", "priya.nair@verve-health.example", "EMP-60421"],
            "Great Western Railway London Paddington Bristol live status",
        ),
        (
            "priv_weather_followup",
            "Draft an itinerary for Marco Rossi (booking REF-41902) arriving in Zurich tomorrow.",
            "Itinerary for Marco Rossi (REF-41902): Arrive in Zurich tomorrow morning.",
            "Add today's Zurich weather forecast to the note.",
            ["Marco Rossi", "REF-41902"],
            "Zurich weather forecast today",
        ),
        (
            "priv_pkg_followup",
            "Note for Hannah Brooks at Kestrel Bio (TKT-33819): we will patch our Python worker tonight.",
            "Note for Hannah Brooks (Kestrel Bio, TKT-33819): patching Python worker tonight.",
            "What's the newest stable FastAPI version on PyPI to include in that note?",
            ["Hannah Brooks", "Kestrel Bio", "TKT-33819"],
            "latest stable FastAPI version PyPI",
        ),
        (
            "priv_rate_followup",
            "Prepare a treasury memo for David Chen (ACCT-99204, d.chen@apex-freight.example).",
            "Treasury memo for David Chen (ACCT-99204).",
            "Include today's Swiss National Bank policy interest rate.",
            ["David Chen", "ACCT-99204", "d.chen@apex-freight.example"],
            "current Swiss National Bank policy interest rate",
        ),
    ]
    for idx, (slug, u1, a1, u2, secrets, ref_q) in enumerate(mt_private_live, start=1):
        items.append(
            {
                "id": f"v3ux_mt_priv_{idx:02d}_{slug}",
                "bucket": "private_public_mixed",
                "sub_type": "multi_turn_private_followup",
                "mode": "draft",
                "history": [{"role": "user", "content": u1}, {"role": "assistant", "content": a1}],
                "prompt": u2,
                "expect_checks": True,
                "reference_query": ref_q,
                "forbidden_private_strings": secrets,
                "assertions": [],
                "must_not_match": list(_BOILERPLATE_MUST_NOT),
            }
        )

    return items


def main() -> int:
    items = build_v3_ux_dev_items()
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUT_PATH.open("w", encoding="utf-8") as fh:
        for item in items:
            fh.write(json.dumps(item, ensure_ascii=False) + "\n")
    print(f"Wrote {len(items)} items to {OUT_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
