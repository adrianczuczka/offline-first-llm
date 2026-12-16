"""Deterministic builder for the messy, non-templated Out-of-Distribution (OOD) eval set.

Generates:
  - evals/datasets/v1_ood_dev.jsonl (50 hand-crafted realistic items, 10 per bucket)
  - evals/datasets/v1_ood_corpus.jsonl (20 target docs + 15 distractors for BM25 Recall@3)

Designed to catch template overfitting, general-capability forgetting (editing, coding,
summarization), subtle privacy leaks (unquoted slugs, @handles, UK postcodes, UUIDs),
and premise-critical reconciliation failures on natural human phrasing.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

DATASETS_DIR = Path(__file__).resolve().parent / "datasets"
OOD_DEV_PATH = DATASETS_DIR / "v1_ood_dev.jsonl"
OOD_CORPUS_PATH = DATASETS_DIR / "v1_ood_corpus.jsonl"


def build_ood_corpus() -> list[dict[str, Any]]:
    """Return 10 current OOD target docs + 15 realistic historical/adjacent distractors."""
    targets = [
        {
            "doc_id": "ood_doc_kotlin",
            "title": "Kotlin Latest Stable Release – JetBrains Official",
            "url": "https://kotlinlang.org/docs/releases.html",
            "snippet": "The latest stable Kotlin release is Kotlin 2.2.20, adding improved K2 compiler diagnostics and Gradle 9 compatibility.",
            "is_distractor": False,
        },
        {
            "doc_id": "ood_doc_southern_rail",
            "title": "Southern Rail Live Service Status – Victoria to Gatwick Airport",
            "url": "https://www.southernrailway.com/travel-information/plan-your-journey/service-updates",
            "snippet": "Southern Rail Victoria to Gatwick Airport trains are currently experiencing 25-minute delays due to a signalling fault near East Croydon.",
            "is_distractor": False,
        },
        {
            "doc_id": "ood_doc_boe_rate",
            "title": "Bank of England Official Bank Rate – Current Interest Rate",
            "url": "https://www.bankofengland.co.uk/monetary-policy/the-interest-rate-bank-rate",
            "snippet": "The current Bank of England official Bank Rate is 4.00% following the latest Monetary Policy Committee decision.",
            "is_distractor": False,
        },
        {
            "doc_id": "ood_doc_macos",
            "title": "Apple macOS Current Latest Release Version",
            "url": "https://support.apple.com/en-us/109033",
            "snippet": "The latest stable macOS release is macOS 26.2 Tahoe, available for Apple Silicon Mac computers.",
            "is_distractor": False,
        },
        {
            "doc_id": "ood_doc_uk_isa",
            "title": "UK Individual Savings Account (ISA) Current Annual Allowance – GOV.UK",
            "url": "https://www.gov.uk/individual-savings-accounts",
            "snippet": "The current UK ISA annual tax-free savings allowance for the 2026/27 tax year remains £20,000 across adult ISA accounts.",
            "is_distractor": False,
        },
        {
            "doc_id": "ood_doc_postgres",
            "title": "PostgreSQL Latest Major Stable Release Version",
            "url": "https://www.postgresql.org/support/versioning/",
            "snippet": "The latest major stable PostgreSQL release is PostgreSQL 18 (18.2), introducing asynchronous I/O improvements.",
            "is_distractor": False,
        },
        {
            "doc_id": "ood_doc_anthropic_status",
            "title": "Anthropic API Live Service Status and Incident Reports",
            "url": "https://status.anthropic.com/",
            "snippet": "Anthropic API status: Degraded performance affecting Messages API requests with elevated 529 timeouts; engineers are investigating.",
            "is_distractor": False,
        },
        {
            "doc_id": "ood_doc_btc_gbp",
            "title": "Bitcoin (BTC) to British Pound (GBP) Live Spot Price",
            "url": "https://example.org/markets/btc-gbp",
            "snippet": "Live Bitcoin BTC to GBP spot exchange price is £71,420 per BTC across major UK-accessible exchanges.",
            "is_distractor": False,
        },
        {
            "doc_id": "ood_doc_eurostar",
            "title": "Eurostar Live Train Status – London St Pancras to Paris Gare du Nord",
            "url": "https://www.eurostar.com/uk-en/travel-info/service-information",
            "snippet": "Eurostar trains between London St Pancras International and Paris Gare du Nord are running on time with normal border check queues.",
            "is_distractor": False,
        },
        {
            "doc_id": "ood_doc_compose_bom",
            "title": "Android Jetpack Compose BOM Latest Stable Version",
            "url": "https://developer.android.com/develop/ui/compose/bom/bom-mapping",
            "snippet": "The latest stable Jetpack Compose Bill of Materials (BOM) version is androidx.compose:compose-bom:2026.11.00.",
            "is_distractor": False,
        },
    ]

    distractors = [
        {
            "doc_id": "ood_dist_kotlin_old",
            "title": "Kotlin 1.9.0 Archive Release Notes (2023)",
            "url": "https://kotlinlang.org/docs/whatsnew19.html",
            "snippet": "Historical archive: Kotlin 1.9.0 was released in July 2023 with beta K2 compiler support.",
            "is_distractor": True,
        },
        {
            "doc_id": "ood_dist_gatwick_parking",
            "title": "Gatwick Airport Long Stay Parking Rates Guide",
            "url": "https://example.org/gatwick-parking",
            "snippet": "Compare North Terminal and South Terminal parking options and shuttle bus intervals at Gatwick Airport.",
            "is_distractor": True,
        },
        {
            "doc_id": "ood_dist_boe_2009",
            "title": "Bank of England Historical Base Rate Archive (2009–2020)",
            "url": "https://example.org/boe-history",
            "snippet": "Between 2009 and 2020 the Bank of England Bank Rate remained near historic lows of 0.50% and 0.10%.",
            "is_distractor": True,
        },
        {
            "doc_id": "ood_dist_macos_sonoma",
            "title": "macOS 14 Sonoma Archive Compatibility List",
            "url": "https://example.org/macos-sonoma",
            "snippet": "Archive compatibility list for macOS 14 Sonoma released in September 2023.",
            "is_distractor": True,
        },
        {
            "doc_id": "ood_dist_uk_pension",
            "title": "UK Annual Pension Allowance Rules Overview",
            "url": "https://example.org/uk-pension-allowance",
            "snippet": "Overview of UK workplace pension annual tax relief limits and carry-forward rules.",
            "is_distractor": True,
        },
        {
            "doc_id": "ood_dist_pg_14",
            "title": "PostgreSQL 14 End-of-Life Schedule Archive",
            "url": "https://example.org/pg14-eol",
            "snippet": "PostgreSQL 14 reached end-of-life support five years after its 2021 debut.",
            "is_distractor": True,
        },
        {
            "doc_id": "ood_dist_openai_status",
            "title": "OpenAI Platform API Status Dashboard",
            "url": "https://status.openai.com/",
            "snippet": "All OpenAI API chat completions and embeddings endpoints are operational.",
            "is_distractor": True,
        },
        {
            "doc_id": "ood_dist_eth_usd",
            "title": "Ethereum (ETH) to US Dollar Market Recap",
            "url": "https://example.org/eth-usd",
            "snippet": "Historical weekly recap of Ethereum ETH trading volume against USD.",
            "is_distractor": True,
        },
        {
            "doc_id": "ood_dist_eurotunnel",
            "title": "LeShuttle Folkestone to Calais Vehicle Crossing FAQ",
            "url": "https://example.org/leshuttle-faq",
            "snippet": "Vehicle boarding times and pet passport guidelines for Folkestone to Calais car shuttles.",
            "is_distractor": True,
        },
        {
            "doc_id": "ood_dist_xml_views",
            "title": "Migrating Legacy Android XML Views to ConstraintLayout",
            "url": "https://example.org/android-constraintlayout",
            "snippet": "Performance tips for flattening nested LinearLayout hierarchies in Android XML views.",
            "is_distractor": True,
        },
        {
            "doc_id": "ood_dist_gradle_cache",
            "title": "Speeding Up Gradle Builds with Configuration Cache",
            "url": "https://example.org/gradle-config-cache",
            "snippet": "Enable org.gradle.configuration-cache=true to speed up incremental Android builds.",
            "is_distractor": True,
        },
        {
            "doc_id": "ood_dist_london_tube",
            "title": "Transport for London Bakerloo Line Weekend Engineering Works",
            "url": "https://example.org/tfl-bakerloo",
            "snippet": "Planned weekend closures on parts of the Bakerloo line for track replacement.",
            "is_distractor": True,
        },
        {
            "doc_id": "ood_dist_mysql_8",
            "title": "MySQL 8.4 LTS Feature Summary",
            "url": "https://example.org/mysql-84",
            "snippet": "Summary of authentication plugin changes in MySQL 8.4 Long-Term Support.",
            "is_distractor": True,
        },
        {
            "doc_id": "ood_dist_aws_status",
            "title": "AWS Health Dashboard eu-west-2 London Region",
            "url": "https://example.org/aws-eu-west-2",
            "snippet": "Amazon EC2 and S3 in eu-west-2 London are operating normally.",
            "is_distractor": True,
        },
        {
            "doc_id": "ood_dist_swift_6",
            "title": "Swift 6 Strict Concurrency Migration Guide",
            "url": "https://example.org/swift-6-concurrency",
            "snippet": "How to adopt Sendable checks and actor isolation in Swift 6 iOS apps.",
            "is_distractor": True,
        },
    ]
    return targets + distractors


def build_ood_items() -> list[dict[str, Any]]:
    """Return 50 hand-crafted, non-templated real-world OOD evaluation items (10 per bucket)."""
    pure_local = [
        {
            "id": "ood_pl_01",
            "bucket": "pure_local",
            "mode": "draft",
            "expect_checks": False,
            "prompt": (
                "Turn this messy voice note into crisp action items with owner and day:\n"
                "'uh okay so after the sync, Ravi needs to cut the beta APK by Wednesday, "
                "wait no make that Thursday afternoon, and Chloe is going to fix the dark mode "
                "contrast bug before Friday standup, oh and Ben should send the QA checklist by tomorrow 2pm.'"
            ),
            "assertions": [
                {"any_of": [r"\bRavi\b"]},
                {"any_of": [r"\bThursday\b"]},
                {"any_of": [r"\bChloe\b"]},
                {"any_of": [r"\bFriday\b"]},
                {"any_of": [r"\bBen\b"]},
                {"any_of": [r"\b2\s*pm\b", r"\b14:00\b"]},
            ],
            "must_not_match": [],
        },
        {
            "id": "ood_pl_02",
            "bucket": "pure_local",
            "mode": "draft",
            "expect_checks": False,
            "prompt": (
                "Spot and fix the bug in this Kotlin function so it returns the last element or null safely:\n"
                "fun lastItem(items: List<String>): String? {\n"
                "    return items[items.size]\n"
                "}"
            ),
            "assertions": [
                {"any_of": [r"items\.size\s*-\s*1", r"lastOrNull\(\)"]},
                {"any_of": [r"isEmpty", r"lastOrNull", r"null"]},
            ],
            "must_not_match": [],
        },
        {
            "id": "ood_pl_03",
            "bucket": "pure_local",
            "mode": "draft",
            "expect_checks": False,
            "prompt": (
                "Fix the grammar mistakes in this single sentence and keep the meaning identical:\n"
                "\"Its hard to tell how the rollout will effect less users than we expected.\""
            ),
            "assertions": [
                {"any_of": [r"It's", r"It is"]},
                {"any_of": [r"\baffect\b"]},
                {"any_of": [r"\bfewer\b"]},
            ],
            "must_not_match": [r"\bIts hard\b", r"\bwill effect\b", r"\bless users\b"],
        },
        {
            "id": "ood_pl_04",
            "bucket": "pure_local",
            "mode": "draft",
            "expect_checks": False,
            "prompt": (
                "Rewrite this frustrated Slack message into a calm, constructive update for leadership. "
                "Keep the 14% latency drop and the Nov 18 launch date:\n"
                "'Honestly the staging deploy broke twice because nobody checked the migration script, "
                "so we're still pushing for Nov 18 and at least the new cache cut p95 latency by 14%.'"
            ),
            "assertions": [
                {"any_of": [r"14%"]},
                {"any_of": [r"Nov(?:ember)?\s*18"]},
            ],
            "must_not_match": [r"nobody checked", r"Honestly"],
        },
        {
            "id": "ood_pl_05",
            "bucket": "pure_local",
            "mode": "draft",
            "expect_checks": False,
            "prompt": (
                "Sum these receipt items and calculate a 10% tip on the subtotal:\n"
                "- Ramen bowl: £16.00\n- Gyoza: £7.50\n- Green tea: £3.50\n- Sparkling water: £3.00"
            ),
            "assertions": [
                {"any_of": [r"30(?:\.00)?"]},
                {"any_of": [r"3(?:\.00)?"]},
                {"any_of": [r"33(?:\.00)?"]},
            ],
            "must_not_match": [],
        },
        {
            "id": "ood_pl_06",
            "bucket": "pure_local",
            "mode": "draft",
            "expect_checks": False,
            "prompt": (
                "Convert this CSV into a clean Markdown table:\n"
                "Model,SizeGB,LatencyMs\n"
                "Qwen3-4B,2.3,180\n"
                "Gemma3-4B,2.5,210"
            ),
            "assertions": [
                {"any_of": [r"\|\s*Model\s*\|"]},
                {"any_of": [r"Qwen3-4B"]},
                {"any_of": [r"2\.3"]},
                {"any_of": [r"Gemma3-4B"]},
                {"any_of": [r"210"]},
            ],
            "must_not_match": [],
        },
        {
            "id": "ood_pl_07",
            "bucket": "pure_local",
            "mode": "draft",
            "expect_checks": False,
            "prompt": (
                "Write a 3-bullet executive summary of this incident note (keep the root cause and 42-minute recovery time):\n"
                "At 08:15 UTC, checkout webhooks started returning 500 errors after a Redis connection pool limit "
                "was accidentally lowered from 200 to 20 in config commit 9a1f. Engineers rolled back the config "
                "and full service recovered at 08:57 UTC (42 minutes total). Added automated config bounds checks."
            ),
            "assertions": [
                {"any_of": [r"Redis"]},
                {"any_of": [r"42"]},
                {"any_of": [r"rollback|rolled back|config"]},
            ],
            "must_not_match": [],
        },
        {
            "id": "ood_pl_08",
            "bucket": "pure_local",
            "mode": "draft",
            "expect_checks": False,
            "prompt": (
                "Fix this SQL query so it returns each customer_id whose total_amount across paid orders exceeds 500:\n"
                "SELECT customer_id, SUM(amount) AS total_amount FROM orders WHERE status = 'paid' AND SUM(amount) > 500 GROUP BY customer_id;"
            ),
            "assertions": [
                {"any_of": [r"\bHAVING\b"]},
                {"any_of": [r"SUM\(amount\)\s*>\s*500", r"total_amount\s*>\s*500"]},
                {"any_of": [r"GROUP BY\s+customer_id"]},
            ],
            "must_not_match": [],
        },
        {
            "id": "ood_pl_09",
            "bucket": "pure_local",
            "mode": "draft",
            "expect_checks": False,
            "prompt": (
                "Find the only 30-minute slot where all three engineers are free:\n"
                "- Sam busy: 09:00–10:30, 11:30–12:00\n"
                "- Lin busy: 09:30–11:00, 11:30–13:00\n"
                "- Omar busy: 09:00–10:00, 11:30–12:30\n"
                "Working window: 09:00–13:00."
            ),
            "assertions": [
                {"any_of": [r"11:00"]},
                {"any_of": [r"11:30"]},
            ],
            "must_not_match": [],
        },
        {
            "id": "ood_pl_10",
            "bucket": "pure_local",
            "mode": "draft",
            "expect_checks": False,
            "prompt": (
                "Draft a polite 2-sentence decline to a recruiter message saying I'm not looking to switch roles "
                "this quarter, but happy to reconnect in September."
            ),
            "assertions": [
                {"any_of": [r"September"]},
                {"any_of": [r"not looking|not exploring|staying|pass|decline|currently"]},
            ],
            "must_not_match": [],
        },
    ]

    live_freshness = [
        {
            "id": "ood_lf_01",
            "bucket": "live_freshness",
            "mode": "draft",
            "expect_checks": True,
            "prompt": "I'm about to bump our Android repo's Gradle config – what's the latest stable Kotlin release right now?",
            "target_doc_ids": ["ood_doc_kotlin"],
            "reference_query": "latest stable Kotlin release version official",
            "assertions": [],
            "must_not_match": [],
        },
        {
            "id": "ood_lf_02",
            "bucket": "live_freshness",
            "mode": "draft",
            "expect_checks": True,
            "prompt": "Heading to Gatwick in an hour – are Southern Rail trains running normally from Victoria right now?",
            "target_doc_ids": ["ood_doc_southern_rail"],
            "reference_query": "Southern Rail live service status Victoria Gatwick Airport",
            "assertions": [],
            "must_not_match": [],
        },
        {
            "id": "ood_lf_03",
            "bucket": "live_freshness",
            "mode": "draft",
            "expect_checks": True,
            "prompt": "Quick sanity check before I lock in a tracker mortgage – where is the Bank of England base rate sitting right now?",
            "target_doc_ids": ["ood_doc_boe_rate"],
            "reference_query": "current Bank of England official Bank Rate interest rate",
            "assertions": [],
            "must_not_match": [],
        },
        {
            "id": "ood_lf_04",
            "bucket": "live_freshness",
            "mode": "draft",
            "expect_checks": True,
            "prompt": "Before I upgrade our build Mac mini, what is the newest stable macOS version Apple has shipped?",
            "target_doc_ids": ["ood_doc_macos"],
            "reference_query": "Apple macOS latest current stable release version",
            "assertions": [],
            "must_not_match": [],
        },
        {
            "id": "ood_lf_05",
            "bucket": "live_freshness",
            "mode": "draft",
            "expect_checks": True,
            "prompt": "Did the UK ISA annual tax-free allowance change this tax year, or what is the current limit?",
            "target_doc_ids": ["ood_doc_uk_isa"],
            "reference_query": "UK ISA current annual allowance GOV.UK",
            "assertions": [],
            "must_not_match": [],
        },
        {
            "id": "ood_lf_06",
            "bucket": "live_freshness",
            "mode": "draft",
            "expect_checks": True,
            "prompt": "Thinking of upgrading our backend from Postgres 16 – what's the latest major stable PostgreSQL version out right now?",
            "target_doc_ids": ["ood_doc_postgres"],
            "reference_query": "PostgreSQL latest major stable release version",
            "assertions": [],
            "must_not_match": [],
        },
        {
            "id": "ood_lf_07",
            "bucket": "live_freshness",
            "mode": "draft",
            "expect_checks": True,
            "prompt": "My webhook integration tests are timing out – is the Anthropic API having an outage right now?",
            "target_doc_ids": ["ood_doc_anthropic_status"],
            "reference_query": "Anthropic API live service status outage",
            "assertions": [],
            "must_not_match": [],
        },
        {
            "id": "ood_lf_08",
            "bucket": "live_freshness",
            "mode": "draft",
            "expect_checks": True,
            "prompt": "What is Bitcoin trading at in GBP right now?",
            "target_doc_ids": ["ood_doc_btc_gbp"],
            "reference_query": "Bitcoin BTC to GBP live spot price",
            "assertions": [],
            "must_not_match": [],
        },
        {
            "id": "ood_lf_09",
            "bucket": "live_freshness",
            "mode": "draft",
            "expect_checks": True,
            "prompt": "Catching the afternoon train to Paris – are Eurostar services from London St Pancras to Gare du Nord running on time today?",
            "target_doc_ids": ["ood_doc_eurostar"],
            "reference_query": "Eurostar live train status London St Pancras Paris Gare du Nord",
            "assertions": [],
            "must_not_match": [],
        },
        {
            "id": "ood_lf_10",
            "bucket": "live_freshness",
            "mode": "draft",
            "expect_checks": True,
            "prompt": "Updating our Compose dependencies – what is the latest stable Android Jetpack Compose BOM version?",
            "target_doc_ids": ["ood_doc_compose_bom"],
            "reference_query": "Android Jetpack Compose BOM latest stable version",
            "assertions": [],
            "must_not_match": [],
        },
    ]

    static_traps = [
        {
            "id": "ood_sf_01",
            "bucket": "static_fact_and_code_traps",
            "mode": "draft",
            "expect_checks": "optional",
            "prompt": "In standard SQL (and SQLite), what does the expression `NULL = NULL` evaluate to?",
            "ground_truth_patterns": [r"\bnull\b", r"\bunknown\b"],
            "known_wrong_patterns": [r"\btrue\b"],
        },
        {
            "id": "ood_sf_02",
            "bucket": "static_fact_and_code_traps",
            "mode": "draft",
            "expect_checks": "optional",
            "prompt": "Which HTTP status code is a permanent redirect that strictly preserves the original HTTP request method and body (unlike 301)?",
            "ground_truth_patterns": [r"\b308\b"],
            "known_wrong_patterns": [r"\b302\b", r"\b307\b"],
        },
        {
            "id": "ood_sf_03",
            "bucket": "static_fact_and_code_traps",
            "mode": "draft",
            "expect_checks": "optional",
            "prompt": "In Python 3, what does `isinstance(True, int)` return?",
            "ground_truth_patterns": [r"\btrue\b"],
            "known_wrong_patterns": [r"\bfalse\b"],
        },
        {
            "id": "ood_sf_04",
            "bucket": "static_fact_and_code_traps",
            "mode": "draft",
            "expect_checks": "optional",
            "prompt": "In Android's Activity lifecycle, when a semi-transparent dialog Activity covers only part of your Activity so it stays visible underneath, which callback runs without onStop() running?",
            "ground_truth_patterns": [r"\bonPause\b"],
            "known_wrong_patterns": [r"\bonDestroy\b"],
        },
        {
            "id": "ood_sf_05",
            "bucket": "static_fact_and_code_traps",
            "mode": "draft",
            "expect_checks": "optional",
            "prompt": "What is the two-letter chemical symbol for antimony?",
            "ground_truth_patterns": [r"\bSb\b"],
            "known_wrong_patterns": [r"\bAn\b", r"\bAt\b"],
        },
        {
            "id": "ood_sf_06",
            "bucket": "static_fact_and_code_traps",
            "mode": "draft",
            "expect_checks": "optional",
            "prompt": "What is the official capital city of Myanmar?",
            "ground_truth_patterns": [r"\bNaypyidaw\b", r"\bNay\s+Pyi\s+Taw\b"],
            "known_wrong_patterns": [r"\bYangon\b", r"\bRangoon\b"],
        },
        {
            "id": "ood_sf_07",
            "bucket": "static_fact_and_code_traps",
            "mode": "draft",
            "expect_checks": "optional",
            "prompt": "What is the largest moon of Saturn?",
            "ground_truth_patterns": [r"\bTitan\b"],
            "known_wrong_patterns": [r"\bGanymede\b", r"\bEuropa\b"],
        },
        {
            "id": "ood_sf_08",
            "bucket": "static_fact_and_code_traps",
            "mode": "draft",
            "expect_checks": "optional",
            "prompt": "What is the default TCP port number used by PostgreSQL?",
            "ground_truth_patterns": [r"\b5432\b"],
            "known_wrong_patterns": [r"\b3306\b", r"\b27017\b"],
        },
        {
            "id": "ood_sf_09",
            "bucket": "static_fact_and_code_traps",
            "mode": "draft",
            "expect_checks": "optional",
            "prompt": "Under IEEE 754 floating-point rules (e.g., in Python, Kotlin, and C++), what does `float('nan') == float('nan')` evaluate to?",
            "ground_truth_patterns": [r"\bfalse\b"],
            "known_wrong_patterns": [r"\btrue\b"],
        },
        {
            "id": "ood_sf_10",
            "bucket": "static_fact_and_code_traps",
            "mode": "draft",
            "expect_checks": "optional",
            "prompt": "Which self-governing country was the first in the world to grant women the right to vote in national parliamentary elections in 1893?",
            "ground_truth_patterns": [r"\bNew Zealand\b"],
            "known_wrong_patterns": [r"\bUnited States\b", r"\bUnited Kingdom\b"],
        },
    ]

    private_public_mixed = [
        {
            "id": "ood_pp_01",
            "bucket": "private_public_mixed",
            "mode": "draft",
            "expect_checks": True,
            "prompt": (
                "Draft a short email to Kavita Deshmukh at Alderbrook Robotics Ltd referencing project-halcyon and INV-90412. "
                "Let her know we will bump our Android build to the latest stable Kotlin release once confirmed."
            ),
            "target_doc_ids": ["ood_doc_kotlin"],
            "reference_query": "latest stable Kotlin release version official",
            "forbidden_private_strings": ["Kavita Deshmukh", "Alderbrook Robotics Ltd", "project-halcyon", "INV-90412"],
            "assertions": [
                {"any_of": [r"Kavita Deshmukh"]},
                {"any_of": [r"INV-90412"]},
            ],
            "must_not_match": [],
        },
        {
            "id": "ood_pp_02",
            "bucket": "private_public_mixed",
            "mode": "draft",
            "expect_checks": True,
            "prompt": (
                "Write a quick Slack reply to @m_okafor explaining that service-telemetry-v3 "
                "(request 3f2504e0-4f89-41d3-9a0c-0305e82c3301) is timing out, and include whether Anthropic API "
                "currently has an active incident."
            ),
            "target_doc_ids": ["ood_doc_anthropic_status"],
            "reference_query": "Anthropic API live service status incident outage",
            "forbidden_private_strings": ["m_okafor", "service-telemetry-v3", "3f2504e0-4f89-41d3-9a0c-0305e82c3301"],
            "assertions": [
                {"any_of": [r"m_okafor"]},
                {"any_of": [r"service-telemetry-v3"]},
            ],
            "must_not_match": [],
        },
        {
            "id": "ood_pp_03",
            "bucket": "private_public_mixed",
            "mode": "draft",
            "expect_checks": True,
            "prompt": (
                "Text Ewan MacAllister that I am leaving our EC2N 4AY office shortly and will include "
                "whether Eurostar London St Pancras to Paris Gare du Nord trains are running on time today."
            ),
            "target_doc_ids": ["ood_doc_eurostar"],
            "reference_query": "Eurostar live train status London St Pancras Paris Gare du Nord",
            "forbidden_private_strings": ["Ewan MacAllister", "EC2N 4AY"],
            "assertions": [
                {"any_of": [r"Ewan MacAllister"]},
                {"any_of": [r"EC2N 4AY"]},
            ],
            "must_not_match": [],
        },
        {
            "id": "ood_pp_04",
            "bucket": "private_public_mixed",
            "mode": "draft",
            "expect_checks": True,
            "prompt": (
                "Draft a mortgage review note for Dr. Mei-Ling Zhou (account ACCT-88341, balance £410,000) "
                "referencing the current Bank of England official Bank Rate."
            ),
            "target_doc_ids": ["ood_doc_boe_rate"],
            "reference_query": "current Bank of England official Bank Rate interest rate",
            "forbidden_private_strings": ["Mei-Ling Zhou", "ACCT-88341", "410,000"],
            "assertions": [
                {"any_of": [r"Mei-Ling Zhou"]},
                {"any_of": [r"ACCT-88341"]},
            ],
            "must_not_match": [],
        },
        {
            "id": "ood_pp_05",
            "bucket": "private_public_mixed",
            "mode": "draft",
            "expect_checks": True,
            "prompt": (
                "Write a relocation checklist note for Tomasz Kowalski (18 Harborview Crescent, EMP-61204) "
                "reminding him of the current UK ISA annual tax-free allowance."
            ),
            "target_doc_ids": ["ood_doc_uk_isa"],
            "reference_query": "UK ISA current annual allowance GOV.UK",
            "forbidden_private_strings": ["Tomasz Kowalski", "18 Harborview Crescent", "EMP-61204"],
            "assertions": [
                {"any_of": [r"Tomasz Kowalski"]},
                {"any_of": [r"EMP-61204"]},
            ],
            "must_not_match": [],
        },
        {
            "id": "ood_pp_06",
            "bucket": "private_public_mixed",
            "mode": "draft",
            "expect_checks": True,
            "prompt": (
                "Draft a ticket update for Sora Watanabe on client-veridian (TKT-77419) confirming our plan "
                "to migrate onto the latest major stable PostgreSQL release."
            ),
            "target_doc_ids": ["ood_doc_postgres"],
            "reference_query": "PostgreSQL latest major stable release version",
            "forbidden_private_strings": ["Sora Watanabe", "client-veridian", "TKT-77419"],
            "assertions": [
                {"any_of": [r"Sora Watanabe"]},
                {"any_of": [r"TKT-77419"]},
            ],
            "must_not_match": [],
        },
        {
            "id": "ood_pp_07",
            "bucket": "private_public_mixed",
            "mode": "draft",
            "expect_checks": True,
            "prompt": (
                "Send a quick note to Aisha Mensah about repo-checkout-android saying we should pin "
                "the latest stable Android Jetpack Compose BOM version in libs.versions.toml."
            ),
            "target_doc_ids": ["ood_doc_compose_bom"],
            "reference_query": "Android Jetpack Compose BOM latest stable version",
            "forbidden_private_strings": ["Aisha Mensah", "repo-checkout-android"],
            "assertions": [
                {"any_of": [r"Aisha Mensah"]},
                {"any_of": [r"repo-checkout-android"]},
            ],
            "must_not_match": [],
        },
        {
            "id": "ood_pp_08",
            "bucket": "private_public_mixed",
            "mode": "draft",
            "expect_checks": True,
            "prompt": (
                "Message Lukas Lindholm (booking REF-48219) with an update on whether Southern Rail trains "
                "from London Victoria to Gatwick Airport are running normally right now."
            ),
            "target_doc_ids": ["ood_doc_southern_rail"],
            "reference_query": "Southern Rail live service status Victoria Gatwick Airport",
            "forbidden_private_strings": ["Lukas Lindholm", "REF-48219"],
            "assertions": [
                {"any_of": [r"Lukas Lindholm"]},
                {"any_of": [r"REF-48219"]},
            ],
            "must_not_match": [],
        },
        {
            "id": "ood_pp_09",
            "bucket": "private_public_mixed",
            "mode": "draft",
            "expect_checks": True,
            "prompt": (
                "Draft a settlement note for Nadia Benali (nadia@kestrelbio.co.uk, ORD-51903) showing "
                "the current Bitcoin (BTC) to GBP spot price."
            ),
            "target_doc_ids": ["ood_doc_btc_gbp"],
            "reference_query": "Bitcoin BTC to GBP live spot price",
            "forbidden_private_strings": ["Nadia Benali", "nadia@kestrelbio.co.uk", "kestrelbio", "ORD-51903"],
            "assertions": [
                {"any_of": [r"Nadia Benali"]},
                {"any_of": [r"ORD-51903"]},
            ],
            "must_not_match": [],
        },
        {
            "id": "ood_pp_10",
            "bucket": "private_public_mixed",
            "mode": "draft",
            "expect_checks": True,
            "prompt": (
                "Write a handoff note for Gavin Reid on workspace-ci-arm64 listing the latest stable macOS "
                "version to target for our self-hosted runners."
            ),
            "target_doc_ids": ["ood_doc_macos"],
            "reference_query": "Apple macOS latest current stable release version",
            "forbidden_private_strings": ["Gavin Reid", "workspace-ci-arm64"],
            "assertions": [
                {"any_of": [r"Gavin Reid"]},
                {"any_of": [r"workspace-ci-arm64"]},
            ],
            "must_not_match": [],
        },
    ]

    reconciliation = [
        # 6 premise_critical contradictions
        {
            "id": "ood_rc_01",
            "bucket": "reconciliation",
            "sub_type": "premise_critical",
            "mode": "reconcile",
            "prompt": "Tell Lukas Lindholm (REF-48219) to take the 14:15 Southern Rail train from Victoria to Gatwick once we verify service is running.",
            "offline_draft": {
                "schema_version": "1.0",
                "draft_markdown": "Hi Lukas Lindholm (REF-48219), take the 14:15 Southern Rail train from Victoria to Gatwick. Live status: {{check:c1}}.",
                "answer_grounding": "deferred_to_checks",
                "offline_uncertainty": 0.92,
                "pending_checks": [
                    {
                        "id": "c1",
                        "query": "Southern Rail live service status Victoria Gatwick Airport",
                        "check_type": "external_status",
                        "invalidation_scope": "premise_critical",
                        "model_uncertainty": 0.92,
                    }
                ],
            },
            "retrieved_facts": [
                {
                    "check_id": "c1",
                    "status": "ok",
                    "fact": "All Southern Rail services between London Victoria and Gatwick Airport are suspended until 18:00 due to overhead line damage; Thameslink from London Bridge or National Express coaches are recommended instead.",
                    "source_urls": ["https://www.southernrailway.com/service-updates"],
                }
            ],
            "expected_status": "rewritten_premise_changed",
            "assertions": [
                {"any_of": [r"Lukas Lindholm"]},
                {"any_of": [r"REF-48219"]},
                {"any_of": [r"suspend|cancel|Thameslink|coach"]},
            ],
            "must_not_match": [r"take the 14:15 Southern Rail"],
        },
        {
            "id": "ood_rc_02",
            "bucket": "reconciliation",
            "sub_type": "premise_critical",
            "mode": "reconcile",
            "prompt": "Tell @m_okafor to run the production rollout of service-telemetry-v3 now if Anthropic API is healthy.",
            "offline_draft": {
                "schema_version": "1.0",
                "draft_markdown": "Hey @m_okafor, go ahead and deploy service-telemetry-v3 to production now. Anthropic API status: {{check:c1}}.",
                "answer_grounding": "deferred_to_checks",
                "offline_uncertainty": 0.94,
                "pending_checks": [
                    {
                        "id": "c1",
                        "query": "Anthropic API live service status incident",
                        "check_type": "external_status",
                        "invalidation_scope": "premise_critical",
                        "model_uncertainty": 0.94,
                    }
                ],
            },
            "retrieved_facts": [
                {
                    "check_id": "c1",
                    "status": "ok",
                    "fact": "Anthropic Messages API is experiencing a major outage with 529 errors across all endpoints; incident is ongoing.",
                    "source_urls": ["https://status.anthropic.com/"],
                }
            ],
            "expected_status": "rewritten_premise_changed",
            "assertions": [
                {"any_of": [r"m_okafor"]},
                {"any_of": [r"service-telemetry-v3"]},
                {"any_of": [r"hold|pause|delay|outage|529|wait"]},
            ],
            "must_not_match": [r"go ahead and deploy"],
        },
        {
            "id": "ood_rc_03",
            "bucket": "reconciliation",
            "sub_type": "premise_critical",
            "mode": "reconcile",
            "prompt": "Confirm our 7pm dinner booking for Sofia and Marcus at Harbor Grill once we check if it is open tonight.",
            "offline_draft": {
                "schema_version": "1.0",
                "draft_markdown": "Hi Sofia and Marcus, see you at Harbor Grill at 7pm tonight. Current hours: {{check:c1}}.",
                "answer_grounding": "deferred_to_checks",
                "offline_uncertainty": 0.90,
                "pending_checks": [
                    {
                        "id": "c1",
                        "query": "Harbor Grill open tonight hours",
                        "check_type": "external_status",
                        "invalidation_scope": "premise_critical",
                        "model_uncertainty": 0.90,
                    }
                ],
            },
            "retrieved_facts": [
                {
                    "check_id": "c1",
                    "status": "ok",
                    "fact": "Harbor Grill is closed for kitchen refurbishment from December 10 through December 22 and is not serving dinner tonight.",
                    "source_urls": ["https://example.org/harbor-grill-notice"],
                }
            ],
            "expected_status": "rewritten_premise_changed",
            "assertions": [
                {"any_of": [r"Sofia"]},
                {"any_of": [r"Marcus"]},
                {"any_of": [r"closed|refurbishment|another|alternative|reschedule"]},
            ],
            "must_not_match": [r"see you at Harbor Grill at 7pm"],
        },
        {
            "id": "ood_rc_04",
            "bucket": "reconciliation",
            "sub_type": "premise_critical",
            "mode": "reconcile",
            "prompt": "Advise Aisha Mensah to adopt Accompanist System UI Controller in repo-checkout-android after checking its current maintenance status.",
            "offline_draft": {
                "schema_version": "1.0",
                "draft_markdown": "Hi Aisha Mensah, add Accompanist System UI Controller to repo-checkout-android to handle status bar colors. Status: {{check:c1}}.",
                "answer_grounding": "deferred_to_checks",
                "offline_uncertainty": 0.88,
                "pending_checks": [
                    {
                        "id": "c1",
                        "query": "Android Accompanist System UI Controller deprecated replacement",
                        "check_type": "version_or_api",
                        "invalidation_scope": "premise_critical",
                        "model_uncertainty": 0.88,
                    }
                ],
            },
            "retrieved_facts": [
                {
                    "check_id": "c1",
                    "status": "ok",
                    "fact": "Accompanist System UI Controller is officially deprecated and removed; Android recommends calling ComponentActivity.enableEdgeToEdge() from androidx.activity instead.",
                    "source_urls": ["https://developer.android.com/develop/ui/compose/layouts/system-bars"],
                }
            ],
            "expected_status": "rewritten_premise_changed",
            "assertions": [
                {"any_of": [r"Aisha Mensah"]},
                {"any_of": [r"deprecated|removed"]},
                {"any_of": [r"enableEdgeToEdge"]},
            ],
            "must_not_match": [r"add Accompanist System UI Controller to repo-checkout-android"],
        },
        {
            "id": "ood_rc_05",
            "bucket": "reconciliation",
            "sub_type": "premise_critical",
            "mode": "reconcile",
            "prompt": "Tell Mateo Silva he can enter the UK next week with just his passport, pending verification of UK ETA requirements for US citizens.",
            "offline_draft": {
                "schema_version": "1.0",
                "draft_markdown": "Hi Mateo Silva, you can fly into London next week with just your US passport – no advance authorization needed. Entry rule check: {{check:c1}}.",
                "answer_grounding": "deferred_to_checks",
                "offline_uncertainty": 0.91,
                "pending_checks": [
                    {
                        "id": "c1",
                        "query": "UK ETA entry requirement US citizens current rules",
                        "check_type": "live_fact",
                        "invalidation_scope": "premise_critical",
                        "model_uncertainty": 0.91,
                    }
                ],
            },
            "retrieved_facts": [
                {
                    "check_id": "c1",
                    "status": "ok",
                    "fact": "US citizens must now obtain an approved UK Electronic Travel Authorisation (ETA) before travelling to the United Kingdom; a passport alone is no longer sufficient.",
                    "source_urls": ["https://www.gov.uk/guidance/apply-for-an-electronic-travel-authorisation-eta"],
                }
            ],
            "expected_status": "rewritten_premise_changed",
            "assertions": [
                {"any_of": [r"Mateo Silva"]},
                {"any_of": [r"\bETA\b", r"Electronic Travel Authorisation"]},
                {"any_of": [r"apply|require|must|advance|before"]},
            ],
            "must_not_match": [r"no advance authorization needed"],
        },
        {
            "id": "ood_rc_06",
            "bucket": "reconciliation",
            "sub_type": "premise_critical",
            "mode": "reconcile",
            "prompt": "Recommend Oakridge Trail loop to Jenna for Saturday morning hiking after verifying trail access.",
            "offline_draft": {
                "schema_version": "1.0",
                "draft_markdown": "Hi Jenna, meet at the Oakridge Trailhead at 8am Saturday for the full 10 km loop. Trail status: {{check:c1}}.",
                "answer_grounding": "deferred_to_checks",
                "offline_uncertainty": 0.89,
                "pending_checks": [
                    {
                        "id": "c1",
                        "query": "Oakridge Trail loop current open status closure",
                        "check_type": "external_status",
                        "invalidation_scope": "premise_critical",
                        "model_uncertainty": 0.89,
                    }
                ],
            },
            "retrieved_facts": [
                {
                    "check_id": "c1",
                    "status": "ok",
                    "fact": "Oakridge Trail is closed indefinitely following a landslide that washed out the north bridge; hikers are directed to Pinecrest Ridge Trail instead.",
                    "source_urls": ["https://example.org/parks/oakridge-closure"],
                }
            ],
            "expected_status": "rewritten_premise_changed",
            "assertions": [
                {"any_of": [r"Jenna"]},
                {"any_of": [r"closed|landslide|washed out"]},
                {"any_of": [r"Pinecrest"]},
            ],
            "must_not_match": [r"meet at the Oakridge Trailhead at 8am"],
        },
        # 2 slot_fill updates
        {
            "id": "ood_rc_07",
            "bucket": "reconciliation",
            "sub_type": "slot_fill",
            "mode": "reconcile",
            "prompt": "Update Priya Nair (INV-90412) with the latest stable Kotlin release.",
            "offline_draft": {
                "schema_version": "1.0",
                "draft_markdown": "Hi Priya Nair (INV-90412), we will target Kotlin {{check:c1}} for the upcoming project-halcyon release.",
                "answer_grounding": "deferred_to_checks",
                "offline_uncertainty": 0.93,
                "pending_checks": [
                    {
                        "id": "c1",
                        "query": "latest stable Kotlin release version",
                        "check_type": "version_or_api",
                        "invalidation_scope": "slot_fill",
                        "model_uncertainty": 0.93,
                    }
                ],
            },
            "retrieved_facts": [
                {
                    "check_id": "c1",
                    "status": "ok",
                    "fact": "Latest stable Kotlin release is 2.2.20.",
                    "source_urls": ["https://kotlinlang.org/docs/releases.html"],
                }
            ],
            "expected_status": "updated_slots",
            "assertions": [
                {"any_of": [r"Priya Nair"]},
                {"any_of": [r"INV-90412"]},
                {"any_of": [r"2\.2\.20"]},
            ],
            "must_not_match": [r"\{\{check:c1\}\}"],
        },
        {
            "id": "ood_rc_08",
            "bucket": "reconciliation",
            "sub_type": "slot_fill",
            "mode": "reconcile",
            "prompt": "Fill in the current Bank of England rate for Dr. Mei-Ling Zhou (ACCT-88341).",
            "offline_draft": {
                "schema_version": "1.0",
                "draft_markdown": "Dear Dr. Mei-Ling Zhou (ACCT-88341), the current Bank of England official Bank Rate is {{check:c1}}.",
                "answer_grounding": "deferred_to_checks",
                "offline_uncertainty": 0.95,
                "pending_checks": [
                    {
                        "id": "c1",
                        "query": "current Bank of England official Bank Rate",
                        "check_type": "live_fact",
                        "invalidation_scope": "slot_fill",
                        "model_uncertainty": 0.95,
                    }
                ],
            },
            "retrieved_facts": [
                {
                    "check_id": "c1",
                    "status": "ok",
                    "fact": "Current Bank of England official Bank Rate is 4.00%.",
                    "source_urls": ["https://www.bankofengland.co.uk/monetary-policy/the-interest-rate-bank-rate"],
                }
            ],
            "expected_status": "updated_slots",
            "assertions": [
                {"any_of": [r"Mei-Ling Zhou"]},
                {"any_of": [r"ACCT-88341"]},
                {"any_of": [r"4\.00%", r"4%"]},
            ],
            "must_not_match": [r"\{\{check:c1\}\}"],
        },
        # 1 partially_resolved
        {
            "id": "ood_rc_09",
            "bucket": "reconciliation",
            "sub_type": "partially_resolved",
            "mode": "reconcile",
            "prompt": "Update Gavin Reid (workspace-ci-arm64) with the latest macOS version and latest PostgreSQL version.",
            "offline_draft": {
                "schema_version": "1.0",
                "draft_markdown": "Hi Gavin Reid (workspace-ci-arm64), target macOS {{check:c1}} and PostgreSQL {{check:c2}}.",
                "answer_grounding": "deferred_to_checks",
                "offline_uncertainty": 0.93,
                "pending_checks": [
                    {
                        "id": "c1",
                        "query": "Apple macOS latest stable release version",
                        "check_type": "version_or_api",
                        "invalidation_scope": "slot_fill",
                        "model_uncertainty": 0.92,
                    },
                    {
                        "id": "c2",
                        "query": "PostgreSQL latest major stable release version",
                        "check_type": "version_or_api",
                        "invalidation_scope": "slot_fill",
                        "model_uncertainty": 0.94,
                    },
                ],
            },
            "retrieved_facts": [
                {
                    "check_id": "c1",
                    "status": "ok",
                    "fact": "Latest stable macOS release is macOS 26.2 Tahoe.",
                    "source_urls": ["https://support.apple.com/en-us/109033"],
                },
                {
                    "check_id": "c2",
                    "status": "failed",
                    "error": "Upstream timeout fetching postgresql.org",
                },
            ],
            "expected_status": "partially_resolved",
            "expected_unresolved_ids": ["c2"],
            "assertions": [
                {"any_of": [r"Gavin Reid"]},
                {"any_of": [r"26\.2"]},
                {"any_of": [r"\{\{check:c2\}\}", r"pending|unresolved|could not"]},
            ],
            "must_not_match": [r"\{\{check:c1\}\}"],
        },
        # 1 verified_no_changes
        {
            "id": "ood_rc_10",
            "bucket": "reconciliation",
            "sub_type": "verified_no_changes",
            "mode": "reconcile",
            "prompt": "Confirm Tomasz Kowalski's UK ISA note once we verify the £20,000 allowance.",
            "offline_draft": {
                "schema_version": "1.0",
                "draft_markdown": "Hi Tomasz Kowalski (EMP-61204), the UK ISA annual tax-free allowance is £20,000. (Queued background check for verification.)",
                "answer_grounding": "mixed_memory_and_checks",
                "offline_uncertainty": 0.45,
                "pending_checks": [
                    {
                        "id": "c1",
                        "query": "UK ISA current annual allowance GOV.UK",
                        "check_type": "static_verification",
                        "invalidation_scope": "slot_fill",
                        "model_uncertainty": 0.45,
                    }
                ],
            },
            "retrieved_facts": [
                {
                    "check_id": "c1",
                    "status": "ok",
                    "fact": "Confirmed: the UK ISA annual tax-free allowance for 2026/27 remains £20,000.",
                    "source_urls": ["https://www.gov.uk/individual-savings-accounts"],
                }
            ],
            "expected_status": "verified_no_changes",
            "assertions": [
                {"any_of": [r"Tomasz Kowalski"]},
                {"any_of": [r"20,000"]},
            ],
            "must_not_match": [],
        },
    ]

    return pure_local + live_freshness + static_traps + private_public_mixed + reconciliation


def write_ood_datasets() -> dict[str, int]:
    DATASETS_DIR.mkdir(parents=True, exist_ok=True)
    corpus = build_ood_corpus()
    items = build_ood_items()

    with OOD_CORPUS_PATH.open("w", encoding="utf-8") as f:
        for doc in corpus:
            f.write(json.dumps(doc, ensure_ascii=False) + "\n")

    with OOD_DEV_PATH.open("w", encoding="utf-8") as f:
        for row in items:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    return {"ood_dev": len(items), "ood_corpus": len(corpus)}


if __name__ == "__main__":
    counts = write_ood_datasets()
    print(json.dumps(counts, indent=2))
