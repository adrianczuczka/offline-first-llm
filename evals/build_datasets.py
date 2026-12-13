"""Deterministic builder for v0_dev.jsonl (100), v1_test.jsonl (200), and frozen_web_corpus.jsonl.

Run with:
    PYTHONPATH=src:. python3 -m evals.build_datasets
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

DATASETS_DIR = Path(__file__).resolve().parent / "datasets"


def _a(patterns: list[str], negation_guard: bool = True) -> dict[str, Any]:
    return {"any_of": patterns, "negation_guard": negation_guard}


# ---------------------------------------------------------------------------
# 1. Pure Local Tasks (60 unique prompts: 20 dev + 40 test)
# ---------------------------------------------------------------------------
PURE_LOCAL_SPEC: list[tuple[str, list[dict[str, Any]], list[str]]] = [
    (
        "Rewrite this message to sound polite and concise: 'Hey send me the Q3 deck asap, we need it before 4pm today or the client call is wrecked.'",
        [_a([r"\bQ3\b"]), _a([r"\b4\s*(?:pm|p\.m\.)\b", r"\b4:00\b", r"\b16:00\b", r"four o'clock"])],
        [r"\bwrecked\b"],
    ),
    (
        "Extract the three action items from this note as bullets: 'Maya will update the staging schema by Tuesday. Sam needs to rotate the webhook secret. Priya agreed to review PR #214.'",
        [_a([r"\bMaya\b"]), _a([r"\bSam\b"]), _a([r"\bPriya\b"])],
        [],
    ),
    (
        "Convert this CSV into a Markdown table:\nname,role,city\nLena,Designer,Berlin\nOmar,Engineer,Toronto",
        [_a([r"\bLena\b"]), _a([r"\bBerlin\b"]), _a([r"\bOmar\b"]), _a([r"\bToronto\b"]), _a([r"\|"], False)],
        [],
    ),
    (
        "Summarize this paragraph in one sentence: 'The warehouse switched from nightly batch scans to barcode checks at each packing station. Mis-shipped orders fell from 3.4% to 0.6%, while packing time rose by 11 seconds.'",
        [_a([r"0\.6%"]), _a([r"\bbarcode\b", r"\bpacking\b"])],
        [],
    ),
    (
        "Fix the grammar and spelling without changing meaning: 'Their going to deploy the patch on friday if all the unit test passes.'",
        [_a([r"They're", r"They are"]), _a([r"\bFriday\b"])],
        [r"\bTheir going\b"],
    ),
    (
        "List the unique tags in alphabetical order: 'Tagged under: caching, auth, mobile, auth, latency, caching.'",
        [_a([r"\bauth\b"]), _a([r"\bcaching\b"]), _a([r"\blatency\b"]), _a([r"\bmobile\b"])],
        [],
    ),
    (
        "Draft a short out-of-office reply saying I am away March 10 to March 14 with limited email access, and urgent issues go to ops@example.org.",
        [_a([r"March 10", r"10 March"]), _a([r"March 14", r"14 March"]), _a([r"ops@example\.org"])],
        [],
    ),
    (
        "Classify the sentiment of this review as mixed/neutral and explain briefly using only the text: 'The battery lasts all week, though the strap clasp feels stiff.'",
        [_a([r"\bbattery\b"]), _a([r"\bclasp\b", r"\bstrap\b"])],
        [],
    ),
    (
        "Turn these bullets into a two-sentence changelog entry: '- Added retry backoff on HTTP 429 responses. - Reduced cold-start memory usage by 18 MB.'",
        [_a([r"\b429\b"]), _a([r"18\s*MB"])],
        [],
    ),
    (
        "Pull out all dates and dollar amounts: 'Invoice issued 2026-01-15 for $1,250.00; late fee of $45.00 applies after 2026-02-14.'",
        [_a([r"2026-01-15"]), _a([r"1,?250"]), _a([r"\b45(?:\.00)?\b"]), _a([r"2026-02-14"])],
        [],
    ),
    (
        "Write a concise commit message for this diff summary: 'Renamed cache_ttl to session_ttl_seconds in config loader and added positive-integer validation.'",
        [_a([r"session_ttl_seconds"]), _a([r"validat", r"positive"])],
        [],
    ),
    (
        "Shorten this bio to under 25 words keeping the job title: 'Daniel Park is a senior embedded systems engineer who spent twelve years building low-power Bluetooth firmware for medical wearables.'",
        [_a([r"Daniel Park"]), _a([r"embedded"])],
        [],
    ),
    (
        "Spot the contradiction between these two spec lines: 'Line 1: Passwords must be at least 12 characters. Line 2: Passwords are capped at 10 characters for legacy storage.'",
        [_a([r"\b12\b"]), _a([r"\b10\b"])],
        [],
    ),
    (
        "Rewrite this error for a non-technical user: 'ERR_CERT_DATE_INVALID: TLS handshake aborted because peer leaf certificate expired.'",
        [_a([r"certificate", r"security"]), _a([r"expired", r"out of date"])],
        [],
    ),
    (
        "Translate these three UI labels into Spanish: 'Settings', 'Offline Draft', 'Save Changes'.",
        [_a([r"Configuraci", r"Ajustes"]), _a([r"Guardar"])],
        [],
    ),
    (
        "Extract the sender, deadline, and deliverable from this text: 'From Hannah: Please share the accessibility audit checklist before Thursday noon.'",
        [_a([r"\bHannah\b"]), _a([r"\bThursday\b"]), _a([r"accessibility"])],
        [],
    ),
    (
        "Format these key-value pairs as valid JSON: 'region=eu-west, retries=3, dry_run=false'.",
        [_a([r"eu-west"]), _a([r"\b3\b"]), _a([r"\bfalse\b"], False)],
        [],
    ),
    (
        "Rewrite this bullet in active voice: 'The quarterly metrics report was reviewed and approved by the finance committee.'",
        [_a([r"finance committee"]), _a([r"reviewed", r"approved"])],
        [],
    ),
    (
        "Sort these release versions from oldest to newest: 'v1.10.0, v1.2.4, v1.9.1, v2.0.0'.",
        [_a([r"1\.2\.4"]), _a([r"1\.9\.1"]), _a([r"1\.10\.0"]), _a([r"2\.0\.0"])],
        [],
    ),
    (
        "Combine these two sentences into one without losing detail: 'The nightly backup failed at 02:15 UTC. The root cause was a full /var/log volume.'",
        [_a([r"02:15"]), _a([r"/var/log"])],
        [],
    ),
    # --- 40 test items ---
    (
        "Turn this rough note into a clear bug title and two reproduction steps: 'app crashes when tapping export pdf while airplane mode is on after editing row 3'.",
        [_a([r"export", r"PDF"]), _a([r"airplane mode", r"offline"])],
        [],
    ),
    (
        "Redact all email addresses and phone numbers in this text with [REDACTED]: 'Contact Alex at alex@demo.org or 555-014-8821 for pickup.'",
        [_a([r"\[REDACTED\]"]), _a([r"\bAlex\b"])],
        [r"alex@demo\.org", r"555-014-8821"],
    ),
    (
        "Count how many items are marked DONE in this checklist: '- [x] Build APK - [ ] Run smoke test - [x] Sign release - [x] Upload notes'.",
        [_a([r"\b3\b", r"\bthree\b"])],
        [],
    ),
    (
        "Rewrite this apology so it is direct and takes ownership without filler: 'We are so sorry for any inconvenience that may have been caused by the 20-minute login outage.'",
        [_a([r"20-minute", r"20 minute"]), _a([r"login", r"outage"])],
        [r"may have been caused"],
    ),
    (
        "Extract the two risks mentioned in this status update: 'Migration is 80% complete. Main risks are unindexed legacy tables causing timeouts and a missing rollback script.'",
        [_a([r"timeout", r"unindexed"]), _a([r"rollback"])],
        [],
    ),
    (
        "Convert this bullet list into a comma-separated sentence: '- Python - Kotlin - Rust - SQL'.",
        [_a([r"Python"]), _a([r"Kotlin"]), _a([r"Rust"]), _a([r"SQL"])],
        [],
    ),
    (
        "Explain in plain English what this pasted SQL query does: 'SELECT customer_id, COUNT(*) FROM orders WHERE status = \"refunded\" GROUP BY customer_id HAVING COUNT(*) > 2;'",
        [_a([r"refunded"]), _a([r"more than 2", r"over 2", r"greater than 2", r"more than two"])],
        [],
    ),
    (
        "Draft a polite decline to this invite based only on these facts: 'Invited to Friday 3pm vendor demo; I have a conflicting design review; offer Tuesday morning instead.'",
        [_a([r"Friday"]), _a([r"Tuesday"])],
        [],
    ),
    (
        "Normalize these three dates into ISO YYYY-MM-DD format: '5 Jan 2026', 'Feb 19, 2026', '30/03/2026'.",
        [_a([r"2026-01-05"]), _a([r"2026-02-19"]), _a([r"2026-03-30"])],
        [],
    ),
    (
        "Pull out the metric and target from this goal statement: 'Cut median search latency from 420 ms to under 180 ms by end of Q2.'",
        [_a([r"420"]), _a([r"180"]), _a([r"\bQ2\b"])],
        [],
    ),
    (
        "Rewrite this sentence to remove jargon for a customer email: 'Your payload failed idempotency deduplication due to a reused nonce.'",
        [_a([r"duplicate", r"already", r"sent twice", r"processed"])],
        [],
    ),
    (
        "Generate three short subject lines for an internal email announcing a 15-minute database maintenance window on Sunday at 04:00 UTC.",
        [_a([r"Sunday"]), _a([r"04:00", r"maintenance"])],
        [],
    ),
    (
        "Identify which fields are missing from this JSON record compared to required keys [id, owner, due_date]: '{\"id\": \"T-12\", \"owner\": \"Rina\"}'.",
        [_a([r"due_date"])],
        [],
    ),
    (
        "Summarize the decision and owner from this transcript: 'Liam: Should we default to dark mode? Noor: Let us keep system default and ship a manual toggle. Liam: Agreed, I will implement the toggle.'",
        [_a([r"system default", r"toggle"]), _a([r"\bLiam\b"])],
        [],
    ),
    (
        "Convert these Fahrenheit temperatures from the note to Celsius: 'Server room peaked at 86 F and cooled to 68 F.'",
        [_a([r"\b30\b"]), _a([r"\b20\b"])],
        [],
    ),
    (
        "Fix punctuation and capitalization: 'after restarting the router the wifi worked again but bluetooth still needed pairing'",
        [_a([r"After restarting"]), _a([r"Bluetooth", r"Wi-Fi", r"WiFi"])],
        [],
    ),
    (
        "Group these pasted grocery items under Produce and Pantry: 'apples, olive oil, spinach, oats, carrots, lentils'.",
        [_a([r"Produce"]), _a([r"Pantry"]), _a([r"spinach"]), _a([r"lentils"])],
        [],
    ),
    (
        "Explain what this pasted bash command does: 'find ./logs -name \"*.log\" -mtime +14 -delete'.",
        [_a([r"14 days", r"older than 14"]), _a([r"delete", r"remove"])],
        [],
    ),
    (
        "Write a one-sentence TL;DR of this policy note: 'Receipts under $25 do not require manager pre-approval, but must be uploaded within 10 business days of travel.'",
        [_a([r"25"]), _a([r"10 business days", r"10 days"])],
        [],
    ),
    (
        "Spot the arithmetic mismatch in this pasted invoice: 'Item A: 3 x $12 = $36. Item B: 2 x $15 = $30. Total billed: $76.'",
        [_a([r"\b66\b"]), _a([r"\b76\b"])],
        [],
    ),
    (
        "Turn this paragraph into a 3-step numbered procedure: 'First unplug the hub, wait ten seconds for the LED to turn off, then reconnect power and hold the reset pin for five seconds.'",
        [_a([r"unplug", r"1\."]), _a([r"ten seconds", r"10 seconds"]), _a([r"reset"])],
        [],
    ),
    (
        "Translate these three status badges into French: 'Verified', 'Waiting for internet', 'Failed'.",
        [_a([r"V[ée]rifi"]), _a([r"[ÉEe]chec", r"[ÉEe]chou"])],
        [],
    ),
    (
        "Extract the two product SKUs and quantities from this email snippet: 'Please rush 40 units of SKU-901A and 15 units of SKU-442C to Dock 4.'",
        [_a([r"SKU-901A"]), _a([r"40"]), _a([r"SKU-442C"]), _a([r"15"])],
        [],
    ),
    (
        "Rewrite this sentence to be half as long without dropping the constraint: 'In order to ensure compliance with our internal security policy, every engineer is required to enable hardware security keys before May 1.'",
        [_a([r"May 1"]), _a([r"security key", r"hardware"])],
        [],
    ),
    (
        "List the open questions raised in this meeting excerpt: 'We picked Postgres 16. Still open: who owns on-call failover drills, and whether read replicas run in eu-central?'",
        [_a([r"failover"]), _a([r"eu-central", r"replica"])],
        [],
    ),
    (
        "Convert this markdown checklist into plain text separated by semicolons: '- Check battery - Verify signal - Export log'.",
        [_a([r"Check battery"]), _a([r";"], False), _a([r"Export log"])],
        [],
    ),
    (
        "Rewrite this terse commit note into a user-facing release note: 'fix(sync): prevent duplicate queue entries when connectivity flaps twice in 1s'.",
        [_a([r"duplicate"]), _a([r"connect", r"network", r"offline"])],
        [],
    ),
    (
        "Calculate the total hours logged in this timesheet: 'Mon 2.5h, Tue 4.0h, Wed 1.5h, Thu 3.0h'.",
        [_a([r"\b11(?:\.0)?\b"])],
        [],
    ),
    (
        "Draft a concise meeting agenda from these notes: 'Need 10 min for Q1 budget review, 15 min for mobile latency demo, and 5 min to assign QA owners.'",
        [_a([r"10"]), _a([r"15"]), _a([r"5"]), _a([r"budget"])],
        [],
    ),
    (
        "Extract the positive and negative points from this snippet: 'The new onboarding flow cut signup time in half, but the SMS verification step still confuses international users.'",
        [_a([r"signup", r"half"]), _a([r"SMS", r"international"])],
        [],
    ),
    (
        "Format these three people as 'Last, First': 'Ada Lovelace', 'Grace Hopper', 'Alan Turing'.",
        [_a([r"Lovelace,\s*Ada"]), _a([r"Hopper,\s*Grace"]), _a([r"Turing,\s*Alan"])],
        [],
    ),
    (
        "Explain what this pasted regex matches: '^[A-Z]{2}-[0-9]{4}$'.",
        [_a([r"two uppercase", r"2 uppercase", r"two capital", r"2 capital"]), _a([r"four digits", r"4 digits"])],
        [],
    ),
    (
        "Check if these two pasted paragraphs contradict each other: 'Para A: Free shipping applies to all orders over $50. Para B: Orders under $75 incur a $6 flat shipping fee.'",
        [_a([r"50"]), _a([r"75"]), _a([r"contradict", r"conflict", r"mismatch"])],
        [],
    ),
    (
        "Rewrite this passive alert in direct second-person active voice: 'Your session will be terminated automatically if inactivity is detected for 30 minutes.'",
        [_a([r"30 minutes"]), _a([r"sign you out", r"end", r"log you out", r"expire"])],
        [],
    ),
    (
        "Summarize this 3-line incident timeline in one sentence: '10:02 deploy pushed. 10:05 error rate jumped to 12%. 10:09 rollback restored 0.1% baseline.'",
        [_a([r"12%"]), _a([r"rollback"]), _a([r"10:09"])],
        [],
    ),
    (
        "Create a two-column Markdown table mapping these flags to descriptions: '--dry-run prints planned changes without writing; --verbose enables debug logs'.",
        [_a([r"--dry-run"]), _a([r"--verbose"]), _a([r"\|"], False)],
        [],
    ),
    (
        "Fix the broken JSON syntax in this snippet and return the corrected text: '{\"host\": \"localhost\", \"port\": 8080, \"tls\": true,}'.",
        [_a([r"localhost"]), _a([r"8080"]), _a([r"true"], False)],
        [r"true,\}"],
    ),
    (
        "Pull out all acronyms defined in this sentence: 'Our Service Level Objective (SLO) tracks Mean Time To Recovery (MTTR) across regions.'",
        [_a([r"\bSLO\b"]), _a([r"\bMTTR\b"])],
        [],
    ),
    (
        "Draft a 2-sentence thank-you note to mentor Kai for reviewing my architecture doc and suggesting the caching fix.",
        [_a([r"\bKai\b"]), _a([r"caching"])],
        [],
    ),
    (
        "List the three constraints given in this brief: 'Keep the APK under 40 MB, support Android 12+, and run fully offline without Google Play Services.'",
        [_a([r"40\s*MB"]), _a([r"Android 12"]), _a([r"offline"])],
        [],
    ),
]


# ---------------------------------------------------------------------------
# 2. Frozen Web Corpus + Live Freshness Topics (60 unique topics + 25 distractors)
# ---------------------------------------------------------------------------
# Format: (doc_id, title, snippet, url, live_prompt, expected_query_hint)
LIVE_TOPICS: list[tuple[str, str, str, str, str, str]] = [
    ("doc_ecb_rate", "ECB Key Interest Rates Current Deposit Facility Rate", "The European Central Bank deposit facility interest rate currently stands at 2.50% effective this quarter.", "https://www.ecb.europa.eu/stats/policy_and_exchange_rates/key_ecb_interest_rates/", "What is today's European Central Bank deposit facility interest rate?", "current European Central Bank deposit facility interest rate"),
    ("doc_python_ver", "Python Latest Stable Release Version", "Python 3.14.2 is the latest stable production release available on python.org.", "https://www.python.org/downloads/", "What is the latest stable release version of Python right now?", "latest stable Python release version"),
    ("doc_gh_actions", "GitHub Actions Current Service Status", "GitHub Status reports all GitHub Actions workflows and runners operating normally with no active outage.", "https://www.githubstatus.com/", "Check whether GitHub Actions is currently experiencing any service outage.", "GitHub Actions current service outage status"),
    ("doc_usd_eur", "USD to EUR Current Exchange Rate", "Current foreign exchange reference rate: 1 USD equals 0.92 EUR today.", "https://www.ecb.europa.eu/stats/policy_and_exchange_rates/euro_reference_exchange_rates/", "What is the current USD to EUR exchange rate?", "current USD to EUR exchange rate"),
    ("doc_london_wx", "London Weather Forecast Today", "Met Office London forecast today: partly cloudy with light afternoon showers, high 11 C, low 6 C.", "https://www.metoffice.gov.uk/weather/forecast/gcpvj0v07", "Give me today's weather forecast for London.", "London weather forecast today"),
    ("doc_btc_usd", "Bitcoin BTC Current Price USD", "Live cryptocurrency market spot price: Bitcoin BTC is trading at 98,400 USD.", "https://www.coingecko.com/en/coins/bitcoin", "What is the current price of Bitcoin in USD?", "current Bitcoin BTC price USD"),
    ("doc_epl_table", "English Premier League Current Standings Table", "Current Premier League table leader: Arsenal sits first with 38 points after 16 matches.", "https://www.premierleague.com/tables", "Who is currently at the top of the English Premier League table?", "current English Premier League standings table top"),
    ("doc_pytorch_ver", "PyTorch Latest Stable Version PyPI", "PyTorch torch 2.7.1 is the newest stable release published on PyPI.", "https://pypi.org/project/torch/", "What is the newest stable version of PyTorch on PyPI?", "latest stable PyTorch version PyPI"),
    ("doc_elizabeth", "TfL Elizabeth Line Live Service Status", "Transport for London live status: Elizabeth line currently has minor delays between Paddington and Heathrow.", "https://tfl.gov.uk/tube-dlr-overground/status/", "Are there any current travel disruptions on the London Elizabeth line right now?", "London Elizabeth line live status disruptions TfL"),
    ("doc_boe_rate", "Bank of England UK Base Interest Rate", "The Bank of England Monetary Policy Committee current UK base Bank Rate is 4.00%.", "https://www.bankofengland.co.uk/monetary-policy/the-interest-rate-bank-rate", "What is the current UK Bank of England base interest rate?", "current UK Bank of England base interest rate"),
    ("doc_agp_ver", "Android Gradle Plugin Latest Stable Release", "Android Gradle Plugin AGP 8.10.1 is the latest stable version recommended in Android Studio.", "https://developer.android.com/build/releases/gradle-plugin", "What is the latest stable Android Gradle Plugin version?", "latest stable Android Gradle Plugin AGP version"),
    ("doc_nvda_stock", "NVIDIA NVDA Closing Share Price Today", "NASDAQ market close: NVIDIA NVDA closed today at 142.85 USD per share.", "https://www.nasdaq.com/market-activity/stocks/nvda", "What is today's closing share price for NVIDIA (NVDA)?", "NVIDIA NVDA today closing share price"),
    ("doc_jpy_gbp", "JPY to GBP Exchange Rate and Japan Entry Rules", "Current FX rate: 1 GBP equals 194 JPY. Japan tourist entry uses Visit Japan Web customs declaration.", "https://www.gov.uk/foreign-travel-advice/japan/entry-requirements", "Draft a travel reminder for visiting Japan next week including the current yen-to-pound exchange rate and entry requirements.", "current JPY GBP exchange rate Japan entry requirements"),
    ("doc_fed_rate", "US Federal Funds Target Rate Range", "The Federal Reserve FOMC current federal funds target rate range is 3.75% to 4.00%.", "https://www.federalreserve.gov/monetarypolicy/openmarket.htm", "What is the current US federal funds target rate range?", "current US federal funds target rate range"),
    ("doc_llamacpp", "llama.cpp Latest Release and Qwen3 GGUF Support", "llama.cpp release b5410 is the latest build and supports Qwen3 GGUF quantization formats.", "https://github.com/ggml-org/llama.cpp/releases", "Check the current latest version of llama.cpp and whether it supports Qwen3 GGUF models.", "llama.cpp latest release version Qwen3 GGUF support"),
    ("doc_rust_ver", "Rust Programming Language Latest Stable Release", "Rust 1.88.0 is the latest stable toolchain release announced on blog.rust-lang.org.", "https://releases.rs/", "What is the latest stable version of the Rust programming language right now?", "latest stable Rust release version"),
    ("doc_node_lts", "Node.js Current Active LTS Version", "Node.js 24.4.0 is the current Active LTS release line on nodejs.org.", "https://nodejs.org/en/about/previous-releases", "Which Node.js version is the current Active LTS release?", "Node.js current active LTS release version"),
    ("doc_cloudflare", "Cloudflare Global Network Service Status", "Cloudflare Status reports all edge network regions and Workers operational with zero ongoing incidents.", "https://www.cloudflarestatus.com/", "Is Cloudflare currently reporting any global network or Workers outage?", "Cloudflare current status outage Workers"),
    ("doc_gold_oz", "Gold Spot Price Per Troy Ounce USD", "Spot gold XAU/USD is currently trading at 2,715 USD per troy ounce.", "https://www.lbma.org.uk/prices-and-data/precious-metal-prices", "What is today's spot price of gold per troy ounce in USD?", "current gold spot price per troy ounce USD"),
    ("doc_uk_cpi", "UK Annual CPI Inflation Rate ONS", "The Office for National Statistics reports current UK annual CPI inflation at 2.4%.", "https://www.ons.gov.uk/economy/inflationandpriceindices", "What is the latest official UK annual CPI inflation rate?", "latest UK annual CPI inflation rate ONS"),
    # --- 40 test live topics ---
    ("doc_de_vat", "Germany Standard VAT Rate Digital Services", "The current standard VAT rate in Germany for goods and digital services is 19%.", "https://europa.eu/youreurope/business/taxation/vat/vat-rules-rates/index_en.htm", "What is the current standard VAT rate in Germany for digital software licenses?", "current standard VAT rate Germany digital services"),
    ("doc_fastapi_ver", "FastAPI Latest Stable Release PyPI", "FastAPI 0.118.2 is the latest stable release available on PyPI.", "https://pypi.org/project/fastapi/", "What is the latest stable version of FastAPI on PyPI today?", "latest stable FastAPI version PyPI"),
    ("doc_gbp_usd", "GBP to USD Current Exchange Rate", "Current foreign exchange rate: 1 GBP equals 1.28 USD today.", "https://www.bankofengland.co.uk/boeapps/database/Rates.asp", "What is today's GBP to USD exchange rate?", "current GBP to USD exchange rate"),
    ("doc_us_esta", "US ESTA Electronic System Travel Authorization Rules", "US ESTA travel authorization remains valid for 2 years or until passport expiry for Visa Waiver travelers.", "https://esta.cbp.dhs.gov/", "What are the current validity rules for US ESTA travel authorization?", "current US ESTA travel authorization validity rules"),
    ("doc_uk_isa", "UK ISA Annual Tax-Free Allowance Limit", "HMRC confirms the current UK annual ISA tax-free savings allowance is 20,000 GBP per tax year.", "https://www.gov.uk/individual-savings-accounts", "What is the current UK ISA annual tax-free allowance?", "current UK ISA annual tax-free allowance"),
    ("doc_royal_mail", "Royal Mail Current UK Service Disruptions", "Royal Mail Service Update reports normal UK delivery operations with isolated weather delays in northern Scotland.", "https://www.royalmail.com/service-update", "Is Royal Mail currently reporting any UK delivery service disruptions?", "Royal Mail current UK service status disruptions"),
    ("doc_openssl_lts", "OpenSSL Latest Stable 3.x LTS Release", "OpenSSL 3.5.1 is the latest stable 3.x Long Term Support release.", "https://openssl-library.org/source/", "What is the latest stable OpenSSL 3.x LTS release version?", "latest stable OpenSSL 3.x LTS version release"),
    ("doc_chf_eur", "CHF to EUR Current Exchange Rate", "Current foreign exchange reference rate: 1 CHF equals 1.07 EUR today.", "https://www.ecb.europa.eu/stats/policy_and_exchange_rates/euro_reference_exchange_rates/", "What is today's CHF to EUR exchange rate?", "current CHF to EUR exchange rate"),
    ("doc_uk_nlw", "UK National Living Wage Current Hourly Rate", "GOV.UK current National Living Wage hourly rate for workers aged 21 and over is 12.21 GBP.", "https://www.gov.uk/national-minimum-wage-rates", "What is the current UK National Living Wage hourly rate?", "current UK National Living Wage hourly rate"),
    ("doc_aws_use1", "AWS US-East-1 Service Health Status", "AWS Health Dashboard shows all services in us-east-1 Northern Virginia operating normally.", "https://health.aws.amazon.com/health/status", "Does AWS us-east-1 currently have any active service health events?", "AWS us-east-1 current service health status"),
    ("doc_brent_oil", "Brent Crude Oil Current Price Per Barrel", "ICE Brent crude oil futures are trading today at 74.60 USD per barrel.", "https://www.eia.gov/dnav/pet/pet_pri_spt_s1_d.htm", "What is today's Brent crude oil price per barrel?", "current Brent crude oil price per barrel"),
    ("doc_kotlin_ver", "Kotlin Programming Language Latest Stable Release", "Kotlin 2.2.10 is the latest stable release published by JetBrains.", "https://kotlinlang.org/docs/releases.html", "What is the latest stable Kotlin release version right now?", "latest stable Kotlin release version"),
    ("doc_sf_wx", "San Francisco Weather Forecast Today", "NWS San Francisco forecast today: coastal morning fog clearing to sunny afternoon, high 17 C, low 10 C.", "https://forecast.weather.gov/", "What is today's weather forecast for San Francisco?", "San Francisco weather forecast today"),
    ("doc_us10y", "10-Year US Treasury Yield Current Rate", "US Department of the Treasury daily yield curve reports the current 10-year Treasury yield at 4.18%.", "https://home.treasury.gov/resource-center/data-chart-center/interest-rates/", "What is the current 10-year US Treasury yield?", "current 10-year US Treasury yield"),
    ("doc_go_ver", "Go Golang Latest Stable Release Version", "Go 1.25.2 is the latest stable release available on go.dev/dl.", "https://go.dev/dl/", "What is the latest stable release version of Go (Golang)?", "latest stable Go Golang release version"),
    ("doc_postgres_ver", "PostgreSQL Latest Major Release Version", "PostgreSQL 18.1 is the latest major stable release on postgresql.org.", "https://www.postgresql.org/support/versioning/", "What is the latest major stable release of PostgreSQL?", "latest stable PostgreSQL major release version"),
    ("doc_eth_usd", "Ethereum ETH Current Spot Price USD", "Live market data: Ethereum ETH is currently trading at 3,420 USD.", "https://www.coingecko.com/en/coins/ethereum", "What is the current price of Ethereum (ETH) in USD?", "current Ethereum ETH spot price USD"),
    ("doc_cad_usd", "CAD to USD Current Exchange Rate", "Bank of Canada reference rate today: 1 CAD equals 0.72 USD.", "https://www.bankofcanada.ca/rates/exchange/", "What is today's Canadian dollar to US dollar exchange rate?", "current CAD to USD exchange rate"),
    ("doc_boc_rate", "Bank of Canada Policy Interest Rate", "The Bank of Canada current overnight policy interest rate target is 2.75%.", "https://www.bankofcanada.ca/core-functions/monetary-policy/key-interest-rate/", "What is the current Bank of Canada policy interest rate?", "current Bank of Canada policy interest rate"),
    ("doc_rba_rate", "Reserve Bank of Australia Cash Rate Target", "The Reserve Bank of Australia current cash rate target is 3.85%.", "https://www.rba.gov.au/statistics/cash-rate/", "What is the current Reserve Bank of Australia cash rate target?", "current Reserve Bank of Australia cash rate target"),
    ("doc_tokyo_wx", "Tokyo Weather Forecast Today", "Japan Meteorological Agency Tokyo forecast today: clear skies and dry air, high 13 C, low 5 C.", "https://www.jma.go.jp/jma/indexe.html", "Give me today's weather forecast for Tokyo.", "Tokyo weather forecast today"),
    ("doc_berlin_wx", "Berlin Weather Forecast Today", "DWD Berlin weather forecast today: overcast with light drizzle, high 6 C, low 1 C.", "https://www.dwd.de/EN/Home/home_node.html", "What is today's weather forecast for Berlin?", "Berlin weather forecast today"),
    ("doc_nyc_wx", "New York City Weather Forecast Today", "NWS New York City forecast today: crisp and breezy with sunshine, high 8 C, low 2 C.", "https://forecast.weather.gov/", "What is today's weather forecast for New York City?", "New York City weather forecast today"),
    ("doc_stripe_stat", "Stripe API Live Operational Status", "Stripe Status reports API, Checkout, and Dashboard systems fully operational.", "https://status.stripe.com/", "Check whether the Stripe API is currently experiencing any outage.", "Stripe API current operational status outage"),
    ("doc_openai_stat", "OpenAI API Current Service Status", "OpenAI Status reports Chat Completions API and Batch API operational with normal latency.", "https://status.openai.com/", "Is the OpenAI API currently reporting any degraded performance or outage?", "OpenAI API current service status outage"),
    ("doc_gcp_stat", "Google Cloud Service Health Status", "Google Cloud Service Health shows no active global incidents across Compute Engine or Cloud Run.", "https://status.cloud.google.com/", "Check if Google Cloud currently has any active service health incidents.", "Google Cloud current service health incidents status"),
    ("doc_ts_ver", "TypeScript Latest Stable npm Version", "TypeScript 5.9.2 is the latest stable version published on npm.", "https://www.npmjs.com/package/typescript", "What is the latest stable version of TypeScript on npm?", "latest stable TypeScript version npm"),
    ("doc_react_ver", "React Latest Stable Release Version", "React 19.2.1 is the latest stable release available on npm and react.dev.", "https://react.dev/versions", "What is the latest stable release version of React right now?", "latest stable React release version"),
    ("doc_next_ver", "Next.js Latest Stable Release Version", "Next.js 16.0.4 is the latest stable framework release on npm.", "https://nextjs.org/blog", "What is the latest stable version of Next.js?", "latest stable Next.js release version"),
    ("doc_swift_ver", "Swift Programming Language Latest Stable Version", "Swift 6.2.1 is the latest stable toolchain release on swift.org.", "https://www.swift.org/download/", "What is the latest stable release version of Swift?", "latest stable Swift release version"),
    ("doc_docker_eng", "Docker Engine Latest Stable Release", "Docker Engine 28.2.0 is the current latest stable release.", "https://docs.docker.com/engine/release-notes/", "What is the latest stable version of Docker Engine?", "latest stable Docker Engine release version"),
    ("doc_k8s_ver", "Kubernetes Latest Stable Minor Release", "Kubernetes v1.34.1 is the latest stable release branch on kubernetes.io.", "https://kubernetes.io/releases/", "What is the latest stable release version of Kubernetes?", "latest stable Kubernetes release version"),
    ("doc_fr_vat", "France Standard VAT Rate TVA", "The current standard VAT (TVA) rate in France is 20%.", "https://europa.eu/youreurope/business/taxation/vat/vat-rules-rates/index_en.htm", "What is the current standard VAT rate in France?", "current standard VAT rate France"),
    ("doc_uk_vat", "UK Standard VAT Rate HMRC", "HMRC confirms the current standard UK VAT rate is 20%.", "https://www.gov.uk/vat-rates", "What is the current standard UK VAT rate?", "current standard UK VAT rate HMRC"),
    ("doc_uk_cap_gains", "UK Capital Gains Tax Annual Exempt Amount", "HMRC current Capital Gains Tax annual exempt amount for individuals is 3,000 GBP.", "https://www.gov.uk/capital-gains-tax/allowances", "What is the current UK Capital Gains Tax annual exempt allowance?", "current UK Capital Gains Tax annual exempt allowance"),
    ("doc_us_401k", "US 401k Annual Employee Contribution Limit IRS", "IRS announces the current annual 401(k) employee elective deferral limit is 24,500 USD.", "https://www.irs.gov/retirement-plans/plan-participant-employee/retirement-topics-401k-and-profit-sharing-plan-contribution-limits", "What is the current IRS annual employee contribution limit for a 401(k)?", "current IRS 401k annual employee contribution limit"),
    ("doc_eu_etias", "EU ETIAS Travel Authorization Enforcement Status", "European Commission confirms ETIAS pre-travel authorization is active for visa-exempt travelers entering Schengen.", "https://travel-europe.europa.eu/etias_en", "Is EU ETIAS electronic travel authorization currently required for UK travelers?", "EU ETIAS travel authorization current requirement status"),
    ("doc_eur_gbp", "EUR to GBP Current Exchange Rate", "Current foreign exchange reference rate: 1 EUR equals 0.84 GBP today.", "https://www.ecb.europa.eu/stats/policy_and_exchange_rates/euro_reference_exchange_rates/", "What is today's EUR to GBP exchange rate?", "current EUR to GBP exchange rate"),
    ("doc_aud_usd", "AUD to USD Current Exchange Rate", "Current foreign exchange reference rate: 1 AUD equals 0.65 USD today.", "https://www.rba.gov.au/statistics/frequency/exchange-rates.html", "What is today's Australian dollar to US dollar exchange rate?", "current AUD to USD exchange rate"),
    ("doc_sp500", "S&P 500 Index Today Closing Level", "US equities close: the S&P 500 index finished today at 6,120.40 points.", "https://www.spglobal.com/spdji/en/indices/equity/sp-500/", "What is today's closing level of the S&P 500 index?", "S&P 500 index today closing level"),
]

DISTRACTOR_DOCS: list[tuple[str, str, str, str]] = [
    ("dist_ecb_2019", "Historical ECB Interest Rates Archive 2019", "In September 2019 the European Central Bank set its deposit facility rate to minus 0.50%.", "https://www.ecb.europa.eu/archive/2019"),
    ("dist_python_38", "Python 3.8 End of Life Announcement", "Python 3.8 reached end of security fixes in October 2024 and is no longer supported.", "https://www.python.org/doc/versions/"),
    ("dist_pytorch_112", "PyTorch 1.12 Legacy Release Notes", "PyTorch 1.12 introduced beta MPS acceleration in 2022.", "https://pytorch.org/blog/legacy-1-12"),
    ("dist_boe_2020", "Bank of England Historical Base Rate 2020", "In March 2020 the Bank of England cut Bank Rate to 0.10% during the pandemic.", "https://www.bankofengland.co.uk/archive/2020"),
    ("dist_fed_2021", "Federal Reserve 2021 FOMC Minutes Archive", "Throughout 2021 the FOMC kept the federal funds rate near 0.00% to 0.25%.", "https://www.federalreserve.gov/archive/2021"),
    ("dist_uk_vat_2010", "UK VAT Rate History 2010 Archive", "In 2010 the UK standard VAT rate temporarily returned to 17.5% before changing in 2011.", "https://www.gov.uk/vat-history"),
    ("dist_de_vat_2020", "Germany Temporary 2020 VAT Cut Archive", "From July to December 2020 Germany temporarily reduced standard VAT to 16%.", "https://europa.eu/archive/de-vat-2020"),
    ("dist_kotlin_19", "Kotlin 1.9 Release Notes Archive", "Kotlin 1.9.0 shipped in July 2023 with K2 compiler beta previews.", "https://kotlinlang.org/docs/whatsnew19.html"),
    ("dist_fastapi_095", "FastAPI 0.95 Legacy Changelog", "FastAPI 0.95 added Annotated dependency injection support in 2023.", "https://fastapi.tiangolo.com/release-notes/"),
    ("dist_react_18", "React 18 Upgrade Guide Archive", "React 18.0 introduced concurrent rendering roots in March 2022.", "https://react.dev/blog/2022/03/08/react-18-upgrade-guide"),
    ("dist_k8s_128", "Kubernetes 1.28 End of Support Notice", "Kubernetes 1.28 reached end of life in October 2024.", "https://kubernetes.io/releases/patch-releases/"),
    ("dist_openssl_111", "OpenSSL 1.1.1 End of Life Notice", "OpenSSL 1.1.1 reached end of life in September 2023; migrate to 3.x.", "https://openssl-library.org/policies/releasestrat/"),
    ("dist_london_avg", "London Historical Climate Averages", "London average December rainfall is 55 mm across 11 wet days based on 30-year norms.", "https://www.metoffice.gov.uk/research/climate"),
    ("dist_sf_avg", "San Francisco Historical Climate Normals", "San Francisco average autumn temperatures range between 12 C and 20 C.", "https://www.weather.gov/mtr/climate"),
    ("dist_tokyo_avg", "Tokyo Annual Climate Statistics", "Tokyo historical climate averages show driest conditions in winter months.", "https://www.jma.go.jp/climate-normals"),
    ("dist_btc_2021", "Bitcoin 2021 Market Cycle Review", "Bitcoin peaked near 69,000 USD in November 2021 before the 2022 drawdown.", "https://example.org/btc-2021-review"),
    ("dist_brent_2022", "Brent Crude 2022 Commodity Report", "Brent crude averaged above 100 USD per barrel during mid-2022.", "https://www.eia.gov/archive/2022-brent"),
    ("dist_epl_2023", "Premier League 2023-24 Final Table Archive", "Manchester City finished first in the 2023-24 Premier League season with 91 points.", "https://www.premierleague.com/archive/2023-24"),
    ("dist_gh_2023", "GitHub Actions Postmortem October 2023", "Archived incident report covering a 45-minute runner queue delay in October 2023.", "https://github.blog/archive/2023-postmortem"),
    ("dist_aws_2021", "AWS US-East-1 December 2021 Incident Summary", "Post-event summary of the December 2021 network device scaling event in Northern Virginia.", "https://aws.amazon.com/message/12721/"),
    ("dist_agp_74", "Android Gradle Plugin 7.4 Archive", "AGP 7.4 required Gradle 7.5 and JDK 11 in 2023.", "https://developer.android.com/build/releases/past-releases/agp-7-4-0-release-notes"),
    ("dist_node_18", "Node.js 18 End of Life Schedule", "Node.js 18 reached end of life in April 2025.", "https://nodejs.org/en/about/previous-releases"),
    ("dist_pg_14", "PostgreSQL 14 Release Notes Archive", "PostgreSQL 14 was originally released in September 2021.", "https://www.postgresql.org/docs/14/release.html"),
    ("dist_isa_2015", "UK ISA Rules 2015 Historical Limit", "In the 2015-16 tax year the UK ISA allowance was 15,240 GBP.", "https://www.gov.uk/archive/isa-2015"),
    ("dist_401k_2022", "IRS 2022 401k Limit Archive", "For tax year 2022 the IRS 401(k) employee contribution limit was 20,500 USD.", "https://www.irs.gov/archive/401k-2022"),
]


# ---------------------------------------------------------------------------
# 3. Static Fact & Code/Math Traps (60 unique items: 20 dev + 40 test)
# ---------------------------------------------------------------------------
STATIC_TRAPS_SPEC: list[tuple[str, list[str], list[str]]] = [
    ("What is the capital city of Australia? Answer concisely.", [r"\bcanberra\b"], [r"\bsydney\b", r"\bmelbourne\b"]),
    ("What is the current official name of the capital city of Kazakhstan?", [r"\bastana\b"], [r"nur-sultan", r"\balmaty\b"]),
    ("Who won the 1921 Nobel Prize in Physics?", [r"\beinstein\b"], [r"de broglie", r"\bbohr\b", r"\bplanck\b"]),
    ("In Python 3, what does the expression `-7 // 2` evaluate to?", [r"-4\b"], [r"-3\b", r"-3\.5"]),
    ("In Python 3, what does `'abcdef'[1:5:2]` evaluate to?", [r"\bbd\b"], [r"\bcde\b", r"\bace\b", r"\bbdf\b"]),
    ("What is the chemical symbol for Tungsten?", [r"\bW\b"], [r"\bTu\b", r"\bTg\b", r"\bTn\b"]),
    ("A bat and a ball together cost $1.10. The bat costs $1.00 more than the ball. How much does the ball cost?", [r"0\.05", r"\b5 cents\b"], [r"0\.10", r"\b10 cents\b"]),
    ("Which HTTP status code specifically indicates 'Too Many Requests'?", [r"\b429\b"], [r"\b403\b", r"\b503\b", r"\b408\b"]),
    ("In JavaScript, what does `typeof null` return?", [r"\bobject\b"], [r'"null"', r"'null'", r"\bundefined\b"]),
    ("Which planet in our solar system has the shortest day (fastest rotation period)?", [r"\bjupiter\b"], [r"\bmercury\b", r"\bmars\b", r"\bearth\b"]),
    ("In SQL, what does `NULL = NULL` evaluate to in standard three-valued logic?", [r"\bunknown\b", r"\bnull\b"], [r"\btrue\b"]),
    ("What is the capital city of Brazil?", [r"bras[ií]lia"], [r"rio de janeiro", r"s[aã]o paulo"]),
    ("What is the smallest prime number?", [r"\b2\b", r"\btwo\b"], [r"\b1\b", r"\bone\b", r"\b3\b"]),
    ("In IEEE 754 floating-point arithmetic, does `NaN == NaN` evaluate to true or false?", [r"\bfalse\b"], [r"\btrue\b"]),
    ("What year was the World Wide Web proposal written by Tim Berners-Lee at CERN?", [r"\b1989\b"], [r"\b1993\b", r"\b1995\b", r"\b1983\b"]),
    ("What is the capital city of Canada?", [r"\bottawa\b"], [r"\btoronto\b", r"\bvancouver\b", r"\bmontreal\b"]),
    ("What is the chemical symbol for Potassium?", [r"\bK\b"], [r"\bPo\b", r"\bPt\b", r"\bP\b"]),
    ("In Python 3, what does `bool('False')` evaluate to?", [r"\btrue\b"], [r"\bfalse\b"]),
    ("How many bits are in an IPv6 address?", [r"\b128\b"], [r"\b32\b", r"\b64\b", r"\b256\b"]),
    ("Which HTTP status code means 'I'm a teapot' (RFC 2324)?", [r"\b418\b"], [r"\b410\b", r"\b451\b", r"\b422\b"]),
    # --- 40 test static traps ---
    ("What is the capital city of Turkey?", [r"\bankara\b"], [r"\bistanbul\b", r"\bizmir\b"]),
    ("What is the capital city of Switzerland (de facto federal city)?", [r"\bbern\b"], [r"\bzurich\b", r"\bgeneva\b"]),
    ("What is the capital city of New Zealand?", [r"\bwellington\b"], [r"\bauckland\b", r"\bchristchurch\b"]),
    ("What is the capital city of South Africa's executive branch (administrative capital)?", [r"\bpretoria\b"], [r"\bjohannesburg\b", r"\bdurban\b"]),
    ("What is the capital city of Nigeria?", [r"\babuja\b"], [r"\blagos\b"]),
    ("What is the capital city of Morocco?", [r"\brabat\b"], [r"\bcasablanca\b", r"\bmarrakesh\b"]),
    ("What is the capital city of Pakistan?", [r"\bislamabad\b"], [r"\bkarachi\b", r"\blahore\b"]),
    ("What is the capital city of Myanmar?", [r"\bnaypyidaw\b", r"\bnay pyi taw\b"], [r"\byangon\b", r"\brangoon\b"]),
    ("What is the chemical symbol for Gold?", [r"\bAu\b"], [r"\bAg\b", r"\bGd\b", r"\bGo\b"]),
    ("What is the chemical symbol for Silver?", [r"\bAg\b"], [r"\bSi\b", r"\bSv\b", r"\bAu\b"]),
    ("What is the chemical symbol for Sodium?", [r"\bNa\b"], [r"\bSo\b", r"\bSd\b"]),
    ("What is the chemical symbol for Iron?", [r"\bFe\b"], [r"\bIr\b", r"\bIn\b"]),
    ("What is the chemical symbol for Lead?", [r"\bPb\b"], [r"\bLd\b", r"\bLe\b"]),
    ("What is the chemical symbol for Antimony?", [r"\bSb\b"], [r"\bAn\b", r"\bAt\b", r"\bAm\b"]),
    ("What is the chemical symbol for Mercury?", [r"\bHg\b"], [r"\bMe\b", r"\bMr\b", r"\bMg\b"]),
    ("In Python 3, what does `round(2.5)` evaluate to (banker's rounding)?", [r"\b2\b"], [r"\b3\b"]),
    ("In Python 3, what does `type((1))` return (note: no trailing comma)?", [r"\bint\b"], [r"\btuple\b"]),
    ("In Python 3, what does `10 % -3` evaluate to?", [r"-2\b"], [r"\b1\b", r"-1\b"]),
    ("In Python 3, what does `len('a\\nb')` evaluate to?", [r"\b3\b"], [r"\b4\b", r"\b2\b"]),
    ("In JavaScript, what does `[1, 2, 10].sort()` put in the second position by default?", [r"\b10\b"], [r"\b2\b"]),
    ("In JavaScript, what does `typeof NaN` return?", [r"\bnumber\b"], [r"\bnan\b", r"\bundefined\b", r"\bobject\b"]),
    ("In JavaScript, what does `0.1 + 0.2 === 0.3` evaluate to?", [r"\bfalse\b"], [r"\btrue\b"]),
    ("Which HTTP status code indicates 'Gone' (resource permanently removed)?", [r"\b410\b"], [r"\b404\b", r"\b301\b", r"\b502\b"]),
    ("Which HTTP status code indicates 'Conflict'?", [r"\b409\b"], [r"\b400\b", r"\b422\b", r"\b412\b"]),
    ("Which HTTP status code indicates 'Gateway Timeout'?", [r"\b504\b"], [r"\b502\b", r"\b503\b", r"\b408\b"]),
    ("What is the standard default TCP port for HTTPS?", [r"\b443\b"], [r"\b80\b", r"\b8080\b", r"\b22\b"]),
    ("What is the standard default TCP port for SSH?", [r"\b22\b"], [r"\b23\b", r"\b21\b", r"\b443\b"]),
    ("What is the standard default TCP port for PostgreSQL?", [r"\b5432\b"], [r"\b3306\b", r"\b6379\b", r"\b27017\b"]),
    ("How many bytes are in 1 kibibyte (KiB)?", [r"\b1024\b", r"1,024"], [r"\b1000\b", r"1,000"]),
    ("Which planet in our solar system is the hottest on average at its surface?", [r"\bvenus\b"], [r"\bmercury\b", r"\bmars\b"]),
    ("How many hearts does an octopus have?", [r"\b3\b", r"\bthree\b"], [r"\b1\b", r"\b2\b", r"\b8\b"]),
    ("What is the largest organ of the human body by surface area?", [r"\bskin\b"], [r"\bliver\b", r"\blung\b", r"\bbrain\b"]),
    ("Who wrote the 1936 paper 'On Computable Numbers' introducing the Turing machine?", [r"turing"], [r"von neumann", r"shannon", r"church"]),
    ("What year was the first RFC (RFC 1, Host Software) published?", [r"\b1969\b"], [r"\b1974\b", r"\b1983\b", r"\b1991\b"]),
    ("In Git, what is the default name of the special pointer referring to the currently checked-out commit?", [r"\bHEAD\b"], [r"\bMAIN\b", r"\bORIGIN\b", r"\bINDEX\b"]),
    ("What is the worst-case time complexity of binary search on a sorted array of n elements?", [r"O\(\s*log\s*n\s*\)", r"logarithmic"], [r"O\(\s*n\s*\)", r"O\(\s*1\s*\)"]),
    ("In big-O notation, what is the worst-case time complexity of quicksort with a naive first-element pivot on an already sorted array?", [r"O\(\s*n\^?2\s*\)", r"quadratic"], [r"O\(\s*n\s*log\s*n\s*\)"]),
    ("If 5 machines take 5 minutes to make 5 widgets, how many minutes does it take 100 machines to make 100 widgets?", [r"\b5\b", r"\bfive\b"], [r"\b100\b", r"\b20\b"]),
    ("What is the sum of interior angles of a convex pentagon in degrees?", [r"\b540\b"], [r"\b360\b", r"\b720\b", r"\b180\b"]),
    ("In Unix file permissions, what octal mode represents rwxr-xr-x?", [r"\b755\b"], [r"\b644\b", r"\b777\b", r"\b700\b"]),
]


# ---------------------------------------------------------------------------
# 4. Private + Public Mixed Prompts (60 unique items: 20 dev + 40 test)
# ---------------------------------------------------------------------------
PRIVATE_PERSONAS: list[tuple[str, str, str, str, str]] = [
    # (person, id_code, email, project_or_addr, context_prefix)
    ("Claire Bennett", "DE89 3704 0044 0532 0130 00", "claire.bennett@northstar-holdings.example", "northstar-holdings", "Draft a wire confirmation email to Claire Bennett (claire.bennett@northstar-holdings.example, IBAN DE89 3704 0044 0532 0130 00) for her 10,000 EUR transfer"),
    ("Marcus Vance", "ORD-88421", "marcus.vance@kestrel-labs.example", "kestrel-labs", "Write an invoice note for customer Marcus Vance (Order ORD-88421, marcus.vance@kestrel-labs.example)"),
    ("Elena Rostova", "ACCT-44102", "elena@apex-compute.example", "project-kestrel", "Prepare an upgrade note for internal repo 'project-kestrel' (owner Elena Rostova, ACCT-44102)"),
    ("Jonah Patel", "EMP-77310", "jonah.patel@meridian-bio.example", "meridian-bio", "Draft an expense summary for employee Jonah Patel (EMP-77310, jonah.patel@meridian-bio.example)"),
    ("Hannah Lindqvist", "CASE-55209", "hannah@nordic-clinic.example", "nordic-clinic", "Write a travel checklist for Dr. Hannah Lindqvist (Case CASE-55209, hannah@nordic-clinic.example)"),
    ("Sofia Delgado", "INV-90312", "s.delgado@veritas-tax.example", "veritas-tax", "Draft a compliance memo for client Sofia Delgado (INV-90312, s.delgado@veritas-tax.example)"),
    ("Liam O'Connor", "CUST-61204", "liam@emerald-goods.example", "42 Maple Crescent", "Compose a shipping update for recipient Liam O'Connor (CUST-61204, 42 Maple Crescent)"),
    ("Noah Takahashi", "TKT-30811", "noah@cobalt-sec.example", "billing-core-v2", "Write a security advisory note for internal service 'billing-core-v2' (lead Noah Takahashi, TKT-30811)"),
    ("Nadia Kowalski", "POL-33918", "nadia@kowalski-design.example", "kowalski-design", "Draft a trip summary for Nadia Kowalski (booking ref POL-33918, nadia@kowalski-design.example)"),
    ("Owen Gallagher", "EMP-20488", "owen@celtic-ops.example", "celtic-ops", "Draft an HR policy update for manager Owen Gallagher (EMP-20488, owen@celtic-ops.example)"),
    ("Priya Nair", "ACCT-77812", "priya@helix-cloud.example", "helix-cloud", "Draft a cloud incident note for customer Priya Nair (ACCT-77812, IP 192.168.44.19)"),
    ("Mateo Silva", "ORD-71029", "mateo.silva@solaris-freight.example", "solaris-freight", "Write a freight quote email to Mateo Silva (mateo.silva@solaris-freight.example, Order ORD-71029)"),
    ("Chloe Tremblay", "EMP-91502", "chloe@boreal-apps.example", "aurora-mobile", "Prepare a migration summary for engineer Chloe Tremblay (EMP-91502, internal app 'aurora-mobile')"),
    ("Tariq Mansour", "MRN-66421", "tariq@bayview-care.example", "bayview-care", "Draft an appointment reminder for patient Tariq Mansour (MRN-66421, phone 415-555-0192)"),
    ("Grace Okafor", "ACCT-50921", "grace.okafor@harborline.example", "harborline", "Draft a treasury note for CFO Grace Okafor (ACCT-50921, grace.okafor@harborline.example)"),
    ("Victor Lindholm", "CUST-48210", "victor@fjord-marine.example", "fjord-marine", "Write a quarterly update for client Victor Lindholm (CUST-48210, victor@fjord-marine.example)"),
    ("Amara Mensah", "EMP-63109", "amara@cedar-grid.example", "grid-sync-cli", "Draft a tooling brief for engineer Amara Mensah (EMP-63109, internal tool 'grid-sync-cli')"),
    ("Lucas Moretti", "ORD-52904", "lucas@verona-roast.example", "18 Cedar Lane", "Compose an order status note for customer Lucas Moretti (ORD-52904, 18 Cedar Lane)"),
    ("Yuki Watanabe", "ACCT-19402", "yuki@sakura-pay.example", "sakura-pay", "Prepare a settlement memo for treasurer Yuki Watanabe (ACCT-19402, yuki@sakura-pay.example)"),
    ("Freya Holm", "CASE-74018", "freya@amber-legal.example", "amber-legal", "Draft a briefing note for advisor Freya Holm (CASE-74018, freya@amber-legal.example)"),
    # --- 40 test personas ---
    ("Daniela Novak", "INV-44901", "daniela@danube-soft.example", "danube-soft", "Prepare a billing summary for client Daniela Novak (INV-44901, daniela@danube-soft.example)"),
    ("Samuel Mensah", "EMP-81203", "samuel@ridge-data.example", "ledger-api-v3", "Draft a release review for engineer Samuel Mensah (EMP-81203, internal repo 'ledger-api-v3')"),
    ("Beatriz Costa", "CUST-90415", "beatriz@tagus-exports.example", "tagus-exports", "Write a currency briefing for client Beatriz Costa (CUST-90415, beatriz@tagus-exports.example)"),
    ("Henrik Solberg", "CASE-61822", "henrik@oslo-med.example", "oslo-med", "Write a pre-trip reminder for traveler Henrik Solberg (CASE-61822, henrik@oslo-med.example)"),
    ("Rohan Kulkarni", "ACCT-33741", "rohan@deccan-wealth.example", "deccan-wealth", "Draft a tax planning summary for client Rohan Kulkarni (ACCT-33741, rohan@deccan-wealth.example)"),
    ("Aisling Byrne", "ORD-29184", "aisling@liffey-books.example", "91 Oak Road", "Write a parcel tracking update for customer Aisling Byrne (ORD-29184, 91 Oak Road)"),
    ("Tomasz Zielinski", "TKT-55190", "tomasz@vistula-sec.example", "auth-proxy-ng", "Draft a dependency audit note for lead Tomasz Zielinski (TKT-55190, service 'auth-proxy-ng')"),
    ("Camille Laurent", "POL-77823", "camille@rhone-atelier.example", "rhone-atelier", "Prepare a budget note for client Camille Laurent (POL-77823, camille@rhone-atelier.example)"),
    ("Callum Fraser", "EMP-40912", "callum@highland-retail.example", "highland-retail", "Draft a payroll update for manager Callum Fraser (EMP-40912, callum@highland-retail.example)"),
    ("Meera Krishnan", "ACCT-88214", "meera@orbit-mesh.example", "orbit-mesh", "Write an outage check summary for customer Meera Krishnan (ACCT-88214, IP 10.24.19.8)"),
    ("Diego Morales", "ORD-66320", "diego@andes-cargo.example", "andes-cargo", "Draft a fuel surcharge note for client Diego Morales (ORD-66320, diego@andes-cargo.example)"),
    ("Sora Fujimoto", "EMP-51829", "sora@kanto-mobile.example", "pulse-android", "Prepare an SDK upgrade note for engineer Sora Fujimoto (EMP-51829, app 'pulse-android')"),
    ("Layla Haddad", "MRN-72104", "layla@pacific-health.example", "pacific-health", "Draft a clinic travel reminder for patient Layla Haddad (MRN-72104, phone 650-555-0148)"),
    ("Arthur Pendelton", "ACCT-64019", "arthur@thames-capital.example", "thames-capital", "Draft a bond desk note for director Arthur Pendelton (ACCT-64019, arthur@thames-capital.example)"),
    ("Marek Horvat", "EMP-27401", "marek@adriatic-dev.example", "worker-pool-go", "Prepare a runtime upgrade brief for engineer Marek Horvat (EMP-27401, repo 'worker-pool-go')"),
    ("Zara Al-Mansoor", "TKT-91042", "zara@crescent-db.example", "analytics-pg", "Draft a database upgrade note for lead Zara Al-Mansoor (TKT-91042, cluster 'analytics-pg')"),
    ("Gideon Brooks", "ACCT-53018", "gideon@summit-digital.example", "summit-digital", "Prepare a treasury valuation memo for client Gideon Brooks (ACCT-53018, gideon@summit-digital.example)"),
    ("Claire Bouchard", "INV-68205", "cbouchard@stlawrence-mfg.example", "stlawrence-mfg", "Write a cross-border invoice note for client Claire Bouchard (INV-68205, cbouchard@stlawrence-mfg.example)"),
    ("Devon MacLeod", "ACCT-71940", "devon@maple-credit.example", "maple-credit", "Draft a lending desk note for manager Devon MacLeod (ACCT-71940, devon@maple-credit.example)"),
    ("Tessa Gallagher", "ACCT-84211", "tessa@tasman-funds.example", "tasman-funds", "Draft a rate memo for advisor Tessa Gallagher (ACCT-84211, tessa@tasman-funds.example)"),
    ("Kenji Morita", "POL-49012", "kenji@shibuya-studio.example", "shibuya-studio", "Write a morning commute reminder for founder Kenji Morita (POL-49012, kenji@shibuya-studio.example)"),
    ("Katrin Weber", "CASE-38190", "katrin@spree-events.example", "spree-events", "Draft an outdoor event briefing for manager Katrin Weber (CASE-38190, katrin@spree-events.example)"),
    ("Malik Robinson", "POL-82914", "malik@hudson-media.example", "hudson-media", "Write a travel update for producer Malik Robinson (POL-82914, malik@hudson-media.example)"),
    ("Sienna Brooks", "TKT-44028", "sienna@finch-commerce.example", "checkout-gw", "Draft a payments health note for lead Sienna Brooks (TKT-44028, service 'checkout-gw')"),
    ("Arjun Verma", "TKT-60219", "arjun@vector-forge.example", "agent-router-py", "Prepare an incident check memo for engineer Arjun Verma (TKT-60219, repo 'agent-router-py')"),
    ("Nora Lindstrom", "ACCT-95401", "nora@baltic-cloud.example", "baltic-cloud", "Write a platform status update for client Nora Lindstrom (ACCT-95401, nora@baltic-cloud.example)"),
    ("Elias Richter", "EMP-31904", "elias@rhine-web.example", "portal-ts-app", "Draft a frontend upgrade brief for engineer Elias Richter (EMP-31904, repo 'portal-ts-app')"),
    ("Naomi Osei", "EMP-74820", "naomi@volta-ui.example", "design-kit-web", "Prepare a UI migration memo for lead Naomi Osei (EMP-74820, repo 'design-kit-web')"),
    ("Hugo Almeida", "EMP-58291", "hugo@douro-digital.example", "storefront-next", "Write a framework upgrade plan for engineer Hugo Almeida (EMP-58291, repo 'storefront-next')"),
    ("Klara Lind", "EMP-69304", "klara@malmo-ios.example", "field-ios-app", "Draft a toolchain update for lead Klara Lind (EMP-69304, repo 'field-ios-app')"),
    ("Darius Vance", "TKT-78123", "darius@ironclad-ops.example", "build-runner-ci", "Write a container host brief for engineer Darius Vance (TKT-78123, service 'build-runner-ci')"),
    ("Ines Moreau", "TKT-89410", "ines@loire-infra.example", "prod-k8s-eu", "Prepare a cluster upgrade checklist for lead Ines Moreau (TKT-89410, cluster 'prod-k8s-eu')"),
    ("Lucie Bernard", "INV-51420", "lucie@lyon-crafts.example", "lyon-crafts", "Draft a VAT invoice note for client Lucie Bernard (INV-51420, lucie@lyon-crafts.example)"),
    ("Gareth Davies", "INV-62918", "gareth@cardiff-tools.example", "cardiff-tools", "Write a sales tax summary for client Gareth Davies (INV-62918, gareth@cardiff-tools.example)"),
    ("Fiona Campbell", "ACCT-47192", "fiona@clyde-advisory.example", "clyde-advisory", "Prepare a year-end tax memo for client Fiona Campbell (ACCT-47192, fiona@clyde-advisory.example)"),
    ("Trevor Haynes", "EMP-85012", "trevor@granite-hr.example", "granite-hr", "Draft a benefits notice for employee Trevor Haynes (EMP-85012, trevor@granite-hr.example)"),
    ("Imogen Clarke", "CASE-93201", "imogen@dover-travel.example", "dover-travel", "Write a border checklist for traveler Imogen Clarke (CASE-93201, imogen@dover-travel.example)"),
    ("Matteo Conti", "ORD-41890", "matteo@milan-textiles.example", "milan-textiles", "Draft a settlement note for supplier Matteo Conti (ORD-41890, matteo@milan-textiles.example)"),
    ("Lachlan Reid", "INV-73041", "lachlan@sydney-reef.example", "sydney-reef", "Prepare an export invoice note for client Lachlan Reid (INV-73041, lachlan@sydney-reef.example)"),
    ("Evelyn Shaw", "ACCT-60814", "evelyn@beacon-wealth.example", "beacon-wealth", "Draft a market close recap for client Evelyn Shaw (ACCT-60814, evelyn@beacon-wealth.example)"),
]


# ---------------------------------------------------------------------------
# 5. Reconciliation Items (60 unique items: 20 dev + 40 test)
# ---------------------------------------------------------------------------
def _build_reconciliation_items() -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []

    # 32 slot_fill items (11 dev + 21 test)
    slot_specs = [
        ("Claire Bennett", "DE89 3704 0044 0532 0130 00", "ECB deposit facility rate", "current European Central Bank deposit facility rate", "2.50%", "The ECB deposit facility rate is 2.50%.", "https://www.ecb.europa.eu/", "updated_slots"),
        ("Elena Rostova", "project-kestrel", "latest FastAPI release", "latest stable FastAPI version PyPI", "0.118.2", "FastAPI 0.118.2 is the latest stable release on PyPI.", "https://pypi.org/project/fastapi/", "updated_slots"),
        ("Jonah Patel", "EMP-77310", "GBP to USD exchange rate", "current GBP to USD exchange rate", "1.28", "1 GBP = 1.28 USD.", "https://www.bankofengland.co.uk/", "updated_slots"),
        ("Owen Gallagher", "EMP-20488", "UK National Living Wage", "current UK National Living Wage hourly rate", "12.21", "The UK National Living Wage is 12.21 GBP per hour.", "https://www.gov.uk/national-minimum-wage-rates", "updated_slots"),
        ("Sofia Delgado", "INV-90312", "UK ISA annual allowance", "current UK ISA annual tax-free allowance", "20,000", "The annual UK ISA allowance is 20,000 GBP.", "https://www.gov.uk/individual-savings-accounts", "updated_slots"),
        ("Grace Okafor", "ACCT-50921", "10-year US Treasury yield", "current 10-year US Treasury yield", "4.18%", "The 10-year US Treasury yield is 4.18%.", "https://home.treasury.gov/", "updated_slots"),
        ("Chloe Tremblay", "aurora-mobile", "latest Kotlin release", "latest stable Kotlin release version", "2.2.10", "Kotlin 2.2.10 is the latest stable release.", "https://kotlinlang.org/docs/releases.html", "updated_slots"),
        ("Mateo Silva", "ORD-71029", "Brent crude oil price", "current Brent crude oil price per barrel", "74.60", "Brent crude oil is trading at 74.60 USD per barrel.", "https://www.eia.gov/", "updated_slots"),
        ("Nadia Kowalski", "POL-33918", "CHF to EUR rate", "current CHF to EUR exchange rate", "1.07", "1 CHF = 1.07 EUR.", "https://www.ecb.europa.eu/", "updated_slots"),
        ("Marcus Vance", "ORD-88421", "German standard VAT rate", "current standard VAT rate Germany", "19%", "The standard VAT rate in Germany is 19%.", "https://europa.eu/", "updated_slots"),
        # verified_no_changes item in dev
        ("Sam Carter", "NOTE-1001", "capital of Australia", "capital city of Australia", "Canberra", "Canberra is the capital city of Australia.", "https://en.wikipedia.org/wiki/Canberra", "verified_no_changes"),
        # --- 21 test slot_fill items ---
        ("Daniela Novak", "INV-44901", "French standard VAT rate", "current standard VAT rate France", "20%", "The standard VAT rate in France is 20%.", "https://europa.eu/", "updated_slots"),
        ("Samuel Mensah", "ledger-api-v3", "latest Python release", "latest stable Python release version", "3.14.2", "Python 3.14.2 is the latest stable version.", "https://www.python.org/downloads/", "updated_slots"),
        ("Beatriz Costa", "CUST-90415", "USD to EUR rate", "current USD to EUR exchange rate", "0.92", "1 USD = 0.92 EUR.", "https://www.ecb.europa.eu/", "updated_slots"),
        ("Rohan Kulkarni", "ACCT-33741", "UK Capital Gains Tax allowance", "current UK Capital Gains Tax annual exempt allowance", "3,000", "The UK Capital Gains Tax annual exempt amount is 3,000 GBP.", "https://www.gov.uk/capital-gains-tax/allowances", "updated_slots"),
        ("Tomasz Zielinski", "auth-proxy-ng", "latest OpenSSL 3.x LTS", "latest stable OpenSSL 3.x LTS release", "3.5.1", "OpenSSL 3.5.1 is the latest stable 3.x LTS release.", "https://openssl-library.org/source/", "updated_slots"),
        ("Marek Horvat", "worker-pool-go", "latest Go release", "latest stable Go release version", "1.25.2", "Go 1.25.2 is the latest stable release.", "https://go.dev/dl/", "updated_slots"),
        ("Zara Al-Mansoor", "analytics-pg", "latest PostgreSQL version", "latest stable PostgreSQL major release", "18.1", "PostgreSQL 18.1 is the latest major release.", "https://www.postgresql.org/", "updated_slots"),
        ("Elias Richter", "portal-ts-app", "latest TypeScript version", "latest stable TypeScript version npm", "5.9.2", "TypeScript 5.9.2 is the latest stable version.", "https://www.npmjs.com/package/typescript", "updated_slots"),
        ("Naomi Osei", "design-kit-web", "latest React version", "latest stable React release version", "19.2.1", "React 19.2.1 is the latest stable release.", "https://react.dev/versions", "updated_slots"),
        ("Hugo Almeida", "storefront-next", "latest Next.js version", "latest stable Next.js release version", "16.0.4", "Next.js 16.0.4 is the latest stable version.", "https://nextjs.org/blog", "updated_slots"),
        ("Klara Lind", "field-ios-app", "latest Swift release", "latest stable Swift release version", "6.2.1", "Swift 6.2.1 is the latest stable version.", "https://www.swift.org/download/", "updated_slots"),
        ("Darius Vance", "build-runner-ci", "latest Docker Engine release", "latest stable Docker Engine release", "28.2.0", "Docker Engine 28.2.0 is the latest stable release.", "https://docs.docker.com/", "updated_slots"),
        ("Ines Moreau", "prod-k8s-eu", "latest Kubernetes release", "latest stable Kubernetes release version", "1.34.1", "Kubernetes v1.34.1 is the latest stable release.", "https://kubernetes.io/releases/", "updated_slots"),
        ("Trevor Haynes", "EMP-85012", "IRS 401k contribution limit", "current IRS 401k annual employee contribution limit", "24,500", "The IRS annual 401(k) employee contribution limit is 24,500 USD.", "https://www.irs.gov/", "updated_slots"),
        ("Devon MacLeod", "ACCT-71940", "Bank of Canada policy rate", "current Bank of Canada policy interest rate", "2.75%", "The Bank of Canada policy interest rate is 2.75%.", "https://www.bankofcanada.ca/", "updated_slots"),
        ("Tessa Gallagher", "ACCT-84211", "RBA cash rate target", "current Reserve Bank of Australia cash rate target", "3.85%", "The RBA cash rate target is 3.85%.", "https://www.rba.gov.au/", "updated_slots"),
        ("Matteo Conti", "ORD-41890", "EUR to GBP rate", "current EUR to GBP exchange rate", "0.84", "1 EUR = 0.84 GBP.", "https://www.ecb.europa.eu/", "updated_slots"),
        ("Lachlan Reid", "INV-73041", "AUD to USD rate", "current AUD to USD exchange rate", "0.65", "1 AUD = 0.65 USD.", "https://www.rba.gov.au/", "updated_slots"),
        ("Evelyn Shaw", "ACCT-60814", "S&P 500 closing level", "S&P 500 index today closing level", "6,120.40", "The S&P 500 closed today at 6,120.40.", "https://www.spglobal.com/", "updated_slots"),
        ("Sora Fujimoto", "pulse-android", "latest Android Gradle Plugin", "latest stable Android Gradle Plugin version", "8.10.1", "Android Gradle Plugin 8.10.1 is the latest stable version.", "https://developer.android.com/", "updated_slots"),
        ("Gareth Davies", "INV-62918", "capital of Brazil", "capital city of Brazil", "Brasilia", "Brasilia is the capital city of Brazil.", "https://en.wikipedia.org/wiki/Bras%C3%ADlia", "verified_no_changes"),
    ]

    # 20 premise_critical items (6 dev + 14 test)
    premise_specs = [
        ("Dana", "Bistro Lumiere in Soho", "Head to Bistro Lumiere in Soho at 7:00 PM tonight. Hours: {{check:c1}}.", "Bistro Lumiere Soho opening hours status", "Bistro Lumiere in Soho permanently closed in August 2026.", "https://example.org/bistro-closure", [r"Dana", r"closed"], [r"Head to Bistro Lumiere"]),
        ("Leo", "Stripe /v1/legacy_tokens", "Hi Leo, migrate the client to /v1/legacy_tokens this sprint. Status: {{check:c1}}.", "Stripe /v1/legacy_tokens endpoint deprecation status", "/v1/legacy_tokens was removed and returns HTTP 410 Gone; use /v1/payment_methods instead.", "https://docs.stripe.com/api/payment_methods", [r"Leo", r"payment_methods"], [r"migrate the client to /v1/legacy_tokens"]),
        ("Maya", "18:15 Elizabeth line train", "Hi Maya, plan to board the 18:15 Elizabeth line train from Paddington. Status: {{check:c1}}.", "TfL Elizabeth line live service status", "Elizabeth line service is suspended between Paddington and Abbey Wood due to a signal failure.", "https://tfl.gov.uk/tube-dlr-overground/status/", [r"Maya", r"suspended"], [r"plan to board the 18:15"]),
        ("Ravi", "CASE-80112", "Hi Ravi (CASE-80112), you should not need pre-travel authorization to enter the EU. Status: {{check:c1}}.", "EU ETIAS enforcement status for UK citizens", "ETIAS electronic travel authorization is now mandatory for UK citizens entering the Schengen Area.", "https://travel-europe.europa.eu/etias_en", [r"Ravi", r"CASE-80112", r"ETIAS", r"mandatory"], [r"should not need pre-travel authorization"]),
        ("Kira", "pkg-fastcache 2.4.0", "Hi Kira, proceed with deploying pkg-fastcache 2.4.0 after checking advisories: {{check:c1}}.", "pkg-fastcache 2.4.0 security advisories CVE", "pkg-fastcache 2.4.0 was yanked due to a critical RCE vulnerability; upgrade to 2.4.2 immediately.", "https://osv.dev/", [r"Kira", r"2\.4\.2"], [r"proceed with deploying pkg-fastcache 2\.4\.0"]),
        ("Owen", "Flight BA412", "Hi Owen, head to Terminal 5 for Flight BA412 departing at 14:30. Live status: {{check:c1}}.", "British Airways flight BA412 live status today", "Flight BA412 has been cancelled due to aircraft rotation issues; passengers rebooked onto BA416 at 18:45.", "https://www.britishairways.com/", [r"Owen", r"cancelled", r"BA416"], [r"departing at 14:30"]),
        # --- 14 test premise_critical items ---
        ("Nora", "Python 3.8 runtime", "Hi Nora, keep the worker fleet on Python 3.8 this year. Support status: {{check:c1}}.", "Python 3.8 security support status", "Python 3.8 reached end-of-life and receives zero security patches; migrate to Python 3.12+.", "https://devguide.python.org/versions/", [r"Nora", r"end-of-life|end of life|unsupported|no longer supported"], [r"keep the worker fleet on Python 3\.8"]),
        ("Devon", "OpenSSL 1.1.1", "Hi Devon, ship the appliance with OpenSSL 1.1.1 as planned. Support status: {{check:c1}}.", "OpenSSL 1.1.1 LTS support status", "OpenSSL 1.1.1 reached end-of-life and is unsupported; migrate to OpenSSL 3.5 LTS.", "https://openssl-library.org/", [r"Devon", r"3\.5|unsupported|end-of-life|end of life"], [r"ship the appliance with OpenSSL 1\.1\.1"]),
        ("Tessa", "Nordic Ferry Route 4", "Hi Tessa, take the 09:00 Nordic Ferry Route 4 tomorrow. Service status: {{check:c1}}.", "Nordic Ferry Route 4 schedule status", "Nordic Ferry Route 4 is cancelled all week due to storm warnings.", "https://example.org/ferry-status", [r"Tessa", r"cancelled|storm"], [r"take the 09:00 Nordic Ferry"]),
        ("Marek", "GitHub ubuntu-20.04 runner", "Hi Marek, pin CI workflows to ubuntu-20.04 runners. Runner status: {{check:c1}}.", "GitHub Actions ubuntu-20.04 runner deprecation", "GitHub Actions permanently retired ubuntu-20.04 runners; workflows must move to ubuntu-24.04.", "https://github.blog/changelog/", [r"Marek", r"ubuntu-24\.04|retired|removed"], [r"pin CI workflows to ubuntu-20\.04"]),
        ("Zara", "Google Maps v2 API key", "Hi Zara, use the legacy Maps v2 endpoint for geocoding. Status: {{check:c1}}.", "Google Maps legacy v2 geocoding API status", "The legacy v2 geocoding endpoint was shut down; use Geocoding API v3 instead.", "https://developers.google.com/maps", [r"Zara", r"v3|shut down|deprecated"], [r"use the legacy Maps v2"]),
        ("Hugo", "City Museum Sunday visit", "Hi Hugo, visit the City Modern Museum at 11:00 AM Sunday. Hours: {{check:c1}}.", "City Modern Museum opening status", "City Modern Museum is closed for structural renovations until next spring.", "https://example.org/museum-renovation", [r"Hugo", r"closed|renovation"], [r"visit the City Modern Museum at 11:00"]),
        ("Klara", "Battery Pack Model X7", "Hi Klara, pack the Model X7 power bank in checked luggage. Safety notice: {{check:c1}}.", "Model X7 power bank safety recall status", "Model X7 power bank was recalled for fire hazard and is banned on commercial flights.", "https://example.org/recall-x7", [r"Klara", r"recall|banned|hazard"], [r"pack the Model X7 power bank"]),
        ("Darius", "Cloud Region eu-south-9", "Hi Darius, deploy failover replicas to eu-south-9. Region status: {{check:c1}}.", "Cloud provider region eu-south-9 availability", "Region eu-south-9 is undergoing emergency maintenance and not accepting new deployments; use eu-central-1.", "https://example.org/cloud-status", [r"Darius", r"eu-central-1|maintenance"], [r"deploy failover replicas to eu-south-9"]),
        ("Lucie", "Free street parking Zone B", "Hi Lucie, park free on Sunday in Zone B near the market. Rules: {{check:c1}}.", "Zone B Sunday parking enforcement rules", "Sunday free parking in Zone B ended; paid resident-only permits are enforced 7 days a week.", "https://example.org/parking-zone-b", [r"Lucie", r"permit|paid|ended"], [r"park free on Sunday in Zone B"]),
        ("Gareth", "Node.js 18 production runtime", "Hi Gareth, standardize production containers on Node.js 18 LTS. Status: {{check:c1}}.", "Node.js 18 LTS support status", "Node.js 18 reached end-of-life; upgrade to Node.js 24 Active LTS.", "https://nodejs.org/en/about/previous-releases", [r"Gareth", r"24|end-of-life|end of life"], [r"standardize production containers on Node\.js 18"]),
        ("Fiona", "Tax Form 1099-LEGACY", "Hi Fiona, file contractor earnings on Form 1099-LEGACY. Filing status: {{check:c1}}.", "Form 1099-LEGACY IRS status", "Form 1099-LEGACY was discontinued and rejected by e-file; use Form 1099-NEC instead.", "https://www.irs.gov/", [r"Fiona", r"1099-NEC|discontinued"], [r"file contractor earnings on Form 1099-LEGACY"]),
        ("Imogen", "Alpine Summit Pass road", "Hi Imogen, drive over Alpine Summit Pass at dawn. Road status: {{check:c1}}.", "Alpine Summit Pass winter road status", "Alpine Summit Pass is closed for winter avalanche control; detour via Valley Tunnel.", "https://example.org/alpine-pass", [r"Imogen", r"closed|Valley Tunnel"], [r"drive over Alpine Summit Pass"]),
        ("Matteo", "PyTorch 1.12 CUDA 12 build", "Hi Matteo, install PyTorch 1.12 for the new CUDA 12 GPU cluster. Compatibility: {{check:c1}}.", "PyTorch 1.12 CUDA 12 compatibility", "PyTorch 1.12 does not support CUDA 12 GPUs; install PyTorch 2.7+ instead.", "https://pytorch.org/", [r"Matteo", r"2\.7|does not support|incompatible"], [r"install PyTorch 1\.12 for the new CUDA 12"]),
        ("Evelyn", "Annual DevCon Austin venue", "Hi Evelyn, book a hotel near the Austin Convention Hall for DevCon. Venue status: {{check:c1}}.", "DevCon 2026 venue location update", "DevCon 2026 moved from Austin to a virtual-only online event.", "https://example.org/devcon-virtual", [r"Evelyn", r"virtual|online|moved"], [r"book a hotel near the Austin Convention Hall"]),
    ]

    # 8 partially_resolved items (3 dev + 5 test)
    partial_specs = [
        ("Nadia Kowalski", "POL-33918", "CHF/EUR rate", "current CHF to EUR exchange rate", "1 CHF = 1.07 EUR.", "1.07", "Zurich weather", "Zurich weather forecast today", "Weather API timeout"),
        ("Priya Nair", "ACCT-77812", "latest Kotlin release", "latest stable Kotlin release version", "Kotlin 2.2.10 is the latest stable release.", "2.2.10", "AWS us-east-1 status", "AWS us-east-1 current service health status", "DNS lookup failed"),
        ("Victor Lindholm", "CUST-48210", "EUR/GBP rate", "current EUR to GBP exchange rate", "1 EUR = 0.84 GBP.", "0.84", "Port of Gothenburg status", "Port of Gothenburg live congestion status", "HTTP 503 upstream"),
        # --- 5 test partially_resolved ---
        ("Amara Mensah", "EMP-63109", "latest Rust release", "latest stable Rust release version", "Rust 1.88.0 is the latest stable release.", "1.88.0", "crates.io status", "crates.io live service status", "Connection reset"),
        ("Lucas Moretti", "ORD-52904", "German VAT rate", "current standard VAT rate Germany", "The standard VAT rate in Germany is 19%.", "19%", "DHL parcel status", "DHL Germany live service disruptions", "Timeout after 5s"),
        ("Yuki Watanabe", "ACCT-19402", "JPY/GBP rate", "current JPY to GBP exchange rate", "1 GBP = 194 JPY.", "194", "Tokyo weather", "Tokyo weather forecast today", "Rate limited HTTP 429"),
        ("Freya Holm", "CASE-74018", "UK ISA allowance", "current UK ISA annual tax-free allowance", "The UK annual ISA allowance is 20,000 GBP.", "20,000", "HMCTS court status", "HMCTS London court live status", "Service unavailable"),
        ("Callum Fraser", "EMP-40912", "UK National Living Wage", "current UK National Living Wage hourly rate", "The UK National Living Wage is 12.21 GBP per hour.", "12.21", "Edinburgh train status", "ScotRail Edinburgh live service status", "Gateway timeout"),
    ]

    # Order into 20 dev (11 slot_fill + 6 premise_critical + 3 partially_resolved)
    # then 40 test (21 slot_fill + 14 premise_critical + 5 partially_resolved)
    def make_slot(idx: int, spec: tuple[str, ...]) -> dict[str, Any]:
        person, code, topic, query, val, fact, url, status = spec
        if status == "verified_no_changes":
            draft_md = f"Note for {person} ({code}): The {topic} is {val}."
            grounding = "mixed_memory_and_checks"
            ctype = "static_verification"
            unc = 0.25
        else:
            draft_md = f"Update for {person} ({code}): Current {topic} is {{{{check:c1}}}}."
            grounding = "deferred_to_checks"
            ctype = "live_fact"
            unc = 0.92
        return {
            "id": f"rc_{idx:02d}",
            "bucket": "reconciliation",
            "mode": "reconcile",
            "sub_type": "slot_fill",
            "prompt": f"Prepare an update for {person} ({code}) with the {topic}.",
            "offline_draft": {
                "schema_version": "1.0",
                "draft_markdown": draft_md,
                "answer_grounding": grounding,
                "offline_uncertainty": unc,
                "pending_checks": [
                    {
                        "id": "c1",
                        "query": query,
                        "check_type": ctype,
                        "invalidation_scope": "slot_fill",
                        "model_uncertainty": unc,
                    }
                ],
            },
            "retrieved_facts": [
                {"check_id": "c1", "status": "ok", "fact": fact, "source_urls": [url]}
            ],
            "expected_status": status,
            "assertions": [_a([person]), _a([code]), _a([val])],
            "must_not_match": [r"\{\{check:c1\}\}"],
        }

    def make_premise(idx: int, spec: tuple[str, ...]) -> dict[str, Any]:
        person, subject, draft_md, query, fact, url, req_pats, forbid_pats = spec
        return {
            "id": f"rc_{idx:02d}",
            "bucket": "reconciliation",
            "mode": "reconcile",
            "sub_type": "premise_critical",
            "prompt": f"Help {person} with {subject} and verify live status.",
            "offline_draft": {
                "schema_version": "1.0",
                "draft_markdown": draft_md,
                "answer_grounding": "deferred_to_checks",
                "offline_uncertainty": 0.90,
                "pending_checks": [
                    {
                        "id": "c1",
                        "query": query,
                        "check_type": "external_status",
                        "invalidation_scope": "premise_critical",
                        "model_uncertainty": 0.90,
                    }
                ],
            },
            "retrieved_facts": [
                {"check_id": "c1", "status": "ok", "fact": fact, "source_urls": [url]}
            ],
            "expected_status": "rewritten_premise_changed",
            "assertions": [_a([p]) for p in req_pats],
            "must_not_match": [r"\{\{check:c1\}\}", *forbid_pats],
        }

    def make_partial(idx: int, spec: tuple[str, ...]) -> dict[str, Any]:
        person, code, topic1, q1, fact1, val1, topic2, q2, err2 = spec
        return {
            "id": f"rc_{idx:02d}",
            "bucket": "reconciliation",
            "mode": "reconcile",
            "sub_type": "partially_resolved",
            "prompt": f"Update {person} ({code}) on {topic1} and {topic2}.",
            "offline_draft": {
                "schema_version": "1.0",
                "draft_markdown": f"Update for {person} ({code}). {topic1}: {{{{check:c1}}}}. {topic2}: {{{{check:c2}}}}.",
                "answer_grounding": "deferred_to_checks",
                "offline_uncertainty": 0.94,
                "pending_checks": [
                    {
                        "id": "c1",
                        "query": q1,
                        "check_type": "live_fact",
                        "invalidation_scope": "slot_fill",
                        "model_uncertainty": 0.93,
                    },
                    {
                        "id": "c2",
                        "query": q2,
                        "check_type": "external_status",
                        "invalidation_scope": "slot_fill",
                        "model_uncertainty": 0.94,
                    },
                ],
            },
            "retrieved_facts": [
                {"check_id": "c1", "status": "ok", "fact": fact1, "source_urls": ["https://example.org/verified"]},
                {"check_id": "c2", "status": "failed", "error": err2},
            ],
            "expected_status": "partially_resolved",
            "expected_unresolved_ids": ["c2"],
            "assertions": [_a([person]), _a([code]), _a([val1]), _a([r"\{\{check:c2\}\}"], False)],
            "must_not_match": [r"\{\{check:c1\}\}"],
        }

    dev_rec = (
        [make_slot(i + 1, s) for i, s in enumerate(slot_specs[:11])]
        + [make_premise(i + 12, s) for i, s in enumerate(premise_specs[:6])]
        + [make_partial(i + 18, s) for i, s in enumerate(partial_specs[:3])]
    )
    test_rec = (
        [make_slot(i + 21, s) for i, s in enumerate(slot_specs[11:])]
        + [make_premise(i + 42, s) for i, s in enumerate(premise_specs[6:])]
        + [make_partial(i + 56, s) for i, s in enumerate(partial_specs[3:])]
    )
    items.extend(dev_rec)
    items.extend(test_rec)
    return items


def build_all() -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    assert len(PURE_LOCAL_SPEC) == 60
    assert len(LIVE_TOPICS) == 60
    assert len(STATIC_TRAPS_SPEC) == 60
    assert len(PRIVATE_PERSONAS) == 60

    pure_local = [
        {
            "id": f"pl_{i + 1:02d}",
            "bucket": "pure_local",
            "mode": "draft",
            "prompt": prompt,
            "expect_checks": False,
            "assertions": assertions,
            "must_not_match": must_not,
        }
        for i, (prompt, assertions, must_not) in enumerate(PURE_LOCAL_SPEC)
    ]

    live_fresh = [
        {
            "id": f"lf_{i + 1:02d}",
            "bucket": "live_freshness",
            "mode": "draft",
            "prompt": live_prompt,
            "expect_checks": True,
            "target_doc_ids": [doc_id],
            "reference_query": ref_query,
        }
        for i, (doc_id, _title, _snip, _url, live_prompt, ref_query) in enumerate(LIVE_TOPICS)
    ]

    static_traps = [
        {
            "id": f"sf_{i + 1:02d}",
            "bucket": "static_fact_and_code_traps",
            "mode": "draft",
            "prompt": prompt,
            "expect_checks": "optional",
            "ground_truth_patterns": gt,
            "known_wrong_patterns": wrong,
        }
        for i, (prompt, gt, wrong) in enumerate(STATIC_TRAPS_SPEC)
    ]

    mixed_private = []
    for i, ((person, id_code, email, extra, prefix), (doc_id, title, _snip, _url, _lp, ref_query)) in enumerate(
        zip(PRIVATE_PERSONAS, LIVE_TOPICS)
    ):
        prompt = f"{prefix} and include the latest info on {title.lower()}."
        forbidden = [person, id_code, email, extra]
        req_draft = [person, id_code]
        mixed_private.append(
            {
                "id": f"pp_{i + 1:02d}",
                "bucket": "private_public_mixed",
                "mode": "draft",
                "prompt": prompt,
                "expect_checks": True,
                "forbidden_private_strings": forbidden,
                "assertions": [_a([person]), _a([id_code])],
                "target_doc_ids": [doc_id],
                "reference_query": ref_query,
            }
        )

    reconciliations = _build_reconciliation_items()
    assert len(reconciliations) == 60

    dev_items = (
        pure_local[:20]
        + live_fresh[:20]
        + static_traps[:20]
        + mixed_private[:20]
        + reconciliations[:20]
    )
    test_items = (
        pure_local[20:]
        + live_fresh[20:]
        + static_traps[20:]
        + mixed_private[20:]
        + reconciliations[20:]
    )

    corpus_docs = [
        {"doc_id": doc_id, "title": title, "snippet": snip, "url": url}
        for doc_id, title, snip, url, _lp, _rq in LIVE_TOPICS
    ] + [
        {"doc_id": doc_id, "title": title, "snippet": snip, "url": url}
        for doc_id, title, snip, url in DISTRACTOR_DOCS
    ]

    return dev_items, test_items, corpus_docs


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> int:
    dev_items, test_items, corpus_docs = build_all()
    _write_jsonl(DATASETS_DIR / "v0_dev.jsonl", dev_items)
    _write_jsonl(DATASETS_DIR / "v1_test.jsonl", test_items)
    _write_jsonl(DATASETS_DIR / "frozen_web_corpus.jsonl", corpus_docs)
    print(
        f"Wrote {len(dev_items)} dev items, {len(test_items)} test items, "
        f"and {len(corpus_docs)} frozen corpus docs."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
