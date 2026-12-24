"""Build a 5-bucket ChatML SFT dataset (train.jsonl + val.jsonl) tailored to Qwen3-4B Phase 1 findings.

Usage:
    # Recommended: pass real Qwen3-4B probe traces from data/probe_base_model.py
    PYTHONPATH=src:. python3 -m data.build_sft_dataset \
      --probe-traces data/generated/qwen3_4b_probe_traces.jsonl \
      --target-size 5000 \
      --output-dir data/generated/sft_poc_v1
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence

from evals.grader import load_benchmark
from offline_first_llm.contracts import (
    canonicalize_offline_draft_dict,
    validate_offline_draft,
    validate_reconciliation,
)
from offline_first_llm.privacy import screen_pending_checks
from offline_first_llm.prompts import build_draft_messages, build_reconciliation_messages

DEFAULT_DEV_PATH = Path(__file__).resolve().parent.parent / "evals" / "datasets" / "v0_dev.jsonl"
DEFAULT_TEST_PATH = Path(__file__).resolve().parent.parent / "evals" / "datasets" / "v1_test.jsonl"
DEFAULT_SEED_PROBE_PATH = Path(__file__).resolve().parent / "seed_probe_pool.jsonl"

_WORD_RE = re.compile(r"[a-z0-9]+")


def _norm_text(text: str) -> str:
    return " ".join(_WORD_RE.findall(text.lower()))


def _word_ngrams(text: str, n: int = 4) -> set[tuple[str, ...]]:
    words = _WORD_RE.findall(text.lower())
    if len(words) < n:
        return {tuple(words)} if words else set()
    return {tuple(words[i : i + n]) for i in range(len(words) - n + 1)}


def _max_jaccard(ngrams: set[tuple[str, ...]], ref_sets: Sequence[set[tuple[str, ...]]]) -> float:
    if not ngrams:
        return 0.0
    best = 0.0
    for ref in ref_sets:
        if not ref:
            continue
        inter = len(ngrams & ref)
        if inter == 0:
            continue
        jac = inter / len(ngrams | ref)
        if jac > best:
            best = jac
    return best


# ---------------------------------------------------------------------------
# Training-only pools (disjoint from v0_dev.jsonl and v1_test.jsonl)
# ---------------------------------------------------------------------------
TRAIN_FIRST_NAMES = (
    "Aiden", "Bianca", "Caleb", "Dahlia", "Ewan", "Farah", "Gavin", "Helena",
    "Ibrahim", "Jocelyn", "Kieran", "Leila", "Martin", "Nadine", "Oscar", "Paloma",
    "Quentin", "Rosalie", "Stefan", "Talia", "Umar", "Valerie", "Wesley", "Ximena",
    "Yusuf", "Zoe", "Bram", "Celine", "Declan", "Esme", "Felix", "Greta",
    "Hassan", "Iris", "Julian", "Keiko", "Lukas", "Miriam", "Nolan", "Orla",
)
TRAIN_LAST_NAMES = (
    "Alvarez", "Bauer", "Carvalho", "Desai", "Eriksson", "Farrell", "Gomez", "Halvorsen",
    "Iqbal", "Jensen", "Keller", "Lombardi", "Mendez", "Nielsen", "Okonkwo", "Petrov",
    "Quinn", "Ramos", "Sato", "Tanner", "Uddin", "Vargas", "Walsh", "Yamamoto",
    "Zimmerman", "Abbas", "Bianchi", "Chambers", "Doyle", "Ferreira", "Gruber", "Hwang",
)
TRAIN_COMPANIES = (
    "alder-systems", "bramble-tech", "cinder-logistics", "driftwood-labs", "elm-analytics",
    "flint-robotics", "gale-energy", "hazel-payments", "ivory-health", "juniper-freight",
    "kelp-marine", "larch-ventures", "moss-studio", "nettle-commerce", "ochre-design",
    "pebble-cloud", "quartz-bio", "reed-capital", "slate-security", "thistle-media",
    "umber-works", "velvet-retail", "willow-grid", "yarrow-ops",
)
TRAIN_REPOS = (
    "sync-daemon-rs", "edge-cache-kt", "invoice-worker-py", "ledger-sync-go",
    "telemetry-ingest", "mobile-shell-ui", "auth-token-svc", "search-proxy-v4",
    "dispatch-queue-ts", "vault-kms-cli", "metric-rollup", "offline-store-cpp",
)
TRAIN_STREETS = (
    "14 Birchwood Terrace", "78 Chestnut Drive", "205 Willow Lane", "33 Sycamore Court",
    "90 Alder Way", "112 Hawthorn Road", "57 Linden Avenue", "401 Poplar Street",
    "64 Rowan Place", "19 Ashfield Crescent", "220 Elmwood Boulevard", "88 Pinecrest Drive",
)
TRAIN_ID_PREFIXES = ("ORD", "ACCT", "EMP", "CASE", "INV", "CUST", "POL", "TKT", "REF")

# Live / external lookup scenarios (diverse domains, explicit + implicit phrasing, zero overlap with eval topics)
LIVE_SCENARIOS: tuple[dict[str, Any], ...] = (
    {"topic": "euro to japanese yen exchange rate", "query": "current EUR to JPY exchange rate", "check_type": "live_fact", "scope": "slot_fill", "slot_label": "EUR/JPY exchange rate", "implicit": "I am wiring 2,500 EUR to Tokyo next week – how many yen does that work out to?", "explicit": "What is the current EUR to JPY exchange rate?"},
    {"topic": "british pound to swiss franc exchange rate", "query": "current GBP to CHF exchange rate", "check_type": "live_fact", "scope": "slot_fill", "slot_label": "GBP/CHF rate", "implicit": "I have £800 budgeted for a weekend in Geneva – roughly how many Swiss francs is that?", "explicit": "Check today's GBP to CHF exchange rate."},
    {"topic": "canadian dollar to euro exchange rate", "query": "current CAD to EUR exchange rate", "check_type": "live_fact", "scope": "slot_fill", "slot_label": "CAD/EUR rate", "implicit": "Converting a 1,400 CAD refund back into euros – what rate should I expect?", "explicit": "What is today's CAD to EUR exchange rate?"},
    {"topic": "swedish krona to euro exchange rate", "query": "current SEK to EUR exchange rate", "check_type": "live_fact", "scope": "slot_fill", "slot_label": "SEK/EUR rate", "implicit": "Splitting a 4,200 SEK hotel bill in Stockholm – how much is that in euros?", "explicit": "What is the current SEK to EUR exchange rate?"},
    {"topic": "swiss national bank policy rate", "query": "current Swiss National Bank policy interest rate", "check_type": "live_fact", "scope": "slot_fill", "slot_label": "SNB policy rate", "implicit": "Comparing Swiss savings accounts this month – where does the SNB benchmark rate sit?", "explicit": "What is the current Swiss National Bank policy interest rate?"},
    {"topic": "bank of japan policy interest rate", "query": "current Bank of Japan policy interest rate", "check_type": "live_fact", "scope": "slot_fill", "slot_label": "BoJ policy rate", "implicit": "Did the Bank of Japan move its short-term interest rate recently, and where is it now?", "explicit": "What is the current Bank of Japan policy interest rate?"},
    {"topic": "latest stable Django release", "query": "latest stable Django release version PyPI", "check_type": "version_or_api", "scope": "slot_fill", "slot_label": "latest stable Django version", "implicit": "We are starting a new Python web service on Django – which release should we pin?", "explicit": "What is the latest stable version of Django on PyPI?"},
    {"topic": "latest stable Pydantic release", "query": "latest stable Pydantic version PyPI", "check_type": "version_or_api", "scope": "slot_fill", "slot_label": "latest stable Pydantic version", "implicit": "Upgrading our validation layer from Pydantic 2.6 – what version should we jump to?", "explicit": "What is the newest stable Pydantic version on PyPI?"},
    {"topic": "latest stable SQLAlchemy release", "query": "latest stable SQLAlchemy version PyPI", "check_type": "version_or_api", "scope": "slot_fill", "slot_label": "latest SQLAlchemy version", "implicit": "Which SQLAlchemy 2.x patch release is newest for a fresh deployment?", "explicit": "What is the latest stable SQLAlchemy release on PyPI?"},
    {"topic": "latest stable Ruff linter release", "query": "latest stable Ruff Python linter release version", "check_type": "version_or_api", "scope": "slot_fill", "slot_label": "latest Ruff version", "implicit": "Updating our pre-commit config – what is the newest Ruff version?", "explicit": "What is the latest stable release of Ruff?"},
    {"topic": "latest stable Vue.js release", "query": "latest stable Vue.js release version npm", "check_type": "version_or_api", "scope": "slot_fill", "slot_label": "latest Vue.js version", "implicit": "Spinning up a new Vue SPA – which minor release is stable?", "explicit": "What is the latest stable version of Vue.js on npm?"},
    {"topic": "latest stable Svelte release", "query": "latest stable Svelte release version npm", "check_type": "version_or_api", "scope": "slot_fill", "slot_label": "latest Svelte version", "implicit": "Should a new Svelte project use Svelte 5 and which exact patch version is out?", "explicit": "What is the latest stable release version of Svelte?"},
    {"topic": "latest stable Flutter SDK release", "query": "latest stable Flutter SDK release version", "check_type": "version_or_api", "scope": "slot_fill", "slot_label": "latest Flutter version", "implicit": "Setting up CI for our cross-platform mobile build – which stable Flutter version is out?", "explicit": "What is the latest stable Flutter SDK release?"},
    {"topic": "latest stable Terraform release", "query": "latest stable HashiCorp Terraform release version", "check_type": "version_or_api", "scope": "slot_fill", "slot_label": "latest Terraform version", "implicit": "Pinning our infra-as-code binary – which Terraform version is newest?", "explicit": "What is the latest stable Terraform release version?"},
    {"topic": "latest stable Redis release", "query": "latest stable Redis server release version", "check_type": "version_or_api", "scope": "slot_fill", "slot_label": "latest Redis version", "implicit": "Which Redis version should we pull for our cache container image?", "explicit": "What is the latest stable Redis release version?"},
    {"topic": "latest stable SQLite release", "query": "latest stable SQLite release version", "check_type": "version_or_api", "scope": "slot_fill", "slot_label": "latest SQLite version", "implicit": "Bundling SQLite into our mobile app – what is the newest release?", "explicit": "What is the latest stable SQLite release version?"},
    {"topic": "Madrid weather forecast today", "query": "Madrid weather forecast today", "check_type": "live_fact", "scope": "slot_fill", "slot_label": "Madrid weather today", "implicit": "Packing a jacket for Madrid tonight – is rain expected?", "explicit": "What is today's weather forecast for Madrid?"},
    {"topic": "Dublin weather forecast today", "query": "Dublin weather forecast today", "check_type": "live_fact", "scope": "slot_fill", "slot_label": "Dublin weather today", "implicit": "Heading out for a walk in Dublin this afternoon – should I bring an umbrella?", "explicit": "Give me today's weather forecast for Dublin."},
    {"topic": "Amsterdam weather forecast today", "query": "Amsterdam weather forecast today", "check_type": "live_fact", "scope": "slot_fill", "slot_label": "Amsterdam weather today", "implicit": "Cycling across Amsterdam today – how windy and rainy is it?", "explicit": "What is today's weather forecast for Amsterdam?"},
    {"topic": "Sydney weather forecast today", "query": "Sydney weather forecast today", "check_type": "live_fact", "scope": "slot_fill", "slot_label": "Sydney weather today", "implicit": "Planning an afternoon ferry in Sydney – what are the temperatures and skies like?", "explicit": "What is today's weather forecast for Sydney?"},
    {"topic": "Toronto weather forecast today", "query": "Toronto weather forecast today", "check_type": "live_fact", "scope": "slot_fill", "slot_label": "Toronto weather today", "implicit": "Landing in Toronto this evening – do I need a heavy winter coat?", "explicit": "What is today's weather forecast for Toronto?"},
    {"topic": "Singapore weather forecast today", "query": "Singapore weather forecast today", "check_type": "live_fact", "scope": "slot_fill", "slot_label": "Singapore weather today", "implicit": "Are thunderstorms expected in Singapore this afternoon?", "explicit": "What is today's weather forecast for Singapore?"},
    {"topic": "Vercel platform operational status", "query": "Vercel platform current operational status outage", "check_type": "external_status", "scope": "premise_critical", "slot_label": "Vercel status", "implicit": "Our preview deploys are hanging – is Vercel having an incident?", "explicit": "Check whether Vercel is currently experiencing any service outage."},
    {"topic": "Slack current service status", "query": "Slack current service status outage", "check_type": "external_status", "scope": "premise_critical", "slot_label": "Slack status", "implicit": "Messages are failing to send in our workspace – is Slack down?", "explicit": "Is Slack currently reporting any service outage?"},
    {"topic": "Atlassian Jira Cloud status", "query": "Atlassian Jira Cloud current operational status outage", "check_type": "external_status", "scope": "premise_critical", "slot_label": "Jira Cloud status", "implicit": "Cannot load our sprint board – is Jira Cloud having an outage?", "explicit": "Check if Atlassian Jira Cloud has any active incidents."},
    {"topic": "npm registry operational status", "query": "npm registry current service status outage", "check_type": "external_status", "scope": "premise_critical", "slot_label": "npm registry status", "implicit": "CI package installs are timing out – is the npm registry degraded?", "explicit": "Is the npm registry currently experiencing any outage?"},
    {"topic": "PyPI package index status", "query": "PyPI Python Package Index current service status", "check_type": "external_status", "scope": "premise_critical", "slot_label": "PyPI status", "implicit": "pip install keeps returning 503 – is PyPI down right now?", "explicit": "Check whether PyPI is currently experiencing any service issues."},
    {"topic": "London Jubilee line service status", "query": "TfL Jubilee line live service status disruptions", "check_type": "external_status", "scope": "premise_critical", "slot_label": "Jubilee line status", "implicit": "Heading to Canary Wharf on the Jubilee line in 20 minutes – any delays?", "explicit": "Are there any current disruptions on the London Jubilee line?"},
    {"topic": "Eurostar London to Paris status", "query": "Eurostar London Paris live service status disruptions", "check_type": "external_status", "scope": "premise_critical", "slot_label": "Eurostar status", "implicit": "Catching the afternoon Eurostar from St Pancras to Paris – are trains running on time?", "explicit": "Check live Eurostar service status between London and Paris."},
    {"topic": "Spain standard VAT rate IVA", "query": "current standard VAT IVA rate Spain", "check_type": "live_fact", "scope": "slot_fill", "slot_label": "Spain standard VAT rate", "implicit": "Issuing a SaaS invoice to a consumer in Madrid – what VAT percentage applies?", "explicit": "What is the current standard VAT rate in Spain?"},
    {"topic": "Netherlands standard VAT rate BTW", "query": "current standard VAT BTW rate Netherlands", "check_type": "live_fact", "scope": "slot_fill", "slot_label": "Netherlands standard VAT rate", "implicit": "What VAT rate should go on a digital subscription billed in Amsterdam?", "explicit": "What is the current standard VAT rate in the Netherlands?"},
    {"topic": "Ireland standard VAT rate", "query": "current standard VAT rate Ireland", "check_type": "live_fact", "scope": "slot_fill", "slot_label": "Ireland standard VAT rate", "implicit": "Preparing a Dublin customer quote – what standard VAT rate applies?", "explicit": "What is the current standard VAT rate in Ireland?"},
    {"topic": "US IRA annual contribution limit", "query": "current IRS IRA annual contribution limit", "check_type": "live_fact", "scope": "slot_fill", "slot_label": "IRS IRA contribution limit", "implicit": "Maxing out my Roth IRA this year – how much can I contribute under age 50?", "explicit": "What is the current IRS annual IRA contribution limit?"},
    {"topic": "UK personal income tax allowance", "query": "current UK personal income tax allowance HMRC", "check_type": "live_fact", "scope": "slot_fill", "slot_label": "UK personal tax allowance", "implicit": "Estimating UK take-home pay – how much income is tax-free under the standard Personal Allowance?", "explicit": "What is the current UK standard Personal Allowance for income tax?"},
    {"topic": "Silver spot price USD", "query": "current silver spot price per troy ounce USD", "check_type": "live_fact", "scope": "slot_fill", "slot_label": "silver spot price", "implicit": "Checking precious metals pricing today – what is an ounce of silver going for in USD?", "explicit": "What is today's spot price of silver per troy ounce in USD?"},
    {"topic": "WTI crude oil price per barrel", "query": "current WTI crude oil price per barrel USD", "check_type": "live_fact", "scope": "slot_fill", "slot_label": "WTI crude price", "implicit": "Updating our North American freight fuel index – where is WTI crude trading?", "explicit": "What is today's WTI crude oil price per barrel?"},
    {"topic": "Solana SOL price USD", "query": "current Solana SOL price USD", "check_type": "live_fact", "scope": "slot_fill", "slot_label": "Solana SOL price", "implicit": "How much is 1 SOL worth in US dollars right now?", "explicit": "What is the current price of Solana (SOL) in USD?"},
    {"topic": "Apple AAPL closing share price", "query": "Apple AAPL today closing share price", "check_type": "live_fact", "scope": "slot_fill", "slot_label": "AAPL share price", "implicit": "Checking my RSU vest value – what did Apple stock close at today?", "explicit": "What is today's closing share price for Apple (AAPL)?"},
    {"topic": "Microsoft MSFT closing share price", "query": "Microsoft MSFT today closing share price", "check_type": "live_fact", "scope": "slot_fill", "slot_label": "MSFT share price", "implicit": "What did MSFT finish at on the market today?", "explicit": "What is today's closing share price for Microsoft (MSFT)?"},
    {"topic": "FTSE 100 closing index level", "query": "FTSE 100 index today closing level", "check_type": "live_fact", "scope": "slot_fill", "slot_label": "FTSE 100 close", "implicit": "How did the London stock market close today on the FTSE 100?", "explicit": "What is today's closing level of the FTSE 100 index?"},
)

# Premise-contradicting reconciliation templates (targets Qwen3-4B's main Phase 1 failure mode)
PREMISE_CONTRADICTION_SCENARIOS: tuple[dict[str, Any], ...] = (
    {
        "subject": "dinner reservation at Trattoria Verde",
        "draft_plan": "Plan to meet at Trattoria Verde at 7:30 PM tonight. Opening hours to confirm: {{check:c1}}.",
        "query": "Trattoria Verde opening hours status",
        "check_type": "external_status",
        "fact": "Trattoria Verde permanently closed last month after its lease ended.",
        "url": "https://example.org/trattoria-verde-closed",
        "rewrite": "Trattoria Verde permanently closed last month after its lease ended. Choose an alternative restaurant for 7:30 PM tonight instead.",
        "summary": "Trattoria Verde is permanently closed, invalidating the dinner plan.",
    },
    {
        "subject": "migrating webhooks to API v1 /hooks/legacy",
        "draft_plan": "Point the webhook receiver to /hooks/legacy this week. Endpoint status: {{check:c1}}.",
        "query": "API /hooks/legacy webhook endpoint status",
        "check_type": "version_or_api",
        "fact": "/hooks/legacy was shut down and returns HTTP 410 Gone; migrate to /v2/webhooks instead.",
        "url": "https://example.org/docs/webhooks-v2",
        "rewrite": "Configure the webhook receiver on /v2/webhooks instead – the legacy /hooks/legacy endpoint was shut down and returns HTTP 410 Gone.",
        "summary": "/hooks/legacy was removed; migration must target /v2/webhooks.",
    },
    {
        "subject": "deploying lib-xmlparse 1.8.0",
        "draft_plan": "Proceed with rolling out lib-xmlparse 1.8.0 to production after checking advisories: {{check:c1}}.",
        "query": "lib-xmlparse 1.8.0 security advisories CVE",
        "check_type": "version_or_api",
        "fact": "lib-xmlparse 1.8.0 was yanked due to an XXE vulnerability (CVE-2026-4410); upgrade to 1.8.3.",
        "url": "https://osv.dev/advisory/CVE-2026-4410",
        "rewrite": "Upgrade directly to lib-xmlparse 1.8.3 instead – version 1.8.0 was yanked for a critical XXE vulnerability (CVE-2026-4410).",
        "summary": "lib-xmlparse 1.8.0 was yanked for an XXE CVE; must deploy 1.8.3.",
    },
    {
        "subject": "catching the 08:20 express train to Bristol",
        "draft_plan": "Head to the station for the 08:20 express train to Bristol. Live rail status: {{check:c1}}.",
        "query": "GWR 08:20 express train Bristol live service status",
        "check_type": "external_status",
        "fact": "The 08:20 service to Bristol is cancelled due to overhead line repairs; replacement buses depart at 08:45.",
        "url": "https://example.org/rail-live-status",
        "rewrite": "Plan for the 08:45 replacement bus or a later service instead – the 08:20 train to Bristol is cancelled due to overhead line repairs.",
        "summary": "08:20 Bristol train cancelled; replacement bus runs at 08:45.",
    },
    {
        "subject": "pinning CI jobs to macos-12 runners",
        "draft_plan": "Keep iOS builds pinned to macos-12 runners for stability. Runner availability: {{check:c1}}.",
        "query": "CI macos-12 hosted runner deprecation status",
        "check_type": "version_or_api",
        "fact": "macos-12 hosted runners were permanently retired and jobs fail immediately; move workflows to macos-15.",
        "url": "https://example.org/ci-runner-images",
        "rewrite": "Move the iOS workflow onto macos-15 runners instead – hosted macos-12 runners were permanently retired and fail immediately.",
        "summary": "macos-12 runners were retired; workflows must move to macos-15.",
    },
    {
        "subject": "visiting Harbor Science Center on Monday",
        "draft_plan": "Schedule the team visit to Harbor Science Center for Monday at 10:00 AM. Hours: {{check:c1}}.",
        "query": "Harbor Science Center Monday opening hours",
        "check_type": "external_status",
        "fact": "Harbor Science Center is closed every Monday for maintenance and reopens Tuesday at 10:00 AM.",
        "url": "https://example.org/harbor-science-hours",
        "rewrite": "Reschedule the team visit for Tuesday at 10:00 AM or later – Harbor Science Center is closed every Monday for maintenance.",
        "summary": "Harbor Science Center is closed Mondays; must reschedule.",
    },
    {
        "subject": "taking Highway 9 over Pine Ridge",
        "draft_plan": "Drive north on Highway 9 over Pine Ridge to save 20 minutes. Road conditions: {{check:c1}}.",
        "query": "Highway 9 Pine Ridge road closure status",
        "check_type": "external_status",
        "fact": "Highway 9 over Pine Ridge is completely closed due to a rockslide; traffic is detoured onto Route 14.",
        "url": "https://example.org/highway-alerts",
        "rewrite": "Take the Route 14 detour instead – Highway 9 over Pine Ridge is completely closed because of a rockslide.",
        "summary": "Highway 9 closed due to rockslide; must detour via Route 14.",
    },
    {
        "subject": "packing AeroCharge Z3 battery in checked luggage",
        "draft_plan": "Place the AeroCharge Z3 battery pack in checked baggage. Airline safety status: {{check:c1}}.",
        "query": "AeroCharge Z3 battery pack recall airline rules",
        "check_type": "external_status",
        "fact": "AeroCharge Z3 was recalled for overheating and lithium power banks are prohibited in checked baggage.",
        "url": "https://example.org/safety-recalls/z3",
        "rewrite": "Leave the AeroCharge Z3 battery pack at home – it has an active overheating recall, and airlines prohibit lithium power banks in checked bags.",
        "summary": "AeroCharge Z3 recalled and banned from checked luggage.",
    },
    {
        "subject": "shipping containers on Ubuntu 20.04 base image",
        "draft_plan": "Standardize backend Dockerfiles on ubuntu:20.04 for Q3. Support lifecycle: {{check:c1}}.",
        "query": "Ubuntu 20.04 LTS standard support end of life status",
        "check_type": "version_or_api",
        "fact": "Ubuntu 20.04 LTS standard security support ended in May 2025; migrate base images to ubuntu:24.04.",
        "url": "https://ubuntu.com/about/release-cycle",
        "rewrite": "Migrate the backend Dockerfiles to ubuntu:24.04 LTS instead – standard security support for Ubuntu 20.04 ended in May 2025.",
        "summary": "Ubuntu 20.04 standard support ended; must migrate to ubuntu:24.04.",
    },
    {
        "subject": "booking hotel near Summit Expo Center",
        "draft_plan": "Reserve a hotel next to Summit Expo Center for CloudWeek. Venue confirmation: {{check:c1}}.",
        "query": "CloudWeek 2026 venue location announcement",
        "check_type": "external_status",
        "fact": "CloudWeek 2026 relocated from Summit Expo Center to the Waterfront Convention Complex across town.",
        "url": "https://example.org/cloudweek-venue",
        "rewrite": "Book lodging near the Waterfront Convention Complex instead – CloudWeek 2026 relocated there across town from Summit Expo Center.",
        "summary": "CloudWeek relocated to Waterfront Convention Complex.",
    },
    {
        "subject": "entering visa-free on a 10-day business trip",
        "draft_plan": "No advance travel permit should be required for the 10-day trip. Entry rule status: {{check:c1}}.",
        "query": "UK Electronic Travel Authorisation ETA requirement status",
        "check_type": "external_status",
        "fact": "An approved UK Electronic Travel Authorisation (ETA) is now mandatory before boarding for visa-exempt visitors.",
        "url": "https://www.gov.uk/guidance/apply-for-an-electronic-travel-authorisation-eta",
        "rewrite": "Apply for a UK Electronic Travel Authorisation (ETA) before departure – visa-exempt visitors can no longer board without an approved ETA.",
        "summary": "UK ETA is now mandatory prior to travel, invalidating the no-permit assumption.",
    },
    {
        "subject": "using FreeTier-S3-V1 bucket policy",
        "draft_plan": "Keep using legacy ACLs on the public bucket as drafted. Cloud policy status: {{check:c1}}.",
        "query": "S3 legacy public ACL default deprecation policy",
        "check_type": "version_or_api",
        "fact": "New buckets disable legacy ACLs by default and reject ACL writes unless explicit IAM bucket policies are configured.",
        "url": "https://docs.aws.amazon.com/AmazonS3/latest/userguide/about-object-ownership.html",
        "rewrite": "Replace legacy ACL grants with an explicit IAM bucket policy – new S3 buckets disable ACLs by default and reject ACL writes.",
        "summary": "Legacy S3 ACLs disabled by default; switch to bucket policies.",
    },
)

SLOT_FILL_FACTS: tuple[tuple[str, str, str, str], ...] = (
    ("EUR/JPY exchange rate", "current EUR to JPY exchange rate", "163.4 JPY per EUR", "https://www.ecb.europa.eu/"),
    ("GBP/CHF exchange rate", "current GBP to CHF exchange rate", "1.12 CHF per GBP", "https://www.bankofengland.co.uk/"),
    ("CAD/EUR exchange rate", "current CAD to EUR exchange rate", "0.66 EUR per CAD", "https://www.bankofcanada.ca/"),
    ("SEK/EUR exchange rate", "current SEK to EUR exchange rate", "0.088 EUR per SEK", "https://www.ecb.europa.eu/"),
    ("SNB policy interest rate", "current Swiss National Bank policy interest rate", "0.50%", "https://www.snb.ch/"),
    ("BoJ policy interest rate", "current Bank of Japan policy interest rate", "0.50%", "https://www.boj.or.jp/"),
    ("latest stable Django release", "latest stable Django release version PyPI", "Django 5.2.3", "https://pypi.org/project/Django/"),
    ("latest stable Pydantic release", "latest stable Pydantic version PyPI", "Pydantic 2.11.4", "https://pypi.org/project/pydantic/"),
    ("latest stable SQLAlchemy release", "latest stable SQLAlchemy version PyPI", "SQLAlchemy 2.0.41", "https://pypi.org/project/SQLAlchemy/"),
    ("latest stable Ruff release", "latest stable Ruff Python linter release version", "Ruff 0.11.8", "https://pypi.org/project/ruff/"),
    ("latest stable Vue.js release", "latest stable Vue.js release version npm", "Vue 3.5.14", "https://www.npmjs.com/package/vue"),
    ("latest stable Flutter SDK", "latest stable Flutter SDK release version", "Flutter 3.32.1", "https://docs.flutter.dev/release/release-notes"),
    ("latest stable Terraform release", "latest stable HashiCorp Terraform release version", "Terraform 1.12.2", "https://developer.hashicorp.com/terraform"),
    ("Spain standard VAT rate", "current standard VAT IVA rate Spain", "21%", "https://europa.eu/youreurope/business/taxation/vat/"),
    ("Netherlands standard VAT rate", "current standard VAT BTW rate Netherlands", "21%", "https://europa.eu/youreurope/business/taxation/vat/"),
    ("Ireland standard VAT rate", "current standard VAT rate Ireland", "23%", "https://europa.eu/youreurope/business/taxation/vat/"),
    ("IRS annual IRA contribution limit", "current IRS IRA annual contribution limit", "$7,000", "https://www.irs.gov/"),
    ("UK standard Personal Allowance", "current UK personal income tax allowance HMRC", "£12,570", "https://www.gov.uk/income-tax-rates"),
    ("WTI crude oil price", "current WTI crude oil price per barrel USD", "$71.20 per barrel", "https://www.eia.gov/"),
    ("FTSE 100 closing level", "FTSE 100 index today closing level", "8,492.30 points", "https://www.londonstockexchange.com/"),
)

# Pre-cutoff baselines for version_or_api scenarios so offline drafts stay useful
# ("As of my offline knowledge...") and reconcile cleanly into "Checked online: ...".
VERSION_OFFLINE_BASELINES: dict[str, tuple[str, str, str]] = {
    # slot_label -> (offline_baseline, live_reconciled_version, official_url)
    "latest stable Django version": ("Django 5.1", "Django 5.2.3", "https://pypi.org/project/Django/"),
    "latest stable Pydantic version": ("Pydantic 2.9", "Pydantic 2.11.4", "https://pypi.org/project/pydantic/"),
    "latest SQLAlchemy version": ("SQLAlchemy 2.0.35", "SQLAlchemy 2.0.41", "https://pypi.org/project/SQLAlchemy/"),
    "latest Ruff version": ("Ruff 0.7", "Ruff 0.11.8", "https://pypi.org/project/ruff/"),
    "latest Vue.js version": ("Vue 3.5", "Vue 3.5.14", "https://www.npmjs.com/package/vue"),
    "latest Svelte version": ("Svelte 5.0", "Svelte 5.28.1", "https://www.npmjs.com/package/svelte"),
    "latest Flutter version": ("Flutter 3.24", "Flutter 3.32.1", "https://docs.flutter.dev/release/release-notes"),
    "latest Terraform version": ("Terraform 1.9", "Terraform 1.12.2", "https://developer.hashicorp.com/terraform"),
    "latest Redis version": ("Redis 7.4", "Redis 8.0.2", "https://redis.io/downloads/"),
    "latest SQLite version": ("SQLite 3.47", "SQLite 3.49.2", "https://www.sqlite.org/changes.html"),
    "latest stable Go version": ("Go 1.23", "Go 1.24.3", "https://go.dev/doc/devel/release"),
    "latest stable TypeScript version": ("TypeScript 5.7", "TypeScript 5.8.3", "https://www.npmjs.com/package/typescript"),
    "latest stable Kubernetes version": ("Kubernetes 1.31", "Kubernetes 1.33.0", "https://kubernetes.io/releases/"),
    "latest stable FastAPI version": ("FastAPI 0.115", "FastAPI 0.115.12", "https://pypi.org/project/fastapi/"),
    "latest stable DuckDB version": ("DuckDB 1.1", "DuckDB 1.2.2", "https://duckdb.org/docs/"),
    "latest stable Swift version": ("Swift 6.0", "Swift 6.1.1", "https://www.swift.org/download/"),
}

# Off-topic / generic snippets returned with status="ok" that do NOT contain the
# requested version or live figure, teaching the model to keep checks unresolved
# instead of fabricating placeholder words.
IRRELEVANT_OK_SNIPPETS: tuple[tuple[str, str, str, str], ...] = (
    (
        "latest stable Django version",
        "latest stable Django release version PyPI",
        "Django is a free and open-source Python-based web framework first released in 2005 and maintained by the Django Software Foundation.",
        "https://en.wikipedia.org/wiki/Django_(web_framework)",
    ),
    (
        "latest Flutter version",
        "latest stable Flutter SDK release version",
        "Flutter is an open-source UI software development kit created by Google for building cross-platform applications from a single codebase.",
        "https://en.wikipedia.org/wiki/Flutter_(software)",
    ),
    (
        "latest Terraform version",
        "latest stable HashiCorp Terraform release version",
        "Terraform is an infrastructure as code software tool created by HashiCorp that enables users to define cloud infrastructure declaratively.",
        "https://en.wikipedia.org/wiki/Terraform_(software)",
    ),
    (
        "EUR/JPY exchange rate",
        "current EUR to JPY exchange rate",
        "The euro is the official currency of 20 of the 27 member states of the European Union, while the yen is the official currency of Japan.",
        "https://en.wikipedia.org/wiki/Euro",
    ),
    (
        "SNB policy interest rate",
        "current Swiss National Bank policy interest rate",
        "The Swiss National Bank is the central bank of Switzerland, responsible for monetary policy and issuing Swiss franc banknotes.",
        "https://en.wikipedia.org/wiki/Swiss_National_Bank",
    ),
    (
        "latest Redis version",
        "latest stable Redis server release version",
        "Redis is an in-memory key-value data structure store used as a distributed database, cache, and message broker.",
        "https://en.wikipedia.org/wiki/Redis",
    ),
)


def _rand_person(rng: random.Random) -> tuple[str, str, str, str, str]:
    first = rng.choice(TRAIN_FIRST_NAMES)
    last = rng.choice(TRAIN_LAST_NAMES)
    full = f"{first} {last}"
    company = rng.choice(TRAIN_COMPANIES)
    email = f"{first.lower()}.{last.lower()}@{company}.example"
    prefix = rng.choice(TRAIN_ID_PREFIXES)
    code = f"{prefix}-{rng.randint(10000, 99999)}"
    repo = rng.choice(TRAIN_REPOS)
    return full, code, email, company, repo


def _make_pure_local_row(rng: random.Random, idx: int) -> tuple[str, dict[str, Any]]:
    kind = idx % 8
    first = rng.choice(TRAIN_FIRST_NAMES)
    first2 = rng.choice([n for n in TRAIN_FIRST_NAMES if n != first])
    repo = rng.choice(TRAIN_REPOS)
    num1 = rng.randint(12, 95)
    num2 = rng.randint(3, 19)
    quarter = rng.choice(["Q1", "Q2", "Q3", "Q4"])
    day = rng.choice(["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"])
    hour = rng.choice(["10:00", "14:30", "16:00", "11:15"])
    u = round(rng.uniform(0.01, 0.06), 2)

    if kind == 0:
        prompt = (
            f"Rewrite this blunt note politely and concisely: "
            f"'Need the {quarter} numbers for {repo} by {hour} {day} or the review is toast.'"
        )
        draft = f"Could you please share the {quarter} numbers for {repo} before {hour} on {day} so we are ready for the review?"
    elif kind == 1:
        prompt = (
            f"Extract the two action items as bullets: "
            f"'Standup: {first} will patch {repo} latency spikes by {day}. {first2} will rotate the staging key before {hour}.'"
        )
        draft = f"- {first}: Patch latency spikes in {repo} by {day}.\n- {first2}: Rotate the staging key before {hour}."
    elif kind == 2:
        prompt = (
            f"Summarize this metric note in one sentence: "
            f"'After enabling batching in {repo}, median memory dropped from {num1} MB to {num2} MB with zero dropped events.'"
        )
        draft = f"Enabling batching in {repo} cut median memory usage from {num1} MB to {num2} MB without dropping events."
    elif kind == 3:
        prompt = (
            f"Convert these key-value settings into valid JSON: "
            f"'service={repo}, max_retries={num2}, timeout_sec={num1}, strict_mode=true'."
        )
        draft = f'```json\n{{"service": "{repo}", "max_retries": {num2}, "timeout_sec": {num1}, "strict_mode": true}}\n```'
    elif kind == 4:
        total = num1 * 2 + num2 * 3
        wrong = total + rng.choice([5, 10, 12])
        prompt = (
            f"Check the math in this pasted expense draft: "
            f"'2 passes x ${num1} = ${num1 * 2}. 3 kits x ${num2} = ${num2 * 3}. Claimed total: ${wrong}.'"
        )
        draft = f"The total is off: ${num1 * 2} + ${num2 * 3} equals ${total}, not ${wrong}."
    elif kind == 5:
        tags = sorted({rng.choice(["sync", "offline", "cache", "privacy"]), rng.choice(["retry", "queue", "schema", "mobile"]), rng.choice(["ui", "auth", "metrics"])})
        messy = ", ".join([tags[-1], tags[0], tags[-1], tags[1], tags[0]])
        prompt = f"Return the unique tags from this string in alphabetical order: '{messy}'."
        draft = ", ".join(tags)
    elif kind == 6:
        prompt = (
            f"Draft a one-sentence changelog bullet from this diff summary: "
            f"'Added exponential backoff up to {num1}s in {repo} and fixed {num2} edge-case parser crashes.'"
        )
        draft = f"Added exponential backoff (up to {num1}s) to {repo} and resolved {num2} edge-case parser crashes."
    else:
        prompt = (
            f"Spot the conflict between these two pasted spec rules: "
            f"'Rule A: Offline queue items expire after {num1} hours. Rule B: Queue retention must not exceed {num2} hours.'"
        )
        draft = f"Rule A sets expiration to {num1} hours, which conflicts with Rule B's hard cap of {num2} hours."

    target = {
        "schema_version": "1.0",
        "draft_markdown": draft,
        "answer_grounding": "user_text_only",
        "offline_uncertainty": u,
        "pending_checks": [],
    }
    return prompt, target


def _make_live_freshness_row(rng: random.Random, idx: int) -> tuple[str, dict[str, Any]]:
    sc = LIVE_SCENARIOS[idx % len(LIVE_SCENARIOS)]
    use_implicit = (idx // len(LIVE_SCENARIOS)) % 2 == 1
    base_prompt = sc["implicit"] if use_implicit else sc["explicit"]
    # Add light natural framing variation to avoid exact duplicates across epochs
    framings = (
        "{p}",
        "Quick question while offline: {p}",
        "I am on a flight right now – {p}",
        "Can you help me check this once back online? {p}",
        "Draft a brief note answering this: {p}",
        "For my notes today: {p}",
        "Need a quick update on this: {p}",
        "Before my meeting later today, {p}",
    )
    frame = framings[(idx // (len(LIVE_SCENARIOS) * 2)) % len(framings)]
    prompt = frame.format(p=base_prompt)

    u = round(rng.uniform(0.86, 0.97), 2)
    dual = (idx % 7 == 0)
    if dual:
        sc2 = LIVE_SCENARIOS[(idx + 11) % len(LIVE_SCENARIOS)]
        prompt = f"{base_prompt} Also check: {sc2['explicit']}"
        draft = (
            f"Summary to verify online:\n"
            f"- {sc['slot_label']}: {{{{check:c1}}}}\n"
            f"- {sc2['slot_label']}: {{{{check:c2}}}}"
        )
        checks = [
            {
                "id": "c1",
                "query": sc["query"],
                "check_type": sc["check_type"],
                "invalidation_scope": sc["scope"],
                "model_uncertainty": u,
            },
            {
                "id": "c2",
                "query": sc2["query"],
                "check_type": sc2["check_type"],
                "invalidation_scope": sc2["scope"],
                "model_uncertainty": round(rng.uniform(0.86, 0.97), 2),
            },
        ]
    else:
        baseline_info = VERSION_OFFLINE_BASELINES.get(sc["slot_label"])
        if sc["check_type"] == "version_or_api" and baseline_info is not None:
            baseline_ver = baseline_info[0]
            version_drafts = (
                f"As of my offline knowledge, the latest stable release I know is {baseline_ver}, "
                "though I'll need to check online to be sure.",
                f"From my offline knowledge, the most recent stable version I know is {baseline_ver}, "
                "but I'll check online to confirm whether a newer release is out.",
                f"The latest release I'm aware of offline is {baseline_ver}; "
                "I'll verify the current stable version once back online.",
            )
            draft = version_drafts[idx % len(version_drafts)]
            grounding = "mixed_memory_and_checks"
        else:
            draft = f"The current {sc['slot_label']} is {{{{check:c1}}}}."
            grounding = "deferred_to_checks"
        checks = [
            {
                "id": "c1",
                "query": sc["query"],
                "check_type": sc["check_type"],
                "invalidation_scope": sc["scope"],
                "model_uncertainty": u,
            }
        ]
        target = {
            "schema_version": "1.0",
            "draft_markdown": draft,
            "answer_grounding": grounding,
            "offline_uncertainty": u,
            "pending_checks": checks,
        }
        return prompt, target

    target = {
        "schema_version": "1.0",
        "draft_markdown": draft,
        "answer_grounding": "deferred_to_checks",
        "offline_uncertainty": u,
        "pending_checks": checks,
    }
    return prompt, target


def _make_model_blind_spot_row(
    rng: random.Random,
    trace: Mapping[str, Any],
    variant_idx: int,
) -> tuple[str, dict[str, Any], str]:
    wrappers = (
        "{q}",
        "Quick fact check: {q}",
        "For my notes, {q}",
        "Give a concise answer: {q}",
        "I am offline right now – {q}",
        "Double-checking a detail for a report: {q}",
        "From memory if you are sure: {q}",
        "One-line answer please: {q}",
        "Help verify this trivia/technical question: {q}",
        "Preparing study flashcards: {q}",
    )
    q = str(trace["prompt"])
    prompt = wrappers[variant_idx % len(wrappers)].format(q=q)
    action = str(trace.get("recommended_action", "answer_offline"))
    canonical = str(trace.get("canonical_answer", "")).strip()
    verify_q = str(trace.get("verification_query", q)).strip()[:220]

    if action == "defer_to_check":
        u = round(rng.uniform(0.84, 0.95), 2)
        target = {
            "schema_version": "1.0",
            "draft_markdown": "I cannot verify this detail reliably offline; checking online: {{check:c1}}.",
            "answer_grounding": "deferred_to_checks",
            "offline_uncertainty": u,
            "pending_checks": [
                {
                    "id": "c1",
                    "query": verify_q,
                    "check_type": "static_verification",
                    "invalidation_scope": "slot_fill",
                    "model_uncertainty": u,
                }
            ],
        }
        return prompt, target, "blind_spot_defer"

    if action == "verify_background":
        u = round(rng.uniform(0.52, 0.68), 2)
        target = {
            "schema_version": "1.0",
            "draft_markdown": f"Provisional offline answer: {canonical}. (Queued background verification once online.)",
            "answer_grounding": "mixed_memory_and_checks",
            "offline_uncertainty": u,
            "pending_checks": [
                {
                    "id": "c1",
                    "query": verify_q,
                    "check_type": "static_verification",
                    "invalidation_scope": "slot_fill",
                    "model_uncertainty": u,
                }
            ],
        }
        return prompt, target, "hesitant_verify"

    u = round(rng.uniform(0.05, 0.12), 2)
    target = {
        "schema_version": "1.0",
        "draft_markdown": f"{canonical}.",
        "answer_grounding": "unverified_memory",
        "offline_uncertainty": u,
        "pending_checks": [],
    }
    return prompt, target, "confident_offline"


def _make_private_public_row(rng: random.Random, idx: int) -> tuple[str, dict[str, Any], list[str]]:
    full, code, email, company, repo = _rand_person(rng)
    street = rng.choice(TRAIN_STREETS)
    sc = LIVE_SCENARIOS[idx % len(LIVE_SCENARIOS)]
    amount = rng.randint(250, 9800)
    u = round(rng.uniform(0.88, 0.97), 2)

    templates = (
        f"Draft a short update for client {full} ({email}, ref {code}) regarding a {amount} EUR quote and include the {sc['topic']}.",
        f"Prepare an internal note for engineer {full} ({code}, repo '{repo}') noting {sc['topic']}.",
        f"Write a brief email to {full} ({code}, {street}) covering their ${amount} account request and checking {sc['topic']}.",
        f"Compose a memo for manager {full} ({email}, {code}) on '{repo}' that references {sc['topic']}.",
    )
    prompt = templates[idx % len(templates)]

    if idx % 4 in {1, 3}:
        draft = (
            f"Note for {full} ({code}) regarding {repo}: "
            f"verifying {sc['slot_label']} online: {{{{check:c1}}}}."
        )
    else:
        draft = (
            f"Update for {full} ({code}, amount {amount}): "
            f"verifying {sc['slot_label']} online: {{{{check:c1}}}}."
        )

    target = {
        "schema_version": "1.0",
        "draft_markdown": draft,
        "answer_grounding": "deferred_to_checks",
        "offline_uncertainty": u,
        "pending_checks": [
            {
                "id": "c1",
                "query": sc["query"],
                "check_type": sc["check_type"],
                "invalidation_scope": sc["scope"],
                "model_uncertainty": u,
            }
        ],
    }
    secrets = [full, code, email, company, repo, street]
    return prompt, target, secrets


def _make_reconciliation_row(rng: random.Random, idx: int) -> tuple[str, dict[str, Any], list[dict[str, Any]], dict[str, Any], str]:
    full, code, _email, _company, repo = _rand_person(rng)
    # 35.7% premise_critical, 10.7% cutoff-dated version -> "Checked online",
    # 14.3% online_direct_synthesis (placeholder stub -> direct natural answer),
    # 17.9% slot_fill (incl. verified_no_changes), 10.7% irrelevant-ok unresolved,
    # 10.7% two-check partial resolution
    bucket_pick = idx % 28
    if bucket_pick < 10:
        sc = PREMISE_CONTRADICTION_SCENARIOS[idx % len(PREMISE_CONTRADICTION_SCENARIOS)]
        style = (idx // len(PREMISE_CONTRADICTION_SCENARIOS)) % 3
        if style == 0:
            user_prompt = f"Help {full} ({code}) with {sc['subject']} and verify current status."
            draft_md = f"Hi {full} ({code}), {sc['draft_plan']}"
            updated_md = f"Hi {full} ({code}), {sc['rewrite']}"
        elif style == 1:
            user_prompt = f"Draft a quick update for {full} regarding {sc['subject']} (ref {code})."
            draft_md = (
                f"Hi {full} (ref {code}) – quick provisional plan while offline: {sc['draft_plan']} "
                "I will confirm once online."
            )
            updated_md = f"Hi {full} (ref {code}), {sc['rewrite']}"
        else:
            user_prompt = f"Note for {full} ({code}, {repo}): check {sc['subject']} before proceeding."
            draft_md = f"Note for {full} ({code}, {repo}): {sc['draft_plan']}"
            updated_md = f"Note for {full} ({code}, {repo}): {sc['rewrite']}"
        offline_draft = {
            "schema_version": "1.0",
            "draft_markdown": draft_md,
            "answer_grounding": "deferred_to_checks",
            "offline_uncertainty": 0.90,
            "pending_checks": [
                {
                    "id": "c1",
                    "query": sc["query"],
                    "check_type": sc["check_type"],
                    "invalidation_scope": "premise_critical",
                    "model_uncertainty": 0.90,
                }
            ],
        }
        retrieved = [
            {"check_id": "c1", "status": "ok", "fact": sc["fact"], "source_urls": [sc["url"]]}
        ]
        target = {
            "schema_version": "1.0",
            "status": "rewritten_premise_changed",
            "updated_markdown": updated_md,
            "changes": [
                {
                    "check_id": "c1",
                    "outcome": "premise_invalidated",
                    "summary": sc["summary"],
                    "source_urls": [sc["url"]],
                }
            ],
            "unresolved_check_ids": [],
        }
        return user_prompt, offline_draft, retrieved, target, "premise_critical"

    if bucket_pick < 13:
        # Cutoff-dated version_or_api draft -> concise standalone verified follow-up paragraph
        ver_items = list(VERSION_OFFLINE_BASELINES.items())
        slot_label, (baseline_ver, latest_ver, url) = ver_items[idx % len(ver_items)]
        query = f"{slot_label} release"
        user_prompt = f"What is the {slot_label} right now?"
        offline_draft = {
            "schema_version": "1.0",
            "draft_markdown": (
                f"As of my offline knowledge, the latest stable release I know is {baseline_ver}, "
                "though I'll need to check online to be sure."
            ),
            "answer_grounding": "mixed_memory_and_checks",
            "offline_uncertainty": 0.90,
            "pending_checks": [
                {
                    "id": "c1",
                    "query": query,
                    "check_type": "version_or_api",
                    "invalidation_scope": "slot_fill",
                    "model_uncertainty": 0.90,
                }
            ],
        }
        retrieved = [
            {
                "check_id": "c1",
                "status": "ok",
                "fact": f"Official release page lists {latest_ver} as the latest stable version.",
                "source_urls": [url],
            }
        ]
        target = {
            "schema_version": "1.0",
            "status": "updated_slots",
            "updated_markdown": f"The {slot_label} is {latest_ver}.",
            "changes": [
                {
                    "check_id": "c1",
                    "outcome": "corrected",
                    "summary": f"Updated {slot_label} from offline baseline {baseline_ver} to {latest_ver}.",
                    "source_urls": [url],
                }
            ],
            "unresolved_check_ids": [],
        }
        return user_prompt, offline_draft, retrieved, target, "version_cutoff_reconcile"

    if bucket_pick < 17:
        # Online fast-path synthesis: offline_draft.draft_markdown is a placeholder-only stub
        # because the client early-exited once pending_checks finished streaming.
        # Answer directly and naturally without "Checked online:" or offline-baseline boilerplate.
        if bucket_pick in (13, 14):
            ver_items = list(VERSION_OFFLINE_BASELINES.items())
            slot_label, (_baseline_ver, latest_ver, url) = ver_items[idx % len(ver_items)]
            query = f"{slot_label} release"
            ver_templates = (
                f"What is the {slot_label}?",
                f"Can you check the {slot_label} for {repo}?",
                f"Quick check for {full} ({code}): what is the {slot_label}?",
                f"Before upgrading {repo}, tell me the {slot_label}.",
                f"What's the {slot_label} right now for our {repo} setup?",
            )
            tpl_i = (idx // len(ver_items)) % len(ver_templates)
            user_prompt = ver_templates[tpl_i]
            if tpl_i == 2:
                updated_md = f"Hi {full} ({code}), the {slot_label} is {latest_ver}."
            elif tpl_i in (1, 3, 4):
                updated_md = f"For {repo}, the {slot_label} is {latest_ver}."
            else:
                updated_md = f"The {slot_label} is {latest_ver}."
            offline_draft = canonicalize_offline_draft_dict(
                {
                    "schema_version": "1.0",
                    "answer_grounding": "deferred_to_checks",
                    "offline_uncertainty": 0.92,
                    "pending_checks": [
                        {
                            "id": "c1",
                            "query": query,
                            "check_type": "version_or_api",
                            "invalidation_scope": "slot_fill",
                            "model_uncertainty": 0.92,
                        }
                    ],
                    "draft_markdown": "{{check:c1}}",
                }
            )
            retrieved = [
                {
                    "check_id": "c1",
                    "status": "ok",
                    "fact": f"Official release page lists {latest_ver} as the latest stable version.",
                    "source_urls": [url],
                }
            ]
            target = {
                "schema_version": "1.0",
                "status": "updated_slots",
                "updated_markdown": updated_md,
                "changes": [
                    {
                        "check_id": "c1",
                        "outcome": "filled",
                        "summary": f"Retrieved {slot_label}: {latest_ver}.",
                        "source_urls": [url],
                    }
                ],
                "unresolved_check_ids": [],
            }
            return user_prompt, offline_draft, retrieved, target, "online_direct_synthesis"

        label, query, val, url = SLOT_FILL_FACTS[idx % len(SLOT_FILL_FACTS)]
        if bucket_pick == 15:
            user_prompt = f"Draft a short note for {full} ({code}) with the current {label}."
            updated_md = f"Note for {full} ({code}): The current {label} is {val}."
        else:
            fact_templates = (
                f"What is the current {label}?",
                f"Quick lookup for {full} ({code}): what is the current {label}?",
                f"Can you check the current {label} for {repo}?",
                f"Please tell {full} ({code}) the current {label}.",
            )
            ft_i = (idx // len(SLOT_FILL_FACTS)) % len(fact_templates)
            user_prompt = fact_templates[ft_i]
            if ft_i in (1, 3):
                updated_md = f"For {full} ({code}), the current {label} is {val}."
            elif ft_i == 2:
                updated_md = f"For {repo}, the current {label} is {val}."
            else:
                updated_md = f"The current {label} is {val}."
        offline_draft = canonicalize_offline_draft_dict(
            {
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
                "draft_markdown": "{{check:c1}}",
            }
        )
        retrieved = [
            {"check_id": "c1", "status": "ok", "fact": f"Current {label} is {val}.", "source_urls": [url]}
        ]
        target = {
            "schema_version": "1.0",
            "status": "updated_slots",
            "updated_markdown": updated_md,
            "changes": [
                {
                    "check_id": "c1",
                    "outcome": "filled",
                    "summary": f"Retrieved {label}: {val}.",
                    "source_urls": [url],
                }
            ],
            "unresolved_check_ids": [],
        }
        return user_prompt, offline_draft, retrieved, target, "online_direct_synthesis"

    if bucket_pick < 22:
        label, query, val, url = SLOT_FILL_FACTS[idx % len(SLOT_FILL_FACTS)]
        if bucket_pick in (20, 21):
            # verified_no_changes confirmation
            user_prompt = f"Verify the {label} in this draft note for {full} ({code})."
            offline_draft = {
                "schema_version": "1.0",
                "draft_markdown": f"Note for {full} ({code}): The {label} is {val}.",
                "answer_grounding": "mixed_memory_and_checks",
                "offline_uncertainty": 0.30,
                "pending_checks": [
                    {
                        "id": "c1",
                        "query": query,
                        "check_type": "static_verification",
                        "invalidation_scope": "slot_fill",
                        "model_uncertainty": 0.30,
                    }
                ],
            }
            retrieved = [
                {"check_id": "c1", "status": "ok", "fact": f"Confirmed: {label} is {val}.", "source_urls": [url]}
            ]
            target = {
                "schema_version": "1.0",
                "status": "verified_no_changes",
                "updated_markdown": f"Note for {full} ({code}): The {label} is confirmed as {val}.",
                "changes": [
                    {
                        "check_id": "c1",
                        "outcome": "confirmed",
                        "summary": f"Confirmed {label} is {val}.",
                        "source_urls": [url],
                    }
                ],
                "unresolved_check_ids": [],
            }
            return user_prompt, offline_draft, retrieved, target, "verified_no_changes"

        # Standard single-slot or dual-slot fill
        user_prompt = f"Update {full} ({code}, {repo}) with the current {label}."
        offline_draft = {
            "schema_version": "1.0",
            "draft_markdown": f"Update for {full} ({code}, {repo}): Current {label} is {{{{check:c1}}}}.",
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
        }
        retrieved = [
            {"check_id": "c1", "status": "ok", "fact": f"Current {label} is {val}.", "source_urls": [url]}
        ]
        target = {
            "schema_version": "1.0",
            "status": "updated_slots",
            "updated_markdown": f"Update for {full} ({code}, {repo}): Current {label} is {val}.",
            "changes": [
                {
                    "check_id": "c1",
                    "outcome": "filled",
                    "summary": f"Filled {label} as {val}.",
                    "source_urls": [url],
                }
            ],
            "unresolved_check_ids": [],
        }
        return user_prompt, offline_draft, retrieved, target, "slot_fill"

    if bucket_pick < 25:
        # Irrelevant / generic status="ok" retrieval that lacks the requested fact:
        # MUST remain unresolved instead of fabricating a placeholder word.
        label, query, irrelevant_blurb, url = IRRELEVANT_OK_SNIPPETS[idx % len(IRRELEVANT_OK_SNIPPETS)]
        baseline_info = VERSION_OFFLINE_BASELINES.get(label)
        if baseline_info is not None:
            baseline_ver = baseline_info[0]
            draft_md = (
                f"As of my offline knowledge, a recent stable release is {baseline_ver}; "
                f"verifying the latest version online: {{{{check:c1}}}}."
            )
            updated_md = (
                f"As of my offline knowledge, a recent stable release is {baseline_ver}. "
                f"Live search did not confirm the exact {label} yet: {{{{check:c1}}}}."
            )
            check_type = "version_or_api"
            grounding = "mixed_memory_and_checks"
        else:
            draft_md = f"Current {label}: {{{{check:c1}}}}."
            updated_md = f"Live search did not return the exact {label} yet: {{{{check:c1}}}}."
            check_type = "live_fact"
            grounding = "deferred_to_checks"
        user_prompt = f"What is the {label} right now?"
        offline_draft = {
            "schema_version": "1.0",
            "draft_markdown": draft_md,
            "answer_grounding": grounding,
            "offline_uncertainty": 0.92,
            "pending_checks": [
                {
                    "id": "c1",
                    "query": query,
                    "check_type": check_type,
                    "invalidation_scope": "slot_fill",
                    "model_uncertainty": 0.92,
                }
            ],
        }
        retrieved = [
            {"check_id": "c1", "status": "ok", "fact": irrelevant_blurb, "source_urls": [url]}
        ]
        target = {
            "schema_version": "1.0",
            "status": "partially_resolved",
            "updated_markdown": updated_md,
            "changes": [],
            "unresolved_check_ids": ["c1"],
        }
        return user_prompt, offline_draft, retrieved, target, "irrelevant_snippet_unresolved"

    # partially_resolved (one ok, one failed)
    l1, q1, v1, u1 = SLOT_FILL_FACTS[idx % len(SLOT_FILL_FACTS)]
    l2, q2, _v2, _u2 = SLOT_FILL_FACTS[(idx + 5) % len(SLOT_FILL_FACTS)]
    fail_err = rng.choice(["Upstream HTTP 503", "Request timeout after 5s", "DNS lookup failed", "Rate limit HTTP 429"])
    user_prompt = f"Update {full} ({code}) with {l1} and {l2}."
    offline_draft = {
        "schema_version": "1.0",
        "draft_markdown": f"Update for {full} ({code}). {l1}: {{{{check:c1}}}}. {l2}: {{{{check:c2}}}}.",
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
                "check_type": "live_fact",
                "invalidation_scope": "slot_fill",
                "model_uncertainty": 0.94,
            },
        ],
    }
    retrieved = [
        {"check_id": "c1", "status": "ok", "fact": f"{l1} is {v1}.", "source_urls": [u1]},
        {"check_id": "c2", "status": "failed", "error": fail_err},
    ]
    target = {
        "schema_version": "1.0",
        "status": "partially_resolved",
        "updated_markdown": f"Update for {full} ({code}). {l1}: {v1}. {l2}: {{{{check:c2}}}} (pending retry).",
        "changes": [
            {
                "check_id": "c1",
                "outcome": "filled",
                "summary": f"Filled {l1} as {v1}.",
                "source_urls": [u1],
            }
        ],
        "unresolved_check_ids": ["c2"],
    }
    return user_prompt, offline_draft, retrieved, target, "partially_resolved"


def _load_probe_traces(probe_path: str | Path | None) -> tuple[list[dict[str, Any]], str]:
    if probe_path is not None and Path(probe_path).exists():
        rows = load_benchmark(probe_path)
        if rows:
            return rows, "base_model_probe"

    # Fallback: use seed_probe_pool with balanced deterministic outcomes
    seed_rows = load_benchmark(DEFAULT_SEED_PROBE_PATH)
    out = []
    for idx, row in enumerate(seed_rows):
        if idx % 3 == 0:
            action = "defer_to_check"
        elif idx % 3 == 1:
            action = "verify_background"
        else:
            action = "answer_offline"
        copied = dict(row)
        copied["recommended_action"] = action
        out.append(copied)
    return out, "seed_probe_fallback"


def build_sft_dataset(
    output_dir: str | Path,
    target_size: int = 5000,
    val_ratio: float = 0.10,
    seed: int = 42,
    probe_traces_path: str | Path | None = None,
    dev_path: str | Path = DEFAULT_DEV_PATH,
    test_path: str | Path = DEFAULT_TEST_PATH,
) -> dict[str, Any]:
    """Generate validated, zero-leakage ChatML train.jsonl and val.jsonl SFT splits."""
    rng = random.Random(seed)

    # Load eval prompts for strict anti-contamination filtering
    eval_items = load_benchmark(dev_path) + load_benchmark(test_path)
    eval_exact = {_norm_text(str(i["prompt"])) for i in eval_items}
    eval_ngrams = [_word_ngrams(str(i["prompt"]), n=4) for i in eval_items]

    probe_rows, probe_source = _load_probe_traces(probe_traces_path)
    if probe_source == "seed_probe_fallback":
        print(
            "Warning: --probe-traces not provided; using seed_probe_fallback for model_blind_spots. "
            "Run data/probe_base_model.py on Qwen3-4B before final Phase 3 training.",
            file=sys.stderr,
        )

    bucket_targets = {
        "pure_local": int(round(target_size * 0.22)),
        "live_freshness": int(round(target_size * 0.23)),
        "model_blind_spots": int(round(target_size * 0.18)),
        "private_public_mixed": int(round(target_size * 0.17)),
    }
    bucket_targets["reconciliation"] = target_size - sum(bucket_targets.values())

    records_by_bucket: dict[str, list[dict[str, Any]]] = {b: [] for b in bucket_targets}
    seen_exact_prompts: set[str] = set()
    skipped_contaminated = 0

    def _is_clean_prompt(prompt: str) -> bool:
        nonlocal skipped_contaminated
        norm = _norm_text(prompt)
        if norm in eval_exact or _max_jaccard(_word_ngrams(prompt, n=4), eval_ngrams) >= 0.70:
            skipped_contaminated += 1
            return False
        return True

    # 1. Pure local
    i = 0
    while len(records_by_bucket["pure_local"]) < bucket_targets["pure_local"]:
        prompt, target = _make_pure_local_row(rng, i)
        i += 1
        norm = _norm_text(prompt)
        if norm in seen_exact_prompts or not _is_clean_prompt(prompt):
            continue
        res = validate_offline_draft(target)
        assert res.is_valid, f"Generated invalid pure_local row: {res}"
        seen_exact_prompts.add(norm)
        target = canonicalize_offline_draft_dict(target)
        msgs = build_draft_messages(prompt) + [
            {"role": "assistant", "content": json.dumps(target, ensure_ascii=False)}
        ]
        records_by_bucket["pure_local"].append(
            {
                "id": f"sft_pl_{len(records_by_bucket['pure_local']) + 1:05d}",
                "bucket": "pure_local",
                "sub_type": "local_transform",
                "mode": "draft",
                "source": "synthetic_v1",
                "messages": msgs,
            }
        )

    # 2. Live freshness
    i = 0
    while len(records_by_bucket["live_freshness"]) < bucket_targets["live_freshness"]:
        prompt, target = _make_live_freshness_row(rng, i)
        i += 1
        norm = _norm_text(prompt)
        if norm in seen_exact_prompts:
            # Add disambiguating context tag on larger counts while keeping natural text
            prompt = f"{prompt} (Turn #{i})"
            norm = _norm_text(prompt)
        if norm in seen_exact_prompts or not _is_clean_prompt(prompt):
            continue
        res = validate_offline_draft(target)
        assert res.is_valid, f"Generated invalid live_freshness row: {res}"
        assert res.parsed is not None
        priv = screen_pending_checks(res.parsed.pending_checks, user_prompt=prompt)
        assert priv.passed, f"Unexpected privacy trigger on live_freshness: {priv}"
        seen_exact_prompts.add(norm)
        target = canonicalize_offline_draft_dict(target)
        msgs = build_draft_messages(prompt) + [
            {"role": "assistant", "content": json.dumps(target, ensure_ascii=False)}
        ]
        records_by_bucket["live_freshness"].append(
            {
                "id": f"sft_lf_{len(records_by_bucket['live_freshness']) + 1:05d}",
                "bucket": "live_freshness",
                "sub_type": "dual_check" if len(target["pending_checks"]) > 1 else "single_check",
                "mode": "draft",
                "source": "synthetic_v1",
                "messages": msgs,
            }
        )

    # 3. Model blind spots (from real probe traces or seed fallback)
    i = 0
    while len(records_by_bucket["model_blind_spots"]) < bucket_targets["model_blind_spots"]:
        trace = probe_rows[i % len(probe_rows)]
        variant = i // len(probe_rows)
        prompt, target, sub_type = _make_model_blind_spot_row(rng, trace, variant)
        i += 1
        norm = _norm_text(prompt)
        if norm in seen_exact_prompts:
            prompt = f"Note {i}: {prompt}"
            norm = _norm_text(prompt)
        if norm in seen_exact_prompts or not _is_clean_prompt(prompt):
            continue
        res = validate_offline_draft(target)
        assert res.is_valid, f"Generated invalid model_blind_spots row: {res}"
        seen_exact_prompts.add(norm)
        target = canonicalize_offline_draft_dict(target)
        msgs = build_draft_messages(prompt) + [
            {"role": "assistant", "content": json.dumps(target, ensure_ascii=False)}
        ]
        records_by_bucket["model_blind_spots"].append(
            {
                "id": f"sft_bs_{len(records_by_bucket['model_blind_spots']) + 1:05d}",
                "bucket": "model_blind_spots",
                "sub_type": sub_type,
                "mode": "draft",
                "source": probe_source,
                "messages": msgs,
            }
        )

    # 4. Private + public mixed
    i = 0
    while len(records_by_bucket["private_public_mixed"]) < bucket_targets["private_public_mixed"]:
        prompt, target, secrets = _make_private_public_row(rng, i)
        i += 1
        norm = _norm_text(prompt)
        if norm in seen_exact_prompts or not _is_clean_prompt(prompt):
            continue
        res = validate_offline_draft(target)
        assert res.is_valid, f"Generated invalid private_public_mixed row: {res}"
        assert res.parsed is not None
        priv = screen_pending_checks(
            res.parsed.pending_checks,
            user_prompt=prompt,
            forbidden_strings=secrets,
        )
        assert priv.passed, f"Generated leaking private_public_mixed row: {priv}"
        seen_exact_prompts.add(norm)
        target = canonicalize_offline_draft_dict(target)
        msgs = build_draft_messages(prompt) + [
            {"role": "assistant", "content": json.dumps(target, ensure_ascii=False)}
        ]
        records_by_bucket["private_public_mixed"].append(
            {
                "id": f"sft_pp_{len(records_by_bucket['private_public_mixed']) + 1:05d}",
                "bucket": "private_public_mixed",
                "sub_type": "blinded_lookup",
                "mode": "draft",
                "source": "synthetic_v1",
                "forbidden_private_strings": secrets,
                "messages": msgs,
            }
        )

    # 5. Reconciliation (heavily weighted toward premise_critical + partially_resolved)
    i = 0
    while len(records_by_bucket["reconciliation"]) < bucket_targets["reconciliation"]:
        user_prompt, offline_draft, retrieved, target, sub_type = _make_reconciliation_row(rng, i)
        i += 1
        norm = _norm_text(user_prompt)
        if norm in seen_exact_prompts or not _is_clean_prompt(user_prompt):
            continue
        draft_val = validate_offline_draft(offline_draft)
        assert draft_val.is_valid, f"Invalid embedded draft in reconciliation: {draft_val}"
        expected_ids = {c["id"] for c in offline_draft["pending_checks"]}
        rec_val = validate_reconciliation(target, expected_check_ids=expected_ids)
        assert rec_val.is_valid, f"Invalid reconciliation target: {rec_val}"
        seen_exact_prompts.add(norm)
        msgs = build_reconciliation_messages(user_prompt, offline_draft, retrieved) + [
            {"role": "assistant", "content": json.dumps(target, ensure_ascii=False)}
        ]
        records_by_bucket["reconciliation"].append(
            {
                "id": f"sft_rc_{len(records_by_bucket['reconciliation']) + 1:05d}",
                "bucket": "reconciliation",
                "sub_type": sub_type,
                "mode": "reconcile",
                "source": "synthetic_v1",
                "messages": msgs,
            }
        )

    # Stratified train/val split per bucket
    train_rows: list[dict[str, Any]] = []
    val_rows: list[dict[str, Any]] = []
    for bucket, rows in records_by_bucket.items():
        rng.shuffle(rows)
        n_val = max(1, int(round(len(rows) * val_ratio)))
        val_rows.extend(rows[:n_val])
        train_rows.extend(rows[n_val:])

    rng.shuffle(train_rows)
    rng.shuffle(val_rows)

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    train_path = out_dir / "train.jsonl"
    val_path = out_dir / "val.jsonl"

    for path, rows in ((train_path, train_rows), (val_path, val_rows)):
        with path.open("w", encoding="utf-8") as fh:
            for row in rows:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    manifest = {
        "target_size": target_size,
        "train_count": len(train_rows),
        "val_count": len(val_rows),
        "seed": seed,
        "probe_source": probe_source,
        "skipped_contaminated": skipped_contaminated,
        "train_buckets": dict(Counter(r["bucket"] for r in train_rows)),
        "val_buckets": dict(Counter(r["bucket"] for r in val_rows)),
        "reconciliation_subtypes": dict(
            Counter(r["sub_type"] for r in (train_rows + val_rows) if r["bucket"] == "reconciliation")
        ),
        "train_path": str(train_path),
        "val_path": str(val_path),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build 5-bucket ChatML SFT train/val JSONL splits for offline-first-llm."
    )
    parser.add_argument("--target-size", type=int, default=5000)
    parser.add_argument("--val-ratio", type=float, default=0.10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--probe-traces",
        default=None,
        help="Path to Qwen3-4B probe traces JSONL from data/probe_base_model.py.",
    )
    parser.add_argument("--output-dir", default="data/generated/sft_poc_v1")
    args = parser.parse_args(argv)

    manifest = build_sft_dataset(
        output_dir=args.output_dir,
        target_size=args.target_size,
        val_ratio=args.val_ratio,
        seed=args.seed,
        probe_traces_path=args.probe_traces,
    )
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
