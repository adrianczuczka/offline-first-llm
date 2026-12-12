# offline-first-llm

An open-source offline-first language model, dataset, and post-training recipe for assistants that stay useful without an internet connection.

## Plain-English Summary

Most small on-device models force a bad trade-off when you are offline: either they refuse to answer, or they guess confidently and mix wrong facts into useful text. `offline-first-llm` takes a different approach: the model gives you a working draft immediately and attaches a structured list of the exact facts it needs to verify once you reconnect. It separates safe local work (such as rewriting or summarizing your text) from live or uncertain external claims, filters queued queries to keep private details on your device, and cleanly reconciles the draft when internet results arrive. This repository contains the output contract, dataset generation pipeline, two-stage post-training recipe (LoRA fine-tuning plus calibration reinforcement learning), evaluation suite, and a reference CLI.

---

## Core Design

### Three-State Claim Model

Showing a "waiting for internet to check X" list can create a false sense of security if users assume everything else in the response is verified. Every response therefore separates claims into three explicit states:

1. **`local_grounded`** – Operations derived strictly from text the user supplied (rewriting, summarizing, formatting, extracting). Complete offline with zero pending checks.
2. **`pending_check`** – Live facts, current versions, prices, schedules, or high-uncertainty external claims. Rendered inline as typed placeholders (`{{check:c1}}`) linked to privacy-safe lookup queries.
3. **`unverified_memory`** – Static external facts answered from *parametric memory* (facts stored in the model's weights during training) when estimated error probability is below the deferral cutoff. Labeled transparently as offline model memory until verified.

### Output Contract

The model outputs machine-readable JSON validated against [`schemas/offline_draft_v1.schema.json`](schemas/offline_draft_v1.schema.json) during offline drafting, and [`schemas/reconciliation_v1.schema.json`](schemas/reconciliation_v1.schema.json) when merging retrieved facts back into a draft.

```json
{
  "draft_markdown": "Draft update for Alex Rivera (Order #4821). Current EU VAT rate for digital services in Germany: {{check:c1}}.",
  "claim_states": [
    { "span": "Alex Rivera (Order #4821)", "state": "local_grounded" },
    { "span": "{{check:c1}}", "state": "pending_check", "check_id": "c1" }
  ],
  "pending_checks": [
    {
      "id": "c1",
      "query": "current standard VAT rate Germany digital services",
      "check_type": "live_fact",
      "invalidation_scope": "slot_fill",
      "model_uncertainty": 0.92
    }
  ]
}
```

### Target Model Profile

- **Base model range:** `1.5B–4B` open-weight models quantized to 4-bit (GGUF `Q4_K_M` / mobile-friendly formats).
- **Training method:** Model-specific self-probing dataset (`5,000–25,000` examples) + LoRA supervised fine-tuning + calibration reinforcement learning (GRPO with asymmetric rewards) + lightweight `< 1 ms` companion calibrator (`p_needs_check`).
- **Artifacts:** Reproducible training scripts, open dataset recipes, 4-bit quantized weights, calibration config, and a standalone Python CLI for local offline-to-online testing.

---

## Quickstart

`offline-first-llm` has zero third-party runtime dependencies (Python 3.11+ standard library only).

```bash
# Run all contract, privacy, uncertainty, dataset integrity, and grader unit tests
make test

# Verify the 75-item v0 benchmark end-to-end against the deterministic mock oracle
make eval-mock

# Benchmark a live local model via llama-server, vLLM, or any OpenAI-compatible endpoint
PYTHONPATH=src:. python3 -m evals.runner \
  --backend openai \
  --base-url http://127.0.0.1:8080/v1 \
  --model qwen3-4b \
  --dataset evals/datasets/v0_benchmark.jsonl \
  --output results/qwen3_4b_baseline.json
```

---

## Repository Layout

```text
offline-first-llm/
├── docs/
│   └── PLAN.md                          # Phased roadmap, dataset design, RL rewards, and release gates
├── schemas/
│   ├── offline_draft_v1.schema.json     # Offline draft + typed placeholders + pending_checks contract
│   └── reconciliation_v1.schema.json    # Online reconciliation + diff contract
├── src/offline_first_llm/
│   ├── contracts.py                     # Schema + semantic cross-reference validators
│   ├── privacy.py                       # Fail-closed PII and private-entity leak gate
│   ├── prompts.py                       # Offline drafting and reconciliation prompt builders
│   └── uncertainty.py                   # Token entropy, NLL, Brier score, ECE, and ROC-AUC utilities
├── evals/
│   ├── datasets/v0_benchmark.jsonl      # 75-item deterministic benchmark across all 5 regimes
│   ├── grader.py                        # 7-metric deterministic grader and Markdown report formatter
│   └── runner.py                        # OpenAI-compatible HTTP runner + deterministic mock backends
└── tests/                               # Unit and end-to-end harness tests (27 tests)
```

Planned next directories: `data/` (Phase 2 self-probing dataset builders), `training/` (Phase 3 LoRA SFT + GRPO), `calibration/` (Phase 4 `< 1 ms` calibrator), and `cli/` (Phase 5 local offline-to-online CLI).

---

## Roadmap

Read the full implementation plan, evaluation metrics, risks, and compute estimates in [`docs/PLAN.md`](docs/PLAN.md).

## License

MIT – see [`LICENSE`](LICENSE).
