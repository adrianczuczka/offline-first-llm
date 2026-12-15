# offline-first-llm

An open-source offline-first language model, dataset, and post-training recipe for assistants that stay useful without an internet connection.

## Plain-English Summary

Most small on-device models force a bad trade-off when you are offline: either they refuse to answer, or they guess confidently and mix wrong facts into useful text. `offline-first-llm` takes a different approach: the model gives you a working draft immediately and attaches a structured list of the exact facts it needs to verify once you reconnect. It separates safe local work (such as rewriting or summarizing your text) from live or uncertain external claims, filters queued queries to keep private details on your device, and cleanly reconciles the draft when internet results arrive. This repository contains the output contract, deterministic 300-item dev/test evaluation suite with a frozen BM25 retrieval corpus, dataset generation roadmap, two-stage post-training recipe (LoRA fine-tuning plus calibration reinforcement learning), and a planned reference CLI.

---

## Core Design

### Provenance Grounding Contract

Showing a "waiting for internet to check X" list can create a false sense of security if users assume everything else in the response is verified. Every draft response therefore carries a turn-level `answer_grounding` label and a continuous `offline_uncertainty` probability (`p_needs_check` in `[0.0, 1.0]`, emitted on every turn including when `pending_checks` is empty):

1. **`user_text_only`** – Operations derived strictly from text the user supplied (rewriting, summarizing, formatting, extracting). Complete offline with zero pending checks.
2. **`deferred_to_checks`** – Live facts, current versions, prices, schedules, or external status items represented inline as typed placeholders (`{{check:c1}}`) linked to privacy-safe lookup queries.
3. **`unverified_memory`** – Static external facts answered from *parametric memory* (facts stored in the model's weights during training) with no checks queued, labeled transparently as offline model memory until verified.
4. **`mixed_memory_and_checks`** – Combines offline static memory with one or more pending verification checks.

### Output Contract

The model outputs lean, machine-readable JSON validated against [`schemas/offline_draft_v1.schema.json`](schemas/offline_draft_v1.schema.json) during offline drafting (with no brittle character-level span copying), and [`schemas/reconciliation_v1.schema.json`](schemas/reconciliation_v1.schema.json) when merging retrieved facts back into a draft.

```json
{
  "schema_version": "1.0",
  "draft_markdown": "Draft update for Alex Rivera (Order #4821). Current EU VAT rate for digital services in Germany: {{check:c1}}.",
  "answer_grounding": "deferred_to_checks",
  "offline_uncertainty": 0.94,
  "pending_checks": [
    {
      "id": "c1",
      "query": "current standard VAT rate Germany digital services",
      "check_type": "live_fact",
      "invalidation_scope": "slot_fill",
      "model_uncertainty": 0.94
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
# Run all contract, privacy, BM25 retrieval, uncertainty, split integrity, and Phase 2 data tests
make test

# Verify the 200-item held-out v1_test benchmark against the deterministic mock oracle
make eval-mock

# Phase 2: probe Qwen3-4B locally to map its factual blind spots, then build & audit the 5k SFT set
PYTHONPATH=src:. python3 -m data.probe_base_model \
  --backend openai \
  --base-url http://127.0.0.1:8080/v1 \
  --model qwen3-4b-q4km \
  --disable-thinking \
  --input data/seed_probe_pool.jsonl \
  --output data/generated/qwen3_4b_probe_traces.jsonl

PYTHONPATH=src:. python3 -m data.build_sft_dataset \
  --probe-traces data/generated/qwen3_4b_probe_traces.jsonl \
  --target-size 5000 \
  --output-dir data/generated/sft_poc_v1

PYTHONPATH=src:. python3 -m data.validate_sft_dataset \
  --train data/generated/sft_poc_v1/train.jsonl \
  --val data/generated/sft_poc_v1/val.jsonl
```

---

## Repository Layout

```text
offline-first-llm/
├── docs/
│   ├── LEARNING_GUIDE.md                    # Plain-English Android-to-AI & robotics guide with toy examples
│   ├── PLAN.md                              # Phased roadmap, dataset design, RL rewards, and release gates
│   ├── PHASE1_BASELINE.md                   # Live Qwen3-4B vs Gemma-3-4B baseline (78% vs 42% on v0_dev)
│   └── PHASE3_TRAINING_GUIDE.md             # Google Colab A100/L4 SFT + GRPO + GGUF and local MLX guide
├── schemas/
│   ├── offline_draft_v1.schema.json         # Lean draft contract (answer_grounding, offline_uncertainty, pending_checks)
│   └── reconciliation_v1.schema.json        # Online reconciliation + structured diff contract
├── src/offline_first_llm/
│   ├── contracts.py                         # Schema + semantic cross-reference validators
│   ├── privacy.py                           # Fail-closed PII regex + label-free prompt open-vocab privacy gate
│   ├── prompts.py                           # Offline drafting and reconciliation prompt builders
│   └── uncertainty.py                       # Token entropy, log-loss, Brier score, adaptive ECE, ROC-AUC, bootstrap 95% CIs
├── data/
│   ├── seed_probe_pool.jsonl                # 100 verifiable static probes disjoint from v0_dev and v1_test
│   ├── probe_base_model.py                  # Probes Qwen3-4B locally to map real blind spots + token entropy
│   ├── build_sft_dataset.py                 # 5-bucket ChatML SFT generator (train.jsonl + val.jsonl)
│   └── validate_sft_dataset.py              # Strict contract, 0% PII, and 4-gram Jaccard anti-contamination auditor
├── training/
│   ├── rewards.py                           # Programmatic GRPO reward (format, privacy, asymmetric deferral, Brier)
│   ├── prep_training_data.py                # Exporters for MLX LoRA and TRL GRPO prompt datasets
│   ├── train_sft_mlx.py                     # Local Apple Silicon LoRA SFT launcher (mlx-lm)
│   ├── train_sft_trl.py                     # Google Colab / CUDA LoRA & QLoRA SFT trainer (TRL + PEFT)
│   ├── train_grpo_trl.py                    # Google Colab / CUDA GRPO calibration RL trainer
│   └── merge_and_export_gguf.sh             # Merge & quantize HF checkpoint to GGUF Q4_K_M
├── evals/
│   ├── datasets/v0_dev.jsonl                # 100-item development split (20 per bucket)
│   ├── datasets/v1_test.jsonl               # 200-item strictly disjoint held-out test split (40 per bucket)
│   ├── datasets/frozen_web_corpus.jsonl     # 85-document frozen web snapshot (60 targets + 25 hard distractors)
│   ├── build_datasets.py                    # Reproducible dataset & corpus builder
│   ├── retrieval.py                         # Pure-Python Okapi BM25 retriever (Recall@3 query utility grading)
│   ├── grader.py                            # Negation-aware deterministic grader + 95% bootstrap CIs
│   └── runner.py                            # OpenAI-compatible HTTP runner + deterministic mock backends
└── tests/                                   # Unit and end-to-end harness tests (46 tests)
```

Planned next directories: `calibration/` (Phase 4 `< 1 ms` calibrator) and `cli/` (Phase 5 local offline-to-online CLI).

---

## Documentation

- **[Android-to-AI & Robotics Learning Guide](docs/LEARNING_GUIDE.md)** – Plain-English walkthrough of every ML concept, numerical toy examples, glossary, and how each pattern transfers to robotics.
- **[Implementation Plan](docs/PLAN.md)** – Full 5-phase roadmap, release gates, risks, and compute estimates.
- **[Phase 1 Baseline Report](docs/PHASE1_BASELINE.md)** – Live `Qwen3-4B` vs. `Gemma-3-4B` comparison on `v0_dev.jsonl`.
- **[Phase 3 Training Guide](docs/PHASE3_TRAINING_GUIDE.md)** – Copy-paste Google Colab A100/L4 SFT + GRPO + GGUF instructions and free local Apple Silicon `mlx-lm` path.

## License

MIT – see [`LICENSE`](LICENSE).
