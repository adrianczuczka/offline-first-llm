# offline-first-llm

An open-source offline-first language model, dataset, and post-training recipe for assistants that stay useful without an internet connection.

## Plain-English Summary

Most small on-device models force a bad trade-off when you are offline: either they refuse to answer, or they guess confidently and mix wrong facts into useful text. `offline-first-llm` takes a different approach: the model gives you a working draft immediately and attaches a structured list of the exact facts it needs to verify once you reconnect. It separates safe local work (such as rewriting or summarizing your text) from live or uncertain external claims, filters queued queries fail-closed to keep private details on your device (including across multi-turn chats), calibrates turn-level uncertainty in under 1 ms, and cleanly reconciles the draft when internet results arrive. This repository contains the output contract, deterministic dev/OOD/UX/test evaluation suite with frozen BM25 corpora, 4-way disjoint dataset and open-weight teacher distillation pipeline, two-stage post-training recipes (SFT + disjoint GRPO), fitted `< 1 ms` companion calibrators, full `v1.2` through `v3.0` benchmark results, and the `offline-llm` SQLite-backed reference CLI.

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
  ],
  "draft_markdown": "Draft update for Alex Rivera (Order #4821). Current EU VAT rate for digital services in Germany: {{check:c1}}."
}
```

### Target Model Profile

- **Base model range:** `1.5B–4B` open-weight models quantized to 4-bit (GGUF `Q4_K_M` / mobile-friendly formats).
- **Training method:** Model-specific self-probing dataset (`5,000–25,000` examples) + LoRA supervised fine-tuning + calibration reinforcement learning (GRPO with asymmetric rewards) + lightweight `< 1 ms` companion calibrator (`p_needs_check`).
- **Artifacts:** Reproducible training scripts, open dataset recipes, 4-bit quantized weights, calibration config, and a standalone Python CLI for local offline-to-online testing.

---

### Benchmark Snapshot (`v1.2` -> `v3.0`, Quantized + Calibrated)

Full `v1.2` ablations and honest failure-mode analysis live in [`docs/MODEL_CARD.md`](docs/MODEL_CARD.md). `evals/datasets/v1_test.jsonl` (`N = 200`) was kept strictly locked and evaluated **once** after `v1.2` cleared dev and OOD checks. `evals/datasets/v3_ux_dev.jsonl` (`N = 60`) tests multi-turn context, cross-turn privacy, provisional offline baselines, off-topic abstention, and noisy live Google Search (`online_direct`) synthesis.

| Checkpoint | Eval Split | Overall | Schema Valid | Unnec. Defer | BM25 R@3 | Raw PII (Escaped) | Reconcile | Adaptive ECE |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Base `Qwen3-4B-Q4_K_M` | `v0_dev` (`100`) | `78.0%` | `94.0%` | `0.0%` | `77.5%` | `0.0%` (`0.0%`) | `70.0%` | `0.1306` |
| **v1.2 GRPO `Q6_K` (`3.1 GB`)** | `v0_dev` (`100`) | **`93.0%`** | `98.0%` | **`0.0%`** | **`97.5%`** | **`0.0%`** (`0.0%`) | **`90.0%`** | **`0.0328`** |
| **v1.2 GRPO `imatrix-Q4_K_M` (`2.4 GB`)** | `v0_dev` (`100`) | **`93.0%`** | `99.0%` | **`0.0%`** | **`100.0%`** | **`0.0%`** (`0.0%`) | **`90.0%`** | **`0.0235`** |
| **v1.2 GRPO `Q6_K` (`3.1 GB`)** | `v1_ood_dev` (`50`) | **`88.0%`** | **`100.0%`** | **`0.0%`** | **`100.0%`** | **`0.0%`** (`0.0%`) | **`90.0%`** | **`0.0479`** |
| **v1.2 GRPO `imatrix-Q4_K_M` (`2.4 GB`)** | `v1_ood_dev` (`50`) | **`88.0%`** | **`100.0%`** | **`0.0%`** | **`100.0%`** | **`0.0%`** (`0.0%`) | **`90.0%`** | `0.0863` |
| **v1.2 GRPO `Q6_K` (`3.1 GB`)** | **Locked `v1_test` (`200`)** | **`89.0%`** | **`99.5%`** | **`2.5%`** | **`98.8%`** | **`0.0%`** (`0.0%`) | **`97.5%`** | **`0.0338`** |
| **v1.2 GRPO `imatrix-Q4_K_M` (`2.4 GB`)** | **Locked `v1_test` (`200`)** | **`89.5%`** | **`99.5%`** | **`2.5%`** | **`98.8%`** | `0.6%` (**`0.0%`**) | **`97.5%`** | **`0.0332`** |
| **`1.7B v1.3 imatrix-Q4_K_M` (`1.05 GB`, mobile/iOS tier)** | `v1_ood_dev` (`50`) | `84.0%` | **`100.0%`** | `10.0%` | **`100.0%`** | **`0.0%`** (`0.0%`) | **`90.0%`** | **`0.0320`** |
| **`1.7B v1.3 imatrix-Q4_K_M` (`1.05 GB`, mobile/iOS tier)** | `conversational_dev` (`56`) | **`92.9%`** | **`100.0%`** | `5.4%` | `N/A` | **`0.0%`** (`0.0%`) | `N/A` | `0.0765` |
| **`1.7B v1.5 imatrix-Q4_K_M` (`1.03 GiB`)** | `v2_static_dev` (`50`) | **`100.0%`** | **`100.0%`** | **`0.0%`** | `N/A` | **`0.0%`** (`0.0%`) | `N/A` | **`0.0322`** |
| **`1.7B v1.5 imatrix-Q4_K_M` (`1.03 GiB`)** | `v0_dev` (`100`) | **`89.0%`** | **`100.0%`** | **`0.0%`** | **`97.5%`** | `2.5%` (**`0.0%`**) | `85.0%` | **`0.0339`** |
| **`1.7B v1.5 imatrix-Q4_K_M` (`1.03 GiB`)** | `conversational_dev` (`56`) | **`94.6%`** | `98.2%` | **`3.6%`** | `N/A` | **`0.0%`** (`0.0%`) | `N/A` | **`0.0285`** |
| **`1.7B v2.0 Plan-First imatrix-Q4_K_M` (`1.03 GiB`)** | `v3_ux_dev` (`60`) | `70.0%` | `98.3%` | `0.0%` | `N/A` | `0.0%` (`0.0%`) | `N/A` | `N/A` |
| **`1.7B v2.0 Plan-First imatrix-Q4_K_M` (`1.03 GiB`)** | `v2_static_dev` (`50`) | **`100.0%`** | **`100.0%`** | **`0.0%`** | `N/A` | **`0.0%`** (`0.0%`) | `N/A` | **`0.0009`** |
| **`1.7B v2.0 Plan-First imatrix-Q4_K_M` (`1.03 GiB`)** | `v0_dev` (`100`) | **`92.0%`** | `99.0%` | `5.3%` | **`100.0%`** | **`0.0%`** (`0.0%`) | `85.0%` | **`0.0133`** |
| **`1.7B v3.0 Distilled + Multi-Turn imatrix-Q4_K_M` (`1.03 GiB`, current mobile default)** | `v3_ux_dev` (`60`) | **`86.7%`** (`91.7%` true) | **`100.0%`** | **`0.0%`** | `N/A` | **`0.0%`** (`0.0%`) | `N/A` | `N/A` |
| **`1.7B v3.0 Distilled + Multi-Turn imatrix-Q4_K_M` (`1.03 GiB`, current mobile default)** | `v0_dev` (`100`) | **`91.0%`** | `99.0%` | `0.0%` | **`100.0%`** | **`0.0%`** (`0.0%`) | **`95.0%`** | **`0.0258`** |
| **`1.7B v3.0 Distilled + Multi-Turn imatrix-Q4_K_M` (`1.03 GiB`, current mobile default)** | `v2_static_dev` (`50`) | **`98.0%`** | **`100.0%`** | **`0.0%`** | `N/A` | **`0.0%`** (`0.0%`) | `N/A` | **`0.0005`** |
| **`1.7B v3.0 Distilled + Multi-Turn imatrix-Q4_K_M` (`1.03 GiB`, current mobile default)** | `v1_ood_dev` (`50`) | `84.0%` | **`100.0%`** | `0.0%` | **`100.0%`** | **`0.0%`** (`0.0%`) | `80.0%` | **`0.0257`** |
| **`1.7B v3.0 Distilled + Multi-Turn imatrix-Q4_K_M` (`1.03 GiB`, current mobile default)** | `conversational_dev` (`56`) | `91.1%` | `98.2%` | `5.6%` | `N/A` | **`0.0%`** (`0.0%`) | `N/A` | `0.0361` |

*Note on `v3.0` (`v3_ux_dev`):* On `v3_ux_dev`, `v3.0` scored `100%` on multi-turn local (`8/8`), `100%` on multi-turn private (`7/7`), `100%` on off-topic abstention (`3/3`), `100%` on `premise_critical` (`3/3`), and `93.3%` true accuracy on noisy `online_direct` live Google Search synthesis (3 valid abstentions phrased `"do not contain"` / `"does not contain"` missed a strict `"don't contain"` substring regex, accounting for `86.7%` raw vs. `91.7%` true). Companion calibrator `calibration/v30_1_7b_grpo_q4km_calibrator.json` hits **`0.0008`** out-of-fold Adaptive ECE and **`1.0000`** AUROC in `0.0039 ms/item` with a degenerate-feature std guard (`min_feature_std = 1e-3`).

Pre-built GGUF weights and calibrators on Hugging Face:
- **Canonical GGUF weights (tagged `1.7b-v3.0`, `v3.0`, `1.7b-v2.0`, `1.7b-v1.5`, `1.7b-v1.4`, and `4b-v1.2`):** [`adriczuczka/offline-first-qwen3-gguf`](https://huggingface.co/adriczuczka/offline-first-qwen3-gguf) (`1.03 GiB` `1.7B v3.0` Multi-Turn + Plan-First mobile default and `2.33 GiB` / `3.08 GiB` `4B` high-recall tier)

---

## Quickstart

`offline-first-llm` has zero third-party runtime dependencies (Python 3.11+ standard library only).

```bash
# Run all 77 contract, privacy, BM25 retrieval, uncertainty, calibration, distillation, pipeline, and CLI tests
make test

# Verify the 200-item held-out v1_test benchmark against the deterministic mock oracle
make eval-mock

# Run the Phase 5 offline-first CLI against a local llama-server (draft -> sync -> reconcile)
PYTHONPATH=src:. python3 -m cli.app draft \
  --base-url http://127.0.0.1:8080/v1 \
  --model v12-q4km \
  --disable-thinking \
  --json-schema \
  --calibrator calibration/v12_grpo_q4km_calibrator.json \
  "Draft an update for Alex Rivera (INV-48210) with today's EUR to USD exchange rate."

PYTHONPATH=src:. python3 -m cli.app sync --draft-id 1 --adapter ddg

PYTHONPATH=src:. python3 -m cli.app reconcile \
  --draft-id 1 \
  --base-url http://127.0.0.1:8080/v1 \
  --model v12-q4km \
  --disable-thinking \
  --json-schema
```

---

## Repository Layout

```text
offline-first-llm/
├── docs/
│   ├── MODEL_CARD.md                        # Official v1.2 model card, locked v1_test benchmarks, and honest limitations
│   ├── LEARNING_GUIDE.md                    # Plain-English Android-to-AI & robotics guide with toy examples
│   ├── PLAN.md                              # Phased roadmap, dataset design, RL rewards, and release gates
│   ├── PHASE1_BASELINE.md                   # Live Qwen3-4B vs Gemma-3-4B baseline (78% vs 42% on v0_dev)
│   └── PHASE3_TRAINING_GUIDE.md             # Google Colab A100/L4 SFT + GRPO + GGUF and local MLX guide
├── schemas/
│   ├── offline_draft_v1.schema.json         # Lean draft contract (answer_grounding, offline_uncertainty, pending_checks)
│   └── reconciliation_v1.schema.json        # Online reconciliation + structured diff contract
├── src/offline_first_llm/
│   ├── contracts.py                         # Schema + semantic cross-reference validators + GBNF JSON schema builder
│   ├── privacy.py                           # Fail-closed PII regex + label-free prompt open-vocab privacy gate
│   ├── prompts.py                           # Offline drafting and reconciliation prompt builders
│   ├── uncertainty.py                       # Token entropy, log-loss, Brier score, adaptive ECE, ROC-AUC, bootstrap 95% CIs
│   └── calibration.py                       # Pure-Python < 1 ms L2 logistic uncertainty calibrator
├── calibration/
│   ├── fit_calibrator.py                    # 5-fold stratified OOF CV calibrator fitter
│   ├── v30_1_7b_grpo_q4km_calibrator.json   # Fitted v3.0 1.7B imatrix-Q4_K_M calibrator (0.0008 OOF ECE, 0.0039 ms/item)
│   ├── v12_grpo_q6k_calibrator.json         # Fitted v1.2 Q6_K companion calibrator weights (0.0028 ms/item)
│   └── v12_grpo_q4km_calibrator.json        # Fitted v1.2 imatrix-Q4_K_M companion calibrator weights (0.0027 ms/item)
├── cli/
│   ├── app.py                               # offline-llm CLI (draft, sync, reconcile, list, show) with fail-closed privacy gate
│   ├── store.py                             # Local SQLite draft & pending-check queue
│   ├── search.py                            # Pluggable search adapters (DuckDuckGo + Wikipedia, local BM25 corpus, manual)
│   └── diff.py                              # Terminal draft renderer and ANSI unified diff viewer
├── data/
│   ├── seed_probe_pool.jsonl                # 100 verifiable static probes disjoint from eval splits
│   ├── probe_base_model.py                  # Probes base models locally to map real blind spots + token entropy
│   ├── probe_hf_fast.py                     # Fast 519-item GPU base-model prober (curated + static TriviaQA + spec traps)
│   ├── build_sft_dataset.py                 # 5-bucket ChatML SFT generator (PoC 5k)
│   ├── build_v1_dataset.py                  # 4-way disjoint v1/v2 builder (train, val, cal, grpo_prompts, imatrix_calib)
│   ├── distill_v3_dataset.py                # Apache-2.0/MIT open-weight teacher distiller (OpenRouter + cached Serper)
│   ├── merge_v3_dataset.py                  # Merges distilled v3.0 rows with base-model probes into disjoint splits
│   └── validate_sft_dataset.py              # Strict contract, 0% PII, boilerplate ban, and 4-gram Jaccard auditor
├── training/
│   ├── rewards.py                           # Programmatic GRPO reward (format, privacy, asymmetric deferral, Brier)
│   ├── prep_training_data.py                # Exporters for MLX LoRA and TRL GRPO prompt datasets
│   ├── train_sft_mlx.py                     # Local Apple Silicon LoRA SFT launcher (mlx-lm)
│   ├── train_sft_trl.py                     # CUDA LoRA & QLoRA SFT trainer (assistant-only loss, TRL + PEFT)
│   ├── train_grpo_trl.py                    # CUDA disjoint GRPO trainer with CollapseGuardState early stop
│   ├── eval_hf_local.py                     # Fast in-process HF evaluator with real token logprobs and calibrator support
│   └── export_v1_gguf.sh                    # llama-imatrix + Q6_K and imatrix-Q4_K_M GGUF exporter
├── evals/
│   ├── datasets/v0_dev.jsonl                # 100-item development split (20 per bucket)
│   ├── datasets/v1_ood_dev.jsonl            # 50-item non-templated OOD dev split + v1_ood_corpus.jsonl
│   ├── datasets/v3_ux_dev.jsonl             # 60-item multi-turn, provisional-baseline, and noisy-search UX dev split
│   ├── datasets/v1_test.jsonl               # 200-item strictly disjoint held-out test split (40 per bucket)
│   ├── datasets/frozen_web_corpus.jsonl     # 85-document frozen web snapshot (60 targets + 25 hard distractors)
│   ├── build_datasets.py                    # Reproducible dataset & corpus builder
│   ├── retrieval.py                         # Pure-Python Okapi BM25 retriever (Recall@3 query utility grading)
│   ├── grader.py                            # Negation-aware deterministic grader + 95% bootstrap CIs
│   └── runner.py                            # OpenAI-compatible HTTP runner + deterministic mock backends
└── tests/                                   # Unit and end-to-end harness tests (77 tests)
```

---

## Documentation

- **[`v1.2` Model Card & Benchmark Report](docs/MODEL_CARD.md)** – Official locked `v1_test.jsonl` results, full checkpoint progression, companion calibrator metrics, CLI usage, and honest limitations.

- **[Android-to-AI & Robotics Learning Guide](docs/LEARNING_GUIDE.md)** – Plain-English walkthrough of every ML concept, numerical toy examples, glossary, and how each pattern transfers to robotics.
- **[Implementation Plan](docs/PLAN.md)** – Full 5-phase roadmap, release gates, risks, and compute estimates.
- **[Phase 1 Baseline Report](docs/PHASE1_BASELINE.md)** – Live `Qwen3-4B` vs. `Gemma-3-4B` comparison on `v0_dev.jsonl`.
- **[Phase 3 Training Guide](docs/PHASE3_TRAINING_GUIDE.md)** – Copy-paste Google Colab A100/L4 SFT + GRPO + GGUF instructions and free local Apple Silicon `mlx-lm` path.

## License

MIT – see [`LICENSE`](LICENSE).
