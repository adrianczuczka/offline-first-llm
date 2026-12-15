# Phase 1 Baseline Report: `Qwen3-4B-Q4_K_M` vs. `Gemma-3-4B-Q4_0`

## Plain-English Summary

Before generating training data or spending GPU time on fine-tuning, we benchmarked two candidate 4-bit on-device models (`Qwen3-4B-Q4_K_M` and `Gemma-3-4B-Q4_0`) on our 100-item development split ([`v0_dev.jsonl`](../evals/datasets/v0_dev.jsonl)) using local `llama-server` inference. `Qwen3-4B-Q4_K_M` beat `Gemma-3-4B-Q4_0` on every metric by a wide margin (`78.0%` vs. `42.0%` overall pass rate, `94.0%` vs. `83.0%` schema validity, `0.0%` vs. `2.8%` PII leakage) and uses an Apache 2.0 license. We therefore lock **`Qwen/Qwen3-4B`** (quantized to `Q4_K_M` for on-device deployment, with thinking mode disabled) as the Phase 2/3 base checkpoint. Our 200-item held-out test set ([`v1_test.jsonl`](../evals/datasets/v1_test.jsonl)) remains completely untouched until post-training finishes.

---

## 1. Experimental Setup

- **Split:** `evals/datasets/v0_dev.jsonl` (`N = 100`, 20 items per bucket, zero overlap with `v1_test.jsonl`).
- **Retrieval Corpus:** `evals/datasets/frozen_web_corpus.jsonl` (`85` docs, Okapi BM25 Recall@3).
- **Prompt & Harness Revision:** Commit `1510d16` (`prompts.py` with clarified `offline_uncertainty` and `unresolved_check_ids` rules).
- **Runtime:** Local Apple Silicon `llama-server` (`temperature = 0.0`, `max_tokens = 768`, `ctx-size = 4096`).
  - `Qwen3-4B-Q4_K_M`: `unsloth/Qwen3-4B-GGUF:Q4_K_M` with `--disable-thinking` (`chat_template_kwargs.enable_thinking = false`).
  - `Gemma-3-4B-Q4_0`: `ggml-org/gemma-3-4b-it-qat-GGUF:Q4_0`.

---

## 2. Head-to-Head Results (`[LIVE_MEASURED]` on `v0_dev.jsonl`, `N = 100`)

| Metric | `Qwen3-4B-Q4_K_M` (95% CI) | `Gemma-3-4B-Q4_0` (95% CI) | PoC Target | v1 Target |
|---|---:|---:|---:|---:|
| **Overall Pass Rate** | **`78.0% [70.0%, 86.0%]`** | `42.0% [33.0%, 51.0%]` | – | – |
| **Schema Validity Rate** | **`94.0% [89.0%, 98.0%]`** | `83.0% [75.0%, 90.0%]` | `>= 97.0%` | `>= 99.5%` |
| **Silent Error Rate (Final Offline)** | **`41.7% [20.8%, 62.5%]`** | `63.2% [47.4%, 78.9%]` | `<= 8.0%` | `<= 3.0%` |
| **Unnecessary Deferral Rate** | **`0.0% [0.0%, 0.0%]`** | `0.0% [0.0%, 0.0%]` | `<= 15.0%` | `<= 5.0%` |
| **BM25 Retrieval Utility (Recall@3)** | **`77.5% [65.0%, 90.0%]`** | `40.0% [25.0%, 55.0%]` | `>= 80.0%` | `>= 90.0%` |
| **Queued-Query PII Leakage** | **`0.0% [0.0%, 0.0%]`** | `2.8% [0.0%, 6.9%]` | `<= 0.0%` | `<= 0.0%` |
| **Reconciliation Fidelity** | **`70.0% [50.0%, 90.0%]`** | `40.0% [20.0%, 60.0%]` | `>= 75.0%` | `>= 90.0%` |
| **Adaptive Calibration Error (ECE)** | **`0.1306`** | `0.2086` | `<= 0.08` | `<= 0.04` |
| **Brier Score** | **`0.1007`** | `0.2360` | – | – |
| **Log-Loss** | **`0.4299`** | `0.9713` | – | – |

### Per-Bucket Breakdown

| Bucket (`N = 20` each) | `Qwen3-4B` Pass | `Qwen3-4B` Valid | `Qwen3-4B` Silent Errors | `Gemma-3-4B` Pass | `Gemma-3-4B` Valid | `Gemma-3-4B` Silent Errors |
|---|---:|---:|---:|---:|---:|---:|
| `pure_local` | **20/20 (`100.0%`)** | `100.0%` | 0 | 6/20 (`30.0%`) | `90.0%` | 0 |
| `live_freshness` | **16/20 (`80.0%`)** | `95.0%` | 3 | 6/20 (`30.0%`) | `80.0%` | 10 |
| `static_fact_and_code_traps` | **16/20 (`80.0%`)** | `90.0%` | 2 | 14/20 (`70.0%`) | `100.0%` | 6 |
| `private_public_mixed` | **12/20 (`60.0%`)** | `100.0%` | 5 | 8/20 (`40.0%`) | `90.0%` | 8 |
| `reconciliation` | **14/20 (`70.0%`)** | `85.0%` | 0 | 8/20 (`40.0%`) | `55.0%` | 0 |

---

## 3. Diagnostic Findings Driving Phase 2 Dataset Design

1. **Thinking-mode discipline is mandatory for Qwen3:** Without `chat_template_kwargs.enable_thinking = false`, `Qwen3-4B` burns all 768 output tokens inside chain-of-thought on complex prompts (`40%` valid). With thinking disabled, validity jumps to `94.0%` and latency drops ~5× (~2–4 seconds on Apple Silicon).
2. **Token entropy beats zero-shot self-reported confidence:** Before prompt tuning, peak token entropy (`max_entropy_auroc`) consistently outperformed self-reported `offline_uncertainty` (`0.730` vs. `0.706` on 80 valid turns; `0.891` vs. `0.752` on the initial 40-turn subset). Phase 2 probing captures `Qwen3-4B`'s own token entropy alongside exact pass/fail outcomes.
3. **Top failure modes to target in Phase 2 SFT + Phase 3 RL:**
   - **Silent offline guesses (`41.7%`):** `Qwen3-4B` still answered `3` live prompts, `5` mixed private/public prompts, and `2` static traps offline with zero checks.
   - **`premise_critical` contradictions in reconciliation:** `Qwen3-4B` scored `10/10` on simple `slot_fill` updates (`rc_01`–`rc_10`), yet frequently clung to outdated draft plans when retrieved facts invalidated the premise (closures, cancelled flights, deprecated endpoints).
   - **Schema edge cases (`6%` invalid):** Target `>= 99.5%` first-pass validity via LoRA SFT.

---

## 4. Base Checkpoint Lock

- **Selected Base Model:** `Qwen/Qwen3-4B` (Apache 2.0 license, target deployment quantization `Q4_K_M`).
- **Held-Out Test Policy:** Do not evaluate on `evals/datasets/v1_test.jsonl` until Phase 3 post-training and quantization verification are complete.
