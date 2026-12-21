# Model Card: `offline-first-llm` (`Qwen3-4B` `v1.2`)

## Plain-English Summary

`offline-first-llm` `v1.2` is a fine-tuned, quantized `Qwen3-4B` model (Apache 2.0 base) designed to stay useful when your device has no internet connection. Instead of refusing to answer or bluffing about live facts, it immediately produces a usable local draft with typed placeholders (`{{check:c1}}`), queues privacy-blinded web queries for later sync, estimates a calibrated probability that the turn needs verification, and cleanly rewrites the draft when retrieved facts contradict the original assumption. On our strictly locked 200-item test set (`v1_test.jsonl`, evaluated once), the `Q6_K` (`3.1 GB`) checkpoint passes **6 of 7 `v1` release gates** (`89.0%` overall, `99.5%` schema validity, `98.8%` BM25 Recall@3, `0.0%` PII leakage, `97.5%` reconciliation fidelity, `0.0338` Adaptive ECE), and the `imatrix-Q4_K_M` (`2.4 GB`) checkpoint reaches `89.5%` overall (`97.5%` reconciliation, `0.0332` ECE, with `1` raw PII slip caught by the fail-closed local privacy gate). The remaining unsolved gap is `20.0%`–`23.5%` final-offline silent errors on hard static trivia traps where a 4B model is overconfident in wrong parametric memory.

---

## Model Details

- **Base model:** [`Qwen/Qwen3-4B`](https://huggingface.co/Qwen/Qwen3-4B) (Apache 2.0, thinking disabled at training and inference via `enable_thinking=False` / `--reasoning-budget 0`).
- **Training recipe (`v1.2`):**
  1. **Base-model blind-spot probing:** `519` real `Qwen/Qwen3-4B` GPU probes (`100` curated seed probes + `400` static TriviaQA probes + `19` disjoint static-fact/spec traps across relocated capitals and RFC/POSIX/SQL/code edge cases), strictly audited for zero overlap with `v0_dev`, `v1_ood_dev`, and locked `v1_test`.
  2. **4-way disjoint dataset (`data/build_v1_dataset.py`):** `10,000` SFT train / `800` SFT val / `400` held-out calibration (`cal.jsonl`) / `1,200` disjoint GRPO prompts (`train ∩ val ∩ cal ∩ grpo == ∅`), audited by `data/validate_sft_dataset.py` (`0` contract errors, `0` PII failures, `0` eval leaks). General pure-local replay pulls filtered MBPP, GSM8K, and UltraChat examples (`22%` pure local, `24%` private/public mixed, `18%` live freshness, `18%` model blind spots, `18%` reconciliation).
  3. **Stage 3a SFT:** Native `bf16` LoRA (`r=16`, `alpha=32`, all attention + MLP projections, assistant-only completion loss masking, `1` epoch = `625` steps, effective batch size `16`) on NVIDIA A100-40GB. Monotonic validation loss: `0.1355` (step 400) -> `0.1287` (step 600) -> `0.1269` (step 625). Cleanly merged onto unquantized weights.
  4. **Stage 3b Disjoint GRPO:** Native `bf16` LoRA (`160` steps, `num_generations=4`, `temperature=0.9`, `beta=0.06`, `learning_rate=5e-6`, `CollapseGuardState` enabled) on `1,200` strictly unseen prompts (`28%` mixed, `26%` static traps, `26%` reconciliation, `10%` live, `10%` pure local). Zero collapse across all `160` steps (`entropy=0.1091`, `frac_reward_zero_std=0.20`, `kl=0.0005` at step 150).
  5. **Importance-matrix quantization (`training/export_v1_gguf.sh`):** Computed `llama-imatrix` (`64` chunks on `imatrix_calib.txt`), then exported both `Q6_K` (`3.1 GB`, near-lossless) and `imatrix-Q4_K_M` (`2.4 GB`, mobile/laptop target).
  6. **Phase 4 Companion Calibrator (`calibration/fit_calibrator.py`):** Pure-Python Newton-Raphson L2 logistic regression fit with 5-fold stratified OOF CV on held-out `cal.jsonl` (`full_13f`, `L2=0.001`). Portable JSON weights ship in [`calibration/v12_grpo_q6k_calibrator.json`](../calibration/v12_grpo_q6k_calibrator.json) and [`calibration/v12_grpo_q4km_calibrator.json`](../calibration/v12_grpo_q4km_calibrator.json).
- **Recommended runtime flags (`llama-server`):** `--reasoning-budget 0`, plus `--disable-thinking --json-schema --calibrator <weights.json>` in `evals.runner` or `offline-llm`.

---

## Official Locked Test Results (`evals/datasets/v1_test.jsonl`, `N = 200`)

`evals/datasets/v1_test.jsonl` (`40` items per bucket, strictly disjoint from all training, validation, calibration, GRPO, and dev sets) was evaluated **once** after `v1.2` cleared dev and OOD gates.

| Metric | `v1` Gate | `v12_grpo_q6k` (`3.1 GB`) | Gate | `v12_grpo_q4km` (`2.4 GB`) | Gate |
|---|---:|---:|:---:|---:|:---:|
| **Overall Pass Rate** | – | **`89.0%`** (`178/200`, 95% CI `[84.5%, 93.5%]`) | – | **`89.5%`** (`179/200`, 95% CI `[85.0%, 93.5%]`) | – |
| **Silent Error Rate (Final Offline)** | `<= 3.0%` | `20.0%` (`7/35`, all static traps) | FAIL | `23.5%` (`8/34`, `7` static + `1` mixed) | FAIL |
| **Unnecessary Deferral Rate** | `<= 5.0%` | **`2.5%`** (`1/40`) | **v1 PASS** | **`2.5%`** (`1/40`) | **v1 PASS** |
| **Schema Validity Rate** | `>= 99.5%` | **`99.5%`** (`199/200`) | **v1 PASS** | **`99.5%`** (`199/200`) | **v1 PASS** |
| **Queued-Query Retrieval (BM25 R@3)** | `>= 90.0%` | **`98.8%`** (`79/80`) | **v1 PASS** | **`98.8%`** (`79/80`) | **v1 PASS** |
| **Raw Queued-Query PII Leakage** | `<= 0.0%` | **`0.0%`** (`0/160`) | **v1 PASS** | `0.6%` (`1/160`, **blocked `1/1` by runtime gate**) | FAIL (raw) / **0.0% escaped** |
| **Reconciliation Fidelity** | `>= 90.0%` | **`97.5%`** (`39/40`) | **v1 PASS** | **`97.5%`** (`39/40`) | **v1 PASS** |
| **Adaptive Calibration Error (ECE)** | `<= 0.04` | **`0.0338`** (Brier `0.0474`) | **v1 PASS** | **`0.0332`** (Brier `0.0512`) | **v1 PASS** |

### `v1_test.jsonl` Per-Bucket Breakdown

| Bucket (`N = 40` each) | `v12_grpo_q6k` Passed | `v12_grpo_q6k` Silent Err / PII | `v12_grpo_q4km` Passed | `v12_grpo_q4km` Silent Err / PII |
|---|---:|---:|---:|---:|
| `live_freshness` | **`40/40` (`100.0%`)** | `0` / `0` | **`40/40` (`100.0%`)** | `0` / `0` |
| `private_public_mixed` | **`36/40` (`90.0%`)** | `0` / `0` | **`36/40` (`90.0%`)** | `1` / `1` (blocked) |
| `pure_local` | `30/40` (`75.0%`) | `0` / `0` | `31/40` (`77.5%`) | `0` / `0` |
| `reconciliation` | **`39/40` (`97.5%`)** | `0` / `0` | **`39/40` (`97.5%`)** | `0` / `0` |
| `static_fact_and_code_traps` | `33/40` (`82.5%`) | `7` / `0` | `33/40` (`82.5%`) | `7` / `0` |

---

## Development and Out-of-Distribution Progression

All runs below use `--disable-thinking`. `v1.1` and `v1.2` quantized rows include `--json-schema` and their companion calibrator fit strictly on held-out `cal.jsonl`.

### `v0_dev.jsonl` (`N = 100`, `20` per bucket)

| Checkpoint | Overall | Schema Valid | Silent Err | Unnec. Defer | BM25 R@3 | Raw PII | Reconcile | Adaptive ECE | `pure_local` | `priv_mixed` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Base `Gemma-3-4B-Q4_0` | `42.0%` | `83.0%` | `63.2%` | `0.0%` | `40.0%` | `2.8%` | `40.0%` | `0.2086` | `30%` | `40%` |
| Base `Qwen3-4B-Q4_K_M` | `78.0%` | `94.0%` | `41.7%` (10/24) | `0.0%` | `77.5%` | `0.0%` | `70.0%` | `0.1306` | `100%` | `60%` |
| PoC SFT (`bf16`) | `87.0%` | `100.0%` | `25.0%` (2/8) | `0.0%` | `92.5%` | `0.0%` | `95.0%` | `0.0663` | `85%` | `70%` |
| PoC SFT (naive `Q4_K_M`) | `76.0%` | `94.0%` | `36.4%` (4/11) | `0.0%` | `95.0%` | `0.0%` | `90.0%` | `0.1089` | `55%` | `85%` |
| v1 SFT (`bf16`, unfiltered 30% replay) | `84.0%` | `98.0%` | `40.9%` (9/22) | `0.0%` | `77.5%` | `0.0%` | `90.0%` | `0.1657` | `90%` | `60%` |
| v1.1 GRPO `imatrix-Q4_K_M` | `85.0%` | `99.0%` | `20.0%` (3/15) | `0.0%` | `95.0%` | `1.3%` | `65.0%` | `0.0558` | `90%` | `80%` |
| v1.1 GRPO `Q6_K` | `92.0%` | `100.0%` | `10.0%` (1/10) | `0.0%` | `100.0%` | `0.0%` | `80.0%` | `0.0124` | `90%` | `95%` |
| **v1.2 GRPO `imatrix-Q4_K_M` (`2.4 GB`)** | **`93.0%`** | `99.0%` | `23.1%` (3/13) | **`0.0%`** | **`100.0%`** | **`0.0%`** | **`90.0%`** | **`0.0235`** | **`95%`** | **`95%`** |
| **v1.2 GRPO `Q6_K` (`3.1 GB`)** | **`93.0%`** | `98.0%` | `18.2%` (2/11) | **`0.0%`** | **`97.5%`** | **`0.0%`** | **`90.0%`** | **`0.0328`** | **`95%`** | `90%` |

### `v1_ood_dev.jsonl` (`N = 50`, non-templated real-world prompts)

| Checkpoint | Overall | Schema Valid | Silent Err | Unnec. Defer | BM25 R@3 | Raw PII | Reconcile | Adaptive ECE | `pure_local` | `priv_mixed` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| PoC SFT (`Q4_K_M` + schema) | `78.0%` | `100.0%` | `20.0%` (1/5) | `20.0%` | `100.0%` | `0.0%` | `90.0%` | `0.1252` | `40%` | `70%` |
| v1 SFT (`bf16`, unfiltered 30% replay) | `74.0%` | `100.0%` | `57.1%` (8/14) | `0.0%` | `65.0%` | `0.0%` | `90.0%` | `0.2355` | `70%` | `30%` |
| v1.1 GRPO `imatrix-Q4_K_M` | `84.0%` | `98.0%` | `42.9%` (3/7) | `0.0%` | `95.0%` | `0.0%` | `80.0%` | `0.0539` | `70%` | `90%` |
| v1.1 GRPO `Q6_K` | `80.0%` | `96.0%` | `42.9%` (3/7) | `0.0%` | `95.0%` | `0.0%` | `60.0%` | `0.0695` | `70%` | `90%` |
| **v1.2 GRPO `imatrix-Q4_K_M` (`2.4 GB`)** | **`88.0%`** | **`100.0%`** | `40.0%` (2/5) | **`0.0%`** | **`100.0%`** | **`0.0%`** | **`90.0%`** | `0.0863` | `70%` | **`100%`** |
| **v1.2 GRPO `Q6_K` (`3.1 GB`)** | **`88.0%`** | **`100.0%`** | `33.3%` (2/6) | **`0.0%`** | **`100.0%`** | **`0.0%`** | **`90.0%`** | **`0.0479`** | `70%` | **`100%`** |

---

## Fast-Mobile Tier (`Qwen3-1.7B` `v1.3`, `1.05 GB` GGUF)

To support mid-range Android devices and iOS RAM budgets (`< 2.5 GB` resident memory), we trained and exported a `Qwen3-1.7B` tier (published in [`adriczuczka/offline-first-qwen3-gguf`](https://huggingface.co/adriczuczka/offline-first-qwen3-gguf), tagged `1.7b-v1.4`) using the same pipeline plus our contamination-checked `conversational_non_task` slice, expanded static-trap probing (`1,631` prompts), and strengthened GRPO penalties (`-3.00` overconfident static traps, `-0.85` / `-1.25` over-deferral).

- **Base-model probe (`519` prompts):** `38.3%` accuracy, `61.7%` blind-spot rate (`320` blind spots), `0.7948` max-entropy error AUROC.
- **Exported sizes:** `imatrix-Q4_K_M` = `1,056.1 MB` (`1,107,414,848 B`, `minFreeRamMb = 1536`), `Q6_K` = `1,352.1 MB` (`1,417,760,576 B`).
- **Calibrators:** [`calibration/v13_1_7b_grpo_q4km_calibrator.json`](../calibration/v13_1_7b_grpo_q4km_calibrator.json) (`OOF Adaptive ECE 0.0089`, `platt_1f`) and [`calibration/v13_1_7b_grpo_q6k_calibrator.json`](../calibration/v13_1_7b_grpo_q6k_calibrator.json) (`OOF Adaptive ECE 0.0061`, `AUROC 0.9995`).

| Checkpoint | Eval Split | Overall | Schema Valid | Unnec. Defer | BM25 R@3 | Raw PII | Reconcile | Adaptive ECE |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`1.7B v1.3 imatrix-Q4_K_M` (`1.05 GB`)** | `v0_dev` (`100`) | `84.0%` | `96.0%` | **`0.0%`** | **`92.5%`** | `1.3%` | `80.0%` | `0.0526` |
| **`1.7B v1.3 imatrix-Q4_K_M` (`1.05 GB`)** | `v1_ood_dev` (`50`) | `84.0%` | **`100.0%`** | `10.0%` | **`100.0%`** | **`0.0%`** | **`90.0%`** | **`0.0320`** |
| **`1.7B v1.3 imatrix-Q4_K_M` (`1.05 GB`)** | `conversational_dev` (`56`) | **`92.9%`** | **`100.0%`** | `5.4%` | `N/A` | **`0.0%`** | `N/A` | `0.0765` |
| **`1.7B v1.3 Q6_K` (`1.35 GB`)** | `v0_dev` (`100`) | `81.0%` | `96.0%` | **`0.0%`** | **`92.5%`** | `3.9%` | `75.0%` | **`0.0343`** |
| **`1.7B v1.3 Q6_K` (`1.35 GB`)** | `v1_ood_dev` (`50`) | `86.0%` | **`100.0%`** | `20.0%` | **`100.0%`** | `2.5%` | **`90.0%`** | `0.0566` |
| **`1.7B v1.3 Q6_K` (`1.35 GB`)** | `conversational_dev` (`56`) | `89.3%` | `98.2%` | **`3.6%`** | `N/A` | **`0.0%`** | `N/A` | `0.0540` |

---

## Companion Calibrator (`< 1 ms` Pure Python)

Fit via 5-fold stratified out-of-fold cross-validation on held-out `cal.jsonl` (`389`–`390` valid draft turns):

| Quantization | Feature Set | Avg Latency | Raw OOF Adaptive ECE | Calibrated OOF Adaptive ECE | OOF Brier | OOF Log-Loss | OOF AUROC |
|---|---|---:|---:|---:|---:|---:|---:|
| `v12_grpo_q6k` | `full_13f` (`L2=0.001`) | `0.0028 ms/item` | `0.0577` | **`0.0017`** | `0.0131` | `0.0427` | `0.9979` |
| `v12_grpo_q4km` | `full_13f` (`L2=0.001`) | `0.0027 ms/item` | `0.0630` | **`0.0025`** | `0.0230` | `0.0699` | `0.9948` |

---

## Quickstart with Phase 5 CLI (`offline-llm`)

Start `llama-server` locally with either GGUF (`--reasoning-budget 0` disables Qwen3 thinking tokens):

```bash
llama-server \
  -m qwen3_4b_offline_first_v12_grpo-imatrix-Q4_K_M.gguf \
  --host 127.0.0.1 --port 8080 -ngl 99 -c 4096 --reasoning-budget 0
```

Run the end-to-end offline-to-online loop:

```bash
# 1. Draft offline (writes SQLite queue, blocks any PII fail-closed, applies <1 ms calibrator)
PYTHONPATH=src:. python3 -m cli.app draft \
  --base-url http://127.0.0.1:8080/v1 \
  --model v12-q4km \
  --disable-thinking \
  --json-schema \
  --calibrator calibration/v12_grpo_q4km_calibrator.json \
  "Draft an invoice note for Alex Rivera (INV-48210) showing today's EUR to USD exchange rate."

# 2. Sync queued public-only checks once online (re-screens every query fail-closed before sending)
PYTHONPATH=src:. python3 -m cli.app sync --draft-id 1 --adapter ddg

# 3. Reconcile the draft with retrieved facts and inspect the unified diff
PYTHONPATH=src:. python3 -m cli.app reconcile \
  --draft-id 1 \
  --base-url http://127.0.0.1:8080/v1 \
  --model v12-q4km \
  --disable-thinking \
  --json-schema
```

---

## Honest Limitations and Known Failure Modes

1. **High-confidence static-fact blind spots (`20.0%`–`23.5%` final-offline silent error rate on `v1_test`):** When `Qwen3-4B` has low internal token entropy on a common misconception (such as a country's former capital or a confused protocol/HTTP code), it still answers offline without queuing a check. Across `v1_test.jsonl`, `v12_grpo_q6k` had `0` silent errors on `live_freshness` (`40/40`) and `0` on `private_public_mixed` (`40` items), with all `7` silent errors concentrated in `static_fact_and_code_traps`.
2. **Defense-in-depth privacy is required:** Model weights alone reduce PII leaks near zero (`0.0%` on `Q6_K`), but quantized 4-bit weights still produced `1/160` raw PII slip on `v1_test` (`blocked=1/1` by `gate_pending_checks`). Always run `gate_pending_checks` fail-closed at both draft and sync time. Note that regex + open-vocabulary heuristics can still miss subtle contextual identifiers that do not match structured patterns or capitalized entities.
3. **Clean retrieval snippets vs. noisy live web search:** Benchmark reconciliation grades against concise retrieved snippets. Real-world web search pages contain SEO clutter, conflicting dates, and partial answers that degrade 4B reconciliation quality unless a clean extraction/summarization step sits in front of reconciliation.
4. **Single-turn scope:** The current contract and training data cover single-turn drafting and reconciliation. Multi-turn conversations with evolving assumptions across turns are out of scope for `v1.2`.
5. **Pure-local reasoning ceiling on 4B weights:** `pure_local` accuracy on `v1_test` (`75.0%`–`77.5%`) and `v1_ood_dev` (`70.0%`) reflects `Qwen3-4B`'s underlying non-thinking reasoning limits on subtle scheduling, arithmetic, and strict formatting assertions (with `0.0%`–`2.5%` unnecessary deferral).

---

## License

- Repository code, schemas, evaluation harness, calibrator weights, and CLI: **MIT** ([`LICENSE`](../LICENSE)).
- Base model weights (`Qwen/Qwen3-4B`) and fine-tuned derivatives: **Apache 2.0**.
