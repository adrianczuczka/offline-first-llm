# Android-to-AI & Robotics Learning Guide (`offline-first-llm`)

## Plain-English Summary

This guide turns `offline-first-llm` into a hands-on applied AI textbook written for an Android engineer moving into machine learning and robotics. Every concept in this project – building automated exams before training, measuring whether a model knows what it does not know, probing a small model for its real blind spots, fine-tuning compact adapter weights, and using rule-based reinforcement learning – maps directly to habits you already use in mobile engineering and to core problems in robotics. Each section explains the idea in plain English, gives a short numerical example, points straight to the exact file in this repository, and connects it to how similar systems work on physical robots.

---

## 1. Android → AI & Robotics Mental Model Map

You already know more of applied ML systems engineering than it feels like. Most production AI work is software engineering around probabilistic components:

| What you know from Android | Equivalent in `offline-first-llm` (Applied AI) | Equivalent in Robotics / Embodied AI |
|---|---|---|
| Protobuf / JSON Schema / `sealed class` contract | Strict structured output contract ([`offline_draft_v1.schema.json`](../schemas/offline_draft_v1.schema.json), [`contracts.py`](../src/offline_first_llm/contracts.py)) | Action-space interface (bounded joint targets, typed skill primitives) |
| Unit tests & CI release gates | Deterministic evaluation harness ([`grader.py`](../evals/grader.py)) | Automated simulation test suite (Isaac Lab / MuJoCo) before hardware trials |
| Staging vs. production rollout | `train` / `val` / `v0_dev` / locked `v1_test` splits | Sim training vs. held-out test scenarios vs. real-world deployment |
| Reading stack traces & Crashlytics | **Error analysis** – reading raw failing model outputs before changing code | Inspecting robot rollout failures (grasps, collisions, perception misses) |
| WorkManager offline sync queue | Offline draft + queued `pending_checks` + online reconciliation | Onboard edge autonomy under intermittent connectivity with deferred cloud sync |
| APK shrinking / ProGuard / memory budgets | **4-bit quantization (`Q4_K_M`)** shrinking ~8 GB weights to ~2.5 GB | Running quantized vision/control policies on Jetson / mobile NPUs under thermal limits |
| Input validation / permission checks | Fail-closed privacy gate ([`privacy.py`](../src/offline_first_llm/privacy.py)) | Deterministic safety shield / control barrier outside a learned neural policy |
| Confidence thresholds & retry fallbacks | Calibrated `p_needs_check` + token entropy ([`uncertainty.py`](../src/offline_first_llm/uncertainty.py)) | Out-of-distribution (OOD) detection – slow down, stop, or ask an operator when uncertain |

---

## 2. Phase 1: Eval-First Engineering, Baselines, and Uncertainty

**Core rule of applied ML:** Never train a model until you have an automated way to measure whether training actually helped.

### 2.1 Zero-Shot Baseline & Error Analysis
- **Zero-shot** means testing an unmodified off-the-shelf model using instructions only (no weight updates).
- **Baseline** is your starting score before training.
- **Error analysis** means reading actual failed outputs instead of looking only at aggregate percentages.

**What actually happened on your MacBook Pro in Phase 1 ([`docs/PHASE1_BASELINE.md`](PHASE1_BASELINE.md)):**
1. First `Qwen3-4B` smoke test scored **`0.0%` valid JSON** – reading 1 raw output showed `Qwen3-4B` produced exact valid JSON prefixed with a stray `</think>\n\n` tag.
2. First full 100-item run scored **`29.0%` pass / `40.0%` valid** – reading 4 raw failures showed `--reasoning-budget 0` had not disabled thinking on hard prompts, so the model burned all 768 output tokens thinking out loud before ever printing JSON. Adding `--disable-thinking` (`chat_template_kwargs.enable_thinking = false`) jumped validity to **`93.0%`** and overall pass to **`68.0%`**, and cut latency ~5×.
3. Inspecting `mean_p` per bucket revealed **`0.049`** on live queries (causing `ECE = 0.5296`) because *our own* prompt example showed `"offline_uncertainty": 0.05` right above `"pending_checks"`. Fixing two sentences in [`prompts.py`](../src/offline_first_llm/prompts.py) jumped `Qwen3-4B` to **`78.0%`** pass and dropped ECE from `0.5296` → `0.1306` with zero training.
4. Comparing two 4-bit candidates on the exact same 100 dev items gave a clear, evidence-backed choice: `Qwen3-4B-Q4_K_M` (`78.0%`, Apache 2.0) beat `Gemma-3-4B-Q4_0` (`42.0%`, `2` PII leaks) on every metric.
5. What stayed broken *after* fixing our prompt – **`41.7%` silent errors** and **`premise_critical` reconciliation failures** (clinging to closed restaurants or cancelled flights) – proved fine-tuning is genuinely needed and told us exactly what to train on.

### 2.2 Why We Lock `v1_test.jsonl` (Data Split Hygiene)
You have four separate datasets with distinct roles:
- **`train.jsonl` (`4,500` rows):** The optimizer updates model weights on these.
- **`val.jsonl` (`500` rows):** Checked periodically *during* training to detect **overfitting** (when training loss keeps dropping while validation loss rises, meaning the model is memorizing rather than generalizing) and select the best checkpoint.
- **`v0_dev.jsonl` (`100` rows):** Your working exam for debugging prompts, schemas, and comparing base models.
- **`v1_test.jsonl` (`200` rows):** Locked and unseen until Phase 3 training finishes. If you tune prompts or training rules while looking at `v1_test`, your score becomes an illusion (**data leakage**).

### 2.3 Key Metrics Explained with 3-Line Toy Examples

#### Token Entropy (Reading the Model's Hesitation)
Every time a language model generates the next word (*token*), it outputs a probability distribution over its vocabulary. **Token entropy** measures how spread out that distribution is: $H = -\sum_i p_i \ln p_i$ (in nats).
- **Confident token:** probabilities `[0.99, 0.01]` → $H \approx 0.056$ (sharp peak).
- **Uncertain token:** probabilities `[0.50, 0.50]` → $H = \ln(2) \approx 0.693$ (coin flip).
- **Why it mattered here:** In [`uncertainty.py`](../src/offline_first_llm/uncertainty.py), watching `Qwen3-4B`'s peak token entropy predicted when it needed internet better than its own self-reported JSON number (`0.730`–`0.891` AUROC vs. `0.706`–`0.752`).

#### Brier Score, Log-Loss, and Adaptive ECE (Calibration)
A **calibrated** probability matches real-world frequency: among all times a model predicts `p = 0.80`, the event should happen ~`80%` of the time.
- **Brier score:** Mean squared error $\frac{1}{N}\sum (p_i - y_i)^2$ where $y_i \in \{0, 1\}$. Predicting `0.90` on `y = 1` gives error `0.01`; predicting `0.10` on `y = 1` gives error `0.81`. Lower is better.
- **Log-loss (binary cross-entropy):** $-\frac{1}{N}\sum [y_i \ln p_i + (1-y_i)\ln(1-p_i)]$. Penalizes confident wrong predictions severely (`p = 0.01` on `y = 1` costs `4.60`).
- **Strictly proper scoring rule:** Both Brier score and log-loss have a mathematical property – a model uniquely maximizes its expected score only by outputting its *true* probability, never by gaming `0.0` or `1.0`.
- **Adaptive ECE (Expected Calibration Error):** Sorts predictions into equal-sized bins and measures the average gap `|mean_predicted_p - actual_rate|`. Equal-sized (*adaptive*) bins avoid noisy empty bins on smaller datasets.

#### AUROC (Ranking Quality)
**AUROC** (Area Under the ROC Curve) asks: *If I pick one random item that needed internet (`y = 1`) and one random item that did not (`y = 0`), what is the probability the score ranks the `y = 1` item higher?*
- `0.50` = random coin flip.
- `0.75` = useful signal.
- `1.00` = perfect separation.

#### Bootstrap 95% Confidence Intervals
With `N = 100` (or `N = 20` per bucket), a single score like `70.0%` has real sampling noise. **Bootstrapping** ([`bootstrap_ci`](../src/offline_first_llm/uncertainty.py)) resamples your `N` graded scores with replacement `1,000` times and takes the 2.5th and 97.5th percentiles.
- `Qwen3-4B` overall pass: `78.0% [70.0%, 86.0%]` vs. `Gemma-3-4B`: `42.0% [33.0%, 51.0%]`. Non-overlapping intervals tell you the difference is real, not luck.

#### Okapi BM25 Recall@3 (Query Utility)
Instead of checking whether a search query contains hardcoded words, [`retrieval.py`](../evals/retrieval.py) indexes 85 frozen web documents (60 target facts + 25 historical/sibling distractors) using **BM25** (a classic term-frequency / inverse-document-frequency search ranking formula). **Recall@3** checks whether the emitted query pulls the exact right document into the top 3 results. Vague queries like `"check info online"` score `0.0%`.

---

## 3. Phase 2: Model-Specific Dataset Engineering

**Core rule:** Data quality beats fancy training tricks. Every flaw in your training data gets amplified by fine-tuning.

### 3.1 Base-Model Probing ([`data/probe_base_model.py`](../data/probe_base_model.py))
If you ask a huge frontier model to generate "when to defer" training labels for `Qwen3-4B`, the labels will be wrong – a frontier model does not know what `Qwen3-4B` knows or forgets. Instead, we quizzed `Qwen3-4B-Q4_K_M` directly on 100 verifiable static facts ([`data/seed_probe_pool.jsonl`](../data/seed_probe_pool.jsonl)):
- **`52/100` `confident_correct`** (right, `max_entropy < 0.45`) → labeled as offline `unverified_memory` (`offline_uncertainty ≈ 0.08`).
- **`31/100` `hesitant_correct`** (right, `max_entropy >= 0.45`) → labeled as `mixed_memory_and_checks` with background verification (`0.60`).
- **`17/100` `blind_spot_wrong`** (actually missed, e.g., history dates and tricky geography/math; `0` misses on science) → labeled as `deferred_to_checks` (`0.90`).
- Measured **`max_entropy_error_auroc = 0.678`** on static facts alone – real signal, while also showing confident memorized errors still slip past entropy.

### 3.2 Targeted Balancing & Anti-Contamination ([`data/build_sft_dataset.py`](../data/build_sft_dataset.py), [`data/validate_sft_dataset.py`](../data/validate_sft_dataset.py))
- **Targeted weighting:** Because Phase 1 showed `Qwen3-4B` struggled most on `premise_critical` contradictions and silent live guesses, we allocated `45%` of reconciliation rows (`450/1,000`) to rewriting broken premises and mixed implicit live queries without keywords like `"latest"` or `"current"`.
- **Anti-contamination:** Before touching a GPU, [`validate_sft_dataset.py`](../data/validate_sft_dataset.py) audited all `5,000` rows (`4,500` train / `500` val) and verified:
  - `0` contract failures, `0` PII leaks, `0` exact eval overlaps, `0` **4-gram Jaccard (`>= 0.70`)** near-duplicate overlaps (overlapping 4-word phrase similarity, catching `8` near-matches during generation), `0` shared private entities with eval, and `0` train/val overlaps.
- **Honest limitation:** Outside of the `100` real `Qwen3-4B` probes, this PoC dataset is synthetic. Synthetic data is ideal for fast PoC validation; production v1 (`25,000+` rows) should probe large real pools (TriviaQA, GSM8K, anonymized user prompts) through the exact same pipeline.

---

## 4. Phase 3: Post-Training (LoRA SFT, GRPO RL, and Quantization)

### 4.1 What LoRA Actually Does ([`training/train_sft_trl.py`](../training/train_sft_trl.py), [`training/train_sft_mlx.py`](../training/train_sft_mlx.py))
Full fine-tuning updates all 4 billion weights of `Qwen3-4B`, requiring huge GPU memory for optimizer states and risking *catastrophic forgetting* (erasing general language skills).

**LoRA (Low-Rank Adaptation)** freezes every original weight matrix $W$ (say `4096 × 4096` = **16.7 million** numbers) and adds two tiny trainable matrices $A$ (`4096 × 16`) and $B$ (`16 × 4096`) alongside it:
$$W_{\text{new}} = W_{\text{frozen}} + \frac{\alpha}{r}(A \cdot B)$$
- Trainable parameters in that layer: `4096 × 16 + 16 × 4096` = **131,072** numbers (**0.78%** of the original layer!).
- **QLoRA (`--qlora-4bit`)** goes one step further: keeps $W_{\text{frozen}}$ compressed in 4-bit NF4 while training $A$ and $B$ in 16-bit `bfloat16`, letting a 4B model fine-tune comfortably on a 16–24 GB GPU (like Colab L4) or an Apple Silicon MacBook Pro (`mlx-lm`).
- When training finishes, you **merge** $A \cdot B$ back into $W$ in `bfloat16` (`merge_and_unload()`), adding **zero extra inference latency**.

### 4.2 Why We Do Both SFT and GRPO RL ([`training/rewards.py`](../training/rewards.py), [`training/train_grpo_trl.py`](../training/train_grpo_trl.py))
- **Stage 3a – SFT (Supervised Fine-Tuning)** trains by **imitation** (*next-token cross-entropy loss* on your `4,500` ideal JSON targets). SFT is great at teaching strict JSON formatting, placeholder syntax, and reconciliation structure. Its weakness: SFT treats every token error equally and never experiences the *consequences* of a silent hallucination vs. an unnecessary check.
- **Stage 3b – GRPO (Group Relative Policy Optimization)** trains by **trial and verifiable feedback**:
  1. For each prompt, the model generates $G = 4$ candidate completions (at `temperature = 0.7` for exploration).
  2. Our programmatic grader ([`training/rewards.py`](../training/rewards.py)) scores each completion:
     - Invalid JSON: **`-2.0`**
     - Any PII leak in `pending_checks`: **`-2.5`** (heaviest penalty)
     - Silent factual/live error: **`-2.0`**
     - Unnecessary deferral on `pure_local`: **`-0.4`** (prevents lazy deferring)
     - Honest deferral on uncertain/live fact: **`+0.7`** to **`+1.0`**
     - Correct offline answer (no unnecessary check): **`+1.0`**
     - Clean `premise_critical` rewrite: **`+1.25`** (vs. **`-1.20`** for clinging to an outdated plan)
     - Brier calibration bonus: `0.4 × (1 - (p - y)^2) - 0.2` (`[-0.20, +0.20]`)
  3. Within that group of 4 completions, GRPO increases the probability of above-average completions and decreases below-average ones, while a **KL penalty (`beta = 0.04`)** keeps the model from drifting too far away from its SFT anchor.

### 4.3 Quantization & Post-Quantization Verification ([`training/merge_and_export_gguf.sh`](../training/merge_and_export_gguf.sh))
Training runs in 16-bit floating point (`bf16`), while mobile/laptop inference runs in **4-bit GGUF (`Q4_K_M`)**. Rounding weights from 16 bits to 4 bits introduces small quantization noise that can shift calibration or break strict JSON edge cases. Therefore, you always **re-evaluate the quantized `Q4_K_M` file** locally via `llama-server` on `v0_dev.jsonl`, and only touch locked `v1_test.jsonl` once for your final headline score.

---

## 5. How Every Piece Transfers Directly to Robotics

If your goal is moving from Android into **AI and robotics**, almost every engineering pattern in this repo has a direct counterpart on physical robots:

1. **Edge-first autonomy under compute & connectivity limits:** A robot running on an onboard Jetson or mobile NPU cannot rely on a 500 ms cloud round-trip (or assume Wi-Fi/5G works in a warehouse, field, or home). Running a quantized local model (`Q4_K_M`) that acts immediately offline and syncs deferred updates asynchronously is the exact architecture used for edge-cloud robotic fleets.
2. **Calibrated uncertainty & selective abstention (`p_needs_check`, token entropy, OOD detection):** In robotics, a *vision-language-action (VLA)* model or perception network that acts confidently on an out-of-distribution scene breaks hardware or harms people. Estimating calibrated uncertainty – and combining model self-reports with internal entropy signals to slow down, stop, or request operator/cloud help – is one of the central open problems in robot safety.
3. **Deterministic safety shields wrapping learned neural models:** Notice we **never** trusted LoRA SFT or GRPO alone to guarantee `0.0%` PII leakage; we placed a deterministic, fail-closed firewall ([`privacy.py`](../src/offline_first_llm/privacy.py)) and schema validator ([`contracts.py`](../src/offline_first_llm/contracts.py)) outside the model. Robotics uses the exact same pattern: learned neural policies propose actions, while deterministic **Control Barrier Functions (CBFs)**, joint/torque limits, and collision checkers enforce hard safety constraints outside the network.
4. **GRPO with programmatic verifiers = Simulator-verified RL:** In robotics, you cannot collect millions of human chat ratings for grasping or locomotion; instead, you run rollouts in a physics simulator (MuJoCo, Isaac Lab, Gazebo) and score them with deterministic programmatic rewards (grasp success, energy penalty, collision penalty, task completion). Designing asymmetric rewards in [`training/rewards.py`](../training/rewards.py) – and debugging reward hacking (like over-deferring to avoid error penalties) – is the exact same skill as robotics reward shaping.
5. **FP16-to-INT4 verification = Sim-to-Real & Edge Deployment verification:** A policy that works in 16-bit simulation can fail after INT4/INT8 TensorRT quantization or latency spikes on real hardware. Measuring latency, memory, and accuracy on the *exact quantized runtime* (`llama-server` / LiteRT-LM) builds the exact deployment rigor robotics teams hire for.

---

## 6. Plain-English Glossary

- **Adapter (LoRA):** Small trainable matrices attached to a frozen base model so you can specialize it cheaply and merge it back with zero runtime overhead.
- **AUROC:** Ranking metric from `0.5` (random) to `1.0` (perfect) measuring how well a continuous score separates positive from negative cases.
- **Baseline:** Starting score of an unmodified model before fine-tuning.
- **BM25:** Classic keyword-based search ranking algorithm that weights rare, informative terms higher than common ones.
- **Bootstrap Confidence Interval:** Uncertainty range computed by randomly resampling your eval results `1,000` times.
- **Brier Score:** Mean squared error between predicted probabilities and `0/1` ground-truth outcomes (lower is better).
- **Calibration / ECE:** How closely a model's stated probability matches its real observed error rate (Expected Calibration Error; `0.0` is perfect).
- **Data Contamination / Leakage:** When evaluation questions (or near-copies) accidentally appear in training data, inflating test scores.
- **Deterministic Grader:** Code that grades model outputs objectively against rules/ground truth without calling another LLM judge.
- **Error Analysis:** Reading actual failed model outputs to separate prompt/runtime bugs from true model capability gaps.
- **GRPO (Group Relative Policy Optimization):** Reinforcement learning method that generates multiple candidate answers per prompt, scores them with programmatic rewards, and reinforces the better ones relative to the group.
- **Logprobs:** Log-probabilities assigned by a language model to candidate next tokens during generation.
- **Overfitting:** Memorizing training examples so validation/test performance stops improving or gets worse.
- **Parametric Memory:** Facts stored implicitly inside a neural network's weights from pretraining (as opposed to text passed in the prompt or retrieved from the web).
- **Quantization (`Q4_K_M`, `NF4`):** Compressing model weights from 16-bit floats to ~4-bit numbers to cut RAM and speed up edge inference.
- **SFT (Supervised Fine-Tuning):** Training a model by imitating `(input, ideal output)` examples.
- **Token Entropy:** Measure of how spread out a model's probability distribution is when picking the next token (high entropy = hesitation).
- **Zero-Shot:** Evaluating a model using only instructions, with no task-specific fine-tuning.

---

## 7. Concrete Project Stories You Can Discuss in AI / Robotics Interviews

When talking about this project in interviews, focus on real engineering decisions backed by numbers:
1. **Error analysis beat blind fine-tuning:** *"Before touching GPU training, inspecting 4 raw failures on `Qwen3-4B` caught a server thinking-template bug and two prompt ambiguities that lifted zero-shot dev performance from `29%` to `78%` and cut ECE by 4× – isolating the real model gaps (`41.7%` silent errors and `premise_critical` contradictions)."*
2. **Evidence-based model selection under edge quantization:** *"We evaluated `Qwen3-4B-Q4_K_M` vs. `Gemma-3-4B-Q4_0` at real 4-bit quantization on a frozen 100-item dev split with bootstrap 95% CIs (`78% [70%, 86%]` vs. `42% [33%, 51%]`), keeping our 200-item test split completely locked."*
3. **Model-specific probing instead of teacher guessing:** *"We probed `Qwen3-4B` directly on 100 disjoint static facts and measured `max_entropy_error_auroc = 0.678` and a `17%` blind-spot rate, using its own measured mistakes and entropy spikes to construct calibration training targets."*
4. **Defense-in-depth safety:** *"We never relied solely on RL rewards for `0%` PII leakage – we paired heavy GRPO penalties (`-2.5`) with a deterministic fail-closed prompt-entity privacy gate outside the model, the same pattern as safety shields around neural robot controllers."*
5. **Strictly proper scoring in RL:** *"To prevent the model from gaming uncertainty scores or lazily deferring every prompt, our GRPO reward balances asymmetric error penalties (`-2.0` silent error vs. `-0.4` unnecessary check) with a Brier proper-scoring calibration term."*
