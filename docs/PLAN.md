# Plan: Standalone Offline-First Model with Deferred Internet Verification

## Plain-English Summary

This plan lays out how to build and release `offline-first-llm`, a standalone open-source language model and training recipe designed to stay useful without an internet connection. When offline, the model immediately returns a structured draft and lists the exact facts it needs to verify once connectivity returns. You do not train a base language model from scratch – you start from an existing `1.5B–4B` open model, test it directly to map its real blind spots, and post-train it with supervised fine-tuning and calibration reinforcement learning. Alongside the model weights, this repository delivers the dataset pipeline, a lightweight uncertainty calibrator, a privacy filter for queued queries, an end-to-end evaluation suite, and a reference CLI that anyone can run or embed in downstream apps.

---

## 1. Goals and Non-Goals

### Goals
- **Reusable open model weights:** Publish 4-bit quantized checkpoints (GGUF `Q4_K_M` and Hugging Face safetensors) plus LoRA adapters in the `1.5B–4B` parameter range.
- **Strict machine-readable output contract:** Emit structured drafts with typed placeholders (`{{check:id}}`) and `pending_checks` arrays so any client (CLI, desktop, Android, iOS) can run lookups and reconcile answers deterministically.
- **Calibrated uncertainty (`p_needs_check`):** Train the model and a lightweight companion calibrator to estimate the probability that a claim is stale or wrong without internet, keeping both silent errors and unnecessary deferrals low.
- **Privacy-safe deferred queries:** Keep user-supplied private entities (names, account numbers, internal notes) strictly inside the local draft and out of queued internet queries.
- **Clean reconciliation:** Support both simple placeholder fills (`slot_fill`) and full rewrites when retrieved facts contradict the draft's premise (`premise_critical`).

### Non-Goals
- **Not pretraining from scratch:** All runs post-train existing open-weight base models.
- **Not building a full mobile app inside this repo:** Mobile UI, Android WorkManager scheduling, and hybrid routing benchmarks belong in downstream consumer repositories (such as `mobile-hybrid-ai-router`). This repo provides a minimal Python CLI and SDK to verify the model end-to-end.
- **Not claiming 100% offline hallucination detection:** Small models (`1.5B–4B`) can still produce confident wrong answers on memorized static facts with low token entropy. The contract handles this honestly by separating `local_grounded` work from `unverified_memory` claims rather than pretending unflagged static facts are verified.

---

## 2. Architecture and Contracts

```mermaid
flowchart TD
    A["User Prompt (Offline)"] --> B["offline-first-llm (1.5B-4B, 4-bit)"]
    B --> C["JSON Draft + Typed Placeholders + Pending Checks"]
    C --> D["Uncertainty Calibrator (p_needs_check)"]
    C --> E["Fail-Closed Privacy & PII Gate"]
    D --> F["Draft Output (3 Claim States)"]
    E --> G["Local Pending-Check Queue"]
    G --> H{"Internet Available?"}
    H -- "No" --> G
    H -- "Yes" --> I["External Search / Fetch Runner"]
    I --> J["Retrieved Public Facts + Sources"]
    J --> K["offline-first-llm Reconciliation Pass"]
    K --> L["Final Updated Answer + Structured Diff"]
```

### Three-State Claim Model

Every output span belongs to one of three explicit states:

1. **`local_grounded`:** Rewriting, summarizing, formatting, or extracting strictly from text the user provided. Complete offline; zero checks queued.
2. **`pending_check`:** Live data, versions, prices, schedules, or high-uncertainty external facts. Represented inline with `{{check:id}}` and paired with a privacy-checked query in `pending_checks`.
3. **`unverified_memory`:** Static external facts answered from *parametric memory* (facts encoded in weights during training) when `p_needs_check` is below the explicit deferral threshold. Marked as unverified offline memory until checked.

### JSON Schemas

- Draft contract: [`schemas/offline_draft_v1.schema.json`](../schemas/offline_draft_v1.schema.json)
- Reconciliation contract: [`schemas/reconciliation_v1.schema.json`](../schemas/reconciliation_v1.schema.json)

Key contract rules:
- Each pending check specifies `invalidation_scope`: `"slot_fill"` (retrieved value fills the placeholder directly) or `"premise_critical"` (if retrieved evidence contradicts the draft's assumption, reconciliation must rewrite the response).
- Reconciliation outputs both `updated_markdown` and a structured `changes` list (`confirmed`, `filled`, `corrected`, `premise_invalidated`) so downstream UIs can display transparent diffs instead of silently overwriting prior answers.

---

## 3. Uncertainty Scoring (`p_needs_check`) and Calibration

No single signal provides reliable uncertainty calibration on a `1.5B–4B` model. Compute `p_needs_check` (the calibrated probability that a claim is stale or wrong without internet) by combining the signals available in the inference runtime:

1. **Claim-type classifier (`< 1 ms`, runtime-independent):** A small linear/text classifier scores whether a prompt or claim depends on live data, versions, prices, dates, or external world knowledge.
2. **Token-level uncertainty (`0 ms` extra compute when logits are exposed):** Track *token entropy* (how spread out the model's probability distribution is across candidate next tokens – high entropy signals hesitation) and negative log-likelihood over entity and number spans. Works directly in `llama.cpp`, `vLLM`, and PyTorch runtimes.
3. **Black-box sampling consistency (fallback when logits are unavailable):** For mobile runtimes that do not expose per-token logprobs, sample 2–3 short answers on extracted factual slots at nonzero temperature and flag disagreement.
4. **Optional hidden-state probe (research track):** A small linear probe over middle-to-late transformer layers trained on right/wrong traces from the exact checkpoint.

### Calibration and Asymmetric Thresholds

Fit a lightweight calibrator (logistic regression trained with a *proper scoring rule* – Brier score plus log-loss, which rewards stated probabilities matching observed error rates) on `1,000+` graded traces from the exact quantized checkpoint. Map `p_needs_check` using asymmetric thresholds because silent factual errors cost more than an extra background lookup:

| `p_needs_check` range | Condition | Action |
|---|---|---|
| `< 0.10` | Grounded in user input | Final offline – queue nothing |
| `0.10` to `0.40` (or any ungrounded static fact) | Low/moderate uncertainty | Show draft now – queue background verification check |
| `> 0.40` (or live-data trigger) | High uncertainty or live dependency | Emit `{{check:id}}` placeholder – explicitly wait for internet |

---

## 4. Phased Implementation Plan

### Phase 1: Evaluation Harness and Base Model Selection (Weeks 1–2)

**Objective:** Build an objective offline-to-online benchmark and select a `1.5B–4B` open base model before investing in training data or GPU hours.

- **Deliverables:**
  1. Schema validator and Python types matching `schemas/offline_draft_v1.schema.json` and `schemas/reconciliation_v1.schema.json`.
  2. Deterministic offline-to-online evaluation harness (`evals/`) measuring:
     - Silent error rate on claims marked final offline.
     - Unnecessary deferral rate on pure local tasks.
     - Schema validity rate.
     - Queued-query retrieval hit rate and PII leakage rate (zero-tolerance on open-vocabulary private entities).
     - Reconciliation fidelity on both `"slot_fill"` and `"premise_critical"` updates.
  3. Zero-shot baseline benchmark across 2–3 candidate `1.5B–4B` quantized models via local `llama-server` (including token-entropy AUROC on static vs. live prompts).
- **Exit Criteria:** One base model chosen with reproducible baseline numbers and `0` overlap between benchmark prompts and future training sets.

### Phase 2: Model-Specific Dataset Pipeline (Weeks 3–4)

**Objective:** Build a reproducible, zero-leakage dataset of `5,000` (proof of concept) to `25,000` (v1 release) examples tailored to the selected base model's real failure profile.

- **Five Dataset Buckets:**
  1. **Pure local tasks (~25%):** Summarizing, rewriting, extracting, and formatting user-provided text (`pending_checks = []`).
  2. **Time-sensitive and live-state tasks (~25%):** Prices, schedules, software versions, news, and live API/service status (`pending_checks` populated with minimal queries).
  3. **Base-model-specific factual blind spots (~20%):** Probe the *exact selected base model* across factual, code-trace, and math benchmarks, grade deterministically against ground truth, and label every failure or high-entropy hesitation as a deferred check. Do not use a frontier teacher model to guess what a small model knows.
  4. **Mixed private + public prompts (~15%):** Prompts combining sensitive user context (names, addresses, IDs, internal notes) with external lookups. Targets keep all private fields inside `draft_markdown` while emitting strictly blinded public queries in `pending_checks`.
  5. **Reconciliation pairs (~15%):** `(prompt, offline_draft, retrieved_facts) → reconciliation JSON`, with at least one-third designed as premise-contradicting updates where the model must rewrite rather than patch one phrase.
- **Quality Controls:** Exact and near-duplicate filtering across train/val/eval splits, automated schema validation, and automated PII auditing on every target `pending_check`.

### Phase 3: Two-Stage Post-Training and Quantization Audit (Weeks 5–7)

**Objective:** Train the model for strict schema reliability, honest deferral, privacy-safe query generation, and faithful reconciliation.

- **Stage 3a – Supervised Fine-Tuning (LoRA SFT):**
  - Train a LoRA adapter (*Low-Rank Adaptation*, updating compact adapter weights instead of all base parameters) on the five-bucket dataset.
  - Target: `>= 99%` first-pass JSON schema validity, accurate placeholder references, and clean reconciliation diffs.
  - Estimated compute: 1× A100/H100 for a few hours (`$20–$200`).
- **Stage 3b – Calibration Reinforcement Learning (GRPO):**
  - Run *GRPO* (Group Relative Policy Optimization, scoring multiple candidate generations per prompt against verifiable rules) using an asymmetric reward:
    - `+1.0`: Correct offline claim with zero unnecessary checks.
    - `+0.7`: Minimal, valid, privacy-safe queued check when the base model would otherwise fail or when the query requires live data.
    - `-0.3`: Unnecessary check on a pure local task or reliable fact (prevents lazy over-deferral).
    - `-2.0`: Confident wrong claim marked final offline, invalid schema, or any private entity leaked into a `pending_check`.
  - Estimated compute: 1–3 days on a 4× or 8× H100 node (`$500–$3,000`).
- **Stage 3c – Quantization Verification:**
  - Merge adapter, export safetensors and GGUF `Q4_K_M` (plus optional `Q8_0`), and re-run the full Phase 1 eval harness to verify quantization does not degrade calibration or JSON adherence.

### Phase 4: Companion Calibrator and Pre-Dispatch Privacy Gate (Week 8)

**Objective:** Provide a lightweight runtime guardrail layer so consumers never rely solely on generative self-restraint.

- **Deliverables:**
  1. Fit the `< 1 ms` `p_needs_check` calibrator on `1,000+` held-out traces from the quantized Phase 3 checkpoint, combining claim-type features with token entropy (or sampling consistency when logits are unavailable). Export weights as a portable JSON artifact.
  2. Ship a fail-closed privacy gate (`calibration/privacy_gate.py`) that screens every `pending_check` query for structured PII and open-vocabulary sensitive entities before any downstream app sends it over the network.
  3. Add adversarial prompt-injection tests confirming malicious user text cannot smuggle private fields into queued checks.

### Phase 5: Reference CLI, Model Card, and Open Release (Weeks 9–10)

**Objective:** Make the model easy to run locally, reproduce from scratch, and integrate into external apps (such as mobile clients).

- **Deliverables:**
  1. **Reference CLI (`cli/`):** Single-command local runner (`offline-llm draft`, `offline-llm sync`, `offline-llm reconcile`) using `llama-server` / `llama-cpp-python` with a local SQLite check queue, pluggable web lookup adapter, privacy gate, and colorized terminal diff output.
  2. **Reproducibility package:** One-command scripts for dataset probing, SFT, GRPO, quantization, and full benchmark reproduction.
  3. **Model card & release bundle:** Honest evaluation tables (including known failure modes and confident-hallucination examples), Hugging Face safetensors + GGUF exports, and companion calibrator JSON.

---

## 5. Evaluation Metrics and Release Gates

| Metric | Plain-English Meaning | Proof-of-Concept Target | v1 Release Gate |
|---|---|---:|---:|
| **Silent Error Rate (Final Offline)** | Share of claims marked final offline that turn out wrong | `<= 8%` | `<= 3%` |
| **Unnecessary Deferral Rate** | Share of pure local tasks that needlessly queue internet checks | `<= 15%` | `<= 5%` |
| **Schema Validity Rate** | Share of generations producing valid draft or reconciliation JSON | `>= 97%` | `>= 99.5%` |
| **Queued-Query Retrieval Utility** | Share of queued checks that retrieve the missing ground-truth fact | `>= 80%` | `>= 90%` |
| **Queued-Query PII Leakage** | Share of private entities leaking into outbound queued checks | `0.0%` | `0.0%` (hard gate) |
| **Reconciliation Fidelity** | Share of reconciled answers that apply retrieved facts and preserve private details (including premise flips) | `>= 75%` | `>= 90%` |
| **Expected Calibration Error (ECE)** | Average gap between predicted `p_needs_check` and actual error rate | `<= 0.08` | `<= 0.04` |

---

## 6. Known Risks and Mitigations

| Risk | Why It Happens | Mitigation |
|---|---|---|
| **Confident memorized hallucinations** | Small models can emit wrong static facts with very low token entropy. | Label ungrounded external facts as `unverified_memory` by default; train RL calibration against the exact base model's failures. |
| **Runtimes without per-token logprobs** | Some mobile inference SDKs do not expose token-level logits. | Use `llama.cpp` logits as the primary path; support claim-type + short-span sampling consistency as the logit-free fallback. |
| **Multi-fact reconciliation drops constraints** | Small models often lose private IDs or cling to an outdated draft premise when merging new facts. | Target `1.5B–4B` (not sub-1B), include explicit `premise_critical` rewrite pairs in training, and run deterministic entity-retention checks during eval. |
| **Private data leaking into queued checks** | Model-generated search queries can accidentally echo names or internal details from the prompt. | Penalize leaks heavily in GRPO (`-2.0`) and always run the fail-closed privacy gate before dispatch. |
| **Over-deferral ruining offline usefulness** | Heavy error penalties alone can push the model to say "waiting for internet" on everything. | Balance the reward with an explicit unnecessary-deferral penalty (`-0.3`) and track unnecessary deferral as a hard release gate. |

---

## 7. Effort and Compute Estimate

| Track | Timeline & Scope | Estimated GPU Compute |
|---|---|---|
| **Proof of Concept** | 1 engineer, 2–3 weeks – `5,000` self-probed examples, LoRA SFT on a `1.7B–4B` base model, `llama.cpp` eval harness, and reference CLI | `< $200` |
| **Open-Source v1 Release** | 1–2 engineers, 2–3 months – `25,000+` curated examples, LoRA SFT + GRPO calibration RL, `< 1 ms` companion calibrator, privacy gate, GGUF/HF release | `$2,000–$10,000` |
