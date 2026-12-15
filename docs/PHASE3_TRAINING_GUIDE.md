# Phase 3 Training Guide: LoRA SFT, GRPO Calibration RL, and GGUF Export

## Plain-English Summary

Phase 3 teaches `Qwen3-4B` the offline-first behaviors using the `4,500` training and `500` validation examples you built and audited in Phase 2. Training happens in two stages: first, **LoRA supervised fine-tuning (SFT)** freezes the 4 billion base weights and trains tiny adapter weights (less than `1%` of the model) so the model learns the exact JSON contract, when to wait for internet, how to keep private details out of search queries, and how to rewrite broken plans. Second, **GRPO reinforcement learning** lets the fine-tuned model generate multiple candidate answers per prompt and scores every answer automatically with our deterministic grader ([`training/rewards.py`](../training/rewards.py)), strongly penalizing silent errors and PII leaks while rewarding honest calibration. Finally, you merge the adapter, compress the model to 4-bit GGUF (`Q4_K_M`), and re-run [`v0_dev.jsonl`](../evals/datasets/v0_dev.jsonl) on your MacBook Pro to verify the real on-device improvement.

---

## Which Hardware to Use for Each Step

| Step | Best Hardware | Typical Time | Notes |
|---|---|---:|---|
| **Stage 3a – LoRA SFT** | **Google Colab A100** (or **MacBook Pro via `mlx-lm`** for `$0`) | ~15–25 min on A100 / ~30–45 min on Mac | Use Colab A100 if you plan to run Stage 3b GRPO and GGUF export in the same session. |
| **Stage 3b – GRPO Calibration RL** | **Google Colab A100 (40GB or 80GB)** | ~45–90 min for 300 steps | Best use of Colab credits: GRPO generates 4 completions per prompt in parallel and needs fast CUDA throughput. |
| **Stage 3c – Merge, Quantize (`Q4_K_M`), and Eval** | **Colab (export)** → **MacBook Pro (`llama-server` eval)** | ~5 min export + ~3 min eval | Always re-run `v0_dev.jsonl` on the 4-bit GGUF checkpoint to verify quantization did not hurt calibration or JSON validity. |

---

## Path A: Google Colab A100 / L4 (Recommended for SFT + GRPO + GGUF)

You can open the pre-built notebook [`training/offline_first_llm_phase3_colab.ipynb`](../training/offline_first_llm_phase3_colab.ipynb) directly in Google Colab (with automatic A100/L4 GPU detection and Google Drive backups), or copy-paste the cells below into a new notebook. Select **Runtime -> Change runtime type -> A100 GPU** (or **L4 GPU** with `--qlora-4bit`), and run the cells in order.

### Cell 1 – Mount Drive, clone private repo safely, and install GPU dependencies

```python
import getpass, os, subprocess
from google.colab import drive

drive.mount("/content/drive")

gh_token = getpass.getpass("GitHub fine-grained token (read-only access to offline-first-llm): ").strip()
clone_url = f"https://x-access-token:{gh_token}@github.com/adrianczuczka/offline-first-llm.git"
proc = subprocess.run(["git", "clone", clone_url, "/content/offline-first-llm"], capture_output=True, text=True, check=False)
stderr_safe = (proc.stderr or "").replace(gh_token, "[REDACTED]")
del gh_token, clone_url
if proc.returncode != 0:
    raise RuntimeError(f"git clone failed (exit {proc.returncode}):\n{stderr_safe}")
subprocess.run(["git", "-C", "/content/offline-first-llm", "remote", "set-url", "origin", "https://github.com/adrianczuczka/offline-first-llm.git"], check=True)
%cd /content/offline-first-llm
!pip install -q -r training/requirements-gpu.txt
```

### Cell 2 – Upload your Mac's `qwen3_4b_probe_traces.jsonl`, then build & audit the 5,000-row dataset

```python
import os, shutil
from google.colab import files

os.makedirs("data/generated", exist_ok=True)
uploaded = files.upload()  # Select data/generated/qwen3_4b_probe_traces.jsonl from your Mac
for fname in uploaded:
    shutil.move(fname, "data/generated/qwen3_4b_probe_traces.jsonl")
```

```bash
!PYTHONPATH=src:. python3 -m data.build_sft_dataset \
  --probe-traces data/generated/qwen3_4b_probe_traces.jsonl \
  --target-size 5000 \
  --output-dir data/generated/sft_poc_v1

!PYTHONPATH=src:. python3 -m data.validate_sft_dataset \
  --train data/generated/sft_poc_v1/train.jsonl \
  --val data/generated/sft_poc_v1/val.jsonl

!PYTHONPATH=src:. python3 -m training.prep_training_data \
  --train data/generated/sft_poc_v1/train.jsonl \
  --val data/generated/sft_poc_v1/val.jsonl \
  --grpo-out data/generated/grpo_prompts_poc_v1.jsonl \
  --grpo-max 1500
```

### Cell 3 – Stage 3a: LoRA SFT on `Qwen/Qwen3-4B` (~15–25 min on A100) + instant 1-min dev eval

```bash
!PYTHONPATH=src:. python3 -m training.train_sft_trl \
  --model Qwen/Qwen3-4B \
  --train data/generated/sft_poc_v1/train.jsonl \
  --val data/generated/sft_poc_v1/val.jsonl \
  --output-dir checkpoints/qwen3_4b_sft_lora \
  --merge-output checkpoints/qwen3_4b_sft_merged \
  --epochs 2 \
  --batch-size 4 \
  --grad-accumulation 4
```

*(If running on a 24GB **Colab L4** instead of an A100, add `--qlora-4bit --batch-size 2 --grad-accumulation 8`.)*

Evaluate the SFT checkpoint right inside Colab (~1 min on A100) before starting GRPO:

```bash
!PYTHONPATH=src:. python3 -m training.eval_hf_local \
  --model checkpoints/qwen3_4b_sft_merged \
  --dataset evals/datasets/v0_dev.jsonl \
  --output /content/drive/MyDrive/offline-first-llm/qwen3_4b_sft_bf16_dev.json
```

### Cell 4 – Stage 3b: GRPO Calibration RL (~45–90 min on A100) + instant 1-min dev eval

```bash
!PYTHONPATH=src:. python3 -m training.train_grpo_trl \
  --model checkpoints/qwen3_4b_sft_merged \
  --prompts data/generated/grpo_prompts_poc_v1.jsonl \
  --output-dir checkpoints/qwen3_4b_grpo_lora \
  --merge-output checkpoints/qwen3_4b_grpo_merged \
  --max-steps 300 \
  --num-generations 4
```

```bash
!PYTHONPATH=src:. python3 -m training.eval_hf_local \
  --model checkpoints/qwen3_4b_grpo_merged \
  --dataset evals/datasets/v0_dev.jsonl \
  --output /content/drive/MyDrive/offline-first-llm/qwen3_4b_grpo_bf16_dev.json
```

### Cell 5 – Stage 3c: Export 4-bit GGUF (`Q4_K_M`) and save to Google Drive

```bash
!git clone --depth 1 https://github.com/ggml-org/llama.cpp.git /content/llama.cpp
!cmake -S /content/llama.cpp -B /content/llama.cpp/build -DLLAMA_CURL=OFF
!cmake --build /content/llama.cpp/build -j --target llama-quantize
!pip install -q -r /content/llama.cpp/requirements/requirements-convert_hf_to_gguf.txt

!LLAMA_CPP_DIR=/content/llama.cpp bash training/merge_and_export_gguf.sh \
  checkpoints/qwen3_4b_grpo_merged \
  /content/drive/MyDrive/offline-first-llm/qwen3_4b_offline_first_grpo \
  Q4_K_M
```

*(You can also export `checkpoints/qwen3_4b_sft_merged` first so you can compare **Base → SFT-only → SFT+GRPO** cleanly at 4-bit quantization on your MacBook Pro!)*

---

## Path B: Free Local LoRA SFT on Apple Silicon MacBook Pro (`mlx-lm`)

If you want to test Stage 3a LoRA SFT locally for `$0` before spending Colab credits:

```bash
pip install -r training/requirements-mlx.txt

PYTHONPATH=src:. python3 -m training.train_sft_mlx \
  --model mlx-community/Qwen3-4B-4bit \
  --train data/generated/sft_poc_v1/train.jsonl \
  --val data/generated/sft_poc_v1/val.jsonl \
  --output-dir checkpoints/qwen3_4b_sft_mlx \
  --iters 800
```

Evaluate the local MLX adapter directly with `evals/runner.py`:

```bash
# Terminal 1
python3 -m mlx_lm server \
  --model mlx-community/Qwen3-4B-4bit \
  --adapter-path checkpoints/qwen3_4b_sft_mlx/adapters \
  --port 8080

# Terminal 2
PYTHONPATH=src:. python3 -m evals.runner \
  --backend openai \
  --base-url http://127.0.0.1:8080/v1 \
  --model qwen3-4b-sft-mlx \
  --dataset evals/datasets/v0_dev.jsonl \
  --disable-thinking \
  --output results/qwen3_4b_sft_mlx_dev.json
```

---

## Post-Quantization Verification (Required Gate)

Download the exported `Q4_K_M` GGUF file onto your MacBook Pro and compare it directly against your Phase 1 baseline (`78.0%` overall, `41.7%` silent error rate, `70.0%` reconciliation, `0.1306` ECE):

```bash
# Terminal 1
llama-server -m qwen3_4b_offline_first_grpo-Q4_K_M.gguf --port 8080 --ctx-size 4096 --reasoning-budget 0

# Terminal 2 – check v0_dev first
PYTHONPATH=src:. python3 -m evals.runner \
  --backend openai \
  --base-url http://127.0.0.1:8080/v1 \
  --model qwen3-4b-grpo-q4km \
  --dataset evals/datasets/v0_dev.jsonl \
  --disable-thinking \
  --output results/qwen3_4b_grpo_dev.json
```

Only once your fine-tuned 4-bit checkpoint passes the PoC gates on `v0_dev.jsonl`, run the locked 200-item held-out test set **once** for your official benchmark score:

```bash
PYTHONPATH=src:. python3 -m evals.runner \
  --backend openai \
  --base-url http://127.0.0.1:8080/v1 \
  --model qwen3-4b-grpo-q4km \
  --dataset evals/datasets/v1_test.jsonl \
  --disable-thinking \
  --output results/qwen3_4b_grpo_v1_test.json
```
