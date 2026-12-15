#!/usr/bin/env bash
# Convert a merged Hugging Face checkpoint directory into F16 GGUF and quantize to Q4_K_M.
#
# Usage:
#   bash training/merge_and_export_gguf.sh \
#     checkpoints/qwen3_4b_sft_merged \
#     outputs/qwen3_4b_offline_first_sft \
#     Q4_K_M
set -euo pipefail

if [ "$#" -lt 2 ]; then
  echo "Usage: $0 <merged_hf_dir> <output_prefix> [quant_type=Q4_K_M]" >&2
  exit 1
fi

MERGED_DIR="$1"
OUT_PREFIX="$2"
QUANT_TYPE="${3:-Q4_K_M}"
LLAMA_CPP_DIR="${LLAMA_CPP_DIR:-$HOME/llama.cpp}"

mkdir -p "$(dirname "$OUT_PREFIX")"
F16_GGUF="${OUT_PREFIX}-f16.gguf"
QUANT_GGUF="${OUT_PREFIX}-${QUANT_TYPE}.gguf"

if [ ! -f "${LLAMA_CPP_DIR}/convert_hf_to_gguf.py" ]; then
  echo "Error: ${LLAMA_CPP_DIR}/convert_hf_to_gguf.py not found." >&2
  echo "Clone llama.cpp or set LLAMA_CPP_DIR=/path/to/llama.cpp first." >&2
  exit 1
fi

echo "[1/2] Converting ${MERGED_DIR} -> ${F16_GGUF}"
python3 "${LLAMA_CPP_DIR}/convert_hf_to_gguf.py" "${MERGED_DIR}" \
  --outfile "${F16_GGUF}" \
  --outtype f16

QUANT_BIN="$(command -v llama-quantize || echo "${LLAMA_CPP_DIR}/build/bin/llama-quantize")"
if [ ! -x "${QUANT_BIN}" ]; then
  echo "Error: llama-quantize binary not found on PATH or at ${QUANT_BIN}." >&2
  exit 1
fi

echo "[2/2] Quantizing ${F16_GGUF} -> ${QUANT_GGUF} (${QUANT_TYPE})"
"${QUANT_BIN}" "${F16_GGUF}" "${QUANT_GGUF}" "${QUANT_TYPE}"

echo "Done! Quantized model saved to: ${QUANT_GGUF}"
echo "Test locally with:"
echo "  llama-server -m ${QUANT_GGUF} --port 8080 --ctx-size 4096"
