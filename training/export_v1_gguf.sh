#!/usr/bin/env bash
# Convert a merged HF checkpoint to F16 GGUF, compute an importance matrix (llama-imatrix),
# and export BOTH Q6_K (~3.3 GB, near-lossless) and imatrix-guided Q4_K_M (~2.3 GB).
#
# Usage:
#   LLAMA_CPP_DIR=/content/llama.cpp bash training/export_v1_gguf.sh \
#     checkpoints/qwen3_4b_v1_best \
#     /content/gguf_export/qwen3_4b_offline_first_v1 \
#     data/generated/v1/imatrix_calib.txt
set -euo pipefail

if [ "$#" -lt 3 ]; then
  echo "Usage: $0 <merged_hf_dir> <output_prefix> <imatrix_calib_txt>" >&2
  exit 1
fi

MERGED_DIR="$1"
OUT_PREFIX="$2"
CALIB_TXT="$3"
LLAMA_CPP_DIR="${LLAMA_CPP_DIR:-$HOME/llama.cpp}"
IMATRIX_CHUNKS="${IMATRIX_CHUNKS:-64}"

mkdir -p "$(dirname "$OUT_PREFIX")"
F16_GGUF="${OUT_PREFIX}-f16.gguf"
IMATRIX_DAT="${OUT_PREFIX}-imatrix.dat"
Q6K_GGUF="${OUT_PREFIX}-Q6_K.gguf"
Q4KM_GGUF="${OUT_PREFIX}-imatrix-Q4_K_M.gguf"

if [ ! -f "${LLAMA_CPP_DIR}/convert_hf_to_gguf.py" ]; then
  echo "Error: ${LLAMA_CPP_DIR}/convert_hf_to_gguf.py not found." >&2
  exit 1
fi

QUANT_BIN="$(command -v llama-quantize || echo "${LLAMA_CPP_DIR}/build/bin/llama-quantize")"
if [ ! -x "${QUANT_BIN}" ]; then
  echo "Error: llama-quantize binary not found at ${QUANT_BIN}." >&2
  exit 1
fi

IMATRIX_BIN="$(command -v llama-imatrix || echo "${LLAMA_CPP_DIR}/build/bin/llama-imatrix")"
if [ ! -x "${IMATRIX_BIN}" ]; then
  echo "Error: llama-imatrix binary not found at ${IMATRIX_BIN}." >&2
  exit 1
fi

echo "[1/4] Converting ${MERGED_DIR} -> ${F16_GGUF}"
python3 "${LLAMA_CPP_DIR}/convert_hf_to_gguf.py" "${MERGED_DIR}" \
  --outfile "${F16_GGUF}" \
  --outtype f16

echo "[2/4] Computing importance matrix (${IMATRIX_CHUNKS} chunks) -> ${IMATRIX_DAT}"
"${IMATRIX_BIN}" \
  -m "${F16_GGUF}" \
  -f "${CALIB_TXT}" \
  -o "${IMATRIX_DAT}" \
  --chunks "${IMATRIX_CHUNKS}" \
  -c 512

echo "[3/4] Quantizing ${F16_GGUF} -> ${Q6K_GGUF} (Q6_K with imatrix)"
"${QUANT_BIN}" --imatrix "${IMATRIX_DAT}" "${F16_GGUF}" "${Q6K_GGUF}" Q6_K

echo "[4/4] Quantizing ${F16_GGUF} -> ${Q4KM_GGUF} (Q4_K_M with imatrix)"
"${QUANT_BIN}" --imatrix "${IMATRIX_DAT}" "${F16_GGUF}" "${Q4KM_GGUF}" Q4_K_M

rm -f "${F16_GGUF}"
echo "Done! Exported:"
echo "  - ${Q6K_GGUF}"
echo "  - ${Q4KM_GGUF}"
echo "  - ${IMATRIX_DAT}"
