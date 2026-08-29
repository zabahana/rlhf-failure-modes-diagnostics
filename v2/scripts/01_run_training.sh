#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

# shellcheck disable=SC1091
source "v2/configs/qwen2_5_7b_lora.env"

mkdir -p "v2/logs/$RLHF_V2_NAME"

if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "WARNING: nvidia-smi not found. V2 7B training is intended for a CUDA GPU instance." >&2
fi

export PYTHONPATH="$ROOT/src"
PPO_BETA_TAG="${RLHF_PPO_KL_BETA//./p}"
UPPO_LAMBDA="${RLHF_UPPO_LAMBDA:-0.1}"
UPPO_LAMBDA_TAG="${UPPO_LAMBDA//./p}"

echo "=== V2 data stage ==="
python -m rlhf_pipeline.main data 2>&1 | tee "v2/logs/$RLHF_V2_NAME/01_data.log"

echo "=== V2 SFT LoRA stage ==="
python -m rlhf_pipeline.main sft 2>&1 | tee "v2/logs/$RLHF_V2_NAME/02_sft.log"

echo "=== V2 reward model stage ==="
python -m rlhf_pipeline.main rm 2>&1 | tee "v2/logs/$RLHF_V2_NAME/03_rm.log"

echo "=== V2 vanilla PPO stage ==="
RLHF_PPO_LAMBDA=0.0 \
RLHF_PPO_OUT_SUBDIR="${RLHF_V2_NAME}_ppo_beta${PPO_BETA_TAG}" \
python -m rlhf_pipeline.main ppo 2>&1 | tee "v2/logs/$RLHF_V2_NAME/04_ppo.log"

echo "=== V2 UP-PPO stage ==="
RLHF_PPO_LAMBDA="$UPPO_LAMBDA" \
RLHF_PPO_OUT_SUBDIR="${RLHF_V2_NAME}_uppo_lambda${UPPO_LAMBDA_TAG}" \
python -m rlhf_pipeline.main ppo 2>&1 | tee "v2/logs/$RLHF_V2_NAME/05_uppo.log"

echo "=== V2 DPO baseline stage ==="
python -m rlhf_pipeline.main dpo 2>&1 | tee "v2/logs/$RLHF_V2_NAME/06_dpo.log"

echo "V2 training complete."
echo "Artifacts: $RLHF_ARTIFACTS"
