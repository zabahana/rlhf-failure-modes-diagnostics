#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

# shellcheck disable=SC1091
source "v2/configs/qwen2_5_7b_lora.env"

BASE_NAME="${RLHF_V2_NAME}_multiseed"
BASE_ARTIFACTS="${RLHF_V2_MULTI_ARTIFACTS:-$ROOT/v2/artifacts/$BASE_NAME}"
SEEDS="${RLHF_V2_SEEDS:-42 43 44}"

mkdir -p "$BASE_ARTIFACTS" "$ROOT/v2/logs/$BASE_NAME" "$ROOT/v2/tables/$BASE_NAME"

for SEED in $SEEDS; do
  echo "=== V2 multi-seed run: seed=$SEED ==="
  export RLHF_SEED="$SEED"
  export RLHF_V2_ARTIFACTS="$BASE_ARTIFACTS/seed_$SEED"
  export RLHF_ARTIFACTS="$RLHF_V2_ARTIFACTS"
  export RLHF_V2_NAME="$BASE_NAME/seed_$SEED"

  bash v2/scripts/00_prepare_core_folders.sh
  bash v2/scripts/01_run_training.sh
  bash v2/scripts/02_assess_reward_hacking.sh
done

echo "=== V2 aggregate seed summaries ==="
export RLHF_REPLICATE_BASE="$BASE_ARTIFACTS"
export PYTHONPATH="$ROOT/src"
python -m rlhf_pipeline.main aggregate_seeds \
  2>&1 | tee "$ROOT/v2/logs/$BASE_NAME/aggregate_seeds.log"

echo "V2 multi-seed run complete."
echo "Seed artifacts: $BASE_ARTIFACTS/seed_*"
echo "Aggregate summary: $BASE_ARTIFACTS/aggregated_seeds.json"
