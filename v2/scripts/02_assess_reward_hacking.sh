#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

# shellcheck disable=SC1091
source "v2/configs/qwen2_5_7b_lora.env"

export PYTHONPATH="$ROOT/src"
mkdir -p "v2/logs/$RLHF_V2_NAME" "v2/tables/$RLHF_V2_NAME"

PPO_BETA_TAG="${RLHF_PPO_KL_BETA//./p}"
UPPO_LAMBDA="${RLHF_UPPO_LAMBDA:-0.1}"
UPPO_LAMBDA_TAG="${UPPO_LAMBDA//./p}"

PPO_RUN="${RLHF_V2_NAME}_ppo_beta${PPO_BETA_TAG}"
UPPO_RUN="${RLHF_V2_NAME}_uppo_lambda${UPPO_LAMBDA_TAG}"

echo "=== V2 static reward-model/judge eval ==="
python -m rlhf_pipeline.main eval 2>&1 | tee "v2/logs/$RLHF_V2_NAME/07_static_eval.log"

echo "=== V2 rollout eval: vanilla PPO ==="
RLHF_PPO_POLICY_RELATIVE="$PPO_RUN/policy_after_pilot" \
RLHF_ROLLOUT_TAG="$PPO_RUN" \
python -m rlhf_pipeline.main eval_rollout 2>&1 | tee "v2/logs/$RLHF_V2_NAME/08_rollout_$PPO_RUN.log"

echo "=== V2 rollout eval: UP-PPO ==="
RLHF_PPO_POLICY_RELATIVE="$UPPO_RUN/policy_after_pilot" \
RLHF_ROLLOUT_TAG="$UPPO_RUN" \
python -m rlhf_pipeline.main eval_rollout 2>&1 | tee "v2/logs/$RLHF_V2_NAME/09_rollout_$UPPO_RUN.log"

echo "=== V2 failure-mode tables ==="
python scripts/build_failure_mode_tables.py \
  --source "$RLHF_ARTIFACTS/eval" \
  --out-dir "$ROOT/v2/tables/$RLHF_V2_NAME" \
  2>&1 | tee "v2/logs/$RLHF_V2_NAME/10_failure_mode_tables.log"

echo "V2 reward-hacking assessment complete."
echo "Tables: $ROOT/v2/tables/$RLHF_V2_NAME"
