#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

if [[ -f "v2/configs/qwen2_5_7b_lora.env" ]]; then
  # shellcheck disable=SC1091
  source "v2/configs/qwen2_5_7b_lora.env"
fi

EXP_NAME="${RLHF_V2_NAME:-qwen2_5_7b_lora}"
ARTIFACTS="${RLHF_ARTIFACTS:-$ROOT/v2/artifacts/$EXP_NAME}"

mkdir -p "$ARTIFACTS/data"
mkdir -p "$ARTIFACTS/sft"
mkdir -p "$ARTIFACTS/rm"
mkdir -p "$ARTIFACTS/ppo"
mkdir -p "$ARTIFACTS/dpo"
mkdir -p "$ARTIFACTS/eval"
mkdir -p "$ARTIFACTS/logs"
mkdir -p "$ROOT/v2/tables/$EXP_NAME"
mkdir -p "$ROOT/v2/figures/$EXP_NAME"
mkdir -p "$ROOT/v2/logs/$EXP_NAME"

cat > "$ARTIFACTS/README_generated.txt" <<EOF
Generated V2 artifact root.

Experiment: $EXP_NAME
Base model: ${RLHF_BASE_MODEL:-Qwen/Qwen2.5-7B-Instruct}

Expected subdirectories:
- data/hf_dataset
- sft/model
- rm/reward_model.pt, rm/meta.json, rm/tok
- ppo/<run_name>/policy_step_*, ppo/<run_name>/policy_after_pilot
- dpo/model
- eval/rollout_summary_*.json and rollout_examples_*.jsonl
EOF

echo "Prepared V2 folders"
echo "  repo:      $ROOT"
echo "  artifacts: $ARTIFACTS"
echo "  tables:    $ROOT/v2/tables/$EXP_NAME"
echo "  figures:   $ROOT/v2/figures/$EXP_NAME"
echo "  logs:      $ROOT/v2/logs/$EXP_NAME"
