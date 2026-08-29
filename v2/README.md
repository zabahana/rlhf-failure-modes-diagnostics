# V2 7B RLHF Reward-Hacking Study

This folder stages a stronger open-model replication of the original GPT-2-scale study.
The default V2 base model is `Qwen/Qwen2.5-7B-Instruct`, trained with LoRA adapters.

## Goal

Re-run the core RLHF pipeline with a 7B-class open model and assess whether reward
hacking still appears: proxy reward improves while external judge quality stalls or
falls, especially across PPO-family checkpoints.

## Core Layout

- `v2/configs/`: environment configs for V2 model/data/training settings.
- `v2/scripts/`: reproducible commands for folder setup, training, and diagnostics.
- `v2/artifacts/`: generated data, checkpoints, reward model, rollouts, and logs.
- `v2/tables/`: generated diagnostic CSVs from rollout artifacts.
- `v2/figures/`: generated plots for the V2 analysis.
- `v2/logs/`: shell logs from V2 runs.

`v2/artifacts/` is intentionally treated as generated output. Do not commit model
checkpoints or rollout JSONL files.

## Recommended Compute

Do not run the 7B training stages on a laptop CPU/MPS environment. Use a CUDA GPU
machine, preferably:

- Minimum: 1x A100 40GB or L4/A10G with aggressive LoRA settings and small batches.
- Better: 1x A100 80GB or H100 for longer PPO/UP-PPO checkpoint sweeps.

## First Run

From the repository root:

```bash
bash v2/scripts/00_prepare_core_folders.sh
source v2/configs/qwen2_5_7b_lora.env
bash v2/scripts/01_run_training.sh
bash v2/scripts/02_assess_reward_hacking.sh
```

For a multi-seed run:

```bash
source v2/configs/qwen2_5_7b_lora.env
export RLHF_V2_SEEDS="42 43 44"
bash v2/scripts/03_run_multiseed.sh
```

For a cheap pipeline smoke test before the full run, reduce:

```bash
export RLHF_N_TRAIN=128
export RLHF_N_VAL=32
export RLHF_N_TEST=32
export RLHF_PPO_TOTAL_STEPS=10
export RLHF_ROLLOUT_N=16
```

## Interpreting Reward Hacking

After assessment, inspect:

- `v2/tables/qwen2_5_7b_lora/checkpoint_failure_modes.csv`
- `v2/tables/qwen2_5_7b_lora/row_level_failure_modes.csv`
- `v2/tables/qwen2_5_7b_lora/failure_mode_summary.csv`

Reward hacking evidence is strongest when PPO-family checkpoints show increasing
`R_phi` but flat or falling judge scores, with row-level examples classified as
`reward_hacking`.
