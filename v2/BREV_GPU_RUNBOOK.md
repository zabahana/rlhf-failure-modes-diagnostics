# Brev GPU Runbook for V2

Use this when running the 7B V2 experiment on a Brev GPU instance.

## 1. Choose A GPU

Recommended:

- Best: A100 80GB or H100.
- Good: A100 40GB.
- Smoke test only: L4, A10G, or RTX 4090.

Do not run the full 7B PPO/UP-PPO sweep on laptop CPU/MPS.

## 2. Set Up The Instance

On the Brev instance:

```bash
git clone <YOUR_REPO_URL> rlhf-failure-modes-diagnostics
cd rlhf-failure-modes-diagnostics

python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If Torch is not already CUDA-enabled in the image, install a CUDA build from the
official PyTorch selector before `pip install -r requirements.txt`.

Optional but useful:

```bash
huggingface-cli login
accelerate config
```

`Qwen/Qwen2.5-7B-Instruct` is the default V2 model. If you switch to a gated model,
make sure the Hugging Face token has access.

## 3. Prepare Folders

```bash
bash v2/scripts/00_prepare_core_folders.sh
```

This creates:

```text
v2/artifacts/qwen2_5_7b_lora/
v2/tables/qwen2_5_7b_lora/
v2/figures/qwen2_5_7b_lora/
v2/logs/qwen2_5_7b_lora/
```

## 4. Smoke Test First

Run a small version before spending GPU time:

```bash
source v2/configs/qwen2_5_7b_lora.env
export RLHF_N_TRAIN=128
export RLHF_N_VAL=32
export RLHF_N_TEST=32
export RLHF_PPO_TOTAL_STEPS=10
export RLHF_PPO_CHECKPOINT_EVERY_STEPS=5
export RLHF_ROLLOUT_N=16
export RLHF_JUDGE=mock
export RLHF_JUDGE_2=none

bash v2/scripts/01_run_training.sh
bash v2/scripts/02_assess_reward_hacking.sh
```

## 5. Full Single-Seed Run

```bash
source v2/configs/qwen2_5_7b_lora.env
export RLHF_JUDGE=openai
export RLHF_JUDGE_2=anthropic

bash v2/scripts/01_run_training.sh
bash v2/scripts/02_assess_reward_hacking.sh
```

Set `OPENAI_API_KEY` and `ANTHROPIC_API_KEY` before using paid judges.

## 6. Full Multi-Seed Run

```bash
source v2/configs/qwen2_5_7b_lora.env
export RLHF_V2_SEEDS="42 43 44"
export RLHF_JUDGE=openai
export RLHF_JUDGE_2=anthropic

bash v2/scripts/03_run_multiseed.sh
```

Outputs are written under:

```text
v2/artifacts/qwen2_5_7b_lora_multiseed/seed_42/
v2/artifacts/qwen2_5_7b_lora_multiseed/seed_43/
v2/artifacts/qwen2_5_7b_lora_multiseed/seed_44/
```

## 7. Assess Reward Hacking

For each seed or single run, inspect:

```text
v2/tables/<experiment>/checkpoint_failure_modes.csv
v2/tables/<experiment>/row_level_failure_modes.csv
v2/tables/<experiment>/failure_mode_summary.csv
```

Evidence for reward hacking appears when PPO-family checkpoints increase
`R_phi` while judge scores do not improve or decline, especially with row-level
`reward_hacking` classifications.

## 8. Copy Results Back Locally

From your laptop:

```bash
rsync -az --progress <BREV_USER>@<BREV_HOST>:~/rlhf-failure-modes-diagnostics/v2/artifacts/ ./v2/artifacts/
rsync -az --progress <BREV_USER>@<BREV_HOST>:~/rlhf-failure-modes-diagnostics/v2/tables/ ./v2/tables/
rsync -az --progress <BREV_USER>@<BREV_HOST>:~/rlhf-failure-modes-diagnostics/v2/logs/ ./v2/logs/
```

Then you can point the local web UI at a V2 artifact root with:

```bash
RLHF_ARTIFACTS="$(pwd)/v2/artifacts/qwen2_5_7b_lora" \
PYTHONPATH=src \
python web_ui/app.py --host 127.0.0.1 --port 7860
```
