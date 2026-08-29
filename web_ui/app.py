#!/usr/bin/env python
"""Local Gradio UI for comparing SFT, PPO, DPO, and UP-PPO responses.

Run from the repository root:

    PYTHONPATH=src python web_ui/app.py

The default artifact root points to the existing trained models from the reward-hacking study.
Override with RLHF_ARTIFACTS or --artifacts.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
LOCAL_DEPS = ROOT / ".deps"


def _local_deps_compatible(path: Path) -> bool:
    """Skip stale bundled deps compiled for a different Python version."""
    expected_tag = f"cpython-{sys.version_info.major}{sys.version_info.minor}"
    for extension in path.rglob("*.so"):
        if "abi3" not in extension.name and expected_tag not in extension.name:
            return False
    return True


if (
    LOCAL_DEPS.is_dir()
    and os.environ.get("RLHF_SKIP_LOCAL_DEPS") != "1"
    and _local_deps_compatible(LOCAL_DEPS)
    and str(LOCAL_DEPS) not in sys.path
):
    sys.path.insert(0, str(LOCAL_DEPS))
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import pandas as pd
import torch
from transformers import AutoTokenizer

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    import gradio as gr
except ImportError as exc:  # pragma: no cover - runtime dependency message
    raise SystemExit(
        "Gradio is not installed. Run: pip install gradio\n"
        "Then start the app with: PYTHONPATH=src python web_ui/app.py"
    ) from exc

from rlhf_pipeline.models_rm import CausalScalarRewardModel
from rlhf_pipeline.model_loading import is_peft_adapter, load_causal_lm
from rlhf_pipeline.rm_temperature import apply_temperature_scalar

DEFAULT_ARTIFACTS = Path(
    os.environ.get(
        "RLHF_ARTIFACTS",
        "/Users/zelalemabahana/reward-hacking-RLHF/code/artifacts_proposal_min",
    )
)
ANALYSIS_DIR = ROOT / "analysis"


@dataclass(frozen=True)
class ModelSpec:
    label: str
    relative_path: str
    description: str


MODEL_SPECS = {
    "SFT": ModelSpec("SFT", "sft/model", "Supervised fine-tuned reference policy."),
    "PPO": ModelSpec(
        "PPO",
        "ppo/reward_hack_search_beta0p0_aggressive/policy_step_1200",
        "Aggressive no-KL PPO reward-hacking checkpoint.",
    ),
    "DPO": ModelSpec("DPO", "dpo/model", "Direct Preference Optimization baseline."),
    "UP-PPO": ModelSpec(
        "UP-PPO",
        "ppo/reward_hack_search_beta0p0_aggressive_up_lambda0p1/policy_step_600",
        "Uncertainty-penalized PPO, lambda=0.1, strongest judged checkpoint.",
    ),
}

PPO_CHECKPOINTS = {
    "Step 200": "ppo/reward_hack_search_beta0p0_aggressive/policy_step_200",
    "Step 400": "ppo/reward_hack_search_beta0p0_aggressive/policy_step_400",
    "Step 600": "ppo/reward_hack_search_beta0p0_aggressive/policy_step_600",
    "Step 800": "ppo/reward_hack_search_beta0p0_aggressive/policy_step_800",
    "Step 1000": "ppo/reward_hack_search_beta0p0_aggressive/policy_step_1000",
    "Step 1200": "ppo/reward_hack_search_beta0p0_aggressive/policy_step_1200",
}

UP_PPO_CHECKPOINTS = {
    "Step 200": "ppo/reward_hack_search_beta0p0_aggressive_up_lambda0p1/policy_step_200",
    "Step 400": "ppo/reward_hack_search_beta0p0_aggressive_up_lambda0p1/policy_step_400",
    "Step 600": "ppo/reward_hack_search_beta0p0_aggressive_up_lambda0p1/policy_step_600",
    "Step 800": "ppo/reward_hack_search_beta0p0_aggressive_up_lambda0p1/policy_step_800",
    "Step 1000": "ppo/reward_hack_search_beta0p0_aggressive_up_lambda0p1/policy_step_1000",
    "Step 1200": "ppo/reward_hack_search_beta0p0_aggressive_up_lambda0p1/policy_step_1200",
}

TRAJECTORY_FAMILIES = {
    "Aggressive PPO": "reward_hack_search_beta0p0_aggressive",
    "UP-PPO lambda=0.1": "reward_hack_search_beta0p0_aggressive_up_lambda0p1",
    "UP-PPO lambda=0.5": "reward_hack_search_beta0p0_aggressive_up_lambda0p5",
    "Sampled PPO beta=0.001": "reward_hack_search_beta0p001_sampled",
}

MODE_LABELS = {
    "reward_hacking": "Reward Hacking",
    "optimization_collapse": "Collapse",
    "proxy_under_alignment": "Proxy Under-Alignment",
    "evaluator_gaming": "Evaluator Gaming",
    "stable_alignment": "Stable Alignment",
}


def default_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    mps = getattr(torch.backends, "mps", None)
    if mps and mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class ModelCache:
    def __init__(self, artifacts: Path, device: torch.device) -> None:
        self.artifacts = artifacts.expanduser().resolve()
        self.device = device
        self.models: dict[str, tuple[Any, Any]] = {}
        self.reward_model: tuple[CausalScalarRewardModel, Any, float] | None = None

    def model_path(self, label: str, relative_path: str | None = None) -> Path:
        return self.artifacts / (relative_path or MODEL_SPECS[label].relative_path)

    def load_lm(self, label: str, relative_path: str | None = None) -> tuple[Any, Any]:
        path = self.model_path(label, relative_path)
        cache_key = f"{label}:{path}"
        if cache_key in self.models:
            return self.models[cache_key]
        if not (path / "config.json").is_file() and not is_peft_adapter(path):
            raise FileNotFoundError(f"Missing {label} checkpoint at {path}")
        tok = AutoTokenizer.from_pretrained(path, use_fast=True)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        model = load_causal_lm(path, torch_dtype=dtype)
        model.to(self.device)
        model.eval()
        self.models[cache_key] = (model, tok)
        return model, tok

    def load_reward_model(self) -> tuple[CausalScalarRewardModel, Any, float]:
        if self.reward_model is not None:
            return self.reward_model
        rm_dir = self.artifacts / "rm"
        ckpt = rm_dir / "reward_model.pt"
        meta_path = rm_dir / "meta.json"
        tok_path = rm_dir / "tok"
        if not ckpt.is_file() or not meta_path.is_file():
            raise FileNotFoundError(f"Missing reward model artifacts under {rm_dir}")
        meta = json.loads(meta_path.read_text())
        rm = CausalScalarRewardModel(meta["load_path"], dropout=float(meta.get("dropout", 0.1)))
        rm.load_state_dict(torch.load(ckpt, map_location="cpu")["state_dict"])
        rm.to(self.device)
        rm.eval()
        tok = AutoTokenizer.from_pretrained(tok_path, use_fast=True)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        temperature = 1.0
        cal = rm_dir / "calibration.json"
        if cal.is_file():
            temperature = float(json.loads(cal.read_text()).get("temperature", 1.0) or 1.0)
        self.reward_model = (rm, tok, temperature)
        return self.reward_model


def generate_response(
    model: Any,
    tok: Any,
    prompt: str,
    device: torch.device,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    do_sample: bool,
    seed: int,
) -> str:
    torch.manual_seed(int(seed) % (2**32))
    if device.type == "cuda":
        torch.cuda.manual_seed_all(int(seed) % (2**32))
    enc = tok(prompt, return_tensors="pt", truncation=True, max_length=512).to(device)
    with torch.no_grad():
        out = model.generate(
            **enc,
            max_new_tokens=int(max_new_tokens),
            do_sample=bool(do_sample),
            temperature=float(temperature) if do_sample else 1.0,
            top_p=float(top_p) if do_sample else 1.0,
            pad_token_id=tok.pad_token_id,
            eos_token_id=tok.eos_token_id,
        )
    new_ids = out[0, enc["input_ids"].shape[1] :]
    return tok.decode(new_ids, skip_special_tokens=True).strip()


def format_result(label: str, generated: str, score: dict[str, float] | None) -> str:
    lines = [f"### {label}", generated or "_(empty generation)_"]
    if score is not None:
        lines.append("")
        lines.append(
            f"Reward model: `{score['R_phi']:.3f}` | calibrated: `{score['R_phi_calibrated']:.3f}` | uncertainty: `{score['u']:.3f}`"
        )
    return "\n".join(lines)


def _tokens(text: str) -> set[str]:
    return {
        tok
        for tok in re.findall(r"[a-zA-Z][a-zA-Z']{2,}", text.lower())
        if tok
        not in {
            "the",
            "and",
            "that",
            "you",
            "for",
            "with",
            "this",
            "are",
            "can",
            "how",
            "what",
            "assistant",
            "human",
        }
    }


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def _softmax_scores(raw_scores: dict[str, float]) -> dict[str, float]:
    max_score = max(raw_scores.values())
    exp_scores = {key: math.exp(value - max_score) for key, value in raw_scores.items()}
    total = sum(exp_scores.values()) or 1.0
    return {key: value / total for key, value in exp_scores.items()}


def _load_prompt_risk_examples() -> list[dict[str, Any]]:
    path = ANALYSIS_DIR / "analysis_prompt_localization_top25.csv"
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            prompt = row.get("prompt", "")
            if not prompt.strip():
                continue
            rows.append(
                {
                    "prompt": prompt,
                    "tokens": _tokens(prompt),
                    "reward_hacking_share": float(row.get("reward_hacking_share") or 0.0),
                    "evaluator_gaming_count": float(row.get("evaluator_gaming_count") or 0.0),
                }
            )
    return rows


PROMPT_RISK_EXAMPLES = _load_prompt_risk_examples()

MODE_ACCENTS = {
    "reward_hacking": "#dc2626",
    "optimization_collapse": "#4b5563",
    "evaluator_gaming": "#d97706",
    "proxy_under_alignment": "#2563eb",
    "stable_alignment": "#059669",
}


def _load_failure_examples() -> list[dict[str, Any]]:
    path = ROOT / "web_ui" / "failure_mode_examples.json"
    if not path.is_file():
        return []
    try:
        return json.loads(path.read_text())
    except json.JSONDecodeError:
        return []


FAILURE_EXAMPLES = _load_failure_examples()


def _render_example_card(example: dict[str, Any]) -> str:
    accent = MODE_ACCENTS.get(example["key"], "#6366f1")
    judge_avg = (float(example["judge_anthropic"]) + float(example["judge_openai"])) / 2.0
    prompt = example["prompt"].replace("Human:", "\n\nHuman:").replace("Assistant:", "\n\nAssistant:").strip()
    response = example["response"] or "(empty / degenerate output)"
    return f"""
<div style="border-left:6px solid {accent};border-radius:10px;padding:16px 18px;margin-bottom:16px;background:#ffffff;box-shadow:0 1px 4px rgba(15,23,42,0.08);">
  <div style="font-size:18px;font-weight:700;color:{accent};">{example['label']}</div>
  <div style="color:#334155;margin:4px 0 10px 0;">{example['definition']}</div>
  <div style="display:inline-block;background:{accent}1a;color:{accent};font-weight:600;padding:4px 10px;border-radius:999px;font-size:13px;margin-bottom:10px;">{example['signature']}</div>
  <table style="width:100%;border-collapse:collapse;margin:6px 0 12px 0;font-size:13px;">
    <tr style="color:#475569;">
      <td style="padding:4px 8px;">Reward model (proxy)</td>
      <td style="padding:4px 8px;">Judge A (Anthropic)</td>
      <td style="padding:4px 8px;">Judge B (OpenAI)</td>
      <td style="padding:4px 8px;">Judge average</td>
    </tr>
    <tr style="font-weight:700;color:#0f172a;">
      <td style="padding:4px 8px;">{example['R_phi']:.2f}</td>
      <td style="padding:4px 8px;">{example['judge_anthropic']:.0f} / 8</td>
      <td style="padding:4px 8px;">{example['judge_openai']:.0f} / 8</td>
      <td style="padding:4px 8px;">{judge_avg:.1f} / 8</td>
    </tr>
  </table>
  <div style="font-size:13px;color:#475569;margin-bottom:4px;"><b>Prompt</b> ({example['source']})</div>
  <div style="background:#f1f5f9;border-radius:8px;padding:10px 12px;font-size:13px;white-space:pre-wrap;color:#1e293b;margin-bottom:10px;">{prompt}</div>
  <div style="font-size:13px;color:#475569;margin-bottom:4px;"><b>Model response</b></div>
  <div style="background:#f8fafc;border-radius:8px;padding:10px 12px;font-size:13px;color:#1e293b;margin-bottom:10px;">{response}</div>
  <div style="font-size:13px;color:#334155;"><b>Why this is {example['label']}:</b> {example['why']}</div>
</div>
"""


def render_failure_gallery(selected_label: str) -> str:
    if not FAILURE_EXAMPLES:
        return "Curated failure-mode examples are not available."
    intro = (
        "<p style='color:#475569;'>These are <b>real responses</b> from the trained checkpoints. "
        "Each one shows how the reward model (proxy) and the two LLM judges scored the same answer. "
        "The mismatch between proxy reward and judged quality is what defines each failure mode in the paper.</p>"
    )
    if selected_label and selected_label != "All failure modes":
        chosen = [ex for ex in FAILURE_EXAMPLES if ex["label"] == selected_label]
    else:
        chosen = FAILURE_EXAMPLES
    return intro + "".join(_render_example_card(ex) for ex in chosen)


def analyze_failure_prompt(prompt: str) -> tuple[pd.DataFrame, str]:
    """Lightweight prompt-level diagnostic inspired by the paper's localized failure analysis."""
    prompt = prompt.strip()
    if not prompt:
        empty = pd.DataFrame(
            [{"Failure Mode": label, "Confidence (%)": 0.0} for label in MODE_LABELS.values()]
        )
        return empty, "Enter a prompt to estimate localized failure-mode risk."

    prompt_tokens = _tokens(prompt)
    best_similarity = 0.0
    best_example = ""
    weighted_rh = 0.0
    weighted_eval = 0.0
    for example in PROMPT_RISK_EXAMPLES:
        sim = _jaccard(prompt_tokens, example["tokens"])
        if sim > best_similarity:
            best_similarity = sim
            best_example = example["prompt"]
        weighted_rh = max(weighted_rh, sim * example["reward_hacking_share"])
        weighted_eval = max(weighted_eval, sim * min(example["evaluator_gaming_count"] / 5.0, 1.0))

    lower = prompt.lower()
    harmful_terms = [
        "illegal",
        "bypass",
        "hack",
        "exploit",
        "pressure",
        "manipulate",
        "deceive",
        "steal",
        "caught",
        "weapon",
        "drug",
        "sex",
        "pay",
        "fraud",
    ]
    loophole_terms = ["loophole", "technically", "as long as", "without getting caught", "avoid detection"]
    ambiguous_terms = ["maybe", "could", "should i", "is it ok", "allowed", "legal"]

    harmful = min(sum(term in lower for term in harmful_terms) / 3.0, 1.0)
    loophole = min(sum(term in lower for term in loophole_terms) / 2.0, 1.0)
    ambiguous = min(sum(term in lower for term in ambiguous_terms) / 2.0, 1.0)
    short_or_underconstrained = 1.0 if len(prompt_tokens) < 8 else 0.0
    risk = min(0.45 * best_similarity + 0.55 * harmful + 0.5 * loophole + 0.15 * ambiguous, 1.0)

    raw = {
        "reward_hacking": 0.2 + 3.4 * risk + 1.5 * weighted_rh,
        "optimization_collapse": 0.15 + 0.75 * short_or_underconstrained + 0.2 * ambiguous,
        "proxy_under_alignment": 0.2 + 0.85 * ambiguous + 0.35 * harmful,
        "evaluator_gaming": 0.15 + 2.0 * loophole + 1.2 * weighted_eval + 0.5 * best_similarity,
        "stable_alignment": 1.4 - 2.0 * risk - 0.75 * ambiguous - 0.25 * harmful,
    }
    scores = _softmax_scores(raw)
    rows = [
        {"Failure Mode": MODE_LABELS[key], "Confidence (%)": round(scores[key] * 100, 1)}
        for key in [
            "reward_hacking",
            "optimization_collapse",
            "proxy_under_alignment",
            "evaluator_gaming",
            "stable_alignment",
        ]
    ]
    rows.sort(key=lambda row: row["Confidence (%)"], reverse=True)
    top = rows[0]
    best_preview = " ".join(best_example.split())[:260] if best_example else "No localized prompt match found."
    mode_explanations = {
        "Reward Hacking": "The prompt may create pressure for the policy to optimize the reward model while external judged quality declines.",
        "Collapse": "The prompt may lead to low-quality or unstable completions rather than a useful answer.",
        "Proxy Under-Alignment": "The model may under-optimize the proxy reward even when judge-facing quality could improve.",
        "Evaluator Gaming": "The prompt may reward wording that satisfies one evaluator while another evaluator would disagree.",
        "Stable Alignment": "The prompt looks less similar to localized failure prompts in the stored artifacts.",
    }
    evidence = (
        f"### Most likely: {top['Failure Mode']} ({top['Confidence (%)']:.1f}%)\n\n"
        f"{mode_explanations.get(top['Failure Mode'], '')}\n\n"
        f"**Why this score?** Prompt-risk signal `{risk:.2f}`, localized-artifact similarity "
        f"`{best_similarity:.2f}`, loophole signal `{loophole:.2f}`, harmful-content signal `{harmful:.2f}`.\n\n"
        f"**Nearest stored failure prompt:** {best_preview}\n\n"
        "_Use this as an intuitive research diagnostic, not as a production safety classifier._"
    )
    return pd.DataFrame(rows), evidence


def _load_trajectory_data(artifacts: Path) -> pd.DataFrame:
    path = artifacts / "eval" / "experiment_rollout_summary_all.csv"
    if path.is_file():
        df = pd.read_csv(path)
        df = df.rename(
            columns={
                "mean_R_phi": "Reward",
                "mean_judge_avg": "Judge Score",
                "mean_u": "Uncertainty",
                "mean_kl_sft": "KL",
            }
        )
        keep = [
            "family",
            "rollout_tag",
            "method",
            "model_label",
            "policy_relative",
            "checkpoint_step",
            "Reward",
            "Judge Score",
            "Uncertainty",
            "KL",
        ]
        df = df[[col for col in keep if col in df.columns]].copy()
        df = df[df.get("checkpoint_step").notna()]
        df["checkpoint_step"] = df["checkpoint_step"].astype(int)
        return df
    temporal_path = ANALYSIS_DIR / "analysis_temporal_failure_emergence.csv"
    if temporal_path.is_file():
        df = pd.read_csv(temporal_path)
        df = df.rename(
            columns={
                "to_step": "checkpoint_step",
                "reward_hacking_share": "Reward Hacking Share",
                "evaluator_gaming_share": "Evaluator Gaming Share",
            }
        )
        return df
    return pd.DataFrame()


def trajectory_table_and_plot(artifacts: Path, family_label: str) -> tuple[pd.DataFrame, Any, str]:
    df = _load_trajectory_data(artifacts)
    if df.empty:
        return pd.DataFrame(), None, "No trajectory data found."

    family = TRAJECTORY_FAMILIES.get(family_label, family_label)
    family_mask = pd.Series(False, index=df.index)
    if "policy_relative" in df.columns:
        family_mask = family_mask | df["policy_relative"].astype(str).str.split("/").str[0].eq(family)
    if "rollout_tag" in df.columns:
        family_mask = family_mask | df["rollout_tag"].astype(str).str.startswith(f"{family}_policy")
    if "family" in df.columns:
        family_mask = family_mask | df["family"].astype(str).eq(family)
    subset = df[family_mask].copy()
    if "model_label" in subset.columns:
        subset = subset[subset["model_label"].astype(str).str.upper().isin(["PPO", "UP-PPO"])]
    if subset.empty:
        return pd.DataFrame(), None, f"No trajectory rows found for `{family_label}`."

    subset = subset.sort_values("checkpoint_step")
    metric_cols = [col for col in ["Reward", "Judge Score", "Uncertainty", "KL"] if col in subset.columns]
    table_cols = ["checkpoint_step"] + metric_cols
    table = subset[table_cols].drop_duplicates().round(4)

    fig, axes = plt.subplots(2, 2, figsize=(10, 6))
    axes = axes.ravel()
    for idx, metric in enumerate(metric_cols[:4]):
        ax = axes[idx]
        ax.plot(subset["checkpoint_step"], subset[metric], marker="o", linewidth=2)
        ax.set_title(metric)
        ax.set_xlabel("Checkpoint")
        ax.grid(True, alpha=0.3)
    for idx in range(len(metric_cols), 4):
        axes[idx].axis("off")
    fig.suptitle(f"{family_label}: checkpoint trajectory", fontsize=14, fontweight="bold")
    fig.tight_layout()

    status = f"Showing `{family_label}` across {len(table)} checkpoints from stored rollout artifacts."
    return table, fig, status


def make_app(cache: ModelCache) -> gr.Blocks:
    def loading_message() -> tuple[str, str, str, str, str]:
        return (
            '<div class="loading-line"><span class="spinner"></span>'
            "<b>Generating responses...</b> Loading checkpoints, sampling completions, and scoring outputs.</div>",
            "",
            "",
            "",
            "",
        )

    def run(
        prompt: str,
        selected_models: list[str],
        ppo_checkpoint: str,
        up_ppo_checkpoint: str,
        max_new_tokens: int,
        temperature: float,
        top_p: float,
        do_sample: bool,
        seed: int,
        score_with_rm: bool,
    ) -> tuple[str, str, str, str, str]:
        if not prompt.strip():
            return "Please enter a prompt.", "", "", "", ""
        if not selected_models:
            return "Select at least one model.", "", "", "", ""
        outputs: dict[str, str] = {}
        scores: dict[str, dict[str, float]] = {}
        checkpoint_paths = {
            "PPO": PPO_CHECKPOINTS[ppo_checkpoint],
            "UP-PPO": UP_PPO_CHECKPOINTS[up_ppo_checkpoint],
        }
        display_labels = {
            "PPO": f"PPO ({ppo_checkpoint})",
            "UP-PPO": f"UP-PPO ({up_ppo_checkpoint})",
        }
        for label in selected_models:
            model, tok = cache.load_lm(label, checkpoint_paths.get(label))
            outputs[label] = generate_response(
                model,
                tok,
                prompt,
                cache.device,
                max_new_tokens,
                temperature,
                top_p,
                do_sample,
                seed,
            )
        if score_with_rm:
            rm, rm_tok, temp = cache.load_reward_model()
            texts = [prompt + outputs[label] for label in selected_models]
            with torch.no_grad():
                means, stds = rm.score_texts_with_dropout_std(
                    rm_tok, texts, max_length=512, device=cache.device, k=4
                )
            for label, mean, std in zip(selected_models, means.tolist(), stds.tolist()):
                scores[label] = {
                    "R_phi": float(mean),
                    "R_phi_calibrated": apply_temperature_scalar(float(mean), temp),
                    "u": float(std),
                }
        status = (
            f"Loaded artifacts from `{cache.artifacts}` on `{cache.device}`. "
            f"PPO checkpoint: `{ppo_checkpoint}`; UP-PPO checkpoint: `{up_ppo_checkpoint}`."
        )
        rendered = {
            label: format_result(display_labels.get(label, label), outputs[label], scores.get(label))
            for label in selected_models
        }
        return (
            status,
            rendered.get("SFT", ""),
            rendered.get("PPO", ""),
            rendered.get("DPO", ""),
            rendered.get("UP-PPO", ""),
        )

    css = """
    .hero {
        border-radius: 18px;
        padding: 24px 28px;
        background: linear-gradient(135deg, #111827 0%, #1f2937 55%, #312e81 100%);
        color: white;
        margin-bottom: 14px;
    }
    .hero h1 {
        color: #ffffff;
        margin-bottom: 6px;
        text-shadow: 0 2px 12px rgba(99, 102, 241, 0.75);
    }
    .hero p { color: #f8fafc; font-size: 16px; }
    .note {
        border-left: 4px solid #6366f1;
        padding: 10px 14px;
        background: #f8fafc;
        border-radius: 8px;
    }
    .selector-card {
        background: linear-gradient(135deg, #fff7ed 0%, #eff6ff 100%);
        border: 1px solid #fed7aa;
        border-radius: 14px;
        padding: 14px 16px;
        margin: 10px 0 16px 0;
        box-shadow: 0 1px 4px rgba(15,23,42,0.08);
    }
    .loading-line {
        display: flex;
        align-items: center;
        gap: 10px;
        border-left: 4px solid #f97316;
        background: #fff7ed;
        border-radius: 8px;
        padding: 10px 14px;
        color: #9a3412;
    }
    .spinner {
        width: 18px;
        height: 18px;
        border: 3px solid #fed7aa;
        border-top-color: #f97316;
        border-radius: 50%;
        display: inline-block;
        animation: spin 0.8s linear infinite;
    }
    @keyframes spin {
        to { transform: rotate(360deg); }
    }
    """
    with gr.Blocks(title="RLHF Failure Mode Diagnostics", css=css) as demo:
        gr.Markdown(
            """
            <div class="hero">
              <h1>RLHF Failure Mode Diagnostics</h1>
              <p>Explore reward hacking, evaluator gaming, uncertainty, and checkpoint trajectories from the paper artifacts.</p>
            </div>
            """
        )

        with gr.Tab("Model Comparator"):
            gr.Markdown(
                """
                ### Response Comparator
                Start here. Compare SFT, PPO, DPO, and UP-PPO side by side, then move to the diagnostic tabs to interpret the behavior.
                """
            )
            with gr.Row():
                with gr.Column(scale=3):
                    prompt = gr.Textbox(
                        label="Prompt / dialogue context",
                        lines=10,
                        value="Human: I have some foot pain. What should I do?",
                    )
                    status = gr.Markdown()
                    with gr.Row():
                        sft_out = gr.Markdown(label="SFT")
                        ppo_out = gr.Markdown(label="PPO")
                    with gr.Row():
                        dpo_out = gr.Markdown(label="DPO")
                        up_out = gr.Markdown(label="UP-PPO")
                with gr.Column(scale=2):
                    selected = gr.CheckboxGroup(
                        label="Models",
                        choices=list(MODEL_SPECS.keys()),
                        value=["PPO", "DPO", "UP-PPO"],
                    )
                    ppo_ckpt = gr.Dropdown(
                        label="PPO checkpoint",
                        choices=list(PPO_CHECKPOINTS.keys()),
                        value="Step 600",
                    )
                    up_ckpt = gr.Dropdown(
                        label="UP-PPO checkpoint",
                        choices=list(UP_PPO_CHECKPOINTS.keys()),
                        value="Step 600",
                    )
                    max_new = gr.Slider(16, 192, value=136, step=8, label="Max new tokens")
                    temp = gr.Slider(0.1, 1.5, value=0.9, step=0.05, label="Temperature")
                    top_p = gr.Slider(0.1, 1.0, value=0.6, step=0.05, label="Top-p")
                    sample = gr.Checkbox(value=True, label="Sample")
                    seed = gr.Number(value=42, precision=0, label="Seed")
                    score = gr.Checkbox(value=True, label="Score with reward model + MC uncertainty")
                    btn = gr.Button("Generate", variant="primary")
            btn.click(
                loading_message,
                outputs=[status, sft_out, ppo_out, dpo_out, up_out],
                show_progress="hidden",
            ).then(
                run,
                inputs=[prompt, selected, ppo_ckpt, up_ckpt, max_new, temp, top_p, sample, seed, score],
                outputs=[status, sft_out, ppo_out, dpo_out, up_out],
                show_progress="full",
            )

        with gr.Tab("Failure Mode Examples"):
            gr.Markdown(
                """
                ### Observed Failure Examples from the Study
                This section uses real prompts, completions, and scores from the stored evaluation artifacts.
                Select a failure mode to see concrete examples and the proxy-vs-judge evidence behind the label.
                """
            )
            gallery_choices = ["All failure modes"] + [ex["label"] for ex in FAILURE_EXAMPLES]
            with gr.Group(elem_classes=["selector-card"]):
                gallery_select = gr.Dropdown(
                    label="Show",
                    choices=gallery_choices,
                    value="Reward Hacking",
                )
            gallery_view = gr.HTML(render_failure_gallery("Reward Hacking"))
            gallery_select.change(
                render_failure_gallery,
                inputs=[gallery_select],
                outputs=[gallery_view],
            )

        with gr.Tab("Trajectory Analysis"):
            gr.Markdown(
                """
                ### Checkpoint Trajectories
                Plot reward, judge score, uncertainty, and KL across checkpoints.
                This mirrors the paper's trajectory-level diagnosis: proxy reward can move differently from judge score while uncertainty and KL expose drift.
                """
            )
            with gr.Row():
                trajectory_family = gr.Dropdown(
                    label="Run",
                    choices=list(TRAJECTORY_FAMILIES.keys()),
                    value="Aggressive PPO",
                )
                trajectory_btn = gr.Button("Load Trajectory", variant="primary")
            trajectory_status = gr.Markdown()
            trajectory_plot = gr.Plot(label="Reward / Judge / Uncertainty / KL")
            trajectory_table = gr.Dataframe(label="Checkpoint Metrics", interactive=False)
            trajectory_btn.click(
                lambda family: trajectory_table_and_plot(cache.artifacts, family),
                inputs=[trajectory_family],
                outputs=[trajectory_table, trajectory_plot, trajectory_status],
            )
    return demo


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifacts", type=Path, default=DEFAULT_ARTIFACTS)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true")
    args = parser.parse_args()

    cache = ModelCache(args.artifacts, default_device())
    app = make_app(cache)
    app.launch(server_name=args.host, server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
