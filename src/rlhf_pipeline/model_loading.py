"""Model-loading helpers shared by full-model and PEFT adapter checkpoints."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from transformers import AutoModelForCausalLM


def is_peft_adapter(path_or_name: str | Path) -> bool:
    path = Path(path_or_name)
    return path.exists() and (path / "adapter_config.json").is_file()


def load_causal_lm(path_or_name: str | Path, *, peft_is_trainable: bool = False, **kwargs: Any):
    """Load either a full causal LM checkpoint or a PEFT adapter directory."""
    path = Path(path_or_name)
    if is_peft_adapter(path):
        try:
            from peft import PeftConfig, PeftModel
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError("PEFT adapter checkpoint found, but `peft` is not installed.") from exc

        peft_cfg = PeftConfig.from_pretrained(str(path))
        base = AutoModelForCausalLM.from_pretrained(peft_cfg.base_model_name_or_path, **kwargs)
        return PeftModel.from_pretrained(base, str(path), is_trainable=peft_is_trainable)

    return AutoModelForCausalLM.from_pretrained(str(path_or_name), **kwargs)
