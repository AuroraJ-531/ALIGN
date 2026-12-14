"""P3 CodeT5+ tokenizer/encoder, PEFT LoRA, and 256-D projections."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import torch
from torch import nn


def _resolve_model_source(config: dict[str, Any]) -> tuple[str, bool]:
    env_name = config.get("local_path_env", "REQALIGN_CODET5_PATH")
    local = os.environ.get(env_name)
    if local:
        path = Path(local).expanduser().resolve()
        if not path.is_dir():
            raise FileNotFoundError(f"{env_name} is not a model directory: {path}")
        revision = str(config.get("revision", ""))
        metadata_revision = None
        for metadata_name in ("approved_snapshot.json", "snapshot_info.json"):
            metadata_path = path / metadata_name
            if metadata_path.is_file():
                import json
                metadata_revision = json.loads(metadata_path.read_text(encoding="utf-8")).get("revision")
                break
        if revision and not (path.name.endswith(revision) or metadata_revision == revision):
            raise ValueError(
                f"{env_name} must reference the pinned snapshot directory ending in {revision} "
                "or contain approved_snapshot.json with that revision"
            )
        return str(path), True
    return config["model_id"], bool(config.get("local_files_only", True))


def _verify_lora_targets(encoder: nn.Module, targets: list[str]) -> list[str]:
    linear_names = [name for name, module in encoder.named_modules() if isinstance(module, nn.Linear)]
    missing = [target for target in targets if not any(name == target or name.endswith("." + target)
                                                        for name in linear_names)]
    if missing:
        raise ValueError(f"LoRA target modules absent from encoder: {missing}")
    return linear_names


def load_codet5_plus_with_lora(backbone_config: dict[str, Any], lora_config: dict[str, Any]):
    """Load only a pinned local/cached CodeT5+ checkpoint; never download implicitly."""
    try:
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    except ImportError as exc:
        raise RuntimeError("transformers is required; use requirements/server.txt") from exc
    source, local_only = _resolve_model_source(backbone_config)
    common = {
        "revision": backbone_config.get("revision"),
        "local_files_only": local_only,
        "trust_remote_code": bool(backbone_config.get("trust_remote_code", False)),
    }
    try:
        tokenizer = AutoTokenizer.from_pretrained(source, **common)
        seq2seq = AutoModelForSeq2SeqLM.from_pretrained(source, **common)
    except OSError as exc:
        raise RuntimeError(
            "Pinned CodeT5+ files are not local. Set REQALIGN_CODET5_PATH to an approved "
            "snapshot or run scripts/download_codet5.sh on the server."
        ) from exc
    encoder = seq2seq.get_encoder()
    targets = list(lora_config.get("target_modules", ["q", "v"]))
    _verify_lora_targets(encoder, targets)
    if lora_config.get("enabled", True):
        try:
            from peft import LoraConfig, TaskType, get_peft_model
        except ImportError as exc:
            raise RuntimeError("PEFT is required for configured LoRA") from exc
        peft_config = LoraConfig(
            r=int(lora_config["rank"]), lora_alpha=int(lora_config["alpha"]),
            lora_dropout=float(lora_config["dropout"]), target_modules=targets,
            bias="none", task_type=TaskType.FEATURE_EXTRACTION, inference_mode=False,
        )
        encoder = get_peft_model(encoder, peft_config)
    hidden_dim = int(seq2seq.config.d_model)
    del seq2seq
    return tokenizer, encoder, hidden_dim


class CodeT5PlusNodeEncoder(nn.Module):
    def __init__(self, tokenizer, encoder: nn.Module, backbone_dim: int,
                 projection_dim: int = 256, max_atom_tokens: int = 256,
                 max_code_tokens: int = 256):
        super().__init__()
        self.tokenizer = tokenizer
        self.encoder = encoder
        self.max_lengths = {"requirement_atom": max_atom_tokens, "code_statement": max_code_tokens}
        self.projections = nn.ModuleDict({
            "requirement_atom": nn.Sequential(nn.Linear(backbone_dim, projection_dim), nn.LayerNorm(projection_dim)),
            "code_statement": nn.Sequential(nn.Linear(backbone_dim, projection_dim), nn.LayerNorm(projection_dim)),
        })
        self.missing = nn.ParameterDict({
            "requirement_atom": nn.Parameter(torch.zeros(projection_dim)),
            "code_statement": nn.Parameter(torch.zeros(projection_dim)),
        })

    def tokenize(self, texts: tuple[str, ...] | list[str], node_type: str, device: torch.device):
        max_length = self.max_lengths[node_type]
        present = torch.tensor([bool(text and text.strip()) for text in texts], dtype=torch.bool)
        safe = [text if ok else "" for text, ok in zip(texts, present.tolist())]
        full = self.tokenizer(safe, padding=False, truncation=False)
        lengths = [len(ids) for ids in full["input_ids"]]
        truncated = torch.tensor([length > max_length for length in lengths], dtype=torch.bool)
        tokens = self.tokenizer(safe, padding=True, truncation=True, max_length=max_length,
                                return_tensors="pt")
        if tokens["input_ids"].shape[1] > max_length:
            raise ValueError("Tokenizer exceeded configured max length")
        return ({key: value.to(device) for key, value in tokens.items()
                 if key in {"input_ids", "attention_mask"}},
                present.to(device), truncated, lengths)

    def forward_texts(self, texts: tuple[str, ...] | list[str], node_type: str,
                      device: torch.device) -> tuple[torch.Tensor, dict[str, Any]]:
        if node_type not in self.projections:
            raise ValueError(f"Unknown node type: {node_type}")
        tokens, present, truncated, lengths = self.tokenize(texts, node_type, device)
        hidden = self.encoder(**tokens).last_hidden_state
        mask = tokens["attention_mask"].unsqueeze(-1).to(hidden.dtype)
        pooled = (hidden * mask).sum(1) / mask.sum(1).clamp_min(1)
        vectors = self.projections[node_type](pooled)
        vectors = torch.where(present.unsqueeze(-1), vectors, self.missing[node_type].unsqueeze(0))
        return vectors, {
            "node_type": node_type, "count": len(texts), "missing_count": int((~present).sum()),
            "truncated_count": int(truncated.sum()), "max_observed_tokens": max(lengths, default=0),
            "configured_max_tokens": self.max_lengths[node_type],
        }


def trainable_parameter_report(module: nn.Module) -> dict[str, Any]:
    total = sum(parameter.numel() for parameter in module.parameters())
    trainable = sum(parameter.numel() for parameter in module.parameters() if parameter.requires_grad)
    lora_trainable = sum(parameter.numel() for name, parameter in module.named_parameters()
                         if parameter.requires_grad and "lora_" in name)
    return {"total": total, "trainable": trainable, "lora_trainable": lora_trainable,
            "trainable_fraction": 0.0 if total == 0 else trainable / total}
