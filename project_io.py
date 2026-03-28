# project_io.py
from __future__ import annotations

import json
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any, Optional

import torch


def ensure_parent_dir(path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def save_config(config: Any, path: str | Path) -> None:
    path = ensure_parent_dir(path)

    if is_dataclass(config):
        data = asdict(config)
    elif isinstance(config, dict):
        data = config
    else:
        raise TypeError("config must be a dataclass instance or dict")

    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def load_config(config_cls, path: str | Path) -> Optional[Any]:
    path = Path(path)
    if not path.exists():
        return None

    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    return config_cls(**data)


def save_checkpoint(
    path: str | Path,
    model_state: dict,
    config: Any,
    history: dict,
    best_val_acc: float,
    test_loss: Optional[float] = None,
    test_acc: Optional[float] = None,
    elapsed_seconds: Optional[float] = None,
    extra: Optional[dict] = None,
) -> None:
    path = ensure_parent_dir(path)

    if is_dataclass(config):
        config_data = asdict(config)
    elif isinstance(config, dict):
        config_data = config
    else:
        raise TypeError("config must be a dataclass instance or dict")

    payload = {
        "model_state": model_state,
        "config": config_data,
        "history": history,
        "best_val_acc": best_val_acc,
        "test_loss": test_loss,
        "test_acc": test_acc,
        "elapsed_seconds": elapsed_seconds,
    }

    if extra is not None:
        payload["extra"] = extra

    torch.save(payload, path)


def load_checkpoint(path: str | Path, map_location: str = "cpu") -> Optional[dict]:
    path = Path(path)
    if not path.exists():
        return None
    return torch.load(path, map_location=map_location)


def checkpoint_exists(path: str | Path) -> bool:
    return Path(path).exists()