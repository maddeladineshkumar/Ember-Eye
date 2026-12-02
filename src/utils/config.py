"""YAML configuration loading, path resolution, and deterministic config hashing."""

from __future__ import annotations

import hashlib
import json
from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge override mappings onto a copy of base."""
    merged = deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = deepcopy(value)
    return merged


def load_yaml(path: str | Path) -> dict[str, Any]:
    """Read a YAML file and return a dictionary."""
    resolved = Path(path)
    if not resolved.is_absolute():
        resolved = REPO_ROOT / resolved
    with resolved.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Expected YAML mapping at {resolved}, got {type(data).__name__}")
    return data


def load_config(
    stage_config: str | Path | None = None,
    base_config: str | Path = "configs/base.yaml",
) -> dict[str, Any]:
    """Load base configuration and optionally merge a stage-specific YAML file."""
    cfg = load_yaml(base_config)
    if stage_config is not None:
        cfg = _deep_merge(cfg, load_yaml(stage_config))
    return cfg


def resolve_repo_path(relative_or_abs: str | Path, repo_root: Path = REPO_ROOT) -> Path:
    """Resolve a relative project path against the repository root."""
    path = Path(relative_or_abs)
    return path if path.is_absolute() else (repo_root / path)


def compute_config_hash(config: dict[str, Any]) -> str:
    """Return a short deterministic SHA-256 hash of a configuration dictionary."""
    canonical = json.dumps(config, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]
