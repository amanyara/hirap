"""Configuration loading utilities."""

import os
from typing import Any, Dict, Optional

import yaml
from omegaconf import OmegaConf, DictConfig


def load_config(config_path: str, overrides: Optional[Dict[str, Any]] = None) -> DictConfig:
    """Load YAML config and apply overrides."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    cfg = OmegaConf.create(config)

    if overrides:
        override_cfg = OmegaConf.create(overrides)
        cfg = OmegaConf.merge(cfg, override_cfg)

    return cfg


def get_default_config() -> DictConfig:
    """Load default configuration from the project configs/ directory."""
    # Walk up from src/hirap/utils/ to project root (hirap/)
    pkg_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
    config_path = os.path.join(pkg_root, "configs", "default.yaml")
    if not os.path.exists(config_path):
        # Fallback: look relative to working directory
        config_path = os.path.join("configs", "default.yaml")
    return load_config(config_path)
