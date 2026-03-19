"""
utils/config_loader.py
─────────────────────────────────────────────────────────────
YAML configuration loader with base config merging.
"""

from pathlib import Path
from typing import Any, Dict
import yaml


def _deep_merge(base: Dict, override: Dict) -> Dict:
    """Recursively merge override into base dict.

    Args:
        base:     Base dictionary.
        override: Dictionary with override values.

    Returns:
        Merged dictionary.
    """
    result = base.copy()
    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = value
    return result


def load_config(scenario_config_path: str, base_config_path: str = "configs/base_config.yaml") -> Dict[str, Any]:
    """Load scenario config merged on top of base config.

    Args:
        scenario_config_path: Path to scenario-specific YAML.
        base_config_path:     Path to base YAML. Defaults to 'configs/base_config.yaml'.

    Returns:
        Merged config dictionary.
    """
    base_path = Path(base_config_path)
    scenario_path = Path(scenario_config_path)

    config: Dict[str, Any] = {}
    if base_path.exists():
        with open(base_path) as f:
            config = yaml.safe_load(f) or {}

    if scenario_path.exists():
        with open(scenario_path) as f:
            scenario_cfg = yaml.safe_load(f) or {}
        config = _deep_merge(config, scenario_cfg)

    return config


def save_config(config: Dict[str, Any], output_path: str) -> None:
    """Save config dictionary to YAML.

    Args:
        config:      Configuration dictionary.
        output_path: Destination file path.
    """
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        yaml.safe_dump(config, f, default_flow_style=False, sort_keys=False)
