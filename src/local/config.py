"""
Load pipeline configuration (gas, datasets, fits) from a YAML file.
"""

from pathlib import Path

import yaml


def load_config(path: str | Path) -> dict:
    """Load a pipeline config file, e.g. config_ch4.yaml or config_co2.yaml."""
    with open(path) as f:
        return yaml.safe_load(f)
