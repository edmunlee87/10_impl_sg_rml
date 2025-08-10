# src/impl_sg_rml/utils/config_loader.py
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional
import logging
import yaml

logger = logging.getLogger(__name__)


# -------- functional API (used by context.py) --------
def load_config(path: str | Path) -> Dict[str, Any]:
    """
    Load a YAML file into a dict. Returns {} if the file is empty.

    Raises:
        FileNotFoundError, yaml.YAMLError
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Config file not found: {p}")
    try:
        with p.open("r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
        logger.info("Loaded config: %s", p)
        return cfg
    except yaml.YAMLError as e:
        logger.exception("YAML parsing error in %s: %s", p, e)
        raise


# -------- optional class API (mirrors your screenshots) --------
class ConfigLoader:
    """
    Minimal loader that assumes a directory with `catalog.yml` and `parameters.yml`.
    """
    def __init__(self, config_dir: str | Path, env: str = "base") -> None:
        self.config_dir = Path(config_dir)
        self.env = env
        if not self.config_dir.exists():
            raise FileNotFoundError(f"Configuration directory not found: {self.config_dir}")

    def _read_yaml(self, name: str) -> Dict[str, Any]:
        p = self.config_dir / name
        return load_config(p)

    def get_catalog_config(self) -> str:
        """Return full path to catalog.yml (as string)."""
        return str(self.config_dir / "catalog.yml")

    def get_parameters(self) -> Dict[str, Any]:
        """Return parsed parameters.yml as dict."""
        return self._read_yaml("parameters.yml")
