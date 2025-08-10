# impl_sg_rml/settings.py
"""
Global settings for impl_sg_rml.

These defaults are safe to commit. For sensitive overrides, prefer environment
variables or a separate untracked config file that your deployment loads.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, Any

# ---------------------------- General ---------------------------------------------
PROJECT_NAME: str = "impl_sg_rml"
DEFAULT_ENV: str = "base"

# Where main.py looks by default for YAMLs (catalog.yml, parameters.yml, etc.)
DEFAULT_CONFIG_DIR: Path = Path(os.getenv("IMPL_SG_RML_CONFIG_DIR", "conf_base")).resolve()

# ---------------------------- Logging ---------------------------------------------
LOG_DIR: Path = Path(os.getenv("IMPL_SG_RML_LOG_DIR", "logs")).resolve()
LOG_DIR.mkdir(parents=True, exist_ok=True)

# Hook logs (per-run metadata written by utils.logging_utils)
HOOK_LOG_DIR: Path = LOG_DIR / "hooks"
HOOK_LOG_DIR.mkdir(parents=True, exist_ok=True)

# Python logging base level for the CLI
LOG_LEVEL: str = os.getenv("IMPL_SG_RML_LOG_LEVEL", "INFO")

# ---------------------------- Data management --------------------------------------
# Global default for whether saving should overwrite existing artifacts.
# Individual calls can override this flag.
OVERWRITE_ON_EXIST: bool = bool(int(os.getenv("IMPL_SG_RML_OVERWRITE", "0")))

# ---------------------------- Spark -------------------------------------------------
SPARK_APP_NAME: str = os.getenv("IMPL_SG_RML_SPARK_APP_NAME", PROJECT_NAME)

# Default Spark config to inject if a session is bootstrapped by decorators/helpers.
# Override per-environment via parameters.yml if needed.
SPARK_CONFIG: Dict[str, Any] = {
    "spark.app.name": SPARK_APP_NAME,
    "spark.sql.shuffle.partitions": os.getenv("SPARK_SQL_SHUFFLE_PARTITIONS", "200"),
    "spark.ui.showConsoleProgress": os.getenv("SPARK_UI_PROGRESS", "true"),
}

# ---------------------------- Visualizer -------------------------------------------
VIZ_HOST: str = os.getenv("IMPL_SG_RML_VIZ_HOST", "127.0.0.1")
VIZ_PORT: int = int(os.getenv("IMPL_SG_RML_VIZ_PORT", "4141"))

# ---------------------------- Paths helpers ----------------------------------------
DATA_DIR: Path = Path(os.getenv("IMPL_SG_RML_DATA_DIR", "data")).resolve()
DATA_DIR.mkdir(parents=True, exist_ok=True)

# Where generated figures/diagrams (e.g., DAG PNGs) can be saved
FIG_DIR: Path = LOG_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------- Security / secrets -----------------------------------
# For DB connectors, take credentials from environment variables or a secret manager.
# These are just placeholders to encourage best practices (do NOT hardcode secrets).
DEFAULT_DB_USER: str | None = os.getenv("IMPL_SG_RML_DB_USER")
DEFAULT_DB_PASS: str | None = os.getenv("IMPL_SG_RML_DB_PASS")
