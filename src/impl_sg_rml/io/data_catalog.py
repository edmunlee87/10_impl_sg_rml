# src/impl_sg_rml/io/data_catalog.py
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Union
import logging
import yaml

import pandas as pd
from pyspark.sql import DataFrame as SparkDataFrame

from impl_sg_rml.io.datasets import (
    AbstractDataSet,
    InMemoryDataSet,
    SparkParquetDataSet,
    create_dataset,
)

logger = logging.getLogger(__name__)
DataLike = Union[pd.DataFrame, SparkDataFrame, Any]


class DataCatalog:
    """
    Lightweight, Kedro-style catalog:
    - Reads dataset definitions from a YAML file.
    - Instantiates dataset objects via `create_dataset`.
    - `load(name)` / `save(name, obj)` for unified IO.
    - Falls back to in-memory datasets if a name isn't predefined.
    """

    def __init__(self, config_path: Union[str, Path]) -> None:
        self._config_path = Path(config_path)
        if not self._config_path.exists():
            raise FileNotFoundError(f"Catalog YAML not found: {self._config_path}")
        self._datasets: Dict[str, AbstractDataSet] = {}
        self._load_config()

    # ---------- config ----------

    def _load_config(self) -> None:
        with self._config_path.open("r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
        if not isinstance(cfg, dict):
            raise ValueError("Catalog YAML must be a mapping of dataset_name -> config")

        self._datasets.clear()
        for name, dcfg in cfg.items():
            try:
                self._datasets[name] = create_dataset(dcfg or {})
            except Exception as e:
                logger.exception("Failed to create dataset '%s' from config %s", name, dcfg)
                raise ValueError(f"Invalid dataset config for '{name}': {e}") from e
        logger.info("Loaded %d dataset(s) from %s", len(self._datasets), self._config_path)

    def reload(self) -> None:
        """Re-read YAML and rebuild dataset objects."""
        self._load_config()
        logger.info("DataCatalog reloaded from %s", self._config_path)

    # ---------- IO ----------

    def load(self, name: str) -> DataLike:
        ds = self._datasets.get(name)
        if ds is None:
            # on-the-fly in-memory placeholder (lets upstream nodes pass data forward)
            ds = InMemoryDataSet()
            self._datasets[name] = ds
            logger.debug("Dataset '%s' not in catalog. Using InMemoryDataSet.", name)
        return ds.load()

    def save(self, name: str, data: DataLike) -> None:
        ds = self._datasets.get(name)
        if ds is None:
            # default to in-memory if not predefined
            ds = InMemoryDataSet()
            self._datasets[name] = ds
            logger.debug("Dataset '%s' not in catalog. Using InMemoryDataSet.", name)

        # Optional: partition-aware smart write for SparkParquetDataSet
        if isinstance(ds, SparkParquetDataSet) and hasattr(ds, "partition_cols") and ds.partition_cols:
            # Let the dataset handle partitioned write; centralize policy inside dataset
            ds.save(data)  # dataset already knows mode/partitioning
        else:
            ds.save(data)

    # ---------- utilities ----------

    def exists(self, name: str) -> bool:
        return name in self._datasets

    def list(self) -> List[str]:
        return list(self._datasets.keys())

    def describe(self) -> str:
        lines = [f"DataCatalog ({self._config_path}):"]
        for k, v in self._datasets.items():
            lines.append(f"- {k}: {v.__class__.__name__}")
        return "\n".join(lines)
