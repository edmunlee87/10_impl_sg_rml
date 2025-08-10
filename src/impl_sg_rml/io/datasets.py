# src/impl_sg_rml/io/datasets.py
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Union
import json
import logging
import os

import pandas as pd
from pyspark.sql import DataFrame as SparkDataFrame, SparkSession
import yaml

logger = logging.getLogger(__name__)


# ---- Errors -----------------------------------------------------------------
class DataSetError(Exception):
    ...


# ---- Base classes ------------------------------------------------------------
class AbstractDataSet:
    """Minimal common interface for all datasets."""
    def __init__(self, filepath: Union[str, Path]) -> None:
        self.filepath = Path(str(filepath))

    def load(self) -> Any:
        raise NotImplementedError

    def save(self, data: Any) -> None:
        raise NotImplementedError

    def exists(self) -> bool:
        return self.filepath.exists()


# ---- Spark datasets ----------------------------------------------------------
class SparkParquetDataSet(AbstractDataSet):
    """
    Parquet dataset for Spark with optional partitioning and save mode.
    Config keys:
      - filepath: str
      - partition_cols: [str, ...]   (alias: partition)
      - save_mode: overwrite|append  (default overwrite)
      - options: dict (extra read/write options)
    """
    def __init__(
        self,
        filepath: str,
        partition_cols: Optional[List[str]] = None,
        save_mode: str = "overwrite",
        options: Optional[Dict[str, Any]] = None,
    ) -> None:
        super().__init__(filepath)
        self.partition_cols = partition_cols or []
        self.save_mode = save_mode
        self.options = options or {}
        self.spark = SparkSession.builder.getOrCreate()

    def load(self) -> SparkDataFrame:
        reader = self.spark.read.options(**self.options) if self.options else self.spark.read
        logger.info("Loading Spark Parquet from %s", self.filepath)
        return reader.parquet(str(self.filepath))

    def save(self, data: SparkDataFrame) -> None:
        if not isinstance(data, SparkDataFrame.__args__ if hasattr(SparkDataFrame, "__args__") else type(data)):
            # If typing wobble, do a simple duck-type check
            try:
                _ = data.write  # noqa: F841
            except Exception as e:  # pragma: no cover
                raise DataSetError(f"Expected Spark DataFrame for Parquet save: {e}") from e

        writer = data.write.mode(self.save_mode)
        if self.options:
            writer = writer.options(**self.options)
        if self.partition_cols:
            writer = writer.partitionBy(*self.partition_cols)
        logger.info("Saving Spark Parquet to %s (mode=%s, partitions=%s)", self.filepath, self.save_mode, self.partition_cols or "-")
        writer.parquet(str(self.filepath))

    # Try Hadoop FS for non-local paths; fallback to local exists()
    def exists(self) -> bool:
        try:
            jvm = self.spark._jvm
            hconf = self.spark._jsc.hadoopConfiguration()
            jpath = jvm.org.apache.hadoop.fs.Path(str(self.filepath))
            fs = jpath.getFileSystem(hconf)
            return fs.exists(jpath)
        except Exception:
            return super().exists()


# ---- Pandas datasets ---------------------------------------------------------
class PandasCSVDataset(AbstractDataSet):
    def __init__(
        self,
        filepath: str,
        load_args: Optional[Dict[str, Any]] = None,
        save_args: Optional[Dict[str, Any]] = None,
    ) -> None:
        super().__init__(filepath)
        self.load_args = load_args or {}
        self.save_args = save_args or {}

    def load(self) -> pd.DataFrame:
        logger.info("Reading CSV %s", self.filepath)
        return pd.read_csv(self.filepath, **self.load_args)

    def save(self, data: pd.DataFrame) -> None:
        self.filepath.parent.mkdir(parents=True, exist_ok=True)
        logger.info("Writing CSV %s", self.filepath)
        data.to_csv(self.filepath, index=False, **self.save_args)


class YAMLDataSet(AbstractDataSet):
    def load(self) -> Dict[str, Any]:
        with open(self.filepath, "r", encoding="utf-8") as f:
            return yaml.safe_load(f) or {}

    def save(self, data: Dict[str, Any]) -> None:
        self.filepath.parent.mkdir(parents=True, exist_ok=True)
        with open(self.filepath, "w", encoding="utf-8") as f:
            yaml.safe_dump(data, f)


class JSONDataSet(AbstractDataSet):
    def load(self) -> Any:
        with open(self.filepath, "r", encoding="utf-8") as f:
            return json.load(f)

    def save(self, data: Any) -> None:
        self.filepath.parent.mkdir(parents=True, exist_ok=True)
        with open(self.filepath, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)


class PickleDataSet(AbstractDataSet):
    def load(self) -> Any:
        import pickle
        with open(self.filepath, "rb") as f:
            return pickle.load(f)

    def save(self, data: Any) -> None:
        import pickle
        self.filepath.parent.mkdir(parents=True, exist_ok=True)
        with open(self.filepath, "wb") as f:
            pickle.dump(data, f)


# ---- In-memory dataset -------------------------------------------------------
class InMemoryDataSet(AbstractDataSet):
    def __init__(self, data: Any = None) -> None:
        super().__init__(filepath=":memory:")
        self._data = data

    def load(self) -> Any:
        return self._data

    def save(self, data: Any) -> None:
        self._data = data

    def exists(self) -> bool:
        return self._data is not None


# ---- Factory ----------------------------------------------------------------
def create_dataset(cfg: Dict[str, Any]) -> AbstractDataSet:
    """
    Map catalog.yml entries to dataset objects.
    Accepts:
      type:
        - spark.ParquetDataSet
        - pandas.CSVDataset
        - pandas.YAMLDataSet
        - pandas.JSONDataSet
        - pandas.PickleDataSet
        - memory.InMemoryDataSet
      Common keys: filepath, options, save_mode, partition_cols|partition, load_args, save_args
    """
    dtype = (cfg.get("type") or "").strip()
    filepath = cfg.get("filepath", "")

    # Normalize partition key name
    part_cols = cfg.get("partition_cols", cfg.get("partition"))

    if dtype == "spark.ParquetDataSet":
        return SparkParquetDataSet(
            filepath=filepath,
            partition_cols=part_cols,
            save_mode=cfg.get("save_mode", "overwrite"),
            options=cfg.get("options"),
        )
    if dtype == "pandas.CSVDataset":
        return PandasCSVDataset(
            filepath=filepath,
            load_args=cfg.get("load_args"),
            save_args=cfg.get("save_args"),
        )
    if dtype == "pandas.YAMLDataSet":
        return YAMLDataSet(filepath)
    if dtype == "pandas.JSONDataSet":
        return JSONDataSet(filepath)
    if dtype == "pandas.PickleDataSet":
        return PickleDataSet(filepath)
    if dtype == "memory.InMemoryDataSet":
        return InMemoryDataSet()

    raise ValueError(f"Unknown dataset type: {dtype!r}")
