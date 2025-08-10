# src/impl_sg_rml/utils/data_reader.py
from __future__ import annotations

import logging
from typing import Any, Dict, Union

import pandas as pd
from pyspark.sql import DataFrame as SparkDataFrame, SparkSession

logger = logging.getLogger(__name__)


def _spark() -> SparkSession:
    return SparkSession.builder.getOrCreate()


def read_dataset(info: Dict[str, Any]) -> Union[pd.DataFrame, SparkDataFrame]:
    """
    Tiny reader used by ad-hoc scripts/tests. For production IO, use DataCatalog.
    `info` expects at least {type, filepath}.
    """
    dtype = info.get("type")
    path = info.get("filepath")
    if not dtype or not path:
        raise ValueError("read_dataset() requires 'type' and 'filepath'")

    if dtype == "spark.ParquetDataSet":
        return _spark().read.parquet(path)
    if dtype == "pandas.CSVDataset":
        return pd.read_csv(path)

    raise ValueError(f"Unsupported dataset type: {dtype}")
