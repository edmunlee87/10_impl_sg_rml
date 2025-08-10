# src/impl_sg_rml/utils/data_validation.py
from __future__ import annotations

import pandas as pd
from typing import Dict, List, Optional, Union
from pyspark.sql import DataFrame as SparkDataFrame
from pyspark.sql import functions as F


class DataValidator:
    """
    Utility class for validating both Pandas and Spark DataFrames.
    Includes:
      - Schema validation
      - Missing values check
      - Duplicate detection
      - Value range checks
      - Categorical domain checks
    """

    def __init__(self, df: Union[pd.DataFrame, SparkDataFrame]):
        self.df = df
        self.is_spark = isinstance(df, SparkDataFrame)

    # --------------------------
    # Schema validation
    # --------------------------
    def validate_schema(self, expected_schema: Dict[str, str]) -> List[str]:
        """
        Checks whether the DataFrame matches the expected schema.
        expected_schema: { column_name: dtype_as_string }
        Returns a list of mismatches.
        """
        mismatches = []

        if self.is_spark:
            actual_schema = {f.name: f.dataType.simpleString() for f in self.df.schema.fields}
        else:
            actual_schema = dict(self.df.dtypes)

        for col, expected_type in expected_schema.items():
            actual_type = actual_schema.get(col)
            if actual_type != expected_type:
                mismatches.append(f"{col}: expected {expected_type}, got {actual_type}")

        return mismatches

    # --------------------------
    # Missing values
    # --------------------------
    def missing_values_summary(self) -> Dict[str, int]:
        """
        Returns a dict with the number of missing values per column.
        """
        if self.is_spark:
            return {
                col: self.df.filter(F.col(col).isNull()).count()
                for col in self.df.columns
            }
        else:
            return self.df.isnull().sum().to_dict()

    # --------------------------
    # Duplicate detection
    # --------------------------
    def duplicate_count(self, subset: Optional[List[str]] = None) -> int:
        """
        Returns the number of duplicate rows.
        """
        if self.is_spark:
            return self.df.count() - self.df.dropDuplicates(subset=subset).count()
        else:
            return self.df.duplicated(subset=subset).sum()

    # --------------------------
    # Range validation
    # --------------------------
    def validate_range(self, column: str, min_value: float, max_value: float) -> int:
        """
        Returns the number of rows where column values fall outside [min_value, max_value].
        """
        if self.is_spark:
            return self.df.filter((F.col(column) < min_value) | (F.col(column) > max_value)).count()
        else:
            return ((self.df[column] < min_value) | (self.df[column] > max_value)).sum()

    # --------------------------
    # Categorical domain validation
    # --------------------------
    def validate_categories(self, column: str, allowed_values: List) -> int:
        """
        Returns the number of rows where the column contains unexpected values.
        """
        if self.is_spark:
            return self.df.filter(~F.col(column).isin(allowed_values)).count()
        else:
            return (~self.df[column].isin(allowed_values)).sum()
