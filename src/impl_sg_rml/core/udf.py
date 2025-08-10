# src/impl_sg_rml/core/udf.py
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Callable, Iterable, List, Literal, Optional

from pyspark.sql import SparkSession
from pyspark.sql.types import DataType
from pyspark.sql.functions import udf as spark_udf
from pyspark.sql.functions import pandas_udf as spark_pandas_udf


UDFMode = Literal["udf", "pandas_udf", "iterator_pandas_udf"]


class AbstractUDF(ABC):
    """
    Base class for declaring Spark UDFs.

    Implement:
      - name: primary function name to register in Spark
      - return_type(): Spark SQL DataType
      - udf(): the underlying Python callable
      - mode(): "udf" | "pandas_udf" | "iterator_pandas_udf" (default: "udf")

    Optional:
      - aliases(): additional names to register
      - deterministic(): whether results are deterministic (default: True)
      - description(): short string attached to function registry (where supported)
      - version(): semantic version for logging/lineage
    """

    # ---- required ----
    @property
    @abstractmethod
    def name(self) -> str: ...

    @abstractmethod
    def return_type(self) -> DataType: ...

    @abstractmethod
    def udf(self) -> Callable: ...

    # ---- optional ----
    def mode(self) -> UDFMode:
        return "udf"

    def aliases(self) -> Iterable[str]:
        return []

    def deterministic(self) -> bool:
        return True

    def description(self) -> Optional[str]:
        return None

    def version(self) -> Optional[str]:
        return None

    # ---- registration ----
    def register(self, spark: SparkSession) -> List[str]:
        """
        Register the UDF under primary name + aliases.
        Returns the list of registered names.
        """
        registered: List[str] = []
        func = self.udf()
        rtype = self.return_type()
        mode = self.mode()

        if mode == "udf":
            wrapper = spark_udf(func, rtype)
        elif mode == "pandas_udf":
            wrapper = spark_pandas_udf(func, rtype)
        elif mode == "iterator_pandas_udf":
            # Iterator[pandas.Series] -> Iterator[pandas.Series] / DataFrame forms
            wrapper = spark_pandas_udf(func, rtype, functionType="iterator")
        else:
            raise ValueError(f"Unsupported UDF mode: {mode}")

        # Determinism hint (no-op on older Spark but safe to set)
        try:
            wrapper.deterministic = bool(self.deterministic())
        except Exception:
            pass

        # Register primary name
        spark.udf.register(self.name, wrapper)
        registered.append(self.name)

        # Register aliases
        for alias in self.aliases() or []:
            spark.udf.register(alias, wrapper)
            registered.append(alias)

        # Optionally log description/version (Spark doesn't persist this, but your hooks can)
        desc = self.description()
        ver = self.version()
        if desc or ver:
            spark.sparkContext.setJobGroup(
                "UDF_REGISTER",
                f"Registered UDF {self.name}"
                + (f" v{ver}" if ver else "")
                + (f" — {desc}" if desc else "")
            )

        return registered
