# impl_sg_rml/users/udfs/score_convert.py
from __future__ import annotations

import math
from typing import Callable, Dict, Any, Optional

import numpy as np
import pandas as pd
from pyspark.sql.types import DoubleType, DataType

# Project utilities / base classes
from impl_sg_rml.utils.config_loader import load_config
from impl_sg_rml.core.udf import AbstractUDF

# ---------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------

def _load_params() -> Dict[str, Any]:
    """
    Load project parameters (typically from conf/base/parameters.yml).

    This uses the project's load_config helper. Adjust the default path
    if your parameters live elsewhere.
    """
    # Try the common cookiecutter default:
    default_path = "conf/base/parameters.yml"
    try:
        return load_config(default_path)
    except Exception:
        # Graceful fallback if parameters file isn't there yet
        return {"Global": {}, "udf_parameters": {}}

_PARAMS: Dict[str, Any] = _load_params()
_OUT_OF_RANGE: str = (
    _PARAMS.get("Global", {}).get("OUT_OF_RANGE")
    or _PARAMS.get("Global", {}).get("out_of_range")
    or "OUT_OF_RANGE"
)


# ---------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------

def _score_from_bad_rate(
    bad_rate: pd.Series,
    base_score: float = 2000.0,
    base_odds: float = 1.0,
    pdo: float = 300.0,
) -> pd.Series:
    """
    Convert bad-rate (PD) to score.

    score = base_score - (pdo / ln(2)) * ln(odds / base_odds)
    where odds = pd / (1 - pd)
    """
    sr = pd.to_numeric(bad_rate, errors="coerce")
    with np.errstate(divide="ignore", invalid="ignore"):
        odds = sr / (1.0 - sr)
        val = base_score - (pdo / math.log(2.0)) * np.log(odds / base_odds)
    val = pd.to_numeric(val, errors="coerce")
    return val.astype(float)


def _bad_rate_from_score(
    score: pd.Series,
    base_score: float = 2000.0,
    base_odds: float = 1.0,
    pdo: float = 300.0,
) -> pd.Series:
    """
    Convert score to bad-rate (PD).

    odds = base_odds * exp((base_score - score) * ln(2) / pdo)
    pd = odds / (1 + odds)
    """
    sc = pd.to_numeric(score, errors="coerce")
    with np.errstate(over="ignore", invalid="ignore"):
        odds = base_odds * np.exp((base_score - sc) * math.log(2.0) / pdo)
        pd_val = odds / (1.0 + odds)
    pd_val = pd.to_numeric(pd_val, errors="coerce")
    return pd_val.astype(float)


def _cut_with_params(
    values: pd.Series,
    param_key: str,
    *,
    params: Optional[Dict[str, Any]] = None,
    out_of_range_label: Optional[str] = None,
) -> pd.Series:
    """
    Generic helper to map numeric values into pools using bins/labels
    defined in parameters.yml at udf_parameters.<param_key>.
    """
    if params is None:
        params = _PARAMS
    if out_of_range_label is None:
        out_of_range_label = _OUT_OF_RANGE

    cfg = (params.get("udf_parameters") or {}).get(param_key) or {}
    # Expecting:
    #   cfg["conditions"] = list of edge values (ascending, no -/+inf)
    #   cfg["choices"]    = list of labels (len = len(conditions)+1)
    conds = list(cfg.get("conditions") or [])
    labels = list(cfg.get("choices") or [])

    if not conds or not labels or len(labels) != (len(conds) + 1):
        # Fallback: return OUT_OF_RANGE for everything
        return pd.Series([np.nan] * len(values)).astype(object).fillna(out_of_range_label)

    # Build bins with -inf / +inf guards
    bins = [-float("inf")] + [float(x) for x in conds] + [float("inf")]
    s = pd.to_numeric(values, errors="coerce")
    binned = pd.cut(s, bins=bins, labels=labels, right=False, include_lowest=True)
    # Replace NaNs with OUT_OF_RANGE label
    return binned.astype(object).where(binned.notna(), other=out_of_range_label)


def _map_with_params(
    values: pd.Series,
    param_key: str,
    *,
    params: Optional[Dict[str, Any]] = None,
) -> pd.Series:
    """
    Generic helper to map IDs to values using a dictionary defined in
    parameters.yml at udf_parameters.<param_key>.mapping
    """
    if params is None:
        params = _PARAMS
    mapping = ((params.get("udf_parameters") or {}).get(param_key) or {}).get("mapping") or {}
    s = pd.Series(values)
    mapped = s.map(mapping)
    return pd.to_numeric(mapped, errors="ignore")


# ---------------------------------------------------------------------
# UDF Implementations
# ---------------------------------------------------------------------

class ScoreFromBadRateUDF(AbstractUDF):
    """bad_rate -> score"""

    @property
    def name(self) -> str:
        return "score_from_bad_rate"

    def return_type(self) -> DataType:
        return DoubleType()

    def udf(self) -> Callable[..., pd.Series]:
        def _fn(
            bad_rate: pd.Series,
            base_score: float = 2000.0,
            base_odds: float = 1.0,
            pdo: float = 300.0,
        ) -> pd.Series:
            return _score_from_bad_rate(bad_rate, base_score, base_odds, pdo)
        return _fn


class BadRateFromScoreUDF(AbstractUDF):
    """score -> bad_rate"""

    @property
    def name(self) -> str:
        return "bad_rate_from_score"

    def return_type(self) -> DataType:
        return DoubleType()

    def udf(self) -> Callable[..., pd.Series]:
        def _fn(
            score: pd.Series,
            base_score: float = 2000.0,
            base_odds: float = 1.0,
            pdo: float = 300.0,
        ) -> pd.Series:
            return _bad_rate_from_score(score, base_score, base_odds, pdo)
        return _fn


# ---- Binning UDFs (score -> pool) -----------------------------------

class PVAScoreMapToPoolUDF(AbstractUDF):
    """Map Private A-score to pool label using params.udf_parameters.pvt_ascore_map_to_pool"""

    @property
    def name(self) -> str:
        return "pvt_ascore_map_to_pool"

    def return_type(self) -> DataType:
        return DoubleType()

    def udf(self) -> Callable[..., pd.Series]:
        def _fn(values: pd.Series) -> pd.Series:
            out = _cut_with_params(values, "pvt_ascore_map_to_pool")
            # Many downstream flows expect numeric pool IDs; try coercion:
            return pd.to_numeric(out, errors="coerce")
        return _fn


class PVBScoreMapToPoolUDF(AbstractUDF):
    """Map Private B-score to pool label using params.udf_parameters.pvt_bscore_map_to_pool"""

    @property
    def name(self) -> str:
        return "pvt_bscore_map_to_pool"

    def return_type(self) -> DataType:
        return DoubleType()

    def udf(self) -> Callable[..., pd.Series]:
        def _fn(values: pd.Series) -> pd.Series:
            out = _cut_with_params(values, "pvt_bscore_map_to_pool")
            return pd.to_numeric(out, errors="coerce")
        return _fn


class HDBAScoreMapToPoolUDF(AbstractUDF):
    """Map HDB A-score to pool label using params.udf_parameters.hdb_ascore_map_to_pool"""

    @property
    def name(self) -> str:
        return "hdb_ascore_map_to_pool"

    def return_type(self) -> DataType:
        return DoubleType()

    def udf(self) -> Callable[..., pd.Series]:
        def _fn(values: pd.Series) -> pd.Series:
            out = _cut_with_params(values, "hdb_ascore_map_to_pool")
            return pd.to_numeric(out, errors="coerce")
        return _fn


class HDBBScoreMapToPoolUDF(AbstractUDF):
    """Map HDB B-score to pool label using params.udf_parameters.hdb_bscore_map_to_pool"""

    @property
    def name(self) -> str:
        return "hdb_bscore_map_to_pool"

    def return_type(self) -> DataType:
        return DoubleType()

    def udf(self) -> Callable[..., pd.Series]:
        def _fn(values: pd.Series) -> pd.Series:
            out = _cut_with_params(values, "hdb_bscore_map_to_pool")
            return pd.to_numeric(out, errors="coerce")
        return _fn


# ---- Pool -> PD mapper ----------------------------------------------

class PoolIdToPDUDF(AbstractUDF):
    """
    Map pool_id to PD value using params.udf_parameters.pvt_pool_to_pd.mapping
    """

    @property
    def name(self) -> str:
        return "pvt_pool_to_pd"

    def return_type(self) -> DataType:
        return DoubleType()

    def udf(self) -> Callable[..., pd.Series]:
        def _fn(pool_id: pd.Series) -> pd.Series:
            out = _map_with_params(pool_id, "pvt_pool_to_pd")
            return pd.to_numeric(out, errors="coerce")
        return _fn


# ---------------------------------------------------------------------
# Registration entry point (optional)
# ---------------------------------------------------------------------

def register_all(spark_session) -> None:
    """
    Register all UDFs in this module with the provided SparkSession.
    """
    udfs: list[AbstractUDF] = [
        ScoreFromBadRateUDF(),
        BadRateFromScoreUDF(),
        PVAScoreMapToPoolUDF(),
        PVBScoreMapToPoolUDF(),
        HDBAScoreMapToPoolUDF(),
        HDBBScoreMapToPoolUDF(),
        PoolIdToPDUDF(),
    ]
    for u in udfs:
        u.register(spark_session)


if __name__ == "__main__":
    # Handy for quick, local registration check:
    from pyspark.sql import SparkSession

    spark = SparkSession.builder.appName("ScoreConvertUDFs").getOrCreate()
    register_all(spark)
    print("All UDFs registered successfully.")
    spark.stop()
