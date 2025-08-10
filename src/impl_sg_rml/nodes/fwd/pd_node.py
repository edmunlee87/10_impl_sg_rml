from __future__ import annotations

import logging
from typing import Any, Dict, List

from pyspark.sql import SparkSession, DataFrame

from impl_sg_rml.users.utils.flpd_utils import FLPD
from impl_sg_rml.utils.logging_utils import log_execution, time_execution

logger = logging.getLogger(__name__)


# ---------- pipeline steps for FLPD ----------
@log_execution
def initialize_flpd(spark: SparkSession, catalog, params: Dict[str, Any]) -> FLPD:
    """Create FLPD object with configuration & inputs from catalog/params."""
    mev_data = catalog.load("mev_data")
    pd_data = catalog.load("pd_data")
    return FLPD(model_config=params["config"], mev_data=mev_data, pd_data=pd_data, portfolio=params.get("portfolio"))


@log_execution
@time_execution
def prepare_data(flpd: FLPD) -> DataFrame:
    return flpd.prepare_data()


@log_execution
@time_execution
def compute_flpd(flpd: FLPD) -> DataFrame:
    return flpd.compute_forward_looking_pd()


@log_execution
@time_execution
def interpolate_flpd(flpd: FLPD) -> DataFrame:
    return flpd.interpolate_pd()


@log_execution
@time_execution
def apply_bayesian_scaling(flpd: FLPD) -> DataFrame:
    return flpd.bayesian_scaling()


@log_execution
@time_execution
def calculate_marginal_pd(flpd: FLPD) -> DataFrame:
    return flpd.calculate_marginal_pd()


@log_execution
@time_execution
def transform_flpd_report(flpd: FLPD) -> DataFrame:
    return flpd.transform_report()


@log_execution
@time_execution
def save_outputs_spark(flpd: FLPD, spark: SparkSession) -> None:
    flpd.save_data_spark(spark)
