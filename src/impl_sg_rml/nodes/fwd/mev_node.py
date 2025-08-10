from __future__ import annotations

import logging
from typing import Dict, Any

from pyspark.sql import SparkSession, DataFrame
from pyspark.sql import functions as F

from impl_sg_rml.io.data_catalog import DataCatalog
from impl_sg_rml.users.utils.mev_trans import MevTrans
from impl_sg_rml.utils.logging_utils import log_execution, time_execution

logger = logging.getLogger(__name__)


@log_execution
@time_execution
def transform_mev_data(spark: SparkSession, catalog: DataCatalog, params: Dict[str, Any]) -> DataFrame:  # type: ignore[name-defined]
    """
    Load MEV, apply transformations (lag/diff), return transformed DataFrame.
    Saves an intermediate as a dataset too.
    """
    transformer = MevTrans(catalog, params)
    df = transformer.process()

    catalog.save("mev_transformed", df, overwrite_on_exist=True)
    logger.info("Transformed MEV data saved.")
    return df


@log_execution
@time_execution
def save_transformed_mev_data(spark: SparkSession, transformed_mev_data: DataFrame, catalog: DataCatalog, params: Dict[str, Any]) -> None:  # noqa: E501
    """
    Separate save hook if needed by pipelines.
    """
    catalog.save("mev_transformed", transformed_mev_data, overwrite_on_exist=True)
