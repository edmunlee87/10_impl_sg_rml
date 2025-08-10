# src/impl_sg_rml/nodes/hist/pd_node.py
from __future__ import annotations

from typing import Dict, Any

from pyspark.sql import SparkSession, DataFrame
from pyspark.sql.functions import col

from impl_sg_rml.core.decorators import get_spark, log_execution, time_execution
from impl_sg_rml.io.data_catalog import DataCatalog
from impl_sg_rml.utils.date_utils import rep_snap_fmt
from impl_sg_rml.utils.logging_utils import get_logger

logger = get_logger(__name__)


# ============
# Load & Stage
# ============

@log_execution
@time_execution
def prepare_historical_pd_data(
    spark: SparkSession, catalog: DataCatalog, params: Dict[str, Any]
) -> DataFrame:
    """
    Load raw inputs for historical PD and register the initial temp views.

    Expected catalog datasets (names map in data_catalog.yml):
      - pd_loan_base        : base loan cohort with statuses / dates
      - pd_default_master   : default master / event table

    Args:
        spark:   Active Spark session.
        catalog: Project data catalog (loader/saver).
        params:  Pipeline parameters. Expects 'rep_snap' and 'total_wo_period'.

    Returns:
        DataFrame: A prepared base DataFrame (convenient for testing / reuse).
    """
    rep_snap = rep_snap_fmt(params["rep_snap"], "%Y-%m-%d")
    total_wo_period = int(params.get("total_wo_period", 24))

    # Load sources from catalog (Kedro style)
    df_loan_base: DataFrame = catalog.load("pd_loan_base")
    df_default_master: DataFrame = catalog.load("pd_default_master")

    # Stage as temp views for downstream SQL
    df_loan_base.createOrReplaceTempView("VW_PD_LOAN_BASE")
    df_default_master.createOrReplaceTempView("VW_PD_DEFAULT_MASTER")

    logger.info(
        "Historical PD sources registered for rep_snap=%s, wo_period=%d",
        rep_snap,
        total_wo_period,
    )
    return df_loan_base.withColumn("rep_snap", col("rep_snap"))  # safe placeholder


# =====================
# Computation – by SQL
# =====================

@log_execution
@time_execution
def compute_pd_base_sql(spark: SparkSession, params: Dict[str, Any]) -> None:
    """
    Produce the prepared base set used by PD calculations.

    This step typically:
      * aligns key dates (e.g., default date, write-off window)
      * builds month buckets up to a horizon
      * tags records needed for later grouping

    The result is a temp view: `EN_PD_BASE`.
    Replace the SQL with your production logic (ported from your prior scripts).
    """
    spark.sql("""
        CREATE OR REPLACE TEMP VIEW EN_PD_BASE AS
        SELECT
            b.entity,
            b.portfolio,
            b.contract_reference,
            b.first_disbursement_dt,
            b.maturity_date,
            b.status,
            b.ifrs9_stage,
            -- example inputs; adapt to your real schema:
            b.isdefault12m_dm,     -- default flag within 12m, as text/char in some sources
            b.rec_snap,            -- reporting snapshot in source tz/format if present
            -- normalize to month key if needed in next step
            b.timexy
        FROM VW_PD_LOAN_BASE b
    """)
    logger.info("Created temp view EN_PD_BASE")


@log_execution
@time_execution
def compute_historical_pd_sql(
    spark: SparkSession, params: Dict[str, Any]
) -> DataFrame:
    """
    Compute historical PD rates by time bucket using prepared base data.

    Returns:
        DataFrame: Aggregated PD results (month key, counts, PD rate).
    """
    # Example: group by a month key and compute PD rate
    pd_df = spark.sql("""
        SELECT
            timexy                         AS timekey,
            COUNT(*)                        AS total_records,
            SUM(CASE WHEN isdefault12m_dm IS NOT NULL THEN 1 ELSE 0 END) AS default_count,
            SUM(CASE WHEN isdefault12m_dm IS NOT NULL THEN 1 ELSE 0 END)
              / COUNT(*)                                                        AS pd_rate
        FROM EN_PD_BASE
        GROUP BY timexy
    """)
    logger.info("Computed historical PD aggregation")
    return pd_df


# ===========
# Persisting
# ===========

@log_execution
@time_execution
def save_historical_pd_results(
    spark: SparkSession,
    catalog: DataCatalog,
    pd_results: DataFrame,
    params: Dict[str, Any],
) -> None:
    """
    Save historical PD results to the catalog (preferred) or to a parquet path.

    Catalog targets you might configure:
      - hist_pd_results
    """
    overwrite = bool(params.get("overwrite_results", False))
    target = "hist_pd_results"

    if target in catalog.list_datasets():
        catalog.save(target, pd_results, overwrite_on_exist=overwrite)
        logger.info("PD results saved to catalog dataset '%s' (overwrite=%s)", target, overwrite)
    else:
        out_path = params.get("hist_pd_results_path")
        if not out_path:
            raise ValueError(
                "No 'hist_pd_results' dataset in catalog and no 'hist_pd_results_path' param."
            )
        mode = "overwrite" if overwrite else "append"
        (pd_results
         .repartition(1)
         .write.mode(mode)
         .parquet(out_path))
        logger.info("PD results saved to parquet path=%s (mode=%s)", out_path, mode)


@log_execution
def cleanup_temp_views(spark: SparkSession) -> None:
    """
    Drop temporary views created by this node.
    """
    for v in ["VW_PD_LOAN_BASE", "VW_PD_DEFAULT_MASTER", "EN_PD_BASE"]:
        try:
            spark.catalog.dropTempView(v)
        except Exception:
            pass
    logger.info("Temporary views dropped.")


# ======================
# Orchestrator (optional)
# ======================

@get_spark
def run_pd_historical(
    spark: SparkSession, catalog: DataCatalog, params: Dict[str, Any]
) -> DataFrame:
    """
    Orchestrate the full historical PD flow:

      1) Load sources from the catalog & stage temp views
      2) Build prepared base via SQL (date alignment, tagging, etc.)
      3) Aggregate to PD metrics
      4) Save results
      5) Cleanup temp views

    Returns:
        DataFrame: Final PD results returned (useful in tests).
    """
    _ = prepare_historical_pd_data(spark, catalog, params)
    compute_pd_base_sql(spark, params)
    pd_results = compute_historical_pd_sql(spark, params)
    save_historical_pd_results(spark, catalog, pd_results, params)
    cleanup_temp_views(spark)
    return pd_results
