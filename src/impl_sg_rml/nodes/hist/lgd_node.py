# src/impl_sg_rml/nodes/hist/lgd_node.py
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
def prepare_historical_lgd_data(
    spark: SparkSession, catalog: DataCatalog, params: Dict[str, Any]
) -> DataFrame:
    """
    Load raw inputs for historical LGD and materialize a prepared base DataFrame.

    This function:
      1) pulls source tables from the data catalog
      2) registers temporary views needed by downstream SQL
      3) returns a prepared *base* dataset that can be reused by other steps

    Expected catalog items (names can be mapped in your data_catalog.yml):
      - lgd_pool_base        : Base pool level records (exposures, cashflows, events)
      - lgd_pool_default     : Default events needed for cure/recovery logic
      - valuation_cost_table : (optional) reference costs / valuation inputs

    Args:
        spark:   Active Spark session.
        catalog: Project data catalog (loader/saver for datasets).
        params:  Pipeline parameters (expects keys like 'rep_snap', 'total_wo_period').

    Returns:
        DataFrame: A prepared base DataFrame to drive LGD calculations.
    """
    # Pull parameters used by SQL
    rep_snap = rep_snap_fmt(params["rep_snap"], "%Y-%m-%d")
    total_wo_period = int(params.get("total_wo_period", 24))

    # ---- Load sources from the catalog (Kedro-style)
    df_pool_base: DataFrame = catalog.load("lgd_pool_base")       # required
    df_pool_default: DataFrame = catalog.load("lgd_pool_default") # required

    # Optional lookups (if present in the catalog config)
    df_costs: DataFrame | None = None
    if "valuation_cost_table" in catalog.list_datasets():
        df_costs = catalog.load("valuation_cost_table")

    # ---- Create/replace temp views that the downstream SQL will use
    df_pool_base.createOrReplaceTempView("VW_LGD_POOL_BASE")
    df_pool_default.createOrReplaceTempView("VW_LGD_POOL_DEFAULT")

    if df_costs is not None:
        df_costs.createOrReplaceTempView("VW_LGD_VALUATION_COST")

    # Optionally return a simple prepared frame (here we return the base view for reuse)
    prepared = df_pool_base.withColumn("rep_snap", col("rep_snap"))  # no-op, placeholder
    logger.info("Historical LGD input views registered for rep_snap=%s, wo_period=%d",
                rep_snap, total_wo_period)
    return prepared


# ==========================
# Core LGD Calculation Steps
# ==========================

@log_execution
@time_execution
def calculate_cashflow_costs_sql(spark: SparkSession, params: Dict[str, Any]) -> None:
    """
    Materialize intermediate cashflow/cost components for LGD calculation via SQL.

    Creates (or replaces) temp views that compute discounted collections,
    recoveries and valuation cost components per contract and time bucket.
    """
    spark.sql("""
        -- Example only: replace with your production logic / SQL text
        CREATE OR REPLACE TEMP VIEW EN_ML_COST_CALC AS
        SELECT
            contract_reference,
            -- discounted collections/recoveries examples (placeholder math)
            CAST((cf_def)    / POW(1 + (disc_rate/12), tbd) AS DOUBLE) AS disc_coll_def,
            CAST((cf_reco)   / POW(1 + (disc_rate/12), tbr) AS DOUBLE) AS disc_coll_reco,
            CAST((val_cost)  / POW(1 + (disc_rate/12), tbv) AS DOUBLE) AS disc_val_cost,
            tbd, tbr, tbv
        FROM VW_LGD_POOL_BASE
    """)
    logger.info("Created temp view EN_ML_COST_CALC")


@log_execution
@time_execution
def calculate_lgd_components_sql(spark: SparkSession, params: Dict[str, Any]) -> None:
    """
    Produce contract-level LGD components based on staged cost/flow views.

    The output is a temp view `EN_ML_LGD_COMP` used by the summary step.
    """
    total_wo_period = int(params.get("total_wo_period", 24))

    spark.sql(f"""
        CREATE OR REPLACE TEMP VIEW EN_ML_LGD_COMP AS
        SELECT
            b.contract_reference,
            b.portfolio,
            b.entity,
            -- example placeholders for components you maintain
            SUM(c.disc_coll_def)  AS coll_disc_def,
            SUM(c.disc_coll_reco) AS coll_disc_reco,
            SUM(c.disc_val_cost)  AS val_cost_disc,
            {total_wo_period}     AS wo_horizon_m
        FROM VW_LGD_POOL_BASE b
        LEFT JOIN EN_ML_COST_CALC c
          ON b.contract_reference = c.contract_reference
        GROUP BY b.contract_reference, b.portfolio, b.entity
    """)
    logger.info("Created temp view EN_ML_LGD_COMP (contract-level components)")


@log_execution
@time_execution
def calculate_lgd_summary_sql(spark: SparkSession, params: Dict[str, Any]) -> DataFrame:
    """
    Aggregate contract-level LGD components to produce a portfolio/entity summary.

    Returns a DataFrame suitable for saving and/or downstream joins.
    """
    rep_snap = rep_snap_fmt(params["rep_snap"], "%Y-%m-%d")

    lgd_summary = spark.sql(f"""
        SELECT
            '{rep_snap}'             AS rep_snap,
            entity,
            portfolio,
            COUNT(*)                 AS contracts,
            SUM(coll_disc_def)       AS tot_disc_coll_def,
            SUM(coll_disc_reco)      AS tot_disc_coll_reco,
            SUM(val_cost_disc)       AS tot_disc_val_cost,
            -- illustrative final LGD metric (placeholder)
            CASE
              WHEN SUM(coll_disc_def) + SUM(coll_disc_reco) = 0 THEN 0.0
              ELSE
                GREATEST(
                  (SUM(val_cost_disc))
                  / NULLIF(SUM(coll_disc_def) + SUM(coll_disc_reco), 0), 0.0
                )
            END AS lgd_ratio
        FROM EN_ML_LGD_COMP
        GROUP BY entity, portfolio
    """)
    logger.info("Calculated LGD summary for rep_snap=%s", rep_snap)
    return lgd_summary


# ===========
# Persisting
# ===========

@log_execution
@time_execution
def save_historical_lgd_results(
    spark: SparkSession,
    catalog: DataCatalog,
    lgd_summary: DataFrame,
    params: Dict[str, Any],
) -> None:
    """
    Save historical LGD results to the catalog.

    Expects the data catalog to define targets such as:
      - hist_lgd_summary : final aggregated LGD results

    Args:
        spark:       Spark session.
        catalog:     DataCatalog instance.
        lgd_summary: Output DataFrame produced by `calculate_lgd_summary_sql`.
        params:      Pipeline parameters (e.g., 'overwrite_results': True/False).
    """
    overwrite = bool(params.get("overwrite_results", False))

    # Honour "smart save" where possible (if using our catalog’s smart parquet handling)
    target = "hist_lgd_summary"
    if target in catalog.list_datasets():
        catalog.save(target, lgd_summary, overwrite_on_exist=overwrite)
        logger.info("LGD summary saved via catalog to '%s' (overwrite=%s)", target, overwrite)
    else:
        # As a safe fallback, write to a parquet in a configured path
        path = params.get("hist_lgd_summary_path")
        if not path:
            raise ValueError(
                "No 'hist_lgd_summary' dataset in catalog and no 'hist_lgd_summary_path' param set."
            )
        mode = "overwrite" if overwrite else "append"
        (lgd_summary
         .repartition(1)
         .write.mode(mode)
         .parquet(path))
        logger.info("LGD summary saved to parquet path=%s (mode=%s)", path, mode)


@log_execution
def cleanup_temp_views(spark: SparkSession) -> None:
    """
    Drop temporary views created by the LGD node to keep the session tidy.
    """
    for v in [
        "VW_LGD_POOL_BASE",
        "VW_LGD_POOL_DEFAULT",
        "VW_LGD_VALUATION_COST",
        "EN_ML_COST_CALC",
        "EN_ML_LGD_COMP",
    ]:
        try:
            spark.catalog.dropTempView(v)
        except Exception:
            pass
    logger.info("Temporary views dropped.")


# ======================
# Orchestrator (optional)
# ======================

@get_spark
def run_lgd_historical(
    spark: SparkSession, catalog: DataCatalog, params: Dict[str, Any]
) -> DataFrame:
    """
    Orchestrate the full historical LGD flow.

    Steps:
      1) Load sources from the catalog & stage temp views
      2) Build intermediate cost/flow views
      3) Compute contract-level LGD components
      4) Aggregate & save portfolio/entity LGD results
      5) Cleanup temp views

    Returns:
        DataFrame: The final LGD summary that was saved (handy for testing).
    """
    _ = prepare_historical_lgd_data(spark, catalog, params)
    calculate_cashflow_costs_sql(spark, params)
    calculate_lgd_components_sql(spark, params)
    lgd_summary = calculate_lgd_summary_sql(spark, params)
    save_historical_lgd_results(spark, catalog, lgd_summary, params)
    cleanup_temp_views(spark)
    return lgd_summary
