from __future__ import annotations

import logging
from typing import Any, Dict

import pandas as pd
from pyspark.sql import SparkSession, DataFrame, functions as F

from impl_sg_rml.utils.logging_utils import log_execution, time_execution

logger = logging.getLogger(__name__)


# -------- data loads (from DB via SQL) --------
@log_execution
@time_execution
def load_airb_exposure_data(spark: SparkSession, start_date: str, end_date: str) -> DataFrame:
    """
    Load AIRB exposure data between dates (replace SQL with your enterprise query).
    """
    spark.sql(f"""
        CREATE OR REPLACE TEMP VIEW AIRB_EXPO AS
        SELECT *
        FROM SG_RML.AIRB_ENHANCED.IM_EXPOSURE_OUTPUT
        WHERE timekey BETWEEN date_parse('{start_date}','%Y-%m-%d')
                          AND date_parse('{end_date}','%Y-%m-%d')
          AND id_pool IS NOT NULL
    """)
    return spark.table("AIRB_EXPO")


@log_execution
@time_execution
def load_loan_depo_data(spark: SparkSession, date_range: str) -> DataFrame:
    """
    Load loan deposit data within a date range string (e.g., '2023-01-01,2023-12-31').
    """
    start, end = [s.strip() for s in date_range.split(",")]
    spark.sql(f"""
        CREATE OR REPLACE TEMP VIEW LOAN_DEPO AS
        SELECT
          contract_reference,
          maturity_date,
          mortgage_type,
          product_cd,
          past_due_days,
          CASE
            WHEN past_due_days <= 30 THEN 1
            WHEN past_due_days <= 60 THEN 2
            WHEN past_due_days <= 90 THEN 3
            ELSE 4
          END AS dpd_bucket,
          date_parse('{start}','%Y-%m-%d') AS start_dt,
          date_parse('{end}','%Y-%m-%d')   AS end_dt,
          months_between(date_parse('{end}','%Y-%m-%d'), maturity_date)/12 AS resid_maturity
        FROM SOME.LOAN_DEPO_SOURCE
    """)
    return spark.table("LOAN_DEPO")


# -------- transformations --------
@log_execution
@time_execution
def merge_airb_and_loan(airb_df: DataFrame, loandepo_df: DataFrame) -> DataFrame:
    return airb_df.join(
        loandepo_df.select("contract_reference", "resid_maturity", "dpd_bucket"),
        on="contract_reference",
        how="left",
    )


@log_execution
@time_execution
def calculate_pd_threshold(merged_df: DataFrame) -> DataFrame:
    """
    Calculate PD threshold (placeholder rule -> adjust to your math).
    """
    return merged_df.withColumn(
        "pd_threshold",
        F.when(F.col("dpd_bucket") >= F.lit(3), F.lit(0.1)).otherwise(F.lit(0.03))
    )


@log_execution
@time_execution
def define_stages(merged_df: DataFrame, pd_threshold_col: str = "pd_threshold") -> DataFrame:
    """
    Define IFRS9 stages by simple rules (adjust with your policy).
    """
    return (
        merged_df
        .withColumn(
            "ifrs9_stage",
            F.when(F.col("pd") >= F.col(pd_threshold_col), F.lit(2)).otherwise(F.lit(1))
        )
        .withColumn(
            "segment",
            F.when(F.col("product_cd") == F.lit("HDB"), F.lit("SG_HDB")).otherwise(F.lit("SG_RML"))
        )
    )


@log_execution
def merge_calculated_lgd(portfolio_df: DataFrame, lgd_df: DataFrame) -> DataFrame:
    return portfolio_df.join(lgd_df, on="timekey", how="left") \
                       .withColumn("actual_lgd", F.coalesce(F.col("ifrs9_lgd"), F.col("basel_lgd")))


def save_to_excel(df: DataFrame, output_path: str) -> None:
    """
    Helper to write a small sample to Excel (driver-only; fine for extracts).
    """
    pdf = df.toPandas()
    with pd.ExcelWriter(output_path, engine="xlsxwriter") as xw:
        pdf.to_excel(xw, sheet_name="portfolio", index=False)


@log_execution
@time_execution
def prepare_portfolio(spark: SparkSession, start_date: str, end_date: str, output_path: str, lgd_data: DataFrame) -> DataFrame:
    """
    Orchestrate portfolio preparation (load -> merge -> stage -> save).
    """
    date_range = f"{start_date},{end_date}"

    airb_df = load_airb_exposure_data(spark, start_date, end_date)
    loan_df = load_loan_depo_data(spark, date_range)

    merged = merge_airb_and_loan(airb_df, loan_df)
    with_threshold = calculate_pd_threshold(merged)
    staged = define_stages(with_threshold)

    final_df = merge_calculated_lgd(staged, lgd_data)
    save_to_excel(final_df, output_path)

    logger.info("Portfolio preparation completed.")
    return final_df
