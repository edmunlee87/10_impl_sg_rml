from __future__ import annotations

import logging
from typing import Dict

from pyspark.sql import DataFrame
from pyspark.sql import functions as F
from pyspark.sql.types import DoubleType, IntegerType, StructType, StructField

from impl_sg_rml.utils.logging_utils import log_execution, time_execution

logger = logging.getLogger(__name__)


@log_execution
@time_execution
def ecl_calculation(df: DataFrame) -> DataFrame:
    """
    Calculate ECL for Stage 1 & 2 loans using PySpark.

    Expected columns (minimum):
      - 'scenario' (str): 'Stress' or 'Base'
      - 'ifrs9_stage' (int -> 1/2)
      - 'maturity_year' (int)
      - 'final_ead' (double)
      - 'err' (double)   # exposure at risk ratio (or discount rate proxy)
      - 'lgd' (double)   # lifetime LGD
      - 'pd'  (double)   # lifetime PD (12m for stage1, lifetime for stage2)

    Returns:
        DataFrame with per-year discounted ECL and final ECL per row.
    """
    # guard rails for types
    df = (
        df.withColumn("maturity_year", F.col("maturity_year").cast(IntegerType()))
          .withColumn("final_ead", F.col("final_ead").cast(DoubleType()))
          .withColumn("err", F.col("err").cast(DoubleType()))
          .withColumn("lgd", F.col("lgd").cast(DoubleType()))
          .withColumn("pd", F.col("pd").cast(DoubleType()))
    )

    # per-year structs (simple annuity-style stream discounted by (1-err)^t)
    max_year = F.coalesce(F.max("maturity_year"), F.lit(1)).over(
        Window.rowsBetween(Window.unboundedPreceding, Window.unboundedFollowing)  # type: ignore
    )  # NOTE: Window import inline to avoid heavy global; if you prefer, import at top.

    # Create array of ECL components for each year up to maturity
    # (keep it simple & vectorized)
    def per_year_expr(t: int) -> F.Column:
        disc = F.pow(F.lit(1) - F.col("err"), F.lit(t))
        # simple: expected loss each year = final_ead * (pd / maturity_year) * lgd
        # (you can swap with more sophisticated timing assumptions later)
        el_year = F.col("final_ead") * (F.col("pd") / F.greatest(F.col("maturity_year"), F.lit(1))) * F.col("lgd")
        return (el_year / disc).alias(f"ecl_y{t}")

    # generate 1..maturity_year columns, then sum
    # in spark, maturity-specific loops are awkward; use arrays instead
    # build an array where position t holds discounted el for year t
    # array_transform over sequence(1, maturity_year)
    df = df.withColumn(
        "ecl_years",
        F.expr(
            "transform(sequence(1, coalesce(maturity_year,1)), "
            "t -> (final_ead * (pd / greatest(maturity_year,1)) * lgd) / pow(1 - err, t))"
        ),
    ).withColumn("ecl_disc", F.aggregate(F.col("ecl_years"), F.lit(0.0), lambda acc, x: acc + x))

    # final ECL per scenario/stage flavor (mirror from your screenshots)
    df = df.withColumn(
        "final_ecl",
        F.when(F.col("ifrs9_stage") == F.lit(2), F.col("ecl_disc"))
         .otherwise(F.col("ecl_disc"))
    )

    return df


@log_execution
@time_execution
def summarize_ecl(df: DataFrame) -> DataFrame:
    """
    Summarize ECL by scenario, entity, portfolio and stage.

    Returns:
        DataFrame: aggregated ECL with helper label/identifier.
    """
    summary = (
        df.groupBy("scenario", "entity", "portfolio", "ifrs9_stage")
          .agg(F.sum("final_ecl").alias("final_ecl"))
          .withColumn("label", F.lit("LEVEL2"))
          .withColumn("unique_num", F.monotonically_increasing_id())
    )
    return summary
