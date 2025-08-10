from __future__ import annotations

import logging
from typing import Any, Dict

from pyspark.sql import DataFrame, functions as F
from pyspark.sql.types import DoubleType

from impl_sg_rml.core.context import ProjectContext
from impl_sg_rml.utils.logging_utils import log_execution, time_execution

logger = logging.getLogger(__name__)


@log_execution
@time_execution
def pool_migration(portfolio_data: DataFrame,
                   marginal_pd_data: DataFrame,
                   params: Dict[str, Any],
                   context: ProjectContext) -> DataFrame:
    """
    Perform pool migration using registered UDFs living in ProjectContext.udfs.

    Requires these UDF names to be registered in context:
      - 'score_convert'   (e.g., converts bad-rate to score or vice-versa)
      - 'pvt_ascore_map_to_pool'
      - 'pvt_bscore_map_to_pool'
      - 'hdb_ascore_map_to_pool'
      - 'hdb_bscore_map_to_pool'
      - 'pvt_pool_pd' / 'hdb_pool_pd'  (pool PD lookup from score)

    The function applies stress factors, computes stress scores/PD by segment,
    derives base PD and final IFRS9 stage.
    """
    required_udfs = [
        "score_convert",
        "pvt_ascore_map_to_pool", "pvt_bscore_map_to_pool",
        "hdb_ascore_map_to_pool", "hdb_bscore_map_to_pool",
        "pvt_pool_pd", "hdb_pool_pd",
    ]
    for name in required_udfs:
        if name not in context.udfs:
            raise ValueError(f"Required UDF not found: {name}")

    df = portfolio_data.join(marginal_pd_data, on="portfolio", how="left") \
                       .withColumn("pd_stress_factor", F.col("flpd_0"))

    # stress scores by segment using your installed UDFs
    df = df.withColumn(
        "stress_score",
        F.when(F.col("segment") == F.lit("PRIVATE"),
               context.udfs["pvt_ascore_map_to_pool"](F.col("stress_score")))
         .otherwise(context.udfs["hdb_ascore_map_to_pool"](F.col("stress_score")))
    )

    # pool under stress
    df = df.withColumn(
        "stress_pool",
        F.when(F.col("segment") == F.lit("PRIVATE"),
               context.udfs["pvt_bscore_map_to_pool"](F.col("stress_score")))
         .otherwise(context.udfs["hdb_bscore_map_to_pool"](F.col("stress_score")))
    )

    # base PD from pools (example)
    df = df.withColumn(
        "base_pool_pd",
        F.when(F.col("segment") == F.lit("PRIVATE"),
               context.udfs["pvt_pool_pd"](F.col("stress_pool")))
         .otherwise(context.udfs["hdb_pool_pd"](F.col("stress_pool")))
    )

    # final IFRS9 stage (toy policy: threshold of 10%)
    df = df.withColumn(
        "ifrs9_stage",
        F.when((F.col("base_pool_pd") >= F.lit(0.10)) | (F.col("ifrs9_stage_ori") == F.lit("Stage2")),
               F.lit("Stage2"))
         .otherwise(F.lit("Stage1"))
    )
    logger.info("Pool migration process completed.")
    return df
