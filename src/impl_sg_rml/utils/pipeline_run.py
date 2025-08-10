# src/impl_sg_rml/utils/pipeline_run.py
from __future__ import annotations

import argparse
import json
import os
from datetime import datetime
from pathlib import Path
from typing import List, Optional

from pyspark.sql import SparkSession

from impl_sg_rml.core.context import ProjectContext
from impl_sg_rml.core.hooks import LoggingHook, TimingHook
from impl_sg_rml.utils.logging_utils import init_logging, set_run_context, get_logger


def _build_spark(app_name: str, extra: dict | None = None) -> SparkSession:
    """
    Central Spark builder so all jobs inherit the same perf defaults.
    Add/override via --spark-conf key=val.
    """
    base = {
        "spark.sql.adaptive.enabled": "true",
        "spark.sql.adaptive.coalescePartitions.enabled": "true",
        "spark.sql.adaptive.skewJoin.enabled": "true",
        "spark.sql.broadcastTimeout": "1200",
        "spark.sql.shuffle.partitions": "200",
        "spark.sql.execution.arrow.pyspark.enabled": "true",
    }
    if extra:
        base.update(extra)
    b = SparkSession.builder.appName(app_name)
    for k, v in base.items():
        b = b.config(k, v)
    return b.getOrCreate()


def _parse_kv(items: List[str]) -> dict:
    out = {}
    for kv in items or []:
        if "=" not in kv:
            continue
        k, v = kv.split("=", 1)
        out[k.strip()] = v.strip()
    return out


def _load_json(path: Optional[str]) -> dict:
    if not path:
        return {}
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Override file not found: {p}")
    with p.open("r", encoding="utf-8") as f:
        return json.load(f)


def run_pipeline(
    conf_dir: str = "conf/base",
    pipeline: str = "default",
    env: str = "base",
    only: Optional[List[str]] = None,
    from_nodes: Optional[List[str]] = None,
    to_nodes: Optional[List[str]] = None,
    params_override: Optional[str] = None,
    spark_conf: Optional[List[str]] = None,
    log_dir: Optional[str] = None,
    describe: bool = False,
) -> None:
    """
    Programmatic entrypoint (CLI below calls this).
    """
    # logging first
    init_logging(log_dir or "logs", level=os.getenv("LOG_LEVEL", "INFO"), json_logs=True, app_name="sg_rml")
    run_id = datetime.utcnow().strftime("%Y%m%d%H%M%S")
    set_run_context(run_id=run_id, env=env, pipeline=pipeline)

    # Spark
    scfg = _parse_kv(spark_conf or [])
    _build_spark(app_name=f"sg_rml:{pipeline}", extra=scfg)

    log = get_logger(__name__, pipeline=pipeline)
    log.info("boot", conf_dir=conf_dir, env=env)

    hooks = [LoggingHook(), TimingHook()]
    with ProjectContext(conf_dir, env=env, hooks=hooks) as ctx:
        # optional param overrides (merged shallowly into top-level dict)
        if params_override:
            override = _load_json(params_override)
            ctx.update_parameters(override)
            log.info("parameters_overridden", keys=list(override.keys()))

        if describe:
            pl = ctx.get_pipeline(pipeline)
            print(pl.describe())
            return

        results = ctx.run(pipeline_name=pipeline, only_nodes=only, from_nodes=from_nodes, to_nodes=to_nodes)
        log.info("pipeline_done", results_keys=list(results.keys()))


def cli() -> None:
    ap = argparse.ArgumentParser(prog="sg-rml-run", description="Run a pipeline with config + hooks")
    ap.add_argument("--conf", default="conf/base", help="Config directory (contains catalog.yml, parameters.yml)")
    ap.add_argument("--pipeline", default="default", help="Pipeline package name under impl_sg_rml/pipelines/")
    ap.add_argument("--env", default="base", help="Environment label (for logging context)")
    ap.add_argument("--only", nargs="*", help="Run only these node names")
    ap.add_argument("--from", dest="from_nodes", nargs="*", help="Start from these nodes (inclusive)")
    ap.add_argument("--to", dest="to_nodes", nargs="*", help="Stop at these nodes (inclusive)")
    ap.add_argument("--params-override", help="Path to a JSON file to merge into parameters at runtime")
    ap.add_argument("--spark-conf", nargs="*", help="Extra Spark conf as key=val (repeatable)")
    ap.add_argument("--log-dir", help="Log directory (defaults to parameters.global.log_dir or ./logs)")
    ap.add_argument("--describe", action="store_true", help="Print pipeline DAG and exit")
    args = ap.parse_args()

    run_pipeline(
        conf_dir=args.conf,
        pipeline=args.pipeline,
        env=args.env,
        only=args.only,
        from_nodes=args.from_nodes,
        to_nodes=args.to_nodes,
        params_override=args.params_override,
        spark_conf=args.spark_conf,
        log_dir=args.log_dir,
        describe=args.describe,
    )


if __name__ == "__main__":
    cli()
