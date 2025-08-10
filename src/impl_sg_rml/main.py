# impl_sg_rml/main.py
"""
CLI entrypoint for running and visualizing pipelines.

Examples
--------
Run a pipeline:
    python -m impl_sg_rml.main --pipeline data_prep --config conf_base --env dev

Run only selected nodes:
    python -m impl_sg_rml.main --pipeline data_prep --only-nodes featurize,train

Generate a static DAG image:
    python -m impl_sg_rml.main --pipeline data_prep --dag-png ./logs/data_prep_dag.png --no-run

Launch the web visualizer (à la kedro-viz):
    python -m impl_sg_rml.main --pipeline data_prep --viz --no-run
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import List, Optional

from impl_sg_rml.core.context import ProjectContext
from impl_sg_rml.utils.logging_utils import setup_logger, setup_hook_logging
from impl_sg_rml.utils.pipeline_visualizer_web import launch_visualizer
from impl_sg_rml.utils.pipeline_run import render_pipeline_graph
from impl_sg_rml import settings


def _csv_list(value: Optional[str]) -> Optional[List[str]]:
    if not value:
        return None
    return [v.strip() for v in value.split(",") if v.strip()]


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Run or visualize impl_sg_rml pipelines")
    p.add_argument("--pipeline", required=True, help="Pipeline name to run or visualize")
    p.add_argument("--config", default=str(settings.DEFAULT_CONFIG_DIR), help="Path to configuration directory")
    p.add_argument("--env", default=settings.DEFAULT_ENV, help="Configuration environment (e.g. base/dev/prod)")
    p.add_argument("--only-nodes", type=str, default="", help="Comma-separated list of nodes to run only")
    p.add_argument("--from-nodes", type=str, default="", help="Start pipeline from these nodes (comma-separated)")
    p.add_argument("--to-nodes", type=str, default="", help="Stop pipeline at these nodes (comma-separated)")
    p.add_argument("--parallel", action="store_true", help="Execute with ParallelRunner (if configured)")
    p.add_argument("--max-workers", type=int, default=None, help="Max workers when parallel is on")
    p.add_argument("--no-run", action="store_true", help="Do not execute; use with --viz or --dag-png")
    p.add_argument("--viz", action="store_true", help="Launch interactive web visualizer")
    p.add_argument("--viz-host", default=settings.VIZ_HOST, help="Visualizer host")
    p.add_argument("--viz-port", type=int, default=settings.VIZ_PORT, help="Visualizer port")
    p.add_argument("--dag-png", default=None, help="If set, write a static PNG of the DAG to this path")
    p.add_argument("--log-level", default=settings.LOG_LEVEL, help="Logging level (INFO/DEBUG/...)")
    return p


def main(argv: Optional[List[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)

    # logging
    setup_logger(name="impl_sg_rml", level=getattr(logging, str(args.log_level).upper(), logging.INFO))
    setup_hook_logging(settings.HOOK_LOG_DIR)

    only_nodes = _csv_list(args.only_nodes)
    from_nodes = _csv_list(args.from_nodes)
    to_nodes = _csv_list(args.to_nodes)

    # context creation & (optional) run/visualize
    config_dir = Path(args.config)

    with ProjectContext(config_path=config_dir, env=args.env) as ctx:
        # choose runner style (override via CLI)
        if args.parallel and ctx.parameters.get("runner", {}).get("type") != "ParallelRunner":
            # allow forcing parallel at runtime
            ctx.parameters.setdefault("runner", {})["type"] = "ParallelRunner"
            if args.max_workers is not None:
                ctx.parameters["runner"]["max_workers"] = args.max_workers

        # resolve pipeline object (even if we don't run)
        pipeline = ctx.get_pipeline(args.pipeline)

        # static image output
        if args.dag_png:
            out = Path(args.dag_png)
            out.parent.mkdir(parents=True, exist_ok=True)
            render_pipeline_graph(pipeline, output_path=out)
            logging.getLogger(__name__).info("DAG image written to %s", out)

        # interactive visualizer
        if args.viz:
            launch_visualizer(pipeline, host=args.viz_host, port=args.viz_port, context=ctx)
            # if --no-run, we exit after visualizer stops
            if args.no_run:
                return 0

        # run the pipeline unless suppressed
        if not args.no_run:
            results = ctx.run(
                pipeline_name=args.pipeline,
                only_nodes=only_nodes,
                from_nodes=from_nodes,
                to_nodes=to_nodes,
            )
            print(json.dumps({"pipeline": args.pipeline, "results": list(results.keys())}, indent=2))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
