# src/impl_sg_rml/core/runner.py
from __future__ import annotations

from abc import ABC, abstractmethod
from concurrent.futures import ThreadPoolExecutor, Future
from typing import Callable, Dict, Any, Optional, List, Set
import logging

from impl_sg_rml.core.pipeline import Pipeline, Node
from impl_sg_rml.io.data_catalog import DataCatalog

logger = logging.getLogger(__name__)


OnNodeStart = Optional[Callable[[str], None]]
OnNodeFinish = Optional[Callable[[str, Dict[str, Any]], None]]


class AbstractRunner(ABC):
    @abstractmethod
    def run(
        self,
        pipeline: Pipeline,
        catalog: DataCatalog,
        parameters: Dict[str, Any],
        on_node_start: OnNodeStart = None,
        on_node_finish: OnNodeFinish = None,
    ) -> Dict[str, Any]:
        ...


class SequentialRunner(AbstractRunner):
    """Executes nodes in topological order, one at a time."""

    def run(
        self,
        pipeline: Pipeline,
        catalog: DataCatalog,
        parameters: Dict[str, Any],
        on_node_start: OnNodeStart = None,
        on_node_finish: OnNodeFinish = None,
    ) -> Dict[str, Any]:
        logger.info("Starting sequential pipeline execution")
        results: Dict[str, Any] = {}

        for node_name in list(pipeline.graph.nodes()):
            node: Node = pipeline.graph.nodes[node_name]["node"]
            try:
                if on_node_start:
                    on_node_start(node.name)
                node_results = node.run(catalog, parameters)
                results.update(node_results)
                if on_node_finish:
                    on_node_finish(node.name, node_results)
            except Exception as e:
                logger.exception("Node '%s' failed: %s", node.name, e)
                raise

        logger.info("Sequential pipeline execution completed")
        return results


class ParallelRunner(AbstractRunner):
    """
    Executes independent nodes concurrently.
    - Respects dependencies using the pipeline DAG.
    - Fail-fast: cancels outstanding work on first error.
    """

    def __init__(self, max_workers: Optional[int] = None):
        self.max_workers = max_workers

    def run(
        self,
        pipeline: Pipeline,
        catalog: DataCatalog,
        parameters: Dict[str, Any],
        on_node_start: OnNodeStart = None,
        on_node_finish: OnNodeFinish = None,
    ) -> Dict[str, Any]:
        logger.info("Starting parallel pipeline execution (max_workers=%s)", self.max_workers)
        results: Dict[str, Any] = {}
        completed: Set[str] = set()
        in_flight: Dict[str, Future] = {}

        # quick accessors
        preds = {n: set(pipeline.graph.predecessors(n)) for n in pipeline.graph.nodes()}

        with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
            try:
                while len(completed) < len(pipeline.graph.nodes()):
                    # submit all nodes whose predecessors are done and not yet submitted
                    for n in pipeline.graph.nodes():
                        if n in completed or n in in_flight:
                            continue
                        if preds[n].issubset(completed):
                            node: Node = pipeline.graph.nodes[n]["node"]
                            if on_node_start:
                                on_node_start(node.name)
                            in_flight[n] = pool.submit(node.run, catalog, parameters)

                    # collect any finished tasks
                    done_names: List[str] = []
                    for name, fut in list(in_flight.items()):
                        if fut.done():
                            done_names.append(name)
                            try:
                                node_results = fut.result()
                                results.update(node_results)
                                if on_node_finish:
                                    on_node_finish(name, node_results)
                                completed.add(name)
                            except Exception as e:
                                logger.exception("Node '%s' failed: %s", name, e)
                                # cancel remaining work (fail-fast)
                                for other in in_flight.values():
                                    if not other.done():
                                        other.cancel()
                                raise

                            del in_flight[name]

                    # If nothing is ready and nothing finished, avoid tight loop
                    if not done_names and not any(
                        preds[n].issubset(completed) and n not in in_flight for n in pipeline.graph.nodes()
                    ):
                        # Deadlock safety: if the DAG had a hidden cycle (shouldn't happen),
                        # this prevents infinite spin.
                        if len(completed) < len(pipeline.graph.nodes()) and not in_flight:
                            raise RuntimeError("No runnable nodes found; check for cycles or missing outputs.")
            finally:
                # executor context will shutdown here
                pass

        logger.info("Parallel pipeline execution completed")
        return results


def create_default_runner(config: Dict[str, Any] | None = None) -> AbstractRunner:
    cfg = config or {}
    kind = cfg.get("type", "SequentialRunner")
    if kind == "ParallelRunner":
        return ParallelRunner(max_workers=cfg.get("max_workers"))
    return SequentialRunner()
