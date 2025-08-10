# src/impl_sg_rml/core/hooks.py
from __future__ import annotations

from abc import ABC, abstractmethod
from time import time
from typing import Any, Dict, Optional, List
import psutil
import logging  
import pandas as pd
from datetime import datetime
from dataclasses import dataclass

from impl_sg_rml.core.context import ProjectContext
from impl_sg_rml.core.pipeline import Node, Pipeline
from impl_sg_rml.utils.logging_utils import log_pipeline_start, log_pipeline_end

logger = logging.getLogger(__name__)


class Hook(ABC):
    """Hook interface for pipeline lifecycle events."""
    @abstractmethod
    def before_pipeline_run(self, context: ProjectContext, pipeline_name: str) -> None: ...
    @abstractmethod
    def after_pipeline_run(self, context: ProjectContext, pipeline_name: str, results: Dict[str, Any]) -> None: ...
    @abstractmethod
    def on_node_start(self, context: ProjectContext, node_name: str) -> None: ...
    @abstractmethod
    def on_node_finish(self, context: ProjectContext, node_name: str, outputs: Dict[str, Any]) -> None: ...
    @abstractmethod
    def on_pipeline_error(self, context: ProjectContext, pipeline_name: str, exception: Exception) -> None: ...


class LoggingHook(Hook):
    """Writes structured start/end markers and per-node messages."""
    def __init__(self, plogger: Optional[logging.Logger] = None) -> None:
        self.plogger = plogger or logging.getLogger("hooks")

    def before_pipeline_run(self, context: ProjectContext, pipeline_name: str) -> None:
        log_pipeline_start(pipeline_name, context)
        self.plogger.info("Starting pipeline %s", pipeline_name)

    def after_pipeline_run(self, context: ProjectContext, pipeline_name: str, results: Dict[str, Any]) -> None:
        self.plogger.info("Finished pipeline %s (outputs=%s)", pipeline_name, list(results.keys()))
        log_pipeline_end(pipeline_name, context, results)

    def on_node_start(self, context: ProjectContext, node_name: str) -> None:
        self.plogger.info("Starting node %s", node_name)

    def on_node_finish(self, context: ProjectContext, node_name: str, outputs: Dict[str, Any]) -> None:
        self.plogger.info("Finished node %s (outputs=%s)", node_name, list(outputs.keys()))

    def on_pipeline_error(self, context: ProjectContext, pipeline_name: str, exception: Exception) -> None:
        self.plogger.exception("Pipeline %s error: %s", pipeline_name, exception)


class TimingHook(Hook):
    """Captures wall-clock durations for pipeline and nodes."""
    def __init__(self) -> None:
        self._pl_start: Optional[float] = None
        self._node_starts: Dict[str, float] = {}

    def before_pipeline_run(self, context: ProjectContext, pipeline_name: str) -> None:
        self._pl_start = time()

    def after_pipeline_run(self, context: ProjectContext, pipeline_name: str, results: Dict[str, Any]) -> None:
        dur = time() - (self._pl_start or time())
        logger.info("Pipeline %s completed in %.2fs", pipeline_name, dur)

    def on_node_start(self, context: ProjectContext, node_name: str) -> None:
        self._node_starts[node_name] = time()

    def on_node_finish(self, context: ProjectContext, node_name: str, outputs: Dict[str, Any]) -> None:
        start = self._node_starts.pop(node_name, None)
        if start is not None:
            logger.info("Node %s completed in %.2fs", node_name, time() - start)

    def on_pipeline_error(self, context: ProjectContext, pipeline_name: str, exception: Exception) -> None:
        if self._pl_start is not None:
            logger.error("Pipeline %s failed after %.2fs", pipeline_name, time() - self._pl_start)


class DataValidationHook(Hook):
    """
    Example hook stub to plug in dataframe checks.
    (Keep minimal pre-enhancement; you can wire your utils/data_validation here.)
    """
    def before_pipeline_run(self, context: ProjectContext, pipeline_name: str) -> None:
        pass

    def after_pipeline_run(self, context: ProjectContext, pipeline_name: str, results: Dict[str, Any]) -> None:
        pass

    def on_node_start(self, context: ProjectContext, node_name: str) -> None:
        pass

    def on_node_finish(self, context: ProjectContext, node_name: str, outputs: Dict[str, Any]) -> None:
        # place for simple shape/schema assertions
        pass

    def on_pipeline_error(self, context: ProjectContext, pipeline_name: str, exception: Exception) -> None:
        logger.error("Validation hook noticed error in %s: %s", pipeline_name, exception)


class MemoryProfilingHook(Hook):
    """Memory profiling hook with detailed metrics collection."""
    
    def __init__(self, output_path: Optional[str] = None):
        self.output_path = output_path or "memory_profile.csv"
        self.metrics: List[Dict[str, Any]] = []
        self._process = psutil.Process()

    def _capture_memory(self, event: str, name: str) -> None:
        memory_info = self._process.memory_info()
        self.metrics.append({
            "timestamp": datetime.now(),
            "event": event,
            "name": name,
            "rss_mb": memory_info.rss / 1024 / 1024,
            "vms_mb": memory_info.vms / 1024 / 1024,
        })

    def before_pipeline_run(self, context: ProjectContext, pipeline_name: str) -> None:
        self._capture_memory("pipeline_start", pipeline_name)

    def after_pipeline_run(self, context: ProjectContext, pipeline_name: str, results: Dict[str, Any]) -> None:
        self._capture_memory("pipeline_end", pipeline_name)
        # Save metrics at pipeline end
        pd.DataFrame(self.metrics).to_csv(self.output_path, index=False)
        logger.info(f"Memory profile saved to {self.output_path}")

    def on_node_start(self, context: ProjectContext, node_name: str) -> None:
        self._capture_memory("node_start", node_name)

    def on_node_finish(self, context: ProjectContext, node_name: str, outputs: Dict[str, Any]) -> None:
        self._capture_memory("node_end", node_name)

    def on_pipeline_error(self, context: ProjectContext, pipeline_name: str, exception: Exception) -> None:
        logger.debug("[mem] error %s: %s", pipeline_name, exception)

@dataclass
class MetricEvent:
    timestamp: datetime
    pipeline: str
    node: Optional[str]
    event_type: str
    duration_ms: Optional[float] = None
    memory_mb: Optional[float] = None
    error: Optional[str] = None

class MetricsHook(Hook):
    """Collects comprehensive metrics about pipeline execution."""
    
    def __init__(self):
        self.events: List[MetricEvent] = []
        self._start_times: Dict[str, datetime] = {}
        self._process = psutil.Process()

    def _record_event(self, pipeline: str, node: Optional[str], event_type: str, error: Optional[str] = None) -> None:
        memory = self._process.memory_info().rss / 1024 / 1024
        start = self._start_times.get(f"{pipeline}_{node}" if node else pipeline)
        duration = None
        if start and event_type.endswith("_end"):
            duration = (datetime.now() - start).total_seconds() * 1000

        self.events.append(MetricEvent(
            timestamp=datetime.now(),
            pipeline=pipeline,
            node=node,
            event_type=event_type,
            duration_ms=duration,
            memory_mb=memory,
            error=error
        ))

    def before_pipeline_run(self, context: ProjectContext, pipeline_name: str) -> None:
        self._start_times[pipeline_name] = datetime.now()
        self._record_event(pipeline_name, None, "pipeline_start")

    def after_pipeline_run(self, context: ProjectContext, pipeline_name: str, results: Dict[str, Any]) -> None:
        self._record_event(pipeline_name, None, "pipeline_end")
        # Save metrics
        self._save_metrics(pipeline_name)

    def _save_metrics(self, pipeline_name: str) -> None:
        metrics_df = pd.DataFrame([vars(e) for e in self.events])
        metrics_df.to_csv(f"metrics_{pipeline_name}.csv", index=False)
        logger.info(f"Metrics saved for pipeline {pipeline_name}")