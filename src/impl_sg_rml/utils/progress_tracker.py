# utils/progress_tracker.py
"""
Progress tracking utilities for pipelines and nodes.

Features
--------
- Per-pipeline and per-node timing, status and error capture
- Thread-safe (can be used with ParallelRunner)
- Structured JSONL event log (easy to ship to ELK/Splunk/BigQuery)
- Optional tqdm progress bars (auto-disabled if not available or not a TTY)
- Simple API:
      tracker.start_pipeline(name, params)
      tracker.start_node(node_name, inputs, outputs)
      tracker.end_node(node_name, results)
      tracker.end_pipeline(name, success=True)
      tracker.error(scope='node'|'pipeline', name, exc)

You can also use the context helpers:
      with tracker.track_pipeline("my_pipe", params):
          with tracker.track_node("feature_eng", inputs=["raw"], outputs=["feat"]):
              ...

"""

from __future__ import annotations

import json
import logging
import os
import sys
import time
from contextlib import contextmanager
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

try:
    # tqdm is optional; we’ll noop if it isn’t present or stdout isn’t a TTY
    from tqdm import tqdm as _tqdm  # type: ignore
except Exception:  # pragma: no cover
    _tqdm = None  # type: ignore


# --------------------------------------------------------------------------------------
# Models
# --------------------------------------------------------------------------------------
def _utcnow_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class NodeRun:
    name: str
    start_time: float = field(default_factory=time.perf_counter)
    end_time: Optional[float] = None
    status: str = "running"  # running|succeeded|failed|skipped
    inputs: List[str] = field(default_factory=list)
    outputs: List[str] = field(default_factory=list)
    error: Optional[str] = None

    def duration(self) -> Optional[float]:
        if self.end_time is None:
            return None
        return self.end_time - self.start_time


@dataclass
class PipelineRun:
    name: str
    parameters: Dict[str, Any] = field(default_factory=dict)
    start_time: float = field(default_factory=time.perf_counter)
    end_time: Optional[float] = None
    status: str = "running"  # running|succeeded|failed
    error: Optional[str] = None
    nodes: Dict[str, NodeRun] = field(default_factory=dict)

    def duration(self) -> Optional[float]:
        if self.end_time is None:
            return None
        return self.end_time - self.start_time


# --------------------------------------------------------------------------------------
# Tracker
# --------------------------------------------------------------------------------------
class ProgressTracker:
    """
    Thread-safe progress tracker that emits JSONL events and (optionally) tqdm bars.
    """

    def __init__(
        self,
        log_dir: str | Path = "logs",
        jsonl_filename: str = "progress.jsonl",
        enable_tqdm: Optional[bool] = None,
    ) -> None:
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.jsonl_path = self.log_dir / jsonl_filename
        self._lock = Lock()

        if enable_tqdm is None:
            enable_tqdm = (_tqdm is not None) and sys.stdout.isatty()
        self._use_tqdm = bool(enable_tqdm)
        self._bars: Dict[str, Any] = {}

        self._pipeline: Optional[PipelineRun] = None

        # create file upfront so tail -f works
        if not self.jsonl_path.exists():
            self.jsonl_path.touch()

        logger.debug("ProgressTracker initialized: log_dir=%s, jsonl=%s, tqdm=%s",
                     self.log_dir, self.jsonl_path, self._use_tqdm)

    # ------------------------------- JSONL emit ---------------------------------------
    def _emit(self, event: Dict[str, Any]) -> None:
        event.setdefault("ts", _utcnow_iso())
        with self._lock:
            with self.jsonl_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(event, ensure_ascii=False) + "\n")

    # ------------------------------- Pipeline -----------------------------------------
    def start_pipeline(self, name: str, parameters: Optional[Dict[str, Any]] = None) -> None:
        with self._lock:
            self._pipeline = PipelineRun(name=name, parameters=parameters or {})
        self._emit({"type": "pipeline_start", "name": name, "parameters": parameters or {}})
        logger.info("Pipeline %s started", name)

    def end_pipeline(self, name: Optional[str] = None, success: bool = True, error: Optional[str] = None) -> None:
        with self._lock:
            if self._pipeline is None:
                return
            if name and self._pipeline.name != name:
                logger.warning("end_pipeline called with mismatched name: %s", name)
            self._pipeline.status = "succeeded" if success else "failed"
            self._pipeline.error = error
            self._pipeline.end_time = time.perf_counter()
            dur = self._pipeline.duration()
            pipe_name = self._pipeline.name
        self._emit({"type": "pipeline_end", "name": pipe_name, "success": success, "error": error, "duration_sec": dur})
        logger.info("Pipeline %s %s in %.2fs", pipe_name, "succeeded" if success else "failed", dur or -1)

        # close any bars
        for b in list(self._bars.values()):
            try:
                b.close()
            except Exception:
                pass
        self._bars.clear()

    # ------------------------------- Node ---------------------------------------------
    def start_node(self, node_name: str, inputs: Optional[List[str]] = None, outputs: Optional[List[str]] = None) -> None:
        with self._lock:
            if self._pipeline is None:
                raise RuntimeError("start_node called before start_pipeline")
            nr = NodeRun(name=node_name, inputs=inputs or [], outputs=outputs or [])
            self._pipeline.nodes[node_name] = nr
        self._emit({"type": "node_start", "pipeline": self._pipeline.name, "node": node_name,
                    "inputs": inputs or [], "outputs": outputs or []})
        logger.info("Node %s started", node_name)

        if self._use_tqdm and node_name not in self._bars:
            self._bars[node_name] = _tqdm(total=1, position=len(self._bars), leave=False, desc=node_name)

    def end_node(self, node_name: str, results: Optional[Dict[str, Any]] = None, status: str = "succeeded") -> None:
        with self._lock:
            if self._pipeline is None or node_name not in self._pipeline.nodes:
                logger.warning("end_node called for unknown node %s", node_name)
                return
            nr = self._pipeline.nodes[node_name]
            nr.status = status
            nr.end_time = time.perf_counter()
            dur = nr.duration()
        self._emit({"type": "node_end", "pipeline": self._pipeline.name, "node": node_name,
                    "status": status, "duration_sec": dur, "results": results or {}})
        logger.info("Node %s %s in %.2fs", node_name, status, dur or -1)

        bar = self._bars.get(node_name)
        if bar:
            try:
                bar.update(1)
                bar.close()
            except Exception:
                pass
            finally:
                self._bars.pop(node_name, None)

    def skip_node(self, node_name: str, reason: str = "") -> None:
        self.end_node(node_name, results={"reason": reason}, status="skipped")

    def error(self, scope: str, name: str, exc: BaseException) -> None:
        payload = {
            "type": f"{scope}_error",
            "name": name,
            "error": repr(exc),
        }
        if scope == "node":
            self.end_node(name, results={"error": repr(exc)}, status="failed")
        elif scope == "pipeline":
            self.end_pipeline(success=False, error=repr(exc))
        self._emit(payload)
        logger.exception("%s error in %s: %s", scope.capitalize(), name, exc)

    # ------------------------------- Summaries ----------------------------------------
    def summary(self) -> Dict[str, Any]:
        with self._lock:
            if not self._pipeline:
                return {}
            pipe = self._pipeline
            data = asdict(pipe)
            # replace times with durations for readability
            data["duration_sec"] = pipe.duration()
            data.pop("start_time", None)
            data.pop("end_time", None)
            for n in data["nodes"].values():
                st = n.pop("start_time", None)
                et = n.pop("end_time", None)
                n["duration_sec"] = (et - st) if (st is not None and et is not None) else None
            return data

    # ------------------------------- Context helpers ----------------------------------
    @contextmanager
    def track_pipeline(self, name: str, parameters: Optional[Dict[str, Any]] = None):
        self.start_pipeline(name, parameters)
        try:
            yield self
            self.end_pipeline(success=True)
        except BaseException as e:  # noqa: BLE001
            self.error("pipeline", name, e)
            raise

    @contextmanager
    def track_node(self, node_name: str, inputs: Optional[List[str]] = None, outputs: Optional[List[str]] = None):
        self.start_node(node_name, inputs, outputs)
        try:
            yield self
            self.end_node(node_name, status="succeeded")
        except BaseException as e:  # noqa: BLE001
            self.error("node", node_name, e)
            raise


# --------------------------------------------------------------------------------------
# Minimal CLI for ad-hoc use
# --------------------------------------------------------------------------------------
if __name__ == "__main__":
    # tiny demo: python utils/progress_tracker.py
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    tr = ProgressTracker(log_dir=os.environ.get("LOG_DIR", "logs"))
    with tr.track_pipeline("demo", {"param_a": 1}):
        with tr.track_node("extract_raw", inputs=["src"], outputs=["raw"]):
            time.sleep(0.2)
        with tr.track_node("transform", inputs=["raw"], outputs=["curated"]):
            time.sleep(0.4)
        with tr.track_node("train_model", inputs=["curated"], outputs=["model"]):
            time.sleep(0.3)
    print(json.dumps(tr.summary(), indent=2))
