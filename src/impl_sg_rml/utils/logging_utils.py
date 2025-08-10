# src/impl_sg_rml/utils/logging_utils.py
from __future__ import annotations

import json
import logging
import logging.config
import os
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional
import contextvars

# ---- context (thread/task safe) ---------------------------------------------
_run_id: contextvars.ContextVar[str] = contextvars.ContextVar("_run_id", default="")
_ctx: contextvars.ContextVar[Dict[str, Any]] = contextvars.ContextVar("_ctx", default={})


def set_run_context(run_id: Optional[str] = None, **extra: Any) -> None:
    """
    Set/augment the logging context (run_id, pipeline, node, env, etc.)
    Call once at program start; update per node if you like.
    """
    if run_id is not None:
        _run_id.set(str(run_id))
    # merge with existing
    base = dict(_ctx.get())
    base.update(extra or {})
    _ctx.set(base)


class _JSONFormatter(logging.Formatter):
    """
    Minimal JSON formatter (stdlib-only) for machine-parsable logs.
    """
    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "ts": datetime.utcnow().isoformat(timespec="milliseconds") + "Z",
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        # std fields
        if record.exc_info:
            payload["exc_info"] = self.formatException(record.exc_info)
        # context fields
        if _run_id.get():
            payload["run_id"] = _run_id.get()
        payload.update(_ctx.get() or {})
        # extras passed via LoggerAdapter
        for k, v in getattr(record, "__dict__", {}).items():
            if k.startswith("_"):  # skip internals
                continue
            if k in payload or k in ("msg", "args", "name", "levelno", "levelname",
                                     "pathname", "filename", "module", "exc_info",
                                     "exc_text", "stack_info", "lineno", "funcName",
                                     "created", "msecs", "relativeCreated", "thread",
                                     "threadName", "processName", "process"):
                continue
            payload[k] = v
        return json.dumps(payload, ensure_ascii=False)


class _PlainFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        # enrich message with run_id/context for grep-able text logs
        rid = f" run_id={_run_id.get()}" if _run_id.get() else ""
        ctx = _ctx.get() or {}
        ctx_str = (" " + " ".join(f"{k}={v}" for k, v in ctx.items())) if ctx else ""
        record.msg = f"{record.getMessage()}{rid}{ctx_str}"
        return super().format(record)


# ---- setup -------------------------------------------------------------------
def init_logging(
    log_dir: str = "logs",
    level: str = "INFO",
    *,
    json_logs: bool = False,
    app_name: str = "sg_rml",
) -> None:
    """
    Configure console + daily rotating file handler.
    - json_logs=True -> JSON to file, plain text to console
    - level: DEBUG/INFO/WARN/ERROR
    """
    Path(log_dir).mkdir(parents=True, exist_ok=True)

    fmt_plain = "%(asctime)s %(levelname)s %(name)s %(message)s"
    formatter_console = {"()": _PlainFormatter, "format": fmt_plain}
    formatter_file = {"()": _JSONFormatter} if json_logs else {"()": _PlainFormatter, "format": fmt_plain}

    cfg = {
        "version": 1,
        "disable_existing_loggers": False,
        "formatters": {"console": formatter_console, "file": formatter_file},
        "handlers": {
            "console": {
                "class": "logging.StreamHandler",
                "level": level,
                "formatter": "console",
                "stream": "ext://sys.stdout",
            },
            "file": {
                "class": "logging.handlers.TimedRotatingFileHandler",
                "level": level,
                "formatter": "file",
                "filename": str(Path(log_dir) / f"{app_name}.log"),
                "when": "D",
                "backupCount": 14,  # keep 2 weeks
                "encoding": "utf-8",
            },
        },
        "root": {"level": level, "handlers": ["console", "file"]},
    }
    logging.config.dictConfig(cfg)


def get_logger(name: str, **context: Any) -> logging.LoggerAdapter:
    """
    Return a LoggerAdapter that always includes `context`
    (e.g., pipeline="e2e", node="prep", activity_id="...").
    You can update context later via adapter.extra.update(...).
    """
    base = logging.getLogger(name)
    extra = dict(_ctx.get())
    extra.update(context or {})
    return logging.LoggerAdapter(base, extra)


# ---- pipeline markers --------------------------------------------------------
def log_pipeline_start(pipeline_name: str, context) -> None:
    """
    Write a small structured marker file and an info log.
    Expects context.parameters['global']['log_dir'] if available.
    """
    log_dir = _resolve_log_dir(context)
    Path(log_dir).mkdir(parents=True, exist_ok=True)
    ts = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    payload = {
        "event": "pipeline_start",
        "pipeline": pipeline_name,
        "run_id": _run_id.get() or None,
        "env": getattr(context, "env", None),
        "ts_utc": ts,
    }
    (Path(log_dir) / f"{pipeline_name}_{ts}_start.json").write_text(json.dumps(payload, indent=2))
    get_logger(__name__, pipeline=pipeline_name).info("Pipeline started")

def log_pipeline_end(pipeline_name: str, context, results: dict) -> None:
    log_dir = _resolve_log_dir(context)
    Path(log_dir).mkdir(parents=True, exist_ok=True)
    ts = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    payload = {
        "event": "pipeline_end",
        "pipeline": pipeline_name,
        "run_id": _run_id.get() or None,
        "env": getattr(context, "env", None),
        "ts_utc": ts,
        "results_keys": list(results.keys()),
    }
    (Path(log_dir) / f"{pipeline_name}_{ts}_end.json").write_text(json.dumps(payload, indent=2))
    get_logger(__name__, pipeline=pipeline_name).info("Pipeline ended", results_keys=list(results.keys()))


def _resolve_log_dir(context) -> str:
    try:
        return context.parameters.get("global", {}).get("log_dir", "logs")
    except Exception:
        return "logs"
