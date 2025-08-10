# src/impl_sg_rml/core/decorators.py
from __future__ import annotations

import functools
import inspect
import logging
import time
from typing import Any, Callable, Dict, Optional

from pyspark.sql import SparkSession

logger = logging.getLogger(__name__)


def log_execution(fn: Callable) -> Callable:
    """
    Logs call + return (and exceptions) for a function.
    Keeps original signature and docstring.
    """
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        sig = inspect.signature(fn)
        logger.info("Calling %s%s", fn.__name__, sig)
        try:
            out = fn(*args, **kwargs)
            logger.info("%s returned", fn.__name__)
            return out
        except Exception:
            logger.exception("Exception in %s", fn.__name__)
            raise
    return wrapper


def time_execution(fn: Callable) -> Callable:
    """Times a function and logs the duration."""
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        t0 = time.time()
        result = fn(*args, **kwargs)
        dt = time.time() - t0
        logger.info("%s executed in %.4fs", fn.__name__, dt)
        return result
    return wrapper


def retry(max_attempts: int = 3, delay: float = 1.0, backoff: float = 1.0) -> Callable:
    """
    Retry a function on exception with optional backoff.

    Args:
        max_attempts: max tries before raising
        delay: initial sleep in seconds
        backoff: multiplier applied after each failure (>=1.0)
    """
    def deco(fn: Callable) -> Callable:
        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            tries, wait = 0, delay
            while True:
                try:
                    return fn(*args, **kwargs)
                except Exception:
                    tries += 1
                    if tries >= max_attempts:
                        logger.exception("%s failed after %d attempts", fn.__name__, tries)
                        raise
                    logger.warning("Attempt %d failed for %s. Retrying in %.2fs...",
                                   tries, fn.__name__, wait)
                    time.sleep(max(0.0, wait))
                    wait *= max(1.0, backoff)
        return wrapper
    return deco


def validate_inputs(validators: Dict[str, Callable[[Any], bool]]) -> Callable:
    """
    Validate selected call arguments by name with boolean validators.

    Example:
        @validate_inputs({"limit": lambda x: x > 0})
        def fetch(limit: int): ...
    """
    def deco(fn: Callable) -> Callable:
        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            bound = inspect.signature(fn).bind_partial(*args, **kwargs)
            bound.apply_defaults()
            for k, check in validators.items():
                if k in bound.arguments and not check(bound.arguments[k]):
                    raise ValueError(f"Invalid value for '{k}': {bound.arguments[k]}")
            return fn(*args, **kwargs)
        return wrapper
    return deco


def deprecated(message: Optional[str] = None) -> Callable:
    """Marks a function as deprecated and logs a warning on each call."""
    def deco(fn: Callable) -> Callable:
        warn = f"Call to deprecated function {fn.__name__}."
        if message:
            warn += f" {message}"
        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            logger.warning(warn)
            return fn(*args, **kwargs)
        return wrapper
    return deco


def get_spark(fn: Callable) -> Callable:
    """
    Injects a SparkSession into the function as keyword arg `spark`
    if not already provided.
    """
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        if "spark" not in kwargs or kwargs["spark"] is None:
            kwargs["spark"] = SparkSession.builder.getOrCreate()
        return fn(*args, **kwargs)
    return wrapper
