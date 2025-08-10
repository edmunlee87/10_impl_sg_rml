# src/impl_sg_rml/core/context.py

from __future__ import annotations

from typing import Dict, Any, Optional, List, Union, Set
from pathlib import Path
from pyspark.sql import SparkSession
import os
import importlib
import logging
import shutil

from impl_sg_rml.io.data_catalog import DataCatalog
from impl_sg_rml.core.runner import SequentialRunner, ParallelRunner
from impl_sg_rml.core.decorators import get_spark
from impl_sg_rml.core.pipeline import Pipeline
from impl_sg_rml.core.udf import AbstractUDF
from impl_sg_rml.utils.config_loader import load_config
from impl_sg_rml.utils.logging_utils import setup_hook_logging

logger = logging.getLogger(__name__)


class ProjectContext:
    """
    Central class for managing the project's execution context.

    This class is responsible for loading configurations, initializing the
    data catalog, managing parameters, and executing pipelines.
    """

    # ---------- lifecycle ----------

    def __init__(self, config_path: str, env: str = "base", hooks: Optional[List[Any]] = None) -> None:
        """
        Initialize the ProjectContext.

        Args:
            config_path: Path to the configuration directory (contains `conf/<env>`).
            env:        Environment folder name under `conf/` to use. Defaults to 'base'.
            hooks:      Optional list of hook instances to trigger around runs.
        """
        self.config_path = Path(config_path)
        self.env = env
        self.hooks = hooks or []

        if not self.config_path.exists():
            raise FileNotFoundError(f"Configuration path does not exist: {self.config_path}")

        # load configs
        self.config_dir = self.config_path / env
        self._raw_catalog_cfg = load_config(str(self.config_dir / "catalog.yml"))
        self._raw_params_cfg = load_config(str(self.config_dir / "parameters.yml"))

        # initialize helpers
        self.catalog = self._initialize_catalog()
        self.parameters: Dict[str, Any] = self._load_parameters()
        self.runner = self._initialize_runner()

        # UDFs
        self.udfs: Dict[str, AbstractUDF] = self._load_udfs()
        self._register_udfs()

        # logging dir
        log_dir = self.parameters.get("global", {}).get("log_dir", "logs")
        setup_hook_logging(log_dir)
        logger.info("ProjectContext initialized (env=%s)", self.env)

    # ---------- boot helpers ----------

    def _initialize_catalog(self) -> DataCatalog:
        """Create a DataCatalog from the YAML config already loaded."""
        try:
            return DataCatalog(config_path=str(self.config_dir / "catalog.yml"))
        except Exception as e:
            logger.exception("Failed to initialize DataCatalog: %s", e)
            raise ValueError(f"Failed to initialize DataCatalog: {e}")

    def _load_parameters(self) -> Dict[str, Any]:
        """Return the parameter dictionary."""
        try:
            return self._raw_params_cfg or {}
        except Exception as e:
            logger.exception("Failed to load parameters: %s", e)
            raise ValueError(f"Failed to load parameters: {e}")

    def _initialize_runner(self) -> Union[SequentialRunner, ParallelRunner]:
        """Create runner from parameters (SequentialRunner by default)."""
        try:
            runner_cfg = self.parameters.get("runner", {}) or {}
            rtype = runner_cfg.get("type", "SequentialRunner")
            if rtype == "ParallelRunner":
                return ParallelRunner(max_workers=runner_cfg.get("max_workers"))
            return SequentialRunner()
        except Exception as e:
            logger.exception("Failed to initialize runner: %s", e)
            raise ValueError(f"Failed to initialize runner: {e}")

    # ---------- UDF handling ----------

    def _load_udfs(self) -> Dict[str, AbstractUDF]:
        """
        Dynamically import UDF classes from `impl_sg_rml.utils.udf` package if it exists.
        A UDF module must expose a subclass of AbstractUDF.
        """
        udfs: Dict[str, AbstractUDF] = {}

        # expected folder: src/impl_sg_rml/utils/udf/*.py
        try:
            base_pkg = "impl_sg_rml.utils.udf"
            pkg_spec = importlib.util.find_spec(base_pkg)
            if not pkg_spec or not pkg_spec.submodule_search_locations:
                return udfs  # optional package; nothing to load

            udf_dir = Path(list(pkg_spec.submodule_search_locations)[0])
            for file in os.listdir(udf_dir):
                if not (file.endswith(".py") and file != "__init__.py"):
                    continue
                module_name = f"{base_pkg}.{file[:-3]}"
                module = importlib.import_module(module_name)

                # pick the first AbstractUDF subclass instance
                for _, obj in module.__dict__.items():
                    if isinstance(obj, type) and issubclass(obj, AbstractUDF) and obj is not AbstractUDF:
                        instance = obj()
                        udfs[instance.name] = instance
            if udfs:
                logger.info("Loaded %d UDF(s): %s", len(udfs), ", ".join(udfs.keys()))
        except Exception as e:
            logger.exception("Error loading UDFs: %s", e)
            raise

        return udfs

    @get_spark
    def _register_udfs(self, spark: SparkSession) -> None:
        """Register loaded UDFs to Spark (no-op if none exist)."""
        for udf in self.udfs.values():
            udf.register(spark)
        if self.udfs:
            logger.info("Registered %d UDF(s) with Spark", len(self.udfs))

    # ---------- hooks ----------

    def _run_hooks(self, method_name: str, **kwargs) -> None:
        for hook in self.hooks:
            method = getattr(hook, method_name, None)
            if callable(method):
                try:
                    method(self, **kwargs)
                except Exception:
                    logger.exception("Error executing hook '%s.%s'", hook.__class__.__name__, method_name)

    # ---------- pipeline orchestration ----------

    def run(
        self,
        pipeline_name: str,
        only_nodes: Optional[List[str]] = None,
        from_nodes: Optional[List[str]] = None,
        to_nodes: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """
        Run a specified pipeline.

        Args:
            pipeline_name: name under `impl_sg_rml/pipelines/{pipeline_name}/pipeline.py`
            only_nodes:    if provided, run only these named nodes
            from_nodes:    start from these nodes
            to_nodes:      stop at these nodes
        """
        try:
            pipeline = self.get_pipeline(pipeline_name)

            if only_nodes:
                pipeline = pipeline.only_nodes(only_nodes)
            if from_nodes:
                pipeline = pipeline.from_inputs(from_nodes)
            if to_nodes:
                pipeline = pipeline.to_outputs(to_nodes)

            self._run_hooks("before_pipeline_run", pipeline_name=pipeline_name)
            results = self.runner.run(pipeline, self.catalog, self.parameters)
            self._run_hooks("after_pipeline_run", pipeline_name=pipeline_name, results=results)
            return results
        except Exception as e:
            self._run_hooks("on_pipeline_error", pipeline_name=pipeline_name, exception=e)
            logger.exception("Failed to run pipeline '%s': %s", pipeline_name, e)
            raise

    def get_pipeline(self, name: str) -> Pipeline:
        """
        Dynamically import a pipeline factory `create_pipeline()` from
        `impl_sg_rml.pipelines.<name>.pipeline`.
        """
        try:
            module = importlib.import_module(f"impl_sg_rml.pipelines.{name}.pipeline")
        except ImportError as e:
            logger.error("Error importing pipeline '%s': %s", name, e)
            raise ImportError(f"Pipeline '{name}' not found") from e

        try:
            factory = getattr(module, "create_pipeline")
        except AttributeError as e:
            logger.error("Pipeline '%s' is missing create_pipeline()", name)
            raise AttributeError(f"Pipeline '{name}' must expose create_pipeline()") from e

        pipeline = factory()
        if not isinstance(pipeline, Pipeline):
            raise TypeError(f"create_pipeline() in '{name}' must return a Pipeline")
        return pipeline

    # ---------- maintenance ----------

    def reload_catalog(self) -> None:
        """Reload catalog file from disk (useful if YAML changed)."""
        self.catalog = self._initialize_catalog()
        logger.info("DataCatalog reloaded")

    def update_parameters(self, new_params: Dict[str, Any]) -> None:
        """In-place update of parameters."""
        self.parameters.update(new_params)
        logger.info("Parameters updated")

    # ---------- context manager ----------

    def __enter__(self) -> "ProjectContext":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        # place for any cleanup if required later
        pass

    def __exit__(self, exc_type, exc, tb) -> None:
        """Clean up resources when context manager exits."""
        try:
            # Get Spark session if it exists
            spark = SparkSession.getActiveSession()
            if spark:
                logger.info("Stopping Spark session")
                spark.stop()
                
            # Clear any temp data
            if hasattr(self, '_temp_dir'):
                logger.info("Cleaning up temporary files")
                shutil.rmtree(self._temp_dir, ignore_errors=True)
                
            logger.info("ProjectContext cleanup completed")
        except Exception as e:
            logger.warning("Error during context cleanup: %s", str(e))

    def get_pipeline(self, name: str) -> Pipeline:
        """Get pipeline with dependency validation."""
        pipeline = super().get_pipeline(name)
        
        # Validate all dataset dependencies exist in catalog
        missing: Set[str] = set()
        for node in pipeline.nodes:
            for dataset in node.inputs:
                if not self.catalog.exists(dataset):
                    missing.add(dataset)
                    
        if missing:
            raise ValueError(
                f"Pipeline '{name}' has missing dependencies: {sorted(missing)}\n"
                "These datasets must be configured in catalog.yml"
            )
            
        return pipeline

    @staticmethod
    def deep_update(base: Dict, update: Dict) -> None:
        """
        Recursively update a dict.
        
        Args:
            base: Base dictionary to update
            update: Dictionary with updates to apply
        """
        for k, v in update.items():
            if isinstance(v, dict) and k in base and isinstance(base[k], dict):
                ProjectContext.deep_update(base[k], v)
            else:
                base[k] = v

    def override_parameters(self, overrides: Dict[str, Any], validate: bool = True) -> None:
        """Override parameters with validation."""
        # Deep merge overrides using the static method
        self.deep_update(self.parameters, overrides)
        
        if validate:
            self._validate_config()
        
        # Re-initialize components that depend on parameters
        self.runner = self._initialize_runner()
        logger.info("Parameters overridden and components reinitialized")
                
# --------- example (manual run) ---------
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    with ProjectContext("conf", env="base") as ctx:
        res = ctx.run("default")
        print({k: (str(type(v)) if v is not None else None) for k, v in res.items()})
