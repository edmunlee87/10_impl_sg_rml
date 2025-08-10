# src/impl_sg_rml/users/utils/mev_trans.py
from __future__ import annotations

import logging
from typing import Any, Dict, List, Union, Optional

import numpy as np
import pandas as pd

from impl_sg_rml.io.data_catalog import DataCatalog  # your catalog class

logger = logging.getLogger(__name__)


class MevTrans:
    """
    Handle MEV (Macro Economic Variable) transformations.

    Loads MEV data via the project's DataCatalog, validates configuration,
    applies requested transformations (lags and differences), and persists
    the transformed frame back to the catalog.

    Parameters expected in `params["MEV"]` (keys are case-insensitive; several
    aliases are accepted for compatibility with earlier drafts):

        - scenario: str                                   # scenario name to filter
        - scenario_var / scenarvar / scenariovar: str     # column with scenario label
        - date_col / datevar: str                         # date column name
        - input / dataset / input_dataset / mev_input: str
            Name of input dataset in DataCatalog (pandas DataFrame)
        - output / output_dataset / mev_transformed: str
            Name of output dataset in DataCatalog
        - lag_periods: Dict[str, int]                     # {column -> months to lag}
        - diff_periods: Dict[str, int]                    # {column -> periods to diff}
    """

    # --------------------------- lifecycle ---------------------------------

    def __init__(self, catalog: DataCatalog, params: Dict[str, Any]) -> None:
        self.catalog = catalog
        self.params = params or {}

        self._cfg = self._normalize_cfg(self.params.get("MEV", {}))
        self._validate_params(self._cfg)

        self.scenario: str = self._cfg["scenario"]
        self.scenario_col: str = self._cfg["scenario_col"]
        self.date_col: str = self._cfg["date_col"]
        self.input_name: str = self._cfg["input_dataset"]
        self.output_name: str = self._cfg["output_dataset"]
        self.lag_periods: Dict[str, int] = self._cfg.get("lag_periods", {})
        self.diff_periods: Dict[str, int] = self._cfg.get("diff_periods", {})

        self._raw: Optional[pd.DataFrame] = None
        self._mev_cols: List[str] = []
        self._out: Optional[pd.DataFrame] = None

    # --------------------------- config helpers ----------------------------

    @staticmethod
    def _normalize_cfg(cfg: Dict[str, Any]) -> Dict[str, Any]:
        """Accept multiple aliases and produce a canonical config dict."""
        # pull helpers that look up keys with aliases
        def pick(d: Dict[str, Any], *keys: str, default: Any = None):
            for k in keys:
                if k in d:
                    return d[k]
            return default

        return {
            "scenario": pick(cfg, "scenario"),
            "scenario_col": pick(cfg, "scenario_var", "scenarvar", "scenariovar"),
            "date_col": pick(cfg, "date_col", "datevar"),
            "input_dataset": pick(cfg, "input", "dataset", "input_dataset", "mev_input", "mev_dataset"),
            "output_dataset": pick(cfg, "output", "output_dataset", "mev_transformed", "mev_output"),
            "lag_periods": cfg.get("lag_periods", {}),
            "diff_periods": cfg.get("diff_periods", {}),
        }

    @staticmethod
    def _validate_params(cfg: Dict[str, Any]) -> None:
        required = ["scenario", "scenario_col", "date_col", "input_dataset", "output_dataset"]
        missing = [k for k in required if not cfg.get(k)]
        if missing:
            raise ValueError(f"Missing required MEV config keys: {missing}")

        # ensure mapping types are proper
        for mkey in ("lag_periods", "diff_periods"):
            if cfg.get(mkey) is not None and not isinstance(cfg[mkey], dict):
                raise ValueError(f"`{mkey}` must be a dict of {{column: periods}}, got {type(cfg[mkey]).__name__}")

    # --------------------------- data IO -----------------------------------

    def load_data(self) -> None:
        """Load the MEV dataset from the catalog and basic cleanups."""
        logger.info("Loading MEV dataset: %s", self.input_name)
        df: pd.DataFrame = self.catalog.load(self.input_name)

        # basic checks
        for col in (self.date_col, self.scenario_col):
            if col not in df.columns:
                raise KeyError(f"Required column `{col}` not found in MEV dataset")

        # ensure date is datetime
        if not np.issubdtype(df[self.date_col].dtype, np.datetime64):
            df[self.date_col] = pd.to_datetime(df[self.date_col], errors="coerce")

        # filter scenario
        before = len(df)
        df = df[df[self.scenario_col] == self.scenario].copy()
        logger.info("Filtered scenario '%s': %d -> %d rows", self.scenario, before, len(df))

        # sort by date to make shift/diff deterministic
        df.sort_values(self.date_col, inplace=True, kind="mergesort")
        df.reset_index(drop=True, inplace=True)

        # remember numeric MEV columns (exclude id columns)
        self._raw = df
        self._mev_cols = self._identify_mev_columns(df)

        non_numeric = [c for c in self._mev_cols if not pd.api.types.is_numeric_dtype(df[c])]
        if non_numeric:
            logger.warning("MEV columns contain non-numeric data: %s", non_numeric)
            # coerce to numeric where possible
            for c in non_numeric:
                df[c] = pd.to_numeric(df[c], errors="coerce")

    @staticmethod
    def _identify_mev_columns(df: pd.DataFrame) -> List[str]:
        """Heuristic: all non-id columns except the date & scenario column are MEV."""
        # caller will pass correct date/scenario later – detect here from typical names as fallback
        id_like = {"scenario", "scenario_name", "scenario_id"}
        return [c for c in df.columns if c not in id_like]

    # --------------------------- transformations ---------------------------

    def apply_transformations(self) -> None:
        """Apply lag and diff transformations and store the result in self._out."""
        if self._raw is None:
            raise RuntimeError("Call load_data() before apply_transformations()")

        df = self._raw.copy()

        # enforce date index to make shift/diff intent clear
        df.set_index(self.date_col, inplace=True)

        # 1) Lags
        for col, lag in (self.lag_periods or {}).items():
            if col not in df.columns:
                logger.warning("Lag requested for missing column '%s' – skipping", col)
                continue
            if not isinstance(lag, int) or lag == 0:
                logger.warning("Lag period for '%s' must be a non-zero int, got %r – skipping", col, lag)
                continue

            new_name = f"{col}_L{lag}"
            logger.debug("Applying lag: %s -> %s (%s periods)", col, new_name, lag)
            df[new_name] = df[col].shift(lag)

        # 2) Differences
        for col, periods in (self.diff_periods or {}).items():
            if col not in df.columns:
                logger.warning("Diff requested for missing column '%s' – skipping", col)
                continue
            if not isinstance(periods, int) or periods <= 0:
                logger.warning("Diff periods for '%s' must be a positive int, got %r – skipping", col, periods)
                continue

            new_name = f"{col}_D{periods}"
            logger.debug("Applying diff: %s -> %s (periods=%s)", col, new_name, periods)
            df[new_name] = df[col].diff(periods)

        # restore index as column
        df.reset_index(inplace=True)
        self._out = df

    # --------------------------- persist -----------------------------------

    def save_transformed(self) -> None:
        """Save the transformed MEV dataframe to the catalog."""
        if self._out is None:
            raise RuntimeError("No transformed data to save. Call apply_transformations() first.")
        logger.info("Saving transformed MEV dataset: %s", self.output_name)
        self.catalog.save(self.output_name, self._out)

    # --------------------------- pipeline API ------------------------------

    def process(self) -> pd.DataFrame:
        """One-shot execution: load -> transform -> save; returns transformed frame."""
        self.load_data()
        self.apply_transformations()
        self.save_transformed()
        logger.info("MEV transformation complete (scenario=%s)", self.scenario)
        return self._out.copy()  # type: ignore[return-value]


# --------------------------- example usage ---------------------------------
if __name__ == "__main__":
    # Minimal runnable example (expects your DataCatalog to be properly configured)
    logging.basicConfig(level=logging.INFO)

    # Build/point to your catalog config file here if needed
    # catalog = DataCatalog("path/to/data_catalog.yml")
    # For illustration we assume an already-initialized catalog:
    raise SystemExit(
        "This module is intended to be imported and used by pipelines. "
        "Instantiate MevTrans(catalog, params) and call .process()."
    )
