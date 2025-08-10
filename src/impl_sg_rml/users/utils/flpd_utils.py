# src/impl_sg_rml/users/utils/flpd_utils.py
from __future__ import annotations

import json
import logging
import math
import os
from dataclasses import dataclass
from datetime import datetime, date
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from dateutil.relativedelta import relativedelta

try:
    # Optional import – only needed for Spark save path
    from pyspark.sql import SparkSession
    from pyspark.sql.types import StructType, StructField, StringType, DoubleType
    _SPARK_AVAILABLE = True
except Exception:  # pragma: no cover - optional
    _SPARK_AVAILABLE = False

logger = logging.getLogger(__name__)


# ---------------------------
# Exceptions
# ---------------------------
class DataLoadingError(Exception):
    """Raised when one or more configured input files cannot be loaded."""


# ---------------------------
# Helpers
# ---------------------------
def month_end(d: date) -> date:
    """Return month end for a given date (YYY-MM-DD -> last day of month)."""
    first_next = (d.replace(day=1) + relativedelta(months=1))
    return first_next - relativedelta(days=1)


def compute_date_difference(later: date, earlier: date, unit: str = "months") -> int:
    """Whole-month or whole-year difference between two dates."""
    rd = relativedelta(later, earlier)
    if unit == "months":
        return rd.years * 12 + rd.months
    if unit == "years":
        return rd.years
    raise ValueError("unit must be 'months' or 'years'")


def safe_get(dct: Dict[str, Any], key: str, default: Any = None):
    return dct[key] if key in dct and dct[key] is not None else default


# ---------------------------
# Model configuration schema hints
# ---------------------------
@dataclass
class ModelConfig:
    """Minimal strongly-typed view over a loosely structured configuration blob.

    The actual model configuration (formulas, parameters, mappings, etc.)
    is provided via a nested dict. We expose a few convenience accessors used
    throughout the computations, while preserving the full dictionary under
    `config` for advanced/portfolio-specific settings.
    """
    config: Dict[str, Any]

    @property
    def pool_map(self) -> Dict[str, Any]:
        return safe_get(self.config, "pool_map", {})

    @property
    def formulas(self) -> Dict[str, Dict[str, Any]]:
        """A dict keyed by portfolio -> formula set (per variable)."""
        return safe_get(self.config, "formulas", {})

    @property
    def udf_params(self) -> Dict[str, Any]:
        return safe_get(self.config, "udf_parameters", {})

    @property
    def min_pd(self) -> float:
        return float(safe_get(self.config, "min_pd", 1e-6))

    @property
    def max_pd(self) -> float:
        return float(safe_get(self.config, "max_pd", 0.999999))

    @property
    def bayern(self) -> Dict[str, Any]:
        """Bayern scaling configuration (min_pd, max_pd, weights…)."""
        return safe_get(self.config, "bayern", {})

    def for_portfolio(self, portfolio: str) -> Dict[str, Any]:
        return safe_get(self.config, portfolio, {})


# ---------------------------
# FLPD main class
# ---------------------------
class FLPD:
    """Forward-Looking PD engine (IFRS 9 style) with pandas core and optional Spark output.

    This class follows the structure in your screenshots:
      - __init__: bind configs, inputs, and a target portfolio
      - load_data & prepare_data: read from files and align dates/features
      - compute_forward_looking_pd: apply change formulas & projections
      - interpolate_pd: linearly interpolate PD out to maturity horizon
      - bayesian_scaling/apply_bayesian_scaler: apply scaling
      - calculate_marginal_pd: convert cumulative to marginal PDs
      - transform_report: reshape for reporting
      - save_data / save_data_spark: persist outputs

    Notes:
      • Input data is kept flexible. The class expects "mev_data" (macro / drivers)
        and "pd_data" (base / scaled PD aggregates) with columns referenced by the
        configuration’s formula variables and keys (see examples in docstrings).
      • All heavy math is vectorized with pandas/numpy.
    """

    # ---- construction --------------------------------------------------------
    def __init__(
        self,
        config: Dict[str, Any],
        model_config: Dict[str, Any],
        mev_data: Optional[pd.DataFrame] = None,
        pd_data: Optional[pd.DataFrame] = None,
        portfolio: Optional[str] = None,
    ) -> None:
        """
        Args:
            config: Runtime config (paths, reporting month, input/output definitions).
            model_config: Calculation config (formulas, parameters, mappings).
            mev_data: Optional preloaded macro/driver DataFrame.
            pd_data: Optional preloaded pool/base PD DataFrame.
            portfolio: Portfolio identifier (used to pick formula set, outputs, etc.).
        """
        self.config = config
        self.model_cfg = ModelConfig(model_config)
        self.portfolio = portfolio or safe_get(config, "portfolio", "DEFAULT")

        # file-based inputs (if not provided as DataFrames)
        # expected keys in config["inputs"]: {"mev": "/path/mev.xlsx", "pd": "/path/pd.xlsx", …}
        self.input_files: Dict[str, str] = safe_get(config, "inputs", {})

        # core dataframes
        self.mev_raw: Optional[pd.DataFrame] = mev_data
        self.pd_raw: Optional[pd.DataFrame] = pd_data

        # workspace / intermediate / outputs
        self.prepared: Optional[pd.DataFrame] = None
        self.forward_pd_port: Optional[pd.DataFrame] = None
        self.interpolated_pd_port: Optional[pd.DataFrame] = None
        self.bayern_scaled_pd_port: Optional[pd.DataFrame] = None
        self.marginal_pd: Optional[pd.DataFrame] = None
        self.report_df: Optional[pd.DataFrame] = None

        # time controls
        rep_month_str = safe_get(config, "reporting_month") or safe_get(config, "reporting_date")
        if not rep_month_str:
            raise ValueError("config must include 'reporting_month' (YYYY-MM)")

        # normalize to date at month end
        self.reporting_month: date = month_end(datetime.strptime(rep_month_str, "%Y-%m").date())

        self.workout_period_months: int = int(safe_get(config, "workout_period_months", 12))
        self.max_maturity_year: int = self._get_max_maturity_year(model_config)

        # output locations (local)
        self.output_dir = Path(safe_get(config, "output_dir", "data/outputs")).resolve()
        self.output_dir.mkdir(parents=True, exist_ok=True)

        logger.info(
            "FLPD initialized | portfolio=%s, reporting_month=%s, max_maturity_year=%d",
            self.portfolio, self.reporting_month, self.max_maturity_year
        )

    # ---- configuration helpers ----------------------------------------------
    @staticmethod
    def _get_max_maturity_year(model_cfg: Dict[str, Any]) -> int:
        """Compute maximum maturity year from model config (max across portfolios)."""
        candidates: List[int] = []
        for val in model_cfg.values():
            if isinstance(val, dict) and "max_maturity_year" in val:
                try:
                    candidates.append(int(val["max_maturity_year"]))
                except Exception:
                    pass
        if not candidates:
            raise ValueError("No 'max_maturity_year' found in model configuration.")
        return max(candidates)

    # ---- IO ------------------------------------------------------------------
    def load_data(self) -> None:
        """Load inputs from configured paths if not already provided."""
        errors: List[str] = []

        if self.mev_raw is None:
            mev_path = safe_get(self.input_files, "mev")
            try:
                self.mev_raw = self._read_any(mev_path)
                logger.info("Loaded MEV data: %s", mev_path)
            except Exception as e:
                errors.append(f"MEV: {mev_path} -> {e}")

        if self.pd_raw is None:
            pd_path = safe_get(self.input_files, "pd")
            try:
                self.pd_raw = self._read_any(pd_path)
                logger.info("Loaded PD data: %s", pd_path)
            except Exception as e:
                errors.append(f"PD: {pd_path} -> {e}")

        if errors:
            raise DataLoadingError(" | ".join(errors))

    @staticmethod
    def _read_any(path: Optional[str]) -> pd.DataFrame:
        if not path:
            raise FileNotFoundError("Path not specified")
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(str(p))
        if p.suffix.lower() in {".csv"}:
            return pd.read_csv(p)
        if p.suffix.lower() in {".parquet"}:
            return pd.read_parquet(p)
        if p.suffix.lower() in {".xlsx", ".xls"}:
            return pd.read_excel(p)
        if p.suffix.lower() in {".json"}:
            return pd.read_json(p)
        raise ValueError(f"Unsupported file extension: {p.suffix}")

    # ---- preparation ---------------------------------------------------------
    def prepare_data(self) -> pd.DataFrame:
        """Align & enrich MEV and PD datasets for the selected portfolio.

        Expected columns (example – can be adapted via config mappings):
          MEV:  'date' (YYYY-MM-DD), feature columns referenced in formulas
          PD :  'portfolio', 'pool_id', 'nominal_pd' (or base PD), optional 'avg_ifrs9_pd'
        """
        if self.mev_raw is None or self.pd_raw is None:
            self.load_data()

        df_mev = self.mev_raw.copy()
        df_pd = self.pd_raw.copy()

        # Normalize dates to month-end and compute months_to_reporting for cohort logic
        date_col = safe_get(self.config, "mev_date_col", "date")
        df_mev[date_col] = pd.to_datetime(df_mev[date_col]).dt.date
        df_mev["date"] = df_mev[date_col].apply(month_end)
        df_mev["months_to_reporting"] = df_mev["date"].apply(
            lambda d: compute_date_difference(self.reporting_month, d, "months")
        )

        # Optional quarterly filter (as seen in screenshots)
        quarter = safe_get(self.config, "filter_quarter")  # e.g. 3 for Mar/Jun/Sep/Dec
        if quarter:
            df_mev["quarter_month"] = pd.DatetimeIndex(pd.to_datetime(df_mev["date"])).month % 3
            df_mev = df_mev.loc[df_mev["quarter_month"] == (quarter % 3)].drop(columns=["quarter_month"])

        # Filter PD for the portfolio
        portfolio_col = safe_get(self.config, "pd_portfolio_col", "portfolio")
        df_pd = df_pd.loc[df_pd[portfolio_col] == self.portfolio].copy()

        # Ensure a nominal/base PD column exists
        base_pd_col = safe_get(self.config, "pd_base_col", "nominal_pd")
        if base_pd_col not in df_pd.columns:
            # fallback: try avg_ifrs9_pd or similar if present
            fallback = safe_get(self.config, "pd_base_fallback", "avg_ifrs9_pd")
            if fallback in df_pd.columns:
                df_pd[base_pd_col] = df_pd[fallback]
            else:
                raise KeyError(f"Base PD column '{base_pd_col}' not found in PD data.")

        # Keep minimal PD table
        keep_pd_cols = [portfolio_col, safe_get(self.config, "pd_pool_col", "pool_id"), base_pd_col]
        keep_pd_cols = [c for c in keep_pd_cols if c in df_pd.columns]
        df_pd = df_pd[keep_pd_cols].rename(columns={base_pd_col: "base_pd"})

        # Join strategy depends on modeling – here we keep them separate and later aggregate at portfolio level.
        self.prepared = df_mev
        logger.info("Prepared data: mev_rows=%d, pd_rows=%d", len(df_mev), len(df_pd))
        # Keep PD aggregated at portfolio level (simple mean/weighted mean configurable)
        self._pd_by_portfolio = df_pd.groupby(portfolio_col, as_index=False)["base_pd"].mean()
        return self.prepared

    # ---- forward looking PD --------------------------------------------------
    def compute_forward_looking_pd(self) -> pd.DataFrame:
        """Apply change formulas over MEV to derive forward-looking PD series at portfolio level.

        The model_config['formulas'][portfolio] is expected to be:
          {
            "variables": {
               "delta": {"formula": "intercept + beta1 * var1 + beta2 * var2", "params": {...}},
               "scale":  {"formula": "...", "params": {...}},
               ...
            }
          }

        You can pre- or post-scale nominal/base PD; this implementation creates a
        'flpd_port' series by applying a change (delta) then clamping to [min_pd, max_pd].
        """
        if self.prepared is None:
            self.prepare_data()

        df = self.prepared.copy()
        formulas = self.model_cfg.formulas.get(self.portfolio, {}).get("variables", {})
        if not formulas:
            raise ValueError(f"No formulas configured for portfolio '{self.portfolio}'")

        # Evaluate each variable formula safely
        for var_name, spec in formulas.items():
            formula: str = spec.get("formula", "").strip()
            params: Dict[str, float] = safe_get(spec, "params", {})
            if not formula:
                raise ValueError(f"Missing formula for variable '{var_name}'")

            # Build a safe namespace: only numpy math + columns + params allowed
            env = {"np": np, "math": math}
            env.update({c: df[c].values for c in df.columns if c != var_name})
            env.update(params)
            try:
                df[var_name] = pd.Series(eval(formula, {"__builtins__": {}}, env), index=df.index)
            except Exception as e:
                raise ValueError(f"Error evaluating formula for '{var_name}': {e}") from e

        # Combine with base PD (portfolio level)
        base_pd = float(self._pd_by_portfolio.loc[self._pd_by_portfolio[self.config.get("pd_portfolio_col", "portfolio")] == self.portfolio, "base_pd"].iloc[0])

        # A simple construction: forward PD = clamp(base_pd + delta, min_pd, max_pd)
        min_pd = self.model_cfg.min_pd
        max_pd = self.model_cfg.max_pd
        if "delta" not in df.columns:
            raise KeyError("Derived variable 'delta' not present (check formulas).")
        df["flpd_port"] = (base_pd + df["delta"]).clip(lower=min_pd, upper=max_pd)

        self.forward_pd_port = df[["date", "flpd_port"]].copy()
        logger.info("Computed forward PD for %s: rows=%d", self.portfolio, len(self.forward_pd_port))
        return self.forward_pd_port

    # ---- interpolation across years to maturity -----------------------------
    def interpolate_pd(self) -> pd.DataFrame:
        """Interpolate FLPD across 1..max_maturity_year using linear interpolation per year.

        Strategy:
          • For each reporting date row, treat 'flpd_port' as the anchor for year 1.
          • Create yearly points 1..Y (Y=max_maturity_year) by repeating / linear blending if a
            separate path is desired. Here we keep it simple: same FLPD across years, and allow
            an optional slope via config (e.g., increase per year).
        """
        if self.forward_pd_port is None:
            self.compute_forward_looking_pd()

        df = self.forward_pd_port.copy()
        slope = float(safe_get(self.config, "interpolation_slope_per_year", 0.0))

        out_rows: List[Dict[str, Any]] = []
        for _, r in df.iterrows():
            for year in range(1, self.max_maturity_year + 1):
                val = float(r["flpd_port"]) + slope * (year - 1)
                val = float(np.clip(val, self.model_cfg.min_pd, self.model_cfg.max_pd))
                out_rows.append(
                    {
                        "portfolio": self.portfolio,
                        "as_of": r["date"],
                        "year": int(year),
                        "cum_pd": val,
                    }
                )

        self.interpolated_pd_port = pd.DataFrame(out_rows)
        logger.info(
            "Interpolated PD: rows=%d, horizon=%d years",
            len(self.interpolated_pd_port),
            self.max_maturity_year,
        )
        return self.interpolated_pd_port

    # ---- Bayesian scaling ----------------------------------------------------
    def bayesian_scaling(self) -> pd.DataFrame:
        """Apply a simple Bayesian scaling to the interpolated cumulative PD curve.

        Config example (model_config['bayern']):
          {
            "min_pd": 1e-6,
            "max_pd": 0.2,
            "weight": 0.5,         # blend weight of nominal vs stress (0..1)
            "stress_add": 0.02     # stress uplift to blend
          }
        """
        if self.interpolated_pd_port is None:
            self.interpolate_pd()

        df = self.interpolated_pd_port.copy()
        b = self.model_cfg.bayern
        weight = float(safe_get(b, "weight", 0.5))
        stress_add = float(safe_get(b, "stress_add", 0.0))

        df["stress_pd"] = (df["cum_pd"] + stress_add).clip(self.model_cfg.min_pd, self.model_cfg.max_pd)
        df["pool_pd"] = df["cum_pd"]
        df["cnt_wgt_pd"] = df["cum_pd"]  # placeholder – if you have counts, replace accordingly

        df["adj_pd"] = df.apply(
            lambda x: self.apply_bayesian_scaler(
                cnt_wgt_pd=float(x["cnt_wgt_pd"]),
                stress_pd=float(x["stress_pd"]),
                pool_pd=float(x["pool_pd"]),
                weight=weight,
            ),
            axis=1,
        )
        self.bayern_scaled_pd_port = df.drop(columns=["cnt_wgt_pd"]).rename(columns={"adj_pd": "bayern_pd"})
        logger.info("Applied Bayesian scaling: rows=%d", len(self.bayern_scaled_pd_port))
        return self.bayern_scaled_pd_port

    @staticmethod
    def apply_bayesian_scaler(cnt_wgt_pd: float, stress_pd: float, pool_pd: float, weight: float = 0.5) -> float:
        """Blend stress and pool PD with a count-weighted term (simple convex combo)."""
        # Simple scheme (you can replace with your strict formula):
        # adjusted = w * stress + (1 - w) * pool; then blend with cnt weight
        base = weight * stress_pd + (1.0 - weight) * pool_pd
        out = 0.5 * base + 0.5 * cnt_wgt_pd
        return float(np.clip(out, 1e-9, 0.999999))

    # ---- Marginal PD ---------------------------------------------------------
    def calculate_marginal_pd(self) -> pd.DataFrame:
        """Convert cumulative PD to marginal PD by year.

        mpd_1   = cum_pd_1
        mpd_y   = cum_pd_y - cum_pd_(y-1) * (1 - mpd_(y-1))^0  (approx); here we use:
        mpd_y   = 1 - (1 - cum_pd_y) / (1 - cum_pd_(y-1))
        """
        if self.bayern_scaled_pd_port is None:
            self.bayesian_scaling()

        df = self.bayern_scaled_pd_port.copy()
        df.sort_values(["as_of", "year"], inplace=True)

        def _marginals(grp: pd.DataFrame) -> pd.DataFrame:
            grp = grp.copy()
            grp["marg_pd"] = np.nan
            prev = None
            for idx, r in grp.iterrows():
                c = float(r["bayern_pd"])
                if prev is None:
                    m = c
                else:
                    # guard for domain errors
                    denom = max(1e-9, (1.0 - prev))
                    m = 1.0 - (1.0 - c) / denom
                grp.at[idx, "marg_pd"] = float(np.clip(m, 1e-9, 0.999999))
                prev = c
            return grp

        out = df.groupby(["portfolio", "as_of"], group_keys=False).apply(_marginals).reset_index(drop=True)
        self.marginal_pd = out
        logger.info("Calculated marginal PDs: rows=%d", len(self.marginal_pd))
        return self.marginal_pd

    # ---- Reporting transform -------------------------------------------------
    def transform_report(self) -> pd.DataFrame:
        """Produce a report-ready DataFrame with standard columns."""
        if self.marginal_pd is None:
            self.calculate_marginal_pd()

        df = self.marginal_pd.copy()
        df["POSITION_DATE"] = pd.to_datetime(df["as_of"]).dt.date
        df["LOCATION"] = safe_get(self.config, "location", "GLOBAL")
        df["PRODUCT_GROUP"] = safe_get(self.config, "product_group", self.portfolio)
        df["PERIOD"] = df["year"].astype(int)
        df["SCENARIO"] = safe_get(self.config, "scenario", "BASE")

        cols = [
            "POSITION_DATE",
            "LOCATION",
            "PRODUCT_GROUP",
            "portfolio",
            "SCENARIO",
            "PERIOD",
            "bayern_pd",
            "marg_pd",
        ]
        keep = [c for c in cols if c in df.columns]
        self.report_df = df[keep].copy()
        logger.info("Transformed to report shape: rows=%d", len(self.report_df))
        return self.report_df

    # ---- Saving --------------------------------------------------------------
    def save_data(self) -> Dict[str, str]:
        """Save all outputs to local filesystem; returns map of output labels to paths."""
        outputs = {}
        self.transform_report()

        timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        base = self.output_dir / f"{self.portfolio}_{timestamp}"
        base.mkdir(parents=True, exist_ok=True)

        def _save(df: pd.DataFrame, name: str) -> str:
            path = base / f"{name}.parquet"
            df.to_parquet(path, index=False)
            logger.info("Saved %s -> %s", name, path)
            return str(path)

        if self.forward_pd_port is not None:
            outputs["forward_pd"] = _save(self.forward_pd_port, "forward_pd")
        if self.interpolated_pd_port is not None:
            outputs["interpolated_pd"] = _save(self.interpolated_pd_port, "interpolated_pd")
        if self.bayern_scaled_pd_port is not None:
            outputs["bayern_scaled_pd"] = _save(self.bayern_scaled_pd_port, "bayern_scaled_pd")
        if self.marginal_pd is not None:
            outputs["marginal_pd"] = _save(self.marginal_pd, "marginal_pd")
        if self.report_df is not None:
            outputs["report"] = _save(self.report_df, "flpd_report")

        # success marker
        success = base / "_SUCCESS"
        success.write_text(json.dumps({"portfolio": self.portfolio, "ts": timestamp}))
        outputs["_SUCCESS"] = str(success)

        return outputs

    def save_data_spark(self, spark: Optional["SparkSession"]) -> Dict[str, str]:
        """Save outputs as Spark Parquet, partitioned by (portfolio, timestamp).

        Requires pyspark at runtime. If Spark is not available, raises RuntimeError.
        """
        if not _SPARK_AVAILABLE:
            raise RuntimeError("pyspark is not available in this environment")

        from pyspark.sql import functions as F  # lazy import

        self.transform_report()

        ts = datetime.now().strftime("%Y-%m-%d")
        out_dir = self.output_dir / "spark" / self.portfolio
        out_dir.mkdir(parents=True, exist_ok=True)

        written: Dict[str, str] = {}
        def _to_spark_and_write(pdf: pd.DataFrame, name: str) -> str:
            sdf = spark.createDataFrame(pdf)
            (sdf
             .withColumn("portfolio", F.lit(self.portfolio))
             .withColumn("timestamp", F.lit(ts))
             .write.mode("overwrite")  # idempotent per run/portfolio
             .partitionBy("portfolio", "timestamp")
             .parquet(str(out_dir / name)))
            p = str(out_dir / name)
            logger.info("Spark wrote %s -> %s", name, p)
            return p

        if self.forward_pd_port is not None:
            written["forward_pd"] = _to_spark_and_write(self.forward_pd_port, "forward_pd")
        if self.interpolated_pd_port is not None:
            written["interpolated_pd"] = _to_spark_and_write(self.interpolated_pd_port, "interpolated_pd")
        if self.bayern_scaled_pd_port is not None:
            written["bayern_scaled_pd"] = _to_spark_and_write(self.bayern_scaled_pd_port, "bayern_scaled_pd")
        if self.marginal_pd is not None:
            written["marginal_pd"] = _to_spark_and_write(self.marginal_pd, "marginal_pd")
        if self.report_df is not None:
            written["report"] = _to_spark_and_write(self.report_df, "flpd_report")

        # success flag with a fixed schema for downstream consistency
        schema = StructType([
            StructField("portfolio", StringType(), False),
            StructField("timestamp", StringType(), False),
            StructField("status", StringType(), False),
        ])
        success_pdf = pd.DataFrame(
            [{"portfolio": self.portfolio, "timestamp": ts, "status": "SUCCESS"}]
        )
        spark.createDataFrame(success_pdf, schema=schema) \
            .write.mode("overwrite") \
            .partitionBy("portfolio", "timestamp") \
            .parquet(str(out_dir / "_SUCCESS"))

        written["_SUCCESS"] = str(out_dir / "_SUCCESS")
        return written


# ---------------------------
# Example CLI usage (optional)
# ---------------------------
if __name__ == "__main__":  # pragma: no cover
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    # Minimal demo configuration (replace paths & configs with your real ones)
    cfg = {
        "reporting_month": "2025-06",
        "portfolio": "RetailLoans",
        "inputs": {
            # Provide small test files or inject DataFrames in code
            # "mev": "data/mev.csv",
            # "pd": "data/base_pd.csv",
        },
        "output_dir": "data/out/flpd",
        "mev_date_col": "date",
        "pd_portfolio_col": "portfolio",
        "pd_pool_col": "pool_id",
        "pd_base_col": "nominal_pd",
        "filter_quarter": None,  # set 3 for quarter alignment like in screenshots
        "location": "SG",
        "product_group": "Retail",
        "scenario": "BASE",
        "interpolation_slope_per_year": 0.0,
    }

    model_cfg = {
        "max_maturity_year": 5,  # also present in per-portfolio sections in your real config
        "formulas": {
            "RetailLoans": {
                "variables": {
                    # Very simple illustrative change – replace with your calibrated model
                    "delta": {
                        "formula": "0.0 + 0.3 * unempr + 0.1 * gdp_gap",
                        "params": {},
                    }
                }
            }
        },
        "min_pd": 1e-6,
        "max_pd": 0.20,
        "bayern": {"weight": 0.5, "stress_add": 0.01},
        "RetailLoans": {"max_maturity_year": 5},
    }

    # Tiny in-memory demo inputs
    mev_demo = pd.DataFrame({
        "date": pd.date_range("2024-01-01", periods=6, freq="MS").strftime("%Y-%m-%d"),
        "unempr": [3.1, 3.2, 3.3, 3.2, 3.1, 3.0],
        "gdp_gap": [0.0, -0.1, -0.2, -0.1, 0.0, 0.1],
    })
    pd_demo = pd.DataFrame({
        "portfolio": ["RetailLoans"] * 3,
        "pool_id": [1, 2, 3],
        "nominal_pd": [0.015, 0.018, 0.017],
    })

    flpd = FLPD(cfg, model_cfg, mev_demo, pd_demo, portfolio="RetailLoans")
    flpd.prepare_data()
    flpd.compute_forward_looking_pd()
    flpd.interpolate_pd()
    flpd.bayesian_scaling()
    flpd.calculate_marginal_pd()
    out_local = flpd.save_data()
    print(json.dumps(out_local, indent=2))

    if _SPARK_AVAILABLE:
        spark = SparkSession.builder.appName("FLPD_Demo").getOrCreate()
        out_spark = flpd.save_data_spark(spark)
        print(json.dumps(out_spark, indent=2))
        spark.stop()
