# src/impl_sg_rml/io/connectors.py
from __future__ import annotations

from typing import Any, Dict, Optional
import logging

import pandas as pd
import pymysql
from sqlalchemy import create_engine
from pyspark.sql import SparkSession, DataFrame as SparkDataFrame

logger = logging.getLogger(__name__)


class MariaDBConnector:
    """
    Minimal MariaDB connector.

    Features:
      - connect()/disconnect() managing both a raw pymysql connection and a SQLAlchemy engine
      - execute_query()  -> pandas.DataFrame
      - execute_query_spark() -> Spark DataFrame via JDBC
      - insert_dataframe() -> write pandas DataFrame to a table (if_exists=replace/append)

    Expected config keys:
      host, port, database, username, password
    """

    def __init__(self, config: Dict[str, Any]) -> None:
        self.config = dict(config)
        self._conn: Optional[pymysql.connections.Connection] = None
        self._engine = None

    # ---------- lifecycle ----------

    def connect(self) -> None:
        """Open both a raw connection and a SQLAlchemy engine."""
        if self._conn is not None:
            return
        try:
            self._conn = pymysql.connect(
                host=self.config["host"],
                port=int(self.config["port"]),
                database=self.config["database"],
                user=self.config["username"],
                password=self.config["password"],
            )
            uri = (
                f"mysql+pymysql://{self.config['username']}:{self.config['password']}"
                f"@{self.config['host']}:{self.config['port']}/{self.config['database']}"
            )
            self._engine = create_engine(uri, pool_pre_ping=True)
            logger.info("MariaDB connection established")
        except Exception as e:
            logger.exception("Error connecting to MariaDB: %s", e)
            raise

    def disconnect(self) -> None:
        """Close both resources if open."""
        try:
            if self._conn is not None:
                self._conn.close()
                self._conn = None
            if self._engine is not None:
                self._engine.dispose()
                self._engine = None
        finally:
            logger.info("MariaDB connection closed")

    # ---------- pandas API ----------

    def execute_query(self, query: str) -> pd.DataFrame:
        """
        Execute SQL and return a pandas DataFrame.
        """
        if self._conn is None:
            self.connect()
        try:
            return pd.read_sql(query, self._conn)
        except Exception as e:
            logger.exception("Error executing query via pandas: %s", e)
            raise

    def insert_dataframe(self, df: pd.DataFrame, table_name: str, if_exists: str = "replace") -> None:
        """
        Insert a pandas DataFrame to a MariaDB table using SQLAlchemy.
        """
        if self._engine is None:
            self.connect()
        try:
            df.to_sql(table_name, self._engine, if_exists=if_exists, index=False)
            logger.info("Inserted DataFrame into %s (rows=%d, if_exists=%s)", table_name, len(df), if_exists)
        except Exception as e:
            logger.exception("Error inserting DataFrame into %s: %s", table_name, e)
            raise

    # ---------- Spark API ----------

    def execute_query_spark(self, query: str, spark: Optional[SparkSession] = None) -> SparkDataFrame:
        """
        Execute SQL and return a Spark DataFrame using JDBC.
        """
        spark = spark or SparkSession.builder.getOrCreate()
        url = f"jdbc:mysql://{self.config['host']}:{self.config['port']}/{self.config['database']}"
        try:
            return (
                spark.read.format("jdbc")
                .option("url", url)
                .option("query", query)
                .option("user", self.config["username"])
                .option("password", self.config["password"])
                .option("driver", "com.mysql.cj.jdbc.Driver")
                .load()
            )
        except Exception as e:
            logger.exception("Error executing Spark JDBC query: %s", e)
            raise
