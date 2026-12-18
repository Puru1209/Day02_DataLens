"""
core/ingestion.py
Resilient Data Ingestion, Schema Profiling, and Sandboxed DuckDB SQL Engine for DataLens.
Supports: Live HTTP URL fetching (with streaming size guard), multi-format uploads
(CSV/TSV/Parquet/JSON), encoding/delimiter auto-detection, and read-only SQL analytics.
"""

import csv
import io
import os
import re
from typing import Any, Dict, List, Tuple
from urllib.parse import urlparse

import duckdb
import numpy as np
import pandas as pd
import requests


SAMPLE_DATASETS: Dict[str, str] = {
    "Titanic (Classic Messy Dataset)": "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/titanic.csv",
    "Palmer Penguins (Biological Data)": "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/penguins.csv",
    "Restaurant Tips (Grouped & A/B)": "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/tips.csv",
}

ENCODINGS_TO_TRY: Tuple[str, ...] = ("utf-8-sig", "utf-8", "latin-1", "cp1252")
CANDIDATE_DELIMITERS: str = ",;\t|"

# Defense-in-depth regex blocking write, DDL, extension, and filesystem keywords in user SQL
FORBIDDEN_SQL_PATTERN = re.compile(
    r"\b(DROP|DELETE|INSERT|UPDATE|ALTER|CREATE|REPLACE|TRUNCATE|MERGE|"
    r"ATTACH|DETACH|COPY|EXPORT|IMPORT|PRAGMA|CALL|LOAD|INSTALL|SET|"
    r"READ_CSV|READ_CSV_AUTO|READ_PARQUET|READ_JSON|READ_JSON_AUTO|"
    r"READ_TEXT|READ_BLOB|GLOB|PARQUET_SCAN|CSV_AUTO|HTTP_GET)\b",
    re.IGNORECASE,
)


class DataIngestionEngine:
    """Safely loads messy tabular datasets from remote URLs or local uploaded files."""

    MAX_BYTES_DEFAULT = 25 * 1024 * 1024  # 25 MB safety limit for cloud containers

    @staticmethod
    def _sniff_delimiter(sample_text: str) -> str:
        """Detects the most likely delimiter from a CSV text sample."""
        try:
            dialect = csv.Sniffer().sniff(sample_text[:4096], delimiters=CANDIDATE_DELIMITERS)
            return dialect.delimiter
        except csv.Error:
            # Fallback: pick delimiter with highest count in the header line
            first_line = sample_text.splitlines()[0] if sample_text.splitlines() else ""
            counts = {d: first_line.count(d) for d in CANDIDATE_DELIMITERS}
            best = max(counts, key=counts.get)
            return best if counts[best] > 0 else ","

    @classmethod
    def _parse_csv_bytes(cls, raw_bytes: bytes) -> Tuple[pd.DataFrame, str, str, List[str]]:
        """Decodes and parses CSV/TSV bytes using encoding fallback and delimiter sniffing."""
        warnings_list: List[str] = []
        last_error: Exception | None = None

        for enc in ENCODINGS_TO_TRY:
            try:
                decoded = raw_bytes.decode(enc)
                delimiter = cls._sniff_delimiter(decoded)
                df = pd.read_csv(
                    io.StringIO(decoded),
                    sep=delimiter,
                    on_bad_lines="skip",
                    engine="python",
                )
                if enc != "utf-8-sig" and enc != "utf-8":
                    warnings_list.append(f"Non-UTF8 file detected; automatically decoded using '{enc}'.")
                if delimiter != ",":
                    warnings_list.append(f"Non-comma delimiter detected: {repr(delimiter)}.")
                return df, enc, delimiter, warnings_list
            except Exception as exc:
                last_error = exc
                continue

        raise ValueError(f"Failed to parse CSV with encodings {ENCODINGS_TO_TRY}. Last error: {last_error}")

    @staticmethod
    def _clean_column_names(df: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
        """Strips accidental leading/trailing whitespace and ensures unique string column names."""
        warnings_list: List[str] = []
        original_cols = list(df.columns)
        cleaned: List[str] = []
        seen: Dict[str, int] = {}

        for col in original_cols:
            base = str(col).strip() or "unnamed_col"
            if base in seen:
                seen[base] += 1
                new_name = f"{base}_{seen[base]}"
                warnings_list.append(f"Duplicate column '{base}' renamed to '{new_name}'.")
            else:
                seen[base] = 0
                new_name = base
            cleaned.append(new_name)

        if cleaned != [str(c) for c in original_cols]:
            df = df.copy()
            df.columns = cleaned
            if not any("Duplicate" in w for w in warnings_list):
                warnings_list.append("Stripped leading/trailing whitespace from column headers.")

        return df, warnings_list

    @classmethod
    def _build_metadata(
        cls,
        df: pd.DataFrame,
        source: str,
        encoding: str,
        delimiter: str,
        warnings_list: List[str],
    ) -> Dict[str, Any]:
        """Builds a compact metadata summary for the loaded DataFrame."""
        mem_mb = float(df.memory_usage(deep=True).sum() / (1024 ** 2))
        return {
            "source": source,
            "rows": int(df.shape[0]),
            "cols": int(df.shape[1]),
            "encoding_used": encoding,
            "delimiter_used": delimiter,
            "memory_mb": round(mem_mb, 3),
            "warnings": warnings_list,
        }

    @classmethod
    def load_from_bytes(
        cls,
        raw_bytes: bytes,
        filename: str,
        source_label: str = "upload",
    ) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """Parses CSV, TSV, Parquet, or JSON bytes into a validated Pandas DataFrame."""
        if not raw_bytes:
            raise ValueError("Uploaded dataset is empty (0 bytes).")
        if len(raw_bytes) > cls.MAX_BYTES_DEFAULT:
            raise ValueError(f"File exceeds the {cls.MAX_BYTES_DEFAULT // (1024**2)} MB safety limit.")

        ext = os.path.splitext(filename.lower())[1]
        warnings_list: List[str] = []
        encoding, delimiter = "binary", "N/A"

        if ext in (".csv", ".tsv", ".txt", ""):
            df, encoding, delimiter, warnings_list = cls._parse_csv_bytes(raw_bytes)
        elif ext == ".parquet":
            df = pd.read_parquet(io.BytesIO(raw_bytes))
        elif ext == ".json":
            try:
                df = pd.read_json(io.BytesIO(raw_bytes))
            except ValueError:
                # Support newline-delimited JSON (JSONL)
                df = pd.read_json(io.BytesIO(raw_bytes), lines=True)
                warnings_list.append("Parsed as newline-delimited JSON (JSONL).")
        else:
            raise ValueError(f"Unsupported file format '{ext}'. Please provide CSV, TSV, Parquet, or JSON.")

        if df.empty or df.shape[1] == 0:
            raise ValueError("Parsed dataset contains 0 rows or 0 columns.")

        df, col_warnings = cls._clean_column_names(df)
        warnings_list.extend(col_warnings)

        meta = cls._build_metadata(df, source_label, encoding, delimiter, warnings_list)
        return df, meta

    @classmethod
    def load_from_file(cls, filepath: str) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """Loads a dataset from a local file path (used by Gradio file uploader)."""
        if not os.path.isfile(filepath):
            raise FileNotFoundError(f"File not found: {filepath}")
        with open(filepath, "rb") as f:
            raw_bytes = f.read(cls.MAX_BYTES_DEFAULT + 1)
        if len(raw_bytes) > cls.MAX_BYTES_DEFAULT:
            raise ValueError(f"File exceeds the {cls.MAX_BYTES_DEFAULT // (1024**2)} MB safety limit.")
        return cls.load_from_bytes(raw_bytes, os.path.basename(filepath), source_label=os.path.basename(filepath))

    @classmethod
    def load_from_url(cls, url: str, timeout: int = 15) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """Safely streams and loads a dataset from a public HTTP/HTTPS URL."""
        url = url.strip()
        parsed = urlparse(url)
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            raise ValueError("Invalid URL. Only public 'http://' or 'https://' URLs are allowed.")

        response = requests.get(url, timeout=timeout, stream=True)
        response.raise_for_status()

        chunks: List[bytes] = []
        total_size = 0
        for chunk in response.iter_content(chunk_size=65536):
            if chunk:
                total_size += len(chunk)
                if total_size > cls.MAX_BYTES_DEFAULT:
                    raise ValueError(f"Remote file exceeds the {cls.MAX_BYTES_DEFAULT // (1024**2)} MB safety limit.")
                chunks.append(chunk)

        filename = os.path.basename(parsed.path) or "remote_dataset.csv"
        return cls.load_from_bytes(b"".join(chunks), filename, source_label=url)

    @staticmethod
    def generate_schema_summary(df: pd.DataFrame) -> pd.DataFrame:
        """
        Profiles every column with its dtype, inferred semantic role, missingness,
        cardinality, and sample values.
        """
        n_rows = len(df)
        rows = []
        for col in df.columns:
            series = df[col]
            missing_cnt = int(series.isna().sum())
            missing_pct = round((missing_cnt / n_rows) * 100.0, 2) if n_rows > 0 else 0.0
            n_unique = int(series.nunique(dropna=True))

            # Infer semantic role
            if pd.api.types.is_bool_dtype(series):
                role = "Boolean"
            elif pd.api.types.is_datetime64_any_dtype(series):
                role = "Datetime"
            elif pd.api.types.is_numeric_dtype(series):
                if n_unique == 2:
                    role = "Binary Numeric"
                elif n_unique == n_rows and n_rows > 20 and pd.api.types.is_integer_dtype(series):
                    role = "ID / Unique Key"
                else:
                    role = "Numeric"
            else:
                if n_unique > 0.9 * n_rows and n_rows > 20:
                    role = "ID / High-Cardinality"
                else:
                    role = "Categorical"

            samples = series.dropna().astype(str).head(2).tolist()
            rows.append({
                "Column": col,
                "Dtype": str(series.dtype),
                "Role": role,
                "Missing": missing_cnt,
                "Missing %": missing_pct,
                "Unique": n_unique,
                "Sample Values": ", ".join(samples),
            })

        return pd.DataFrame(rows)


class SQLAnalyticsEngine:
    """Sandboxed, read-only DuckDB analytical SQL runner over an in-memory DataFrame."""

    @staticmethod
    def validate_query(query: str) -> str:
        """Ensures query is strictly a single read-only SELECT or WITH (CTE) statement."""
        if not query or not query.strip():
            raise ValueError("SQL query cannot be empty.")

        # Strip leading/trailing whitespace and optional single trailing semicolon
        cleaned = query.strip().rstrip(";").strip()

        # Block multi-statement SQL chaining (e.g., SELECT 1; DROP TABLE ...)
        if ";" in cleaned:
            raise ValueError("Multiple SQL statements are not allowed. Submit one SELECT/WITH query.")

        # Strip leading SQL comments before checking starting keyword
        no_comments = re.sub(r"^(\s*--[^\n]*\n|\s*/\*.*?\*/\s*)+", "", cleaned, flags=re.DOTALL).strip()
        if not re.match(r"^(SELECT|WITH)\b", no_comments, re.IGNORECASE):
            raise ValueError("Only read-only SELECT or WITH (CTE) queries are permitted.")

        match = FORBIDDEN_SQL_PATTERN.search(no_comments)
        if match:
            raise ValueError(f"Blocked forbidden SQL keyword for security: '{match.group(0).upper()}'.")

        return cleaned

    @classmethod
    def run_query(cls, df: pd.DataFrame, query: str, max_rows: int = 5000) -> Tuple[pd.DataFrame, str]:
        """
        Executes a validated SQL query against the provided DataFrame (exposed as table `dataset`).
        Uses an isolated in-memory DuckDB instance with external access disabled.
        """
        safe_query = cls.validate_query(query)

        con = duckdb.connect(":memory:")
        try:
            # Copy DataFrame into an internal DuckDB table, then disable all external file/network access
            con.register("_incoming_df", df)
            con.execute("CREATE TEMP TABLE dataset AS SELECT * FROM _incoming_df")
            con.unregister("_incoming_df")
            con.execute("SET enable_external_access = false")

            # Fetch at most max_rows + 1 to detect whether output was truncated
            wrapped = f"SELECT * FROM ({safe_query}) AS _sub LIMIT {int(max_rows) + 1}"
            result_df = con.execute(wrapped).df()

            truncated = len(result_df) > max_rows
            if truncated:
                result_df = result_df.iloc[:max_rows].copy()
                status = f"Returned first {max_rows:,} rows (truncated for browser performance)."
            else:
                status = f"Query succeeded: {len(result_df):,} row(s) × {result_df.shape[1]} column(s)."

            return result_df, status
        finally:
            con.close()