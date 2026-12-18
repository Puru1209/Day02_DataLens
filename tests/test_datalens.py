"""
tests/test_datalens.py
Offline, deterministic automated verification suite for DataLens.
Tests: Messy CSV encoding/delimiter sniffing, DuckDB SQL security sandbox,
immutability & audit logging, MAD=0 / zero-variance guards, assumption-aware
statistical routing, Fisher's Exact fallback, Bootstrap CI, and A/B power math.
"""

import numpy as np
import pandas as pd
import pytest

from core.cleaning import DataCleaningEngine
from core.ingestion import DataIngestionEngine, SQLAnalyticsEngine
from core.statistics import StatisticsEngine


# =====================================================================
# 1. INGESTION & SANDBOXED DUCKDB SQL TESTS
# =====================================================================

class TestDataIngestionAndSQL:

    def test_messy_csv_latin1_and_semicolon_sniffing(self):
        """Must decode latin-1 bytes, sniff ';' delimiter, and strip header whitespace."""
        raw = " city ; price \nCafé;10.5\nSão Paulo;22.0\nMünchen;15.0\n".encode("latin-1")
        df, meta = DataIngestionEngine.load_from_bytes(raw, "european.csv")
        assert list(df.columns) == ["city", "price"]
        assert meta["rows"] == 3
        assert meta["encoding_used"] == "latin-1"
        assert meta["delimiter_used"] == ";"
        assert df.loc[0, "city"] == "Café"

    def test_duplicate_columns_and_invalid_files(self):
        """Must deduplicate trimmed column names and reject empty or unsupported files."""
        dup_df = pd.DataFrame([[1, 2]], columns=[" a ", "a"])
        cleaned, warnings = DataIngestionEngine._clean_column_names(dup_df)
        assert list(cleaned.columns) == ["a", "a_1"]
        assert any("Duplicate" in w for w in warnings)

        with pytest.raises(ValueError, match="empty"):
            DataIngestionEngine.load_from_bytes(b"", "empty.csv")

        with pytest.raises(ValueError, match="Unsupported"):
            DataIngestionEngine.load_from_bytes(b"hello", "malware.exe")

    def test_url_blocks_non_http_schemes(self):
        """Must block file:// URIs to prevent reading local host files."""
        with pytest.raises(ValueError, match="http"):
            DataIngestionEngine.load_from_url("file:///C:/Windows/System32/drivers/etc/hosts")

    def test_duckdb_cte_query_and_row_truncation(self):
        """Must execute valid SELECT/WITH queries and honor max_rows truncation."""
        df = pd.DataFrame({"grp": ["A", "B", "A", "B", "C"], "val": [10, 20, 30, 40, 50]})
        query = """
        WITH agg AS (
            SELECT grp, SUM(val) AS total FROM dataset GROUP BY grp
        )
        SELECT grp, total FROM agg ORDER BY total DESC
        """
        res, status = SQLAnalyticsEngine.run_query(df, query, max_rows=2)
        assert len(res) == 2
        assert res.iloc[0]["grp"] == "B"
        assert int(res.iloc[0]["total"]) == 60
        assert "truncated" in status.lower()

    @pytest.mark.parametrize("malicious_sql", [
        "DROP TABLE dataset",
        "DELETE FROM dataset",
        "SELECT 1; DROP TABLE dataset",
        "SELECT * FROM read_csv('secret.csv')",
        "COPY dataset TO 'dump.csv'",
        "SET enable_external_access = true",
        "ATTACH 'evil.db' AS evil",
        "PRAGMA version",
    ])
    def test_duckdb_blocks_injection_and_file_reads(self, malicious_sql):
        """Every destructive, multi-statement, or file-access query must be blocked."""
        df = pd.DataFrame({"x": [1, 2, 3]})
        with pytest.raises(ValueError):
            SQLAnalyticsEngine.run_query(df, malicious_sql)


# =====================================================================
# 2. CLEANING, OUTLIERS, TRANSFORMS & FEATURE ENGINEERING TESTS
# =====================================================================

class TestDataCleaningEngine:

    def test_clean_dataset_is_immutable_and_auditable(self):
        """Original DataFrame must stay untouched; duplicates, flags, imputation & caps must log."""
        raw = pd.DataFrame({
            "num": [10.0, 10.0, 12.0, 11.0, np.nan, 13.0, 999.0],
            "cat": ["a", "a", "b", "a", None, "b", "a"],
        })
        snapshot = raw.copy(deep=True)
        cleaned, log = DataCleaningEngine.clean_dataset(
            raw,
            drop_duplicates=True,
            numeric_impute="median",
            categorical_impute="mode",
            add_missing_flags=True,
            outlier_action="winsorize",
            outlier_method="iqr",
            outlier_threshold=1.5,
        )
        # Immutability check
        pd.testing.assert_frame_equal(raw, snapshot)
        # 1 duplicate row dropped (7 -> 6)
        assert len(cleaned) == 6
        # Missingness flags added & no remaining NaNs
        assert "num_was_missing" in cleaned.columns
        assert cleaned["num"].isna().sum() == 0
        assert cleaned["cat"].isna().sum() == 0
        # Extreme outlier 999.0 must be capped below 999
        assert cleaned["num"].max() < 999.0
        assert len(log) >= 5

    def test_mad_zero_edge_case_does_not_crash(self):
        """When >50% of values are identical (MAD = 0), outlier detection must skip cleanly."""
        df = pd.DataFrame({"sparse": [0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 50.0]})
        summary, _ = DataCleaningEngine.detect_outliers(df, method="mad", threshold=3.5)
        assert len(summary) == 1
        assert summary.iloc[0]["Outliers Found"] == 0
        assert "MAD = 0" in summary.iloc[0]["Note"]

    def test_transform_negative_log1p_and_constant_scaling(self):
        """log1p must shift negative values safely; scalers must skip constant columns without NaN."""
        df = pd.DataFrame({"neg": [-10.0, -5.0, 0.0, 5.0, 100.0], "const": [7.0] * 5})
        out_s, info = DataCleaningEngine.transform_and_scale(df, "neg", transform="log1p", scale="robust")
        assert np.all(np.isfinite(out_s))
        assert any("Shifted" in n for n in info["notes"])

        for scaler in ("standard", "minmax", "robust"):
            c_out, c_info = DataCleaningEngine.transform_and_scale(df, "const", transform="none", scale=scaler)
            assert np.all(np.isfinite(c_out))
            assert any("Skipped" in n for n in c_info["notes"])

    def test_feature_engineering_safe_ratio_and_bins(self):
        """Ratio must map denominator zeros to NaN (not inf); quantile_bin must produce buckets."""
        df = pd.DataFrame({"a": [10.0, 20.0, 30.0, 40.0], "b": [2.0, 0.0, 5.0, 8.0]})
        df_r, col_r, _ = DataCleaningEngine.engineer_feature(df, "a", "ratio", "b")
        assert np.isclose(df_r.loc[0, col_r], 5.0)
        assert pd.isna(df_r.loc[1, col_r])

        df_b, col_b, _ = DataCleaningEngine.engineer_feature(df, "a", "quantile_bin", n_bins=2)
        assert df_b[col_b].nunique() == 2


# =====================================================================
# 3. INFERENTIAL STATISTICS, BOOTSTRAP & A/B TESTING TESTS
# =====================================================================

class TestStatisticsEngine:

    def test_two_group_routes_normal_vs_skewed(self):
        """Normal data should recommend Welch's t-test; skewed data should recommend Mann-Whitney U."""
        rng = np.random.default_rng(7)
        df_norm = pd.DataFrame({
            "val": np.concatenate([rng.normal(0.0, 1.0, 60), rng.normal(1.2, 1.0, 60)]),
            "grp": ["A"] * 60 + ["B"] * 60,
        })
        res_n = StatisticsEngine.compare_two_groups(df_norm, "val", "grp", "A", "B", n_boot=300)
        assert "Welch" in res_n["recommended_test"]
        assert res_n["is_significant"] is True

        df_skew = pd.DataFrame({
            "val": np.concatenate([rng.exponential(1.0, 80), rng.exponential(3.0, 80)]),
            "grp": ["A"] * 80 + ["B"] * 80,
        })
        res_s = StatisticsEngine.compare_two_groups(df_skew, "val", "grp", "A", "B", n_boot=300)
        assert "Mann-Whitney" in res_s["recommended_test"]

    def test_chi_square_triggers_fisher_exact_on_small_2x2(self):
        """Sparse 2x2 table with expected counts < 5 must auto-compute Fisher's Exact p-value."""
        df = pd.DataFrame({
            "treatment": ["drug"] * 5 + ["placebo"] * 5,
            "outcome": ["cured"] * 4 + ["sick"] * 1 + ["cured"] * 1 + ["sick"] * 4,
        })
        res = StatisticsEngine.chi_square_test(df, "treatment", "outcome")
        assert res["low_expected_pct"] > 0 or res["fisher_p"] is None
        # Even smaller table guaranteed expected < 5:
        df_tiny = pd.DataFrame({
            "treatment": ["drug"] * 4 + ["placebo"] * 4,
            "outcome": ["cured"] * 4 + ["sick"] * 4,
        })
        res_tiny = StatisticsEngine.chi_square_test(df_tiny, "treatment", "outcome")
        assert res_tiny["fisher_p"] is not None
        assert res_tiny["low_expected_pct"] == 100.0

    def test_bootstrap_ci_brackets_observed_mean(self):
        """95% bootstrap CI must strictly bracket the sample mean on non-constant data."""
        vals = np.array([10.0, 12.0, 14.0, 15.0, 18.0, 20.0, 25.0, 30.0])
        res = StatisticsEngine.bootstrap_ci(vals, stat_fn="mean", n_boot=500)
        assert res["ci_low"] < res["observed"] < res["ci_high"]

    def test_ab_test_power_and_zero_conversion_guard(self):
        """Must flag underpowered significant test and handle 0/100 vs 0/100 without NaN."""
        ab = StatisticsEngine.ab_test_proportions(120, 1000, 155, 1000, alpha=0.05, target_power=0.80)
        assert ab["is_significant"] is True
        assert ab["is_underpowered"] is True
        assert ab["required_n_per_variant"] > 1000

        zero_ab = StatisticsEngine.ab_test_proportions(0, 100, 0, 100)
        assert zero_ab["p_value"] == 1.0
        assert np.isfinite(zero_ab["z_stat"])