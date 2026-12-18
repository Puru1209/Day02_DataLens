"""
core/cleaning.py
Auditable EDA, Data Cleaning, Robust Outlier Detection, Transformations,
Correlation Analysis, and Feature Engineering Engine for DataLens.
"""

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats


class DataCleaningEngine:
    """Stateless, immutable data profiling, cleaning, and feature engineering engine."""

    @staticmethod
    def _numeric_columns(df: pd.DataFrame) -> List[str]:
        """Returns true numeric columns (excluding boolean flags)."""
        return [
            c for c in df.columns
            if pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_bool_dtype(df[c])
        ]

    @staticmethod
    def _categorical_columns(df: pd.DataFrame) -> List[str]:
        """Returns object, string, category, or boolean columns."""
        return [
            c for c in df.columns
            if not pd.api.types.is_numeric_dtype(df[c]) or pd.api.types.is_bool_dtype(df[c])
        ]

    @classmethod
    def compute_descriptive_stats(cls, df: pd.DataFrame) -> pd.DataFrame:
        """
        Computes comprehensive descriptive statistics for every numeric column,
        including robust spread (IQR) and distribution shape (skewness, kurtosis).
        """
        rows = []
        for col in cls._numeric_columns(df):
            s = pd.to_numeric(df[col], errors="coerce").dropna()
            if len(s) == 0:
                continue
            q1 = float(s.quantile(0.25))
            median = float(s.quantile(0.50))
            q3 = float(s.quantile(0.75))
            iqr = q3 - q1
            skew_val = float(s.skew()) if len(s) > 2 else 0.0
            kurt_val = float(s.kurtosis()) if len(s) > 3 else 0.0

            if skew_val > 1.0:
                shape = "Strongly Right-Skewed"
            elif skew_val > 0.5:
                shape = "Moderately Right-Skewed"
            elif skew_val < -1.0:
                shape = "Strongly Left-Skewed"
            elif skew_val < -0.5:
                shape = "Moderately Left-Skewed"
            else:
                shape = "Approx. Symmetric"

            rows.append({
                "Column": col,
                "Count": int(len(s)),
                "Missing": int(df[col].isna().sum()),
                "Mean": round(float(s.mean()), 4),
                "Median": round(median, 4),
                "Std": round(float(s.std(ddof=1)), 4) if len(s) > 1 else 0.0,
                "Min": round(float(s.min()), 4),
                "Q1": round(q1, 4),
                "Q3": round(q3, 4),
                "IQR": round(iqr, 4),
                "Max": round(float(s.max()), 4),
                "Skewness": round(skew_val, 3),
                "Kurtosis": round(kurt_val, 3),
                "Shape": shape,
            })

        return pd.DataFrame(rows)

    @staticmethod
    def _outlier_bounds(series: pd.Series, method: str, threshold: float) -> Tuple[float, float, Optional[str]]:
        """
        Computes (lower, upper) outlier fence bounds for a clean numeric Series.
        Supports 'iqr' (Tukey fence) and 'mad' (Modified Z-Score using Median Absolute Deviation).
        """
        vals = series.dropna().to_numpy(dtype=np.float64)
        if len(vals) < 4:
            return float("-inf"), float("inf"), "Too few samples (<4)"

        if method.lower() == "iqr":
            q1, q3 = np.percentile(vals, [25, 75])
            iqr = q3 - q1
            if iqr == 0:
                return float("-inf"), float("inf"), "IQR = 0 (skipped; concentrated values)"
            return float(q1 - threshold * iqr), float(q3 + threshold * iqr), None

        elif method.lower() == "mad":
            med = float(np.median(vals))
            mad = float(np.median(np.abs(vals - med)))
            if mad < 1e-12:
                # Zero-MAD edge case: >50% of values are identical (e.g., binary or zero-inflated)
                return float("-inf"), float("inf"), "MAD = 0 (skipped; >50% identical values)"
            # Modified Z-score: M_i = 0.6745 * (x_i - median) / MAD
            half_width = (threshold * mad) / 0.6745
            return float(med - half_width), float(med + half_width), None

        else:
            raise ValueError(f"Unknown outlier detection method: '{method}'. Use 'iqr' or 'mad'.")

    @classmethod
    def detect_outliers(
        cls,
        df: pd.DataFrame,
        method: str = "mad",
        threshold: float = 3.5,
    ) -> Tuple[pd.DataFrame, Dict[str, Tuple[float, float]]]:
        """Scans all continuous numeric columns (ignoring binary columns) for outliers."""
        rows = []
        bounds_map: Dict[str, Tuple[float, float]] = {}

        for col in cls._numeric_columns(df):
            s = pd.to_numeric(df[col], errors="coerce")
            if s.nunique(dropna=True) <= 2:
                continue  # Skip binary 0/1 indicators

            lower, upper, note = cls._outlier_bounds(s, method=method, threshold=threshold)
            bounds_map[col] = (lower, upper)
            mask = (s < lower) | (s > upper)
            n_out = int(mask.sum())
            pct_out = round((n_out / max(int(s.notna().sum()), 1)) * 100.0, 2)

            rows.append({
                "Column": col,
                "Method": method.upper(),
                "Lower Fence": round(lower, 4) if np.isfinite(lower) else "-inf",
                "Upper Fence": round(upper, 4) if np.isfinite(upper) else "inf",
                "Outliers Found": n_out,
                "Outlier %": pct_out,
                "Note": note or "OK",
            })

        return pd.DataFrame(rows), bounds_map

    @classmethod
    def clean_dataset(
        cls,
        df: pd.DataFrame,
        drop_duplicates: bool = True,
        numeric_impute: str = "median",
        categorical_impute: str = "mode",
        add_missing_flags: bool = False,
        outlier_action: str = "none",
        outlier_method: str = "iqr",
        outlier_threshold: float = 1.5,
    ) -> Tuple[pd.DataFrame, List[str]]:
        """
        Applies an immutable, auditable cleaning pipeline and returns (cleaned_df, audit_log).
        numeric_impute: 'none' | 'median' | 'mean' | 'zero' | 'drop_rows'
        categorical_impute: 'none' | 'mode' | 'missing_label' | 'drop_rows'
        outlier_action: 'none' | 'winsorize' | 'remove'
        """
        cleaned = df.copy()
        audit: List[str] = [f"Starting shape: {cleaned.shape[0]:,} rows × {cleaned.shape[1]} columns."]

        # 1. Duplicate removal
        if drop_duplicates:
            n_dups = int(cleaned.duplicated().sum())
            if n_dups > 0:
                cleaned = cleaned.drop_duplicates().reset_index(drop=True)
                audit.append(f"Dropped {n_dups:,} exact duplicate row(s).")
            else:
                audit.append("No exact duplicate rows found.")

        num_cols = cls._numeric_columns(cleaned)
        cat_cols = cls._categorical_columns(cleaned)

        # 2. Missingness indicator flags (added BEFORE imputing so signal is preserved)
        if add_missing_flags:
            flagged = []
            for col in list(cleaned.columns):
                if cleaned[col].isna().any():
                    flag_name = f"{col}_was_missing"
                    cleaned[flag_name] = cleaned[col].isna().astype(int)
                    flagged.append(flag_name)
            if flagged:
                audit.append(f"Added {len(flagged)} missingness indicator column(s): {', '.join(flagged[:6])}{'...' if len(flagged) > 6 else ''}.")

        # 3. Numeric imputation
        if numeric_impute == "drop_rows" and num_cols:
            before = len(cleaned)
            cleaned = cleaned.dropna(subset=num_cols).reset_index(drop=True)
            dropped = before - len(cleaned)
            if dropped > 0:
                audit.append(f"Dropped {dropped:,} row(s) with missing numeric values.")
        elif numeric_impute in ("median", "mean", "zero"):
            for col in num_cols:
                n_miss = int(cleaned[col].isna().sum())
                if n_miss == 0:
                    continue
                if numeric_impute == "median":
                    fill_val = float(cleaned[col].median())
                elif numeric_impute == "mean":
                    fill_val = float(cleaned[col].mean())
                else:
                    fill_val = 0.0
                if np.isfinite(fill_val):
                    cleaned[col] = cleaned[col].fillna(fill_val)
                    audit.append(f"Imputed {n_miss:,} missing value(s) in '{col}' with {numeric_impute} ({fill_val:.4f}).")

        # 4. Categorical imputation
        if categorical_impute == "drop_rows" and cat_cols:
            before = len(cleaned)
            cleaned = cleaned.dropna(subset=cat_cols).reset_index(drop=True)
            dropped = before - len(cleaned)
            if dropped > 0:
                audit.append(f"Dropped {dropped:,} row(s) with missing categorical values.")
        elif categorical_impute in ("mode", "missing_label"):
            for col in cat_cols:
                n_miss = int(cleaned[col].isna().sum())
                if n_miss == 0:
                    continue
                if categorical_impute == "mode":
                    modes = cleaned[col].mode(dropna=True)
                    fill_val = modes.iloc[0] if len(modes) > 0 else "Missing"
                else:
                    fill_val = "Missing"
                # Convert categorical dtype to object/str before inserting new label safely
                if isinstance(cleaned[col].dtype, pd.CategoricalDtype):
                    cleaned[col] = cleaned[col].astype(str)
                cleaned[col] = cleaned[col].fillna(fill_val)
                audit.append(f"Imputed {n_miss:,} missing value(s) in '{col}' with '{fill_val}' ({categorical_impute}).")

        # 5. Outlier handling (Winsorize = non-destructive capping; Remove = drop rows)
        if outlier_action in ("winsorize", "remove"):
            _, bounds_map = cls.detect_outliers(cleaned, method=outlier_method, threshold=outlier_threshold)
            if outlier_action == "winsorize":
                total_capped = 0
                for col, (lo, hi) in bounds_map.items():
                    if not (np.isfinite(lo) and np.isfinite(hi)):
                        continue
                    s = cleaned[col]
                    n_cap = int(((s < lo) | (s > hi)).sum())
                    if n_cap > 0:
                        cleaned[col] = s.clip(lower=lo, upper=hi)
                        total_capped += n_cap
                        audit.append(f"Winsorized (capped) {n_cap:,} outlier(s) in '{col}' to [{lo:.3f}, {hi:.3f}].")
                if total_capped == 0:
                    audit.append("No outliers exceeded the fences; nothing capped.")
            else:
                keep_mask = pd.Series(True, index=cleaned.index)
                for col, (lo, hi) in bounds_map.items():
                    if not (np.isfinite(lo) and np.isfinite(hi)):
                        continue
                    s = cleaned[col]
                    keep_mask &= s.isna() | ((s >= lo) & (s <= hi))
                before = len(cleaned)
                cleaned = cleaned.loc[keep_mask].reset_index(drop=True)
                removed = before - len(cleaned)
                audit.append(f"Removed {removed:,} row(s) containing outliers ({outlier_method.upper()}, threshold={outlier_threshold}).")

        audit.append(f"Final shape: {cleaned.shape[0]:,} rows × {cleaned.shape[1]} columns.")
        return cleaned, audit

    @staticmethod
    def transform_and_scale(
        df: pd.DataFrame,
        column: str,
        transform: str = "none",
        scale: str = "none",
    ) -> Tuple[pd.Series, Dict[str, Any]]:
        """
        Applies a skew-reducing power transform ('none', 'log1p', 'yeo-johnson')
        followed by scaling ('none', 'standard', 'minmax', 'robust') with zero-variance guards.
        """
        if column not in df.columns:
            raise ValueError(f"Column '{column}' not found.")

        raw = pd.to_numeric(df[column], errors="coerce").dropna()
        if len(raw) < 2:
            raise ValueError(f"Column '{column}' needs at least 2 valid numeric values.")

        skew_before = float(raw.skew()) if len(raw) > 2 else 0.0
        vals = raw.to_numpy(dtype=np.float64)
        notes: List[str] = []

        # Step 1: Power / skew transform
        if transform == "log1p":
            min_val = float(np.min(vals))
            if min_val < 0:
                shift = abs(min_val)
                vals = np.log1p(vals + shift)
                notes.append(f"Shifted by +{shift:.4f} so all values >= 0 before log1p.")
            else:
                vals = np.log1p(vals)
        elif transform == "yeo-johnson":
            vals, lam = stats.yeojohnson(vals)
            notes.append(f"Yeo-Johnson optimal λ = {lam:.4f}.")
        elif transform != "none":
            raise ValueError(f"Unknown transform: '{transform}'.")

        # Step 2: Scaling with zero-spread guards
        if scale == "standard":
            mu, sigma = float(np.mean(vals)), float(np.std(vals, ddof=1))
            if sigma > 1e-12:
                vals = (vals - mu) / sigma
            else:
                notes.append("Skipped Standard scaling (std = 0; constant column).")
        elif scale == "minmax":
            vmin, vmax = float(np.min(vals)), float(np.max(vals))
            if (vmax - vmin) > 1e-12:
                vals = (vals - vmin) / (vmax - vmin)
            else:
                notes.append("Skipped Min-Max scaling (min == max; constant column).")
        elif scale == "robust":
            med = float(np.median(vals))
            q1, q3 = np.percentile(vals, [25, 75])
            iqr = float(q3 - q1)
            if iqr > 1e-12:
                vals = (vals - med) / iqr
            else:
                notes.append("Skipped Robust scaling (IQR = 0; constant/concentrated column).")
        elif scale != "none":
            raise ValueError(f"Unknown scale method: '{scale}'.")

        out_series = pd.Series(vals, index=raw.index, name=f"{column}_{transform}_{scale}")
        skew_after = float(out_series.skew()) if len(out_series) > 2 else 0.0

        return out_series, {
            "column": column,
            "transform": transform,
            "scale": scale,
            "skew_before": round(skew_before, 4),
            "skew_after": round(skew_after, 4),
            "mean_after": round(float(np.mean(vals)), 4),
            "std_after": round(float(np.std(vals, ddof=1)), 4),
            "notes": notes,
        }

    @classmethod
    def compute_correlation(cls, df: pd.DataFrame, method: str = "pearson", top_k: int = 10) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Computes Pearson correlation, Spearman rank correlation, or Covariance matrix,
        filtering out zero-variance constant columns so no all-NaN rows appear.
        """
        num_cols = [c for c in cls._numeric_columns(df) if df[c].nunique(dropna=True) > 1]
        if len(num_cols) < 2:
            raise ValueError("Need at least 2 non-constant numeric columns for correlation/covariance.")

        sub = df[num_cols].apply(pd.to_numeric, errors="coerce")
        if method.lower() == "covariance":
            mat = sub.cov()
            metric_label = "Covariance"
        elif method.lower() in ("pearson", "spearman"):
            mat = sub.corr(method=method.lower())
            metric_label = f"{method.title()} r"
        else:
            raise ValueError("Method must be 'pearson', 'spearman', or 'covariance'.")

        # Extract top strongest unique pairs (upper triangle only)
        pairs = []
        cols = list(mat.columns)
        for i in range(len(cols)):
            for j in range(i + 1, len(cols)):
                val = mat.iloc[i, j]
                if pd.notna(val):
                    pairs.append({
                        "Feature A": cols[i],
                        "Feature B": cols[j],
                        metric_label: round(float(val), 4),
                        "Abs Magnitude": round(abs(float(val)), 4),
                    })
        pairs_df = pd.DataFrame(pairs).sort_values("Abs Magnitude", ascending=False).head(top_k).drop(columns=["Abs Magnitude"]) if pairs else pd.DataFrame()
        return mat, pairs_df

    @staticmethod
    def engineer_feature(
        df: pd.DataFrame,
        col_a: str,
        operation: str,
        col_b: Optional[str] = None,
        n_bins: int = 4,
        new_name: Optional[str] = None,
    ) -> Tuple[pd.DataFrame, str, str]:
        """
        Creates a new engineered feature column without mutating the input DataFrame.
        Operations: 'ratio', 'product', 'difference', 'sum', 'quantile_bin'.
        """
        out = df.copy()
        a = pd.to_numeric(out[col_a], errors="coerce")

        if operation == "quantile_bin":
            col_name = (new_name or f"{col_a}_qbin_{n_bins}").strip()
            binned = pd.qcut(a, q=int(n_bins), duplicates="drop")
            out[col_name] = binned.astype(str)
            return out, col_name, f"Created quantile-binned feature '{col_name}' ({out[col_name].nunique()} bins)."

        if not col_b or col_b not in out.columns:
            raise ValueError(f"Operation '{operation}' requires a second column (col_b).")
        b = pd.to_numeric(out[col_b], errors="coerce")

        if operation == "ratio":
            col_name = (new_name or f"{col_a}_div_{col_b}").strip()
            # Guard against division by zero
            safe_b = b.where(b.abs() > 1e-12, np.nan)
            out[col_name] = a / safe_b
            return out, col_name, f"Created safe ratio feature '{col_name}' (zeros in denominator mapped to NaN)."
        elif operation == "product":
            col_name = (new_name or f"{col_a}_mul_{col_b}").strip()
            out[col_name] = a * b
        elif operation == "difference":
            col_name = (new_name or f"{col_a}_minus_{col_b}").strip()
            out[col_name] = a - b
        elif operation == "sum":
            col_name = (new_name or f"{col_a}_plus_{col_b}").strip()
            out[col_name] = a + b
        else:
            raise ValueError(f"Unsupported operation: '{operation}'.")

        return out, col_name, f"Created engineered feature '{col_name}' using '{operation}'."