"""
core/statistics.py
Assumption-Aware Inferential Statistics, Bootstrapping, and A/B Testing Engine for DataLens.
Includes: Welch's t-test vs Mann-Whitney U, ANOVA vs Kruskal-Wallis, Chi-Square vs Fisher's Exact,
Effect Sizes (Cohen's d, Eta-squared, Cramer's V), Bootstrap CIs, and Power/Sample-Size Analysis.
"""

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.power import NormalIndPower
from statsmodels.stats.proportion import proportion_effectsize, proportions_ztest


class StatisticsEngine:
    """Robust statistical inference engine with automated assumption checking and effect sizes."""

    @staticmethod
    def _check_normality(values: np.ndarray, alpha: float = 0.05, seed: int = 42) -> Tuple[Optional[float], bool]:
        """
        Runs Shapiro-Wilk normality test.
        Safely subsamples to 5,000 rows if n > 5,000 (Shapiro-Wilk accuracy limit in SciPy).
        Returns (p_value, is_normal).
        """
        n = len(values)
        if n < 3 or np.std(values) < 1e-12:
            return None, False
        sample = values
        if n > 5000:
            rng = np.random.default_rng(seed)
            sample = rng.choice(values, size=5000, replace=False)
        _, p_val = stats.shapiro(sample)
        return float(p_val), bool(p_val >= alpha)

    @staticmethod
    def _interpret_cohens_d(d: float) -> str:
        ad = abs(d)
        if ad < 0.2:
            return "Negligible"
        if ad < 0.5:
            return "Small"
        if ad < 0.8:
            return "Medium"
        return "Large"

    @staticmethod
    def _interpret_eta_sq(eta2: float) -> str:
        if eta2 < 0.01:
            return "Negligible"
        if eta2 < 0.06:
            return "Small"
        if eta2 < 0.14:
            return "Medium"
        return "Large"

    @staticmethod
    def _interpret_cramers_v(v: float) -> str:
        if v < 0.1:
            return "Negligible"
        if v < 0.3:
            return "Small"
        if v < 0.5:
            return "Medium"
        return "Large"

    @staticmethod
    def bootstrap_ci(
        values: np.ndarray,
        stat_fn: str = "mean",
        n_boot: int = 2000,
        confidence: float = 0.95,
        seed: int = 42,
    ) -> Dict[str, Any]:
        """
        Distribution-free percentile bootstrap confidence interval for mean or median.
        Uses chunked vectorized NumPy resampling to stay fast and memory-safe.
        """
        arr = np.asarray(values, dtype=np.float64)
        arr = arr[np.isfinite(arr)]
        n = len(arr)
        if n < 2:
            raise ValueError("Bootstrap CI requires at least 2 finite numeric observations.")

        fn = np.mean if stat_fn == "mean" else np.median
        observed = float(fn(arr))

        rng = np.random.default_rng(seed)
        boot_stats = np.empty(n_boot, dtype=np.float64)
        # Process in chunks to avoid allocating a massive (n_boot x n) array on large datasets
        chunk_size = max(1, min(n_boot, 2_000_000 // max(n, 1)))
        for start in range(0, n_boot, chunk_size):
            end = min(start + chunk_size, n_boot)
            idx = rng.integers(0, n, size=(end - start, n))
            boot_stats[start:end] = fn(arr[idx], axis=1)

        tail = (1.0 - confidence) / 2.0
        ci_low = float(np.percentile(boot_stats, tail * 100.0))
        ci_high = float(np.percentile(boot_stats, (1.0 - tail) * 100.0))

        return {
            "statistic": stat_fn,
            "n": n,
            "observed": observed,
            "ci_low": ci_low,
            "ci_high": ci_high,
            "confidence": confidence,
            "boot_se": float(np.std(boot_stats, ddof=1)),
            "boot_distribution": boot_stats,
        }

    @classmethod
    def compare_two_groups(
        cls,
        df: pd.DataFrame,
        target_col: str,
        group_col: str,
        group_a: Any,
        group_b: Any,
        alpha: float = 0.05,
        n_boot: int = 1500,
    ) -> Dict[str, Any]:
        """
        Assumption-aware 2-group comparison:
        - Checks Shapiro-Wilk normality & Levene variance equality
        - Runs Welch's t-test (parametric) AND Mann-Whitney U (non-parametric fallback)
        - Computes Cohen's d effect size and Bootstrap 95% CI of mean difference
        """
        if str(group_a) == str(group_b):
            raise ValueError("Please select two distinct groups to compare.")

        g_series = df[group_col].astype(str)
        a = pd.to_numeric(df.loc[g_series == str(group_a), target_col], errors="coerce").dropna().to_numpy(dtype=np.float64)
        b = pd.to_numeric(df.loc[g_series == str(group_b), target_col], errors="coerce").dropna().to_numpy(dtype=np.float64)

        if len(a) < 3 or len(b) < 3:
            raise ValueError(f"Both groups need at least 3 valid numeric observations (got nA={len(a)}, nB={len(b)}).")

        # 1. Assumption checks
        norm_p_a, norm_ok_a = cls._check_normality(a, alpha=alpha)
        norm_p_b, norm_ok_b = cls._check_normality(b, alpha=alpha)
        lev_stat, lev_p = stats.levene(a, b)
        both_normal = norm_ok_a and norm_ok_b
        equal_var = bool(lev_p >= alpha)

        # 2. Parametric (Welch's t-test — robust to unequal variances)
        t_stat, t_p = stats.ttest_ind(a, b, equal_var=False)

        # 3. Non-parametric fallback (Mann-Whitney U)
        u_stat, u_p = stats.mannwhitneyu(a, b, alternative="two-sided")

        # 4. Effect size: Cohen's d (pooled std with zero-variance guard)
        var_a, var_b = np.var(a, ddof=1), np.var(b, ddof=1)
        pooled_sd = np.sqrt(((len(a) - 1) * var_a + (len(b) - 1) * var_b) / max(len(a) + len(b) - 2, 1))
        diff_mean = float(np.mean(a) - np.mean(b))
        cohens_d = float(diff_mean / pooled_sd) if pooled_sd > 1e-12 else 0.0

        # 5. Bootstrap 95% CI for difference in means (mean_A - mean_B)
        rng = np.random.default_rng(42)
        boot_a = rng.choice(a, size=(n_boot, len(a)), replace=True).mean(axis=1)
        boot_b = rng.choice(b, size=(n_boot, len(b)), replace=True).mean(axis=1)
        boot_diff = boot_a - boot_b
        ci_low, ci_high = float(np.percentile(boot_diff, 2.5)), float(np.percentile(boot_diff, 97.5))

        # Recommendation logic
        if both_normal:
            recommended = "Welch's t-test (both groups pass Shapiro-Wilk normality)"
            rec_p = float(t_p)
        else:
            recommended = "Mann-Whitney U (at least one group is non-normal; non-parametric is safer)"
            rec_p = float(u_p)

        return {
            "group_a": str(group_a),
            "group_b": str(group_b),
            "n_a": len(a),
            "n_b": len(b),
            "mean_a": float(np.mean(a)),
            "mean_b": float(np.mean(b)),
            "median_a": float(np.median(a)),
            "median_b": float(np.median(b)),
            "mean_diff": diff_mean,
            "boot_diff_ci": (ci_low, ci_high),
            "shapiro_p_a": norm_p_a,
            "shapiro_p_b": norm_p_b,
            "levene_p": float(lev_p),
            "equal_var": equal_var,
            "welch_t": float(t_stat),
            "welch_p": float(t_p),
            "mann_whitney_u": float(u_stat),
            "mann_whitney_p": float(u_p),
            "cohens_d": cohens_d,
            "effect_label": cls._interpret_cohens_d(cohens_d),
            "recommended_test": recommended,
            "recommended_p": rec_p,
            "is_significant": bool(rec_p < alpha),
            "alpha": alpha,
            "values_a": a,
            "values_b": b,
        }

    @classmethod
    def compare_multiple_groups(
        cls,
        df: pd.DataFrame,
        target_col: str,
        group_col: str,
        alpha: float = 0.05,
        max_groups: int = 12,
    ) -> Dict[str, Any]:
        """
        Assumption-aware multi-group comparison (One-Way ANOVA vs Kruskal-Wallis H-test)
        plus Eta-squared effect size and per-group summary table.
        """
        work = df[[group_col, target_col]].copy()
        work[group_col] = work[group_col].astype(str)
        work[target_col] = pd.to_numeric(work[target_col], errors="coerce")
        work = work.dropna()

        # Keep top max_groups by count to prevent unreadable 100-group tests
        top_labels = work[group_col].value_counts().head(max_groups).index.tolist()
        work = work[work[group_col].isin(top_labels)]

        groups = []
        labels = []
        summary_rows = []
        for lbl, grp in work.groupby(group_col):
            vals = grp[target_col].to_numpy(dtype=np.float64)
            if len(vals) >= 2:
                groups.append(vals)
                labels.append(str(lbl))
                q1, q3 = np.percentile(vals, [25, 75])
                summary_rows.append({
                    "Group": str(lbl),
                    "N": len(vals),
                    "Mean": round(float(np.mean(vals)), 4),
                    "Median": round(float(np.median(vals)), 4),
                    "Std": round(float(np.std(vals, ddof=1)), 4),
                    "IQR": round(float(q3 - q1), 4),
                })

        if len(groups) < 2:
            raise ValueError("Need at least 2 valid groups (with >=2 rows each) for ANOVA / Kruskal-Wallis.")

        _, lev_p = stats.levene(*groups)
        f_stat, anova_p = stats.f_oneway(*groups)
        kw_stat, kw_p = stats.kruskal(*groups)

        # Effect size: Eta-squared = SS_between / SS_total
        all_vals = np.concatenate(groups)
        grand_mean = np.mean(all_vals)
        ss_between = sum(len(g) * (np.mean(g) - grand_mean) ** 2 for g in groups)
        ss_total = np.sum((all_vals - grand_mean) ** 2)
        eta_sq = float(ss_between / ss_total) if ss_total > 1e-12 else 0.0

        equal_var = bool(lev_p >= alpha)
        recommended = (
            "One-Way ANOVA (Levene variance check passed)"
            if equal_var
            else "Kruskal-Wallis H-test (unequal group variances detected)"
        )
        rec_p = float(anova_p if equal_var else kw_p)

        return {
            "labels": labels,
            "n_groups": len(groups),
            "summary_df": pd.DataFrame(summary_rows),
            "levene_p": float(lev_p),
            "equal_var": equal_var,
            "anova_f": float(f_stat),
            "anova_p": float(anova_p),
            "kruskal_h": float(kw_stat),
            "kruskal_p": float(kw_p),
            "eta_squared": eta_sq,
            "effect_label": cls._interpret_eta_sq(eta_sq),
            "recommended_test": recommended,
            "recommended_p": rec_p,
            "is_significant": bool(rec_p < alpha),
            "alpha": alpha,
        }

    @classmethod
    def chi_square_test(
        cls,
        df: pd.DataFrame,
        col_a: str,
        col_b: str,
        alpha: float = 0.05,
        max_categories: int = 12,
    ) -> Dict[str, Any]:
        """
        Tests independence of two categorical variables using Pearson's Chi-Square,
        Cramer's V effect size, and automatic Fisher's Exact fallback on 2x2 low-count tables.
        """
        if col_a == col_b:
            raise ValueError("Please pick two different categorical columns.")

        work = df[[col_a, col_b]].dropna().astype(str)
        top_a = work[col_a].value_counts().head(max_categories).index
        top_b = work[col_b].value_counts().head(max_categories).index
        work = work[work[col_a].isin(top_a) & work[col_b].isin(top_b)]

        ct = pd.crosstab(work[col_a], work[col_b])
        if ct.shape[0] < 2 or ct.shape[1] < 2:
            raise ValueError("Both columns must have at least 2 distinct categories after filtering.")

        chi2, p_val, dof, expected = stats.chi2_contingency(ct)
        n_total = int(ct.to_numpy().sum())
        min_dim = min(ct.shape[0] - 1, ct.shape[1] - 1)
        cramers_v = float(np.sqrt(chi2 / max(n_total * min_dim, 1)))

        low_expected_pct = float(np.mean(expected < 5.0) * 100.0)
        fisher_p: Optional[float] = None
        note = "Chi-Square expected-count assumption satisfied."
        if low_expected_pct > 20.0:
            note = f"Warning: {low_expected_pct:.1f}% of expected cells are < 5."
            if ct.shape == (2, 2):
                _, fisher_p = stats.fisher_exact(ct.to_numpy())
                fisher_p = float(fisher_p)
                note += " Auto-computed Fisher's Exact Test (2×2 table)."

        rec_p = fisher_p if fisher_p is not None else float(p_val)
        return {
            "contingency_table": ct.reset_index(),
            "chi2": float(chi2),
            "p_value": float(p_val),
            "fisher_p": fisher_p,
            "dof": int(dof),
            "cramers_v": cramers_v,
            "effect_label": cls._interpret_cramers_v(cramers_v),
            "low_expected_pct": round(low_expected_pct, 2),
            "note": note,
            "is_significant": bool(rec_p < alpha),
            "alpha": alpha,
        }

    @staticmethod
    def ab_test_proportions(
        conv_a: int,
        n_a: int,
        conv_b: int,
        n_b: int,
        alpha: float = 0.05,
        target_power: float = 0.80,
    ) -> Dict[str, Any]:
        """
        Two-Proportion Z-test for A/B conversion rate testing with 95% lift CI
        and statistical power / required sample size analysis via statsmodels.
        """
        if n_a <= 0 or n_b <= 0:
            raise ValueError("Visitor counts (n_A, n_B) must be strictly positive.")
        if not (0 <= conv_a <= n_a) or not (0 <= conv_b <= n_b):
            raise ValueError("Conversions must satisfy 0 <= conversions <= visitors.")

        p_a = conv_a / n_a
        p_b = conv_b / n_b
        abs_lift = p_b - p_a
        rel_lift_pct = ((p_b - p_a) / p_a * 100.0) if p_a > 0 else float("inf") if p_b > 0 else 0.0

        # Handle identical zero/100% conversion edge case safely
        if (conv_a == 0 and conv_b == 0) or (conv_a == n_a and conv_b == n_b):
            z_stat, p_val = 0.0, 1.0
        else:
            z_stat, p_val = proportions_ztest([conv_b, conv_a], [n_b, n_a], alternative="two-sided")

        # Confidence interval for (p_B - p_A)
        z_crit = stats.norm.ppf(1.0 - alpha / 2.0)
        se_diff = np.sqrt((p_a * (1.0 - p_a) / n_a) + (p_b * (1.0 - p_b) / n_b))
        ci_low = float(abs_lift - z_crit * se_diff)
        ci_high = float(abs_lift + z_crit * se_diff)

        # Statistical Power & Minimum Required Sample Size per variant (Cohen's h)
        effect_h = abs(float(proportion_effectsize(p_b, p_a)))
        if effect_h > 1e-4:
            power_solver = NormalIndPower()
            req_n = int(np.ceil(power_solver.solve_power(effect_size=effect_h, power=target_power, alpha=alpha, ratio=1.0)))
            achieved_power = float(power_solver.power(effect_size=effect_h, nobs1=min(n_a, n_b), alpha=alpha, ratio=max(n_a, n_b) / min(n_a, n_b)))
        else:
            req_n = None
            achieved_power = alpha

        return {
            "rate_a": float(p_a),
            "rate_b": float(p_b),
            "abs_lift": float(abs_lift),
            "rel_lift_pct": float(rel_lift_pct),
            "z_stat": float(z_stat),
            "p_value": float(p_val),
            "lift_ci": (ci_low, ci_high),
            "is_significant": bool(p_val < alpha),
            "cohens_h": effect_h,
            "achieved_power": float(achieved_power),
            "required_n_per_variant": req_n,
            "is_underpowered": bool(achieved_power < target_power),
            "alpha": alpha,
            "target_power": target_power,
        }