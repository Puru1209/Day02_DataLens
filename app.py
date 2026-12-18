"""
app.py
DataLens — Automated Data Analysis, Sandboxed DuckDB SQL & Statistical Inference Platform.
Thin Gradio 6 presentation layer backed by tested engines in core/.
Uses per-session gr.State so concurrent users never share or overwrite datasets.
"""

import tempfile
import os
from typing import Any, List, Optional, Tuple

import gradio as gr
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from core.cleaning import DataCleaningEngine
from core.ingestion import SAMPLE_DATASETS, DataIngestionEngine, SQLAnalyticsEngine
from core.statistics import StatisticsEngine


# ---------------------------------------------------------------------
# Helper Functions (Column Lists, Figures, Dynamic Dropdown Updates)
# ---------------------------------------------------------------------
def _require_df(df: Optional[pd.DataFrame]) -> pd.DataFrame:
    if df is None or df.empty:
        raise gr.Error("Please load a dataset first in Tab 1 (Load & Profile).")
    return df


def _numeric_cols(df: pd.DataFrame) -> List[str]:
    return [
        c for c in df.columns
        if pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_bool_dtype(df[c])
    ]


def _group_cols(df: pd.DataFrame) -> List[str]:
    """Returns columns suitable for grouping (categorical, bool, or low-cardinality numeric)."""
    cols = []
    for c in df.columns:
        if not pd.api.types.is_numeric_dtype(df[c]) or pd.api.types.is_bool_dtype(df[c]):
            cols.append(c)
        elif df[c].nunique(dropna=True) <= 15:
            cols.append(c)
    return cols or list(df.columns)


def _unique_labels(df: pd.DataFrame, col: Optional[str]) -> List[str]:
    if not col or col not in df.columns:
        return []
    return [str(v) for v in df[col].dropna().unique()[:50]]


def _missingness_chart(df: pd.DataFrame) -> go.Figure:
    miss = df.isna().mean().sort_values(ascending=False) * 100.0
    miss = miss[miss > 0]
    fig = go.Figure()
    if miss.empty:
        fig.add_annotation(
            text="✅ Zero missing values across all columns!",
            xref="paper", yref="paper", x=0.5, y=0.5, showarrow=False,
            font=dict(size=16, color="#2ECC71"),
        )
    else:
        fig.add_trace(go.Bar(
            x=miss.index.tolist(),
            y=miss.values.round(2),
            marker_color="#F59E0B",
            text=[f"{v:.1f}%" for v in miss.values],
            textposition="outside",
        ))
    fig.update_layout(
        title="Missing Values by Column (%)",
        yaxis_title="Missing %",
        height=320,
        template="plotly_dark",
        margin=dict(l=40, r=20, t=50, b=60),
    )
    return fig


def _profile_outputs(df: pd.DataFrame, status_md: str) -> Tuple[Any, ...]:
    preview = df.head(50)
    schema = DataIngestionEngine.generate_schema_summary(df)
    miss_fig = _missingness_chart(df)
    desc = DataCleaningEngine.compute_descriptive_stats(df)
    return (status_md, preview, schema, miss_fig, desc)


def _dropdown_updates(df: pd.DataFrame) -> Tuple[Any, ...]:
    """Returns exact tuple of 13 gr.update() calls matching `all_dropdowns` order."""
    num = _numeric_cols(df)
    grp = _group_cols(df)

    n0 = num[0] if num else None
    n1 = num[1] if len(num) > 1 else n0
    g0 = grp[0] if grp else None
    g1 = grp[1] if len(grp) > 1 else g0

    g0_vals = _unique_labels(df, g0)
    ga = g0_vals[0] if g0_vals else None
    gb = g0_vals[1] if len(g0_vals) > 1 else ga

    return (
        gr.update(choices=num, value=n0),       # 1. outlier_col_dd
        gr.update(choices=num, value=n0),       # 2. fe_col_a_dd
        gr.update(choices=num, value=n1),       # 3. fe_col_b_dd
        gr.update(choices=num, value=n0),       # 4. trans_col_dd
        gr.update(choices=num, value=n0),       # 5. ht2_target_dd
        gr.update(choices=grp, value=g0),       # 6. ht2_group_dd
        gr.update(choices=g0_vals, value=ga),   # 7. ht2_ga_dd
        gr.update(choices=g0_vals, value=gb),   # 8. ht2_gb_dd
        gr.update(choices=num, value=n0),       # 9. anova_target_dd
        gr.update(choices=grp, value=g0),       # 10. anova_group_dd
        gr.update(choices=grp, value=g0),       # 11. chi_a_dd
        gr.update(choices=grp, value=g1),       # 12. chi_b_dd
        gr.update(choices=num, value=n0),       # 13. boot_col_dd
    )


def _format_meta(meta: dict) -> str:
    warn_txt = ""
    if meta["warnings"]:
        warn_txt = "\n\n**Ingestion Notes:**\n" + "\n".join(f"- ⚠️ {w}" for w in meta["warnings"])
    return (
        f"### ✅ Dataset Loaded\n"
        f"- **Source:** `{meta['source']}`\n"
        f"- **Shape:** `{meta['rows']:,}` rows × `{meta['cols']}` columns | **Memory:** `{meta['memory_mb']} MB`\n"
        f"- **Encoding:** `{meta['encoding_used']}` | **Delimiter:** `{repr(meta['delimiter_used'])}`"
        f"{warn_txt}"
    )


# ---------------------------------------------------------------------
# Event Handlers
# ---------------------------------------------------------------------
def load_sample_dataset(sample_name: str):
    try:
        df, meta = DataIngestionEngine.load_from_url(SAMPLE_DATASETS[sample_name])
        return (df, df.copy(), *_profile_outputs(df, _format_meta(meta)), *_dropdown_updates(df))
    except Exception as exc:
        raise gr.Error(f"Failed to fetch sample dataset: {exc}")


def load_url_dataset(url: str):
    try:
        df, meta = DataIngestionEngine.load_from_url(url)
        return (df, df.copy(), *_profile_outputs(df, _format_meta(meta)), *_dropdown_updates(df))
    except Exception as exc:
        raise gr.Error(f"Failed to load URL: {exc}")


def load_uploaded_file(filepath: Optional[str]):
    if not filepath:
        raise gr.Error("Please select a CSV, TSV, Parquet, or JSON file to upload.")
    try:
        df, meta = DataIngestionEngine.load_from_file(filepath)
        return (df, df.copy(), *_profile_outputs(df, _format_meta(meta)), *_dropdown_updates(df))
    except Exception as exc:
        raise gr.Error(f"Failed to parse uploaded file: {exc}")


def run_outlier_scan(df, method: str, threshold: float, plot_col: Optional[str]):
    df = _require_df(df)
    summary, bounds = DataCleaningEngine.detect_outliers(df, method=method.lower(), threshold=float(threshold))

    fig = go.Figure()
    if plot_col and plot_col in df.columns:
        vals = pd.to_numeric(df[plot_col], errors="coerce").dropna()
        fig.add_trace(go.Box(x=vals, name=plot_col, boxpoints="outliers", marker_color="#00D4FF"))
        if plot_col in bounds:
            lo, hi = bounds[plot_col]
            if np.isfinite(lo):
                fig.add_vline(x=lo, line_dash="dash", line_color="#FF4B4B", annotation_text="Lower Fence")
            if np.isfinite(hi):
                fig.add_vline(x=hi, line_dash="dash", line_color="#FF4B4B", annotation_text="Upper Fence")
        fig.update_layout(title=f"Outlier Inspection: {plot_col} ({method.upper()}, threshold={threshold})", height=300, template="plotly_dark")
    return summary, fig


def apply_cleaning(df, drop_dups, num_imp, cat_imp, add_flags, out_action, out_method, out_thresh):
    df = _require_df(df)
    cleaned, audit = DataCleaningEngine.clean_dataset(
        df,
        drop_duplicates=bool(drop_dups),
        numeric_impute=num_imp,
        categorical_impute=cat_imp,
        add_missing_flags=bool(add_flags),
        outlier_action=out_action,
        outlier_method=out_method.lower(),
        outlier_threshold=float(out_thresh),
    )
    audit_md = "### 📋 Cleaning Audit Log\n" + "\n".join(f"- {line}" for line in audit)
    status_md = f"### ✨ Active Dataset Updated (Cleaned)\n- **Shape:** `{cleaned.shape[0]:,}` rows × `{cleaned.shape[1]}` columns"
    return (cleaned, audit_md, *_profile_outputs(cleaned, status_md), *_dropdown_updates(cleaned))


def reset_to_raw(raw_df):
    raw_df = _require_df(raw_df)
    restored = raw_df.copy()
    status_md = f"### ↩️ Restored Original Raw Dataset\n- **Shape:** `{restored.shape[0]:,}` rows × `{restored.shape[1]}` columns"
    return (restored, "Restored active dataset back to the original uploaded/fetched raw copy.", *_profile_outputs(restored, status_md), *_dropdown_updates(restored))


def export_cleaned_csv(df) -> str:
    df = _require_df(df)
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".csv", prefix="datalens_cleaned_")
    df.to_csv(tmp.name, index=False)
    tmp.close()
    return tmp.name


def run_feature_engineering(df, col_a, operation, col_b, n_bins, new_name):
    df = _require_df(df)
    try:
        updated, created_col, msg = DataCleaningEngine.engineer_feature(
            df, col_a=col_a, operation=operation, col_b=col_b, n_bins=int(n_bins), new_name=new_name or None
        )
        status_md = f"### 🧩 Active Dataset Updated (+`{created_col}`)\n- **Shape:** `{updated.shape[0]:,}` rows × `{updated.shape[1]}` columns"
        return (updated, f"✅ {msg}", *_profile_outputs(updated, status_md), *_dropdown_updates(updated))
    except Exception as exc:
        raise gr.Error(str(exc))


def run_transform_preview(df, col, transform, scale):
    df = _require_df(df)
    try:
        raw = pd.to_numeric(df[col], errors="coerce").dropna()
        out_s, info = DataCleaningEngine.transform_and_scale(df, col, transform=transform, scale=scale)

        fig = make_subplots(rows=1, cols=2, subplot_titles=(f"Before: {col} (Skew={info['skew_before']})", f"After: {transform} + {scale} (Skew={info['skew_after']})"))
        fig.add_trace(go.Histogram(x=raw, marker_color="#94A3B8", name="Before"), row=1, col=1)
        fig.add_trace(go.Histogram(x=out_s, marker_color="#00D4FF", name="After"), row=1, col=2)
        fig.update_layout(height=360, template="plotly_dark", showlegend=False)

        notes = "\n".join(f"- {n}" for n in info["notes"]) if info["notes"] else "- Applied cleanly."
        summary_md = (
            f"**Skewness:** `{info['skew_before']}` → **`{info['skew_after']}`** | "
            f"**Mean After:** `{info['mean_after']}` | **Std After:** `{info['std_after']}`\n{notes}"
        )
        return fig, summary_md
    except Exception as exc:
        raise gr.Error(str(exc))


def run_correlation(df, method: str):
    df = _require_df(df)
    try:
        mat, pairs = DataCleaningEngine.compute_correlation(df, method=method.lower(), top_k=12)
        fig = go.Figure(data=go.Heatmap(
            z=mat.values.round(3),
            x=mat.columns.tolist(),
            y=mat.index.tolist(),
            colorscale="RdBu",
            zmid=0 if method.lower() != "covariance" else None,
            text=np.round(mat.values, 2),
            texttemplate="%{text}",
        ))
        fig.update_layout(title=f"{method.title()} Matrix", height=460, template="plotly_dark")
        return fig, pairs
    except Exception as exc:
        raise gr.Error(str(exc))


def run_sql(df, query: str, max_rows: int):
    df = _require_df(df)
    try:
        res_df, status = SQLAnalyticsEngine.run_query(df, query, max_rows=int(max_rows))
        return res_df, f"✅ {status}"
    except Exception as exc:
        return pd.DataFrame(), f"🛑 **SQL Error / Security Guard:** {exc}"


def update_group_value_choices(df, group_col: str):
    if df is None or not group_col or group_col not in df.columns:
        return gr.update(choices=[], value=None), gr.update(choices=[], value=None)
    vals = _unique_labels(df, group_col)
    return gr.update(choices=vals, value=vals[0] if vals else None), gr.update(choices=vals, value=vals[1] if len(vals) > 1 else (vals[0] if vals else None))


def run_two_group_test(df, target_col, group_col, ga, gb, alpha):
    df = _require_df(df)
    try:
        res = StatisticsEngine.compare_two_groups(df, target_col, group_col, ga, gb, alpha=float(alpha))
        verdict = "✅ **Statistically Significant** (Reject H₀)" if res["is_significant"] else "⚪ **Not Significant** (Fail to Reject H₀)"
        md = (
            f"### {verdict}\n"
            f"- **Recommended Test:** `{res['recommended_test']}` (**p = `{res['recommended_p']:.4e}`**)\n"
            f"- **Group `{res['group_a']}`** (n={res['n_a']}): Mean = `{res['mean_a']:.4f}`, Median = `{res['median_a']:.4f}`\n"
            f"- **Group `{res['group_b']}`** (n={res['n_b']}): Mean = `{res['mean_b']:.4f}`, Median = `{res['median_b']:.4f}`\n"
            f"- **Mean Difference:** `{res['mean_diff']:.4f}` | **Bootstrap 95% CI:** `[{res['boot_diff_ci'][0]:.4f}, {res['boot_diff_ci'][1]:.4f}]`\n"
            f"- **Effect Size (Cohen's d):** `{res['cohens_d']:.3f}` (**{res['effect_label']}**)\n"
            f"- **Both Tests:** Welch's t = `{res['welch_t']:.3f}` (p=`{res['welch_p']:.3e}`) | Mann-Whitney U = `{res['mann_whitney_u']:.1f}` (p=`{res['mann_whitney_p']:.3e}`)\n"
            f"- **Assumptions:** Levene equal-variance p = `{res['levene_p']:.4f}` ({'Pass' if res['equal_var'] else 'Unequal'})"
        )
        fig = go.Figure()
        fig.add_trace(go.Violin(y=res["values_a"], name=f"{group_col}={res['group_a']}", box_visible=True, meanline_visible=True, line_color="#00D4FF"))
        fig.add_trace(go.Violin(y=res["values_b"], name=f"{group_col}={res['group_b']}", box_visible=True, meanline_visible=True, line_color="#F59E0B"))
        fig.update_layout(title=f"{target_col} Distribution: {res['group_a']} vs {res['group_b']}", height=380, template="plotly_dark")
        return md, fig
    except Exception as exc:
        raise gr.Error(str(exc))


def run_anova_test(df, target_col, group_col, alpha):
    df = _require_df(df)
    try:
        res = StatisticsEngine.compare_multiple_groups(df, target_col, group_col, alpha=float(alpha))
        verdict = "✅ **Statistically Significant** (At least one group differs)" if res["is_significant"] else "⚪ **Not Significant**"
        md = (
            f"### {verdict}\n"
            f"- **Recommended Test:** `{res['recommended_test']}` (**p = `{res['recommended_p']:.4e}`**)\n"
            f"- **One-Way ANOVA:** F = `{res['anova_f']:.3f}` (p=`{res['anova_p']:.3e}`) | "
            f"**Kruskal-Wallis:** H = `{res['kruskal_h']:.3f}` (p=`{res['kruskal_p']:.3e}`)\n"
            f"- **Effect Size (Eta-squared η²):** `{res['eta_squared']:.4f}` (**{res['effect_label']}**)"
        )
        work = df[[group_col, target_col]].copy()
        work[group_col] = work[group_col].astype(str)
        work = work[work[group_col].isin(res["labels"])]
        fig = go.Figure()
        for lbl in res["labels"]:
            vals = pd.to_numeric(work.loc[work[group_col] == lbl, target_col], errors="coerce").dropna()
            fig.add_trace(go.Box(y=vals, name=lbl))
        fig.update_layout(title=f"{target_col} Across {group_col} Groups", height=380, template="plotly_dark")
        return md, res["summary_df"], fig
    except Exception as exc:
        raise gr.Error(str(exc))


def run_chi_square(df, col_a, col_b, alpha):
    df = _require_df(df)
    try:
        res = StatisticsEngine.chi_square_test(df, col_a, col_b, alpha=float(alpha))
        verdict = "✅ **Significant Association** (Variables are NOT independent)" if res["is_significant"] else "⚪ **No Significant Association**"
        fisher_txt = f" | **Fisher's Exact p:** `{res['fisher_p']:.4e}`" if res["fisher_p"] is not None else ""
        md = (
            f"### {verdict}\n"
            f"- **Chi-Square:** χ² = `{res['chi2']:.3f}`, dof = `{res['dof']}`, p = `{res['p_value']:.4e}`{fisher_txt}\n"
            f"- **Effect Size (Cramér's V):** `{res['cramers_v']:.3f}` (**{res['effect_label']}**)\n"
            f"- **Assumption Check:** {res['note']}"
        )
        return md, res["contingency_table"]
    except Exception as exc:
        raise gr.Error(str(exc))


def run_bootstrap(df, col, stat_fn, n_boot, confidence):
    df = _require_df(df)
    try:
        vals = pd.to_numeric(df[col], errors="coerce").dropna().to_numpy()
        res = StatisticsEngine.bootstrap_ci(vals, stat_fn=stat_fn, n_boot=int(n_boot), confidence=float(confidence))
        fig = go.Figure()
        fig.add_trace(go.Histogram(x=res["boot_distribution"], nbinsx=45, marker_color="#A855F7", name="Bootstrap Replicates"))
        fig.add_vline(x=res["observed"], line_color="#00D4FF", line_width=3, annotation_text=f"Obs={res['observed']:.3f}")
        fig.add_vline(x=res["ci_low"], line_dash="dash", line_color="#2ECC71", annotation_text=f"Low={res['ci_low']:.3f}")
        fig.add_vline(x=res["ci_high"], line_dash="dash", line_color="#2ECC71", annotation_text=f"High={res['ci_high']:.3f}")
        fig.update_layout(title=f"Bootstrap Sampling Distribution of {stat_fn.title()}({col}) ({n_boot:,} resamples)", height=360, template="plotly_dark")
        md = (
            f"**Observed {stat_fn.title()}:** `{res['observed']:.4f}` (n={res['n']:,}) | "
            f"**{int(confidence*100)}% CI:** `[{res['ci_low']:.4f}, {res['ci_high']:.4f}]` | "
            f"**Bootstrap SE:** `{res['boot_se']:.4f}`"
        )
        return md, fig
    except Exception as exc:
        raise gr.Error(str(exc))


def run_ab_test(conv_a, n_a, conv_b, n_b, alpha, power):
    try:
        res = StatisticsEngine.ab_test_proportions(int(conv_a), int(n_a), int(conv_b), int(n_b), alpha=float(alpha), target_power=float(power))
        sig_txt = "✅ **Statistically Significant**" if res["is_significant"] else "⚪ **Not Statistically Significant**"
        pwr_txt = (
            f"⚠️ **UNDERPOWERED** ({res['achieved_power']*100:.1f}% < {power*100:.0f}% target — avoid declaring a winner early!)"
            if res["is_underpowered"]
            else f"✅ **Adequately Powered** ({res['achieved_power']*100:.1f}% ≥ {power*100:.0f}% target)"
        )
        req_str = f"`{res['required_n_per_variant']:,}` visitors / variant" if res["required_n_per_variant"] else "N/A (0% lift)"
        rel_str = f"{res['rel_lift_pct']:+.2f}%" if np.isfinite(res["rel_lift_pct"]) else "∞"

        md = (
            f"### {sig_txt}\n"
            f"- **Control (A):** `{res['rate_a']*100:.2f}%` | **Treatment (B):** `{res['rate_b']*100:.2f}%`\n"
            f"- **Absolute Lift:** `{res['abs_lift']*100:+.2f}%` | **Relative Lift:** `{rel_str}`\n"
            f"- **{int((1-alpha)*100)}% CI of Absolute Lift:** `[{res['lift_ci'][0]*100:+.2f}%, {res['lift_ci'][1]*100:+.2f}%]`\n"
            f"- **Two-Proportion Z-test:** Z = `{res['z_stat']:.3f}`, **p = `{res['p_value']:.4f}`**\n"
            f"- **Power Check:** {pwr_txt}\n"
            f"- **Required Sample Size for {int(power*100)}% Power:** {req_str}"
        )

        fig = make_subplots(rows=1, cols=2, subplot_titles=("Conversion Rate Comparison (%)", "Absolute Lift & Confidence Interval (%)"))
        fig.add_trace(go.Bar(x=["Control (A)", "Treatment (B)"], y=[res["rate_a"]*100, res["rate_b"]*100], marker_color=["#94A3B8", "#00D4FF"], text=[f"{res['rate_a']*100:.2f}%", f"{res['rate_b']*100:.2f}%"], textposition="outside"), row=1, col=1)
        fig.add_trace(go.Scatter(
            x=["Lift (B - A)"],
            y=[res["abs_lift"]*100],
            error_y=dict(type="data", array=[(res["lift_ci"][1] - res["abs_lift"])*100], arrayminus=[(res["abs_lift"] - res["lift_ci"][0])*100], visible=True),
            mode="markers",
            marker=dict(size=14, color="#2ECC71" if res["is_significant"] else "#F59E0B"),
        ), row=1, col=2)
        fig.add_hline(y=0, line_dash="dash", line_color="#FF4B4B", row=1, col=2)
        fig.update_layout(height=360, template="plotly_dark", showlegend=False)
        return md, fig
    except Exception as exc:
        raise gr.Error(str(exc))


# ---------------------------------------------------------------------
# Build Gradio Blocks UI
# ---------------------------------------------------------------------
with gr.Blocks(title="DataLens — Automated Data Analysis Platform") as demo:
    # Per-session isolated DataFrames (raw snapshot + active working copy)
    raw_df_state = gr.State(value=None)
    active_df_state = gr.State(value=None)

    gr.Markdown(
        "# 🔍 DataLens — Automated Data Analysis & Statistical Inference Platform\n"
        "*Day 02 / 30 · Live HTTP Ingestion · Sandboxed DuckDB SQL · Auditable Cleaning · Assumption-Aware Statistics · A/B Power Lab*"
    )

    with gr.Tabs():
        # TAB 1: LOAD & PROFILE
        with gr.Tab("1. Load & Profile"):
            with gr.Row():
                with gr.Column():
                    sample_dd = gr.Dropdown(label="Built-in Live Public Datasets", choices=list(SAMPLE_DATASETS.keys()), value="Titanic (Classic Messy Dataset)")
                    load_sample_btn = gr.Button("Load Sample Dataset", variant="primary")
                with gr.Column():
                    url_tb = gr.Textbox(label="Or Paste Public CSV/Parquet/JSON URL", placeholder="https://raw.githubusercontent.com/.../data.csv")
                    load_url_btn = gr.Button("Fetch from URL")
                with gr.Column():
                    file_up = gr.File(label="Or Upload Local File (CSV, TSV, Parquet, JSON)", file_types=[".csv", ".tsv", ".parquet", ".json"], type="filepath")
                    load_file_btn = gr.Button("Load Uploaded File")

            status_md = gr.Markdown("👆 Load a built-in dataset, fetch a URL, or upload a messy CSV to begin.")
            with gr.Row():
                missing_plot = gr.Plot(label="Missing Values")
            gr.Markdown("### Schema & Semantic Role Summary")
            schema_df = gr.Dataframe(interactive=False, wrap=True)
            gr.Markdown("### Descriptive Statistics (Numeric Columns)")
            desc_df = gr.Dataframe(interactive=False, wrap=True)
            gr.Markdown("### Dataset Preview (First 50 Rows)")
            preview_df = gr.Dataframe(interactive=False)

        # TAB 2: CLEAN, OUTLIERS & FEATURES
        with gr.Tab("2. Clean, Outliers & Features"):
            gr.Markdown("### 🔎 Outlier Inspector (MAD Modified Z-Score vs IQR)")
            with gr.Row():
                out_scan_method = gr.Radio(["MAD", "IQR"], value="MAD", label="Detection Method")
                out_scan_thresh = gr.Slider(1.0, 5.0, value=3.5, step=0.1, label="Threshold (MAD≈3.5, IQR≈1.5)")
                outlier_col_dd = gr.Dropdown(label="Column to Visualize", choices=[])
                scan_out_btn = gr.Button("Scan Outliers", variant="primary")
            outlier_summary_df = gr.Dataframe(interactive=False)
            outlier_plot = gr.Plot()

            gr.Markdown("---\n### 🧹 Auditable Cleaning Pipeline")
            with gr.Row():
                drop_dups_cb = gr.Checkbox(value=True, label="Drop Exact Duplicates")
                add_flags_cb = gr.Checkbox(value=True, label="Add *_was_missing Indicator Flags")
                num_imp_dd = gr.Dropdown(["median", "mean", "zero", "drop_rows", "none"], value="median", label="Numeric Imputation")
                cat_imp_dd = gr.Dropdown(["mode", "missing_label", "drop_rows", "none"], value="mode", label="Categorical Imputation")
            with gr.Row():
                out_action_dd = gr.Dropdown(["none", "winsorize", "remove"], value="winsorize", label="Outlier Action (Winsorize = Safe Cap)")
                out_clean_method = gr.Dropdown(["IQR", "MAD"], value="IQR", label="Outlier Fence Method")
                out_clean_thresh = gr.Slider(1.0, 5.0, value=1.5, step=0.1, label="Fence Threshold")
            with gr.Row():
                clean_btn = gr.Button("Apply Cleaning Pipeline", variant="primary")
                reset_btn = gr.Button("Reset to Raw Dataset")
                export_btn = gr.Button("Export Cleaned CSV")
            audit_md = gr.Markdown()
            export_file = gr.File(label="Download Exported CSV")

            gr.Markdown("---\n### 🧩 Quick Feature Engineering")
            with gr.Row():
                fe_col_a_dd = gr.Dropdown(label="Column A", choices=[])
                fe_op_dd = gr.Dropdown(["ratio", "product", "difference", "sum", "quantile_bin"], value="quantile_bin", label="Operation")
                fe_col_b_dd = gr.Dropdown(label="Column B (ignored for quantile_bin)", choices=[])
                fe_bins_sl = gr.Slider(2, 10, value=4, step=1, label="Bins (quantile_bin)")
                fe_name_tb = gr.Textbox(label="New Column Name (optional)")
                fe_btn = gr.Button("Create Feature")
            fe_status_md = gr.Markdown()

        # TAB 3: TRANSFORM & CORRELATIONS
        with gr.Tab("3. Transform & Correlations"):
            gr.Markdown("### 📈 Skewness Transforms & Scaling (Before vs. After)")
            with gr.Row():
                trans_col_dd = gr.Dropdown(label="Numeric Column", choices=[])
                trans_fn_dd = gr.Dropdown(["none", "log1p", "yeo-johnson"], value="yeo-johnson", label="Power Transform")
                scale_fn_dd = gr.Dropdown(["none", "standard", "minmax", "robust"], value="robust", label="Scaler")
                trans_btn = gr.Button("Preview Transform", variant="primary")
            trans_summary_md = gr.Markdown()
            trans_plot = gr.Plot()

            gr.Markdown("---\n### 🔗 Correlation & Covariance Explorer")
            with gr.Row():
                corr_method_dd = gr.Radio(["Pearson", "Spearman", "Covariance"], value="Spearman", label="Method")
                corr_btn = gr.Button("Compute Matrix", variant="primary")
            corr_plot = gr.Plot()
            corr_pairs_df = gr.Dataframe(interactive=False, label="Top Strongest Feature Pairs")

        # TAB 4: DUCKDB SQL STUDIO
        with gr.Tab("4. DuckDB SQL Studio"):
            gr.Markdown(
                "### 🦆 Sandboxed In-Memory DuckDB SQL\n"
                "Query the active dataset as table **`dataset`**. Only read-only `SELECT` / `WITH` queries are permitted "
                "(external file & network access are disabled at the engine level)."
            )
            sql_code = gr.Code(
                value="SELECT *\nFROM dataset\nLIMIT 20;",
                language="sql",
                label="SQL Query (table name: dataset)",
                lines=6,
            )
            with gr.Row():
                sql_max_rows = gr.Slider(10, 5000, value=500, step=10, label="Max Output Rows")
                sql_btn = gr.Button("Run SQL Query", variant="primary")
            sql_status_md = gr.Markdown()
            sql_result_df = gr.Dataframe(interactive=False)

        # TAB 5: HYPOTHESIS TESTING & BOOTSTRAP
        with gr.Tab("5. Hypothesis & Bootstrap"):
            with gr.Accordion("A. Two-Group Comparison (Welch's t-test vs Mann-Whitney U)", open=True):
                with gr.Row():
                    ht2_target_dd = gr.Dropdown(label="Numeric Target", choices=[])
                    ht2_group_dd = gr.Dropdown(label="Grouping Column", choices=[])
                    ht2_ga_dd = gr.Dropdown(label="Group A", choices=[])
                    ht2_gb_dd = gr.Dropdown(label="Group B", choices=[])
                    ht2_alpha = gr.Slider(0.001, 0.10, value=0.05, step=0.005, label="α")
                ht2_btn = gr.Button("Run 2-Group Test", variant="primary")
                ht2_md = gr.Markdown()
                ht2_plot = gr.Plot()

            with gr.Accordion("B. Multi-Group Comparison (One-Way ANOVA vs Kruskal-Wallis)", open=False):
                with gr.Row():
                    anova_target_dd = gr.Dropdown(label="Numeric Target", choices=[])
                    anova_group_dd = gr.Dropdown(label="Grouping Column (3+ groups)", choices=[])
                    anova_alpha = gr.Slider(0.001, 0.10, value=0.05, step=0.005, label="α")
                anova_btn = gr.Button("Run ANOVA / Kruskal-Wallis", variant="primary")
                anova_md = gr.Markdown()
                anova_df = gr.Dataframe(interactive=False)
                anova_plot = gr.Plot()

            with gr.Accordion("C. Categorical Independence (Chi-Square & Fisher's Exact Fallback)", open=False):
                with gr.Row():
                    chi_a_dd = gr.Dropdown(label="Categorical Column A", choices=[])
                    chi_b_dd = gr.Dropdown(label="Categorical Column B", choices=[])
                    chi_alpha = gr.Slider(0.001, 0.10, value=0.05, step=0.005, label="α")
                chi_btn = gr.Button("Run Chi-Square Test", variant="primary")
                chi_md = gr.Markdown()
                chi_df = gr.Dataframe(interactive=False, label="Contingency Table")

            with gr.Accordion("D. Distribution-Free Bootstrap Confidence Interval", open=False):
                with gr.Row():
                    boot_col_dd = gr.Dropdown(label="Numeric Column", choices=[])
                    boot_stat_dd = gr.Radio(["mean", "median"], value="mean", label="Statistic")
                    boot_n_sl = gr.Slider(500, 5000, value=2000, step=250, label="Resamples")
                    boot_conf_dd = gr.Dropdown([0.90, 0.95, 0.99], value=0.95, label="Confidence Level")
                boot_btn = gr.Button("Run Bootstrap CI", variant="primary")
                boot_md = gr.Markdown()
                boot_plot = gr.Plot()

        # TAB 6: A/B TESTING & POWER LAB
        with gr.Tab("6. A/B Testing & Power Lab"):
            gr.Markdown("### 🧪 Two-Proportion Z-Test & Statistical Power Calculator (Works Standalone)")
            with gr.Row():
                ab_ca = gr.Number(value=120, label="Control Conversions (A)", precision=0)
                ab_na = gr.Number(value=1000, label="Control Visitors (n_A)", precision=0)
                ab_cb = gr.Number(value=155, label="Treatment Conversions (B)", precision=0)
                ab_nb = gr.Number(value=1000, label="Treatment Visitors (n_B)", precision=0)
            with gr.Row():
                ab_alpha = gr.Slider(0.005, 0.10, value=0.05, step=0.005, label="Significance Level (α)")
                ab_power = gr.Slider(0.50, 0.99, value=0.80, step=0.01, label="Target Power (1 - β)")
                ab_btn = gr.Button("Analyze A/B Test", variant="primary")
            ab_md = gr.Markdown()
            ab_plot = gr.Plot()

    # Exact list of 13 dropdowns matching _dropdown_updates()
    all_dropdowns = [
        outlier_col_dd, fe_col_a_dd, fe_col_b_dd, trans_col_dd,
        ht2_target_dd, ht2_group_dd, ht2_ga_dd, ht2_gb_dd,
        anova_target_dd, anova_group_dd, chi_a_dd, chi_b_dd, boot_col_dd,
    ]

    profile_targets = [status_md, preview_df, schema_df, missing_plot, desc_df]

    # Wire Tab 1 events
    load_sample_btn.click(load_sample_dataset, inputs=[sample_dd], outputs=[raw_df_state, active_df_state, *profile_targets, *all_dropdowns])
    load_url_btn.click(load_url_dataset, inputs=[url_tb], outputs=[raw_df_state, active_df_state, *profile_targets, *all_dropdowns])
    load_file_btn.click(load_uploaded_file, inputs=[file_up], outputs=[raw_df_state, active_df_state, *profile_targets, *all_dropdowns])

    # Wire Tab 2 events
    scan_out_btn.click(run_outlier_scan, inputs=[active_df_state, out_scan_method, out_scan_thresh, outlier_col_dd], outputs=[outlier_summary_df, outlier_plot])
    clean_btn.click(apply_cleaning, inputs=[active_df_state, drop_dups_cb, num_imp_dd, cat_imp_dd, add_flags_cb, out_action_dd, out_clean_method, out_clean_thresh], outputs=[active_df_state, audit_md, *profile_targets, *all_dropdowns])
    reset_btn.click(reset_to_raw, inputs=[raw_df_state], outputs=[active_df_state, audit_md, *profile_targets, *all_dropdowns])
    export_btn.click(export_cleaned_csv, inputs=[active_df_state], outputs=[export_file])
    fe_btn.click(run_feature_engineering, inputs=[active_df_state, fe_col_a_dd, fe_op_dd, fe_col_b_dd, fe_bins_sl, fe_name_tb], outputs=[active_df_state, fe_status_md, *profile_targets, *all_dropdowns])

    # Wire Tab 3 events
    trans_btn.click(run_transform_preview, inputs=[active_df_state, trans_col_dd, trans_fn_dd, scale_fn_dd], outputs=[trans_plot, trans_summary_md])
    corr_btn.click(run_correlation, inputs=[active_df_state, corr_method_dd], outputs=[corr_plot, corr_pairs_df])

    # Wire Tab 4 events
    sql_btn.click(run_sql, inputs=[active_df_state, sql_code, sql_max_rows], outputs=[sql_result_df, sql_status_md])

    # Wire Tab 5 events
    ht2_group_dd.change(update_group_value_choices, inputs=[active_df_state, ht2_group_dd], outputs=[ht2_ga_dd, ht2_gb_dd])
    ht2_btn.click(run_two_group_test, inputs=[active_df_state, ht2_target_dd, ht2_group_dd, ht2_ga_dd, ht2_gb_dd, ht2_alpha], outputs=[ht2_md, ht2_plot])
    anova_btn.click(run_anova_test, inputs=[active_df_state, anova_target_dd, anova_group_dd, anova_alpha], outputs=[anova_md, anova_df, anova_plot])
    chi_btn.click(run_chi_square, inputs=[active_df_state, chi_a_dd, chi_b_dd, chi_alpha], outputs=[chi_md, chi_df])
    boot_btn.click(run_bootstrap, inputs=[active_df_state, boot_col_dd, boot_stat_dd, boot_n_sl, boot_conf_dd], outputs=[boot_md, boot_plot])

    # Wire Tab 6 events
    ab_btn.click(run_ab_test, inputs=[ab_ca, ab_na, ab_cb, ab_nb, ab_alpha, ab_power], outputs=[ab_md, ab_plot])


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 7860))
    demo.launch(
        server_name="0.0.0.0",
        server_port=port,
        ssr_mode=False,
        theme=gr.themes.Soft(),
    )