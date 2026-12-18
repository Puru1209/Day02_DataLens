---
title: DataLens
emoji: 🔍
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 6.34.0
app_file: app.py
pinned: false
---

# 🔍 DataLens — Automated Data Analysis & Statistical Inference Platform

[![Hugging Face Spaces](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Spaces-blue)](https://huggingface.co/spaces/Yell12/Day02_DataLens)
![Python](https://img.shields.io/badge/Python-3.12%2B-blue)
![DuckDB](https://img.shields.io/badge/DuckDB-2.0-yellow)
![Gradio](https://img.shields.io/badge/Gradio-6.34-orange)
![Tests](https://img.shields.io/badge/Pytest-20%20Passed-brightgreen)

**Day 02 / 30 — End-to-End AI & ML Engineering Series**

An interactive, production-hardened data analysis platform that ingests messy datasets (live HTTP URLs, CSV, TSV, Parquet, JSON), profiles and cleans them with a full audit log, executes sandboxed **DuckDB SQL**, and runs assumption-aware hypothesis tests, bootstrap confidence intervals, and A/B statistical power analysis.

## 🏗️ System Architecture

```text
Day02_DataLens/
├── core/
│   ├── ingestion.py     # Streaming URL fetcher (25 MB guard), latin-1/delimiter sniffer, sandboxed DuckDB SQL
│   ├── cleaning.py      # Auditable EDA, imputation, missingness flags, MAD/IQR outliers, Yeo-Johnson, FE
│   └── statistics.py    # Assumption-aware t-test/Mann-Whitney, ANOVA/Kruskal, Chi-Square/Fisher, Bootstrap, A/B Power
├── tests/
│   └── test_datalens.py # 20 offline automated tests (incl. 8 SQL-injection & file-read security probes)
├── app.py               # Event-driven Gradio 6 UI with per-session gr.State isolation
└── requirements.txt     # Reproducible dependencies for local & Hugging Face Spaces builds
```

## 🛡️ Engineering Robustness Highlights

| Challenge | Naive EDA Script | DataLens Production Approach |
| :--- | :--- | :--- |
| **Messy CSV Files** | `pd.read_csv()` crashes on `latin-1` or `;` delimiters | Auto-fallback (`utf-8-sig` → `utf-8` → `latin-1` → `cp1252`) + `csv.Sniffer` delimiter detection |
| **DuckDB SQL Security** | `duckdb.sql(user_input)` exposes host files (`read_csv`) | Isolated `:memory:` temp table + `SET enable_external_access = false` + `SELECT`/`WITH` allowlist |
| **Blind Hypothesis Testing** | Runs Student's t-test blindly on skewed data | Checks **Shapiro-Wilk** & **Levene's** first → routes between **Welch's t-test** & **Mann-Whitney U** + **Effect Sizes** |
| **Small 2×2 Contingency Tables** | Invalid Chi-Square when expected counts < 5 | Auto-flags $>20\%$ low expected counts & computes **Fisher's Exact Test** |
| **Underpowered A/B Tests** | Ships winners solely on `p < 0.05` | Computes **achieved power** & **minimum required sample size** via `statsmodels` (`NormalIndPower`) |
| **Concurrent Users** | Global DataFrame overwritten by next visitor | Per-session **`gr.State`** isolation for raw & active working datasets |

## 🚀 Run Locally

```bash
git clone https://github.com/Puru1209/Day02_DataLens.git
cd Day02_DataLens
pip install -r requirements.txt

# 1. Run 20 offline automated tests
python -m pytest -v

# 2. Launch Gradio dashboard (opens http://127.0.0.1:7860)
python app.py
```