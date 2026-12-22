"""Read-only HTML report generator for semantic, ensembles, and instance results."""

from __future__ import annotations

import html
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from scipy import stats

from ..shared.io_utils import ensure_dir, load_checkpoint

def _bootstrap_ci(values: np.ndarray, n_boot: int = 500, alpha: float = 0.05) -> tuple[float, float]:
    if len(values) == 0:
        return (0.0, 0.0)
    rng = np.random.default_rng(42)
    means = [float(np.mean(rng.choice(values, size=len(values), replace=True))) for _ in range(n_boot)]
    low = float(np.percentile(means, 100 * (alpha / 2)))
    high = float(np.percentile(means, 100 * (1 - alpha / 2)))
    return low, high

def _paired_stat_summary(df_per_img: pd.DataFrame, metric: str = "dice") -> str:
    """Compute paired Wilcoxon/Friedman test summary on per-image CSV (read-only)."""
    if df_per_img.empty or metric not in df_per_img.columns or "model" not in df_per_img.columns:
        return "<p>Insufficient data for statistical tests.</p>"

    pivot = df_per_img.pivot_table(index="image_name", columns="model", values=metric, aggfunc="mean").dropna()
    if pivot.shape[1] < 2 or pivot.shape[0] < 2:
        return "<p>At least 2 models and 2 paired images required for statistical tests.</p>"

    cols = list(pivot.columns)
    if len(cols) == 2:
        stat, pval = stats.wilcoxon(pivot[cols[0]], pivot[cols[1]])
        return f"<p><b>Wilcoxon ({html.escape(str(cols[0]))} vs {html.escape(str(cols[1]))})</b>: stat={stat:.4f}, p={pval:.4e}</p>"

    arrays = [pivot[c].values for c in cols]
    stat, pval = stats.friedmanchisquare(*arrays)
    return f"<p><b>Friedman ({len(cols)} models)</b>: stat={stat:.4f}, p={pval:.4e}</p>"

def _read_history_with_fallback(analysis_dir: Path, weights_dir: Path) -> list[str]:
    """Read history@*.csv or fallback to .pth checkpoints (read-only)."""
    items: list[str] = []
    for hcsv in sorted(analysis_dir.glob("history@*.csv")):
        df = pd.read_csv(hcsv)
        if not df.empty:
            items.append(f"<li>{html.escape(hcsv.name)}: {len(df)} epochs, final train_loss={df['train_loss'].iloc[-1]:.4f}</li>")
    if not items and weights_dir.exists():
        for pth in sorted(weights_dir.rglob("*.pth")):
            ckpt = load_checkpoint(pth, map_location="cpu")
            hist = ckpt.get("history", [])
            if hist:
                items.append(f"<li>{html.escape(pth.name)} (checkpoint fallback): {len(hist)} epochs</li>")
    return items

def generate_html_reports(
    analysis_dir: str | Path,
    weights_dir: str | Path | None = None,
) -> dict[str, Path]:
    """Generate compact read-only HTML reports from persisted CSVs in analysis_dir."""
    adir = Path(analysis_dir)
    ensure_dir(adir)
    wdir = Path(weights_dir) if weights_dir else adir
    reports: dict[str, Path] = {}

    sections = [
        ("semantic", "metrics_models_test.csv", "metrics_models_test_per_image.csv", "dice"),
        ("ensembles", "metrics_ensembles_test.csv", "metrics_ensembles_test_per_image.csv", "dice"),
        ("instance", "metrics_instances_test.csv", "metrics_instances_test_per_image.csv", "PQ"),
    ]

    hist_items = _read_history_with_fallback(adir, wdir)
    hist_html = "<ul>" + "".join(hist_items) + "</ul>" if hist_items else "<p>No training history found.</p>"

    for key, sum_name, per_name, stat_metric in sections:
        sum_path = adir / sum_name
        per_path = adir / per_name
        if not sum_path.exists():
            continue

        df_sum = pd.read_csv(sum_path)
        df_per = pd.read_csv(per_path) if per_path.exists() else pd.DataFrame()
        # Explicitly ignore any non-test rows if a `split` column is present.
        if not df_sum.empty and "split" in df_sum.columns:
            df_sum = df_sum[df_sum["split"] == "test"].copy()
        if not df_per.empty and "split" in df_per.columns:
            df_per = df_per[df_per["split"] == "test"].copy()
        stat_html = _paired_stat_summary(df_per, metric=stat_metric)

        ci_rows = []
        if not df_per.empty and stat_metric in df_per.columns:
            for mname, grp in df_per.groupby("model"):
                lo, hi = _bootstrap_ci(grp[stat_metric].dropna().values)
                ci_rows.append(f"<li>{html.escape(str(mname))} ({stat_metric} 95% CI): [{lo:.4f}, {hi:.4f}]</li>")
        ci_html = "<ul>" + "".join(ci_rows) + "</ul>" if ci_rows else ""

        html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head><meta charset="utf-8"><title>Report - {key}</title>
<style>body{{font-family:sans-serif;margin:2rem;}} table{{border-collapse:collapse;}} th,td{{border:1px solid #ccc;padding:6px 10px;}}</style>
</head>
<body>
<h1>Segmentation Report: {key.capitalize()}</h1>
<h2>Summary Metrics (Read-Only)</h2>
{df_sum.to_html(index=False)}
<h2>Statistical Tests &amp; Bootstrap 95% CI</h2>
{stat_html}
{ci_html}
<h2>Training Histories</h2>
{hist_html}
</body>
</html>"""
        out_path = adir / f"report_{key}.html"
        out_path.write_text(html_doc, encoding="utf-8")
        reports[key] = out_path

    return reports
