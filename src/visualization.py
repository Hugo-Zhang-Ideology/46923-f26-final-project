"""Step 4 distribution and correlation plots.

Regression diagnostics are implemented in :mod:`src.evaluation` so that all
four diagnostic figures share the same validated response and design matrix.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


def save_plots(panel: pd.DataFrame, factors: pd.DataFrame, corr: pd.DataFrame, pred, cfg: dict, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(10, 8))
    sns.heatmap(corr, cmap="vlag", center=0, xticklabels=False, yticklabels=False)
    plt.title("Candidate-variable correlation")
    plt.tight_layout(); plt.savefig(out_dir / "correlation.png", dpi=150); plt.close()

    stocks = cfg.get("kde_stocks") or panel[cfg["stock_col"]].drop_duplicates().head(4).tolist()
    unknown = sorted(set(stocks) - set(panel[cfg["stock_col"]]))
    if unknown:
        raise ValueError(f"kde_stocks not found in the panel: {unknown}")
    plot_data = pd.concat([panel[[cfg["stock_col"], "feature_date"]], factors], axis=1)
    for col in factors.columns:
        plt.figure(figsize=(8, 5))
        for stock in stocks:
            s = plot_data.loc[plot_data[cfg["stock_col"]] == stock, col]
            if s.nunique() > 1:
                sns.kdeplot(s, label=stock, bw_adjust=float(cfg.get("kde_bw_adjust", 1.0)))
        plt.title(f"{col} KDE | full sample {panel.feature_date.min().date()} to {panel.feature_date.max().date()}")
        plt.legend(); plt.tight_layout(); plt.savefig(out_dir / f"kde_{col}.png", dpi=150); plt.close()
