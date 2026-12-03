"""Run every config in configs/ and collect the results in one table.

    python run_all.py                 # run all configs
    python run_all.py baseline ewm    # run only these

Each config gets its own folder in outputs/<timestamp>_<name>/ (plots, coefficients,
clusters, ...). The summary of all runs is written to results/summary.csv.

Columns of results/summary.csv
    R2                 in-sample R^2 of the full model (factors + ivol_t)
    R2_ivol_only       in-sample R^2 of the benchmark that uses ivol_t alone
    gain_in_sample     share of the benchmark's squared error removed by adding the factors
    gain_out_of_sample same, but fitted on Jan-Sep and scored on Oct-Dec (every step,
                       including clustering and PCA, is refitted on Jan-Sep only)
    p_factor_k         two-way clustered p-value of each factor
    cluster_sizes      number of variables in each cluster
    output_dir         folder with this run's plots and tables
"""

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("MPLCONFIGDIR", str(Path(".mplconfig").resolve()))

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from src.data import load_and_validate
from src.pipeline import ResearchPipeline, load_config, run

SPLIT_DATE = "2025-10-01"  # train: before this date; test: on/after it


def out_of_sample_gain(cfg: dict) -> float:
    """1 - SSE(model) / SSE(ivol-only) on the test period, both fitted on the train period."""
    raw, _ = load_and_validate(cfg["data"]["path"], cfg["data"])
    dates = pd.to_datetime(raw[cfg["data"]["date_col"]])
    train = raw.loc[dates < SPLIT_DATE]
    pipe = ResearchPipeline(cfg).fit(train)

    # Predict on the full panel so trailing smoothing can use September history,
    # then keep only the test-period rows.
    pred = pipe.predict(raw)
    from src.data import construct_target
    panel, _ = construct_target(raw, cfg["data"])
    keys = [cfg["data"]["stock_col"], "feature_date"]
    test = pred.merge(panel[keys + ["target", cfg["data"]["ivol_col"]]], on=keys)
    test = test.loc[pd.to_datetime(test["feature_date"]) >= SPLIT_DATE].dropna(subset=["target"])

    ivol = cfg["data"]["ivol_col"]
    bench = LinearRegression().fit(pipe.model_data_[[ivol]], pipe.model_data_["target"])
    bench_pred = bench.predict(test[[ivol]])
    sse_model = np.sum((test["target"] - test["prediction"]) ** 2)
    sse_bench = np.sum((test["target"] - bench_pred) ** 2)
    return float(1 - sse_model / sse_bench)


def summarize(cfg: dict, out: Path, oos: float) -> dict:
    m = json.loads((out / "metrics.json").read_text())
    coef = pd.read_csv(out / "coefficients.csv").set_index("term")
    sizes = pd.read_csv(out / "clusters.csv").groupby("cluster").size()
    c = cfg
    return {
        "run": c["name"],
        "scaler": c["preprocessing"]["scaler"],
        "smoothing": c["smoothing"]["method"]
        + {"rolling_mean": f' w={c["smoothing"]["window"]}', "ewm": f' a={c["smoothing"]["alpha"]}'}.get(c["smoothing"]["method"], ""),
        "clustering": f'{c["clustering"]["method"]}/{c["clustering"]["dissimilarity"]}',
        "factors": c["factors"]["method"],
        "R2": round(m["model"]["r2"], 3),
        "R2_ivol_only": round(m["ivol_only_benchmark"]["r2"], 3),
        "gain_in_sample": round(m["model_r2_vs_ivol_only"], 3),
        "gain_out_of_sample": round(oos, 3),
        **{f"p_{t}": float(f'{coef.loc[t, "p_value"]:.2g}') for t in coef.index if str(t).startswith("factor")},
        "cluster_sizes": "/".join(str(n) for n in sizes),
        "output_dir": str(out),
    }


def main(names: list[str]) -> pd.DataFrame:
    paths = sorted(Path("configs").glob("*.yaml"))
    if names:
        paths = [p for p in paths if p.stem in names]
    rows = []
    for p in paths:
        cfg = load_config(p)
        print(f"running {p.stem} ...", flush=True)
        out = run(p)
        rows.append(summarize(cfg, Path(out), out_of_sample_gain(cfg)))
    table = pd.DataFrame(rows).sort_values("gain_out_of_sample", ascending=False)
    Path("results").mkdir(exist_ok=True)
    table.to_csv("results/summary.csv", index=False)
    return table


if __name__ == "__main__":
    pd.set_option("display.width", 220)
    print(main(sys.argv[1:]).drop(columns="output_dir").to_string(index=False))
