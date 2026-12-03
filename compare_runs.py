"""Collect every run in outputs/ into one comparison table: python compare_runs.py"""
import json, yaml, pandas as pd
from pathlib import Path
rows = []
for d in sorted(Path("outputs").glob("*_*")):
    if not (d / "metrics.json").exists():
        continue
    c = yaml.safe_load(open(d / "config_resolved.yaml"))
    m = json.load(open(d / "metrics.json"))
    coef = pd.read_csv(d / "coefficients.csv").set_index("term")
    rows.append({
        "run": c["name"],
        "scaler": c["preprocessing"]["scaler"],
        "smoothing": c["smoothing"]["method"],
        "clustering": f'{c["clustering"]["method"]}/{c["clustering"]["dissimilarity"]}',
        "factors": c["factors"]["method"],
        "R2": round(m["model"]["r2"], 3),
        "R2_vs_ivol_only": round(m["model_r2_vs_ivol_only"], 3),
        **{f"p_{t}": coef.loc[t, "p_value"] for t in coef.index if t.startswith("factor")},
        "sizes": "/".join(str(n) for n in pd.read_csv(d / "clusters.csv").groupby("cluster").size()),
    })
pd.set_option("display.width", 220)
print(pd.DataFrame(rows).to_string(index=False))
