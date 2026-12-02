"""One pipeline that connects every course-project step without time splitting."""

from __future__ import annotations

import json
import platform
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd
import yaml

from .clustering import VariableClusterer
from .data import construct_target, load_and_validate
from .evaluation import EvaluationReporter
from .factors import FactorExtractor
from .modeling import VolatilityModel
from .preprocessing import FeaturePreprocessor
from .smoothing import FeatureSmoother
from .visualization import save_plots


def load_config(path: str | Path) -> dict:
    with Path(path).open(encoding="utf-8") as f:
        return yaml.safe_load(f)


class ResearchPipeline:
    """Serializable end-to-end analysis with a single full-panel fit.

    Rows whose ``target`` is unavailable are retained through feature
    preprocessing, smoothing, variable clustering, and factor extraction.
    They are filtered only when the supervised volatility model is fitted,
    because a regression response is required at that final step.
    """

    def __init__(self, cfg: dict):
        self.cfg = cfg

    def fit(self, raw: pd.DataFrame):
        """Fit every unsupervised stage on the full panel, then fit the model.

        ``construct_target`` intentionally returns all panel rows.  The
        target is not an input to preprocessing, smoothing, clustering, or
        factor extraction, so dropping terminal/otherwise excluded rows
        before those stages would unnecessarily change their fitted state.
        Only ``model_data_`` and ``model_x_`` contain the rows with a valid
        target used by the supervised model.

        Args:
            raw: Validated raw panel data.

        Returns:
            This fitted pipeline instance.
        """
        data, self.exclusions_ = construct_target(raw, self.cfg["data"])
        # Keep every row for all unsupervised operations.  In particular, the
        # last observation for each stock has no next-day target but still has
        # a valid feature date and can contribute to preprocessing/factors.
        self.analysis_data_ = data.reset_index(drop=True)
        stock_col = self.cfg["data"]["stock_col"]
        self.preprocessor_ = FeaturePreprocessor(self.cfg)
        z = self.preprocessor_.fit_transform(self.analysis_data_)
        self.smoother_ = FeatureSmoother(self.cfg)
        z = self.smoother_.fit_transform(z, self.analysis_data_)
        self.clusterer_ = VariableClusterer(self.cfg["clustering"]).fit(z)
        self.factor_extractor_ = FactorExtractor(self.cfg["factors"], self.clusterer_.clusters_)
        self.factors_ = self.factor_extractor_.fit_transform(z)
        model_x_all = self.factors_.copy()
        model_x_all[self.cfg["data"]["ivol_col"]] = self.analysis_data_[self.cfg["data"]["ivol_col"]].to_numpy()
        valid_target = self.analysis_data_["target"].notna()
        self.model_data_ = self.analysis_data_.loc[valid_target].reset_index(drop=True)
        self.model_x_ = model_x_all.loc[valid_target].reset_index(drop=True)
        self.model_features_ = list(self.model_x_.columns)
        self.model_ = VolatilityModel(self.cfg["model"]).fit(
            self.model_x_, self.model_data_["target"], self.model_data_[stock_col], self.model_data_["feature_date"])
        self.prediction_ = self.model_.predict(self.model_x_)
        return self

    def predict(self, raw: pd.DataFrame) -> pd.DataFrame:
        """Transform the complete panel, then predict rows with valid targets.

        Rows with unavailable labels are still passed through every fitted
        unsupervised transform.  They are omitted only from the returned
        supervised prediction table because there is no label-aligned model
        prediction to report for them.

        Args:
            raw: Raw panel data with the schema declared in ``cfg``.

        Returns:
            DataFrame containing stock/date keys, label end dates, and
            predictions for rows whose target can be constructed.
        """
        data, _ = construct_target(raw, self.cfg["data"])
        panel = data.reset_index(drop=True)
        z = self.preprocessor_.transform(panel)
        z = self.smoother_.transform(z, panel)
        factors = self.factor_extractor_.transform(z)
        x_all = factors.copy()
        x_all[self.cfg["data"]["ivol_col"]] = panel[self.cfg["data"]["ivol_col"]].to_numpy()
        valid = panel["target"].notna()
        x = x_all.loc[valid, self.model_features_].reset_index(drop=True)
        result = panel.loc[valid, [self.cfg["data"]["stock_col"], "feature_date", "label_end_date"]].reset_index(drop=True)
        result["prediction"] = self.model_.predict(x)
        return result

    def save_results(self, output_root: str | Path, validation: dict) -> Path:
        run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + self.cfg.get("name", "run")
        out = Path(output_root) / run_id; (out / "plots").mkdir(parents=True, exist_ok=False)
        with (out / "config_resolved.yaml").open("w", encoding="utf-8") as f:
            yaml.safe_dump(self.cfg, f, sort_keys=False)
        validation_payload = dict(validation)
        validation_payload["pipeline_sample"] = {
            "full_panel_rows": int(len(self.analysis_data_)),
            "target_missing_rows_retained_for_unsupervised_steps": int(self.analysis_data_["target"].isna().sum()),
            "model_rows_with_valid_target": int(len(self.model_data_)),
        }
        (out / "validation.json").write_text(json.dumps(validation_payload, indent=2), encoding="utf-8")
        env = {"python": platform.python_version(), "platform": platform.platform()}
        (out / "environment.json").write_text(json.dumps(env, indent=2), encoding="utf-8")
        self.exclusions_.to_csv(out / "target_exclusions.csv", index=False)
        self.preprocessor_.missing_report_.to_csv(out / "missing_report.csv")
        pd.DataFrame([(k, c) for k, cols in self.clusterer_.clusters_.items() for c in cols], columns=["cluster", "variable"]).to_csv(out / "clusters.csv", index=False)
        pd.DataFrame(self.factor_extractor_.loadings_).to_csv(out / "factor_loadings.csv")
        pd.Series(self.factor_extractor_.explained_variance_, name="explained_variance_ratio").to_csv(out / "factor_explained_variance.csv")
        self.model_.coefficient_table().to_csv(out / "coefficients.csv", index=False)
        evaluator = EvaluationReporter(self.cfg)
        overall, by_stock, detail = evaluator.evaluate(self.model_data_, self.prediction_)
        diag, vif = evaluator.diagnostics(self.model_data_, self.model_x_, self.prediction_)
        figures = evaluator.plot_diagnostics(self.model_data_, self.model_x_, self.prediction_)
        (out / "metrics.json").write_text(json.dumps(overall, indent=2), encoding="utf-8")
        (out / "diagnostics.json").write_text(json.dumps(diag, indent=2), encoding="utf-8")
        by_stock.to_csv(out / "metrics_by_stock.csv", index=False); detail.to_csv(out / "predictions.csv", index=False); vif.to_csv(out / "vif.csv", index=False)
        save_plots(self.analysis_data_, self.factors_, self.clusterer_.correlation_, self.prediction_, {**self.cfg.get("visualization", {}), **self.cfg["data"]}, out / "plots")
        diagnostic_filenames = {
            "residual_vs_fitted": "residuals_vs_fitted.png",
            "residual_vs_predictors": "residuals_vs_predictors.png",
            "qq": "qq_plot.png",
            "cooks_distance": "cooks_distance.png",
        }
        import matplotlib.pyplot as plt
        for name, figure in figures.items():
            figure.savefig(out / "plots" / diagnostic_filenames[name], dpi=160, bbox_inches="tight")
            plt.close(figure)
        cluster_fig = self.clusterer_.plot()
        cluster_fig.savefig(out / "plots" / "clustering.png", dpi=150, bbox_inches="tight")
        plt.close(cluster_fig)
        joblib.dump(self, out / "pipeline.joblib")
        return out


def run(config_path: str | Path) -> Path:
    cfg = load_config(config_path)
    raw, validation = load_and_validate(cfg["data"]["path"], cfg["data"])
    pipeline = ResearchPipeline(cfg).fit(raw)
    return pipeline.save_results(cfg["output_dir"], validation)
