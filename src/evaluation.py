"""Evaluation metrics, regression diagnostics, and diagnostic plots.

The public wrappers in this module take the full project configuration rather
than repeating column-name arguments. ``EvaluationReporter`` owns the
configuration and keeps numerical diagnostics separate from figures: the
summary contains only R-squared, adjusted R-squared, VIF, condition number,
and Jarque--Bera results, while Cook's distance is used for its plot.
"""

from __future__ import annotations

from math import ceil

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from statsmodels.nonparametric.smoothers_lowess import lowess
from statsmodels.stats.outliers_influence import OLSInfluence, variance_inflation_factor


def metrics(y, pred, benchmark=None) -> dict:
    """Compute prediction metrics for a response and prediction vector.

    Args:
        y: Observed response values.
        pred: Model predictions aligned with ``y``.
        benchmark: Optional benchmark predictions used for relative R-squared.

    Returns:
        Dictionary containing ``n``, MAE, RMSE, R-squared, and optionally
        ``r2_vs_benchmark``.

    Raises:
        ValueError: If vectors have different lengths or non-finite values.
    """
    y_array, pred_array = np.asarray(y, dtype=float), np.asarray(pred, dtype=float)
    if y_array.ndim != 1 or pred_array.ndim != 1 or len(y_array) != len(pred_array):
        raise ValueError("y and pred must be one-dimensional vectors with equal length")
    if not np.isfinite(y_array).all() or not np.isfinite(pred_array).all():
        raise ValueError("y and pred must contain only finite values")
    out = {
        "n": int(len(y_array)),
        "mae": float(mean_absolute_error(y_array, pred_array)),
        "rmse": float(mean_squared_error(y_array, pred_array) ** 0.5),
        "r2": float(r2_score(y_array, pred_array)),
    }
    if benchmark is not None:
        benchmark_array = np.asarray(benchmark, dtype=float)
        if benchmark_array.ndim != 1 or len(benchmark_array) != len(y_array):
            raise ValueError("benchmark must have the same one-dimensional shape as y")
        if not np.isfinite(benchmark_array).all():
            raise ValueError("benchmark must contain only finite values")
        denom = np.sum((y_array - benchmark_array) ** 2)
        out["r2_vs_benchmark"] = (
            float("nan")
            if denom == 0
            else float(1 - np.sum((y_array - pred_array) ** 2) / denom)
        )
    return out


class EvaluationReporter:
    """Evaluate a fitted panel model using configured data columns.

    Args:
        cfg: Full project configuration. ``cfg['data']['stock_col']`` and
            ``cfg['data']['ivol_col']`` are used for stock summaries and the
            day-t intraday-volatility benchmark.

    Returns:
        None. Data-dependent results are calculated by the public methods.

    Raises:
        TypeError: If ``cfg`` is not a dictionary.
        KeyError: If required data-column mappings are missing.
    """

    def __init__(self, cfg: dict):
        if not isinstance(cfg, dict):
            raise TypeError("cfg must be a dictionary")
        data_cfg = cfg.get("data", cfg)
        for key in ("stock_col", "ivol_col"):
            if key not in data_cfg:
                raise KeyError(f"Missing required configuration key: data.{key}")
        self.cfg = cfg
        self.data_cfg = data_cfg
        self.stock_col = data_cfg["stock_col"]
        self.ivol_col = data_cfg["ivol_col"]

    def _validate_inputs(self, panel: pd.DataFrame, x: pd.DataFrame, pred) -> tuple[np.ndarray, np.ndarray]:
        """Validate and align the panel, design matrix, and predictions.

        Args:
            panel: Analysis panel containing ``target`` and configured data
                columns.
            x: Numeric predictor DataFrame with the same rows and index as
                ``panel``.
            pred: Fitted-model predictions aligned with ``panel``.

        Returns:
            Tuple ``(y, predictions)`` as finite one-dimensional arrays.

        Raises:
            TypeError: If ``panel`` or ``x`` is not a DataFrame.
            ValueError: If columns, indices, lengths, or values are invalid.
        """
        if not isinstance(panel, pd.DataFrame) or not isinstance(x, pd.DataFrame):
            raise TypeError("panel and x must both be pandas DataFrames")
        required = {"target", self.stock_col, self.ivol_col}
        missing = sorted(required - set(panel.columns))
        if missing:
            raise ValueError(f"panel is missing required columns: {missing}")
        if len(panel) != len(x) or not panel.index.equals(x.index):
            raise ValueError("panel and x must have identical rows and indices")
        if x.columns.duplicated().any():
            raise ValueError("Model predictor names must be unique")
        if not all(pd.api.types.is_numeric_dtype(x[col]) for col in x.columns):
            raise ValueError("Model predictors must be numeric")
        y = panel["target"].to_numpy(dtype=float)
        predictions = np.asarray(pred, dtype=float)
        if predictions.ndim != 1 or len(predictions) != len(panel):
            raise ValueError("pred must be a one-dimensional vector aligned with panel")
        if panel[self.ivol_col].isna().any() or x.isna().any().any():
            raise ValueError("Model predictors and ivol benchmark cannot contain missing values")
        if not np.isfinite(y).all() or not np.isfinite(predictions).all():
            raise ValueError("target and predictions must contain only finite values")
        return y, predictions

    def evaluate(self, panel: pd.DataFrame, pred) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
        """Evaluate the fitted model and configured benchmarks.

        Args:
            panel: Analysis panel containing target, stock, date, and day-t
                intraday-volatility columns.
            pred: Predictions aligned with the rows of ``panel``.

        Returns:
            Tuple ``(overall, by_stock, detail)`` containing aggregate metrics,
            stock-level metrics, and date-indexed predictions/benchmarks.

        Raises:
            ValueError: If the panel or prediction vector is invalid.
        """
        empty_x = panel[[self.ivol_col]].copy()
        y, predictions = self._validate_inputs(panel, empty_x, pred)
        zero = np.zeros(len(y), dtype=float)
        ivol_only = LinearRegression().fit(empty_x, y).predict(empty_x)
        overall = {
            "model": metrics(y, predictions),
            "zero_change_benchmark": metrics(y, zero),
            "ivol_only_benchmark": metrics(y, ivol_only),
            "model_r2_vs_zero": metrics(y, predictions, zero)["r2_vs_benchmark"],
            "model_r2_vs_ivol_only": metrics(y, predictions, ivol_only)["r2_vs_benchmark"],
            "evaluation_scope": "in_sample_no_time_split",
        }
        detail_columns = [self.stock_col, "feature_date", "label_end_date", "target"]
        missing_dates = [col for col in detail_columns if col not in panel.columns]
        if missing_dates:
            raise ValueError(f"panel is missing prediction-detail columns: {missing_dates}")
        detail = panel[detail_columns].copy()
        detail["prediction"] = predictions
        detail["benchmark_zero"] = zero
        detail["benchmark_ivol_only"] = ivol_only
        by_stock = []
        for stock, group in detail.groupby(self.stock_col, sort=True):
            stock_metrics = metrics(group["target"], group["prediction"], group["benchmark_zero"])
            by_stock.append({self.stock_col: stock, **stock_metrics})
        return overall, pd.DataFrame(by_stock), detail

    def _validated_design(self, panel: pd.DataFrame, x: pd.DataFrame, pred) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return response, predictions, and a numeric design matrix.

        Args:
            panel: Analysis panel containing ``target``.
            x: Numeric predictor matrix aligned with ``panel``.
            pred: Model predictions aligned with ``panel``.

        Returns:
            Tuple ``(y, predictions, design)`` where ``design`` includes an
            intercept column.
        """
        y, predictions = self._validate_inputs(panel, x, pred)
        design = sm.add_constant(x, has_constant="add").to_numpy(dtype=float)
        return y, predictions, design

    @staticmethod
    def _vif_table(x: pd.DataFrame) -> pd.DataFrame:
        """Calculate VIF for each model predictor.

        Args:
            x: Numeric predictor matrix without an intercept column.

        Returns:
            DataFrame with columns ``term`` and ``vif``. The intercept is used
            while calculating VIF but is not reported.
        """
        design = sm.add_constant(x, has_constant="add").to_numpy(dtype=float)
        values = []
        for index, column in enumerate(x.columns, start=1):
            try:
                value = variance_inflation_factor(design, index)
            except (FloatingPointError, np.linalg.LinAlgError, ValueError):
                value = np.inf
            values.append({"term": column, "vif": float(value)})
        return pd.DataFrame(values, columns=["term", "vif"])

    def diagnostics(self, panel: pd.DataFrame, x: pd.DataFrame, pred) -> tuple[dict, pd.DataFrame]:
        """Calculate only R2, adjusted R2, VIF, condition number, and JB.

        Args:
            panel: Analysis panel containing ``target``.
            x: Numeric predictor matrix aligned with ``panel``.
            pred: Fitted-model predictions aligned with ``panel``.

        Returns:
            Tuple ``(summary, vif)``. ``summary`` contains R-squared,
            adjusted R-squared, condition number, and Jarque--Bera statistic
            and p-value. Residual autocorrelation, Breusch--Pagan,
            Durbin--Watson, and influence counts are intentionally omitted.
        """
        y, predictions, design = self._validated_design(panel, x, pred)
        n_observations, n_predictors = len(y), x.shape[1]
        r_squared = float(r2_score(y, predictions))
        adjusted_r_squared = (
            float("nan")
            if n_observations <= n_predictors + 1
            else float(1 - (1 - r_squared) * (n_observations - 1) / (n_observations - n_predictors - 1))
        )
        residuals = y - predictions
        jb_statistic, jb_p_value, _, _ = sm.stats.stattools.jarque_bera(residuals)
        summary = {
            "r2": r_squared,
            "adjusted_r2": adjusted_r_squared,
            "condition_number": float(np.linalg.cond(design)),
            "jarque_bera_statistic": float(jb_statistic),
            "jarque_bera_p_value": float(jb_p_value),
        }
        return summary, self._vif_table(x)

    @staticmethod
    def _add_smoother(ax, x_values: np.ndarray, y_values: np.ndarray) -> None:
        """Add a subtle LOWESS guide line when a scatter has variation."""
        if len(np.unique(x_values)) < 4:
            return
        try:
            frac = min(0.65, max(0.20, 20.0 / len(x_values)))
            smoothed = lowess(y_values, x_values, frac=frac, it=1, return_sorted=True)
            ax.plot(smoothed[:, 0], smoothed[:, 1], color="#D1495B", linewidth=2, label="LOWESS")
        except (FloatingPointError, ValueError):
            return

    def plot_diagnostics(self, panel: pd.DataFrame, x: pd.DataFrame, pred) -> dict[str, plt.Figure]:
        """Create residual-fitted, residual-predictor, Q-Q, and Cook plots.

        Args:
            panel: Analysis panel containing ``target``.
            x: Numeric predictor matrix aligned with ``panel``.
            pred: Fitted-model predictions aligned with ``panel``.

        Returns:
            Mapping with figures named ``residual_vs_fitted``,
            ``residual_vs_predictors``, ``qq``, and ``cooks_distance``. Cook's
            distance is calculated from an auxiliary OLS fit because it is an
            OLS influence measure, including when the fitted model is Ridge or
            Huber robust regression. The Cook's-distance stems are sorted in
            ascending distance before plotting, so the x-axis is a sorted
            observation rank rather than the original row order.
        """
        y, predictions, design = self._validated_design(panel, x, pred)
        residuals = y - predictions
        figures: dict[str, plt.Figure] = {}

        fig, ax = plt.subplots(figsize=(7.5, 5.2), constrained_layout=True)
        ax.scatter(predictions, residuals, s=24, alpha=0.55, color="#2878B5",
                   edgecolors="white", linewidths=0.35, label="Observation")
        ax.axhline(0.0, color="#333333", linewidth=1.2, linestyle="--", label="Zero residual")
        self._add_smoother(ax, predictions, residuals)
        ax.set_title("Residuals vs fitted values", fontsize=13, weight="bold")
        ax.set_xlabel("Fitted value")
        ax.set_ylabel("Residual")
        ax.grid(alpha=0.22)
        ax.legend(frameon=True, framealpha=0.9, fontsize=8)
        figures["residual_vs_fitted"] = fig

        n_predictors = max(1, x.shape[1])
        n_columns = min(3, n_predictors)
        n_rows = ceil(n_predictors / n_columns)
        fig, axes = plt.subplots(n_rows, n_columns, figsize=(5.2 * n_columns, 3.8 * n_rows),
                                 squeeze=False, constrained_layout=True)
        flat_axes = axes.ravel()
        for index, column in enumerate(x.columns):
            predictor_values = x[column].to_numpy(dtype=float)
            axis = flat_axes[index]
            axis.scatter(predictor_values, residuals, s=18, alpha=0.5, color="#4C956C",
                         edgecolors="white", linewidths=0.3)
            axis.axhline(0.0, color="#333333", linewidth=1.0, linestyle="--")
            self._add_smoother(axis, predictor_values, residuals)
            axis.set_title(str(column), fontsize=10, weight="bold")
            axis.set_xlabel("Predictor value")
            axis.set_ylabel("Residual")
            axis.grid(alpha=0.20)
        for axis in flat_axes[len(x.columns):]:
            axis.remove()
        fig.suptitle("Residuals vs predictors", fontsize=14, weight="bold")
        figures["residual_vs_predictors"] = fig

        theoretical, ordered = stats.probplot(residuals, dist="norm", fit=False)
        fig, ax = plt.subplots(figsize=(7.2, 5.2), constrained_layout=True)
        ax.scatter(theoretical, ordered, s=24, alpha=0.6, color="#7B2CBF",
                   edgecolors="white", linewidths=0.35)
        line_slope, line_intercept = np.polyfit(theoretical, ordered, 1)
        line_x = np.asarray([theoretical.min(), theoretical.max()])
        ax.plot(line_x, line_slope * line_x + line_intercept, color="#D1495B", linewidth=2,
                label="Normal reference")
        ax.set_title("Normal Q-Q plot of residuals", fontsize=13, weight="bold")
        ax.set_xlabel("Theoretical quantiles")
        ax.set_ylabel("Ordered residuals")
        ax.grid(alpha=0.22)
        ax.legend(frameon=True, framealpha=0.9, fontsize=8)
        figures["qq"] = fig

        ols_result = sm.OLS(y, design).fit()
        cooks_distance = np.asarray(OLSInfluence(ols_result).cooks_distance[0], dtype=float)
        sorted_cooks_distance = np.sort(cooks_distance, kind="mergesort")
        threshold = 4.0 / len(y)
        observation_index = np.arange(1, len(y) + 1)
        fig, ax = plt.subplots(figsize=(8.5, 5.2), constrained_layout=True)
        markerline, stemlines, _ = ax.stem(observation_index, sorted_cooks_distance,
                                           linefmt="#2878B5", markerfmt="o", basefmt=" ")
        plt.setp(markerline, markersize=3.8, markerfacecolor="#2878B5", markeredgecolor="white")
        plt.setp(stemlines, linewidth=0.8, alpha=0.65)
        ax.axhline(threshold, color="#D1495B", linestyle="--", linewidth=1.5,
                   label=f"4/n = {threshold:.3g}")
        ax.set_title("Cook's distance", fontsize=13, weight="bold")
        ax.set_xlabel("Observation rank (Cook's distance ascending)")
        ax.set_ylabel("Cook's distance")
        ax.grid(alpha=0.22, axis="y")
        ax.legend(frameon=True, framealpha=0.9, fontsize=8)
        figures["cooks_distance"] = fig
        return figures
