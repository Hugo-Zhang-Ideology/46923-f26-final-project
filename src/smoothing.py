"""Optional per-stock time-series smoothing for feature matrices."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from statsmodels.nonparametric.smoothers_lowess import lowess


class FeatureSmoother:
    """Smooth each selected feature separately within each stock.

    ``rolling_mean`` (trailing window) and ``ewm`` (``adjust=False``) use only
    the current and earlier rows, so they are valid for predicting day t+1.
    ``lowess`` is fitted on each stock's full series: the value at day t is a
    weighted local regression on the nearest ``lowess_frac * n`` days on BOTH
    sides, i.e. it uses future rows. Do not use it for the regression features.
    """

    _METHODS = {"none", "rolling_mean", "ewm", "lowess"}

    def __init__(self, cfg: dict):
        """Initialize a smoother from the complete project configuration.

        Args:
            cfg: Full configuration containing ``data.stock_col``,
                ``data.date_col``, and an optional ``smoothing`` mapping.
                Smoothing options include ``method``, ``columns``, ``window``,
                ``alpha``, ``lowess_frac``, ``lowess_it``, and ``lowess_delta``.

        Returns:
            None. Data-dependent state is initialized by :meth:`fit`.

        Raises:
            TypeError: If ``cfg`` is not a dictionary.
            KeyError: If the full configuration lacks required data keys.
            ValueError: If the configured method or parameters are invalid.
        """
        if not isinstance(cfg, dict):
            raise TypeError("cfg must be a dictionary")
        if "data" not in cfg:
            raise KeyError("A full cfg with a 'data' section is required")
        for key in ("stock_col", "date_col"):
            if key not in cfg["data"]:
                raise KeyError(f"Missing required configuration key: data.{key}")
        self.cfg = cfg
        self.data_cfg = cfg["data"]
        self.smoothing_cfg = dict(cfg.get("smoothing", {}))
        self.method = self.smoothing_cfg.get("method", "none")
        if self.method not in self._METHODS:
            raise ValueError(f"Unknown smoothing method: {self.method}")
        self._validate_parameters()

    def _validate_parameters(self) -> None:
        """Validate method-specific smoothing parameters.

        Returns:
            None.

        Raises:
            ValueError: If a window, alpha, LOWESS fraction, iteration count,
                or delta is outside its valid range.
        """
        if int(self.smoothing_cfg.get("window", 5)) < 1:
            raise ValueError("smoothing.window must be at least 1")
        alpha = float(self.smoothing_cfg.get("alpha", 0.3))
        if not 0 < alpha <= 1:
            raise ValueError("smoothing.alpha must be in (0, 1]")
        frac = float(self.smoothing_cfg.get("lowess_frac", 0.2))
        if not 0 < frac <= 1:
            raise ValueError("smoothing.lowess_frac must be in (0, 1]")
        if int(self.smoothing_cfg.get("lowess_it", 3)) < 0:
            raise ValueError("smoothing.lowess_it must be nonnegative")
        if float(self.smoothing_cfg.get("lowess_delta", 0.0)) < 0:
            raise ValueError("smoothing.lowess_delta must be nonnegative")

    def _resolve_columns(self, columns: Sequence[str]) -> list[str]:
        """Resolve the configured smoothing feature subset.

        Args:
            columns: Feature names available in the input matrix.

        Returns:
            Ordered feature names to smooth. An omitted or empty configuration
            selects all input columns.

        Raises:
            ValueError: If configured columns are unknown or duplicated.
        """
        configured = self.smoothing_cfg.get("columns")
        selected = list(columns) if configured is None or not configured else list(configured)
        unknown = [col for col in selected if col not in columns]
        if unknown:
            raise ValueError(f"smoothing.columns contains unknown variables: {unknown}")
        if len(set(selected)) != len(selected):
            raise ValueError("smoothing.columns contains duplicates")
        return selected

    def _validate_inputs(self, x: pd.DataFrame, panel: pd.DataFrame) -> None:
        """Validate aligned feature and panel metadata frames.

        Args:
            x: Feature matrix to smooth.
            panel: Metadata frame containing stock and date columns.

        Returns:
            None.

        Raises:
            TypeError: If either input is not a DataFrame.
            ValueError: If rows, indices, stock/date values, or features are
                invalid.
        """
        if not isinstance(x, pd.DataFrame) or not isinstance(panel, pd.DataFrame):
            raise TypeError("x and panel must both be pandas DataFrames")
        stock_col, date_col = self.data_cfg["stock_col"], self.data_cfg["date_col"]
        missing = [col for col in (stock_col, date_col) if col not in panel.columns]
        if missing:
            raise ValueError(f"Panel is missing required columns: {missing}")
        if len(x) != len(panel) or not x.index.equals(panel.index):
            raise ValueError("x and panel must have the same rows and index")
        if not x.index.is_unique or not panel.index.is_unique:
            raise ValueError("x and panel indices must be unique")
        if panel[[stock_col, date_col]].isna().any().any():
            raise ValueError("Stock and date identifiers cannot be missing")
        if x.isna().any().any():
            raise ValueError("Smoothing input contains missing feature values")
        if not pd.api.types.is_datetime64_any_dtype(panel[date_col]):
            raise ValueError(f"panel[{date_col!r}] must be datetime-like")

    def fit(self, x: pd.DataFrame, panel: pd.DataFrame):
        """Learn the smoothing configuration for an aligned panel.

        LOWESS itself is applied in :meth:`transform` to each stock-feature
        series. This fit step stores the feature selection and input schema;
        it never estimates a cross-stock smoother.

        Args:
            x: Rows-by-features DataFrame, aligned to ``panel``.
            panel: DataFrame containing the configured stock and datetime
                columns in the same index order as ``x``.

        Returns:
            This fitted :class:`FeatureSmoother` instance.
        """
        self._validate_inputs(x, panel)
        self.columns_ = self._resolve_columns(x.columns)
        self.feature_names_ = list(x.columns)
        self.fitted_ = True
        return self

    def _stock_row_order(self, panel: pd.DataFrame):
        """Yield each stock's rows sorted chronologically.

        Args:
            panel: Validated panel metadata frame.

        Yields:
            Tuples ``(stock, row_index)`` where ``row_index`` is a chronological
            list of original DataFrame index values.
        """
        stock_col, date_col = self.data_cfg["stock_col"], self.data_cfg["date_col"]
        for stock, group in panel.groupby(stock_col, sort=False):
            yield stock, group.sort_values(date_col).index.tolist()

    def _lowess_series(self, values: np.ndarray, dates: pd.Series) -> np.ndarray:
        """Apply LOWESS to one chronologically ordered series.

        Args:
            values: One stock-feature value vector in date order.
            dates: Matching datetime values in date order.

        Returns:
            LOWESS fitted values in the same order as ``values``.
        """
        if len(values) < 2:
            return values.astype(float, copy=True)
        time = dates.astype("int64").to_numpy(dtype=float) / 86_400_000_000_000.0
        return np.asarray(
            lowess(
                values.astype(float), time,
                frac=float(self.smoothing_cfg.get("lowess_frac", 0.2)),
                it=int(self.smoothing_cfg.get("lowess_it", 3)),
                delta=float(self.smoothing_cfg.get("lowess_delta", 0.0)),
                is_sorted=True,
                return_sorted=False,
            )
        )

    def transform(self, x: pd.DataFrame, panel: pd.DataFrame) -> pd.DataFrame:
        """Smooth each selected feature within each stock.

        Args:
            x: Feature matrix aligned to ``panel``.
            panel: Metadata frame containing stock and datetime columns.

        Returns:
            A new feature DataFrame with the original index and column order.
            LOWESS, rolling means, and EWM are all computed independently for
            every stock-feature pair.

        Raises:
            RuntimeError: If called before :meth:`fit`.
            ValueError: If inputs are not aligned or contain missing values.
        """
        if not getattr(self, "fitted_", False):
            raise RuntimeError("Call fit before transform")
        self._validate_inputs(x, panel)
        if list(x.columns) != self.feature_names_:
            raise ValueError("Feature order changed after smoothing fit")
        out = x.copy()
        if self.method == "none":
            return out
        date_col = self.data_cfg["date_col"]
        for _, row_index in self._stock_row_order(panel):
            dates = panel.loc[row_index, date_col]
            for col in self.columns_:
                values = x.loc[row_index, col].to_numpy(dtype=float)
                if self.method == "rolling_mean":
                    smoothed = pd.Series(values, index=row_index).rolling(
                        int(self.smoothing_cfg.get("window", 5)), min_periods=1
                    ).mean().to_numpy()
                elif self.method == "ewm":
                    smoothed = pd.Series(values, index=row_index).ewm(
                        alpha=float(self.smoothing_cfg.get("alpha", 0.3)), adjust=False
                    ).mean().to_numpy()
                else:
                    smoothed = self._lowess_series(values, dates)
                out.loc[row_index, col] = smoothed
        return out

    def fit_transform(self, x: pd.DataFrame, panel: pd.DataFrame) -> pd.DataFrame:
        """Fit the smoother and transform the aligned feature matrix.

        Args:
            x: Feature matrix to smooth.
            panel: Aligned stock/date metadata frame.

        Returns:
            Smoothed feature DataFrame with the original index and columns.
        """
        return self.fit(x, panel).transform(x, panel)

    def smooth(self, x: pd.DataFrame, panel: pd.DataFrame) -> pd.DataFrame:
        """Convenience alias for :meth:`fit_transform`.

        Args:
            x: Feature matrix aligned to ``panel``.
            panel: Stock/date metadata frame aligned to ``x``.

        Returns:
            Smoothed feature DataFrame with the original index and columns.
        """
        return self.fit_transform(x, panel)

    def _loocv_data(self, panel: pd.DataFrame, stock, feature: str) -> tuple[np.ndarray, np.ndarray]:
        """Extract one stock-feature time series for LOWESS LOOCV.

        Args:
            panel: DataFrame containing stock, date, and feature columns.
            stock: Stock identifier to evaluate.
            feature: Feature column to evaluate.

        Returns:
            Tuple ``(time, values)`` sorted by date, with time in days from
            the Unix epoch.

        Raises:
            ValueError: If the requested series is missing, invalid, or too
                short for leave-one-out evaluation.
        """
        stock_col, date_col = self.data_cfg["stock_col"], self.data_cfg["date_col"]
        if stock_col not in panel or date_col not in panel or feature not in panel:
            raise ValueError("panel must contain stock, date, and requested feature columns")
        series = panel.loc[panel[stock_col] == stock, [date_col, feature]].sort_values(date_col)
        if len(series) < 5:
            raise ValueError("At least five observations are required for LOWESS LOOCV")
        if series[feature].isna().any():
            raise ValueError("LOOCV series contains missing values")
        time = series[date_col].astype("int64").to_numpy(dtype=float) / 86_400_000_000_000.0
        values = series[feature].to_numpy(dtype=float)
        return time, values

    def lowess_loocv(
        self,
        panel: pd.DataFrame,
        stock,
        feature: str,
        frac_grid: Sequence[float] | None = None,
    ) -> pd.DataFrame:
        """Score LOWESS smoothing fractions using leave-one-out CV.

        For each omitted observation, LOWESS is fitted on the remaining
        observations. Predictions between observed dates use linear
        interpolation of the fitted LOWESS curve; endpoint predictions use
        the nearest fitted boundary, making the procedure well-defined at both
        ends of the series.

        Args:
            panel: DataFrame containing stock, date, and feature columns.
            stock: Stock identifier whose series should be evaluated.
            feature: Feature name whose smoothing parameter is being selected.
            frac_grid: Candidate LOWESS fractions in ``(0, 1]``. If omitted,
                uses ``smoothing.lowess_frac_grid`` or a default grid.

        Returns:
            DataFrame with one row per candidate fraction and columns
            ``frac``, ``mae``, ``mae_se``, ``rmse``, ``rmse_se``, and ``n``.
            ``mae_se`` is the standard error of the fold-level absolute
            errors. ``rmse_se`` is the delta-method standard error based on
            fold-level squared errors. The best fraction by RMSE is stored as
            ``self.best_lowess_frac_``.

        Raises:
            ValueError: If the series or candidate grid is invalid.
        """
        time, values = self._loocv_data(panel, stock, feature)
        if frac_grid is None:
            frac_grid = self.smoothing_cfg.get(
                "lowess_frac_grid", [0.1, 0.2, 0.3, 0.4, 0.5, 0.7, 0.9]
            )
        fractions = [float(frac) for frac in frac_grid]
        if not fractions or any(not 0 < frac <= 1 for frac in fractions):
            raise ValueError("frac_grid must contain values in (0, 1]")
        it = int(self.smoothing_cfg.get("lowess_it", 3))
        delta = float(self.smoothing_cfg.get("lowess_delta", 0.0))
        rows = []
        for frac in fractions:
            predictions = np.empty(len(values), dtype=float)
            for omitted in range(len(values)):
                keep = np.ones(len(values), dtype=bool)
                keep[omitted] = False
                fitted = lowess(
                    values[keep], time[keep], frac=frac, it=it, delta=delta,
                    is_sorted=True, return_sorted=True,
                )
                predictions[omitted] = np.interp(
                    time[omitted], fitted[:, 0], fitted[:, 1],
                    left=fitted[0, 1], right=fitted[-1, 1],
                )
            error = predictions - values
            n_obs = len(error)
            absolute_error = np.abs(error)
            squared_error = error ** 2
            mae = float(np.mean(absolute_error))
            mse = float(np.mean(squared_error))
            rmse = float(np.sqrt(mse))
            # MAE has a direct sample standard error.  RMSE is a smooth
            # function of MSE, so use the delta method for its standard error.
            mae_se = float(np.std(absolute_error, ddof=1) / np.sqrt(n_obs))
            mse_se = float(np.std(squared_error, ddof=1) / np.sqrt(n_obs))
            rmse_se = float(mse_se / (2.0 * rmse)) if rmse > 0 else 0.0
            rows.append({
                "frac": frac,
                "mae": mae,
                "mae_se": mae_se,
                "rmse": rmse,
                "rmse_se": rmse_se,
                "n": n_obs,
            })
        result = pd.DataFrame(rows).sort_values("frac").reset_index(drop=True)
        self.best_lowess_frac_ = float(result.loc[result["rmse"].idxmin(), "frac"])
        self.last_loocv_ = {"stock": stock, "feature": feature, "scores": result}
        return result

    def plot_lowess_loocv(
        self,
        panel: pd.DataFrame,
        stock,
        feature: str,
        frac_grid: Sequence[float] | None = None,
        ax=None,
    ):
        """Plot LOOCV MAE and RMSE for one stock-feature LOWESS series.

        Args:
            panel: DataFrame containing stock, date, and feature columns.
            stock: Stock identifier to evaluate.
            feature: Feature column to evaluate.
            frac_grid: Candidate LOWESS fractions passed to
                :meth:`lowess_loocv`.
            ax: Optional Matplotlib Axes. If omitted, a new figure is created.

        Returns:
            Tuple ``(figure, scores)`` containing the Matplotlib Figure and the
            LOOCV score DataFrame. The figure shows MAE and RMSE lines with
            shaded one-standard-error bands; its compact legend is placed to
            the right of the main plotting axes.
        """
        scores = self.lowess_loocv(panel, stock, feature, frac_grid)
        import matplotlib.pyplot as plt

        if ax is None:
            fig, ax = plt.subplots(figsize=(8, 5))
        else:
            fig = ax.figure
        frac = scores["frac"].to_numpy(dtype=float)
        mae = scores["mae"].to_numpy(dtype=float)
        mae_se = scores["mae_se"].to_numpy(dtype=float)
        rmse = scores["rmse"].to_numpy(dtype=float)
        rmse_se = scores["rmse_se"].to_numpy(dtype=float)
        mae_lower, mae_upper = np.maximum(0.0, mae - mae_se), mae + mae_se
        rmse_lower, rmse_upper = np.maximum(0.0, rmse - rmse_se), rmse + rmse_se
        ax.plot(frac, mae, marker="o", linewidth=2, color="#2878B5", label="MAE")
        ax.fill_between(
            frac, mae_lower, mae_upper, color="#2878B5", alpha=0.18,
            linewidth=0, label="_nolegend_",
        )
        ax.plot(frac, rmse, marker="s", linewidth=2, color="#D65F5F", label="RMSE")
        ax.fill_between(
            frac, rmse_lower, rmse_upper, color="#D65F5F", alpha=0.18,
            linewidth=0, label="_nolegend_",
        )
        best = self.best_lowess_frac_
        ax.axvline(best, color="black", linestyle="--", label=f"Best RMSE frac={best:g}")
        ax.set_title(f"LOWESS leave-one-out CV: {stock} / {feature}")
        ax.set_xlabel("LOWESS frac")
        ax.set_ylabel("LOOCV error")
        ax.grid(alpha=0.25)

        ax.legend(
            loc="upper left",
            bbox_to_anchor=(1.02, 1.0),
            borderaxespad=0.0,
            fontsize=8,
            framealpha=0.85,
            borderpad=0.35,
            labelspacing=0.25,
            handlelength=1.6,
        )
        return fig, scores


def smooth_features(x: pd.DataFrame, panel: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Fit a :class:`FeatureSmoother` and transform an aligned feature matrix.

    Args:
        x: Feature matrix aligned with ``panel``.
        panel: DataFrame containing the configured stock and date columns.
        cfg: Full project configuration.

    Returns:
        Smoothed feature DataFrame with the original index and columns.
    """
    return FeatureSmoother(cfg).fit_transform(x, panel)


def smooth(x: pd.DataFrame, panel: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Compatibility alias for :func:`smooth_features`.

    Args:
        x: Feature matrix aligned with ``panel``.
        panel: DataFrame containing the configured stock and date columns.
        cfg: Full project configuration.

    Returns:
        Smoothed feature DataFrame.
    """
    return smooth_features(x, panel, cfg)


Smoother = FeatureSmoother
