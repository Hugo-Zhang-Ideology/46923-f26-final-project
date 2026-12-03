"""Step 1: missing values, skew transforms, scaling, and distributions."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from sklearn.preprocessing import PowerTransformer, RobustScaler, StandardScaler


class FeaturePreprocessor:
    """Feature preprocessing configured by one project configuration dictionary."""

    _IMPUTATION_METHODS = {"none", "pooled_median", "by_stock_median", "forward_fill"}
    _TRANSFORM_METHODS = {"none", "yeo_johnson", "log1p"}
    _SCALER_METHODS = {"none", "standard", "robust"}

    def __init__(self, cfg: dict):
        """Initialize preprocessing from a full or flat configuration.

        Args:
            cfg: Full project configuration with ``data`` and
                ``preprocessing`` mappings, or a flat mapping containing
                ``feature_cols`` and ``stock_col``.

        Returns:
            None. Parameters are validated; fitting is deferred.

        Raises:
            TypeError: If ``cfg`` is not a dictionary.
            KeyError: If required configuration keys are missing.
            ValueError: If feature names or method names are invalid.
        """
        if not isinstance(cfg, dict):
            raise TypeError("cfg must be a dictionary")

        if "data" in cfg or "preprocessing" in cfg:
            if "data" not in cfg or "preprocessing" not in cfg:
                raise KeyError("A full cfg must contain both 'data' and 'preprocessing'")
            data_cfg, prep_cfg = cfg["data"], cfg["preprocessing"]
        else:
            data_cfg = prep_cfg = cfg

        for key in ("feature_cols", "stock_col"):
            if key not in data_cfg:
                raise KeyError(f"Missing required configuration key: {key}")

        self.feature_cols = list(data_cfg["feature_cols"])
        self.stock_col = data_cfg["stock_col"]
        # These columns are useful for distribution diagnostics but are not
        # part of the feature preprocessing state.
        self.ivol_col = data_cfg.get("ivol_col") or "ivol_t"
        self.plot_auxiliary_cols = {self.ivol_col, "target"}

        if not self.feature_cols or len(set(self.feature_cols)) != len(self.feature_cols):
            raise ValueError("feature_cols must be a non-empty list of unique names")

        self.cfg = dict(prep_cfg)
        self.imputation_method = self.cfg.get("imputation", "pooled_median")
        self.transform_method = self.cfg.get("transform", "none")
        self.scaler_method = self.cfg.get("scaler", "standard")

        if self.imputation_method not in self._IMPUTATION_METHODS:
            raise ValueError(f"Unknown imputation: {self.imputation_method}")
        if self.transform_method not in self._TRANSFORM_METHODS:
            raise ValueError(f"Unknown transform: {self.transform_method}")
        if self.scaler_method not in self._SCALER_METHODS:
            raise ValueError(f"Unknown scaler: {self.scaler_method}")

    def _validate_df(self, df: pd.DataFrame) -> None:
        """Validate required columns and configured feature order.

        Args:
            df: DataFrame to validate.

        Returns:
            None.

        Raises:
            ValueError: If required columns are missing or feature order differs.
        """
        required = [self.stock_col, *self.feature_cols]
        missing = [col for col in required if col not in df.columns]
        if missing:
            raise ValueError(f"Data are missing required columns: {missing}")
        if list(df[self.feature_cols].columns) != self.feature_cols:
            raise ValueError("Feature order changed")

    def _resolve_transform_columns(self) -> list[str]:
        """Resolve the feature columns eligible for transformation.

        Returns:
            An ordered list of feature names. ``None`` or an empty
            ``transform_columns`` setting means all features; ``transform:
            none`` returns an empty list.

        Raises:
            ValueError: If selected names are unknown or duplicated.
        """
        if self.transform_method == "none":
            return []
        configured = self.cfg.get("transform_columns")
        columns = self.feature_cols if configured is None or not configured else list(configured)
        unknown = [col for col in columns if col not in self.feature_cols]
        if unknown:
            raise ValueError(f"transform_columns contains unknown variables: {unknown}")
        if len(set(columns)) != len(columns):
            raise ValueError("transform_columns contains duplicates")
        return columns

    def fit(self, df: pd.DataFrame):
        """Learn imputation, transformation, and scaling parameters.

        Args:
            df: Training DataFrame containing the configured stock and features.

        Returns:
            This fitted :class:`FeaturePreprocessor` instance.

        Raises:
            ValueError: If the schema is invalid, missing values remain, or
                log1p receives negative values.
        """
        self._validate_df(df)
        x = df[self.feature_cols]

        # Compute only statistics required by the selected imputation method.
        if self.imputation_method == "pooled_median":
            self.pooled_medians_ = x.median()
        elif self.imputation_method == "by_stock_median":
            self.pooled_medians_ = x.median()
            self.stock_medians_ = df.groupby(self.stock_col, sort=False)[self.feature_cols].median()

        filled = self._impute(df)
        self.transform_cols_ = self._resolve_transform_columns()
        threshold = self.cfg.get("skew_threshold")
        if self.transform_cols_ and threshold is not None:
            candidate_skew = filled[self.transform_cols_].skew()
            self.skewness_for_selection_ = candidate_skew.to_dict()
            self.transform_cols_ = candidate_skew.index[
                candidate_skew.abs() >= float(threshold)
            ].tolist()

        self.transformers_ = {}
        self.prescale_ = {}
        for col in self.transform_cols_:
            if self.transform_method == "yeo_johnson":
                # Yeo-Johnson is not scale invariant: for |x| << 1 it is almost
                # the identity, so tiny-unit variables (percent spreads ~1e-4,
                # tsignsqrtdvol ~1e-7) force degenerate lambdas (e.g. -64193).
                # Divide by the outlier-robust IQR first so every variable
                # enters the transform on a comparable O(1) scale.
                self.prescale_[col] = self._robust_scale(filled[col])
                self.transformers_[col] = PowerTransformer(
                    method="yeo-johnson", standardize=True
                ).fit(filled[[col]] / self.prescale_[col])
            elif self.transform_method == "log1p":
                if (filled[col] < 0).any():
                    raise ValueError(f"log1p requires nonnegative values; {col} has negatives")
                self.transformers_[col] = "log1p"

        transformed = self._transform_values(filled)
        if self.scaler_method == "standard":
            self.scaler_ = StandardScaler().fit(transformed)
        elif self.scaler_method == "robust":
            self.scaler_ = RobustScaler().fit(transformed)
        else:
            self.scaler_ = None

        self.missing_report_ = pd.DataFrame({
            "missing_before": x.isna().mean(),
            "missing_after": filled.isna().mean(),
            "imputation": self.imputation_method,
            "transformed": [col in self.transform_cols_ for col in self.feature_cols],
        }, index=self.feature_cols)
        return self

    @staticmethod
    def _robust_scale(values: pd.Series) -> float:
        """Return a positive, outlier-robust scale for Yeo-Johnson pre-scaling.

        Args:
            values: One complete feature column.

        Returns:
            The interquartile range, falling back to the median absolute
            value and then to 1.0 when the IQR is zero.
        """
        q1, q3 = values.quantile([0.25, 0.75])
        for scale in (float(q3 - q1), float(values.abs().median())):
            if np.isfinite(scale) and scale > 0:
                return scale
        return 1.0

    def _impute(self, df: pd.DataFrame, columns: Sequence[str] | None = None) -> pd.DataFrame:
        """Apply the configured imputation method to selected columns.

        Args:
            df: DataFrame containing the stock and feature columns.
            columns: Optional feature subset; omitted means all features.

        Returns:
            A new DataFrame containing the imputed selected columns.

        Raises:
            ValueError: If the selected method leaves missing values.
        """
        columns = list(columns) if columns is not None else self.feature_cols
        x = df[columns].copy()
        if self.imputation_method == "pooled_median":
            x = x.fillna(self.pooled_medians_[columns])
        elif self.imputation_method == "by_stock_median":
            stock_fill = self.stock_medians_.reindex(df[self.stock_col].to_numpy())[columns]
            stock_fill.index = df.index
            x = x.fillna(stock_fill).fillna(self.pooled_medians_[columns])
        elif self.imputation_method == "forward_fill":
            # Input order is preserved; the pipeline supplies stock/date-sorted rows.
            x = x.groupby(df[self.stock_col], sort=False).ffill()
        # method="none" intentionally skips all imputation-statistic work.
        if x.isna().any().any():
            count = int(x.isna().sum().sum())
            raise ValueError(
                f"Imputation method '{self.imputation_method}' left {count} missing values; "
                "forward_fill cannot fill a stock's leading missing value and 'none' requires complete data"
            )
        return x

    def _transform_values(self, x: pd.DataFrame) -> pd.DataFrame:
        """Apply learned transformations without fitting new parameters.

        Args:
            x: DataFrame containing configured feature columns.

        Returns:
            A transformed DataFrame preserving the input index.
        """
        applicable = [col for col in self.transform_cols_ if col in x.columns]
        if not applicable:
            return x
        out = x.copy()
        for col in applicable:
            transformer = self.transformers_[col]
            out[col] = (
                np.log1p(out[col])
                if transformer == "log1p"
                else transformer.transform(out[[col]] / self.prescale_.get(col, 1.0)).ravel()
            )
        return out

    def _scale_subset(self, x: pd.DataFrame) -> pd.DataFrame:
        """Apply the fitted scaler to a selected feature subset.

        Args:
            x: DataFrame whose columns are configured features.

        Returns:
            Scaled data with the same columns and index, or a copy of ``x``
            when scaling is disabled.
        """
        if self.scaler_ is None:
            return x.copy()
        positions = np.array([self.feature_cols.index(col) for col in x.columns])
        if self.scaler_method == "standard":
            values = (x.to_numpy() - self.scaler_.mean_[positions]) / self.scaler_.scale_[positions]
        else:
            values = (x.to_numpy() - self.scaler_.center_[positions]) / self.scaler_.scale_[positions]
        return pd.DataFrame(values, columns=x.columns, index=x.index)

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Transform new rows using fitted parameters only.

        Args:
            df: DataFrame containing the configured stock and features.

        Returns:
            Transformed features with the input index and configured order.

        Raises:
            AttributeError: If called before :meth:`fit`.
            ValueError: If the schema is invalid or missing values remain.
        """
        self._validate_df(df)
        x = self._transform_values(self._impute(df))
        if self.scaler_ is None:
            return x
        values = self.scaler_.transform(x)
        return pd.DataFrame(values, columns=self.feature_cols, index=df.index)

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Fit preprocessing on ``df`` and transform the same rows.

        Args:
            df: Training DataFrame used to learn and apply all parameters.

        Returns:
            Transformed features with the input index and configured order.
        """
        return self.fit(df).transform(df)

    def _resolve_plot_columns(self, columns=None, indices=None) -> list[str]:
        """Resolve feature and diagnostic column names for plotting.

        Args:
            columns: A feature name or sequence of names, or ``None``.
            indices: An integer or sequence of one-based feature indices, or
                ``None``.

        Returns:
            Ordered, duplicate-free names. If both selectors are omitted, all
            configured features are returned. The configured intraday
            volatility column and ``target`` are also valid name selectors;
            these diagnostic columns are never transformed or scaled.

        Raises:
            IndexError: If an index is outside the configured range.
            ValueError: If a requested name is unknown.
        """
        if columns is None and indices is None:
            return self.feature_cols.copy()
        if isinstance(columns, str):
            columns = [columns]
        selected = list(columns or [])
        if isinstance(indices, int):
            indices = [indices]
        for index in indices or []:
            if not isinstance(index, int) or not 1 <= index <= len(self.feature_cols):
                raise IndexError(f"Feature index must be between 1 and {len(self.feature_cols)}")
            selected.append(self.feature_cols[index - 1])
        allowed = set(self.feature_cols) | self.plot_auxiliary_cols
        unknown = [col for col in selected if col not in allowed]
        if unknown:
            raise ValueError(f"Unknown plot variables: {unknown}")
        return list(dict.fromkeys(selected))

    def plot_distribution(
        self,
        df: pd.DataFrame,
        columns: str | Sequence[str] | None = None,
        indices: int | Sequence[int] | None = None,
        variables_per_figure: int = 4,
        bins: int = 60,
    ) -> list:
        """Plot selected feature distributions and annotate skewness.

        Before :meth:`fit`, only raw distributions are plotted; no
        preprocessing parameters are invented. After fitting, raw and
        processed distributions are shown side by side using learned
        parameters. ``indices`` are one-based, so ``[1, 7]`` selects the first
        and seventh configured features.

        Args:
            df: DataFrame containing the configured stock and feature columns.
            columns: A feature/diagnostic name or sequence of names. The
                configured ``ivol_col`` (normally ``ivol_t``) and ``target``
                are allowed in addition to feature names. If both selectors
                are omitted, all configured features are plotted.
            indices: An integer or sequence of one-based feature indices.
            variables_per_figure: Maximum number of variables per figure.
            bins: Number of histogram bins for each distribution.

        Returns:
            A list of Matplotlib Figure objects. Unfitted figures have raw
            panels only; fitted figures have raw and processed panels.

        Raises:
            IndexError: If a requested index is outside the configured range.
            ValueError: If a requested variable is unknown, a selected column
                is absent from ``df``, or a plotting argument is invalid.
        """
        self._validate_df(df)
        selected = self._resolve_plot_columns(columns, indices)
        if not selected:
            raise ValueError("At least one variable must be selected")
        if variables_per_figure < 1:
            raise ValueError("variables_per_figure must be positive")
        missing_selected = [col for col in selected if col not in df.columns]
        if missing_selected:
            raise ValueError(f"Data are missing selected plot variables: {missing_selected}")

        fitted = hasattr(self, "transformers_") and hasattr(self, "scaler_")
        raw = df[selected]
        processed = None
        if fitted:
            # Prepare only selected columns, keeping plotting cost proportional
            # to the requested feature variables rather than all configured
            # features. ivol/target are diagnostic columns and stay on their
            # original scale in the processed view.
            processed = raw.copy()
            selected_features = [
                col for col in selected
                if col in self.feature_cols and col not in self.plot_auxiliary_cols
            ]
            if selected_features:
                processed_features = self._scale_subset(
                    self._transform_values(self._impute(df, selected_features))
                )
                processed.loc[:, selected_features] = processed_features
        import matplotlib.pyplot as plt
        import seaborn as sns

        figures = []
        for start in range(0, len(selected), variables_per_figure):
            page = selected[start : start + variables_per_figure]
            stages = [(raw, "Raw", "#2878B5")]
            if fitted:
                stages.append((processed, "Processed", "#D65F5F"))
            fig, axes = plt.subplots(
                len(page), len(stages),
                figsize=(6.5 * len(stages), 3.4 * len(page)),
                squeeze=False,
            )
            for row, col in enumerate(page):
                for col_idx, (frame, stage, color) in enumerate(stages):
                    ax = axes[row, col_idx]
                    values = frame[col].dropna()
                    sns.histplot(
                        values, bins=bins, stat="density", kde=values.nunique() > 1,
                        color=color, alpha=0.55, edgecolor="white", ax=ax,
                    )
                    ax.set_title(
                        f"{col} — {stage} (skewness={values.skew():.3f})",
                        fontweight="bold",
                    )
                    ax.set_xlabel(f"{col} value")
                    ax.set_ylabel("Density")
                    ax.grid(axis="y", alpha=0.2)
            fig.suptitle(
                "Raw feature distributions" if not fitted
                else "Feature distributions before and after preprocessing",
                fontsize=15, fontweight="bold",
            )
            fig.tight_layout(rect=(0, 0, 1, 0.97))
            figures.append(fig)
        return figures
