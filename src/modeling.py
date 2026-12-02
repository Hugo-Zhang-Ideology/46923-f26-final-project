"""Step 5: OLS, Ridge, and Huber robust regression."""

from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler


class VolatilityModel:
    """Fit the configured regression for next-day volatility change.

    OLS is fitted with statsmodels so coefficient inference is retained.
    Ridge is fitted with scikit-learn and deliberately does not expose
    fabricated OLS p-values or standard errors.
    Robust regression uses statsmodels' HuberT M-estimator, which minimizes a
    Huber loss and downweights large residuals. Its standard errors and
    p-values are RLM asymptotic results, not ordinary-OLS inference.
    """

    _METHODS = {"ols", "ridge", "robust", "huber"}
    _COVARIANCES = {"two_way_cluster", "HC3", "normal", "nonrobust"}

    def __init__(self, cfg: dict):
        """Initialize a volatility model from configuration.

        Args:
            cfg: Mapping with ``method`` equal to ``ols``, ``ridge``, or
                ``robust`` (``huber`` is accepted as an alias).
                OLS additionally accepts ``covariance`` (``normal``, ``HC3``,
                or ``two_way_cluster``); Ridge accepts ``alpha``; robust
                regression accepts the Huber tuning constant ``huber_t``.

        Returns:
            None. Model parameters are learned by :meth:`fit`.

        Raises:
            TypeError: If ``cfg`` is not a dictionary.
            ValueError: If the model method or covariance option is unknown.
        """
        if not isinstance(cfg, dict):
            raise TypeError("cfg must be a dictionary")
        self.cfg = dict(cfg)
        method = self.cfg.get("method", "ols")
        if method not in self._METHODS:
            raise ValueError(f"Unknown model method: {method}")
        if method == "ols" and self.cfg.get("covariance", "normal") not in self._COVARIANCES:
            raise ValueError(f"Unknown OLS covariance: {self.cfg.get('covariance')}")
        if method == "ridge" and float(self.cfg.get("alpha", 1.0)) < 0:
            raise ValueError("Ridge alpha must be nonnegative")
        if method in {"robust", "huber"} and float(self.cfg.get("huber_t", 1.345)) <= 0:
            raise ValueError("huber_t must be positive for robust regression")

    def _validate_input(self, x: pd.DataFrame, y: pd.Series) -> None:
        """Validate regression design and response before fitting.

        Args:
            x: Numeric predictor DataFrame.
            y: Numeric response with one value per row of ``x``.

        Returns:
            None.

        Raises:
            TypeError: If ``x`` or ``y`` has an incompatible type.
            ValueError: If lengths, indices, values, or column names are
                invalid.
        """
        if not isinstance(x, pd.DataFrame) or not isinstance(y, pd.Series):
            raise TypeError("x must be a DataFrame and y must be a Series")
        if len(x) != len(y) or not x.index.equals(y.index):
            raise ValueError("x and y must have identical rows and indices")
        if x.columns.duplicated().any():
            raise ValueError("Regression feature names must be unique")
        if not all(pd.api.types.is_numeric_dtype(x[col]) for col in x.columns):
            raise ValueError("Regression predictors must be numeric")
        if not pd.api.types.is_numeric_dtype(y):
            raise ValueError("Regression response must be numeric")
        if x.isna().any().any() or y.isna().any():
            raise ValueError("Regression inputs cannot contain missing values")

    def fit(self, x: pd.DataFrame, y: pd.Series, stocks=None, dates=None):
        """Fit OLS, Ridge, or Huber robust regression.

        Args:
            x: Predictor DataFrame, normally all constructed factors plus
                day-t intraday volatility.
            y: Response Series, normally ``ivol[t+1] - ivol[t]``.
            stocks: Stock labels used for two-way clustered OLS standard
                errors. Required when ``covariance='two_way_cluster'``.
            dates: Feature dates used for two-way clustered OLS standard
                errors. Required when ``covariance='two_way_cluster'``.

        Returns:
            This fitted :class:`VolatilityModel` instance.  The robust option
            uses ``statsmodels.RLM`` with ``HuberT`` loss and therefore does
            not use the Ridge standardization step.

        Raises:
            ValueError: If inputs are invalid, requested clustered groups are
                missing/misaligned, or a configured option is unsupported.
        """
        self._validate_input(x, y)
        self.feature_names_ = list(x.columns)
        method = self.cfg.get("method", "ols")
        if method == "ols":
            design = sm.add_constant(x, has_constant="add")
            base = sm.OLS(y.to_numpy(), design.to_numpy()).fit()
            covariance = self.cfg.get("covariance", "normal")
            if covariance == "two_way_cluster":
                if stocks is None or dates is None:
                    raise ValueError("Two-way clustered SE requires stocks and dates")
                stocks = pd.Series(stocks, index=x.index)
                dates = pd.Series(dates, index=x.index)
                if stocks.isna().any() or dates.isna().any():
                    raise ValueError("Stock and date groups cannot be missing")
                groups = np.column_stack([
                    pd.Categorical(stocks).codes,
                    pd.Categorical(dates).codes,
                ])
                result = base.get_robustcov_results(cov_type="cluster", groups=groups)
            elif covariance == "HC3":
                result = base.get_robustcov_results(cov_type="HC3")
            elif covariance in {"normal", "nonrobust"}:
                result = base
            else:  # Defensive guard if cfg is mutated after __init__.
                raise ValueError(f"Unknown OLS covariance: {covariance}")
            self.model_, self.design_names_ = result, ["const", *self.feature_names_]
        elif method == "ridge":
            self.scaler_ = StandardScaler().fit(x)
            self.model_ = Ridge(alpha=float(self.cfg.get("alpha", 1.0))).fit(
                self.scaler_.transform(x), y
            )
        else:
            design = sm.add_constant(x, has_constant="add")
            self.model_ = sm.RLM(
                y.to_numpy(),
                design.to_numpy(),
                M=sm.robust.norms.HuberT(t=float(self.cfg.get("huber_t", 1.345))),
            ).fit(
                cov="H1",
                scale_est="mad",
            )
            self.design_names_ = ["const", *self.feature_names_]
        self.fitted_ = True
        return self

    def predict(self, x: pd.DataFrame) -> np.ndarray:
        """Predict the response for new rows using fitted coefficients.

        Args:
            x: Predictor DataFrame with exactly the fitted feature names and
                order.

        Returns:
            One-dimensional NumPy array of predictions.

        Raises:
            RuntimeError: If called before :meth:`fit`.
            ValueError: If feature names/order or values are invalid.
        """
        if not getattr(self, "fitted_", False):
            raise RuntimeError("Call fit before predict")
        if not isinstance(x, pd.DataFrame):
            raise TypeError("x must be a pandas DataFrame")
        if list(x.columns) != self.feature_names_:
            raise ValueError("Regression feature order changed")
        if x.isna().any().any():
            raise ValueError("Regression predictors cannot contain missing values")
        method = self.cfg.get("method", "ols")
        if method in {"ols", "robust", "huber"}:
            return np.asarray(self.model_.predict(sm.add_constant(x, has_constant="add")))
        return np.asarray(self.model_.predict(self.scaler_.transform(x)))

    @staticmethod
    def _format_report_number(value) -> str:
        """Format a coefficient-table number with four displayed decimals.

        Args:
            value: Numeric value to format.

        Returns:
            Fixed-point text for ordinary magnitudes and scientific notation
            with four digits after the mantissa decimal for small or large
            magnitudes, e.g. ``2.2571e-07``.
        """
        if pd.isna(value):
            return "nan"
        value = float(value)
        if not np.isfinite(value):
            return str(value)
        if value == 0 or (1e-4 <= abs(value) < 1e4):
            return f"{value:.4f}"
        return f"{value:.4e}"

    def coefficient_table(self, formatted: bool = True) -> pd.DataFrame:
        """Return fitted coefficients and available inference information.

        Args:
            formatted: If ``True`` (the default), numeric report columns are
                rendered with four decimal places; scientific notation uses
                four digits after the mantissa decimal. Set to ``False`` to
                retain numeric values for downstream calculations.

        Returns:
            For OLS, a DataFrame containing coefficients, standard errors,
            p-values, and confidence intervals. Robust regression returns the
            analogous RLM asymptotic inference quantities. For Ridge, a
            DataFrame with coefficients only is returned; Ridge p-values and
            OLS-style standard errors are intentionally not manufactured.

        Raises:
            RuntimeError: If called before :meth:`fit`.
        """
        if not getattr(self, "fitted_", False):
            raise RuntimeError("Call fit before coefficient_table")
        method = self.cfg.get("method", "ols")
        if method in {"ols", "robust", "huber"}:
            ci = self.model_.conf_int()
            table = pd.DataFrame({
                "term": self.design_names_,
                "coefficient": self.model_.params,
                "std_error": self.model_.bse,
                "p_value": self.model_.pvalues,
                "ci_low": ci[:, 0],
                "ci_high": ci[:, 1],
            })
        else:
            table = pd.DataFrame({
                "term": ["intercept", *self.feature_names_],
                "coefficient": [self.model_.intercept_, *self.model_.coef_],
            })
        if not formatted:
            return table
        formatted_table = table.copy()
        for column in formatted_table.columns:
            if pd.api.types.is_numeric_dtype(formatted_table[column]):
                formatted_table[column] = formatted_table[column].map(self._format_report_number)
        return formatted_table
