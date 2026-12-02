"""Step 3: reduce every variable cluster to one reproducible factor."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd
from sklearn.decomposition import KernelPCA, PCA
from sklearn.manifold import Isomap, TSNE
from sklearn.neighbors import KNeighborsRegressor


class FactorExtractor:
    """Fit one-dimensional, reusable factors for fixed variable clusters.

    Cluster membership is supplied by :class:`VariableClusterer` and is never
    re-estimated during :meth:`transform`. Each supported method is fitted
    independently within each cluster.
    """

    _METHODS = {"pca", "equal_weight", "kernel_pca", "isomap", "tsne"}

    def __init__(self, cfg: dict, clusters: dict[str, list[str]]):
        """Initialize a factor extractor from method settings and clusters.

        Args:
            cfg: Factor configuration. ``method`` selects the extractor;
                method-specific options include PCA solver settings,
                KernelPCA kernel parameters, Isomap neighborhood/metric
                settings, t-SNE optimization settings, and
                ``transform_neighbors`` for the t-SNE approximation.
            clusters: Mapping from stable cluster names to ordered feature
                names. Each cluster produces exactly one factor.

        Returns:
            None. Fitted models are created by :meth:`fit`.

        Raises:
            TypeError: If ``cfg`` or ``clusters`` is not a mapping.
            ValueError: If the factor method or cluster definition is invalid.
        """
        if not isinstance(cfg, Mapping):
            raise TypeError("cfg must be a mapping")
        if not isinstance(clusters, Mapping) or not clusters:
            raise ValueError("clusters must be a non-empty mapping")
        self.cfg = dict(cfg)
        self.clusters = {str(k): list(v) for k, v in clusters.items()}
        if any(not cols for cols in self.clusters.values()):
            raise ValueError("Each cluster must contain at least one variable")
        self.method = self.cfg.get("method", "pca")
        if self.method not in self._METHODS:
            raise ValueError(f"Unknown factor method: {self.method}")

    @staticmethod
    def _score_sign(score: np.ndarray, anchor: np.ndarray) -> float:
        """Choose a deterministic sign by aligning a score with an anchor.

        Args:
            score: Candidate one-dimensional factor values.
            anchor: Reference feature values from the same observations.

        Returns:
            ``1.0`` when the correlation is nonnegative or undefined, and
            ``-1.0`` otherwise.
        """
        corr = np.corrcoef(score, anchor)[0, 1]
        return 1.0 if np.isnan(corr) or corr >= 0 else -1.0

    def _validate_input(self, x: pd.DataFrame) -> None:
        """Validate a numeric, complete feature matrix for factor fitting.

        Args:
            x: Rows-by-features DataFrame containing every configured cluster
                variable.

        Returns:
            None.

        Raises:
            TypeError: If ``x`` is not a DataFrame.
            ValueError: If required variables are missing, duplicated, or
                contain nonnumeric or missing values.
        """
        if not isinstance(x, pd.DataFrame):
            raise TypeError("x must be a pandas DataFrame")
        required = [col for cols in self.clusters.values() for col in cols]
        missing = [col for col in required if col not in x.columns]
        if missing:
            raise ValueError(f"Factor input is missing cluster variables: {missing}")
        if len(set(required)) != len(required):
            raise ValueError("A variable cannot belong to multiple configured clusters")
        if x.index.has_duplicates:
            raise ValueError("Factor input index must be unique")
        if not all(pd.api.types.is_numeric_dtype(x[col]) for col in required):
            raise ValueError("Factor variables must be numeric")
        if x[required].isna().any().any():
            raise ValueError("Factor input contains missing values")

    def _equal_weight_signs(self, x: pd.DataFrame, cols: list[str]) -> np.ndarray:
        """Compute training-only sign alignment for equal-weight factors.

        Args:
            x: Complete training feature matrix.
            cols: Variables in one cluster.

        Returns:
            A vector of ``+1``/``-1`` signs, one per cluster variable.

        Raises:
            ValueError: If ``equal_weight_anchor`` names an unknown variable or
                unsupported anchor rule.
        """
        anchor_cfg = self.cfg.get("equal_weight_anchor", "first")
        if anchor_cfg == "first":
            anchor = cols[0]
        elif anchor_cfg == "max_abs_correlation":
            anchor = x[cols].corr().abs().sum().idxmax()
        elif anchor_cfg in cols:
            anchor = anchor_cfg
        else:
            raise ValueError(
                "equal_weight_anchor must be 'first', 'max_abs_correlation', "
                "or a variable in the cluster"
            )
        correlations = x[cols].corr()[anchor].fillna(0.0)
        return np.sign(correlations).replace(0, 1).to_numpy(dtype=float)

    def _make_kernel_pca(self):
        """Construct the configured one-dimensional KernelPCA estimator.

        Returns:
            An unfitted :class:`sklearn.decomposition.KernelPCA` instance.
        """
        return KernelPCA(
            n_components=1,
            kernel=self.cfg.get("kernel", "rbf"),
            gamma=self.cfg.get("gamma"),
            degree=int(self.cfg.get("degree", 3)),
            coef0=float(self.cfg.get("coef0", 1.0)),
            alpha=float(self.cfg.get("alpha", 1.0)),
            eigen_solver=self.cfg.get("eigen_solver", "auto"),
            fit_inverse_transform=False,
            remove_zero_eig=bool(self.cfg.get("remove_zero_eig", False)),
            random_state=self.cfg.get("random_state", 42),
        )

    def _make_isomap(self):
        """Construct the configured one-dimensional Isomap estimator.

        Returns:
            An unfitted :class:`sklearn.manifold.Isomap` instance. ``metric``
            controls how neighboring observations are measured; ``p`` and
            ``metric_params`` provide additional metric settings.
        """
        kwargs = {
            "n_components": 1,
            "n_neighbors": int(self.cfg.get("n_neighbors", 5)),
            "metric": self.cfg.get("metric", "minkowski"),
            "p": int(self.cfg.get("p", 2)),
            "path_method": self.cfg.get("path_method", "auto"),
            "neighbors_algorithm": self.cfg.get("neighbors_algorithm", "auto"),
            "n_jobs": self.cfg.get("n_jobs"),
        }
        metric_params = self.cfg.get("metric_params")
        if metric_params is not None:
            kwargs["metric_params"] = metric_params
        return Isomap(**kwargs)

    def _make_tsne(self):
        """Construct the configured one-dimensional t-SNE estimator.

        Returns:
            An unfitted :class:`sklearn.manifold.TSNE` instance.
        """
        return TSNE(
            n_components=1,
            perplexity=float(self.cfg.get("perplexity", 30)),
            early_exaggeration=float(self.cfg.get("early_exaggeration", 12.0)),
            learning_rate=self.cfg.get("learning_rate", "auto"),
            max_iter=int(self.cfg.get("max_iter", 1000)),
            n_iter_without_progress=int(self.cfg.get("n_iter_without_progress", 300)),
            metric=self.cfg.get("tsne_metric", "euclidean"),
            init=self.cfg.get("tsne_init", "pca"),
            angle=float(self.cfg.get("angle", 0.5)),
            random_state=int(self.cfg.get("random_state", 42)),
        )

    def fit(self, x: pd.DataFrame):
        """Fit one factor model per configured variable cluster.

        Args:
            x: Training rows-by-features DataFrame. All cluster variables must
                be numeric, complete, and already preprocessed.

        Returns:
            This fitted :class:`FactorExtractor` instance.

        Raises:
            ValueError: If a method-specific estimator rejects its parameters,
                if a cluster cannot be fitted, or if the input is invalid.
        """
        self._validate_input(x)
        self.models_, self.signs_, self.loadings_, self.explained_variance_ = {}, {}, {}, {}
        for name, cols in self.clusters.items():
            a = x[cols].to_numpy(dtype=float)
            anchor = a[:, 0]
            if self.method == "pca":
                model = PCA(
                    n_components=1,
                    svd_solver=self.cfg.get("pca_svd_solver", "auto"),
                    whiten=bool(self.cfg.get("pca_whiten", False)),
                    random_state=self.cfg.get("random_state", 42),
                ).fit(a)
                loading = model.components_[0]
                sign = 1.0 if loading[np.argmax(np.abs(loading))] >= 0 else -1.0
                self.loadings_[name] = dict(zip(cols, loading * sign))
                self.explained_variance_[name] = float(model.explained_variance_ratio_[0])
            elif self.method == "equal_weight":
                model, sign = self._equal_weight_signs(x, cols), 1.0
                self.loadings_[name] = dict(zip(cols, model / len(cols)))
                self.explained_variance_[name] = np.nan
            elif self.method == "kernel_pca":
                model = self._make_kernel_pca().fit(a)
                sign = self._score_sign(model.transform(a).ravel(), anchor)
                self.loadings_[name], self.explained_variance_[name] = {}, np.nan
            elif self.method == "isomap":
                model = self._make_isomap().fit(a)
                sign = self._score_sign(model.transform(a).ravel(), anchor)
                self.loadings_[name], self.explained_variance_[name] = {}, np.nan
            else:
                score = self._make_tsne().fit_transform(a).ravel()
                sign = self._score_sign(score, anchor)
                n_neighbors = min(int(self.cfg.get("transform_neighbors", 10)), len(a))
                if n_neighbors < 1:
                    raise ValueError("transform_neighbors must be positive")
                model = KNeighborsRegressor(
                    n_neighbors=n_neighbors, weights="distance"
                ).fit(a, score)
                self.loadings_[name], self.explained_variance_[name] = {}, np.nan
            self.models_[name], self.signs_[name] = model, sign
        self.feature_names_ = list(x.columns)
        self.fitted_ = True
        return self

    def transform(self, x: pd.DataFrame) -> pd.DataFrame:
        """Transform rows with the already fitted cluster-specific models.

        Args:
            x: New rows-by-features DataFrame containing the same cluster
                variables used during :meth:`fit`.

        Returns:
            DataFrame with one factor column per cluster and the input index.

        Raises:
            RuntimeError: If called before :meth:`fit`.
            ValueError: If the input schema or values are invalid.
        """
        if not getattr(self, "fitted_", False):
            raise RuntimeError("Call fit before transform")
        self._validate_input(x)
        if list(x.columns) != self.feature_names_:
            raise ValueError("Factor feature order changed after fit")
        result = {}
        for name, cols in self.clusters.items():
            a, model = x[cols].to_numpy(dtype=float), self.models_[name]
            if self.method == "equal_weight":
                score = (a * model).mean(axis=1)
            elif self.method == "tsne":
                score = model.predict(a).ravel() * self.signs_[name]
            else:
                score = model.transform(a).ravel() * self.signs_[name]
            result[f"factor_{name.split('_')[-1]}"] = score
        return pd.DataFrame(result, index=x.index)

    def fit_transform(self, x: pd.DataFrame) -> pd.DataFrame:
        """Fit factors on ``x`` and immediately transform the same rows.

        Args:
            x: Training rows-by-features DataFrame.

        Returns:
            One-factor-per-cluster DataFrame aligned to ``x.index``.
        """
        return self.fit(x).transform(x)
