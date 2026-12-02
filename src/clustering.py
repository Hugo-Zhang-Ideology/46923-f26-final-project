"""Step 2: cluster variables from a correlation-derived dissimilarity."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import dendrogram, fcluster, linkage
from scipy.spatial.distance import squareform
from sklearn.cluster import KMeans


class VariableClusterer:
    """Fit deterministic variable clusters using correlation profiles."""

    _METHODS = {"hierarchical", "kmeans"}
    _CORRELATIONS = {"pearson", "spearman", "kendall"}
    _LINKAGES = {"single", "complete", "average", "weighted", "centroid", "median", "ward"}
    _DISSIMILARITIES = {
        "one_minus_corr",
        "one_minus_abs",
        "one_minus_squared",
        "angular",
        "chord",
        "angular_abs",
        "chord_abs",
    }

    def __init__(self, cfg: dict):
        """Initialize a variable clusterer from configuration.

        Args:
            cfg: Mapping with optional ``method``, ``correlation``,
                ``dissimilarity``, ``linkage``, ``n_clusters``, and
                ``random_state`` entries.

        Returns:
            None. No data-dependent state is learned until :meth:`fit`.

        Raises:
            TypeError: If ``cfg`` is not a dictionary.
            ValueError: If a configured method, correlation, dissimilarity, or
                linkage is unsupported.
        """
        if not isinstance(cfg, dict):
            raise TypeError("cfg must be a dictionary")
        self.cfg = dict(cfg)
        self.method = self.cfg.get("method", "hierarchical")
        self.correlation_method = self.cfg.get("correlation", "pearson")
        self.dissimilarity_method = self.cfg.get("dissimilarity", "one_minus_abs")
        self.linkage_method = self.cfg.get("linkage", "average")
        if self.method not in self._METHODS:
            raise ValueError(f"Unknown clustering method: {self.method}")
        if self.correlation_method not in self._CORRELATIONS:
            raise ValueError(f"Unknown correlation method: {self.correlation_method}")
        if self.dissimilarity_method not in self._DISSIMILARITIES:
            raise ValueError(f"Unknown dissimilarity: {self.dissimilarity_method}")
        if self.linkage_method not in self._LINKAGES:
            raise ValueError(f"Unknown linkage method: {self.linkage_method}")

    def _validate_input(self, x: pd.DataFrame) -> None:
        """Validate the variable matrix used for clustering.

        Args:
            x: Numeric DataFrame whose columns are the variables to cluster.

        Returns:
            None.

        Raises:
            TypeError: If ``x`` is not a DataFrame.
            ValueError: If fewer than three variables, nonnumeric values,
                missing values, or constant columns are present.
        """
        if not isinstance(x, pd.DataFrame):
            raise TypeError("x must be a pandas DataFrame")
        if x.shape[1] < 3:
            raise ValueError("At least three variables are required for clustering")
        if not all(pd.api.types.is_numeric_dtype(x[col]) for col in x.columns):
            raise ValueError("All clustering variables must be numeric")
        if x.isna().any().any():
            raise ValueError("Clustering input contains missing values")
        constant = [col for col in x.columns if x[col].nunique(dropna=False) < 2]
        if constant:
            raise ValueError(f"Constant clustering variables: {constant}")

    def _compute_dissimilarity(self, corr: pd.DataFrame) -> pd.DataFrame:
        """Convert a correlation matrix into a bounded dissimilarity matrix.

        Args:
            corr: Square correlation DataFrame with matching row and column
                labels.

        Returns:
            Symmetric, finite DataFrame with zeros on the diagonal.

        Raises:
            ValueError: If the configured dissimilarity is invalid or produces
                non-finite values.

        Notes:
            ``one_minus_corr`` treats negative correlation as far apart;
            ``one_minus_abs`` and ``one_minus_squared`` treat equal-magnitude
            positive and negative correlations as equally close. ``angular``
            is arccos(correlation)/pi, and ``chord`` is the Euclidean chord
            distance sqrt(2(1-correlation)) for standardized vectors.
            ``angular_abs`` and ``chord_abs`` apply the same constructions to
            abs(correlation), so they are direction-invariant. The
            direction-invariant forms are not accepted for Ward linkage.
        """
        # ``DataFrame.corr`` may expose a read-only NumPy view.  Always make a
        # writable C-contiguous copy before changing the diagonal below.
        corr_values = np.array(corr.to_numpy(dtype=float), dtype=float, copy=True, order="C")
        kind = self.dissimilarity_method
        if kind == "one_minus_corr":
            values = 1.0 - corr_values
        elif kind == "one_minus_abs":
            values = 1.0 - np.abs(corr_values)
        elif kind == "one_minus_squared":
            values = 1.0 - np.square(corr_values)
        elif kind == "angular":
            values = np.arccos(np.clip(corr_values, -1.0, 1.0)) / np.pi
        elif kind == "chord":
            values = np.sqrt(np.maximum(0.0, 2.0 * (1.0 - corr_values)))
        elif kind == "angular_abs":
            values = np.arccos(np.clip(np.abs(corr_values), 0.0, 1.0)) / np.pi
        elif kind == "chord_abs":
            values = np.sqrt(np.maximum(0.0, 2.0 * (1.0 - np.abs(corr_values))))
        else:  # Defensive guard if cfg is mutated after __init__.
            raise ValueError(f"Unknown dissimilarity: {kind}")
        # Arithmetic normally allocates a writable array, but preserving this
        # explicit copy also protects callers that pass read-only matrix views.
        values = np.array((values + values.T) / 2.0, dtype=float, copy=True, order="C")
        np.fill_diagonal(values, 0.0)
        if not np.isfinite(values).all() or (values < -1e-12).any():
            raise ValueError("Dissimilarity matrix contains invalid values")
        return pd.DataFrame(np.maximum(values, 0.0), index=corr.index, columns=corr.columns)

    def _order_clusters(self, labels: Sequence[int], columns: Sequence[str]) -> dict[str, list[str]]:
        """Create deterministic cluster names ordered by first variable.

        Args:
            labels: Integer cluster label for each column.
            columns: Variable names in the same order as ``labels``.

        Returns:
            Mapping such as ``{"cluster_1": ["x1", "x4"]}``.
        """
        groups: dict[int, list[str]] = {}
        for col, label in zip(columns, labels):
            groups.setdefault(int(label), []).append(col)
        ordered = sorted(groups.values(), key=lambda members: min(columns.index(c) for c in members))
        return {f"cluster_{i + 1}": members for i, members in enumerate(ordered)}

    def fit(self, x: pd.DataFrame):
        """Fit correlation-based variable clusters.

        Args:
            x: Numeric rows-by-variables DataFrame. Rows are observations and
                columns are the variables being clustered.

        Returns:
            This fitted :class:`VariableClusterer` instance.

        Raises:
            ValueError: If the requested cluster count, input, distance, or
                linkage configuration is invalid.
        """
        self._validate_input(x)
        n_clusters = int(self.cfg.get("n_clusters", 3))
        if not 3 <= n_clusters <= 5:
            raise ValueError("n_clusters must be 3, 4, or 5")
        corr = x.corr(method=self.correlation_method)
        if corr.isna().any().any() or not np.isfinite(corr.to_numpy()).all():
            raise ValueError("Correlation matrix contains invalid values")
        dist = self._compute_dissimilarity(corr)
        if self.method == "hierarchical":
            if self.linkage_method in {"centroid", "median", "ward"} and self.dissimilarity_method != "chord":
                raise ValueError(
                    f"linkage='{self.linkage_method}' requires the Euclidean 'chord' dissimilarity"
                )
            condensed = squareform(
                np.array(dist.to_numpy(dtype=float), dtype=float, copy=True, order="C"),
                checks=True,
            )
            self.linkage_matrix_ = linkage(condensed, method=self.linkage_method)
            labels = fcluster(self.linkage_matrix_, t=n_clusters, criterion="maxclust")
        else:
            # K-means needs Euclidean rows. Distance profiles make the selected
            # dissimilarity affect the clustering without misusing a condensed
            # distance vector as observations.
            self.kmeans_ = KMeans(
                n_clusters=n_clusters,
                n_init=20,
                random_state=int(self.cfg.get("random_state", 42)),
            ).fit(dist.to_numpy())
            labels = self.kmeans_.labels_ + 1
        self.clusters_ = self._order_clusters(labels.tolist(), list(x.columns))
        self.labels_ = pd.Series(labels, index=x.columns, name="cluster")
        self.correlation_ = corr
        self.dissimilarity_ = dist
        self.feature_names_ = list(x.columns)
        return self

    def fit_transform(self, x: pd.DataFrame) -> dict[str, list[str]]:
        """Fit clusters and return the variable membership mapping.

        Args:
            x: Numeric rows-by-variables DataFrame used for fitting.

        Returns:
            Mapping from deterministic cluster names to variable names.
        """
        return self.fit(x).clusters_

    def plot(self, ax=None, figsize: tuple[float, float] | None = None, **kwargs):
        """Plot fitted clusters through a single method-specific interface.

        Args:
            ax: Optional Matplotlib Axes. If omitted, a new figure and axes are
                created.
            figsize: Optional figure size used only when creating new axes.
            **kwargs: Extra options. For hierarchical clustering, ``labels``
                and ``leaf_rotation`` are passed to SciPy's dendrogram. For
                K-means, ``palette`` may be a Matplotlib color sequence.

        Returns:
            A Matplotlib Figure containing a dendrogram for hierarchical
            clustering or a grouped horizontal variable-membership plot for
            K-means.

        Raises:
            RuntimeError: If called before :meth:`fit`.
            ValueError: If an unsupported plotting option is supplied.
        """
        if not hasattr(self, "clusters_"):
            raise RuntimeError("Call fit before plot")
        allowed_kwargs = {"labels", "leaf_rotation", "palette"}
        unknown_kwargs = set(kwargs) - allowed_kwargs
        if unknown_kwargs:
            raise ValueError(f"Unknown plot options: {sorted(unknown_kwargs)}")
        import matplotlib.pyplot as plt

        if ax is None:
            if figsize is None and self.method == "kmeans":
                figsize = (11, max(6, 0.3 * len(self.feature_names_) + 2))
            fig, ax = plt.subplots(figsize=figsize or (12, 7))
        else:
            fig = ax.figure
        if self.method == "hierarchical":
            dendrogram(
                self.linkage_matrix_,
                labels=kwargs.get("labels", self.feature_names_),
                leaf_rotation=kwargs.get("leaf_rotation", 90),
                ax=ax,
            )
            ax.set_title(f"Hierarchical variable clustering ({self.linkage_method} linkage)")
            ax.set_xlabel("Variable")
            ax.set_ylabel("Dissimilarity")
        else:
            palette = kwargs.get("palette")
            if palette is None:
                palette = list(plt.get_cmap("tab10").colors)
            elif hasattr(palette, "colors"):
                palette = list(palette.colors)
            else:
                palette = list(palette)
            if not palette:
                raise ValueError("palette must contain at least one color")

            # A compact membership chart is easier to read than a full-width
            # bar for every variable: one colored marker identifies the
            # assigned cluster, while shaded blocks separate cluster groups.
            groups = list(self.clusters_.items())
            ordered = [col for _, members in groups for col in members]
            y = np.arange(len(ordered))
            cluster_colors = [palette[i % len(palette)] for i in range(len(groups))]
            if ax is None:
                # This branch is defensive; ``ax`` is created above.
                fig, ax = plt.subplots(figsize=figsize or (11, max(6, len(ordered) * 0.3)))
            for cluster_no, ((cluster_name, members), color) in enumerate(
                zip(groups, cluster_colors), start=1
            ):
                start = sum(len(previous) for _, previous in groups[: cluster_no - 1])
                stop = start + len(members) - 1
                ax.axhspan(
                    start - 0.5, stop + 0.5, color=color, alpha=0.08,
                    linewidth=0, zorder=0,
                )
                ax.scatter(
                    np.full(len(members), cluster_no),
                    np.arange(start, stop + 1),
                    s=150, color=color, edgecolor="white", linewidth=1.2,
                    zorder=3,
                )
                if cluster_no < len(groups):
                    ax.axhline(stop + 0.5, color="#9aa0a6", linewidth=0.9, alpha=0.65)
            ax.set_yticks(y)
            ax.set_yticklabels(ordered, fontsize=9)
            ax.set_xticks(np.arange(1, len(groups) + 1))
            ax.set_xticklabels(
                [f"Cluster {i}\n(n={len(members)})" for i, (_, members) in enumerate(groups, 1)]
            )
            ax.set_xlim(0.5, len(groups) + 0.5)
            ax.set_ylim(len(ordered) - 0.5, -0.5)
            ax.set_title("K-means variable membership", fontsize=14, fontweight="bold", pad=14)
            ax.set_xlabel("Assigned cluster")
            ax.set_ylabel("Variable")
            ax.grid(axis="x", color="#d9dde3", linewidth=0.8, alpha=0.8)
            ax.set_axisbelow(True)
            for spine in ("top", "right"):
                ax.spines[spine].set_visible(False)
        fig.tight_layout()
        return fig

    # Descriptive alias for callers who prefer an explicit name.
    plot_clusters = plot
