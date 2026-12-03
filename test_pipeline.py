import copy
import io
import joblib
import numpy as np
import pandas as pd
import pytest

from src.data import construct_target, prepare_ivol
from src.clustering import VariableClusterer
from src.evaluation import EvaluationReporter
from src.modeling import VolatilityModel
from src.pipeline import ResearchPipeline
from src.preprocessing import FeaturePreprocessor
from src.smoothing import FeatureSmoother, smooth, smooth_features


def data_cfg(features):
    return {"date_col": "date", "stock_col": "symbol", "ivol_col": "ivol_t", "feature_cols": features}


def test_target_never_crosses_stock_and_preserves_dates():
    df = pd.DataFrame({"date": pd.to_datetime(["2025-01-02", "2025-01-03"] * 2),
                       "symbol": ["A", "A", "B", "B"], "ivol_t": [1., 3., 10., 11.], "x": range(4)})
    out, _ = construct_target(df, data_cfg(["x"] * 40))
    assert out.loc[(out.symbol == "A") & (out.date.dt.day == 2), "target"].iloc[0] == 2
    assert out.loc[(out.symbol == "B") & (out.date.dt.day == 2), "target"].iloc[0] == 1
    assert out.groupby("symbol")["target"].apply(lambda s: s.isna().sum()).eq(1).all()


def test_stock_specific_gap_is_excluded():
    df = pd.DataFrame({"date": pd.to_datetime(["2025-01-02", "2025-01-06", "2025-01-02", "2025-01-03", "2025-01-06"]),
                       "symbol": ["A", "A", "B", "B", "B"], "ivol_t": [1., 2., 4., 5., 6.], "x": range(5)})
    out, exc = construct_target(df, data_cfg(["x"] * 40))
    row = out[(out.symbol == "A") & (out.date == "2025-01-02")].iloc[0]
    assert pd.isna(row.target)
    assert row.target_exclusion_reason == "not_next_panel_trading_date"


def synthetic_config(cols):
    return {"name": "test", "data": data_cfg(cols),
            "preprocessing": {"imputation": "pooled_median", "transform": "none", "skew_threshold": 99, "scaler": "standard"},
            "smoothing": {"method": "none"},
            "clustering": {"method": "hierarchical", "correlation": "pearson", "dissimilarity": "one_minus_abs", "n_clusters": 3},
            "factors": {"method": "pca", "random_state": 7},
            "model": {"method": "ols", "covariance": "HC3"}}


def synthetic_panel():
    rng = np.random.default_rng(7); cols = [f"x{i}" for i in range(40)]
    dates = pd.bdate_range("2025-01-02", periods=12)
    rows = []
    for stock in ["A", "B", "C"]:
        for j, date in enumerate(dates):
            vals = rng.normal(size=40) + np.repeat([0, 2, -1, 1], 10)
            rows.append([date, stock, 1 + .1*j + rng.normal(scale=.01), *vals])
    return pd.DataFrame(rows, columns=["date", "symbol", "ivol_t", *cols]), cols


def test_pipeline_serialization_and_method_swap():
    df, cols = synthetic_panel(); cfg = synthetic_config(cols)
    pipe = ResearchPipeline(cfg).fit(df)
    before = pipe.predict(df).prediction.to_numpy()
    buffer = io.BytesIO(); joblib.dump(pipe, buffer); buffer.seek(0)
    after = joblib.load(buffer).predict(df).prediction.to_numpy()
    np.testing.assert_allclose(before, after, rtol=0, atol=1e-12)
    cfg2 = synthetic_config(cols); cfg2["factors"]["method"] = "equal_weight"; cfg2["model"]["method"] = "ridge"
    ResearchPipeline(cfg2).fit(df)


def test_target_missing_rows_are_retained_until_model_fit():
    df, cols = synthetic_panel()
    pipe = ResearchPipeline(synthetic_config(cols)).fit(df)

    # Each stock's final observation has no next-day label.  Those rows must
    # still participate in the full-panel preprocessing/factor stages.
    assert len(pipe.analysis_data_) == len(df)
    assert int(pipe.analysis_data_["target"].isna().sum()) == 3
    assert len(pipe.factors_) == len(df)

    # The supervised model is the first stage allowed to exclude them.
    assert len(pipe.model_data_) == len(df) - 3
    assert len(pipe.model_x_) == len(df) - 3
    assert len(pipe.prediction_) == len(df) - 3


def test_transform_does_not_refit():
    df, cols = synthetic_panel(); pipe = ResearchPipeline(synthetic_config(cols)).fit(df)
    means = pipe.preprocessor_.scaler_.mean_.copy()
    clusters = dict(pipe.clusterer_.clusters_)
    loadings = {k: dict(v) for k, v in pipe.factor_extractor_.loadings_.items()}
    changed = df.copy(); changed.loc[changed.index[-3:], cols] += 1_000
    pipe.predict(changed)
    np.testing.assert_array_equal(means, pipe.preprocessor_.scaler_.mean_)
    assert clusters == pipe.clusterer_.clusters_
    assert loadings == pipe.factor_extractor_.loadings_


def test_preprocessor_single_cfg_none_modes_and_required_keys():
    df, cols = synthetic_panel(); cfg = synthetic_config(cols)
    cfg["preprocessing"].update(imputation="none", transform="none", scaler="none")
    prep = FeaturePreprocessor(cfg)
    result = prep.fit_transform(df)
    np.testing.assert_allclose(result, df[cols])
    assert prep.scaler_ is None
    assert not hasattr(prep, "pooled_medians_")
    with pytest.raises(KeyError, match="stock_col"):
        FeaturePreprocessor({"feature_cols": cols})


def test_forward_fill_and_selected_transform_columns():
    df, cols = synthetic_panel(); cfg = synthetic_config(cols)
    df.loc[2, cols[0]] = np.nan
    original_previous = df.loc[1, cols[0]]
    cfg["preprocessing"].update(
        imputation="forward_fill", transform="yeo_johnson",
        transform_columns=[cols[0], cols[6]], skew_threshold=None, scaler="none",
    )
    prep = FeaturePreprocessor(cfg).fit(df)
    assert set(prep.transformers_) == {cols[0], cols[6]}
    assert prep._impute(df).loc[2, cols[0]] == original_previous
    transformed = prep.transform(df)
    np.testing.assert_allclose(transformed[cols[1]], df[cols[1]])


def test_distribution_plot_by_name_and_one_based_index():
    import matplotlib.pyplot as plt

    df, cols = synthetic_panel(); prep = FeaturePreprocessor(synthetic_config(cols)).fit(df)
    figures = prep.plot_distribution(df, columns=cols[2], indices=7, variables_per_figure=2)
    assert len(figures) == 1
    titles = [ax.get_title() for ax in figures[0].axes]
    assert any(cols[2] in title and "skewness=" in title for title in titles)
    assert any(cols[6] in title and "skewness=" in title for title in titles)
    plt.close("all")


def test_distribution_plot_can_run_before_fit():
    import matplotlib.pyplot as plt

    df, cols = synthetic_panel()
    prep = FeaturePreprocessor(synthetic_config(cols))
    figures = prep.plot_distribution(df, indices=[1, 7], variables_per_figure=2)
    assert len(figures) == 1
    assert len(figures[0].axes) == 2  # raw panel only, one axis per variable
    assert all("Raw" in ax.get_title() for ax in figures[0].axes)
    plt.close("all")


def test_distribution_plot_supports_ivol_and_target_columns():
    import matplotlib.pyplot as plt

    df, cols = synthetic_panel()
    df["target"] = df.groupby("symbol")["ivol_t"].shift(-1) - df["ivol_t"]
    prep = FeaturePreprocessor(synthetic_config(cols))

    # Diagnostic columns can be plotted before fitting.
    raw_figures = prep.plot_distribution(
        df, columns=["ivol_t", "target"], variables_per_figure=2
    )
    assert len(raw_figures) == 1
    assert all(any(name in ax.get_title() for name in ("ivol_t", "target"))
               for ax in raw_figures[0].axes)

    # After fitting, they remain on their original scale while feature
    # columns continue to use the learned preprocessing state.
    prep.fit(df)
    processed_figures = prep.plot_distribution(
        df, columns=["ivol_t", "target"], variables_per_figure=2
    )
    assert len(processed_figures) == 1
    assert len(processed_figures[0].axes) == 4
    plt.close("all")


def test_smoother_uses_cfg_and_keeps_none_identity():
    df, cols = synthetic_panel(); cfg = synthetic_config(cols)
    smoother = FeatureSmoother(cfg)
    out = smoother.fit_transform(df[cols], df)
    pd.testing.assert_frame_equal(out, df[cols])
    pd.testing.assert_frame_equal(smooth_features(df[cols], df, cfg), df[cols])
    pd.testing.assert_frame_equal(smooth(df[cols], df, cfg), df[cols])


def test_lowess_is_applied_per_stock_and_loocv_is_available():
    import matplotlib.pyplot as plt

    df, cols = synthetic_panel(); cfg = synthetic_config(cols)
    cfg["smoothing"] = {
        "method": "lowess", "columns": [cols[0]], "lowess_frac": 0.5,
        "lowess_frac_grid": [0.2, 0.5, 0.8], "lowess_it": 1,
    }
    smoother = FeatureSmoother(cfg)
    out = smoother.fit_transform(df[cols], df)
    assert out.index.equals(df.index)
    assert list(out.columns) == cols
    assert np.isfinite(out[cols[0]]).all()
    # Unselected columns remain exactly unchanged.
    pd.testing.assert_series_equal(out[cols[1]], df[cols[1]], check_names=True)
    scores = smoother.lowess_loocv(df, stock="A", feature=cols[0])
    assert list(scores.columns) == ["frac", "mae", "mae_se", "rmse", "rmse_se", "n"]
    assert len(scores) == 3
    assert scores["frac"].tolist() == [0.2, 0.5, 0.8]
    assert (scores[["mae_se", "rmse_se"]] >= 0).all().all()
    assert smoother.best_lowess_frac_ in {0.2, 0.5, 0.8}
    fig, plotted_scores = smoother.plot_lowess_loocv(df, "A", cols[0])
    pd.testing.assert_frame_equal(scores, plotted_scores)
    assert len(fig.axes) == 1
    legend = fig.axes[0].get_legend()
    assert legend is not None
    legend_labels = [text.get_text() for text in legend.get_texts()]
    assert legend_labels[:2] == ["MAE", "RMSE"]
    assert not any("1 SE" in label for label in legend_labels)
    assert all(text.get_fontsize() <= 8 for text in legend.get_texts())
    fig.canvas.draw()
    axes_bbox = fig.axes[0].get_position()
    legend_bbox = legend.get_window_extent(fig.canvas.get_renderer()).transformed(
        fig.transFigure.inverted()
    )
    assert legend_bbox.x0 >= axes_bbox.x1 - 0.01
    plt.close(fig)


def test_evaluation_uses_cfg_and_returns_requested_diagnostics_and_plots():
    import matplotlib.pyplot as plt

    df, cols = synthetic_panel()
    panel = df.rename(columns={"date": "feature_date"}).copy()
    panel["label_end_date"] = panel["feature_date"] + pd.Timedelta(days=1)
    panel["target"] = 0.2 * panel[cols[0]] - 0.1 * panel[cols[1]]
    x = panel[[cols[0], cols[1], "ivol_t"]].rename(columns={cols[0]: "factor_1", cols[1]: "factor_2"})
    pred = x["factor_1"] * 0.2 - x["factor_2"] * 0.1
    cfg = synthetic_config(cols)
    reporter = EvaluationReporter(cfg)
    overall, by_stock, detail = reporter.evaluate(panel, pred)
    assert overall["evaluation_scope"] == "in_sample_no_time_split"
    assert len(by_stock) == 3 and len(detail) == len(panel)
    summary, vif = reporter.diagnostics(panel, x, pred)
    assert set(summary) == {"r2", "adjusted_r2", "condition_number",
                            "jarque_bera_statistic", "jarque_bera_p_value"}
    assert list(vif.columns) == ["term", "vif"]
    figures = reporter.plot_diagnostics(panel, x, pred)
    assert set(figures) == {"residual_vs_fitted", "residual_vs_predictors", "qq", "cooks_distance"}
    assert len(figures["residual_vs_predictors"].axes) == 3
    cooks_ax = figures["cooks_distance"].axes[0]
    cooks_heights = np.asarray([
        segment[:, 1].max() for segment in cooks_ax.collections[0].get_segments()
    ])
    assert np.all(np.diff(cooks_heights) >= -1e-12)
    assert "ascending" in cooks_ax.get_xlabel().lower()
    plt.close("all")


def test_huber_robust_model_and_coefficient_formatting():
    df, cols = synthetic_panel()
    x = df[cols[:3]].rename(columns={cols[0]: "factor_1", cols[1]: "factor_2", cols[2]: "factor_3"})
    y = pd.Series(0.2 * x["factor_1"] - 0.1 * x["factor_2"], index=x.index)
    model = VolatilityModel({"method": "robust", "huber_t": 1.345}).fit(x, y)
    assert np.isfinite(model.predict(x)).all()
    formatted = model.coefficient_table()
    numeric = model.coefficient_table(formatted=False)
    assert formatted["coefficient"].map(lambda value: isinstance(value, str)).all()
    assert numeric["coefficient"].dtype.kind in "fc"
    assert VolatilityModel._format_report_number(2.257133e-07) == "2.2571e-07"


@pytest.mark.parametrize("change", ["preprocessing", "clustering", "lowess", "kernel_pca", "isomap", "tsne", "robust"])
def test_configurable_method_variants_run(change):
    df, cols = synthetic_panel(); cfg = copy.deepcopy(synthetic_config(cols))
    if change == "preprocessing":
        cfg["preprocessing"].update(imputation="by_stock_median", scaler="robust")
    elif change == "clustering":
        cfg["clustering"].update(method="kmeans", correlation="spearman",
                                 dissimilarity="one_minus_squared", n_clusters=4, random_state=7)
    elif change == "lowess":
        cfg["smoothing"].update(method="lowess", columns=cols[:2], lowess_frac=0.4, lowess_it=1)
    elif change == "robust":
        cfg["model"].update(method="robust", huber_t=1.345)
    elif change == "kernel_pca":
        cfg["factors"].update(method="kernel_pca", kernel="rbf", gamma=None)
    elif change == "isomap":
        cfg["factors"].update(method="isomap", n_neighbors=3, metric="euclidean")
    else:
        cfg["factors"].update(method="tsne", perplexity=5, transform_neighbors=3)
    pipe = ResearchPipeline(cfg).fit(df)
    assert len(pipe.prediction_) == 33  # all rows except each stock's panel end
    assert np.isfinite(pipe.prediction_).all()


@pytest.mark.parametrize("dissimilarity", ["one_minus_corr", "one_minus_abs", "one_minus_squared", "angular", "chord", "angular_abs", "chord_abs"])
def test_clustering_dissimilarities_and_plot(dissimilarity):
    import matplotlib.pyplot as plt

    df, cols = synthetic_panel()
    x = df[cols]
    cfg = {"method": "hierarchical", "correlation": "pearson",
           "dissimilarity": dissimilarity, "linkage": "average", "n_clusters": 3}
    clusterer = VariableClusterer(cfg).fit(x)
    assert set(sum(clusterer.clusters_.values(), [])) == set(cols)
    fig = clusterer.plot()
    assert len(fig.axes) == 1
    plt.close(fig)


def test_clustering_linkage_and_kmeans_plot():
    import matplotlib.pyplot as plt

    df, cols = synthetic_panel()
    ward = VariableClusterer({"method": "hierarchical", "dissimilarity": "chord",
                              "linkage": "ward", "n_clusters": 3}).fit(df[cols])
    assert ward.linkage_matrix_.shape[1] == 4
    kmeans = VariableClusterer({"method": "kmeans", "dissimilarity": "angular",
                                "n_clusters": 4, "random_state": 3}).fit(df[cols])
    fig = kmeans.plot()
    assert len(fig.axes) == 1
    assert len(fig.axes[0].get_yticklabels()) == len(cols)
    assert all("Cluster" in label.get_text() for label in fig.axes[0].get_xticklabels())
    plt.close("all")


def test_non_euclidean_linkage_is_rejected():
    df, cols = synthetic_panel()
    with pytest.raises(ValueError, match="requires the Euclidean"):
        VariableClusterer({"method": "hierarchical", "dissimilarity": "one_minus_abs",
                           "linkage": "ward", "n_clusters": 3}).fit(df[cols])


def test_signed_and_absolute_dissimilarities_have_expected_order():
    corr = pd.DataFrame([[1.0, 0.9, -0.9], [0.9, 1.0, -0.8], [-0.9, -0.8, 1.0]],
                        columns=["a", "b", "c"], index=["a", "b", "c"])
    signed = VariableClusterer({"dissimilarity": "chord"})
    absolute = VariableClusterer({"dissimilarity": "chord_abs"})
    signed_dist = signed._compute_dissimilarity(corr)
    absolute_dist = absolute._compute_dissimilarity(corr)
    assert signed_dist.loc["a", "b"] < signed_dist.loc["a", "c"]
    assert absolute_dist.loc["a", "b"] == pytest.approx(absolute_dist.loc["a", "c"])


@pytest.mark.parametrize("method", ["rolling_mean", "ewm"])
def test_causal_smoothers_never_use_future_rows(method):
    df, cols = synthetic_panel(); cfg = synthetic_config(cols)
    cfg["smoothing"] = {"method": method, "window": 3, "alpha": 0.3}
    base = FeatureSmoother(cfg).fit_transform(df[cols], df)
    shocked = df.copy(); last = shocked.groupby("symbol").tail(1).index
    shocked.loc[last, cols] += 1_000
    out = FeatureSmoother(cfg).fit_transform(shocked[cols], shocked)
    keep = df.index.difference(last)
    pd.testing.assert_frame_equal(out.loc[keep], base.loc[keep])


def test_lowess_is_two_sided_and_uses_future_rows():
    # Documents why LOWESS is not used for regression features.
    df, cols = synthetic_panel(); cfg = synthetic_config(cols)
    cfg["smoothing"] = {"method": "lowess", "columns": [cols[0]], "lowess_frac": 0.5, "lowess_it": 0}
    base = FeatureSmoother(cfg).fit_transform(df[cols], df)
    shocked = df.copy(); last = shocked.groupby("symbol").tail(1).index
    shocked.loc[last, cols[0]] += 1_000
    out = FeatureSmoother(cfg).fit_transform(shocked[cols], shocked)
    keep = df.index.difference(last)
    assert not np.allclose(out.loc[keep, cols[0]], base.loc[keep, cols[0]])


def test_log_ivol_target_and_exclusion_drop_both_affected_rows():
    df = pd.DataFrame({"date": pd.to_datetime(["2025-01-02", "2025-01-03", "2025-01-06", "2025-01-07"]),
                       "symbol": ["A"] * 4, "ivol_t": [1.0, np.e, 1.0, 1.0], "x": range(4)})
    cfg = {**data_cfg(["x"] * 40), "ivol_transform": "log"}
    out, _ = construct_target(df, cfg)
    np.testing.assert_allclose(out["ivol_t"], [0.0, 1.0, 0.0, 0.0])
    np.testing.assert_allclose(out["target"].iloc[:3], [1.0, -1.0, 0.0])
    cfg["ivol_exclude"] = [["A", "2025-01-03"]]
    out, _ = construct_target(df, cfg)
    assert out["target"].iloc[:2].isna().all()          # the spike day and the day before
    assert out["target_exclusion_reason"].iloc[1] == "missing_current_ivol"
    assert out["target_exclusion_reason"].iloc[0] == "missing_next_ivol_or_panel_end"
    with pytest.raises(ValueError, match="strictly positive"):
        prepare_ivol(df.assign(ivol_t=0.0), {**data_cfg(["x"] * 40), "ivol_transform": "log"})


def test_yeo_johnson_is_scale_invariant_after_iqr_prescaling():
    df, cols = synthetic_panel(); cfg = synthetic_config(cols)
    df[cols[0]] = np.exp(df[cols[0]])                 # skewed, positive
    cfg["preprocessing"].update(transform="yeo_johnson", transform_columns=[cols[0]],
                                skew_threshold=None, scaler="none")
    a = FeaturePreprocessor(cfg).fit_transform(df)[cols[0]]
    tiny = df.copy(); tiny[cols[0]] *= 1e-7           # same variable in tiny units
    b = FeaturePreprocessor(cfg).fit_transform(tiny)[cols[0]]
    np.testing.assert_allclose(a, b, rtol=1e-6, atol=1e-6)
