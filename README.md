# 2026 Intraday Indicators Project

This repository intentionally uses a small, flat structure. Each file in `src/`
implements one course-project step; `src/pipeline.py` connects them. There is
**no train/validation/test or time split**. All reported regression metrics are
therefore explicitly in-sample and must not be described as out-of-sample
forecast performance.

## Confirmed data facts

- The panel has 12,500 rows, 50 symbols, and 250 shared dates from 2025-01-02
  through 2025-12-31.
- `date`, `symbol`, and `ivol_t` are the date, stock identifier, and supplied
  intraday-volatility field. The remaining 40 columns are the course candidate
  variables and are listed in `config.yaml`.
- Stock-date keys are unique; every stock currently has 250 rows; no CSV value
  is missing under the configured missing-value encodings.
- SHA-256 of the untouched input is
  `97e37cbf2c1c05ad3cbbf80bbd09ad470bcf7635f5fd2ee64aac708daaf44cef`.

The data do not establish the unit/scale of `ivol_t`, whether every indicator
is observable by the chosen prediction time (assumed to be after day-t close),
or semantic rules for structurally inapplicable blanks. No blank is silently
converted to zero. An external exchange calendar would be needed to detect a
market-wide date omitted from the whole file.

## Structure

```text
config.yaml                 one readable configuration
project_analysis.ipynb      editable step-by-step and one-command examples

src/
  data.py                   read, validate, target construction
  preprocessing.py          imputation, skew transform, scaling
  smoothing.py              per-stock feature smoothing and LOWESS LOOCV
  clustering.py             correlation-based variable clustering
  factors.py                one factor per cluster
  modeling.py               OLS / Ridge / Huber robust regression
  evaluation.py             metrics, benchmarks, diagnostics, plots
  visualization.py          correlation and KDE plots
  pipeline.py               end-to-end pipeline and CLI
tests/                      high-risk correctness tests
outputs/                    generated runs (never raw data)
```

## Run

From the repository root:

```powershell
python -m pip install -e .
$env:MPLCONFIGDIR = "$PWD\.mplconfig"
python -m src.run --config config.yaml
pytest
jupyter notebook project_analysis.ipynb
```

Each run writes a timestamped folder under `outputs/` containing the resolved
configuration, input validation/hash, exclusions, clusters, factor loadings,
coefficients, predictions, metrics, diagnostics, plots, and `pipeline.joblib`.
The original CSV is only read.

## Change a method

Edit only `config.yaml`; the pipeline flow remains unchanged. Examples:

- `preprocessing.imputation: none`, `forward_fill`, or `by_stock_median`
- `preprocessing.scaler: none` or `robust`
- `preprocessing.transform_columns: [var_a, var_b]` to transform only selected
  variables; omit it or use `null` to transform all variables

After fitting, distribution plots can select names, one-based indices, or all
features. Every panel shows the variable name, density axes, and raw/processed
skewness:

```python
prep.plot_distribution(data, columns=["quotedspread_dollar_tw"], indices=[7])
prep.plot_distribution(data)  # all configured variables, paginated
```

`plot_distribtuion` is retained as an alias for the spelling in the request.
- `clustering.n_clusters: 4` or `5`
- `clustering.method: kmeans` and `correlation: spearman`
- `clustering.dissimilarity`: `one_minus_corr`, `one_minus_abs`,
  `one_minus_squared`, `angular`, `chord`, `angular_abs`, or `chord_abs`
- `clustering.linkage`: `single`, `complete`, `average`, `weighted`,
  `centroid`, `median`, or `ward`
- `factors.method: equal_weight`, `kernel_pca`, `isomap`, or `tsne`
- `model.method: ridge` or `model.method: robust` for Huber M-estimation;
  `model.huber_t` controls the robust-loss transition constant

Smoothing is performed independently for every stock and every selected
feature time series. Configure `smoothing.method` as `none`, `rolling_mean`,
`ewm`, or `lowess`. LOWESS uses `lowess_frac`, `lowess_it`, and
`lowess_delta`. For one stock and one feature, select the LOWESS fraction by
leave-one-out cross-validation:

```python
smoother = FeatureSmoother(cfg)
fig, scores = smoother.plot_lowess_loocv(
    analysis, stock="AAPL", feature="quotedspread_dollar_tw"
)
```

The returned `scores` table contains MAE and RMSE for each candidate fraction.
It also contains `mae_se` and `rmse_se`; the plot displays each metric with a
shaded ±1 standard-error band. The RMSE standard error uses the delta method
applied to the leave-one-out squared errors.
LOWESS uses the full available series in the pipeline and is therefore a
descriptive smoother in the current no-time-split analysis; using it for a
strict real-time forecast would require a past-only implementation.

The evaluation reporter reads `stock_col` and `ivol_col` directly from `cfg`.
It reports only R-squared, adjusted R-squared, predictor VIF, condition number,
and the Jarque--Bera statistic/p-value. The pipeline also saves four diagnostic
figures: residuals versus fitted values, residuals versus each predictor, a
normal Q-Q plot, and Cook's distance. The Cook's-distance stems are sorted from
smallest to largest, so the horizontal axis is the sorted observation rank.
Cook's distance is based on an auxiliary OLS influence fit, including when the
prediction model is Ridge or Huber robust regression.

`1 - corr` is a valid direction-sensitive dissimilarity: positive correlation
is close and negative correlation is far. It is proportional to squared
Euclidean chord distance for centered, standardized variables, but should not
be passed to Ward as though it were the unsquared Euclidean distance.
`1 - abs(correlation)` and `1 - correlation^2` instead treat correlations of
equal magnitude and opposite sign as equally close. The squared choice shrinks
moderate correlations more strongly (for example, |r|=.5 gives distance .75
instead of .5), so only very strong relationships remain close.

The signed `angular` and `chord` options are mathematically coherent
direction-sensitive distances:
`angular = arccos(correlation) / pi` and
`chord = sqrt(2(1-correlation))`. The `angular_abs` and `chord_abs` variants
are their direction-invariant counterparts. The absolute variants are not
accepted for Ward, because a globally consistent Euclidean embedding is not
guaranteed after independently identifying opposite signs. `centroid`,
`median`, and `ward` are accepted only with signed `chord`.

Hierarchical linkage consumes the precomputed distance. The clusterer's
`plot()` method draws a dendrogram for hierarchical clustering and a
color-grouped variable plot for K-means.

To add a method, implement it in the corresponding small script using the same
`fit`/`transform` or `fit`/`predict` contract and add its name to that script's
method dispatch. No change to the pipeline orchestration is needed.

Scikit-learn t-SNE has no native transform. The optional `tsne` method fits a
distance-weighted nearest-neighbor map from cluster variables to the fitted 1-D
embedding, so later transforms are explicit approximations. PCA, Kernel PCA,
and Isomap retain their native transform semantics.

The `factors` section of `config.yaml` labels every parameter by method. For
example, `metric`, `p`, `metric_params`, and `n_neighbors` control Isomap;
`kernel`, `gamma`, `degree`, and `coef0` control KernelPCA; `perplexity`,
`learning_rate`, and `max_iter` control t-SNE. Parameters for inactive methods
are ignored. The K-means cluster plot uses grouped markers, cluster-size
labels, and shaded cluster blocks so membership is visible without encoding
cluster identity in a misleading bar height.

On Windows with MKL, scikit-learn may warn when K-means has fewer data chunks
than available OpenMP threads. This project clusters only the 40 variable
profiles, so that condition is expected for small inputs and is not a data or
clustering-validity error. To avoid the runtime warning, set the thread limit
before starting Python or Jupyter (and before importing NumPy or scikit-learn):

```powershell
$env:OMP_NUM_THREADS = "1"
python -m src.run --config config.yaml
```

## Statistical interpretation

The target is built within stock as `ivol[t+1] - ivol[t]`, only when the next
row's date equals the next date in the panel-wide calendar. The model includes
all configured factors and day-t `ivol_t`. OLS can use two-way clustered
standard errors by stock and date, which allow within-stock serial dependence
and same-date cross-sectional dependence. With only 50 stock clusters and 250
date clusters, finite-cluster bias remains possible. These standard errors also
treat estimated clusters and factors as fixed; they do not propagate first-step
uncertainty. Bootstrap inference is outside this small first version.

During `ResearchPipeline.fit`, `analysis_data_` and the fitted preprocessing,
smoothing, clustering, and factor stages retain every panel row, including
terminal rows whose `target` is missing. The supervised fit uses the explicit
`model_data_`/`model_x_` subsets only after those stages, and the saved
`validation.json` records both row counts.

Because no split is requested, KDEs, factor construction, method comparison,
fit metrics, and diagnostics are full-sample descriptions. The zero-change and
ivol-only comparisons are in-sample benchmarks, not OOS R-squared.
