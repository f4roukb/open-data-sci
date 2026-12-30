# Python Environment — Time Series and Forecasting

See the `quantitative-analysis` skill (time series and signal analysis) for stationarity, seasonality and backtesting, and `machine-learning` for time-aware splits.

### statsmodels
- When: classical time-series models with diagnostics — ARIMA/SARIMAX, exponential smoothing, seasonal decomposition (STL), stationarity tests (ADF, KPSS), autocorrelation plots
- Package: `statsmodels` (import `statsmodels.tsa`) — preinstalled
- Docs: https://www.statsmodels.org/stable/index.html
- Popular extras: none in common use

### Prophet
- When: business time series with strong seasonality and holidays, where an interpretable trend-plus-seasonality fit is wanted quickly
- Package: `prophet` (import `prophet`)
- Docs: https://facebook.github.io/prophet/docs/quick_start.html
- Popular extras: `parallel` (parallel cross-validation)

### Darts
- When: trying many forecasting models, from exponential smoothing to gradient boosting, behind one API with backtesting
- Package: `darts` (import `darts`) — needs approval
- Docs: https://unit8co.github.io/darts/
- Popular extras: `notorch` (Prophet, LightGBM, XGBoost and CatBoost models), `torch` (neural models; needs the deep-learning option)

### MLForecast
- When: forecasting many series at once with a scikit-learn or gradient-boosting model on lag features
- Package: `mlforecast` (import `mlforecast`) — needs approval
- Docs: https://nixtlaverse.nixtla.io/mlforecast/index.html
- Popular extras: `polars`

### pmdarima
- When: automatic ARIMA order selection (`auto_arima`), as in R; for many series, `statsforecast` is much faster
- Package: `pmdarima` (import `pmdarima`) — needs approval
- Docs: https://alkaline-ml.com/pmdarima/
- Popular extras: none in common use

### arch
- When: volatility models (ARCH, GARCH), unit-root tests, and bootstraps for time series
- Package: `arch` (import `arch`) — needs approval
- Docs: https://arch.readthedocs.io/en/latest/
- Popular extras: none

### tsfresh
- When: turning each series into hundreds of features for a classifier or regressor, keeping the relevant ones
- Package: `tsfresh` (import `tsfresh`) — needs approval
- Docs: https://tsfresh.readthedocs.io/en/latest/
- Popular extras: none in common use

### ruptures
- When: finding change points: when a series' level, trend or variance shifted
- Package: `ruptures` (import `ruptures`) — needs approval
- Docs: https://centre-borelli.github.io/ruptures-docs/
- Popular extras: none in common use

### STUMPY
- When: finding repeated patterns and anomalies in long series, with matrix profiles
- Package: `stumpy` (import `stumpy`) — needs approval
- Docs: https://stumpy.readthedocs.io/en/latest/
- Popular extras: none
