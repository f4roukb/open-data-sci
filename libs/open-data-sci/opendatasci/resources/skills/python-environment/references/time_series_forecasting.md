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
