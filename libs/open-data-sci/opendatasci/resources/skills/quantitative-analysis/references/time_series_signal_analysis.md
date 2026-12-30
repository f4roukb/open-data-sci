# Quantitative Analysis — Time Series & Signal Analysis

**Before modelling**
- Plot the series, then check its calendar: missing periods, duplicated timestamps, time zones, holidays, changes of definition, and values revised after first publication (a model trained on revised figures saw data nobody had at the time)
- Autocorrelation structure (ACF/PACF plots, Ljung–Box tests) should inform model choice before fitting; ignoring it leads to invalid standard errors and spurious relationships — autocorrelation-robust (Newey–West) errors are the lighter remedy
- The ADF and KPSS tests have opposite null hypotheses, so using both is more informative than either; a structural break can make a stationary series look like it has a unit root
- Seasonality, trend, and irregular components are often better handled explicitly than absorbed into a single model; decomposition (STL, for instance) clarifies what each component contributes, and several seasonal periods can coexist
- Transform for a reason: logs when variation grows with the level, differences when the level wanders; differencing more than needed adds noise and structure of its own

**Relationships between series**
- Spurious regression between integrated time series is a well-documented failure mode; cointegration analysis is the appropriate tool for modelling long-run relationships between non-stationary series
- Lagged correlation and Granger causality say that one series helps predict another, not that it causes it; a shared driver observed at different delays gives the same picture

**Volatility and signals**
- Volatility clustering — the empirical regularity that large moves tend to follow large moves — is a persistent feature of financial and economic time series that constant-variance models ignore; GARCH-family models, exponentially weighted estimates and realised volatility are the usual options, with different data needs
- In frequency analysis, the sampling rate limits what can be seen (anything above half of it folds back as a false lower frequency), and detrending and windowing come before reading a spectrum
- Smoothers and filters that use both sides of a point are fine for description and leak the future when used as features or signals; use one-sided versions there

**Forecasting**
- Choosing the forecast horizon deliberately matters: the right model for one-step-ahead forecasting is often not the right model for long-horizon forecasting
- Naive and seasonal-naive forecasts are the reference; many published gains disappear against them
- Compare methods from several forecast origins with an error suited to the use: scaled errors (MASE) compare across series, percentage errors break near zero and favour low forecasts, and quantile (pinball) loss judges intervals
- Check that intervals cover at their stated rate on held-out data; model-based ones usually ignore uncertainty in the parameters and in the model, and come out too narrow
- Statistical models, regression on lagged features and pre-trained forecasting models each do well in some settings; how many series there are, how long, and whether outside drivers are known in advance are better guides than reputation
