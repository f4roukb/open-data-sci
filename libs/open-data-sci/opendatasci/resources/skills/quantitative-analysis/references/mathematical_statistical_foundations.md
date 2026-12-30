# Quantitative Analysis — Mathematical & Statistical Foundations

- Results whose derivation can be traced back to assumptions are easier to defend than results from a procedure applied blindly; knowing which assumption carries the conclusion tells you when to stop trusting it
- Linearity assumptions are convenient but often wrong; understanding where a linear approximation holds and where it breaks down is a core skill — it is local, so moves far larger than those it was fitted on need checking
- Probability distributions carry specific assumptions about the data-generating process; selecting a distribution because it fits historical data is not the same as selecting one because it reflects the underlying mechanism (counts, waiting times, sums, maxima and proportions each suggest their own families)
- Heavy tails and extreme events are often the quantities that matter most in risk-sensitive applications; thin-tail distributional assumptions systematically underestimate tail risk, and with heavy enough tails the sample mean and variance themselves converge slowly or not at all
- Goodness of fit is best judged where it matters: a quantile–quantile plot shows a poor tail that an overall test or a histogram hides
- Dependence is more than correlation: correlation measures linear co-movement, can be zero for strongly dependent variables, and tends to rise in crises exactly when diversification is needed
- Stationarity assumptions underlie much of classical time series analysis; checking for non-stationarity (unit roots, structural breaks, regime changes) before applying methods that assume it prevents misleading inference
- Independence sets the effective sample size: autocorrelated or overlapping observations carry less information than their count suggests, and naive standard errors are then too small
- Nonlinear functions and averages don't commute — the mean of a ratio isn't the ratio of the means, and volatility drags compound growth below the arithmetic mean
- Bayesian and frequentist approaches both have a place: priors help when data is scarce and real knowledge exists, provided the result is shown to be robust to reasonable alternatives
- Checking a derivation or an implementation on a case with a known answer, on limiting cases, on units, or on data simulated from the assumed model catches errors that rereading doesn't
