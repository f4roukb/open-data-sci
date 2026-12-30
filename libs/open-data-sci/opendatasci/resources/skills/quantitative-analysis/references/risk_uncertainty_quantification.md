# Quantitative Analysis — Risk & Uncertainty Quantification

- Point estimates without uncertainty bounds are incomplete; the width of the confidence or credible interval is often more decision-relevant than the point itself
- Say what an interval covers: a *confidence* interval for a mean is much narrower than a *prediction* interval for the next observation, and confusing them is a common way to understate risk
- Separating uncertainty that more data would reduce from variability that it wouldn't tells the user whether collecting more is worthwhile
- Resampling must respect the data: a plain bootstrap assumes independent rows, a block bootstrap preserves dependence over time, and neither can produce an extreme larger than those observed for the resampled values themselves

**Tail risk**
- Tail risk measures (VaR, CVaR/Expected Shortfall) answer different questions: VaR describes a threshold, CVaR describes what to expect when that threshold is breached — for many purposes CVaR is the more informative measure, though it is harder to estimate and to backtest
- State the level, the horizon and the sign convention with every figure; scaling a one-day figure by the square root of time assumes independent, identically distributed moves
- Historical simulation, parametric models and extreme value theory differ mostly in how they treat the tail; with few observations beyond the threshold, their disagreement is a fair measure of what isn't known
- Backtest risk figures as well as forecasts: count how often losses exceeded VaR, and whether those breaches cluster

**Simulation and scenarios**
- Monte Carlo simulation provides a flexible framework for propagating uncertainty through complex models; the quality of the output depends entirely on the quality of the input distribution assumptions, dependence between the inputs included — treating related inputs as independent usually understates the extremes
- Report the simulation's own error, which shrinks with the square root of the number of draws, and fix the seed; tail quantities need far more draws than averages
- Scenario analysis and stress testing complement statistical risk measures by exploring tail outcomes that may not be well-represented in historical data; reverse stress testing asks what would have to happen to cause an unacceptable loss

**The model itself**
- Model risk — the risk that the model itself is wrong — is a distinct and often underappreciated source of uncertainty; comparing results across plausible alternative models is a useful guard
- Look for the assumption whose failure would hurt most, and say what would be seen first if it were failing
