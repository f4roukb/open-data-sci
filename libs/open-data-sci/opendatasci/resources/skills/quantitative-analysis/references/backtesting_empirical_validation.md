# Quantitative Analysis — Backtesting & Empirical Validation

Backtesting on historical data is a necessary but insufficient validation; without controls for look-ahead bias, survivorship bias, and overfitting, backtest results are unreliable guides to out-of-sample performance.

**Using only what was known**
- Give every input the time it became *available*, not the period it describes: accounts are published weeks after the quarter ends, economic figures are revised, and a closing price can't be traded at that same close
- Signals computed at one step should act at the next; shifting the signal by one extra period and seeing results collapse suggests timing was doing the work
- Statistics computed over the whole sample (a mean used for scaling, a universe picked by today's membership, prices adjusted for later events) bring the future in quietly
- A universe of today's survivors leaves out the failures; use membership as it was on each date, or state the bias and its likely direction

**Validating**
- Walk-forward validation — fitting on a rolling or expanding training window and evaluating on a subsequent out-of-sample period — better mimics the real operational setting than a single historical simulation
- When outcomes span several periods, neighbouring samples overlap: leave a gap (purge and embargo) between training and validation
- Multiple testing inflates apparent strategy performance; the more configurations that are tried on the same historical period, the more likely the best-performing one succeeds by chance — count the trials, and judge the best against what the best of that many random ones would show (the deflated Sharpe ratio does this)
- Keep a final period untouched, and look at it once; after a second look it is part of the training data
- Results should survive small changes of parameters, dates and universe: an isolated peak surrounded by poor settings is probably noise

**Being realistic**
- Transaction costs, slippage, and capacity constraints routinely close the gap between theoretical and realised performance; a backtest that ignores them is optimistic by construction — finding the cost at which the advantage disappears is more convincing than defending one estimate
- Compare with an honest alternative (buy and hold, the current policy, a random strategy with the same exposure and turnover) after costs and at similar risk
- Report the path as well as the average: worst drawdown, longest time under water, turnover, performance by year and regime, and the share of the result owed to the few best periods
- Annualised Sharpe ratios carry wide intervals over a few years of data, and autocorrelated returns make them look better than they are
- A mechanism that explains why the effect exists, and why it hasn't gone away, is evidence that no amount of backtesting replaces

These checks apply to any policy tested on history, such as pricing, inventory or staffing rules, where the policy would also have changed the data it is tested on.
