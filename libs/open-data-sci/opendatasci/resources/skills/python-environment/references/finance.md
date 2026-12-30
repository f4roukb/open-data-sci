# Python Environment — Finance

See the `finance-yahoo-com` skill before fetching market data, and `quantitative-analysis` for the analysis itself.

### yfinance
- When: prices, dividends and fundamentals from Yahoo Finance. It needs to reach Yahoo Finance: code reaches only the sites the deployment allows — on the desktop, GitHub, Hugging Face, arXiv and Yahoo Finance, plus any the user approves through `execute`'s `network_domains`; where it can't, work from data files in the workspace
- Package: `yfinance` (import `yfinance`)
- Docs: https://ranaroussi.github.io/yfinance/
- Popular extras: `repair` (fixes bad prices and splits in downloaded history)

### QuantLib
- When: pricing bonds, options and other derivatives; yield curves, calendars and day counts
- Package: `quantlib` (import `QuantLib`) — needs approval
- Docs: https://quantlib-python-docs.readthedocs.io/en/latest/
- Popular extras: none

### PyPortfolioOpt
- When: portfolio weights from expected returns and a risk model: mean-variance, Black-Litterman, hierarchical risk parity
- Package: `pyportfolioopt` (import `pypfopt`) — needs approval
- Docs: https://pyportfolioopt.readthedocs.io/en/latest/
- Popular extras: none in common use
