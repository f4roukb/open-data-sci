# Python Environment — Finance

See the `finance-yahoo-com` skill before fetching market data, and `quantitative-analysis` for the analysis itself.

### yfinance
- When: prices, dividends and fundamentals from Yahoo Finance. It needs network access, which code execution here does not have, so use it only where the deployment provides network access; otherwise work from data files in the workspace
- Package: `yfinance` (import `yfinance`)
- Docs: https://ranaroussi.github.io/yfinance/
- Popular extras: `repair` (fixes bad prices and splits in downloaded history)
