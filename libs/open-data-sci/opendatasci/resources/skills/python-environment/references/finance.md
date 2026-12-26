# Python Environment — Finance

See the `finance-yahoo-com` skill before fetching market data, and `quantitative-analysis` for the analysis itself.

### yfinance
- When: prices, dividends and fundamentals from Yahoo Finance. It needs to reach Yahoo Finance: code reaches only the sites the deployment allows — on the desktop, GitHub, Hugging Face, arXiv and Yahoo Finance, plus any the user approves through `execute`'s `network_domains`; where it can't, work from data files in the workspace
- Package: `yfinance` (import `yfinance`)
- Docs: https://ranaroussi.github.io/yfinance/
- Popular extras: `repair` (fixes bad prices and splits in downloaded history)
