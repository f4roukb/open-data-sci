---
name: finance-yahoo-com
description: Curated entry point into pulling market data via `finance.yahoo.com` — in practice this means the `yfinance` Python library, which wraps Yahoo Finance's unofficial API. Install `yfinance` with `install_from_pypi` first when that tool is available; it needs to reach Yahoo Finance, which code can on the desktop; elsewhere, only where the deployment allows it. Load the reference here before writing any code that fetches prices or fundamentals for a ticker.
---
# finance.yahoo.com Skill

Curated entry point into pulling market data via `finance.yahoo.com` — in practice this means the `yfinance` Python library, which wraps Yahoo Finance's unofficial API. Install `yfinance` with `install_from_pypi` first when that tool is available; it needs to reach Yahoo Finance, which code can on the desktop; elsewhere, only where the deployment allows it. Load the reference here before writing any code that fetches prices or fundamentals for a ticker.

## yfinance Basics

- file: references/yfinance_basics.md

The 20% of `yfinance` that covers 80% of tasks: fetching single/multi-ticker price history, pulling fundamentals and corporate actions, and the reliability caveats (inconsistent `.info` coverage, silent failures on bad symbols, unofficial-API throttling) that come with an unofficial API; load before pulling any Yahoo Finance data.
