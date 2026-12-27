---
name: finance-yahoo-com
description: Curated entry point into pulling market data via `finance.yahoo.com` — in practice this means the `yfinance` Python library, which wraps Yahoo Finance's unofficial API. Install `yfinance` with `install_from_pypi` first. Load the reference here before writing any code that fetches prices or fundamentals for a ticker.
metadata:
  app-modes: desktop
---
# finance.yahoo.com Skill

Curated entry point into pulling market data via `finance.yahoo.com` — in practice this means the `yfinance` Python library, which wraps Yahoo Finance's unofficial API. Install `yfinance` with `install_from_pypi` first. Load the reference here before writing any code that fetches prices or fundamentals for a ticker.

## yfinance Basics

- file: references/yfinance_basics.md

Finding symbols, fetching price history for one or many, pulling fundamentals and corporate actions, and what the numbers mean: adjusted prices, look-ahead and survivorship traps, currencies, silent failures on bad symbols, and throttling; load before pulling any Yahoo Finance data.
