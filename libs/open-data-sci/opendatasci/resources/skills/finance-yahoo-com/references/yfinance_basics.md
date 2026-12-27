# finance.yahoo.com — Pulling Data with `yfinance`

**Fetching**
- `yfinance` is the interface to use, not `finance.yahoo.com`'s pages directly; install it with `install_from_pypi` first, if the `python-environment` skill is available. It wraps an unofficial, undocumented API that changes, so prefer a recent version, and check its documentation (https://ranaroussi.github.io/yfinance/) when a call fails
- `yf.Search("Apple").quotes` finds symbols from a name; confirm the company, exchange and currency, since the same company trades under several symbols
- `yf.Ticker("AAPL").history(period="1y")` (or `start=`/`end=`, the end date not included) gets one symbol's prices, dividends and splits
- `yf.download(["AAPL", "MSFT"], period="1y")` fetches several symbols in one call, which is faster and less likely to be throttled than a loop. Its columns have two levels, `(field, symbol)`, even for one symbol: `data["Close"]` gives one column per symbol, and `multi_level_index=False` flattens a single one
- Daily data goes back decades; intraday intervals (`interval="1h"`, `"5m"`, `"1m"`) only cover a recent window, shorter for finer ones
- `Ticker.income_stmt`, `.balance_sheet`, `.cashflow` (and their `.quarterly_*` counterparts) give fundamental statements for the last few periods only; `Ticker.dividends` / `.splits` give corporate actions
- `Ticker.info` is a snapshot of today with uneven coverage: read keys with `.get`, and never use it as if it were historical

**What the numbers mean**
- Prices are adjusted for splits and dividends by default (`auto_adjust=True`), which suits return calculations; use `auto_adjust=False` for the prices actually quoted, with the adjusted ones in `Adj Close`
- Adjusted history changes with every new dividend or split, so the same request gives different values later: save the data used, with its date
- Statement columns are dated by the end of the period, not by publication weeks later; treating them as known on that date is look-ahead bias
- Delisted companies are mostly missing, so a study of today's symbols only sees survivors
- Currencies differ by exchange, and some prices are in hundredths (London's in pence); markets have different holidays and time zones, so align them deliberately rather than filling gaps by default

**Checking**
- A wrong or delisted symbol returns an empty table rather than an error: check for empty results, then dates, missing days and implausible jumps before computing anything; `repair=True` corrects some known price errors
- When throttled, wait and fetch less; save what was fetched to the workspace instead of asking again
- Prices can be delayed and are not guaranteed; for decisions with money at stake, say so and suggest confirming with an official source. Yahoo's terms restrict the data to personal use
