# Machine Learning — Automated Forecasting

- statsforecast's models (AutoARIMA, AutoETS, AutoTheta, AutoCES) choose their own orders and settings per series, fast enough for thousands of series; what remains yours is the data, the horizon, the evaluation and whether the result is good enough. Install it as the `python-environment` skill describes, when that skill is available
- It expects one long DataFrame with columns `unique_id` (the series), `ds` (a timestamp) and `y` (the value); reshape wide data with `melt` first, and give a single series one `unique_id`
- Make each series regular first: fill missing periods explicitly, decide whether a gap means zero or unknown, and drop an incomplete last period
- Set `freq` to the data's pandas frequency (`"D"`, `"W"`, `"MS"`, `"h"`, ...) and `season_length` to the seasonal period in those steps (12 for monthly data with a yearly cycle, 7 for daily data with a weekly one); a wrong season length silently produces poor models, so confirm the cycle in a plot
- Include a seasonal-naive (or naive) model as the reference, and compare every candidate with it on the same cross-validation windows:

```python
from statsforecast import StatsForecast
from statsforecast.models import AutoARIMA, AutoETS, SeasonalNaive

sf = StatsForecast(
    models=[
        AutoARIMA(season_length=12),
        AutoETS(season_length=12),
        SeasonalNaive(season_length=12),
    ],
    freq="MS",
    n_jobs=-1,
)
cv = sf.cross_validation(df=df, h=12, n_windows=3, step_size=12)
# cv has unique_id, ds, cutoff, y and one column per model: score each against y
forecast = sf.forecast(df=df, h=12, level=[80, 95])  # adds <model>-lo-95 / -hi-95 columns
```

- `h` is the horizon the user cares about; cross-validate with that same horizon, over enough windows (`n_windows`) to cover different seasons, since one window can flatter a model by luck
- Choose by cross-validated error (MAE, RMSE, or MASE, which is relative to the naive forecast and comparable across series), never by in-sample fit; choosing one model per series is more flexible, one overall is more stable, and averaging a few often beats both
- Report forecasts with their prediction intervals, after checking how often the intervals contained the truth in cross-validation
- Look at the worst series as well as the average: intermittent, short or recently changed series often need a different treatment
- These are models of the series alone; when external drivers (prices, holidays, weather) matter, or many related series can learn from each other, consider a regression model with lagged features, remembering that a driver must itself be known or forecast for the horizon. The `quantitative-analysis` skill's time-series reference covers the analysis itself
