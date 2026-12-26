# AutoML — Forecasting

- statsforecast expects one long DataFrame with columns `unique_id` (the series), `ds` (a timestamp) and `y` (the value); reshape wide data (one column per series) with `melt` first, and give a single series one `unique_id`
- Set `freq` to the data's pandas frequency (`"D"`, `"W"`, `"MS"`, `"h"`, ...) and `season_length` to the seasonal period in those steps (12 for monthly data with a yearly cycle, 7 for daily data with a weekly one); a wrong season length silently produces poor models
- Always include a seasonal-naive (or naive) model as the baseline, and compare every automatic model against it on the same cross-validation windows:

```python
from statsforecast import StatsForecast
from statsforecast.models import AutoARIMA, AutoETS, AutoTheta, SeasonalNaive

sf = StatsForecast(
    models=[
        AutoARIMA(season_length=12),
        AutoETS(season_length=12),
        AutoTheta(season_length=12),
        SeasonalNaive(season_length=12),
    ],
    freq="MS",
    n_jobs=-1,
)
cv = sf.cross_validation(df=df, h=12, n_windows=3, step_size=12)
# cv has unique_id, ds, cutoff, y and one column per model: score each against y
forecast = sf.forecast(df=df, h=12, level=[80, 95])  # adds <model>-lo-95 / -hi-95 columns
```

- `h` is the forecast horizon the user cares about; cross-validate with that same horizon, and enough windows (`n_windows`) to cover different seasons, since one window can flatter a model by luck
- Choose the model per series or overall by its cross-validated error (MAE, RMSE or MASE, which is relative to the naive forecast and comparable across series), never by in-sample fit
- Report forecasts with their prediction intervals: a point forecast alone hides how uncertain it is, and the intervals widen with the horizon for good reason
- These are statistical models of the series alone; when external drivers (prices, holidays, weather) matter, model them explicitly, and see the `quantitative-analysis` skill's time-series reference for the analysis itself
