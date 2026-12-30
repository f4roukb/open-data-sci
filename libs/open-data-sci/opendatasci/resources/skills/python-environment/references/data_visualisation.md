# Python Environment — Data Visualisation

Matplotlib, seaborn and Plotly are preinstalled and cover most needs; the others are installed on demand. For apps the user opens in a browser, see Apps and Dashboards. See `data-science` (communicating findings) for what to plot and how to present it.

### Matplotlib
- When: static figures with full control over every element; the base that seaborn and pandas' `.plot()` build on; save to PNG or SVG
- Package: `matplotlib` (import `matplotlib.pyplot`) — preinstalled
- Docs: https://matplotlib.org/stable/
- Popular extras: none

### seaborn
- When: statistical plots from a DataFrame in one call — distributions, relationships with confidence intervals, faceted grids, heatmaps
- Package: `seaborn` (import `seaborn`) — preinstalled
- Docs: https://seaborn.pydata.org/
- Popular extras: none in common use

### Plotly
- When: interactive charts (hover, zoom) saved as HTML for the user to explore; `plotly.express` for quick figures from a DataFrame
- Package: `plotly` (import `plotly.express`) — preinstalled
- Docs: https://plotly.com/python/
- Popular extras: `express` (plotly.express dependencies), `kaleido` (export figures to PNG, SVG or PDF)

### Altair
- When: declarative, linked interactive charts from a DataFrame, saved as HTML
- Package: `altair` (import `altair`)
- Docs: https://altair-viz.github.io/
- Popular extras: `all`, `save` (PNG, SVG and PDF export)

### Bokeh
- When: custom interactive charts for the browser, with fine control over tools and callbacks
- Package: `bokeh` (import `bokeh.plotting`) — needs approval
- Docs: https://docs.bokeh.org/en/latest/
- Popular extras: none in common use

### plotnine
- When: ggplot2's grammar of graphics, for a user who comes from R
- Package: `plotnine` (import `plotnine`) — needs approval
- Docs: https://plotnine.org/
- Popular extras: `extra`

### HoloViews
- When: quick interactive exploration of many dimensions, drawn by Bokeh, Matplotlib or Plotly
- Package: `holoviews` (import `holoviews`) — needs approval
- Docs: https://holoviews.org/
- Popular extras: `recommended`

### Datashader
- When: plotting millions of points without overplotting, usually through HoloViews
- Package: `datashader` (import `datashader`) — needs approval
- Docs: https://datashader.org/
- Popular extras: none

### Great Tables
- When: presentation-quality tables as HTML from a pandas or Polars DataFrame
- Package: `great-tables` (import `great_tables`) — needs approval
- Docs: https://posit-dev.github.io/great-tables/
- Popular extras: `extra`
