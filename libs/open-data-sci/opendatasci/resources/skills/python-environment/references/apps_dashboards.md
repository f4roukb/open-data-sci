# Python Environment — Apps and Dashboards

Interactive apps the user opens in a browser. Start the app with `execute`'s `serve_port`, which makes the port reachable on the user's machine; without it the user can't open the app. For a chart that needs no server, save Plotly or Altair HTML instead.

### Streamlit
- When: the quickest way from a script to a data app or dashboard; the default choice
- Package: `streamlit` (import `streamlit`)
- Docs: https://docs.streamlit.io/
- Popular extras: `charts`

### Dash
- When: dashboards of Plotly charts with fine control over layout and callbacks
- Package: `dash` (import `dash`) — needs approval
- Docs: https://dash.plotly.com/
- Popular extras: none in common use

### Gradio
- When: a small demo around a model: inputs in, prediction out
- Package: `gradio` (import `gradio`) — needs approval
- Docs: https://www.gradio.app/docs
- Popular extras: none in common use

### Panel
- When: dashboards from existing Bokeh, HoloViews, Matplotlib or Plotly figures, notebooks included
- Package: `panel` (import `panel`) — needs approval
- Docs: https://panel.holoviz.org/
- Popular extras: `recommended`
