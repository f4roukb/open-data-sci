# Python Environment — Data Science Core

The everyday stack for loading, cleaning, reshaping and computing over data. Most of it is preinstalled; see the `data-science` skill for how to approach an analysis.

### NumPy
- When: arrays and vectorised numerics underneath everything else; reach for it directly for linear algebra, random sampling and element-wise maths
- Package: `numpy` (import `numpy`) — preinstalled
- Docs: https://numpy.org/doc/stable/
- Popular extras: none

### pandas
- When: the default DataFrame for tabular work of small to medium size — joins, group-bys, time indexes, and reading CSV, Excel, Parquet and Feather files
- Package: `pandas` (import `pandas`) — preinstalled with `parquet` and `feather`, and the Excel readers below
- Docs: https://pandas.pydata.org/docs/
- Popular extras: `parquet` and `feather` (pyarrow), `performance` (numexpr, bottleneck, numba), `computation` (scipy, xarray), `aws` / `gcp` (s3fs / gcsfs), `postgresql`, `mysql`, `sql-other`, `all`
- Don't request the `excel` extra: it needs odfpy, which can't be installed (no wheels), so OpenDocument (`.ods`) files can't be read

### openpyxl
- When: reading and writing `.xlsx` files, the engine pandas uses by default; also editing workbooks cell by cell
- Package: `openpyxl` (import `openpyxl`) — preinstalled
- Docs: https://openpyxl.readthedocs.io/
- Popular extras: none

### python-calamine
- When: the fastest reader of `.xlsx`, `.xls` and `.xlsb` files: `pandas.read_excel(..., engine="calamine")`, and Polars' `read_excel`
- Package: `python-calamine` (import `python_calamine`) — preinstalled
- Docs: https://github.com/dimastbk/python-calamine
- Popular extras: none

### xlrd
- When: reading legacy `.xls` files with pandas
- Package: `xlrd` (import `xlrd`) — preinstalled
- Docs: https://xlrd.readthedocs.io/
- Popular extras: none

### pyxlsb
- When: reading binary `.xlsb` files with pandas (`engine="pyxlsb"`)
- Package: `pyxlsb` (import `pyxlsb`) — preinstalled
- Docs: https://github.com/willtrnr/pyxlsb
- Popular extras: none

### xlsxwriter
- When: writing `.xlsx` files with formatting, formulas and charts: `to_excel(..., engine="xlsxwriter")`
- Package: `xlsxwriter` (import `xlsxwriter`) — preinstalled
- Docs: https://xlsxwriter.readthedocs.io/
- Popular extras: none

### Polars
- When: larger tables or heavy transformations — multi-threaded, lazy queries with `scan_*` that read only the columns and rows needed; often several times faster than pandas
- Package: `polars` (import `polars`) — preinstalled with `calamine`
- Docs: https://docs.pola.rs/api/python/stable/reference/index.html
- Popular extras: `pyarrow` and `pandas` (conversion), `calamine` / `excel` (Excel files), `database` (SQL sources), `deltalake`, `iceberg`, `plot`

### PyArrow
- When: columnar Parquet, Feather and Arrow IPC files, dataset partitions, and zero-copy handover between pandas, polars and DuckDB
- Package: `pyarrow` (import `pyarrow`) — installed with pandas' `parquet` extra
- Docs: https://arrow.apache.org/docs/python/
- Popular extras: none

### SciPy
- When: statistical tests and distributions (`scipy.stats`), optimisation, interpolation, sparse matrices and signal processing
- Package: `scipy` (import `scipy`) — preinstalled
- Docs: https://docs.scipy.org/doc/scipy/
- Popular extras: none in common use

### statsmodels
- When: inferential statistics with full summaries — OLS/GLM with standard errors and p-values, formula interface, ANOVA, and classical time-series models (see Time Series and Forecasting)
- Package: `statsmodels` (import `statsmodels`) — preinstalled
- Docs: https://www.statsmodels.org/stable/index.html
- Popular extras: none in common use

### lxml
- When: parsing XML and HTML files fast, with XPath; also used by `pandas.read_html` and `read_xml`
- Package: `lxml` (import `lxml`) — preinstalled
- Docs: https://lxml.de/
- Popular extras: `cssselect` (CSS selectors), `html5` (html5lib parser), `html-clean` (HTML sanitising)

### IPython
- When: runs notebook cells, so it is there whenever you work in a notebook; rarely imported directly, except `IPython.display` (`display`, `HTML`, `Markdown`, `Image`) to show rich output from a cell
- Package: `ipython` (import `IPython`) — preinstalled
- Docs: https://ipython.readthedocs.io/en/stable/
- Popular extras: none needed
