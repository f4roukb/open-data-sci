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

### Dask
- When: tables or arrays larger than memory, or work to spread over every core, with pandas- and NumPy-like APIs; try Polars or DuckDB first, which are simpler on one machine
- Package: `dask` (import `dask.dataframe`) — needs approval
- Docs: https://docs.dask.org/en/stable/
- Popular extras: `dataframe`, `array`, `distributed` (local cluster and its dashboard), `complete`

### Ibis
- When: one DataFrame API that compiles to SQL, to run the same code on DuckDB files here and on a warehouse elsewhere
- Package: `ibis-framework` (import `ibis`) — needs approval
- Docs: https://ibis-project.org/
- Popular extras: `duckdb` (needed to run anything here: install `"ibis-framework[duckdb]"`), `polars`

### xarray
- When: labelled arrays with several dimensions (time × latitude × longitude), and NetCDF or Zarr files
- Package: `xarray` (import `xarray`) — needs approval
- Docs: https://docs.xarray.dev/en/stable/
- Popular extras: `io` (file formats), `accel` (faster computations), `parallel` (Dask)

### h5py
- When: reading and writing HDF5 files, such as scientific data or saved model weights
- Package: `h5py` (import `h5py`) — needs approval
- Docs: https://docs.h5py.org/en/stable/
- Popular extras: none

### PyTables
- When: needed by pandas' `read_hdf` and `to_hdf`
- Package: `tables` (import `tables`) — needs approval
- Docs: https://www.pytables.org/
- Popular extras: none

### netCDF4
- When: reading and writing NetCDF files, directly or through xarray
- Package: `netcdf4` (import `netCDF4`) — needs approval
- Docs: https://unidata.github.io/netcdf4-python/
- Popular extras: none in common use

### Zarr
- When: large chunked, compressed arrays on disk
- Package: `zarr` (import `zarr`) — needs approval
- Docs: https://zarr.readthedocs.io/en/stable/
- Popular extras: `remote` (cloud storage)

### Delta Lake
- When: reading and writing Delta tables without Spark, also through `polars.scan_delta`
- Package: `deltalake` (import `deltalake`) — needs approval
- Docs: https://delta-io.github.io/delta-rs/
- Popular extras: none in common use

### Numba
- When: compiling a numeric Python loop that can't be vectorised, with `@njit`
- Package: `numba` (import `numba`) — needs approval
- Docs: https://numba.readthedocs.io/en/stable/
- Popular extras: none

### SymPy
- When: exact algebra and calculus: solving, differentiating, simplifying, and showing formulas as LaTeX
- Package: `sympy` (import `sympy`) — needs approval
- Docs: https://docs.sympy.org/latest/index.html
- Popular extras: none

### Pandera
- When: checking a DataFrame's columns, types and values against a schema in code; the lighter choice for validation
- Package: `pandera` (import `pandera.pandas`) — needs approval
- Docs: https://pandera.readthedocs.io/en/stable/
- Popular extras: `pandas`, `polars`

### Great Expectations
- When: data-quality suites that a team keeps, documents and reruns; for a check inside one script, use Pandera
- Package: `great-expectations` (import `great_expectations`) — needs approval
- Docs: https://docs.greatexpectations.io/docs/home/
- Popular extras: none needed for DataFrames

### RapidFuzz
- When: fast fuzzy string matching, e.g. company names spelt differently
- Package: `rapidfuzz` (import `rapidfuzz`) — needs approval
- Docs: https://rapidfuzz.github.io/RapidFuzz/
- Popular extras: none in common use

### Splink
- When: record linkage and deduplication of large tables without a shared key, on DuckDB
- Package: `splink` (import `splink`) — needs approval
- Docs: https://moj-analytical-services.github.io/splink/
- Popular extras: none needed with DuckDB

### Requests
- When: calling web APIs and downloading files from Python; only the sites the sandbox allows, or the user approves through `execute`'s `network_domains`, can be reached
- Package: `requests` (import `requests`)
- Docs: https://requests.readthedocs.io/en/latest/
- Popular extras: `socks` (SOCKS proxies)

### Beautiful Soup
- When: extracting data from HTML pages, even malformed ones
- Package: `beautifulsoup4` (import `bs4`)
- Docs: https://www.crummy.com/software/BeautifulSoup/bs4/doc/
- Popular extras: `lxml` (fast parser, preinstalled), `html5lib`

### PyYAML
- When: reading and writing YAML; use `yaml.safe_load`
- Package: `pyyaml` (import `yaml`)
- Docs: https://pyyaml.org/wiki/PyYAMLDocumentation
- Popular extras: none

### tqdm
- When: progress bars for long loops
- Package: `tqdm` (import `tqdm`)
- Docs: https://tqdm.github.io/
- Popular extras: `notebook`

### pytest
- When: running a project's tests, or testing the code you write
- Package: `pytest` (import `pytest`)
- Docs: https://docs.pytest.org/en/stable/
- Popular extras: none in common use

### Faker
- When: realistic made-up data (names, addresses, dates) for examples and tests; say that it is made up
- Package: `faker` (import `faker`) — needs approval
- Docs: https://faker.readthedocs.io/en/master/
- Popular extras: none in common use
