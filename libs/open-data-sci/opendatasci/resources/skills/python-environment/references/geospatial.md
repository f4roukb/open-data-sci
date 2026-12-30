# Python Environment — Geospatial

Data with places in it. Map tiles and geocoders are websites: the sandbox reaches them only once the user approves the domain, though a saved Folium map loads its tiles in the user's own browser.

### GeoPandas
- When: DataFrames with a geometry column: reading shapefiles, GeoJSON and GeoPackage, spatial joins, reprojection, quick maps; start here
- Package: `geopandas` (import `geopandas`)
- Docs: https://geopandas.org/en/stable/
- Popular extras: `all`

### Shapely
- When: geometry operations on points, lines and polygons: buffers, intersections, distances
- Package: `shapely` (import `shapely`) — needs approval
- Docs: https://shapely.readthedocs.io/en/stable/
- Popular extras: none

### pyproj
- When: converting coordinates between reference systems, and distances on the ellipsoid
- Package: `pyproj` (import `pyproj`) — needs approval
- Docs: https://pyproj4.github.io/pyproj/stable/
- Popular extras: none

### Rasterio
- When: reading and writing rasters such as satellite images and elevation models (GeoTIFF)
- Package: `rasterio` (import `rasterio`) — needs approval
- Docs: https://rasterio.readthedocs.io/en/stable/
- Popular extras: `plot`

### Folium
- When: interactive maps saved as HTML: markers, choropleths, heatmaps
- Package: `folium` (import `folium`)
- Docs: https://python-visualization.github.io/folium/latest/
- Popular extras: none

### H3
- When: binning points into hexagons to aggregate or join by area
- Package: `h3` (import `h3`) — needs approval
- Docs: https://uber.github.io/h3-py/
- Popular extras: none in common use
