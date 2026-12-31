# Data

Made by `scripts/reproduce_data.sh`, not in git.

- `terrain/tiles`: 24 elevation tiles
- `terrain/*.npz`: see `qno/terrain/data.py`
- `fiber/windows.npz`: see `qno/fiber/make_windows.py`

The tiles are from [Terrain Tiles](https://registry.opendata.aws/terrain-tiles) on the Registry of Open Data on AWS, accessed in December 2026. `qno/terrain/tiles.py` lists them, `qno/terrain/tiles.sha256` has their checksums. The data set asks for these [attributions](https://github.com/tilezen/joerd/blob/master/docs/attribution.md) in the regions used here:

- United States 3DEP (formerly NED) and global GMTED2010 and SRTM terrain data courtesy of the U.S. Geological Survey.
- Europe terrain data produced using Copernicus data and information funded by the European Union - EU-DEM layers.
- United Kingdom terrain data © Environment Agency copyright and/or database right 2015. All rights reserved.
- Austria terrain data © offene Daten Österreichs – Digitales Geländemodell (DGM) Österreich.
- Global ETOPO1 terrain data U.S. National Oceanic and Atmospheric Administration.
