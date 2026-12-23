"""
Download the Copernicus GLO-30 DEM for every glacier and align it to the glacier grid.

For each glacier the DEM is requested from the OpenTopography API for the bounding box of
the glacier's own raster, then reprojected and resampled to exactly that grid
(data/dem/<glacier>_dem.tif and data/dem/<glacier>_dem_aligned.tif). Afterwards every
glacier pixel is checked for a valid elevation.

The API key is NEVER stored in code. It is read from the environment variable OPENTOPO_KEY
or from the git-ignored text file opentopo_key.txt in the repository root (one line, only the key).

    python scripts/prepare_dem.py
"""

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import rasterio

from src.context import load_project_context
from src.data_utils import (align_dem_to_reference, download_dem_for_glacier, get_raster_bbox_wgs84,
                            read_opentopo_key)


def main():
    ctx = load_project_context(exclusion="v1")       # the exclusion list is not needed here
    if not ctx.glacier_dirs:
        sys.exit(f"No glacier folders in {ctx.scenes_dir} - the scene rasters are needed (see README.md).")
    api_key = read_opentopo_key(REPO_ROOT)
    if api_key is None:
        sys.exit("No OpenTopography API key: set OPENTOPO_KEY or create opentopo_key.txt (git-ignored).")
    ctx.dem_dir.mkdir(parents=True, exist_ok=True)

    for gdir in ctx.glacier_dirs:
        g = gdir.name
        ref_path = sorted((gdir / "mask_otsu").glob("*.tif"))[0]    # grid of this glacier
        raw_path = ctx.dem_dir / f"{g}_dem.tif"
        aligned_path = ctx.dem_dir / f"{g}_dem_aligned.tif"
        download_dem_for_glacier(get_raster_bbox_wgs84(ref_path), raw_path, api_key=api_key)
        align_dem_to_reference(raw_path, ref_path, aligned_path)

        # Check: every glacier pixel must have a valid elevation
        with rasterio.open(aligned_path) as ds:
            dem = ds.read(1)
        with rasterio.open(ref_path) as ds:
            inside = ~np.isnan(ds.read(1))
        values = dem[inside]
        print(f"{g}: without elevation {np.isnan(values).mean():.1%} | "
              f"{np.nanmin(values):.0f}-{np.nanmax(values):.0f} m")


if __name__ == "__main__":
    main()
