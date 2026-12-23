"""
rgb.py

Sentinel-2 L2A data from the Microsoft Planetary Computer, reprojected onto the grid
of a glacier scene:
  - load_rgb         : true-colour image for visual checks and figures (display only;
                       the networks only ever see the NSIR)
  - load_reflectance : surface reflectance of selected bands (visible albedo test,
                       thesis chapter 3.7)
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.enums import Resampling
from rasterio.transform import array_bounds
from rasterio.vrt import WarpedVRT
from rasterio.warp import transform_bounds

_CATALOG = None


def _catalog():
    """Open the STAC catalogue only once (on first use)."""
    global _CATALOG
    if _CATALOG is None:
        import pystac_client
        _CATALOG = pystac_client.Client.open("https://planetarycomputer.microsoft.com/api/stac/v1")
    return _CATALOG


def _nsir_file(glacier_dir, date):
    """NSIR file of the scene (provides grid, CRS and extent)."""
    key = pd.Timestamp(date).strftime("%Y%m%d")
    hits = sorted((Path(glacier_dir) / "image_nsir").glob(f"*{key}*.tif"))
    if not hits:
        raise FileNotFoundError(f"No NSIR file with {key} in {glacier_dir}")
    return hits[0]


def _scene_items(glacier_dir, date):
    """Grid of the glacier scene and all Sentinel-2 L2A items of that day covering it."""
    with rasterio.open(_nsir_file(glacier_dir, date)) as ds:
        crs, transform, w, h = ds.crs, ds.transform, ds.width, ds.height
    bbox = transform_bounds(crs, "EPSG:4326", *array_bounds(h, w, transform))
    day = pd.Timestamp(date).strftime("%Y-%m-%d")
    items = list(_catalog().search(collections=["sentinel-2-l2a"], bbox=bbox, datetime=day).items())
    return (crs, transform, w, h), items


def load_rgb(glacier_dir, date, cache_dir):
    """True-colour image (B04, B03, B02) of the same day on the glacier grid.

    With several acquisitions on that day, the one with the best coverage is used.
    Results are cached in cache_dir.
    Returns: array (H, W, 3) with raw values (0 = no data) or None."""
    import planetary_computer

    glacier_dir, cache_dir = Path(glacier_dir), Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache = cache_dir / f"{glacier_dir.name}_{pd.Timestamp(date):%Y%m%d}.npy"
    if cache.exists():
        return np.load(cache)

    (crs, transform, w, h), items = _scene_items(glacier_dir, date)

    best, best_coverage = None, 0.0
    for item in items:
        bands = []
        for band in ["B04", "B03", "B02"]:                            # red, green, blue
            href = planetary_computer.sign(item.assets[band].href)    # sign afresh
            with rasterio.open(href) as src, WarpedVRT(
                    src, crs=crs, transform=transform, width=w, height=h,
                    resampling=Resampling.bilinear, nodata=0) as vrt:
                bands.append(vrt.read(1).astype(float))
        rgb = np.dstack(bands)
        coverage = (rgb[..., 0] > 0).mean()
        if coverage > best_coverage:
            best, best_coverage = rgb, coverage
        if coverage > 0.99:
            break

    if best is not None:
        np.save(cache, best)
    return best


def stretch(rgb, glacier_mask, p_low=1, p_high=99.5):
    """Contrast stretch for display: common limits for all three bands (colours are kept),
    computed on the glacier area so that snow and firn are not both saturated white."""
    values = rgb[glacier_mask & (rgb[..., 0] > 0)]
    lo, hi = np.percentile(values, [p_low, p_high])
    return np.clip((rgb - lo) / (hi - lo), 0, 1)


def load_reflectance(glacier_dir, date, cache_dir, bands=("B02", "B03", "B04", "B08")):
    """Surface reflectance (0-1) of selected Sentinel-2 L2A bands on the glacier grid.

    The L2A offset is corrected: from processing baseline 04.00 on (data from January 2022
    and re-processed older data) the values contain +1000 DN, older processings do not.
    Reflectance = (DN - offset) / 10000.

    Returns: (array (H, W, n) float32 with NaN = no data; info dict with baseline, offset and
             sun position) or (None, None) if no image was found.
    Results are cached in cache_dir (array .npy + info .json). The info keys keep the German
    names of the existing cache files ("versatz" = offset, "sonne_zenit"/"sonne_azimut" = sun
    zenith/azimuth)."""
    import planetary_computer

    glacier_dir, cache_dir = Path(glacier_dir), Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{glacier_dir.name}_{pd.Timestamp(date):%Y%m%d}_{'-'.join(bands)}"
    f_arr, f_info = cache_dir / f"{stem}.npy", cache_dir / f"{stem}.json"
    if f_arr.exists() and f_info.exists():
        return np.load(f_arr), json.loads(f_info.read_text())

    (crs, transform, w, h), items = _scene_items(glacier_dir, date)

    best = None                                                   # (array, info, coverage)
    for item in items:
        p = item.properties
        baseline = float(p.get("s2:processing_baseline") or 0)
        offset = 1000 if baseline >= 4.0 else 0
        layers = []
        for band in bands:
            href = planetary_computer.sign(item.assets[band].href)
            with rasterio.open(href) as src, WarpedVRT(
                    src, crs=crs, transform=transform, width=w, height=h,
                    resampling=Resampling.bilinear, nodata=0) as vrt:
                dn = vrt.read(1).astype(np.float32)
            layers.append(np.where(dn > 0, (dn - offset) / 10000.0, np.nan))
        arr = np.dstack(layers).astype(np.float32)
        coverage = np.isfinite(arr[..., 0]).mean()
        if best is None or coverage > best[2]:
            # Sun position: preferably from the Sentinel-2 metadata, otherwise generic STAC fields
            zenith = p.get("s2:mean_solar_zenith")
            if zenith is None and "view:sun_elevation" in p:
                zenith = 90.0 - p["view:sun_elevation"]
            azimuth = p.get("s2:mean_solar_azimuth", p.get("view:sun_azimuth"))
            info = {"item": item.id, "baseline": baseline, "versatz": offset,
                    "sonne_zenit": zenith, "sonne_azimut": azimuth}
            best = (arr, info, coverage)
        if coverage > 0.99:
            break

    if best is None:
        return None, None
    np.save(f_arr, best[0])
    f_info.write_text(json.dumps(best[1]))
    return best[0], best[1]
