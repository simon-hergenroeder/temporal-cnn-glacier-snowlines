"""
landsat.py

Landsat 8/9 as an independent reference for contaminated Sentinel-2 scenes
(thesis, chapter 3.5). Data from the Microsoft Planetary Computer (Collection 2,
Level 2), read directly onto the Sentinel-2 grid of a glacier.

NSIR rule as in the Sentinel-2 data set (checked empirically):
    NSIR = (NIR + 0.1)^2 / (SWIR2 + 0.1)   in surface reflectance
(the +0.1 offset is contained in the delivered Sentinel-2 rasters and is reproduced here)
"""

import numpy as np
import planetary_computer
import pystac_client
import rasterio
from rasterio.enums import Resampling
from rasterio.vrt import WarpedVRT

STAC_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"
L_SCALE, L_OFFSET = 0.0000275, -0.2   # Landsat Collection 2: raw value -> surface reflectance
S2_OFFSET = 0.1                       # offset contained in the Sentinel-2 data of this study

_catalog = None


def landsat_item(ls_id):
    """Landsat scene by its ID (e.g. 'LC09_L2SP_195028_20230711_02_T1')."""
    global _catalog
    if _catalog is None:
        _catalog = pystac_client.Client.open(STAC_URL)
    return _catalog.get_collection("landsat-c2-l2").get_item(ls_id)


def read_on_grid(href, ref_path, scale=1.0, offset=0.0, nodata=0):
    """
    Read one band directly onto the grid of the reference file (same CRS, same pixels)
    and scale it. The link is signed afresh every time, because Planetary Computer
    access links expire after about one hour.
    """
    href = planetary_computer.sign(href.split("?")[0])
    with rasterio.open(ref_path) as ref:
        crs, transform, h, w = ref.crs, ref.transform, ref.height, ref.width
    with rasterio.open(href) as src:
        with WarpedVRT(src, crs=crs, transform=transform, width=w, height=h,
                       resampling=Resampling.bilinear, src_nodata=nodata, nodata=nodata) as vrt:
            arr = vrt.read(1).astype(float)
    arr[arr == nodata] = np.nan
    return arr * scale + offset


def landsat_nsir(item, ref_path):
    """Landsat NSIR with the same rule as the Sentinel-2 rasters: (B5 + 0.1)^2 / (B7 + 0.1)."""
    nir = read_on_grid(item.assets["nir08"].href, ref_path, L_SCALE, L_OFFSET) + S2_OFFSET
    swir2 = read_on_grid(item.assets["swir22"].href, ref_path, L_SCALE, L_OFFSET) + S2_OFFSET
    return nir * nir / swir2


def otsu_threshold(values, nbins=256):
    """
    Otsu threshold from a histogram, analogous to the Earth Engine function of
    Sommer et al. (2026): threshold = centre of the histogram bin with the maximum
    between-class variance.
    """
    v = values[np.isfinite(values)]
    hist, edges = np.histogram(v, bins=nbins)
    centers = (edges[:-1] + edges[1:]) / 2
    w0 = np.cumsum(hist)                         # pixels up to and including bin i
    w1 = w0[-1] - w0                             # pixels above
    s0 = np.cumsum(hist * centers)
    m0 = s0 / np.maximum(w0, 1)                  # mean of the lower class
    m1 = (s0[-1] - s0) / np.maximum(w1, 1)       # mean of the upper class
    between = w0 * w1 * (m0 - m1) ** 2           # between-class variance (not normalised)
    return centers[np.argmax(between)]
