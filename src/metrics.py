"""
metrics.py

Metrics derived from a binary snow/ice mask (Otsu or CNN):
  - compute_snow_area_and_aar     : snow area and snow-covered fraction (AAR)
  - compute_sla_percentiles       : percentiles of the elevations of all snow pixels
                                    (the 10th percentile is the SLA definition of
                                    Sommer et al. 2026); needs a DEM aligned to the mask
  - compute_sla_band              : SLA after the elevation-band rule
  - compute_fragmentation_metrics : number and size of snow patches, edge density
                                    (computed for completeness, not used in the thesis)

Masks use 0.0 = ice, 1.0 = snow, NaN = outside the glacier / excluded.
"""

import numpy as np
from scipy import ndimage
from scipy.ndimage import binary_erosion


def compute_snow_area_and_aar(mask, pixel_area_m2):
    """
    Snow area, valid glacier area and their ratio.

    The ratio is called AAR in this project: at the end of the ablation period the
    snow-covered fraction equals the accumulation area ratio; at any earlier date it is
    a transient snow-covered fraction (thesis, chapter 3.1).

    Parameters
    ----------
    mask          : array with 0.0 (ice) / 1.0 (snow) / NaN (outside)
    pixel_area_m2 : area of one pixel in m^2

    Returns
    -------
    dict with snow_area_km2, total_area_km2, aar
    """
    valid_mask = ~np.isnan(mask)
    n_valid_pixels = valid_mask.sum()
    n_snow_pixels = np.nansum(mask)

    total_area_km2 = (n_valid_pixels * pixel_area_m2) / 1e6
    snow_area_km2 = (n_snow_pixels * pixel_area_m2) / 1e6

    aar = snow_area_km2 / total_area_km2 if total_area_km2 > 0 else np.nan

    return {
        "snow_area_km2": round(float(snow_area_km2), 3),
        "total_area_km2": round(float(total_area_km2), 3),
        "aar": round(float(aar), 4),
    }


def compute_sla_percentiles(mask, dem, percentiles=[10, 25, 50, 75, 90]):
    """
    Percentiles of the elevations of all snow pixels.

    The 10th percentile is the snow line altitude (SLA) as defined by Sommer et al.
    (2026): the lowest snow pixels, e.g. on avalanche cones at the glacier margin, do
    not represent the snow line.

    The DEM must be on exactly the same grid as the mask (see
    src.data_utils.align_dem_to_reference).

    Returns
    -------
    dict {"sla_p10": ..., "sla_p25": ..., ...}; NaN if the scene has no snow
    """
    snow_pixels = (mask == 1)
    snow_elevations = dem[snow_pixels]
    snow_elevations = snow_elevations[~np.isnan(snow_elevations)]

    result = {}
    for p in percentiles:
        if len(snow_elevations) > 0:
            result[f"sla_p{p}"] = round(float(np.percentile(snow_elevations, p)), 1)
        else:
            result[f"sla_p{p}"] = np.nan  # no snow in the scene -> no SLA
    return result


def compute_fragmentation_metrics(mask):
    """
    Spatial fragmentation of the snow cover (not used in the thesis, kept because the
    columns are part of the published result tables).

      - n_patches              : number of connected snow patches (8-neighbourhood)
      - largest_patch_fraction : share of the total snow area in the largest patch
      - edge_density           : share of snow pixels that touch a non-snow pixel

    Returns: dict with n_patches, largest_patch_fraction, edge_density
    """
    snow_binary = (mask == 1)
    total_snow_pixels = snow_binary.sum()

    if total_snow_pixels == 0:
        return {"n_patches": 0, "largest_patch_fraction": np.nan, "edge_density": np.nan}

    # Connected components; structure=np.ones((3, 3)) also connects diagonal neighbours
    labeled_array, n_patches = ndimage.label(snow_binary, structure=np.ones((3, 3)))

    patch_sizes = ndimage.sum(snow_binary, labeled_array, range(1, n_patches + 1))
    largest_patch_fraction = patch_sizes.max() / total_snow_pixels

    # Edge pixels = pixels removed by eroding the snow area by one pixel
    eroded = binary_erosion(snow_binary)
    edge_pixels = snow_binary & ~eroded
    edge_density = edge_pixels.sum() / total_snow_pixels

    return {
        "n_patches": int(n_patches),
        "largest_patch_fraction": round(float(largest_patch_fraction), 3),
        "edge_density": round(float(edge_density), 3),
    }


def compute_sla_band(mask, dem, band_m=10, threshold=0.5, n_confirm=3, min_pixels=10):
    """
    Snow line altitude after the elevation-band rule (thesis, chapter 3.6).

    Procedure:
      1. Split the glacier into elevation bands of band_m metres (2500-2510, 2510-2520, ...).
      2. Compute the snow fraction of every band (snow pixels / valid pixels in the band).
      3. Search from the bottom for the first band with a snow fraction >= threshold whose
         n_confirm bands above also reach the threshold. Isolated snow patches or avalanche
         cones below the actual snow line therefore do not count.
      4. The result is the LOWER boundary of this band. Without such a band: no SLA (NaN).

    Bands with fewer than min_pixels pixels are skipped (too few pixels for a meaningful
    fraction, e.g. at the summit or on steep flanks); they neither confirm nor interrupt.

    Note: if snow only covers the uppermost < n_confirm + 1 bands, there is no snow line
    according to the rule (NaN), although some snow is present.

    Parameters
    ----------
    mask       : snow/ice mask (0/1/NaN)
    dem        : aligned elevation model, same shape as mask
    band_m     : height of one band in m
    threshold  : minimum snow fraction of a band
    n_confirm  : number of bands above that must reach the threshold as well
    min_pixels : minimum number of pixels for a band to be considered

    Returns
    -------
    dict with
      sla_band       : snow line in m (lower boundary of the band found) or NaN
      sla_band_zunge : True if already the lowest band fulfils the rule - the glacier is then
                       snow-covered down to the tongue and the value is only an upper bound of
                       the actual snow line (typical in spring); "Zunge" = tongue
    """
    empty = {"sla_band": np.nan, "sla_band_zunge": False}

    # Only pixels with a valid mask AND a valid elevation
    valid = ~np.isnan(mask) & np.isfinite(dem)
    if not valid.any():
        return empty

    # Band index per pixel (e.g. 2534 m -> band 253 for 10-m bands), counted from the lowest band
    band = np.floor(dem[valid] / band_m).astype(int)
    b0 = band.min()
    n_pix = np.bincount(band - b0)                                                # pixels per band
    n_snow = np.bincount(band - b0, weights=(mask[valid] == 1).astype(float))     # snow pixels per band

    # Only sufficiently populated bands, ascending by elevation
    populated = np.flatnonzero(n_pix >= min_pixels)
    k = n_confirm + 1                              # band found + confirming bands
    if populated.size < k:
        return empty
    ok = (n_snow[populated] / n_pix[populated]) >= threshold

    # Moving window over k bands: sum == k means "all k bands reach the threshold"
    hits = np.flatnonzero(np.convolve(ok.astype(int), np.ones(k, dtype=int), mode="valid") == k)
    if hits.size == 0:
        return empty

    i = hits[0]                                    # lowest window = snow line
    return {"sla_band": float((populated[i] + b0) * band_m),
            "sla_band_zunge": bool(i == 0)}
