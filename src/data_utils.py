"""
data_utils.py

Helpers for the Sentinel-2 NSIR rasters and Otsu masks of the 14 glaciers:
  - cutting the scenes into training tiles (extract_and_save_patches_adaptive,
    process_all_glaciers)
  - downloading and aligning the elevation model (read_opentopo_key, get_raster_bbox_wgs84,
    download_dem_for_glacier, align_dem_to_reference)

The DEM is downloaded separately for every glacier, using the extent of that
glacier's own raster, and areas without DEM coverage are set to NaN (never 0 m).
"""

import os
from pathlib import Path

import numpy as np
import rasterio
import requests
from rasterio.warp import Resampling, reproject, transform_bounds


# =============================================================================
# Training tiles
# =============================================================================

def extract_and_save_patches_adaptive(
    img_array,
    mask_array,
    glacier_name,
    source_filename,
    output_dir,
    target_patch_size=128,
    max_nan_fraction=0.5,
    min_patch_size=32,
):
    """
    Cut an image and its mask into square tiles and save the valid ones as .npy files.

    The tile size is halved until at least 2 x 2 tile positions fit into the image.
    This prevents small glaciers from ending up without any tile just because their
    only possible position lies in the NaN margin.

    Parameters
    ----------
    img_array         : NSIR image, shape (H, W)
    mask_array        : Otsu mask, shape (H, W)
    glacier_name      : glacier name (e.g. "geom_15843"), used in the file name
    source_filename   : name of the original raster file, used in the file name
    output_dir        : Path where the .npy files are written
    target_patch_size : preferred tile size in pixels
    max_nan_fraction  : tiles with a larger NaN fraction (mostly outside the glacier) are dropped
    min_patch_size    : smallest tile size allowed when halving

    Returns
    -------
    number of tiles written (int)
    """
    height, width = img_array.shape
    patch_size = target_patch_size

    # Halve the tile size until at least 2 x 2 = 4 candidate positions exist -> gives the
    # NaN filter a real choice instead of "all or nothing" with a single position
    while patch_size > min_patch_size:
        n_positions_row = height // patch_size
        n_positions_col = width // patch_size
        if n_positions_row >= 2 and n_positions_col >= 2:
            break
        patch_size = patch_size // 2

    # Not even the minimum size fits into the image: nothing to extract
    if height < min_patch_size or width < min_patch_size:
        return 0

    saved_count = 0

    # Non-overlapping tiles of size patch_size
    for row in range(0, height - patch_size + 1, patch_size):
        for col in range(0, width - patch_size + 1, patch_size):
            img_patch = img_array[row:row + patch_size, col:col + patch_size]
            mask_patch = mask_array[row:row + patch_size, col:col + patch_size]

            # Tiles that lie mostly outside the glacier outline are not saved
            nan_frac = np.isnan(mask_patch).mean()
            if nan_frac > max_nan_fraction:
                continue

            # Unique name: glacier + source scene + position + actual tile size
            # (the tile size is needed later to know how much a tile has to be up-scaled)
            base_name = f"{glacier_name}_{Path(source_filename).stem}_r{row}_c{col}_ps{patch_size}"

            np.save(output_dir / f"{base_name}_img.npy", img_patch.astype(np.float32))
            np.save(output_dir / f"{base_name}_mask.npy", mask_patch)
            saved_count += 1

    return saved_count


def process_all_glaciers(glacier_dirs, output_dir, **patch_kwargs):
    """
    Cut all scenes of the given glaciers into training tiles.

    Parameters
    ----------
    glacier_dirs   : list of glacier folders (each with image_nsir/ and mask_otsu/)
    output_dir     : Path where the tiles are written
    **patch_kwargs : passed on to extract_and_save_patches_adaptive
                     (e.g. target_patch_size, max_nan_fraction)

    Returns
    -------
    dict {glacier name: number of tiles written}
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    results = {}

    for glacier in glacier_dirs:
        img_files = sorted((glacier / "image_nsir").glob("*.tif"))
        mask_files = sorted((glacier / "mask_otsu").glob("*.tif"))

        glacier_total = 0
        # zip() pairs image and mask by list position - correct because both lists are
        # sorted and every date has exactly one image and one mask
        for img_path, mask_path in zip(img_files, mask_files):
            with rasterio.open(img_path) as src:
                img = src.read(1)
            with rasterio.open(mask_path) as src:
                mask = src.read(1)

            glacier_total += extract_and_save_patches_adaptive(
                img, mask,
                glacier_name=glacier.name,
                source_filename=img_path.name,
                output_dir=output_dir,
                **patch_kwargs,
            )

        results[glacier.name] = glacier_total

    return results


# =============================================================================
# Elevation model (Copernicus GLO-30 via OpenTopography)
# =============================================================================

def read_opentopo_key(repo_root):
    """
    OpenTopography API key: from the environment variable OPENTOPO_KEY or from the git-ignored
    file opentopo_key.txt in the repository root (one line, only the key). The key is never
    written into code.

    Returns: the key, or None if it is defined in neither place
    """
    key = os.environ.get("OPENTOPO_KEY")
    key_file = Path(repo_root) / "opentopo_key.txt"
    if not key and key_file.exists():
        raw = key_file.read_bytes()
        # Text files created with ">" in Windows PowerShell 5.1 are UTF-16, all others UTF-8
        encoding = "utf-16" if raw[:2] in (b"\xff\xfe", b"\xfe\xff") else "utf-8-sig"
        key = raw.decode(encoding)
    return (key or "").strip() or None


def get_raster_bbox_wgs84(reference_tif_path):
    """
    Bounding box of a raster in WGS84 (lon/lat), the format expected by the
    OpenTopography API.

    Taken from the IMAGE raster rather than from a glacier outline, so that the DEM
    is guaranteed to cover the whole grid it is aligned to later. Must be called for
    EVERY glacier.

    Returns: dict with west, south, east, north (degrees, WGS84)
    """
    with rasterio.open(reference_tif_path) as ref:
        # transform_bounds converts the corners from the local UTM CRS to WGS84
        west, south, east, north = transform_bounds(ref.crs, "EPSG:4326", *ref.bounds)
    return {"west": west, "south": south, "east": east, "north": north}


def download_dem_for_glacier(bbox, out_path, api_key, buffer_deg=0.01):
    """
    Download the Copernicus GLO-30 DEM for a bounding box from the OpenTopography API
    and save it as GeoTIFF.

    Parameters
    ----------
    bbox       : dict with west/south/east/north (degrees, WGS84), e.g. from get_raster_bbox_wgs84()
    out_path   : where the raw DEM is written
    api_key    : OpenTopography API key, see read_opentopo_key(). Never hard-code it.
    buffer_deg : small margin around the box, so that no pixels are missing at the image
                 edge after resampling

    Returns: out_path
    """
    params = {
        "demtype": "COP30",   # Copernicus GLO-30
        "south": bbox["south"] - buffer_deg,
        "north": bbox["north"] + buffer_deg,
        "west": bbox["west"] - buffer_deg,
        "east": bbox["east"] + buffer_deg,
        "outputFormat": "GTiff",
        "API_Key": api_key,
    }
    # The key is part of the request URL, and the error messages of requests quote that URL. Errors
    # are therefore raised anew without it - otherwise the key could end up in a notebook output.
    try:
        response = requests.get("https://portal.opentopography.org/API/globaldem", params=params, timeout=300)
    except requests.RequestException as error:
        raise RuntimeError(f"OpenTopography request failed ({type(error).__name__})") from None
    # Stop on HTTP errors (e.g. invalid key, daily limit) instead of saving an error page as .tif
    if not response.ok:
        raise RuntimeError(f"OpenTopography request failed: HTTP {response.status_code} "
                           f"(401 = key missing or invalid)")

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(response.content)
    return out_path


def align_dem_to_reference(dem_path, reference_tif_path, out_path):
    """
    Reproject and resample a DEM to EXACTLY the grid (CRS, resolution, shape, pixel
    alignment) of a reference raster, e.g. the Otsu mask of a glacier. Afterwards
    dem[i, j] and mask[i, j] refer to the same location.

    The target array starts as NaN and NaN is written as nodata, so areas without DEM
    coverage stay NaN instead of becoming "0 m".

    Returns: out_path
    """
    # Target grid from the reference
    with rasterio.open(reference_tif_path) as ref:
        profile = ref.profile.copy()
        dst_crs = ref.crs
        dst_transform = ref.transform
        dst_shape = (ref.height, ref.width)

    # Initialised with NaN: whatever reproject() does not fill stays recognisably empty
    dst_dem = np.full(dst_shape, np.nan, dtype=np.float32)

    with rasterio.open(dem_path) as src:
        # reproject() does the CRS transformation and the resampling in one step
        reproject(
            source=src.read(1),
            destination=dst_dem,
            src_transform=src.transform,
            src_crs=src.crs,
            src_nodata=src.nodata,           # do not interpret the raw nodata as elevation
            dst_transform=dst_transform,
            dst_crs=dst_crs,
            dst_nodata=np.nan,               # target pixels without coverage = NaN
            resampling=Resampling.bilinear,  # bilinear suits continuous elevation values
        )

    # Keep the metadata of the reference, adjust data type and nodata
    profile.update(dtype=rasterio.float32, count=1, nodata=np.nan)
    with rasterio.open(out_path, "w", **profile) as dst:
        dst.write(dst_dem, 1)

    return out_path
