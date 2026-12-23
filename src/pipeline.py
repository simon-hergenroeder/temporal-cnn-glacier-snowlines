"""
pipeline.py

Applies the temporal-context models to the complete time series of a glacier
(thesis, chapter 3.6):
  - model choice per scene:
        clean successor within max_gap_days -> main model (CNN-VN)
        otherwise                          -> fallback model (CNN-3V)
  - metrics (AAR, SLA percentiles, elevation-band SLA, fragmentation) for the CNN mask
    AND the Otsu mask
  - log per scene: model used, neighbours used and their gaps, whether the scene is on
    the exclusion list ("markiert" = flagged)

Models are passed as functions glacier_name -> model. The pipeline therefore works both
with the leave-one-glacier-out models (fair evaluation on the 14 glaciers) and with a
final model trained on all glaciers (new glaciers).

Output columns keep the German names of the published result tables:
    modell         : "haupt" (main model, CNN-VN) or "ersatz" (fallback model, CNN-3V)
    n_vorg/n_nachf : number of predecessors/successors used
    abstand_vorg/abstand_nachf : gap to the closest predecessor/successor in days
    markiert       : scene is on the exclusion list (flagged)
"""

import re
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import torch

from src.inference import predict_full_image_temporal
from src.metrics import (compute_fragmentation_metrics, compute_sla_band, compute_sla_percentiles,
                         compute_snow_area_and_aar)
from src.model import build_model


def scene_date(path):
    """Acquisition date from the file name (YYYYMMDD)."""
    return pd.to_datetime(re.search(r"(\d{8})", Path(path).name).group(1), format="%Y%m%d")


def num_channels(cfg):
    """
    Input channels of a model from its configuration:
    current scene + per predecessor/successor (image + flag) + optionally one gap channel each.
    Examples: CNN-VN (1 pred., 1 succ., gaps) = 7, CNN-3V (3 pred.) = 7, CNN-V = 3.
    """
    n_slots = cfg["n_prev"] + cfg["n_next"]
    return 1 + 2 * n_slots + (n_slots if cfg["gaps"] else 0)


def load_model_file(model_path, cfg, encoder_name="resnet34", num_classes=2):
    """
    Load a saved model with the channel number that matches its configuration.

    num_classes: 2 for ice/snow, 3 for ice/bright snow/dark snow. It must match the saved
    weights, otherwise load_state_dict stops with an error message.
    """
    model = build_model(in_channels=num_channels(cfg), num_classes=num_classes, encoder_name=encoder_name)
    model.load_state_dict(torch.load(model_path, map_location="cpu"))
    model.eval()
    return model


def collect_neighbors(img_files, idx, step, n, max_gap_days, glacier, skip):
    """
    Up to n neighbouring images in one direction (step=-1 predecessors, +1 successors),
    closest first, at most max_gap_days away. Scenes in 'skip' are skipped (as in
    training: excluded scenes never appear as context).

    Returns: (list of images, list of gaps in days)
    """
    cur = scene_date(img_files[idx])
    arrays, gaps = [], []
    j = idx + step
    while 0 <= j < len(img_files) and len(arrays) < n:
        d = scene_date(img_files[j])
        gap = abs((d - cur).days)
        if gap > max_gap_days:
            break                              # sorted list: all further scenes are even farther away
        if (glacier, d.strftime("%Y%m%d")) not in skip:
            with rasterio.open(img_files[j]) as ds:
                arrays.append(ds.read(1))
            gaps.append(gap)
        j += step
    return arrays, gaps


def _mask_metrics(mask, pixel_area, dem, prefix):
    """All metrics of one mask (0/1/NaN); keys prefixed with 'cnn_' or 'otsu_'."""
    out = {}
    out.update(compute_snow_area_and_aar(mask, pixel_area))
    if dem is not None:
        out.update(compute_sla_percentiles(mask, dem))
        out.update(compute_sla_band(mask, dem))       # elevation-band SLA
    out.update(compute_fragmentation_metrics(mask))
    return {f"{prefix}{k}": v for k, v in out.items()}


def segment_glacier_timeseries(glacier_dir, get_main, cfg_main, get_fallback, cfg_fallback,
                               dem_aligned=None, skip_scenes=None, flag_scenes=None,
                               max_gap_days=72, mask_out_dir=None, device="cpu"):
    """
    Segment all scenes of one glacier and compute the metrics.

    Parameters
    ----------
    glacier_dir   : glacier folder (with image_nsir/ and mask_otsu/)
    get_main      : function glacier_name -> main model (CNN-VN)
    cfg_main      : dict(n_prev=..., n_next=..., gaps=...) of the main model
    get_fallback  : function glacier_name -> fallback model (CNN-3V)
    cfg_fallback  : configuration of the fallback model
    dem_aligned   : aligned DEM (for the SLA), optional
    skip_scenes   : set of (glacier, YYYYMMDD) - never used as context (exclusion list v2)
    flag_scenes   : set of (glacier, YYYYMMDD) - marked as flagged in the output
    max_gap_days  : maximum gap to predecessor/successor (as in training: 72)
    mask_out_dir  : optional folder for the CNN masks as GeoTIFF

    Returns: DataFrame, one row per scene
    """
    glacier = glacier_dir.name
    skip = skip_scenes or set()
    flags = flag_scenes or set()
    img_files = sorted((glacier_dir / "image_nsir").glob("*.tif"))
    mask_files = {scene_date(f).strftime("%Y%m%d"): f
                  for f in sorted((glacier_dir / "mask_otsu").glob("*.tif"))}

    # Load the models once per glacier (leave-one-glacier-out: the held-out model of this glacier)
    model_main, model_fallback = get_main(glacier), get_fallback(glacier)
    n_prev_max = max(cfg_main["n_prev"], cfg_fallback["n_prev"])
    if mask_out_dir is not None:
        Path(mask_out_dir).mkdir(parents=True, exist_ok=True)

    rows = []
    for idx, img_path in enumerate(img_files):
        d = scene_date(img_path)
        date_key = d.strftime("%Y%m%d")
        mask_path = mask_files.get(date_key)
        if mask_path is None:
            continue
        with rasterio.open(img_path) as ds:
            img = ds.read(1)
        with rasterio.open(mask_path) as ds:
            otsu = ds.read(1)
            pixel_area = ds.res[0] * ds.res[1]
            profile = ds.profile.copy()

        prevs, pg = collect_neighbors(img_files, idx, -1, n_prev_max, max_gap_days, glacier, skip)
        nexts, ng = collect_neighbors(img_files, idx, +1, max(cfg_main["n_next"], 1), max_gap_days, glacier, skip)

        # Model choice: main model only if it can use a successor
        use_main = len(nexts) > 0 and cfg_main["n_next"] > 0
        model, cfg = (model_main, cfg_main) if use_main else (model_fallback, cfg_fallback)

        pred = predict_full_image_temporal(
            model, img, prevs[:cfg["n_prev"]], n_prev=cfg["n_prev"], match_training_scale=True,
            next_arrays=nexts[:cfg["n_next"]], n_next=cfg["n_next"], include_gaps=cfg["gaps"],
            prev_gaps=pg[:cfg["n_prev"]], next_gaps=ng[:cfg["n_next"]], device=device)

        valid = ~np.isnan(otsu)
        cnn = np.where(valid, pred, np.nan).astype(np.float32)   # same valid area as Otsu

        row = {"glacier": glacier, "date": d,
               "modell": "haupt" if use_main else "ersatz",
               "n_vorg": min(len(prevs), cfg["n_prev"]), "n_nachf": min(len(nexts), cfg["n_next"]),
               "abstand_vorg": pg[0] if pg else np.nan, "abstand_nachf": ng[0] if ng else np.nan,
               "markiert": (glacier, date_key) in flags}
        row.update(_mask_metrics(cnn, pixel_area, dem_aligned, "cnn_"))
        row.update(_mask_metrics(otsu, pixel_area, dem_aligned, "otsu_"))
        rows.append(row)

        if mask_out_dir is not None:
            profile.update(dtype="float32", count=1, nodata=np.nan)
            with rasterio.open(Path(mask_out_dir) / f"{glacier}_cnn_{date_key}.tif", "w", **profile) as dst:
                dst.write(cnn, 1)

    return pd.DataFrame(rows)
