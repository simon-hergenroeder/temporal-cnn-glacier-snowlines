"""
outliers.py

Builds the scene table of all glaciers (full_df) from the Otsu masks and derives the
outliers of the Otsu time series that form exclusion list v1 (pre-analysis, thesis
chapter 3.3):
  - contamination candidates : less valid area than usual AND an unusual jump of AAR
                               and Otsu threshold together
  - imbalance candidates     : (almost) complete valid area, but an unstable Otsu
                               threshold (suspected extreme snow/ice imbalance)
"""

import re

import pandas as pd
import rasterio

from src.metrics import compute_fragmentation_metrics, compute_sla_percentiles, compute_snow_area_and_aar


def compute_metrics_timeseries(glacier_dir, dem_aligned):
    """
    Metrics (AAR, SLA percentiles, fragmentation) of EVERY Otsu mask of one glacier.

    Parameters
    ----------
    glacier_dir : glacier folder (contains mask_otsu/)
    dem_aligned : DEM aligned to the glacier grid (same for all dates)

    Returns
    -------
    DataFrame, one row per date
    """
    mask_files = sorted((glacier_dir / "mask_otsu").glob("*.tif"))
    rows = []

    for mask_path in mask_files:
        with rasterio.open(mask_path) as src:
            m = src.read(1)
            pixel_area = src.res[0] * src.res[1]

        # Date from the file name (e.g. "..._S2A_L2A_20150806.tif")
        date_match = re.search(r"(\d{8})", mask_path.name)
        date_str = date_match.group(1) if date_match else None

        row = {"date": date_str, "filename": mask_path.name}
        row.update(compute_snow_area_and_aar(m, pixel_area))
        row.update(compute_sla_percentiles(m, dem_aligned))
        row.update(compute_fragmentation_metrics(m))
        rows.append(row)

    df = pd.DataFrame(rows)
    df["date"] = pd.to_datetime(df["date"], format="%Y%m%d")
    return df.sort_values("date").reset_index(drop=True)


def build_full_df_and_candidates(ctx):
    """
    Scene table over all glaciers and the two outlier candidate lists.

    Parameters
    ----------
    ctx : namespace from src.context.load_project_context() (needs the scenes and DEMs)

    Returns
    -------
    (full_df, contamination_candidates, imbalance_candidates)
        full_df                  : one row per scene with metrics, coverage (cov_per),
                                   Otsu threshold (otsu_th) and anomaly scores
        contamination_candidates : subset of full_df, suspected atmospheric contamination
        imbalance_candidates     : subset of full_df, suspected extreme class imbalance
    """
    if not ctx.glacier_dirs:
        raise ValueError("ctx.glacier_dirs is empty - build_full_df_and_candidates() needs the "
                         "scene rasters and DEMs (check scenes_dir and dem_dir).")

    # --- Time series per glacier, merged into ONE table ---
    all_timeseries = []
    for glacier in ctx.glacier_dirs:
        with rasterio.open(ctx.dem_dir / f"{glacier.name}_dem_aligned.tif") as src:
            dem_aligned = src.read(1)

        df = compute_metrics_timeseries(glacier, dem_aligned)
        df["glacier"] = glacier.name

        # Coverage (cov_per) and Otsu threshold (otsu_th) from lut_geom.csv of the data
        # delivery, merged by DATE (the file names differ between masks and table)
        lut = pd.read_csv(glacier / "lut_geom.csv")
        df["date_str"] = df["filename"].str.extract(r"(\d{8})")
        lut["date_str"] = lut["cov_file"].str.extract(r"(\d{8})")
        df = df.merge(lut[["date_str", "cov_per", "otsu_th"]], on="date_str", how="left")

        all_timeseries.append(df)

    full_df = pd.concat(all_timeseries, ignore_index=True)
    full_df = full_df.sort_values(["glacier", "date"]).reset_index(drop=True)

    # --- Anomaly scores: jump of the AAR and relative change of the Otsu threshold ---
    full_df["aar_diff"] = full_df.groupby("glacier")["aar"].diff().abs()
    full_df["otsu_th_pct_change"] = full_df.groupby("glacier")["otsu_th"].pct_change().abs()

    # Standardise both signals so that they can be added despite different scales
    full_df["aar_diff_z"] = (full_df["aar_diff"] - full_df["aar_diff"].mean()) / full_df["aar_diff"].std()
    full_df["otsu_th_pct_change_z"] = (
        (full_df["otsu_th_pct_change"] - full_df["otsu_th_pct_change"].mean())
        / full_df["otsu_th_pct_change"].std()
    )

    # Combined score: only conspicuous if BOTH signals are unusual together
    full_df["combined_anomaly_score"] = full_df["aar_diff_z"] + full_df["otsu_th_pct_change_z"]
    full_df["combined_anomaly_score_z"] = (
        (full_df["combined_anomaly_score"] - full_df["combined_anomaly_score"].mean())
        / full_df["combined_anomaly_score"].std()
    )

    # --- Two outlier groups with opposite coverage criteria ---
    # Contamination: LESS valid area than usual (clouds/haze removed by the NDSI mask)
    contamination_candidates = full_df[
        (full_df["cov_per"] < 75) & (full_df["combined_anomaly_score_z"] > 2)
    ]
    # Class imbalance: (almost) complete valid area, but an unstable Otsu threshold
    imbalance_candidates = full_df[
        (full_df["cov_per"] > 100) & (full_df["otsu_th_pct_change_z"] > 2)
    ]

    return full_df, contamination_candidates, imbalance_candidates


def exclusion_list_v1(contamination_candidates, imbalance_candidates):
    """
    Exclusion list v1 = both outlier groups together (71 scenes in the thesis).

    Regardless of the cause, the Otsu threshold of these dates was unusually unstable,
    so their masks are questionable as training targets.

    Returns: set of (glacier, "YYYYMMDD") pairs
    """
    excluded = pd.concat([contamination_candidates, imbalance_candidates])[["glacier", "date"]]
    return set(zip(excluded["glacier"], excluded["date"].dt.strftime("%Y%m%d")))
