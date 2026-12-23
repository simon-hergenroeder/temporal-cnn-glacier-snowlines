"""
firn.py

Snow area at the end of the previous ablation period ("previous-year snow area"),
the basis of the firn tests (thesis, chapter 3.7).

Firn lies where snow lay at the end of the previous ablation period. This area is
derived from the two clean scenes of August/September with the smallest Otsu AAR of
each glacier-year:
    safe zone   = snow in BOTH scenes (clouds or shadows rarely hit both alike)
    unsafe zone = snow in exactly ONE of the two scenes
If a glacier-year has only one clean scene, its snow area is the safe zone.

"Clean" here means: not on exclusion list v2 AND CNN and Otsu AAR agree within 0.05.

Column names of the tables keep the German names used in the result files
("jahr" = year, "markiert" = flagged).
"""

from pathlib import Path

import numpy as np
import pandas as pd
import rasterio

RULE_VERSION = "previous-year snow zone, rule v1.1 (frozen 21.10.2026)"


# --- Loading ---------------------------------------------------------------------------

def find_file(folder, date):
    """First .tif file in 'folder' with the date (YYYYMMDD) in its name."""
    key = pd.Timestamp(date).strftime("%Y%m%d")
    hits = sorted(Path(folder).glob(f"*{key}*.tif"))
    if not hits:
        raise FileNotFoundError(f"No file with {key} in {folder}")
    return hits[0]


def load_otsu(glacier_dir, date):
    """Otsu mask as float (1 = snow, 0 = ice, NaN = outside/no data)."""
    with rasterio.open(find_file(Path(glacier_dir) / "mask_otsu", date)) as ds:
        m = ds.read(1).astype(float)
    return np.where(m > 1, np.nan, m)


# --- Scene selection -------------------------------------------------------------------

def as_bool(column):
    """Convert the 'markiert' column to bool (it may be read as text 'True'/'False')."""
    if column.dtype == bool:
        return column
    return column.astype(str).str.lower().isin(["true", "1"])


def clean_scenes(app, max_aar_diff=0.05):
    """Scenes that are not flagged (exclusion list v2) AND whose CNN and Otsu AAR agree
    (|difference| < max_aar_diff)."""
    d = app.copy()
    d["date"] = pd.to_datetime(d["date"])
    d["jahr"] = d["date"].dt.year
    d = d[~as_bool(d["markiert"])]
    return d[(d["cnn_aar"] - d["otsu_aar"]).abs() < max_aar_diff].reset_index(drop=True)


def end_of_season_table(clean, months=(8, 9)):
    """Per glacier-year the two clean August/September scenes with the smallest Otsu AAR.
    Columns: glacier, jahr, date (smallest AAR), date2 (second smallest, NaT if none),
    otsu_aar, cnn_aar"""
    d = clean[clean["date"].dt.month.isin(months)].sort_values("otsu_aar")
    rows = []
    for (g, year), grp in d.groupby(["glacier", "jahr"]):     # within a group: ascending AAR
        rows.append({
            "glacier": g, "jahr": year,
            "date": grp["date"].iloc[0],
            "date2": grp["date"].iloc[1] if len(grp) > 1 else pd.NaT,
            "otsu_aar": grp["otsu_aar"].iloc[0], "cnn_aar": grp["cnn_aar"].iloc[0],
        })
    return pd.DataFrame(rows).sort_values(["glacier", "jahr"]).reset_index(drop=True)


# --- Previous-year snow zones ----------------------------------------------------------

class EndOfSeasonZones:
    """
    End-of-season scenes and snow zones of every glacier-year.

    Parameters
    ----------
    app          : table of all scenes with CNN and Otsu AAR (results/final/pipeline_alle_szenen.csv)
    glacier_dirs : glacier folders (ctx.glacier_dirs)
    max_aar_diff : threshold for "clean" scenes (agreement of CNN and Otsu)

    Attributes
    ----------
    clean         : clean scenes (see clean_scenes)
    end_of_season : end-of-season table (see end_of_season_table)
    """

    def __init__(self, app, glacier_dirs, max_aar_diff=0.05):
        self.clean = clean_scenes(app, max_aar_diff)
        self.end_of_season = end_of_season_table(self.clean)
        self.dirs = {d.name: d for d in glacier_dirs}
        self._cache = {}                                   # read every Otsu mask only once

    def otsu(self, glacier, date):
        """Otsu mask of a scene (cached)."""
        key = (glacier, pd.Timestamp(date).strftime("%Y%m%d"))
        if key not in self._cache:
            self._cache[key] = load_otsu(self.dirs[glacier], date)
        return self._cache[key]

    def clear_cache(self):
        """Free the cached masks (e.g. after each glacier)."""
        self._cache.clear()

    def zones_year(self, glacier, year):
        """Safe and unsafe snow area at the end of the ablation period of 'year'.
        Returns (safe, unsafe, number_of_scenes) or None if the year is missing."""
        row = self.end_of_season[(self.end_of_season["glacier"] == glacier)
                                 & (self.end_of_season["jahr"] == year)]
        if row.empty:
            return None
        z = row.iloc[0]
        s1 = self.otsu(glacier, z["date"]) == 1
        if pd.isna(z["date2"]):
            return s1, np.zeros_like(s1), 1
        s2 = self.otsu(glacier, z["date2"]) == 1
        if s2.shape != s1.shape:
            return s1, np.zeros_like(s1), 1
        return s1 & s2, s1 ^ s2, 2                          # snow in both | snow in exactly one
