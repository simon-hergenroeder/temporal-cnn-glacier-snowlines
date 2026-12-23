"""
context.py

Project paths and shared settings, bundled in one object so that every notebook
starts with the same two lines:

    from src.context import load_project_context
    ctx = load_project_context(exclusion="v2")

Paths
-----
All paths default to folders inside the repository (see DEFAULT_PATHS). If your
data lives elsewhere, either
  - create a file ``local_paths.json`` in the repository root (it is git-ignored),
    e.g. ``{"scenes_dir": "D:/glacier_data/scenes", "results_dir": "D:/glacier_data/results"}``,
  - or pass the paths directly: ``load_project_context(scenes_dir="...")``
    (this is how the Kaggle training notebooks point to the mounted datasets).
Direct arguments take precedence over ``local_paths.json``.

Exclusion lists
---------------
Scenes whose Otsu mask is unreliable are excluded from training and are never used
as temporal context. Two lists exist (both written to ``results_dir`` by
notebooks/01_contamination_detector.ipynb):
    "v1" = 71 outliers of the Otsu time series (pre-analysis, z-score method)
    "v2" = v1 + 100 scenes flagged by the contamination detector, 171 scenes in total.
           All models and results of the thesis use v2.
"""

import json
from pathlib import Path
from types import SimpleNamespace

REPO_ROOT = Path(__file__).resolve().parents[1]

# Default folder layout, relative to the repository root
DEFAULT_PATHS = {
    "scenes_dir": "data/scenes",                      # NSIR rasters + Otsu masks, one folder per glacier
    "dem_dir": "data/dem",                            # Copernicus GLO-30, aligned to each glacier grid
    "manual_reference_dir": "data/manual_reference",  # manually mapped snow lines (Sommer et al. 2026)
    "natural_earth_dir": "data/natural_earth",        # basemap layers for Fig. 3.1 (downloaded on first use)
    "patches_dir": "data/patches",                    # training tiles (.npy), see scripts/make_patches.py
    "results_dir": "results",                         # all tables written by the notebooks
    "models_dir": "models",                           # trained weights, one sub-folder per model variant
}

# The 14 glaciers of the study (Bernese Alps), identified by the geometry IDs of the data set
ALL_GLACIERS = [
    "geom_15843", "geom_15961", "geom_16020", "geom_16098", "geom_16446",
    "geom_17114", "geom_17120", "geom_17125", "geom_3548", "geom_3549",
    "geom_5552", "geom_6637", "geom_7476", "geom_9955",
]

# Fixed inner validation glaciers of the leave-one-glacier-out cross-validation.
# One native 128-px and one up-scaled 64-px glacier, neither of them very large,
# so that no single glacier dominates the choice of the best epoch.
VALIDATION_GLACIERS = ["geom_16446", "geom_3549"]

EXCLUSION_FILES = {"v1": "excluded_scenes.json", "v2": "excluded_scenes_v2.json"}


def _glacier_dirs(scenes_dir):
    """
    Folder of each glacier that contains image_nsir/ and mask_otsu/.

    The original data delivery is nested twice (geom_X/geom_X/image_nsir/...);
    a flat layout (geom_X/image_nsir/...) works as well.
    """
    dirs = []
    for d in sorted(Path(scenes_dir).glob("geom_*")):
        if not d.is_dir():
            continue
        dirs.append(d / d.name if (d / d.name).is_dir() else d)
    return dirs


def _read_local_paths():
    """Optional path overrides from local_paths.json in the repository root."""
    f = REPO_ROOT / "local_paths.json"
    if not f.exists():
        return {}
    overrides = json.loads(f.read_text(encoding="utf-8-sig"))   # -sig: also accepts files with a byte order mark
    unknown = set(overrides) - set(DEFAULT_PATHS)
    if unknown:
        raise ValueError(f"Unknown keys in {f.name}: {sorted(unknown)}; allowed: {sorted(DEFAULT_PATHS)}")
    return overrides


def load_project_context(exclusion="v2", **paths):
    """
    Collect paths, glacier list and exclusion list in one namespace.

    Parameters
    ----------
    exclusion : "v1" or "v2" - which exclusion list to load (see module docstring)
    **paths   : optional overrides for any key of DEFAULT_PATHS

    Returns
    -------
    SimpleNamespace with
        scenes_dir, dem_dir, manual_reference_dir, natural_earth_dir,
        patches_dir, results_dir, models_dir      : Path objects
        glacier_dirs      : folders of the glaciers found in scenes_dir
                            (empty if the scenes are not available, e.g. on Kaggle)
        all_glacier_names : names of the 14 glaciers
        exclude_set       : set of (glacier, "YYYYMMDD") pairs of excluded scenes
        exclusion         : which list was loaded ("v1"/"v2")
    """
    unknown = set(paths) - set(DEFAULT_PATHS)
    if unknown:
        raise ValueError(f"Unknown path keys: {sorted(unknown)}; allowed: {sorted(DEFAULT_PATHS)}")

    # Defaults < local_paths.json < direct arguments
    merged = {k: REPO_ROOT / v for k, v in DEFAULT_PATHS.items()}
    merged.update({k: Path(v) for k, v in _read_local_paths().items()})
    merged.update({k: Path(v) for k, v in paths.items() if v is not None})

    glacier_dirs = _glacier_dirs(merged["scenes_dir"]) if merged["scenes_dir"].exists() else []
    if glacier_dirs:
        names = [g.name for g in glacier_dirs]
        if sorted(names) != sorted(ALL_GLACIERS):
            print(f"Note: scenes_dir contains {len(names)} glaciers, the thesis uses {len(ALL_GLACIERS)}.")

    # --- Exclusion list ---
    if exclusion not in EXCLUSION_FILES:
        raise ValueError(f"exclusion must be 'v1' or 'v2', not '{exclusion}'")
    exclude_set = set()
    exclude_path = merged["results_dir"] / EXCLUSION_FILES[exclusion]
    if exclude_path.exists():
        with open(exclude_path, "r") as f:
            exclude_set = {tuple(item) for item in json.load(f)}   # JSON has no tuples -> list of lists
    elif exclusion == "v2":
        # Never continue silently without v2: a missing upload would otherwise lead to
        # training on unfiltered data without anybody noticing
        raise FileNotFoundError(f"{exclude_path} is missing - run notebooks/01_contamination_detector.ipynb "
                                f"or copy the file from the results/ folder of the repository")
    # v1 and file missing: empty set (state before the pre-analysis has been run)

    return SimpleNamespace(
        **merged,
        glacier_dirs=glacier_dirs,
        all_glacier_names=[g.name for g in glacier_dirs] if glacier_dirs else list(ALL_GLACIERS),
        exclude_set=exclude_set,
        exclusion=exclusion,
    )
