"""
Cut all scenes of the 14 glaciers into training tiles (data/patches).

Every scene (NSIR image and Otsu mask) is cut into non-overlapping tiles of 128 x 128 pixels;
if a glacier yields too few tiles at that size, smaller tiles are used and up-scaled to 128 px
when loaded (see src/data_utils.extract_and_save_patches_adaptive). Tiles with more than 50 %
missing pixels are skipped. File names: <glacier>_<scene file name>_r<row>_c<col>_ps<size>_img.npy
and ..._mask.npy. The thesis used 11438 tile pairs.

    python scripts/make_patches.py
"""

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.context import load_project_context
from src.data_utils import process_all_glaciers


def main():
    ctx = load_project_context(exclusion="v1")       # tiles are cut for all scenes, excluded ones too
    if not ctx.glacier_dirs:
        sys.exit(f"No glacier folders in {ctx.scenes_dir} - the scene rasters are needed (see README.md).")
    counts = process_all_glaciers(ctx.glacier_dirs, output_dir=ctx.patches_dir,
                                  target_patch_size=128, max_nan_fraction=0.5)
    for name, n in counts.items():
        print(f"{name}: {n} tiles")
    print(f"total: {sum(counts.values())} (thesis: 11438)")


if __name__ == "__main__":
    main()
