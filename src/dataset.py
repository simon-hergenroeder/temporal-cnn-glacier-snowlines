"""
dataset.py

PyTorch dataset of the training tiles (.npy files written by src.data_utils) with
temporal context: besides the current scene, the network receives the tiles of
neighbouring dates at the SAME position. This works because all scenes of a glacier
share one fixed raster, so a tile position always shows the same place.

One class covers all model variants of the thesis via its parameters:
    CNN-0  : n_prev=0, n_next=0, haze_prob=0.0                    ( 1 channel)
    CNN-V  : n_prev=1, haze_prob=0.15                              ( 3 channels)
    CNN-3V : n_prev=3, haze_prob=0.15                              ( 7 channels)
    CNN-VN : n_prev=1, n_next=1, include_gaps=True, haze_prob=0.15 ( 7 channels)
    three-class model (ice / bright snow / dark snow): as CNN-VN with
             mask_suffix="_maskhd.npy" and mask_dir=<folder of these labels>
"""

import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from src.augment import apply_synthetic_haze

# Value that replaces NaN pixels in the mask. Must match the ignore_index of the
# loss function (nn.CrossEntropyLoss(ignore_index=-1)).
IGNORE_INDEX = -1

# Tile file names: {glacier}_{source file stem}_r{row}_c{col}_ps{tile size}_img.npy
_TILE_PATTERN = re.compile(r"^(geom_\d+)_.*?(\d{8}).*?_r(\d+)_c(\d+)_ps(\d+)_img\.npy$")


class TemporalPatchDataset(Dataset):
    """
    Denoising training with raw neighbouring tiles.

    Channels (in this order):
        channel 0            : current scene (during training possibly with synthetic haze)
        per predecessor slot : predecessor tile + availability flag (1 = present, 0 = missing)
        per successor slot   : successor tile + availability flag        (only if n_next > 0)
        per predecessor slot : time gap in days / max_gap_days           (only if include_gaps)
        per successor slot   : time gap in days / max_gap_days           (only if include_gaps)

    Design choices:
      - Raw neighbours instead of difference images: a difference channel carries the
        contamination of the current scene along; a raw neighbour is an undisturbed source.
      - Haze instead of empty channels: the network learns to recognise realistic
        disturbances, not only the special case "channel completely empty".
      - Availability flag: distinguishes "no neighbour" from "neighbour is dark" - both
        would otherwise be a channel full of zeros.
      - Successor: only the date AFTER the scene separates temporary contamination from
        lasting melt.
      - Time gaps: tell the network how much change between the dates is plausible.
    The target is always the CLEAN mask of the current scene.

    Excluded scenes are removed before the position histories are built, so they never
    appear as predecessor or successor either.
    """

    def __init__(self, patch_dir, glacier_names, target_size=128, exclude_scenes=None,
                 max_gap_days=72, n_prev=1, haze_prob=0.0,
                 haze_kwargs=None, veil_prob=0.0, haze_physical_scale=False,
                 n_next=0, include_gaps=False,
                 mask_suffix="_mask.npy", mask_dir=None):
        """
        Parameters
        ----------
        patch_dir           : folder with all *_img.npy / *_mask.npy tiles
        glacier_names       : glaciers belonging to this split
        target_size         : common tile size; smaller tiles are up-scaled on loading
        exclude_scenes      : set of (glacier, "YYYYMMDD") pairs that are left out entirely
        max_gap_days        : maximum gap between the current scene and a neighbour
        n_prev, n_next      : number of predecessor / successor slots
        haze_prob           : fraction of training samples with synthetic haze
        haze_kwargs         : dict passed on to apply_synthetic_haze()
        veil_prob           : fraction of the hazed samples that get a veil instead of patches
        haze_physical_scale : True -> scale the haze sizes by the up-scaling factor
        include_gaps        : True -> additional constant channels with the time gaps
        mask_suffix         : file ending of the label file ("_mask.npy" = binary Otsu mask,
                              "_maskhd.npy" = ice / bright snow / dark snow)
        mask_dir            : folder of the label files (None = next to the images)
        """
        self.patch_dir = Path(patch_dir)
        self.target_size = target_size
        self.max_gap_days = max_gap_days
        self.n_prev = n_prev
        self.haze_prob = haze_prob
        self.haze_kwargs = dict(haze_kwargs or {})
        self.veil_prob = veil_prob
        self.haze_physical_scale = haze_physical_scale
        self.n_next = n_next
        self.include_gaps = include_gaps
        self.mask_suffix = mask_suffix
        self.mask_dir = Path(mask_dir) if mask_dir is not None else None
        # Haze is applied during training only - set to False for validation/test
        self.training = True
        exclude_scenes = exclude_scenes or set()

        # Build the history of every tile position; excluded scenes are removed BEFORE,
        # so they never show up as predecessor or successor
        position_groups = defaultdict(list)
        missing = []
        for f in sorted(self.patch_dir.glob("*_img.npy")):
            if not any(f.name.startswith(name + "_") for name in glacier_names):
                continue
            match = _TILE_PATTERN.search(f.name)
            if not match:
                continue
            glacier, date_str, row, col, ps = match.groups()
            if (glacier, date_str) in exclude_scenes:
                continue
            mask_folder = self.mask_dir if self.mask_dir is not None else f.parent
            mask_path = mask_folder / f.name.replace("_img.npy", self.mask_suffix)
            if self.mask_dir is not None and not mask_path.exists():
                missing.append(mask_path.name)          # collect instead of skipping silently
                continue
            position_groups[(glacier, row, col, ps)].append((date_str, f, mask_path))

        if missing:
            raise FileNotFoundError(f"{len(missing)} label files are missing in {self.mask_dir}, "
                                    f"e.g. {missing[:3]}")

        for key in position_groups:
            position_groups[key].sort(key=lambda x: x[0])

        self.position_groups = position_groups
        self.samples = [(key, i) for key, entries in position_groups.items()
                        for i in range(len(entries))]
        if len(self.samples) == 0:
            raise ValueError(f"No tiles found for {glacier_names} in {patch_dir}.")

    @property
    def num_channels(self):
        # current scene + per slot (image + flag) + optionally one gap channel per slot
        n_slots = self.n_prev + self.n_next
        return 1 + 2 * n_slots + (n_slots if self.include_gaps else 0)

    def __len__(self):
        return len(self.samples)

    def _load_and_resize(self, img_path, mask_path):
        """NaN is kept here (replaced afterwards). The mask is resized with 'nearest',
        so that no intermediate values appear (works for 2 and 3 classes alike)."""
        img = np.load(img_path)
        mask = np.load(mask_path)
        img_t = torch.from_numpy(img).unsqueeze(0).unsqueeze(0)
        mask_t = torch.from_numpy(mask).unsqueeze(0).unsqueeze(0)
        if img.shape[0] != self.target_size:
            img_t = F.interpolate(img_t, size=(self.target_size, self.target_size),
                                  mode="bilinear", align_corners=False)
            mask_t = F.interpolate(mask_t, size=(self.target_size, self.target_size),
                                   mode="nearest")
        return img_t.squeeze(0).squeeze(0), mask_t.squeeze()

    def _collect_neighbors(self, entries, i, current_date, direction, n_slots):
        """
        Collect up to n_slots neighbouring dates in one direction (-1 = past, +1 = future),
        closest first, all at most max_gap_days away from the CURRENT date.
        Returns a list of (image path, gap in days).
        """
        found = []
        j = i + direction
        while 0 <= j < len(entries) and len(found) < n_slots:
            other_date_str, other_img_path, _ = entries[j]
            gap = abs((pd.to_datetime(other_date_str, format="%Y%m%d") - current_date).days)
            if gap > self.max_gap_days:
                break   # sorted list -> all further entries are even farther away
            found.append((other_img_path, gap))
            j += direction
        return found

    def __getitem__(self, idx):
        key, i = self.samples[idx]
        _, _, _, ps = key   # tile size at cutting time (128/64/32)
        entries = self.position_groups[key]
        date_str, img_path, mask_path = entries[i]
        current_date = pd.to_datetime(date_str, format="%Y%m%d")

        img_current, mask_current = self._load_and_resize(img_path, mask_path)

        # --- Haze augmentation: training only, current scene only ---
        # Note: apply_synthetic_haze draws from an unseeded generator, so the haze is not
        # bit-for-bit reproducible between training runs.
        if self.training and self.haze_prob > 0 and torch.rand(1).item() < self.haze_prob:
            arr = img_current.numpy()
            if np.isfinite(arr).sum() > 10:  # skip tiles without glacier area
                kwargs = dict(self.haze_kwargs)
                if self.haze_physical_scale:
                    kwargs["scale"] = self.target_size / int(ps)
                if self.veil_prob > 0 and torch.rand(1).item() < self.veil_prob:
                    kwargs["mode"] = "veil"
                img_current = torch.from_numpy(apply_synthetic_haze(arr, **kwargs))

        img_current = torch.nan_to_num(img_current, nan=0.0)
        channels = [img_current]

        # --- Collect predecessors and (optionally) successors ---
        prev_items = self._collect_neighbors(entries, i, current_date, -1, self.n_prev)
        next_items = (self._collect_neighbors(entries, i, current_date, +1, self.n_next)
                      if self.n_next > 0 else [])

        # --- Fill the slots: date present -> image + flag 1, otherwise zeros + flag 0 ---
        for items, n_slots in [(prev_items, self.n_prev), (next_items, self.n_next)]:
            for slot in range(n_slots):
                if slot < len(items):
                    img_other, _ = self._load_and_resize(items[slot][0], mask_path)
                    channels.append(torch.nan_to_num(img_other, nan=0.0))
                    channels.append(torch.ones_like(img_current))
                else:
                    channels.append(torch.zeros_like(img_current))
                    channels.append(torch.zeros_like(img_current))

        # --- Optional gap channels: constant value gap / max_gap_days (0 = empty slot) ---
        if self.include_gaps:
            for items, n_slots in [(prev_items, self.n_prev), (next_items, self.n_next)]:
                for slot in range(n_slots):
                    value = items[slot][1] / self.max_gap_days if slot < len(items) else 0.0
                    channels.append(torch.full_like(img_current, value))

        img_stacked = torch.stack(channels, dim=0)
        mask_current = torch.nan_to_num(mask_current, nan=float(IGNORE_INDEX)).long()
        return img_stacked, mask_current
