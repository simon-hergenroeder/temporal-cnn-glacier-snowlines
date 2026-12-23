"""
inference.py

Applying trained models to whole glacier scenes.

Inference uses overlapping tiles with weighted averaging (no tile-edge artefacts) and
matches the training scale: glaciers whose tiles were up-scaled during training
(64-px or 32-px tiles) are up-scaled by the same factor before prediction.

The channel layout is identical to training (src.dataset.TemporalPatchDataset):
    current scene,
    per predecessor slot : image + flag (1 = present, 0 = missing),
    per successor slot   : image + flag                (only n_next > 0),
    per slot             : gap / max_gap_days          (only include_gaps).
"""

import re
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import torch
import torch.nn.functional as F

from src.model import build_model


# =============================================================================
# Neighbouring scenes
# =============================================================================

def _date_from_name(f):
    """Date from a file name like ..._20160803.tif."""
    return pd.to_datetime(re.search(r"(\d{8})", f.name).group(1), format="%Y%m%d")


def get_previous_images(img_files, current_idx, n_prev=1, max_gap_days=72, return_gaps=False):
    """
    Up to n_prev predecessor images (closest first) at most max_gap_days before the
    current date - the same rule as in training.

    img_files must be sorted by date and should contain only scenes that may serve as
    context (i.e. without excluded scenes, except the current one).

    return_gaps=True -> additionally the gaps in days; then returns (images, gaps).
    """
    current_date = _date_from_name(img_files[current_idx])
    prev_arrays, gaps = [], []
    for j in range(current_idx - 1, -1, -1):
        gap = (current_date - _date_from_name(img_files[j])).days
        if gap > max_gap_days:
            break
        with rasterio.open(img_files[j]) as ds:
            prev_arrays.append(ds.read(1))
        gaps.append(gap)
        if len(prev_arrays) == n_prev:
            break
    return (prev_arrays, gaps) if return_gaps else prev_arrays


def get_next_images(img_files, current_idx, n_next=1, max_gap_days=72, return_gaps=False):
    """Counterpart of get_previous_images for successors (closest first)."""
    current_date = _date_from_name(img_files[current_idx])
    next_arrays, gaps = [], []
    for j in range(current_idx + 1, len(img_files)):
        gap = (_date_from_name(img_files[j]) - current_date).days
        if gap > max_gap_days:
            break
        with rasterio.open(img_files[j]) as ds:
            next_arrays.append(ds.read(1))
        gaps.append(gap)
        if len(next_arrays) == n_next:
            break
    return (next_arrays, gaps) if return_gaps else next_arrays


# =============================================================================
# Loading models
# =============================================================================

def load_logo_model(glacier_name, model_dir, n_prev=1, n_next=0, include_gaps=False,
                    file_prefix="temporal_v4c_holdout_", encoder_name="resnet34", num_classes=2):
    """
    Load the leave-one-glacier-out model for which 'glacier_name' was the held-out
    glacier, i.e. a true out-of-sample model for exactly this glacier.

    Parameters
    ----------
    glacier_name : held-out glacier (e.g. "geom_6637")
    model_dir    : folder with the 14 held-out models of one variant
    n_prev       : number of predecessor slots, MUST match training (CNN-V: 1, CNN-3V: 3)
    n_next       : number of successor slots (CNN-VN: 1, otherwise 0)
    include_gaps : whether the model was trained with gap channels (CNN-VN)
    file_prefix  : file name prefix, e.g. "temporal_v4c_holdout_"
    encoder_name : must match training
    num_classes  : 2 (ice/snow) or 3 (ice/bright snow/dark snow)

    Returns: model in evaluation mode
    """
    n_slots = n_prev + n_next
    in_channels = 1 + 2 * n_slots + (n_slots if include_gaps else 0)
    model = build_model(in_channels=in_channels, num_classes=num_classes, encoder_name=encoder_name)
    model_path = Path(model_dir) / f"{file_prefix}{glacier_name}.pt"
    model.load_state_dict(torch.load(model_path, map_location="cpu"))
    model.eval()
    return model


# =============================================================================
# Overlapping inference (sliding window with weighted averaging)
# =============================================================================

def training_patch_size(height, width, target_patch_size=128, min_patch_size=32):
    """
    Tile size this glacier was cut into during training (128, 64 or 32): the same rule as
    src.data_utils.extract_and_save_patches_adaptive - halve until at least 2 x 2 tiles fit.
    The up-scaling factor of training follows from it.
    """
    ps = target_patch_size
    while ps > min_patch_size:
        if height // ps >= 2 and width // ps >= 2:
            break
        ps //= 2
    return ps


def _blend_weights(patch_size):
    """
    2-D weight window of a tile: ~1 in the centre, small towards the edges.
    Tile edges have the least context and the least reliable predictions, so they
    count less when overlapping tiles are averaged. Lower bound 1e-3, so that no pixel
    gets the weight exactly 0.
    """
    ramp = np.hanning(patch_size + 2)[1:-1]   # Hann window without the exact zeros at the ends
    return np.maximum(np.outer(ramp, ramp), 1e-3).astype(np.float32)


def predict_proba_sliding(model, stack, patch_size=128, stride=64, pad_values=None,
                          device="cpu", batch_size=16):
    """
    Core of the overlapping inference: slide tiles with step 'stride' (< patch_size)
    over the image, compute softmax probabilities per tile and average them with
    weights. Every pixel is predicted from several tiles with different context.

    Parameters
    ----------
    stack      : (C, H, W) float32, NaN already replaced
    pad_values : fill value per channel for the margin (None = 0 everywhere). Matters for
                 flag and gap channels, which were constant over the whole tile in training
    batch_size : number of tiles passed through the model at once

    Returns: probabilities (num_classes, H, W)
    """
    C, H, W = stack.shape
    half = patch_size // 2

    # Margin of half a tile all around -> edge pixels also lie close to the centre of at
    # least one tile. Bottom/right get extra padding so that the tile grid fits exactly.
    extra_h = (stride - (H + 2 * half - patch_size) % stride) % stride
    extra_w = (stride - (W + 2 * half - patch_size) % stride) % stride
    pad_values = pad_values if pad_values is not None else [0.0] * C
    padded = np.stack([
        np.pad(stack[c], ((half, half + extra_h), (half, half + extra_w)),
               mode="constant", constant_values=pad_values[c])
        for c in range(C)
    ])
    Hp, Wp = padded.shape[1:]

    weights = _blend_weights(patch_size)
    weight_sum = np.zeros((Hp, Wp), dtype=np.float32)
    prob_sum = None
    positions = [(r, c) for r in range(0, Hp - patch_size + 1, stride)
                 for c in range(0, Wp - patch_size + 1, stride)]

    model.eval()
    with torch.no_grad():
        for i in range(0, len(positions), batch_size):
            batch_pos = positions[i:i + batch_size]
            batch = np.stack([padded[:, r:r + patch_size, c:c + patch_size] for r, c in batch_pos])
            logits = model(torch.from_numpy(batch).float().to(device))
            probs = torch.softmax(logits, dim=1).cpu().numpy()   # (B, num_classes, ps, ps)

            if prob_sum is None:
                prob_sum = np.zeros((probs.shape[1], Hp, Wp), dtype=np.float32)
            for (r, c), p in zip(batch_pos, probs):
                prob_sum[:, r:r + patch_size, c:c + patch_size] += p * weights
                weight_sum[r:r + patch_size, c:c + patch_size] += weights

    probs = prob_sum / weight_sum                   # weighted mean per pixel
    return probs[:, half:half + H, half:half + W]   # cut the margin off again


def predict_full_image_overlap(model, stack, patch_size=128, stride=64, pad_values=None,
                               match_training_scale=False, device="cpu"):
    """
    Overlapping prediction of a whole scene, optionally at the training scale.

    match_training_scale=True (used for all results): glaciers that were cut into 64-px
    (or 32-px) tiles and up-scaled to 128 px in training are enlarged by the same factor
    here, so that the network sees them at the familiar scale. The probabilities are
    scaled back to the original size afterwards.

    Returns: class prediction (H, W) as int64
    """
    C, H, W = stack.shape
    factor = patch_size // training_patch_size(H, W, target_patch_size=patch_size) \
        if match_training_scale else 1

    stack_in = stack
    if factor > 1:
        # bilinear, as for the up-scaling in training (src.dataset)
        stack_in = F.interpolate(torch.from_numpy(stack).unsqueeze(0), scale_factor=factor,
                                 mode="bilinear", align_corners=False).squeeze(0).numpy()

    probs = predict_proba_sliding(model, stack_in, patch_size=patch_size, stride=stride,
                                  pad_values=pad_values, device=device)

    if factor > 1:
        # Scale the probabilities (not the classes!) back, then decide
        probs = F.interpolate(torch.from_numpy(probs).unsqueeze(0), size=(H, W),
                              mode="bilinear", align_corners=False).squeeze(0).numpy()

    return probs.argmax(axis=0).astype(np.int64)


def predict_full_image_temporal(model, img_current_array, prev_arrays, n_prev=1,
                                patch_size=128, stride=64,
                                match_training_scale=False, device="cpu",
                                next_arrays=None, n_next=0, include_gaps=False,
                                prev_gaps=None, next_gaps=None, max_gap_days=72):
    """
    Overlapping prediction for all model variants, channel layout as in training.

    For CNN-VN: next_arrays/next_gaps from get_next_images(..., return_gaps=True),
    prev_gaps from get_previous_images(..., return_gaps=True). Missing neighbours are
    simply left out of the lists; their slots are filled with zeros and flag 0.

    Returns: class prediction (H, W) as int64
    """
    next_arrays = next_arrays or []
    curr = np.nan_to_num(img_current_array, nan=0.0).astype(np.float32)
    channels, pad_values = [curr], [0.0]

    # Image and flag channels for predecessors, then successors
    for arrays, n_slots in [(prev_arrays, n_prev), (next_arrays, n_next)]:
        for slot in range(n_slots):
            if slot < len(arrays):
                channels += [np.nan_to_num(arrays[slot], nan=0.0).astype(np.float32),
                             np.ones_like(curr)]
                pad_values += [0.0, 1.0]   # flag stays 1 in the margin as well - as in training
            else:
                channels += [np.zeros_like(curr), np.zeros_like(curr)]
                pad_values += [0.0, 0.0]

    # Optional gap channels (constant over the whole image, margin included)
    if include_gaps:
        for gaps, arrays, n_slots in [(prev_gaps, prev_arrays, n_prev),
                                      (next_gaps, next_arrays, n_next)]:
            for slot in range(n_slots):
                value = gaps[slot] / max_gap_days if slot < len(arrays) else 0.0
                channels.append(np.full_like(curr, value))
                pad_values.append(value)

    return predict_full_image_overlap(model, np.stack(channels), patch_size=patch_size,
                                      stride=stride, pad_values=pad_values,
                                      match_training_scale=match_training_scale, device=device)
