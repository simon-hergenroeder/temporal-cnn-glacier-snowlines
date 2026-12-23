"""
augment.py

Synthetic contamination ("haze") for NSIR images - the basis of the denoising
training: during training the current scene is disturbed, while the target stays
the clean Otsu mask. The network thereby learns to fall back on the neighbouring
scenes when the current scene is disturbed.

Physical reasoning: NSIR = NIR^2 / SWIR. Snow has high values (strong SWIR
absorption); thin clouds and haze reflect NIR and SWIR similarly, which pulls
the value towards ~1. Observed in a real contaminated scene (geom_15843,
28.07.2020): median NSIR 1.18 instead of ~4.6 at the neighbouring dates.

All models of the thesis use the default settings (mode="patches", scale=1.0,
edge_sharpness_range=None). The other options (veil mode, physical scaling,
random edge sharpness) belong to the "calibrated haze" ablation, which did not
improve the results (thesis, chapter 3.4).
"""

import numpy as np
from scipy.ndimage import gaussian_filter


def smooth_random_field(shape, sigma=20, rng=None):
    """
    Smooth random field with values in [0, 1].

    White noise smoothed with a Gaussian filter -> large, softly blending patches
    instead of pixel noise. sigma sets the patch size in pixels.
    """
    rng = rng or np.random.default_rng()
    noise = rng.standard_normal(shape)
    field = gaussian_filter(noise, sigma=sigma)
    # Normalise to [0, 1] so that the field can be used directly as opacity
    field = (field - field.min()) / (field.max() - field.min() + 1e-8)
    return field


def apply_synthetic_haze(img, rng=None, coverage_range=(0.4, 0.95), opacity_range=(0.7, 1.0),
                         haze_value_range=(0.9, 1.5), haze_noise=0.6,
                         sigma_range=(5, 25), edge_sharpness=8.0,
                         mode="patches", scale=1.0,
                         veil_strength_range=(0.4, 0.9), veil_variation_range=(0.0, 0.3),
                         veil_sigma_range=(20, 60), edge_sharpness_range=None):
    """
    Overlay synthetic contamination on an NSIR image.

    All main properties are drawn at random from wide ranges on every call
    ("domain randomisation"). The aim is not to reproduce one real case exactly,
    but to show the network many different forms of contamination.

    Two modes:
      mode="patches" (default): patchy contamination
        - coverage_range       : fraction of the glacier area that is affected
        - opacity_range        : opacity of the patches (close to 1 = almost fully replaced)
        - sigma_range          : patch size in pixels (small = ragged, large = extensive)
        - edge_sharpness       : fixed edge sharpness of the patches (8 = rather soft)
        - edge_sharpness_range : optional (min, max) -> random edge sharpness per call,
                                 from soft (e.g. 4) to sharp (e.g. 40, like cloud edges
                                 or shadows). None = fixed value edge_sharpness
      mode="veil": a veil over the WHOLE image whose strength varies only weakly
        and on large scales
        - veil_strength_range  : mean opacity of the veil
        - veil_variation_range : spatial variation of the opacity around the mean
        - veil_sigma_range     : spatial scale of this variation in pixels

    Both modes:
      - haze_value_range : target value towards which the haze pulls the NSIR
      - haze_noise       : local spread around the target (broader histogram peak)
      - scale            : multiplies all spatial sizes (sigma_range, veil_sigma_range,
                           texture); for up-scaled tiles = up-scaling factor, so that the
                           contamination keeps its physical size

    NaN pixels (outside the glacier) stay NaN.

    Returns: disturbed image as float32 with the shape of img
    """
    rng = rng or np.random.default_rng()
    valid = ~np.isnan(img)

    if mode == "patches":
        # Random patch size -> sometimes extensive, sometimes small-scale patterns
        sigma = rng.uniform(*sigma_range) * scale
        field = smooth_random_field(img.shape, sigma=sigma, rng=rng)

        # Threshold on valid pixels only, so that 'coverage' refers to the glacier
        # area and not to the NaN margin of the bounding box
        coverage = rng.uniform(*coverage_range)
        thresh = np.quantile(field[valid], 1.0 - coverage)

        # Edge sharpness: fixed (default) or random from edge_sharpness_range.
        # The extra random draw happens ONLY if a range is given -> with the default
        # settings the order of all random draws is unchanged
        sharp = rng.uniform(*edge_sharpness_range) if edge_sharpness_range is not None else edge_sharpness

        # Soft (small value) to sharp (large value) threshold: ~1 inside the patches, ~0 outside
        patch_mask = 1.0 / (1.0 + np.exp(-sharp * (field - thresh) / (field.std() + 1e-8)))

        # Opacity: how strongly the patches replace the original
        opacity = rng.uniform(*opacity_range)
        alpha = opacity * patch_mask

    elif mode == "veil":
        # Large, smooth field -> the veil strength varies only slowly across the image
        field = smooth_random_field(img.shape, sigma=rng.uniform(*veil_sigma_range) * scale, rng=rng)
        strength = rng.uniform(*veil_strength_range)      # mean opacity
        variation = rng.uniform(*veil_variation_range)    # variation around the mean
        # field is in [0, 1] -> (2*field - 1) in [-1, 1] -> opacity strength +/- variation
        alpha = np.clip(strength + variation * (2.0 * field - 1.0), 0.0, 1.0)

    else:
        raise ValueError(f"mode must be 'patches' or 'veil', not '{mode}'")

    # Haze values: random target plus fine-grained spread, so that the new
    # histogram peak is broad rather than spiky
    haze_value = rng.uniform(*haze_value_range)
    texture = smooth_random_field(img.shape, sigma=2 * scale, rng=rng) * 2.0 - 1.0  # values -1..1
    haze_layer = np.clip(haze_value + haze_noise * texture, 0.1, None)

    # Blend: alpha = 0 -> original, alpha = 1 -> fully haze
    hazy = (1.0 - alpha) * img + alpha * haze_layer
    return hazy.astype(np.float32)
