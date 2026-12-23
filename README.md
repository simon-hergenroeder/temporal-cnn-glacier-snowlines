# Temporal-context CNN segmentation of Alpine glacier surfaces in Sentinel-2 time series

Code and result tables of the Bachelor's thesis *Zeitkontextbasierte Segmentierung alpiner
Gletscheroberflächen in Sentinel-2-Zeitreihen mittels CNN* (Friedrich-Alexander-Universität
Erlangen-Nürnberg, Institute of Geography).

The data set of the thesis separates snow and ice scene by scene with an Otsu threshold on the NSIR
(NIR² / SWIR). This fails when haze or thin cloud darkens a scene. The thesis trains U-Nets that see the
scene **and its clean neighbouring acquisitions**, and evaluates them with leave-one-glacier-out (LOGO)
cross-validation on 14 glaciers in the Bernese Alps (2305 Sentinel-2 scenes, May to September, 2015-2026).

| method | internal name | input | error on contaminated scenes (n = 54) | error against Landsat (n = 14) | agreement with Otsu on clean scenes (IoU) |
|---|---|---|---|---|---|
| Otsu | `otsu` | threshold per scene | 0.248 | 0.228 | reference |
| CNN-0 | `base_v2` | current scene | 0.251 | 0.230 | 0.920 |
| CNN-V | `v4a_v2` | + 1 predecessor, synthetic haze in training | 0.170 | 0.126 | 0.908 |
| CNN-3V | `v4b` | + up to 3 predecessors | 0.147 | 0.100 | 0.910 |
| **CNN-VN** | `v4c` | + 1 predecessor, 1 successor, time gaps | **0.102** | **0.081** | 0.914 |

Error = mean absolute error of the AAR, here the snow-covered fraction of the glacier area. CNN-VN is the
main model; CNN-3V replaces it when no successor exists within 72 days. The repository also covers the snow
line altitude (SLA), its end-of-season values and the question whether dark snow indicates firn.

## Check the numbers

The result tables are part of the repository, so the key numbers of the thesis can be recomputed in a few
seconds, without satellite data or a GPU:

```
pip install numpy pandas
python scripts/key_results.py
```

## Contents

```
src/            library code: data set, model, inference, pipeline, metrics, figure style
notebooks/      the analysis, numbered in the order in which it was run
training/       training notebooks and the logs of all training runs
scripts/        check of the key numbers, DEM download, training tiles
results/        result tables of the thesis (described in results/README.md)
```

| step | thesis chapter | content |
|---|---|---|
| `scripts/prepare_dem.py` | 3.1 | elevation model per glacier (Copernicus GLO-30 via OpenTopography) |
| `scripts/make_patches.py` | 3.4 | training tiles |
| `notebooks/01_contamination_detector` | 3.3 | contamination detector, exclusion lists, test set |
| `notebooks/02_seasonal_minima` | 3.5 | real seasonal low points against missed contamination |
| `notebooks/03_landsat_reference` | 3.5 | Landsat scenes for an independent reference |
| `training/train_logo` | 3.4 | training of one model variant with LOGO cross-validation (GPU) |
| `notebooks/04_model_evaluation` | 3.5, 4.1 | evaluation and model selection |
| `notebooks/05_application` | 3.6, 4.2, 4.3 | all 2305 scenes, SLA, end-of-season values, manual snow lines |
| `notebooks/06_dark_snow_spectral` | 3.7, 4.4 | spectral and temporal firn tests |
| `notebooks/07_bright_dark_snow` | 3.7, 4.4 | bright and dark snow, three-class CNN, spatial test, persistence |
| `notebooks/08_figures_tables` | 3 to 5 | figures and tables of chapters 3 to 5 |
| `notebooks/09_figures_chapters_1_2` | 1, 2 | figures of chapters 1 and 2 |
| `training/train_final` | 3.4 | CNN-VN and CNN-3V trained on all 14 glaciers, for use on other glaciers |

Code, comments and printed output are in English. Text inside the figures and the column names of the result
tables are German, as in the thesis.

## Data that are not included

The rasters, training tiles and model weights are too large for GitHub (about 98 MB per model, 14 models
per variant). They are needed to run the notebooks and the training, and are available on request - please
open an issue. The code expects them here:

```
data/scenes/<glacier>/               image_nsir/*.tif, mask_otsu/*.tif, lut_geom.csv
data/dem/<glacier>_dem_aligned.tif   written by scripts/prepare_dem.py
data/patches/                        written by scripts/make_patches.py (11438 tiles)
data/patches_hd/                     three-class labels, written by notebook 07
data/manual_reference/               manually mapped snow lines
models/temporal_<variant>_logo/      14 models per variant
models/final/                        models trained on all 14 glaciers
results/final/masks/                 CNN masks of all scenes, written by notebook 05
```

Other folders can be set in a file `local_paths.json` (see `local_paths.json.example`). The NSIR rasters, the
Otsu masks and the manual snow lines come from the workflow of Sommer et al. (2026).

## Installation

```
python -m venv .venv
.venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
jupyter lab
```

- `segmentation_models_pytorch` downloads the ImageNet weights of the encoder on first use.
- Notebooks 03, 04 and 06 and some figures load Landsat or Sentinel-2 data from the Microsoft Planetary
  Computer (no account needed).
- `scripts/prepare_dem.py` needs a free OpenTopography API key, either in the environment variable
  `OPENTOPO_KEY` or in a text file `opentopo_key.txt` in the main folder. The file is listed in `.gitignore`;
  a key never belongs into the code.
- The notebooks write into `results/`. To keep the published tables unchanged, set `results_dir` in
  `local_paths.json` to a copy of that folder.

Two things cannot be repeated exactly: the synthetic haze is drawn at random, so a new training gives
slightly different weights, and the visual judgements in notebooks 01 to 03 are stored as fixed tables. The
rules of the evaluation were fixed before the respective results were known; the notebooks state them where
they apply.

## Licence and data sources

The code and the result tables are published under the MIT licence (see `LICENSE`). Data of third parties
keep their own terms:

- Sommer, C., Groos, A. R., Fürst, J. J. and Braun, M. (2026): Transient snow line altitudes of glaciers in the
  European Alps from multi-mission remote sensing data (2000-2025). Earth System Science Data Discussions
  [preprint]. https://doi.org/10.5194/essd-2026-35
- Contains modified Copernicus Sentinel data 2015-2026.
- Landsat 8/9 data courtesy of the U.S. Geological Survey.
- Elevation data: produced using Copernicus WorldDEM-30 © DLR e.V. 2010-2014 and © Airbus Defence and Space
  GmbH 2014-2018 provided under COPERNICUS by the European Union and ESA; all rights reserved. The
  organisations in charge of the Copernicus programme by law or by delegation do not incur any liability for
  any use of the Copernicus WorldDEM-30.
- Made with Natural Earth (public domain).

If you use the code or the tables, please cite the thesis (see `CITATION.cff`).
