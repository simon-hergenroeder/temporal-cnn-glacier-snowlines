# Result tables

All tables of the thesis, written by the notebooks in `notebooks/`. File names, column names and values are
German, as in the thesis; the tables below translate them. Glaciers have the IDs of the data set (`geom_*`),
dates are acquisition dates of Sentinel-2. AAR is the snow-covered fraction of the valid glacier area,
SLA the snow line altitude in metres. The CNN masks themselves and the figures are not included.

## Files

| file | rows | content | notebook |
|---|---|---|---|
| `gletscher_uebersicht.csv` | 14 | the glaciers (table 3.1) | 08 |
| `excluded_scenes.json` | 71 | exclusion list v1: outliers of the Otsu time series | 01 |
| `excluded_scenes_v2.json` | 171 | exclusion list v2 = v1 + scenes found by the contamination detector; used for all models | 01 |
| `contamination_detector_features.csv` | 2277 | detector values of every scene with a predecessor and a successor | 01 |
| `contamination_testset_candidates.csv`, `contamination_testset_v2.csv` | 67 | candidates of the test set, without and with the visual judgement; 54 of them have a reference and form the test set | 01 |
| `seasonal_minima_testset.csv` | 53 | candidates of real seasonal low points with judgement, 17 of them real | 02 |
| `detector_missed_contamination.csv` | 15 | contamination the detector missed | 02 |
| `landsat_feasibility_sichtpruefung.csv` | 25 | Landsat acquisitions within two days of a test scene, with judgement | 03 |
| `landsat_reference_scenes.csv`, `landsat_reference_results.csv` | 14 | clear Landsat acquisitions and the evaluation against them | 03, 04 |
| `logo_eval/<variant>_testset.csv` | 54 | AAR and IoU of a model variant on the test set | 04 |
| `logo_eval/<variant>_clean.csv` | 84 | the same on clean scenes | 04 |
| `logo_eval/<variant>_minima.csv` | 17 | the same on real seasonal low points | 04 |
| `final/pipeline_alle_szenen.csv` | 2305 | all scenes: model used, AAR, SLA and patch metrics of the CNN and the Otsu mask | 05 |
| `final/jahreswerte_eos_preprint.csv` | 165 | end-of-season values per glacier and year | 05 |
| `final/lauf_info.json` | | settings of the final run | 05 |
| `application_sichtpruefung_abweichungen.csv` | 12 | visual check of the largest deviations | 05 |
| `dunkler_schnee_saisonende.csv` | 161 | second Otsu split inside the snow class at the end of the season | 06 |
| `firn_zeitverhalten.csv` | 145 | temporal firn test | 06 |
| `firn_test1_vis_albedo.csv`, `firn_test1b_kombination.csv` | 153 | spectral firn tests: visible albedo, combination with the NSIR | 06 |
| `hell_dunkel/hd_schwelle.json`, `hd_schwellen_je_szene.csv` | 165 | NSIR threshold T between bright and dark snow | 07 |
| `hell_dunkel/weg2_testsatz.csv`, `weg2_saubere_szenen.csv` | 54, 84 | three-class CNN on the test set and on clean scenes | 07 |
| `hell_dunkel/weg2_referenzrauschen.csv` | 1578 | accuracy of the interpolated reference on clean scenes | 07 |
| `hell_dunkel/weg2_jahresgang_firnkandidaten.csv` | 2134 | dark snow of every clean scene and its position | 07 |
| `hell_dunkel/weg2_anreicherung_pixel.csv`, `weg2_anreicherung_hoehe.csv` | 2062, 954 | dark snow inside and outside the snow area of the previous year, all pixels and at equal elevation | 07 |
| `hell_dunkel/persistenz_je_gletscher.csv` | 14 | how often the area was snow-covered at the end of the season | 07 |

Model variants: `base_v2` = CNN-0, `v4a_v2` = CNN-V, `v4b` = CNN-3V, `v4c` = CNN-VN. The variants ending in
`_prime` (haze calibrated on real cases) and `_p30` (haze in 30 % instead of 15 % of the tiles) are
ablations without improvement (thesis, chapter 3.4).

## Columns and values

| name | meaning |
|---|---|
| `cnn_*`, `otsu_*` | value from the CNN mask / from the Otsu mask |
| `markiert` | flagged: scene is on exclusion list v2 and never serves as temporal context |
| `modell`: `haupt`, `ersatz` | main model CNN-VN, fallback model CNN-3V |
| `n_vorg`, `n_nachf`, `abstand_vorg`, `abstand_nachf` | number of predecessors and successors used, gap in days |
| `sla_p10`, `sla_band`, `sla_band_zunge` | SLA as 10th percentile, after the elevation-band rule, band rule already met at the tongue |
| `aar_ohne`, `iou_ohne` | the same model with all neighbour slots empty ("without") |
| `*_nurvorg.csv` | CNN-VN with an empty successor slot ("predecessor only") |
| `ref_aar`, `ref30`, `ref72` | reference AAR, interpolated from clean neighbours (within 30 or 72 days) or from Landsat |
| `urteil` | visual judgement: `ja` contaminated, `leicht` slightly, `unsicher` uncertain; `echt` real low point, `kontaminiert` contaminated, `otsu_instabil` unstable Otsu threshold; `klar` clear, `bewoelkt` cloudy |
| `herkunft` | origin of the flag: `alt: Kontamination`, `alt: Klassenungleichgewicht` (list v1: contamination, class imbalance), `Detektor`, `übersehen` (missed) |
| `transient_frac` | darkening fraction of the detector ("Abdunklungsanteil") |
| `n_stabil`, `versatz_m`, `kein_neuschnee` | stable snow pixels, elevation offset of the darkened pixels in m, no new snow |
| `jahr`, `monat`, `n_szenen` | year, month, number of scenes |
| `_max`, `_minaar`, `_filt` | highest SLA of the season, SLA of the scene with the smallest AAR, without flagged scenes |
| `robust` | at least three scenes between 15 July and 30 September |
| `f_dunkel`, `dunkel_im_schnee` | dark snow as share of the glacier area, as share of the snow area |
| `f_firnkand`, `f_altschnee`, `f_unklar` | dark snow inside the safe snow area of the previous year (firn possible), outside (old seasonal snow), unclear |
| `f_otsu_T`, `f_v4c_T`, `f_hd`, `f_ref` | share of dark snow after Otsu + T, CNN-VN + T, three-class CNN, reference |
| `*_zone`, `*_aussen`, `*_in_zone` | inside, outside, share inside the snow area of the previous year |
| `eta` | separability of an Otsu split, 0 to 1 |
| `abrupt_Z`, `abrupt_A` | share of pixels that darkened abruptly, inside (Z) and outside (A) |
| `mh_zaehler`, `mh_nenner` | numerator and denominator of the Mantel-Haenszel ratio |
| `kern_100`, `uebergang`, `nie` | share of the area snow-covered at the end of the season in every year, in some years, never |
| `abstand_tage`, `wolken_szene_%`, `abdeckung` | gap in days, cloud cover of the Landsat scene, coverage of the glacier |
| `flaeche_km2`, `h_min`, `h_max`, `von`, `bis` | area, lowest and highest elevation, first and last year |
