"""
Recompute the key numbers of the thesis from the stored result tables in results/.

Needs only numpy and pandas - no satellite data, no model weights, no GPU - and runs in a few seconds:

    python scripts/key_results.py

Every line shows the recomputed value, the value printed in the thesis and whether both agree
after rounding. The full evaluation with all statistical tests is in the notebooks 04 to 08.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

RESULTS = Path(__file__).resolve().parents[1] / "results"

# Thesis name -> internal name of the model variants
MODELS = {"CNN-0": "base_v2", "CNN-V": "v4a_v2", "CNN-3V": "v4b", "CNN-VN": "v4c"}

n_checked = n_different = 0


def table(name, **kwargs):
    """Read one result table."""
    return pd.read_csv(RESULTS / name, **kwargs)


def check(text, value, thesis, digits=3):
    """Print a recomputed value next to the value in the thesis and compare them after rounding."""
    global n_checked, n_different
    ok = abs(value - thesis) <= 0.5 * 10 ** -digits + 1e-9
    n_checked += 1
    n_different += not ok
    print(f"  {text:62s} {value:8.{digits}f}   thesis {thesis:8.{digits}f}   {'ok' if ok else 'DIFFERENT'}")


def neighbour_reference(clean, glacier, date, max_gap=30):
    """
    Reference AAR of a contaminated scene: Otsu AAR of the closest clean scene before and after it
    (both at most max_gap days away), interpolated linearly in time. NaN if one of them is missing.
    """
    g = clean[clean["glacier"] == glacier]
    before, after = g[g["date"] < date].tail(1), g[g["date"] > date].head(1)
    if before.empty or after.empty:
        return np.nan
    gap_b = (date - before["date"].iloc[0]).days
    gap_a = (after["date"].iloc[0] - date).days
    if max(gap_b, gap_a) > max_gap:
        return np.nan
    aar_b, aar_a = before["otsu_aar"].iloc[0], after["otsu_aar"].iloc[0]
    return aar_b + gap_b / (gap_b + gap_a) * (aar_a - aar_b)


# All scenes of the final run; "clean" = not on exclusion list v2 (column markiert = flagged)
scenes = table("final/pipeline_alle_szenen.csv", parse_dates=["date"]).sort_values(["glacier", "date"])
clean, flagged = scenes[~scenes["markiert"]], scenes[scenes["markiert"]]

# ---------------------------------------------------------------------------------------------
print("\nChapter 4.1, table 4.1: robustness against contamination")
# Test set: scenes judged as contaminated ("ja") for which a reference exists
test = table("contamination_testset_v2.csv", parse_dates=["date"])
test = test[test["urteil"] == "ja"].copy()
test["ref"] = [neighbour_reference(clean, g, d) for g, d in zip(test["glacier"], test["date"])]
test = test.dropna(subset=["ref"]).merge(scenes[["glacier", "date", "otsu_aar"]], on=["glacier", "date"])
check("test set: number of scenes", len(test), 54, 0)

landsat = table("landsat_reference_results.csv")
minima = table("seasonal_minima_testset.csv", parse_dates=["date"])
minima = minima[minima["urteil"] == "echt"]                      # real low points only

diff = test["otsu_aar"] - test["ref"]
check("Otsu    test set, AAR error", diff.abs().mean(), 0.248)
check("Otsu    test set, bias", diff.mean(), -0.234)
check("Otsu    Landsat reference, AAR error", (landsat["otsu_aar"] - landsat["ref_aar"]).abs().mean(), 0.228)

THESIS = {  # test set error, test set bias, Landsat error, seasonal minima bias, IoU on clean scenes
    "CNN-0":  (0.251, -0.237, 0.230, 0.005, 0.920),
    "CNN-V":  (0.170, -0.148, 0.126, 0.001, 0.908),
    "CNN-3V": (0.147, -0.124, 0.100, 0.007, 0.910),
    "CNN-VN": (0.102, -0.066, 0.081, 0.008, 0.914),
}
for name, version in MODELS.items():
    expected = THESIS[name]
    t = test.merge(table(f"logo_eval/{version}_testset.csv", parse_dates=["date"]), on=["glacier", "date"])
    m = minima.merge(table(f"logo_eval/{version}_minima.csv", parse_dates=["date"]), on=["glacier", "date"])
    diff = t["aar"] - t["ref"]
    check(f"{name:7s} test set, AAR error", diff.abs().mean(), expected[0])
    check(f"{name:7s} test set, bias", diff.mean(), expected[1])
    check(f"{name:7s} Landsat reference, AAR error",
          (landsat[f"{version}_aar"] - landsat["ref_aar"]).abs().mean(), expected[2])
    check(f"{name:7s} seasonal minima, bias", (m["aar"] - m["otsu_aar"]).mean(), expected[3])
    check(f"{name:7s} clean scenes, IoU of the snow class", table(f"logo_eval/{version}_clean.csv")["iou"].mean(),
          expected[4])

# ---------------------------------------------------------------------------------------------
print("\nChapter 4.2: application to the whole time series")
check("number of scenes", len(scenes), 2305, 0)
check("flagged scenes", len(flagged), 171, 0)
check("share segmented by the main model CNN-VN (%)", 100 * (scenes["modell"] == "haupt").mean(), 92.5, 1)
diff = clean["cnn_aar"] - clean["otsu_aar"]
check("clean scenes: mean AAR difference CNN - Otsu", diff.mean(), 0.018)
check("clean scenes: mean absolute AAR difference", diff.abs().mean(), 0.033)
check("clean scenes: correlation of the AAR", np.corrcoef(clean["cnn_aar"], clean["otsu_aar"])[0, 1], 0.957)
ref = np.array([neighbour_reference(clean, g, d) for g, d in zip(flagged["glacier"], flagged["date"])])
check("flagged scenes with clean neighbours", np.isfinite(ref).sum(), 100, 0)
check("flagged scenes: AAR error Otsu", np.nanmean(np.abs(flagged["otsu_aar"] - ref)), 0.202)
check("flagged scenes: AAR error CNN", np.nanmean(np.abs(flagged["cnn_aar"] - ref)), 0.104)

# ---------------------------------------------------------------------------------------------
print("\nChapter 4.3: influence of definition, method and contamination on the yearly values")
# _filt = without flagged scenes, _max = highest SLA from 15 July to 30 September
years = table("final/jahreswerte_eos_preprint.csv")
check("glacier-years", len(years), 165, 0)
for m, name, expected in [("otsu", "Otsu", 128), ("cnn", "CNN", 159)]:
    check(f"definition: band rule - 10th percentile, {name} (m)",
          (years[f"{m}_sla_band_max_filt"] - years[f"{m}_sla_p10_max_filt"]).mean(), expected, 0)
for d, name, expected in [("p10", "10th percentile", -6), ("band", "band rule", 20)]:
    check(f"method: CNN - Otsu, {name} (m)",
          (years[f"cnn_sla_{d}_max_filt"] - years[f"otsu_sla_{d}_max_filt"]).mean(), expected, 0)
for m, name, expected in [("otsu", "Otsu", -0.028), ("cnn", "CNN", -0.009)]:
    check(f"contamination: effect on the AAR minimum, {name}",
          (years[f"{m}_aar_min"] - years[f"{m}_aar_min_filt"]).mean(), expected)

# ---------------------------------------------------------------------------------------------
print("\nChapter 4.4: bright and dark snow")
check("NSIR threshold T", json.loads((RESULTS / "hell_dunkel/hd_schwelle.json").read_text())["T"], 4.77, 2)
hd = table("hell_dunkel/weg2_testsatz.csv")
check("dark snow, error of the Otsu mask + T (percentage points)", 100 * (hd["f_otsu_T"] - hd["f_ref"]).abs().mean(), 8.5, 1)
check("dark snow, error of the three-class CNN (percentage points)", 100 * (hd["f_hd"] - hd["f_ref"]).abs().mean(), 8.3, 1)

# Position of the dark snow in August and September relative to the snow area of the previous year
season = table("hell_dunkel/weg2_jahresgang_firnkandidaten.csv")
late = season[season["monat"].isin([8, 9])].dropna(subset=["f_firnkand"])
for column, name, expected in [("f_firnkand", "inside", 48), ("f_altschnee", "outside", 37), ("f_unklar", "unclear", 15)]:
    check(f"dark snow Aug-Sep vs. snow area of the previous year: {name} (%)",
          100 * late[column].sum() / late["f_dunkel"].sum(), expected, 0)

pixels = table("hell_dunkel/weg2_anreicherung_pixel.csv")
s = pixels[pixels["monat"].isin([8, 9])].sum(numeric_only=True)
check("ratio of the dark shares of the snow, inside / outside",
      (s["dunkel_zone"] / s["schnee_zone"]) / (s["dunkel_aussen"] / s["schnee_aussen"]), 0.60, 2)
heights = table("hell_dunkel/weg2_anreicherung_hoehe.csv")
check("the same ratio at equal elevation (Mantel-Haenszel)", heights["mh_zaehler"].sum() / heights["mh_nenner"].sum(), 0.47, 2)

persistence = table("hell_dunkel/persistenz_je_gletscher.csv")
for column, name, expected in [("kern_100", "every year", 7), ("uebergang", "some years", 41), ("nie", "never", 51)]:
    check(f"area snow-covered at the end of the season: {name} (%)", 100 * persistence[column].mean(), expected, 0)

print(f"\n{n_checked} values checked, {n_different} different")
sys.exit(1 if n_different else 0)
