#!/usr/bin/env python3
# Copyright (c) 2026 Murilo Marques Marinho
#
#    This file is part of report_ur_ft_drift.
#
#    report_ur_ft_drift is free software: you can redistribute it and/or modify
#    it under the terms of the GNU Lesser General Public License as published by
#    the Free Software Foundation, either version 3 of the License, or
#    (at your option) any later version.
#
#    report_ur_ft_drift is distributed in the hope that it will be useful,
#    but WITHOUT ANY WARRANTY; without even the implied warranty of
#    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
#    GNU Lesser General Public License for more details.
#
#    You should have received a copy of the GNU Lesser General Public License
#    along with report_ur_ft_drift.  If not, see <https://www.gnu.org/licenses/>.
#
# ################################################################
#
#   Author: Murilo M. Marinho
#
# ################################################################
"""
The numbers of the project page that the analysis does not print itself, from the trial folders, written to
docs/numbers.yaml (and printed):

  per trial    start and end tool-flange temperature (30 s trailing mean) and joint temperatures, change of the
               raw reading over the run (10 s medians), 10-min windows (flange dT/dt, raw Fz dF/dt, their ratio,
               median joint spread), the compensated wrench as a linear function of the raw reading (residual,
               1 Hz noise, compensated Fz per raw Fz, raw-to-compensated force map), slope and change of raw Fz
               between 22 and 30.75 C; the model selection of the raw reading (calibrate_temperature.py)
  per robot    every pair of trials at equal temperature (0.25 C bands, at least 20 samples per trial and band):
               all data, and with each trial's first 5 min removed (range, median, deviations, linear trend);
               each trial's selected model applied to the robot's other trials (rms error)

usage: make_numbers.py R1_T1_DIR R1_T2_DIR [...] [--other R2_T1_DIR ...]   (same order as make_figures.py)
       make_numbers.py --other R2_T1_DIR ...   (R2 only: R1's numbers are kept from the existing numbers.yaml)
"""

import sys
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "analysis" / "report_ur_ft_drift"))
import calibrate_temperature as cal  # noqa: E402
import compare_raw_sessions as cmp  # noqa: E402

AXES3 = ("Fx", "Fy", "Fz")
BAND = 0.25
SKIP_MIN = 5.0
REF_LO, REF_HI = 22.0, 30.75  # bands for the slope/change table (both robots cover them past their first 5 min)


def r(x, n=3):
    return None if x is None or not np.isfinite(x) else round(float(x), n)


def trial(run_dir: Path) -> dict:
    d = cal.load_run(run_dir)
    aux = np.genfromtxt(run_dir / "drift_aux.csv", delimiter=",", names=True)
    w = np.genfromtxt(run_dir / "wrench.csv", delimiter=",", skip_header=1)
    held = [int((~np.isfinite(w[:, 1:7]).all(axis=1)).sum()), int((~np.isfinite(aux["raw_fz"])).sum())]
    aux = aux[np.isfinite(aux["tool_c"]) & np.isfinite(aux["raw_fz"])]  # held readings are NaN (mask_stalls.py)
    rec = (aux["wall"] >= w[0, 0]) & (aux["wall"] <= w[-1, 0])
    names = [cal.AXES[i] for i in d["raw_axes"]]
    t, T, R = d["t_min"], d["T"], d["R"]
    z = names.index("Fz")
    joints = np.column_stack([aux[f"j{i}_c"][rec] for i in range(6)])
    spread = joints.max(1) - joints.min(1)
    out = {
        "run": run_dir.name,
        "minutes": r(t[-1], 2),
        "held_readings_set_to_nan": {"wrench_20hz": held[0], "raw_and_temperatures_1hz": held[1]},
        "tool_c_smoothed": [r(T[0], 2), r(T[-1], 2)],
        "joints_c_start": [r(v, 2) for v in joints[0]],
        "joints_c_end": [r(v, 2) for v in joints[-1]],
        "raw_change_10s_medians": {a: r(np.median(R[t >= t[-1] - 10 / 60, names.index(a)])
                                         - np.median(R[t <= 10 / 60, names.index(a)]), 2) for a in AXES3},
    }
    win = []
    for lo in range(0, int(round(t[-1] / 10)) * 10, 10):
        s = (t >= lo) & (t < lo + 10)
        dtdt, dfdt = np.polyfit(t[s], T[s], 1)[0], np.polyfit(t[s], R[s, z], 1)[0]
        win.append({"min": f"{lo}-{lo + 10}", "dT_dt": r(dtdt), "dFz_dt": r(dfdt), "ratio": r(dfdt / dtdt, 2),
                    "joint_spread_median": r(np.median(spread[s]), 2)})
    out["windows"] = win
    # the compensated wrench as an affine function of the six raw channels, within the recording
    raw6 = np.column_stack([aux[f"raw_{c}"][rec] for c in ("fx", "fy", "fz", "mx", "my", "mz")])
    X = np.column_stack([raw6, np.ones(len(raw6))])
    comp = {}
    for c in ("fx", "fy", "fz"):
        y = aux[f"tcp_{c}"][rec]
        coef, *_ = np.linalg.lstsq(X, y, rcond=None)
        comp[c] = {"residual_rms": r(np.sqrt(np.mean((y - X @ coef) ** 2)), 4),
                   "noise_1hz": r(np.std(np.diff(y)) / np.sqrt(2), 4)}
    k = np.polyfit(aux["raw_fz"][rec], aux["tcp_fz"][rec], 1)[0]
    rr = np.corrcoef(aux["raw_fz"][rec], aux["tcp_fz"][rec])[0, 1]
    M = np.linalg.lstsq(np.column_stack([raw6[:, :3], np.ones(len(raw6))]),
                        np.column_stack([aux[f"tcp_{c}"][rec] for c in ("fx", "fy", "fz")]), rcond=None)[0][:3]
    out["compensated"] = {"per_axis": comp, "fz_per_raw_fz": r(k, 4), "r": r(rr, 4),
                          "raw_to_compensated_force_map_row_norms": [r(v, 3) for v in np.linalg.norm(M.T, axis=1)]}
    s0 = (T >= REF_LO) & (T < REF_LO + BAND)
    s1 = (T >= REF_HI) & (T < REF_HI + BAND)
    sw = (T >= REF_LO) & (T <= REF_HI + BAND)
    out["ref_22_3075"] = {"slope": r(np.polyfit(T[sw], R[sw, z], 1)[0], 2),
                          "change": r(np.median(R[s1, z]) - np.median(R[s0, z]), 2)}
    out["_d"] = d
    cy = run_dir / "temperature_calibration.yaml"  # calibrate_temperature.py (analyze.sh runs it on the first trial of a day)
    out["_cal"] = yaml.safe_load(cy.read_text()) if cy.is_file() else None
    return out


def model_summary(c: dict, d: dict) -> dict:
    """The raw-reading model selection of one trial: cross-validation per model, the selected model, its residual."""
    raw, names = c["raw"], [cal.AXES[i] for i in d["raw_axes"]]
    cv, sel = raw["cross_validation"], raw["selected"]
    m = raw["candidates"][sel]
    folds = c["cross_validation"]["folds_tool_c"]
    T, t = d["T"], d["t_min"]
    band = np.clip(np.digitize(T, np.linspace(T.min(), T.max(), len(folds) + 1)) - 1, 0, len(folds) - 1)
    res = d["R"][:, names.index("Fz")] - model_prediction(c, d)
    first = T < T[0] + 1.0
    e = np.arange(np.floor(T.min() / BAND) * BAND, T.max() + BAND, BAND)
    med, _, _ = cmp.binned(T, res[:, None], e)
    ok = np.flatnonzero(np.isfinite(med[:, 0]))
    step = np.diff(med[ok, 0])
    k = int(np.argmax(np.abs(step)))
    return {
        "bands_tool_c": [[r(a, 1), r(b, 1)] for a, b in folds],
        "samples_per_band": [int(n) for n in np.bincount(band, minlength=len(folds))],
        "fz_rms_per_band": {k2: [r(x, 2) for x in v["fold_rms"]["Fz"]] + [r(v["rms"]["Fz"], 2)] for k2, v in cv.items()},
        "lag_tau_min": r(raw["candidates"]["lag_T"]["theta"], 2),
        "selected": sel, "theta": m["theta"], "t_ref_c": c["model"]["t_ref_c"],
        "fz_coefficients": m["coefficients"]["Fz"], "fz_intercept": m["intercepts"]["Fz"],
        "fit_rms": r(m["rms"]["Fz"], 2), "cv_rms_xy": [r(cv[sel]["rms"][a], 2) for a in ("Fx", "Fy")],
        "residual_first_1c": {"median": r(np.median(res[first]), 2), "min": r(res[first].min(), 2),
                              "max": r(res[first].max(), 2), "until_min": r(t[first][-1], 1)},
        "residual_largest_step": {"from_band": r(e[ok[k]], 2), "to_band": r(e[ok[k + 1]], 2),
                                  "from": r(med[ok[k], 0], 2), "to": r(med[ok[k + 1], 0], 2)},
    }


def band_diff(a, b, skip_min):
    sa, sb = a["t_min"] >= skip_min, b["t_min"] >= skip_min
    lo, hi = max(a["T"][sa].min(), b["T"][sb].min()), min(a["T"][sa].max(), b["T"][sb].max())
    edges = np.arange(np.floor(lo / BAND) * BAND, hi + BAND, BAND)
    ma, _, _ = cmp.binned(a["T"][sa], a["R"][sa], edges)
    mb, _, _ = cmp.binned(b["T"][sb], b["R"][sb], edges)
    ok = np.isfinite(ma[:, 0]) & np.isfinite(mb[:, 0])
    return lo, hi, 0.5 * (edges[:-1] + edges[1:])[ok], (mb - ma)[ok]


def pair(a, b) -> dict:
    names = [cal.AXES[i] for i in a["raw_axes"]]
    out = {}
    for key, skip in (("all", 0.0), ("first_5_min_removed", SKIP_MIN)):
        lo, hi, c, d = band_diff(a, b, skip)
        dz = d[:, names.index("Fz")]
        k, b0 = np.polyfit(c, dz, 1)
        out[key] = {"range_c": [r(lo, 2), r(hi, 2)], "bands": int(len(c)),
                    "max_abs": {ax: r(np.abs(d[:, names.index(ax)]).max(), 2) for ax in AXES3},
                    "torque_max_abs": r(np.abs(d[:, 3:]).max(), 3),
                    "fz_median": r(np.median(dz), 2), "fz_min": r(dz.min(), 2), "fz_max": r(dz.max(), 2),
                    "fz_first_band": [r(c[0] - BAND / 2, 2), r(dz[0], 2)],
                    "fz_last_band": [r(c[-1] - BAND / 2, 2), r(dz[-1], 2)],
                    "fz_max_abs_minus_median": r(np.abs(dz - np.median(dz)).max(), 2),
                    "fz_max_abs_minus_first_band": r(np.abs(dz - dz[0]).max(), 2),
                    "fz_trend_per_c": r(k, 3), "fz_trend_residual_sd": r(np.std(dz - (k * c + b0)), 3),
                    "fz_bands": [[r(cc - BAND / 2, 2), r(v, 2)] for cc, v in zip(c, dz, strict=True)]}
    return out


def model_prediction(cal_yaml: dict, d: dict) -> np.ndarray:
    """The calibration run's selected raw model (absolute), evaluated on a run: Fz."""
    raw = cal_yaml["raw"]
    m = raw["candidates"][raw["selected"]]
    names = [cal.AXES[i] for i in d["raw_axes"] if cal.AXES[i] in m["coefficients"]]
    fitted = {"theta": m["theta"], "coef": {a: [m["intercepts"][a], *m["coefficients"][a]] for a in names}}
    dd = dict(d, T_ref=float(cal_yaml["model"]["t_ref_c"]))
    return cal.predict(raw["selected"], dd, fitted, names, with_intercept=True)[:, names.index("Fz")]


def model_on(cal_yaml: dict, d: dict) -> float:
    """model_prediction's Fz rms error on a run."""
    p = model_prediction(cal_yaml, d)
    z = [cal.AXES[i] for i in d["raw_axes"]].index("Fz")
    return float(np.sqrt(np.mean((d["R"][:, z] - p) ** 2)))


def robot(label: str, dirs: list[Path]) -> dict:
    trials = [trial(p) for p in dirs]
    out = {"trials": {}, "pairs": {}, "models_across_trials": {}}
    for k, tr in enumerate(trials):
        c = tr["_cal"]
        out["trials"][f"{label}-T{k + 1}"] = {key: v for key, v in tr.items() if not key.startswith("_")} | (
            {"model_selection": model_summary(c, tr["_d"])} if c else {})
    for i in range(len(trials)):
        for j in range(i + 1, len(trials)):
            out["pairs"][f"{label}-T{j + 1} - {label}-T{i + 1}"] = pair(trials[i]["_d"], trials[j]["_d"])
    for i, ti in enumerate(trials):
        for j, tj in enumerate(trials):
            if i != j and ti["_cal"]:
                out["models_across_trials"][f"{label}-T{i + 1} model on {label}-T{j + 1}"] = r(
                    model_on(ti["_cal"], tj["_d"]), 2)
    return out


def main() -> None:
    args = sys.argv[1:]
    k = args.index("--other") if "--other" in args else len(args)
    first, other = [Path(a) for a in args[:k]], [Path(a) for a in args[k + 1:]]
    if not first and not other:
        sys.exit(__doc__)
    numbers = {"R1": robot("R1", first) if first else yaml.safe_load((HERE / "numbers.yaml").read_text())["R1"]}
    if other:
        numbers["R2"] = robot("R2", other)
    text = yaml.safe_dump(numbers, sort_keys=False, width=120)
    (HERE / "numbers.yaml").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
