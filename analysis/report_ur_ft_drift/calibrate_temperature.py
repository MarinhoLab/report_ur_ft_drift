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
Force-against-temperature calibration of a UR e-Series flange F/T sensor, fitted
on ONE session at rest (the day's first, from a cold start, so the drift covers
the whole warm-up). Reads RUN_DIR/drift_aux.csv, RUN_DIR/wrench.csv and
RUN_DIR/run.json (recorder/ft_drift_recorder.py) and fits every candidate model
below.

Every model predicts, per axis i of the compensated wrench (Fx Fy Fz in N,
Mx My Mz in N m), the drift since the zero at t0:

    W_i(t) - W_i(t0) = c_i . (phi(t) - phi(t0))

with phi a few features of the run and c_i least-squares coefficients (an
intercept absorbs the zero's own error). A model's nonlinear parameter (a time
constant, an exponent) is shared by all axes - one thermal body - and chosen
on Fz, the axis that drifts most, by a grid search.

  linear_T   phi = dT                         T: tool-flange temperature,
  poly2_T    phi = dT, dT^2                      trailing SMOOTH_S-s mean
  poly3_T    phi = dT, dT^2, dT^3                (0.0625 C steps; causal,
                                                 as a live correction must be)
  exp_T      phi = (exp(b dT) - 1) / b        b per C (b -> 0: linear_T)
  lag_T      phi = T_lag                      T through a first-order lag of
                                              time constant tau: the strain
                                              gauges follow the flange
                                              thermometer with a delay

Every model is force against temperature: time does not enter a fit.

dT = T - T_ref, T_ref the calibration run's temperature at its zero (stored; an
evaluated run uses the same, so a curved response is read at the right place).

Selection, on this run only: blocked 5-fold cross-validation over the run's
tool-flange temperature range cut into 5 bands of equal width - each band held
out in turn and predicted by every model refitted on the other four. The model
with the lowest Fz cross-validation RMS wins, except that a simpler model within
10 % of it is preferred (simplicity: the order above, by parameter count). A
2/3-1/3 split in time (refit on the first 2/3, predict the rest) is reported
too, and decides nothing.

The same models are also fitted to the sensor's RAW reading (RTDE
ft_raw_wrench, logged in drift_aux.csv), which the zero does not touch: there
they are absolute, R_i(t) = intercept_i + c_i . phi(t), in the sensor's raw
units, so another session - after a power cycle, another zero - can be compared
with the same curve. The raw reading is in the sensor's frame: per axis, the
change of the compensated wrench per raw change is reported as a diagnostic (on
a UR3e, Fz: -1.000, r -1.000), not used.

Writes into RUN_DIR:

  temperature_calibration.yaml  every model's parameters, fit, hold-out and
                                cross-validation RMS per axis, and the selected one -
                                SELECTED BY THE BLOCKED 5-FOLD CROSS-VALIDATION OVER
                                EQUAL-WIDTH TEMPERATURE BANDS (lowest Fz RMS, or the
                                simplest model within 10 % of it); the same for the
                                raw reading (section raw)
  calibration_fit.png           per axis: the wrench against the tool-flange
                                temperature (curvature, or a loop - a lag - shows here)
  calibration_candidates.png    Fz over the run with each model's hold-out
                                prediction, and its error

usage: calibrate_temperature.py RUN_DIR
"""

import sys
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import analyze_drift

SMOOTH_S = 30.0
AXES = ("Fx", "Fy", "Fz", "Mx", "My", "Mz")
UNITS = ("N", "N", "N", "N m", "N m", "N m")
COLS = ("tcp_fx", "tcp_fy", "tcp_fz", "tcp_mx", "tcp_my", "tcp_mz")
RAW_COLS = ("raw_fx", "raw_fy", "raw_fz", "raw_mx", "raw_my", "raw_mz")
HOLDOUT = 2.0 / 3.0  # fit on this share of the recording, test on the rest
CV_FOLDS = 5  # blocked k-fold cross-validation: equal-width temperature bands, each held out in turn
SIMPLER_WITHIN = 1.10  # a simpler model within 10 % of the best cross-validation RMS wins
INK, MUTED, SURFACE = "#0b0b0b", "#52514e", "#fcfcfb"
BLUE, ORANGE = "#2a78d6", "#eb6834"
# reference categorical palette, fixed order (one slot per model)
MODEL_COLORS = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300")


def trailing_mean(wall: np.ndarray, y: np.ndarray, window_s: float = SMOOTH_S) -> np.ndarray:
    """Mean of y over the trailing window_s seconds at every sample (causal)."""
    c = np.concatenate([[0.0], np.cumsum(y)])
    lo = np.searchsorted(wall, wall - window_s, side="left")
    idx = np.arange(len(y))
    return (c[idx + 1] - c[lo]) / (idx + 1 - lo)


def first_order_lag(wall: np.ndarray, y: np.ndarray, tau_min: float) -> np.ndarray:
    """y through a first-order lag of time constant tau_min, starting at rest at y[0] (causal)."""
    out = np.empty_like(y)
    out[0] = y[0]
    a = np.exp(-np.diff(wall) / (60.0 * tau_min))
    for n in range(1, len(y)):
        out[n] = a[n - 1] * out[n - 1] + (1.0 - a[n - 1]) * y[n]
    return out


def load_run(run_dir: Path, t_ref: float | None = None) -> dict:
    """The whole 1 Hz log (the lag needs its history) and, over the recording, the wrench and the times.

    t_ref: the temperature the nonlinear models are anchored at - the calibration run's start; None: this
    run's own start (when fitting).
    """
    aux = run_dir / "drift_aux.csv"
    if not aux.is_file():
        raise FileNotFoundError(f"{aux}: the run has no temperature log")
    with np.errstate(all="ignore"):
        a = np.genfromtxt(aux, delimiter=",", names=True)
    ok = np.isfinite(a["tool_c"]) & np.isfinite(a["tcp_fz"])
    if "raw_fz" in a.dtype.names and np.isfinite(a["raw_fz"]).any():
        ok &= np.isfinite(a["raw_fz"])  # held readings are NaN (mask_stalls.py)
    a = a[ok]
    wfile = run_dir / "wrench.csv"
    w = np.genfromtxt(wfile, delimiter=",", skip_header=1) if wfile.is_file() else None
    if w is not None and w.ndim == 2 and len(w):
        sel = (a["wall"] >= w[0, 0]) & (a["wall"] <= w[-1, 0])
    else:
        sel = np.ones(a.size, bool)
    if sel.sum() < 60:
        raise ValueError(f"{aux}: under a minute of temperature log over the recording")
    run = yaml.safe_load((run_dir / "run.json").read_text()) if (run_dir / "run.json").is_file() else {}
    on = run.get("powered_on_epoch")
    wall = a["wall"]
    axes = [i for i, c in enumerate(COLS) if c in a.dtype.names and np.isfinite(a[c][sel]).all()]
    raw_axes = [i for i, c in enumerate(RAW_COLS) if c in a.dtype.names and np.isfinite(a[c][sel]).all()]
    return {
        "run": run,
        "wall_all": wall,
        "tool_all": a["tool_c"],
        "Ts_all": trailing_mean(wall, a["tool_c"]),  # over the whole log: the pre-zero rows warm it up
        "sel": sel,
        "wall": wall[sel],
        "t_min": (wall[sel] - wall[sel][0]) / 60.0,
        "t_on": (wall[sel] - (float(on) if on else wall[0])) / 60.0,
        "t_on_source": "run.json powered_on" if on else "the temperature log's start (no --powered-on)",
        "tool_c": a["tool_c"][sel],
        "T": trailing_mean(wall, a["tool_c"])[sel],
        "T_ref": float(trailing_mean(wall, a["tool_c"])[sel][0]) if t_ref is None else float(t_ref),
        "W": np.column_stack([a[COLS[i]][sel] for i in axes]),
        "axes": axes,
        # the sensor's raw reading (RTDE ft_raw_wrench): untouched by the zero, so one scale across sessions
        "R": np.column_stack([a[RAW_COLS[i]][sel] for i in raw_axes]) if raw_axes else None,
        "raw_axes": raw_axes,
    }


# --- the models: name -> (description, number of parameters per axis incl. the nonlinear one,
#     grid of the shared nonlinear parameter or None, features phi(d, theta) over the recording) ---


def _dT(d):
    # from the calibration run's start temperature, not this run's: a curved response (poly, exp) is not
    # shift-invariant, so a run starting warmer must be read further along the same curve
    return d["T"] - d["T_ref"]


def _phi_exp_T(d, b):
    x = _dT(d)
    return (x if abs(b) < 1e-9 else np.expm1(b * x) / b)[:, None]


def _phi_lag(d, tau):
    lag = first_order_lag(d["wall_all"], d["tool_all"], tau)[d["sel"]]
    return (lag - d["T_ref"])[:, None]  # absolute (from T_ref), so the raw models carry across sessions


MODELS: dict[str, tuple[str, int, np.ndarray | None, Callable]] = {
    "linear_T": ("k dT", 1, None, lambda d, _: _dT(d)[:, None]),
    "lag_T": ("k dT_lag, T through a first-order lag tau (min)", 2, np.geomspace(0.25, 240.0, 120), _phi_lag),
    "exp_T": ("a (exp(b dT) - 1) / b, b per C", 2, np.linspace(-1.0, 1.0, 201), _phi_exp_T),
    "poly2_T": ("k1 dT + k2 dT^2", 2, None, lambda d, _: np.column_stack([_dT(d), _dT(d) ** 2])),
    "poly3_T": ("k1 dT + k2 dT^2 + k3 dT^3", 3, None,
                lambda d, _: np.column_stack([_dT(d), _dT(d) ** 2, _dT(d) ** 3])),
}
Z = "Fz"


def _lstsq(phi: np.ndarray, y: np.ndarray) -> np.ndarray:
    """[intercept, c...] of y ~ intercept + phi c."""
    X = np.column_stack([np.ones(len(y)), phi])
    return np.linalg.lstsq(X, y, rcond=None)[0]


def fit_model(name: str, d: dict, rows: np.ndarray, Y: np.ndarray, names: list[str]) -> dict:
    """Fit one model to the columns of Y (named) on the given rows: theta (shared, chosen on Fz) and per-axis
    [intercept, coefficients]."""
    _, _, grid, phi_of = MODELS[name]
    z = names.index(Z)
    theta, phi = None, None
    if grid is not None:
        best = np.inf
        for th in grid:
            p = phi_of(d, th)
            r = Y[rows, z] - np.column_stack([np.ones(rows.sum()), p[rows]]) @ _lstsq(p[rows], Y[rows, z])
            sse = float(r @ r)
            if np.isfinite(sse) and sse < best:
                best, theta, phi = sse, float(th), p
    else:
        phi = phi_of(d, None)
    coef = {a: _lstsq(phi[rows], Y[rows, j]) for j, a in enumerate(names)}
    return {"theta": theta, "coef": coef}


def predict(name: str, d: dict, fitted: dict, names: list[str], with_intercept: bool = False) -> np.ndarray:
    """The model's drift since t0 on run d (n x names); with_intercept: its absolute values instead."""
    phi = MODELS[name][3](d, fitted["theta"])
    out = []
    for a in names:
        c = np.asarray(fitted["coef"][a])
        out.append(c[0] + phi @ c[1:] if with_intercept else (phi - phi[0]) @ c[1:])
    return np.column_stack(out)


def fit_candidates(d: dict, Y: np.ndarray, names: list[str], train: np.ndarray) -> tuple[dict, dict, str, str]:
    """Every model on Y: (candidates, Fz hold-out predictions, selected, best by hold-out)."""
    n = len(Y)
    candidates, holdout_pred = {}, {}
    for name, (desc, n_par, _, _) in MODELS.items():
        full = fit_model(name, d, np.ones(n, bool), Y, names)
        part = fit_model(name, d, train, Y, names)
        fit_res = Y - predict(name, d, full, names, with_intercept=True)
        pred = predict(name, d, part, names, with_intercept=True)
        holdout_pred[name] = pred[:, names.index(Z)]
        ho_res = Y[~train] - pred[~train]
        candidates[name] = {
            "form": desc,
            "parameters_per_axis": n_par,
            "theta": None if full["theta"] is None else round(full["theta"], 5),
            "coefficients": {a: [round(float(v), 6) for v in full["coef"][a][1:]] for a in names},
            "intercepts": {a: round(float(full["coef"][a][0]), 5) for a in names},
            "rms": {a: round(float(fit_res[:, j].std()), 4) for j, a in enumerate(names)},
            "holdout_rms": {a: round(float(np.sqrt(np.mean(ho_res[:, j] ** 2))), 4) for j, a in enumerate(names)},
            "holdout_theta": None if part["theta"] is None else round(part["theta"], 5),
            "_fitted": full,
        }
    best = min(candidates, key=lambda m: candidates[m]["holdout_rms"][Z])
    limit = SIMPLER_WITHIN * candidates[best]["holdout_rms"][Z]
    selected = next(m for m in MODELS if candidates[m]["holdout_rms"][Z] <= limit)  # MODELS is in simplicity order
    return candidates, holdout_pred, selected, best



def cross_validate(d: dict, Y: np.ndarray, names: list[str], k: int = CV_FOLDS) -> tuple[dict, np.ndarray, dict]:
    """Blocked k-fold cross-validation: the run's tool-flange temperature range cut into k bands of equal width
    (on a warm-up these are contiguous chunks of the recording, shorter in time at the cold end where the
    temperature rises fastest); each band in turn is held out, every model refitted on the other k-1 and asked
    to predict it. Contiguous, not random: neighbouring 1 Hz samples are nearly identical, so a random split would
    let every model interpolate its way to a perfect score. The end bands test extrapolation (beyond the
    fitted temperatures), the middle ones interpolation.

    Returns (per model: per-fold and overall out-of-fold RMS per axis, the fold boundaries in C), the fold of
    every sample, and per model the out-of-fold prediction of every sample (n x names).
    """
    n = len(Y)
    T = d["T"]
    span = float(T.max() - T.min())
    if span > 0:  # k bands of equal temperature width (on a warm-up: contiguous in time as well)
        fold = np.minimum(((T - T.min()) / span * k).astype(int), k - 1)
    else:  # no temperature change: equal time chunks
        fold = np.minimum((np.arange(n) * k) // n, k - 1)
    result, oof = {}, {}
    for name in MODELS:
        pred = np.full_like(Y, np.nan, dtype=float)
        for f in range(k):
            test = fold == f
            fitted = fit_model(name, d, ~test, Y, names)
            pred[test] = predict(name, d, fitted, names, with_intercept=True)[test]
        err = Y - pred
        result[name] = {
            "rms": {a: round(float(np.sqrt(np.mean(err[:, j] ** 2))), 4) for j, a in enumerate(names)},
            "fold_rms": {a: [round(float(np.sqrt(np.mean(err[fold == f, j] ** 2))), 4) for f in range(k)]
                         for j, a in enumerate(names)},
        }
        oof[name] = pred
    return result, fold, oof


def select_by_cv(cv: dict) -> tuple[str, str]:
    """THE selection: the lowest Fz blocked cross-validation RMS over the temperature bands, or
    the simplest model (MODELS order) within SIMPLER_WITHIN of it. Returns (selected, lowest)."""
    best = min(cv, key=lambda m: cv[m]["rms"][Z])
    limit = SIMPLER_WITHIN * cv[best]["rms"][Z]
    return next(m for m in MODELS if cv[m]["rms"][Z] <= limit), best


def _public(candidates: dict) -> dict:
    return {m: {k: v for k, v in c.items() if not k.startswith("_")} for m, c in candidates.items()}


def main(run_dir: Path) -> dict:
    d = load_run(run_dir)
    n = len(d["T"])
    names = [AXES[i] for i in d["axes"]]
    train = np.arange(n) < int(HOLDOUT * n)
    span = float(d["T"].max() - d["T"].min())
    if span < 1.0:
        print(f"WARNING: the tool flange only spans {span:.2f} C on this run - the temperature models are poorly "
              "determined; calibrate on a cold start", file=sys.stderr)

    candidates, holdout_pred, holdout_selected, holdout_best = fit_candidates(d, d["W"], names, train)
    cv, fold, oof = cross_validate(d, d["W"], names)
    selected, cv_best = select_by_cv(cv)
    raw = None
    if d["R"] is not None and Z in [AXES[i] for i in d["raw_axes"]]:
        rnames = [AXES[i] for i in d["raw_axes"]]
        r_cand, _, r_holdout_sel, _ = fit_candidates(d, d["R"], rnames, train)
        r_cv, _, _ = cross_validate(d, d["R"], rnames)
        r_sel, r_best = select_by_cv(r_cv)
        scale = {}
        for j, a in enumerate(rnames):  # the raw-to-compensated map per axis, at this pose (diagnostic)
            if a in names:
                dr, w = d["R"][:, j] - d["R"][0, j], d["W"][:, names.index(a)]
                ok = dr.std() > 0 and w.std() > 0
                scale[a] = {"compensated_per_raw": round(float(np.polyfit(dr, w, 1)[0]), 4) if ok else None,
                            "r": round(float(np.corrcoef(dr, w)[0, 1]), 4) if ok else None}
        raw = {
            "units": "the sensor's raw units (RTDE ft_raw_wrench; on a UR3e, Fz changes are N with the sign flipped)",
            "selected": r_sel,
            "selection": f"as for the compensated wrench, on raw {Z} (lowest cross-validation RMS: {r_best})",
            "holdout_selected": r_holdout_sel,
            "cross_validation": r_cv,
            "form": "R_i(t) = intercept_i + c_i . phi(t): absolute - no zero - so it carries across sessions",
            "start": {a: round(float(d["R"][0, j]), 4) for j, a in enumerate(rnames)},
            "scale_to_compensated": scale,
            "candidates": _public(r_cand),
        }

    run = d["run"]
    cal = {
        "selected": selected,
        "selection": (f"lowest {Z} blocked {CV_FOLDS}-fold cross-validation RMS over equal-width temperature bands "
                      f"({cv_best}), or the simplest model within {round(100 * (SIMPLER_WITHIN - 1))} % of it"),
        "holdout_selected": holdout_selected,
        "model": {
            "form": "W_i(t) - W_i(t0) = c_i . (phi(t) - phi(t0)); see calibrate_temperature.py",
            "smooth_s": SMOOTH_S,
            "t_ref_c": round(d["T_ref"], 5),
            "t_on_source": d["t_on_source"],
            "valid_tool_c": [round(float(d["T"].min()), 3), round(float(d["T"].max()), 3)],
            "valid_t_on_min": [round(float(d["t_on"].min()), 2), round(float(d["t_on"].max()), 2)],
            "units": {a: UNITS[i] for a, i in zip(names, d["axes"], strict=True)},
        },
        "candidates": _public(candidates),
        "raw": raw if raw is not None else "no raw F/T reading in this run's log",
        "source": {"run_dir": str(run_dir), "stamp": run.get("stamp"), "date": run.get("date"),
                   "time": run.get("time"), "powered_on": run.get("powered_on"), "note": run.get("note"),
                   "commit": (run.get("repository") or {}).get("commit"),
                   "minutes": round(float(d["t_min"][-1]), 2), "samples_1hz": n,
                   "tool_c_start": round(float(d["tool_c"][0]), 3), "tool_c_end": round(float(d["tool_c"][-1]), 3)},
        "holdout": (f"refitted on the first {HOLDOUT:.0%} of the recording, tested on the rest - reported only "
                    f"(it chose {holdout_selected}; lowest {holdout_best}); the selection is the cross-validation"),
        "cross_validation": {
            "method": (f"blocked {CV_FOLDS}-fold: the tool-flange temperature range cut into {CV_FOLDS} bands of equal "
                       "width, each held out in turn and predicted by the model refitted on the others (end bands: "
                       "extrapolation)"),
            "fold_samples": [int((fold == f).sum()) for f in range(CV_FOLDS)],
            "folds_tool_c": [[round(float(d["T"][fold == f].min()), 3), round(float(d["T"][fold == f].max()), 3)]
                             for f in range(CV_FOLDS)],
            "lowest_fz_rms": cv_best,
            "note": "THE selection (see selection above)",
            "models": cv,
        },
        "produced_by": {"script": analyze_drift.script_path(Path(__file__)),
                        "repository": analyze_drift.repository_state(),
                        "at": time.strftime("%Y-%m-%dT%H:%M:%S%z")},
    }
    out = run_dir / "temperature_calibration.yaml"
    out.write_text(yaml.safe_dump(cal, sort_keys=False, width=110))
    plot_fit(run_dir, d, candidates["linear_T"]["_fitted"], names)
    plot_candidates(run_dir, d, train, holdout_pred, selected)
    plot_crossval(run_dir, d, fold, oof, cv, names, selected)
    shown = [selected] + [m for m in sorted(cv, key=lambda m: cv[m]["rms"][Z]) if m != selected][:1]
    plot_models(run_dir, d, candidates, oof, shown, names)

    print(f"calibration from {run_dir.name}: {d['t_min'][-1]:.1f} min, tool flange "
          f"{d['tool_c'][0]:.2f} -> {d['tool_c'][-1]:.2f} C")
    print(f"  {'model':9s} {'theta':>9s} {'Fz k/coef':>22s} {'Fz rms':>7s} {'Fz hold-out':>12s}")
    for m, c in candidates.items():
        th = "" if c["theta"] is None else f"{c['theta']:.4g}"
        co = " ".join(f"{v:+.4g}" for v in c["coefficients"][Z])
        print(f"  {m:9s} {th:>9s} {co:>22s} {c['rms'][Z]:7.3f} {c['holdout_rms'][Z]:12.3f}")
    bands = "  ".join(f"{d['T'][fold == f].min():.1f}-{d['T'][fold == f].max():.1f}" for f in range(CV_FOLDS))
    print(f"blocked {CV_FOLDS}-fold cross-validation, {Z} out-of-fold RMS (N) per held-out temperature band, C: {bands}")
    for m, c in cv.items():
        per = " ".join(f"{v:6.2f}" for v in c["fold_rms"][Z])
        print(f"  {m:9s} {per}   all {c['rms'][Z]:6.3f}{'  <- selected' if m == selected else ''}")
    print(f"selected by the cross-validation: {selected} (the 2/3 hold-out alone would pick {holdout_selected})")
    if raw is None:
        print("raw F/T reading: not in this run's log - no raw models")
    else:
        print(f"raw F/T reading ({Z} raw units; absolute, for linking sessions):")
        for m, c in raw["candidates"].items():
            th = "" if c["theta"] is None else f"{c['theta']:.4g}"
            co = " ".join(f"{v:+.4g}" for v in c["coefficients"][Z])
            mark = "  <- selected" if m == raw["selected"] else ""
            print(f"  {m:9s} {th:>9s} {co:>22s} {c['rms'][Z]:7.3f} {c['holdout_rms'][Z]:12.3f}{mark}")
        sc = raw["scale_to_compensated"].get(Z, {})
        print(f"  compensated {Z} per raw {Z} change: {sc.get('compensated_per_raw')} (r {sc.get('r')})")
    print(f"wrote {out}")
    return cal


def _style(ax):
    ax.set_facecolor(SURFACE)
    ax.grid(True, color="#e4e3df", linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#b9b8b2")
    ax.tick_params(colors=MUTED, labelsize=8)


def plot_fit(run_dir: Path, d: dict, linear: dict, names: list[str]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap

    blues = ListedColormap(plt.get_cmap("Blues")(np.linspace(0.3, 1.0, 256)))
    T, W = d["T"], d["W"]
    rows = 2 if max(d["axes"]) >= 3 else 1  # torques logged: a second row
    fig, axs = plt.subplots(rows, 3, figsize=(13, 3.9 * rows), facecolor=SURFACE, squeeze=False,
                            gridspec_kw={"hspace": 0.35, "wspace": 0.3})
    for ax in axs.flat:
        ax.set_visible(False)
    sc = None
    for j, i in enumerate(d["axes"]):
        ax = axs.flat[i]
        ax.set_visible(True)
        _style(ax)
        sc = ax.scatter(T, W[:, j], c=d["t_min"], cmap=blues, s=6, vmin=0.0)
        b, k = np.asarray(linear["coef"][names[j]])
        tt = np.array([T.min(), T.max()])
        ax.plot(tt, b + k * (tt - d["T_ref"]), color=ORANGE, linewidth=2, label=f"linear: {k:+.3f} {UNITS[i]}/C")
        ax.set_title(AXES[i], loc="left", fontsize=10, color=INK)
        ax.set_ylabel(f"since the zero ({UNITS[i]})", color=MUTED, fontsize=9)
        ax.set_xlabel("Tool-flange temperature (C)", color=MUTED, fontsize=9)
        ax.legend(loc="upper left", frameon=False, fontsize=8, labelcolor=INK)
    if sc is not None:
        cb = fig.colorbar(sc, ax=axs, pad=0.02, fraction=0.025)
        cb.set_label("Time (min)", color=MUTED, fontsize=9)
        cb.ax.tick_params(colors=MUTED, labelsize=8)
    fig.suptitle("Wrench against tool-flange temperature", x=0.07, ha="left", fontsize=12, color=INK)
    fig.savefig(run_dir / "calibration_fit.png", dpi=130, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)


def plot_candidates(run_dir: Path, d: dict, train: np.ndarray, pred: dict, selected: str) -> None:
    """Fz against the tool-flange temperature: the measurement, each model fitted on the first HOLDOUT of the
    run, and each model's error on the rest (the hold-out, which on a warm-up is the warmest temperatures)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    z = [AXES[i] for i in d["axes"]].index(Z)
    T, y = d["T"], d["W"][:, z]
    order = np.argsort(T, kind="stable")
    hold_lo, hold_hi = float(T[~train].min()), float(T[~train].max())
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(10, 8), sharex=True, facecolor=SURFACE,
                                 gridspec_kw={"hspace": 0.15, "height_ratios": [3, 2]})
    for ax in (a1, a2):
        _style(ax)
        ax.axvspan(hold_lo, hold_hi, color="#eeeeea", linewidth=0)
    a1.scatter(T[train], y[train], s=4, color="#b9b8b2", linewidths=0, label="measured (fitted)", zorder=4)
    a1.scatter(T[~train], y[~train], s=4, color=INK, linewidths=0, label="measured (hold-out)", zorder=4)
    for (m, p), col in zip(pred.items(), MODEL_COLORS, strict=False):
        lw = 2.4 if m == selected else 1.4
        a1.plot(T[order], p[order], color=col, linewidth=lw, label=m + (" (selected)" if m == selected else ""),
                zorder=5)
        a2.scatter(T[~train], y[~train] - p[~train], s=3, color=col, linewidths=0,
                   label=m + (" (selected)" if m == selected else ""))
    a2.axhline(0, color="#b9b8b2", linewidth=1)
    a1.annotate("hold-out: predicted, not fitted", (hold_lo, 1.0), xycoords=("data", "axes fraction"),
                xytext=(4, -12), textcoords="offset points", fontsize=8, color=MUTED)
    a1.set_title(f"Model candidates, {Z} against temperature: fitted on the first {HOLDOUT:.0%} of the run, "
                 "predicting the rest", loc="left", fontsize=11, color=INK)
    a1.set_ylabel(f"{Z} since the zero (N)", color=MUTED, fontsize=10)
    a2.set_ylabel(f"{Z} hold-out error (N)", color=MUTED, fontsize=10)
    a2.set_xlabel("Tool-flange temperature (C, 30 s trailing mean)", color=MUTED, fontsize=10)
    a1.legend(loc="upper left", frameon=False, fontsize=8, ncol=2, labelcolor=INK, markerscale=3)
    a2.legend(loc="lower left", frameon=False, fontsize=7, ncol=3, labelcolor=INK, markerscale=3)
    fig.savefig(run_dir / "calibration_candidates.png", dpi=130, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)



def plot_crossval(run_dir: Path, d: dict, fold: np.ndarray, oof: dict, cv: dict, names: list[str],
                  selected: str) -> None:
    """Blocked k-fold cross-validation, Fz against temperature: each model's out-of-fold prediction (every band
    predicted by the model fitted without it), its error, and the RMS of each held-out band."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    z = names.index(Z)
    T, y = d["T"], d["W"][:, z]
    k = int(fold.max()) + 1
    fig, (a1, a2, a3) = plt.subplots(3, 1, figsize=(10, 11), facecolor=SURFACE,
                                     gridspec_kw={"hspace": 0.3, "height_ratios": [3, 2, 2]})
    bands = [(float(T[fold == f].min()), float(T[fold == f].max())) for f in range(k)]
    for ax in (a1, a2):
        _style(ax)
        for f, (lo, hi) in enumerate(bands):
            if f % 2:
                ax.axvspan(lo, hi, color="#eeeeea", linewidth=0)
    a1.scatter(T, y, s=4, color=INK, linewidths=0, label="measured", zorder=4)
    for (m, p), col in zip(oof.items(), MODEL_COLORS, strict=False):
        lw = 2.4 if m == selected else 1.2
        lab = m + (" (selected)" if m == selected else "")
        for f in range(k):  # one segment per band: each is a separate fit, so do not join them
            sel = fold == f
            o = np.argsort(T[sel], kind="stable")
            a1.plot(T[sel][o], p[sel, z][o], color=col, linewidth=lw, label=lab if f == 0 else None, zorder=5)
        a2.scatter(T, y - p[:, z], s=3, color=col, linewidths=0, label=lab)
    for f, (lo, hi) in enumerate(bands):
        a1.annotate(f"band {f + 1}", ((lo + hi) / 2, 1.0), xycoords=("data", "axes fraction"), xytext=(0, -12),
                    textcoords="offset points", ha="center", fontsize=8, color=MUTED)
    a2.axhline(0, color="#b9b8b2", linewidth=1)
    a1.set_title(f"Blocked {k}-fold cross-validation, {Z}: each temperature band predicted by the model fitted on the others",
                 loc="left", fontsize=11, color=INK)
    a1.set_ylabel(f"{Z} since the zero (N)", color=MUTED, fontsize=10)
    a2.set_ylabel(f"{Z} out-of-fold error (N)", color=MUTED, fontsize=10)
    a2.set_xlabel("Tool-flange temperature (C, 30 s trailing mean)", color=MUTED, fontsize=10)
    a1.legend(loc="lower right", frameon=False, fontsize=8, ncol=2, labelcolor=INK, markerscale=3)
    a2.legend(loc="best", frameon=False, fontsize=7, ncol=3, labelcolor=INK, markerscale=3)

    _style(a3)
    models = list(cv)
    width = 0.8 / len(models)
    x = np.arange(k)
    for i, (m, col) in enumerate(zip(models, MODEL_COLORS, strict=False)):
        a3.bar(x + (i - (len(models) - 1) / 2) * width, cv[m]["fold_rms"][Z], width=width * 0.9, color=col,
               label=f"{m}: all {cv[m]['rms'][Z]:.2f} N" + (" (selected)" if m == selected else ""))
    a3.set_xticks(x, [f"band {f + 1}\n{lo:.1f}-{hi:.1f} C" for f, (lo, hi) in enumerate(bands)], fontsize=8)
    a3.set_ylabel(f"{Z} RMS of the held-out band (N)", color=MUTED, fontsize=10)
    a3.legend(loc="upper center", frameon=False, fontsize=7, ncol=3, labelcolor=INK)
    fig.savefig(run_dir / "calibration_crossval.png", dpi=130, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)



def plot_models(run_dir: Path, d: dict, candidates: dict, oof: dict, shown: list[str], names: list[str]) -> None:
    """The selected model and the best other one by cross-validation, per force axis against temperature: the fit
    on the whole run, its residual, and its blocked cross-validation (out-of-fold) error."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    axes_f = [a for a in ("Fx", "Fy", "Fz") if a in names]
    T = d["T"]
    order = np.argsort(T, kind="stable")
    colors = {m: MODEL_COLORS[list(MODELS).index(m) % len(MODEL_COLORS)] for m in shown}
    fig, axs = plt.subplots(3, len(axes_f), figsize=(5 * len(axes_f), 10), facecolor=SURFACE, sharex=True,
                            squeeze=False, gridspec_kw={"height_ratios": [3, 1.4, 1.4], "hspace": 0.12,
                                                        "wspace": 0.28})
    for j, ax_name in enumerate(axes_f):
        k = names.index(ax_name)
        y = d["W"][:, k]
        top, mid, bot = axs[0, j], axs[1, j], axs[2, j]
        for a in (top, mid, bot):
            _style(a)
        top.scatter(T, y, s=3, color="#b9b8b2", linewidths=0, label="measured (1 Hz)")
        for m in shown:
            p = predict(m, d, candidates[m]["_fitted"], names, with_intercept=True)[:, k]
            coef = " ".join(f"{v:+.3g}" for v in candidates[m]["coefficients"][ax_name])
            th = "" if candidates[m]["theta"] is None else f", theta {candidates[m]['theta']:+.3g}"
            top.plot(T[order], p[order], color=colors[m], linewidth=2, label=f"{m}: {coef}{th}")
            mid.scatter(T, y - p, s=2, color=colors[m], linewidths=0,
                        label=f"{m} rms {float(np.sqrt(np.mean((y - p) ** 2))):.3f} N")
            e = y - oof[m][:, k]
            bot.scatter(T, e, s=2, color=colors[m], linewidths=0,
                        label=f"{m} out-of-fold rms {float(np.sqrt(np.mean(e ** 2))):.3f} N")
        for a in (mid, bot):
            a.axhline(0, color="#b9b8b2", linewidth=1)
            a.legend(loc="best", frameon=False, fontsize=7, markerscale=4, labelcolor=INK)
        top.set_title(ax_name, loc="left", fontsize=11, color=INK)
        top.legend(loc="best", frameon=False, fontsize=7, markerscale=4, labelcolor=INK)
        if j == 0:
            top.set_ylabel("since the zero (N)", color=MUTED, fontsize=10)
            mid.set_ylabel("fit residual (N)", color=MUTED, fontsize=10)
            bot.set_ylabel("cross-validation error (N)", color=MUTED, fontsize=10)
        bot.set_xlabel("Tool-flange temperature (C, 30 s trailing mean)", color=MUTED, fontsize=10)
    fig.suptitle(f"{' and '.join(shown)} against temperature ({T.min():.1f}-{T.max():.1f} C): the fit on the whole "
                 f"run, its residual, and the blocked {CV_FOLDS}-fold out-of-fold error", x=0.08, ha="left",
                 fontsize=11, color=INK)
    fig.savefig(run_dir / "calibration_models.png", dpi=130, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(Path(sys.argv[1]).resolve())
