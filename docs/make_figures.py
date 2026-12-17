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
The figures of the project page (docs/static/figures/fig*.png) from the trial folders: figures 1 to 4 from the first
robot's trials, figures 5 to 7 when a second robot's trials are given with --other, figure 8 when there are at least two
of those, figure 9 its cross-validation.

usage: make_figures.py T1_DIR T2_DIR [T3_DIR ...] [--other R2_T1_DIR ...]
       (the first robot's trials in order, then --other and a second robot's trials)
       make_figures.py --other R2_T1_DIR ...   (figures 6 to 9 only; figure 5 needs both robots' trials)
"""

import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "analysis" / "report_ur_ft_drift"))
import calibrate_temperature as cal  # noqa: E402
import compare_raw_sessions as cmp  # noqa: E402

OUT = HERE / "static" / "figures"
GREEN, PURPLE, GREY, INK = "#1baf7a", "#8e5bd0", "#9a9993", "#0b0b0b"
# one hue per robot in every figure, one shade per trial; the models use green, purple, grey and ink
ROBOT_COLORS = {"R1": ("#7f1d1d", "#dc2626", "#f59a9a"), "R2": ("#12356b", "#2a78d6", "#8dbdf0")}
PAIR_STYLES = ("o-", "s--", "^:")
plt.rcParams.update({
    "font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": "#e8e7e3", "grid.linewidth": 0.8, "axes.edgecolor": "#8a8984", "axes.labelcolor": INK,
    "xtick.color": "#52514e", "ytick.color": "#52514e", "legend.frameon": False, "legend.fontsize": 9,
    "savefig.dpi": 160, "savefig.bbox": "tight",
})


def save(fig, name):
    fig.savefig(OUT / name)
    plt.close(fig)


def fz_index(d, raw=False):
    return [cal.AXES[i] for i in (d["raw_axes"] if raw else d["axes"])].index("Fz")


def fig_temperatures(a, name="fig1_temperatures.png", robot="R1"):
    aux = np.genfromtxt(a / "drift_aux.csv", delimiter=",", names=True)
    aux = aux[np.isfinite(aux["tool_c"])]  # held readings are NaN (mask_stalls.py)
    t = (aux["wall"] - aux["wall"][0]) / 60.0
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    for i in range(6):  # 30 s trailing mean, as in the analysis (the thermometers step in 0.0625-0.25 °C)
        ax.plot(t, cal.trailing_mean(aux["wall"], aux[f"j{i}_c"]), color=GREY, lw=1)
    ax.plot(t, cal.trailing_mean(aux["wall"], aux["tool_c"]), color=ROBOT_COLORS[robot][1], lw=2, label="tool flange")
    ax.plot([], [], color=GREY, lw=1, label="joints")
    ax.set_xlabel("time (min)")
    ax.set_ylabel("temperature (°C)")
    ax.legend(loc="upper left")
    save(fig, name)


MODEL_NAMES = {"linear_T": "linear", "lag_T": "lag", "exp_T": "exponential", "poly2_T": "quadratic", "poly3_T": "cubic"}


def fig_force_vs_temperature(d, c, name="fig2_force_vs_temperature.png", robot="R1"):
    """Raw Fz against the tool-flange temperature, with the model selected for the raw reading."""
    z = fz_index(d, raw=True)
    model = c["raw"]["selected"]
    m = c["raw"]["candidates"][model]
    names = [cal.AXES[i] for i in d["raw_axes"] if cal.AXES[i] in m["coefficients"]]
    fitted = {"theta": m["theta"], "coef": {a: [m["intercepts"][a], *m["coefficients"][a]] for a in names}}
    p = cal.predict(model, d, fitted, names, with_intercept=True)[:, names.index("Fz")]
    o = np.argsort(d["T"])
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    ax.plot(d["T"], d["R"][:, z], ".", color=ROBOT_COLORS[robot][1], ms=2, alpha=0.5, label="measured")
    ax.plot(d["T"][o], p[o], color=INK, lw=1.5, label=f"{MODEL_NAMES.get(model, model)} fit")
    ax.set_xlabel("tool-flange temperature (°C)")
    ax.set_ylabel("raw $F_z$ (N)")
    ax.ticklabel_format(axis="y", useOffset=False)
    ax.legend(loc="upper right", markerscale=6)
    save(fig, name)


def fig_crossval(c, name="fig3_crossvalidation.png"):
    """Cross-validation error of the raw-reading models per held-out temperature band."""
    bands = c["cross_validation"]["folds_tool_c"]
    cv = c["raw"]["cross_validation"]
    models = [("linear_T", "linear", GREY), ("exp_T", "exponential", GREEN), ("poly2_T", "quadratic", INK),
              ("poly3_T", "cubic", PURPLE)]
    x = np.arange(len(bands))
    w = 0.2
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    for k, (m, label, col) in enumerate(models):
        ax.bar(x + (k - 1.5) * w, cv[m]["fold_rms"]["Fz"], w * 0.9, color=col, label=label)
    ax.set_xticks(x, [f"{lo:.1f}–{hi:.1f}" for lo, hi in bands])
    ax.set_xlabel("held-out band, tool-flange temperature (°C)")
    ax.set_ylabel("raw $F_z$ rms error (N)")
    ax.set_ylim(0, 1.25 * max(max(cv[m]["fold_rms"]["Fz"]) for m, _, _ in models))
    ax.legend(ncol=4, loc="upper center")
    ax.grid(axis="x", visible=False)
    save(fig, name)


def band_difference(a, b, skip_min):
    sa, sb = a["t_min"] >= skip_min, b["t_min"] >= skip_min
    lo = max(a["T"][sa].min(), b["T"][sb].min())
    hi = min(a["T"][sa].max(), b["T"][sb].max())
    edges = np.arange(np.floor(lo * 4) / 4, hi + 0.25, 0.25)
    ma, _, _ = cmp.binned(a["T"][sa], a["R"][sa], edges)
    mb, _, _ = cmp.binned(b["T"][sb], b["R"][sb], edges)
    ok = np.isfinite(ma[:, 0]) & np.isfinite(mb[:, 0])
    z = fz_index(a, raw=True)
    return 0.5 * (edges[:-1] + edges[1:])[ok], (mb - ma)[ok, z]


def fig_trials(runs, robot="R1", name="fig4_trials.png"):
    """Left: raw Fz of every trial against temperature. Right: the difference of every pair at equal temperature,
    each trial's first 5 min removed."""
    colors = ROBOT_COLORS[robot]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.4), gridspec_kw={"wspace": 0.3})
    for k, d in enumerate(runs):
        z = fz_index(d, raw=True)
        ax1.plot(d["T"], d["R"][:, z], ".", color=colors[k % len(colors)], ms=2, label=f"{robot}-T{k + 1}")
    ax1.set_xlabel("tool-flange temperature (°C)")
    ax1.set_ylabel("raw $F_z$ (N)")
    ax1.ticklabel_format(axis="y", useOffset=False)
    ax1.legend(markerscale=6)
    ax2.axhline(0, color="#8a8984", lw=0.8)
    k = 0
    for i in range(len(runs)):
        for j in range(i + 1, len(runs)):
            t, dz = band_difference(runs[i], runs[j], 5.0)
            ax2.plot(t, dz, PAIR_STYLES[k % 3], color=colors[k % 3], ms=3, lw=1,
                     label=f"{robot}-T{j + 1} − {robot}-T{i + 1}")
            k += 1
    ax2.set_xlabel("tool-flange temperature (°C)")
    ax2.set_ylabel("difference, raw $F_z$ (N)")
    ax2.legend(loc="best")
    save(fig, name)


def fig_robots(trials, ref_c=22.0):
    """Raw Fz of every trial relative to its own value at ref_c (the 0.25 °C band starting there), against the
    tool-flange temperature: compares how the reading changes with temperature across robots, whose absolute raw
    readings are not comparable (other sensor, other payload). trials: list of (label, run, colour, style)."""
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    for label, d, col, style in trials:
        z = fz_index(d, raw=True)
        ref = np.median(d["R"][(d["T"] >= ref_c) & (d["T"] < ref_c + 0.25), z])
        ax.plot(d["T"], d["R"][:, z] - ref, style, color=col, ms=2, label=label)
    ax.axvline(ref_c, color="#8a8984", lw=0.8)
    ax.set_xlabel("tool-flange temperature (°C)")
    ax.set_ylabel(f"raw $F_z$ − raw $F_z$({ref_c:g} °C) (N)")
    ax.legend(markerscale=6)
    save(fig, "fig5_robots.png")


def main(dirs: list[Path], other: list[Path] | None = None) -> None:
    """dirs: the trials of the first robot, in order (figures 1-4); other: trials of a second robot (figures 5-9)."""
    import yaml

    OUT.mkdir(parents=True, exist_ok=True)
    runs = [cal.load_run(d) for d in dirs]
    if runs:
        c = yaml.safe_load((dirs[0] / "temperature_calibration.yaml").read_text())
        fig_temperatures(dirs[0])
        fig_force_vs_temperature(runs[0], c)
        fig_crossval(c)
        fig_trials(runs)
    if other:
        trials = [(f"R1-T{k + 1}", d, ROBOT_COLORS["R1"][k % 3], ".") for k, d in enumerate(runs)]
        runs2 = [cal.load_run(d) for d in other]
        trials += [(f"R2-T{k + 1}", d, ROBOT_COLORS["R2"][k % 3], ".") for k, d in enumerate(runs2)]
        if runs:
            fig_robots(trials)
        c2 = yaml.safe_load((other[0] / "temperature_calibration.yaml").read_text())
        fig_temperatures(other[0], "fig6_r2_temperatures.png", "R2")
        fig_force_vs_temperature(runs2[0], c2, "fig7_r2_force_vs_temperature.png", "R2")
        fig_crossval(c2, "fig9_r2_crossvalidation.png")
        if len(runs2) > 1:
            fig_trials(runs2, "R2", "fig8_r2_trials.png")


if __name__ == "__main__":
    args = sys.argv[1:]
    if "--other" in args:
        k = args.index("--other")
        first, other = args[:k], args[k + 1:]
    else:
        first, other = args, []
    if len(first) < 2 and not (other and not first):
        sys.exit(__doc__)
    main([Path(a) for a in first], [Path(a) for a in other])
