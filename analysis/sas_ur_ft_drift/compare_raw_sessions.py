#!/usr/bin/env python3
# Copyright (c) 2026 Murilo Marques Marinho
#
#    This file is part of sas_ur_ft_drift.
#
#    sas_ur_ft_drift is free software: you can redistribute it and/or modify
#    it under the terms of the GNU Lesser General Public License as published by
#    the Free Software Foundation, either version 3 of the License, or
#    (at your option) any later version.
#
#    sas_ur_ft_drift is distributed in the hope that it will be useful,
#    but WITHOUT ANY WARRANTY; without even the implied warranty of
#    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
#    GNU Lesser General Public License for more details.
#
#    You should have received a copy of the GNU Lesser General Public License
#    along with sas_ur_ft_drift.  If not, see <https://www.gnu.org/licenses/>.
#
# ################################################################
#
#   Author: Murilo M. Marinho
#
# ################################################################
"""
Repeatability of the raw F/T reading against temperature, across two sessions.

The question: with nothing changed on the system (same tool, same pose, nothing
touching it), does the UR3e's raw F/T reading (RTDE ft_raw_wrench, untouched by
the zero) read the same at the same tool-flange temperature in two separate
sessions - a power cycle apart? No model: the temperatures both runs went through
are cut into bins (--bin, 0.25 C), each run's raw reading is reduced to its
median per bin, and the two medians are compared bin by bin.

  raw_repeatability.yaml  per axis: the difference B - A at the same temperature
                          (median over the bins, largest, rms), each run's spread
                          within a bin (its own noise floor), each run's slope per C
                          over the common range, and for the forces the verdict
                          against the sensor's +-2 N precision
  raw_repeatability.csv   per bin: the temperature, each run's median per axis, the
                          difference and the samples behind each
  raw_repeatability.png   per force axis: both runs' raw reading against temperature
                          (1 Hz and bin medians), and the difference per bin against
                          the +-2 N band

Temperatures are the tool flange's, averaged over the trailing 30 s (as in the
calibration). Raw units: Fz ~ N with the sign flipped; Fx, Fy ~ N in the sensor's
frame; torques ~ N m (reported, no verdict).

usage: compare_raw_sessions.py RUN_A RUN_B [--out DIR] [--bin 0.25]
       (A the earlier run - the morning; --out defaults to RUN_B)
exit: 0 repeatable on every force axis, 1 not, 2 could not compare (no raw log,
no common temperature range)
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
import calibrate_temperature as cal_mod  # noqa: E402

PRECISION_N = 2.0  # the sensor's stated force precision: the repeatability criterion for Fx, Fy, Fz
MIN_SAMPLES = 20  # samples (1 Hz) a run needs in a bin for the bin to count
INK, MUTED, SURFACE = cal_mod.INK, cal_mod.MUTED, cal_mod.SURFACE
COLOR_A, COLOR_B = "#2a78d6", "#eb6834"


def load(run_dir: Path) -> dict:
    d = cal_mod.load_run(run_dir)
    if d["R"] is None:
        raise ValueError(f"{run_dir}: no raw F/T reading in drift_aux.csv")
    return {"name": run_dir.name, "T": d["T"], "R": d["R"],
            "axes": [cal_mod.AXES[i] for i in d["raw_axes"]]}


def binned(T: np.ndarray, R: np.ndarray, edges: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per bin: the median of every column, the samples, the median absolute deviation (spread)."""
    k = np.digitize(T, edges) - 1
    nb = len(edges) - 1
    med = np.full((nb, R.shape[1]), np.nan)
    mad = np.full((nb, R.shape[1]), np.nan)
    n = np.zeros(nb, int)
    for b in range(nb):
        sel = k == b
        n[b] = int(sel.sum())
        if n[b] >= MIN_SAMPLES:
            med[b] = np.median(R[sel], axis=0)
            mad[b] = 1.4826 * np.median(np.abs(R[sel] - med[b]), axis=0)  # ~ standard deviation
    return med, n, mad


def main(a_dir: Path, b_dir: Path, out: Path, bin_c: float) -> int:
    A, B = load(a_dir), load(b_dir)
    axes = [ax for ax in A["axes"] if ax in B["axes"]]
    ia = [A["axes"].index(ax) for ax in axes]
    ib = [B["axes"].index(ax) for ax in axes]
    RA, RB = A["R"][:, ia], B["R"][:, ib]

    lo, hi = max(A["T"].min(), B["T"].min()), min(A["T"].max(), B["T"].max())
    result = {
        "question": ("with nothing changed, does the raw F/T reading read the same at the same tool-flange "
                     "temperature in two sessions?"),
        "run_a": str(a_dir.resolve()), "run_b": str(b_dir.resolve()),
        "temperature_c": {"run_a": [round(float(A["T"].min()), 3), round(float(A["T"].max()), 3)],
                          "run_b": [round(float(B["T"].min()), 3), round(float(B["T"].max()), 3)],
                          "common": [round(float(lo), 3), round(float(hi), 3)] if hi > lo else None},
        "bin_c": bin_c,
        "produced_by": {"script": Path(__file__).name, "at": time.strftime("%Y-%m-%d %H:%M:%S %Z")},
    }
    print(f"A {A['name']}: {A['T'].min():.2f}..{A['T'].max():.2f} C    "
          f"B {B['name']}: {B['T'].min():.2f}..{B['T'].max():.2f} C")

    edges = np.arange(np.floor(lo / bin_c) * bin_c, hi + bin_c, bin_c) if hi - lo >= bin_c else np.array([])
    if len(edges) >= 2:
        ma, na, sa = binned(A["T"], RA, edges)
        mb, nb, sb = binned(B["T"], RB, edges)
        ok = np.isfinite(ma[:, 0]) & np.isfinite(mb[:, 0])
    else:
        ok = np.array([], bool)
    if ok.sum() < 2:
        result["verdict"] = "not compared: under two common temperature bins with enough samples in both runs"
        print(result["verdict"])
        (out / "raw_repeatability.yaml").write_text(yaml.safe_dump(result, sort_keys=False))
        return 2

    centres = 0.5 * (edges[:-1] + edges[1:])
    diff = mb - ma
    per_axis, verdict_axes = {}, []
    in_common = lambda T: (T >= lo) & (T <= hi)  # noqa: E731
    ca, cb = in_common(A["T"]), in_common(B["T"])
    for j, ax in enumerate(axes):
        dj = diff[ok, j]
        entry = {
            "difference_b_minus_a": {"median": round(float(np.median(dj)), 4),
                                     "largest_abs": round(float(np.max(np.abs(dj))), 4),
                                     "rms": round(float(np.sqrt(np.mean(dj**2))), 4)},
            "spread_within_bin": {"run_a": round(float(np.nanmedian(sa[ok, j])), 4),
                                  "run_b": round(float(np.nanmedian(sb[ok, j])), 4)},
            "slope_per_c": {"run_a": round(float(np.polyfit(A["T"][ca], RA[ca, j], 1)[0]), 4),
                            "run_b": round(float(np.polyfit(B["T"][cb], RB[cb, j], 1)[0]), 4)},
        }
        if ax in ("Fx", "Fy", "Fz"):
            entry["repeatable"] = bool(np.max(np.abs(dj)) <= PRECISION_N)
            verdict_axes.append(entry["repeatable"])
        per_axis[ax] = entry
    result["bins_compared"] = int(ok.sum())
    result["criterion"] = (f"forces: every common bin's B - A within +-{PRECISION_N:g} (the sensor's precision, "
                           "raw units ~ N); torques reported only")
    result["repeatable"] = bool(all(verdict_axes))
    result["axes"] = per_axis
    (out / "raw_repeatability.yaml").write_text(yaml.safe_dump(result, sort_keys=False))

    with open(out / "raw_repeatability.csv", "w") as f:
        f.write("tool_c," + ",".join(f"a_{x},b_{x},b_minus_a_{x}" for x in axes) + ",samples_a,samples_b\n")
        for b in np.flatnonzero(ok):
            f.write(f"{centres[b]:.3f}," + ",".join(f"{ma[b, j]:.4f},{mb[b, j]:.4f},{diff[b, j]:+.4f}"
                                                   for j in range(len(axes))) + f",{na[b]},{nb[b]}\n")

    print(f"common range {lo:.2f}..{hi:.2f} C, {ok.sum()} bins of {bin_c:g} C")
    print("  axis   B-A median  B-A largest  spread A/B      slope/C A / B")
    for ax, e in per_axis.items():
        d, s, k = e["difference_b_minus_a"], e["spread_within_bin"], e["slope_per_c"]
        tag = "" if "repeatable" not in e else ("  repeatable" if e["repeatable"] else "  NOT repeatable")
        print(f"  {ax:4s}  {d['median']:+10.3f}  {d['largest_abs']:11.3f}  {s['run_a']:6.3f}/{s['run_b']:<6.3f}"
              f"  {k['run_a']:+7.3f} / {k['run_b']:+7.3f}{tag}")
    print(f"raw reading repeatable at the same temperature (forces within +-{PRECISION_N:g}): "
          f"{'YES' if result['repeatable'] else 'NO'}")

    plot(out, A, B, RA, RB, axes, centres, ma, mb, diff, ok, lo, hi)
    print(f"wrote {out / 'raw_repeatability.yaml'}")
    return 0 if result["repeatable"] else 1


def plot(out, A, B, RA, RB, axes, centres, ma, mb, diff, ok, lo, hi) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    forces = [ax for ax in ("Fx", "Fy", "Fz") if ax in axes]
    fig, grid = plt.subplots(len(forces), 2, figsize=(12, 3.4 * len(forces)), facecolor=SURFACE,
                             gridspec_kw={"width_ratios": [3, 2], "hspace": 0.3, "wspace": 0.25}, squeeze=False)
    for r, ax_name in enumerate(forces):
        j = axes.index(ax_name)
        left, right = grid[r]
        for p in (left, right):
            cal_mod._style(p)
        left.axvspan(lo, hi, color="#e4e3df", alpha=0.5, linewidth=0)
        left.scatter(A["T"], RA[:, j], s=3, color=COLOR_A, alpha=0.25, linewidths=0)
        left.scatter(B["T"], RB[:, j], s=3, color=COLOR_B, alpha=0.25, linewidths=0)
        left.plot(centres[ok], ma[ok, j], "o-", color=COLOR_A, markersize=5, label=f"A {A['name']}")
        left.plot(centres[ok], mb[ok, j], "s-", color=COLOR_B, markersize=5, label=f"B {B['name']}")
        left.set_ylabel(f"raw {ax_name}", color=MUTED, fontsize=10)
        left.ticklabel_format(axis="y", useOffset=False)
        right.axhspan(-PRECISION_N, PRECISION_N, color="#e4e3df", alpha=0.7, linewidth=0)
        right.axhline(0, color="#b9b8b2", linewidth=1)
        right.plot(centres[ok], diff[ok, j], "o-", color=INK, markersize=5)
        right.set_ylabel(f"B - A, {ax_name}", color=MUTED, fontsize=10)
        span = max(PRECISION_N * 1.5, float(np.max(np.abs(diff[ok, j]))) * 1.2)
        right.set_ylim(-span, span)
        if r == 0:
            left.set_title("Raw reading against temperature (shaded: both runs)", loc="left", fontsize=11, color=INK)
            right.set_title(f"Difference at the same temperature (band +-{PRECISION_N:g})", loc="left",
                            fontsize=11, color=INK)
            left.legend(loc="best", frameon=False, fontsize=8, labelcolor=INK)
    grid[-1][0].set_xlabel("Tool-flange temperature (C)", color=MUTED, fontsize=10)
    grid[-1][1].set_xlabel("Tool-flange temperature (C)", color=MUTED, fontsize=10)
    fig.savefig(out / "raw_repeatability.png", dpi=130, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[2], formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("run_a", type=Path, help="the earlier run (the morning)")
    ap.add_argument("run_b", type=Path, help="the later run (the afternoon)")
    ap.add_argument("--out", type=Path, default=None, help="where to write (default: RUN_B)")
    ap.add_argument("--bin", type=float, default=0.25, help="temperature bin, C")
    args = ap.parse_args()
    try:
        sys.exit(main(args.run_a, args.run_b, args.out or args.run_b, args.bin))
    except (FileNotFoundError, ValueError) as exc:
        print(f"could not compare: {exc}", file=sys.stderr)
        sys.exit(2)
