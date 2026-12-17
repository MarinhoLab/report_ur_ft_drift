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
Temperature and raw-sensor analysis of one drift-at-rest run: reads
RUN_DIR/drift_aux.csv, the 1 Hz log of the UR3e's tool-flange and joint
temperatures (sas::URTemperatureClient), its raw F/T reading (RTDE ft_raw_wrench,
sas::ForceSensorClient on <prefix>/raw) and its compensated TCP force (the
estimate the controller zeroes; <prefix>), and writes, over the recording of
wrench.csv:

  support_table.csv / .md   one row per minute: tool and joint temperatures (C),
                            the compensated force since the zero and the raw force's
                            change since the start (N), and each one's drift over that
                            minute - the table for a report to the robot's support
  temperature.png           tool-flange and joint temperatures over the run
  drift_vs_temperature.png  compensated Fz (and the raw Fz change) against the
                            tool-flange temperature
  raw_vs_compensated.png    per axis, the compensated force and the raw force's
                            change over the run

and returns the numbers results.yaml carries (analyze_drift.py calls it).
The raw reading's absolute values are not newtons at the flange (Fz ~ 2.5e4 at
rest on a UR3e): only its changes are compared.

usage: analyze_temperature.py RUN_DIR
"""

import sys
from pathlib import Path

import numpy as np

AXES = ("Fx", "Fy", "Fz")
JOINTS = ("base", "shoulder", "elbow", "wrist 1", "wrist 2", "wrist 3")
# reference palette (analyze_drift.py): categorical slots 1-3 for the axes, slots 1-6 for the joints
COLORS = ("#2a78d6", "#eb6834", "#1baf7a")
JOINT_COLORS = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300")
INK, MUTED, SURFACE = "#0b0b0b", "#52514e", "#fcfcfb"


def load(run_dir: Path):
    aux = run_dir / "drift_aux.csv"
    if not aux.is_file():
        return None
    with np.errstate(all="ignore"):
        a = np.genfromtxt(aux, delimiter=",", names=True)
    if a.size < 10:
        return None
    w = np.genfromtxt(run_dir / "wrench.csv", delimiter=",", skip_header=1) if (run_dir / "wrench.csv").is_file() else None
    if w is not None and w.ndim == 2 and len(w):  # the recording's window
        a = a[(a["wall"] >= w[0, 0]) & (a["wall"] <= w[-1, 0])]
        t0 = w[0, 0]
    else:
        t0 = a["wall"][0]
    a = a[np.isfinite(a["tool_c"]) & np.isfinite(a["raw_fz"]) & np.isfinite(a["tcp_fz"])]  # held: NaN (mask_stalls.py)
    if a.size < 10:
        return None
    t_min = (a["wall"] - t0) / 60.0
    tool = a["tool_c"]
    joints = np.column_stack([a[f"j{i}_c"] for i in range(6)])
    raw = np.column_stack([a["raw_fx"], a["raw_fy"], a["raw_fz"]])
    tcp = np.column_stack([a["tcp_fx"], a["tcp_fy"], a["tcp_fz"]])
    return t_min, tool, joints, raw - raw[0], tcp


def per_minute(t_min, tool, joints, raw_d, tcp):
    rows = []
    for k in range(int(np.floor(t_min[-1] + 0.02))):
        sel = (t_min >= k) & (t_min < k + 1)
        if sel.sum() < 5:
            continue
        rows.append([k + 1, np.median(tool[sel]), *np.median(joints[sel], axis=0),
                     *np.median(tcp[sel], axis=0), *np.median(raw_d[sel], axis=0)])
    m = np.array(rows)
    d = np.vstack([np.full(m.shape[1] - 1, np.nan), np.diff(m[:, 1:], axis=0)]) if len(m) else m
    return m, d


def write_table(run_dir: Path, m: np.ndarray, d: np.ndarray) -> None:
    head = ("minute,tool_c," + ",".join(f"j{i}_c" for i in range(6))
            + ",tcp_fx_n,tcp_fy_n,tcp_fz_n,raw_dfx,raw_dfy,raw_dfz"
            + ",tcp_fz_drift_n_per_min,raw_fz_drift_per_min,tool_c_per_min")
    with open(run_dir / "support_table.csv", "w") as f:
        f.write(head + "\n")
        f.writelines(
            f"{int(r[0])}," + ",".join(f"{v:.3f}" for v in r[1:]) + ","
            + ",".join("" if np.isnan(v) else f"{v:+.3f}" for v in (dr[9], dr[12], dr[0])) + "\n"
            for r, dr in zip(m, d, strict=True)
        )
    md = [("| min | tool C | joints C (base..wrist 3) | compensated F (N) Fx / Fy / Fz | raw F change Fx / Fy / Fz "
           "| compensated Fz drift (N/min) | raw Fz drift (/min) |"),
          "|---:|---:|---|---|---|---:|---:|"]
    for r, dr in zip(m, d, strict=True):
        md.append(
            f"| {int(r[0])} | {r[1]:.2f} | {' / '.join(f'{v:.1f}' for v in r[2:8])} "
            f"| {r[8]:+.2f} / {r[9]:+.2f} / {r[10]:+.2f} | {r[11]:+.2f} / {r[12]:+.2f} / {r[13]:+.2f} "
            f"| {'' if np.isnan(dr[9]) else f'{dr[9]:+.2f}'} | {'' if np.isnan(dr[12]) else f'{dr[12]:+.2f}'} |")
    (run_dir / "support_table.md").write_text("\n".join(md) + "\n")


def _style(ax):
    ax.set_facecolor(SURFACE)
    ax.grid(True, color="#e4e3df", linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#b9b8b2")
    ax.tick_params(colors=MUTED, labelsize=9)


def plots(run_dir, t_min, tool, joints, raw_d, tcp, m):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # temperatures
    fig, ax = plt.subplots(figsize=(10, 5), facecolor=SURFACE)
    _style(ax)
    for i, (name, col) in enumerate(zip(JOINTS, JOINT_COLORS, strict=True)):
        ax.plot(t_min, joints[:, i], color=col, linewidth=1.6, label=name)
    ax.plot(t_min, tool, color=INK, linewidth=2.2, label="tool flange")
    # end labels, pushed apart where the lines end close together (e.g. the flange and wrist 1)
    ends = [(float(joints[-1, i]), name, "normal") for i, name in enumerate(JOINTS)]
    ends.append((float(tool[-1]), "tool flange", "bold"))
    ends.sort()
    lo, hi = min(e[0] for e in ends), max(e[0] for e in ends)
    gap = max(hi - lo, 1.0) * 0.045  # minimum spacing, in C
    ys = [ends[0][0]]
    for y, _, _ in ends[1:]:
        ys.append(max(y, ys[-1] + gap))
    for (y, name, weight), y_label in zip(ends, ys, strict=True):
        ax.annotate(name, (t_min[-1], y), xytext=(t_min[-1] * 1.01, y_label), textcoords="data",
                    va="center", fontsize=8, color=INK, fontweight=weight)
    ax.set_title("Temperatures", loc="left", fontsize=11, color=INK)
    ax.set_ylabel("Temperature (C)", color=MUTED, fontsize=10)
    ax.set_xlabel("Time (min)", color=MUTED, fontsize=10)
    ax.legend(loc="upper left", frameon=False, fontsize=8, ncol=4, labelcolor=INK)
    ax.set_xlim(0, t_min[-1] * 1.1)
    fig.savefig(run_dir / "temperature.png", dpi=130, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)

    # drift against temperature
    fig, ax = plt.subplots(figsize=(8, 6), facecolor=SURFACE)
    _style(ax)
    # the temperatures come in 0.0625 C steps: per-minute medians for the lines
    from matplotlib.colors import ListedColormap

    blues = ListedColormap(plt.get_cmap("Blues")(np.linspace(0.3, 1.0, 256)))  # no near-white start
    sc = ax.scatter(tool, tcp[:, 2], c=t_min, cmap=blues, vmin=0.0, s=10, label="compensated Fz (1 Hz)")
    if len(m):
        ax.plot(m[:, 1], m[:, 10], "o-", color=COLORS[0], markersize=7, linewidth=1.4, markeredgecolor=SURFACE,
                markeredgewidth=1.5, label="compensated Fz, per-minute median")
        ax.plot(m[:, 1], -m[:, 13], "s--", color=COLORS[1], markersize=6, linewidth=1.4, markeredgecolor=SURFACE,
                markeredgewidth=1.5, label="raw Fz change, per-minute median (sign flipped)")
    cb = fig.colorbar(sc, ax=ax, pad=0.02)
    cb.set_label("Time (min)", color=MUTED, fontsize=9)
    cb.ax.tick_params(colors=MUTED, labelsize=8)
    ax.set_title("Drift against tool-flange temperature", loc="left", fontsize=11, color=INK)
    ax.set_xlabel("Tool-flange temperature (C)", color=MUTED, fontsize=10)
    ax.set_ylabel("Fz since the zero (N)", color=MUTED, fontsize=10)
    ax.legend(loc="upper left", frameon=False, fontsize=8, labelcolor=INK)
    fig.savefig(run_dir / "drift_vs_temperature.png", dpi=130, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)

    # raw against compensated, per axis
    fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True, facecolor=SURFACE,
                             gridspec_kw={"hspace": 0.15})
    for i, (ax, name) in enumerate(zip(axes, AXES, strict=True)):
        _style(ax)
        ax.plot(t_min, tcp[:, i], color=COLORS[0], linewidth=1.6, label="compensated")
        ax.plot(t_min, raw_d[:, i], color=COLORS[1], linewidth=1.6, label="raw (change since start)")
        ax.set_ylabel(name, color=MUTED, fontsize=10)
        ax.axhline(0, color="#b9b8b2", linewidth=1)
    axes[0].legend(loc="upper left", frameon=False, fontsize=8, ncol=2, labelcolor=INK)
    axes[0].set_title("Raw and compensated force", loc="left", fontsize=11, color=INK)
    axes[-1].set_xlabel("Time (min)", color=MUTED, fontsize=10)
    fig.savefig(run_dir / "raw_vs_compensated.png", dpi=130, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)


def main(run_dir: Path) -> dict | None:
    """Write the support table and figures; return the summary for results.yaml (None: no aux log)."""
    data = load(run_dir)
    if data is None:
        return None
    t_min, tool, joints, raw_d, tcp = data
    m, d = per_minute(t_min, tool, joints, raw_d, tcp)
    write_table(run_dir, m, d)
    plots(run_dir, t_min, tool, joints, raw_d, tcp, m)

    def slope(y):
        return float(np.polyfit(t_min, y, 1)[0]) if len(t_min) > 2 else float("nan")

    span = float(tool.max() - tool.min())
    corr = float(np.corrcoef(tool, tcp[:, 2])[0, 1]) if span > 0 and tcp[:, 2].std() > 0 else float("nan")
    return {
        "samples_1hz": len(t_min),
        "tool_c": {"start": round(float(tool[0]), 3), "end": round(float(tool[-1]), 3),
                   "slope_c_per_min": round(slope(tool), 4)},
        "joints_c_start": [round(float(v), 2) for v in joints[0]],
        "joints_c_end": [round(float(v), 2) for v in joints[-1]],
        "compensated_fz_slope_n_per_min": round(slope(tcp[:, 2]), 4),
        "raw_fz_change_slope_per_min": round(slope(raw_d[:, 2]), 4),
        "compensated_fz_per_tool_c": (round(float(np.polyfit(tool, tcp[:, 2], 1)[0]), 3) if span > 0.5 else None),
        "correlation_tool_c_vs_compensated_fz": round(corr, 4),
        "raw_units_note": "raw values are not N at the flange; only their changes are compared",
        "files": ["support_table.csv", "support_table.md", "temperature.png", "drift_vs_temperature.png",
                  "raw_vs_compensated.png"],
    }


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    out = main(Path(sys.argv[1]).resolve())
    print(out if out is not None else "no drift_aux.csv")
