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
Analysis of one session at rest (recorder/ft_drift_recorder.py): reads RUN_DIR/wrench.csv
(wall, fx, fy, fz, mx, my, mz, age; the embedded estimate, base frame, zeroed on
the robot at t = 0 unless the run says otherwise) and writes

  per_minute.csv          per whole minute: median Fx, Fy, Fz, |F| (N) and the
                          drift of each over that minute (N/min: this minute's
                          median minus the previous one's)
  results.yaml            the run in one file, failed runs included: its outcome
                          (status, the failure's stage/kind/message, incidents,
                          the driver log's safety/link/fault lines), its conditions (run.json, the zero's
                          before/after wrench from zero.log, the recording's own
                          start/end) and its results - samples, rate, reading age,
                          1-s noise, start/end offsets, the per-axis drift rate as a
                          least-squares slope over the per-minute medians and as
                          the gate metric (median of the last 3 min minus the
                          first 3, per minute), the largest single-minute change,
                          and the gate check against 0.5 N/min
  drift_per_minute.png    top: the force since the zero (1-s medians, per-minute
                          medians marked); bottom: the drift of each minute, with
                          the +-0.5 N/min gate

usage: analyze_drift.py RUN_DIR      (exit 0 gate passed, 1 gate failed, 2 run failed / no data)
"""

import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_temperature

GATE = 0.5  # N/min: the at-rest drift limit
AXES = ("Fx", "Fy", "Fz")
# reference categorical slots 1-3 (dataviz palette, validated light); |F| in ink
COLORS = ("#2a78d6", "#eb6834", "#1baf7a")
INK, MUTED, SURFACE = "#0b0b0b", "#52514e", "#fcfcfb"


def per_minute(t_min: np.ndarray, F: np.ndarray):
    n = int(np.floor(t_min[-1] + 0.02))  # a last minute recorded to within ~1 s counts
    rows = []
    for k in range(n):
        sel = (t_min >= k) & (t_min < k + 1)
        if sel.sum() < 10:
            continue
        med = np.median(F[sel], axis=0)
        rows.append((k + 1, *med, float(np.median(np.linalg.norm(F[sel], axis=1)))))
    m = np.array(rows) if rows else np.zeros((0, 5))
    drift = np.vstack([np.full(4, np.nan), np.diff(m[:, 1:], axis=0)]) if len(m) else np.zeros((0, 4))
    return m, drift


def axes(v) -> dict:
    """{fx, fy, fz} of a 3-vector, rounded; None for nan."""
    return {a.lower(): (None if np.isnan(x) else round(float(x), 4) + 0.0) for a, x in zip(AXES, v, strict=True)}


REPO = Path(__file__).resolve().parents[2]  # the report_ur_ft_drift folder


def repository_state() -> dict:
    """The repository's commit, branch and uncommitted changes to tracked files, now."""
    import subprocess

    def git(*a):
        try:
            r = subprocess.run(["git", "-C", str(REPO), *a], capture_output=True, text=True, check=False)
        except OSError:  # no git
            return ""
        return r.stdout.strip()

    changed = git("diff", "--name-only", "HEAD").splitlines()  # tracked files, staged or not
    return {"name": REPO.name, "commit": git("rev-parse", "HEAD"), "branch": git("rev-parse", "--abbrev-ref", "HEAD"),
            "uncommitted_changes": bool(changed), "changed_files": changed}


def script_path(path: Path) -> str:
    try:
        return str(Path(path).resolve().relative_to(REPO))
    except ValueError:
        return Path(path).name


def _iso(wall: float) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime(wall))


def zero_record(run_dir: Path) -> dict:
    """The zero's before/after force from zero.log (the recorder's zero line)."""
    log = run_dir / "zero.log"
    text = log.read_text() if log.is_file() else ""
    m = re.search(r"before F \[([^\]]*)\] N\s+after F \[([^\]]*)\] N", text)
    if not m:
        return {"done": False, "log": text.strip().splitlines()[-1] if text.strip() else "no zero.log"}

    def vec(g):
        return [float(x) for x in g.replace(",", " ").split()]

    return {"done": True, "before_n": axes(vec(m.group(1))), "after_n": axes(vec(m.group(2)))}


# driver log lines worth surfacing: the arm's safety state, the link, faults
DRIVER_EVENTS = re.compile(
    r"protective|emergency|e-stop|safety|violation|fault|disconnect|lost connection|"
    r"connection (closed|reset|refused)|power_?off|brake|exception|error|abort",
    re.IGNORECASE,
)
STALE_S = 1.0  # a reading older than this: the sensor stream stalled


def driver_events(run_dir: Path, limit: int = 30) -> list[str]:
    log = run_dir / "driver.log"
    if not log.is_file():
        return []
    hits = [line.strip() for line in log.read_text(errors="replace").splitlines() if DRIVER_EVENTS.search(line)]
    return hits[:limit] + ([f"... {len(hits) - limit} more in driver.log"] if len(hits) > limit else [])


def conditions(run_dir: Path, run: dict, d: np.ndarray | None) -> dict:
    return {
        "description": ("UR3e embedded force estimate (sas::ForceSensorClient on the UR driver's "
                        "ForceSensorServer), robot base frame, arm powered and idle, tool at rest "
                        "and clear of contact, nothing moving the arm"),
        "date": run.get("date"),
        "time": run.get("time"),
        "timezone": run.get("timezone"),
        "script": run.get("script"),
        "command": run.get("command"),
        "repository": run.get("repository"),
        "simulated": run.get("sim"),
        "note": run.get("note"),
        "recording_start": _iso(d[0, 0]) if d is not None else None,
        "recording_end": _iso(d[-1, 0]) if d is not None else None,
        "planned_minutes": run.get("minutes"),
        "requested_rate_hz": run.get("rate_hz"),
        "zero_requested": run.get("zeroed"),
        "zero": zero_record(run_dir),
        "sas_prefix": run.get("prefix"),
        "driver_container": run.get("container"),
        "driver_image": run.get("driver_image"),
    }


def load(run_dir: Path) -> np.ndarray | None:
    csv = run_dir / "wrench.csv"
    if not csv.is_file():
        return None
    with np.errstate(all="ignore"):
        d = np.genfromtxt(csv, delimiter=",", skip_header=1)
    if d.ndim != 2 or len(d) < 100:
        return None
    return d


def results_of(d: np.ndarray, run: dict, lines: list[str], incidents: list[dict]) -> tuple[dict, tuple]:
    ages, all_min = d[:, 7], (d[:, 0] - d[0, 0]) / 60.0
    ok = np.isfinite(d[:, 1:7]).all(axis=1)  # held readings are NaN (mask_stalls.py)
    t, F = (d[:, 0] - d[0, 0])[ok], d[ok, 1:4]
    t_min = t / 60.0
    minutes, drift = per_minute(t_min, F)

    lines.append(f"samples {len(d)} ({int((~ok).sum())} held, set to NaN), "
                 f"duration {t[-1] / 60:.1f} min ({len(d) / t[-1]:.1f} Hz); "
                 f"reading age median {np.nanmedian(ages) * 1e3:.0f} ms, worst {np.nanmax(ages):.2f} s")
    seconds = [F[(t >= s) & (t < s + 1)] for s in range(int(t[-1]) - 1)]
    bins = [np.std(f, axis=0) for f in seconds if len(f) >= 5]  # a second with most readings held is left out
    noise = np.median(np.array(bins), axis=0) if bins else np.full(3, np.nan)
    lines.append("1-s noise (median std): " + "  ".join(f"{a} {v:.4f}" for a, v in zip(AXES, noise, strict=True)) + " N")
    start, end = np.median(F[t <= 10.0], axis=0), np.median(F[t >= t[-1] - 10.0], axis=0)
    lines.append("start (first 10 s median): " + "  ".join(f"{a} {v:+.3f}" for a, v in zip(AXES, start, strict=True)) + " N")
    lines.append("end   (last 10 s median):  " + "  ".join(f"{a} {v:+.3f}" for a, v in zip(AXES, end, strict=True)) + " N")
    slope = np.polyfit(minutes[:, 0], minutes[:, 1:4], 1)[0] if len(minutes) >= 2 else np.full(3, np.nan)
    lines.append("drift, slope of the per-minute medians: " + "  ".join(
        f"{a} {v:+.3f}" for a, v in zip(AXES, slope, strict=True)) + " N/min")
    win = min(180.0, t[-1] / 4)
    first, last = np.median(F[t <= win], axis=0), np.median(F[t >= t[-1] - win], axis=0)
    span = (t[t >= t[-1] - win].mean() - t[t <= win].mean()) / 60.0
    gate = (last - first) / span if span > 0 else np.zeros(3)
    lines.append(f"drift, last {win:.0f} s vs first {win:.0f} s medians (gate metric): " + "  ".join(
        f"{a} {v:+.3f}" for a, v in zip(AXES, gate, strict=True)) + " N/min")
    if len(minutes) >= 2:
        lines.append(f"largest single-minute change: {np.nanmax(np.abs(drift[:, :3])):.3f} N/min")
    worst = float(np.max(np.abs(gate)))
    worst_axis = AXES[int(np.argmax(np.abs(gate)))]
    passed = worst < GATE
    lines.append(f"gate check: {'PASS' if passed else 'FAIL'} - worst axis {worst_axis} {worst:.3f} N/min (limit {GATE})")

    # data quality: stale readings (the sensor stream stalled) and recording gaps
    stale = ages > STALE_S
    dt = np.diff(d[:, 0])
    gaps = dt[dt > STALE_S]
    planned = run.get("minutes")
    quality = {
        "coverage_of_planned": round(float(t[-1] / 60.0 / planned), 3) if planned else None,
        "held_readings_set_to_nan": int((~ok).sum()),
        "stale_readings": int(stale.sum()),
        "stale_threshold_s": STALE_S,
        "recording_gaps": len(gaps),
        "longest_gap_s": round(float(gaps.max()), 2) if len(gaps) else 0.0,
    }
    if stale.any():
        incidents.append({"minute": round(float(all_min[np.argmax(stale)]), 2), "kind": "hardware",
                          "message": f"{int(stale.sum())} readings older than {STALE_S} s "
                                     f"(worst {np.nanmax(ages):.1f} s): the sensor stream stalled"})
    if len(gaps):
        incidents.append({"minute": round(float(all_min[1:][dt > STALE_S][0]), 2), "kind": "software",
                          "message": f"{len(gaps)} recording gaps over {STALE_S} s (longest {gaps.max():.1f} s)"})

    results = {
        "samples": len(d),
        "duration_min": round(float(t[-1] / 60.0), 3),
        "sample_rate_hz": round(float(len(d) / t[-1]), 2),
        "reading_age_s": {"median": round(float(np.nanmedian(ages)), 4), "max": round(float(np.nanmax(ages)), 4)},
        "noise_1s_std_n": axes(noise),
        "start_first_10s_median_n": axes(start),
        "end_last_10s_median_n": axes(end),
        "drift_slope_n_per_min": axes(slope),
        "drift_gate_metric_n_per_min": axes(gate),
        "gate_metric_window_s": round(float(win), 1),
        "max_single_minute_change_n_per_min": (
            axes(np.nanmax(np.abs(drift[:, :3]), axis=0)) if len(minutes) >= 2 else None),
        "gate": {"limit_n_per_min": GATE, "worst_axis": worst_axis.lower(),
                 "worst_n_per_min": round(worst, 4), "passed": bool(passed)},
        "data_quality": quality,
    }
    return results, (t_min, F, minutes, drift)


def main(run_dir: Path) -> int:
    """Analyse RUN_DIR and write results.yaml - always, failed runs included.

    Returns:
        0 when the run completed and passed the gate, 1 when it completed and
        failed the gate, 2 when the run itself failed or recorded too little.
    """
    run = json.loads((run_dir / "run.json").read_text()) if (run_dir / "run.json").is_file() else {}
    outcome_file = run_dir / "outcome.json"
    outcome = (json.loads(outcome_file.read_text()) if outcome_file.is_file()
               else {"status": "unknown", "stopped_early": False, "failure": None, "incidents": [],
                     "note": "no outcome.json (an older run, or the run script did not finish)"})
    incidents = list(outcome.get("incidents", []))
    failure = outcome.get("failure")
    lines = [f"run: {run_dir.name}"]
    results, series = None, None
    d = load(run_dir)
    try:
        if d is None:
            if failure is None:
                failure = {"stage": "analysis", "kind": "software",
                           "message": "too little data: wrench.csv missing or under 100 samples", "detail": ""}
        else:
            results, series = results_of(d, run, lines, incidents)
            with open(run_dir / "per_minute.csv", "w") as f:
                f.write("minute,fx_n,fy_n,fz_n,f_norm_n,dfx_n_per_min,dfy_n_per_min,dfz_n_per_min,df_norm_n_per_min\n")
                f.writelines(
                    f"{int(row[0])}," + ",".join(f"{v:.4f}" for v in row[1:]) + ","
                    + ",".join("" if np.isnan(v) else f"{v:+.4f}" for v in dr) + "\n"
                    for row, dr in zip(series[2], series[3], strict=True)
                )
            plot(run_dir, *series)
            temperature = analyze_temperature.main(run_dir)  # None without drift_aux.csv
            if temperature is not None:
                results["temperature_and_raw"] = temperature
    except Exception as exc:  # noqa: BLE001 - any analysis error is recorded in results.yaml
        import traceback

        if failure is None:
            failure = {"stage": "analysis", "kind": "software", "message": f"{type(exc).__name__}: {exc}",
                       "detail": traceback.format_exc()[-2000:]}

    status = outcome.get("status", "unknown")
    if failure is not None:
        status = "failed"
    elif outcome.get("stopped_early"):
        status = "stopped_early"
    elif status in ("completed", "unknown") and incidents:
        status = "completed_with_incidents"
    report = {
        "experiment": "report_ur_ft_drift",
        "run": run_dir.name,
        "outcome": {
            "status": status,
            "failure": failure,
            "stopped_early": bool(outcome.get("stopped_early")),
            "incidents": incidents,
            "driver_log_events": driver_events(run_dir),
            **({"note": outcome["note"]} if "note" in outcome else {}),
        },
        "conditions": conditions(run_dir, run, d),
        "results": results,
        "analysis": {
            "script": script_path(Path(__file__)),
            "run_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "repository": repository_state(),
        },
        "files": {"raw": "wrench.csv", "per_minute": "per_minute.csv", "figure": "drift_per_minute.png",
                  "temperature_and_raw_log": "drift_aux.csv (when present; see analyze_temperature.py)",
                  "conditions_at_start": "run.json", "run_outcome": "outcome.json", "zero": "zero.log",
                  "driver_log": "driver.log"},
    }
    (run_dir / "results.yaml").write_text(
        "# report_ur_ft_drift: outcome, conditions and results of one session (analyze_drift.py)\n"
        + yaml.safe_dump(report, sort_keys=False, width=100))

    lines.insert(1, f"outcome: {status}" + (f" - {failure['kind']} failure at {failure['stage']}: "
                                            f"{failure['message']}" if failure else ""))
    lines += [f"incident at min {i.get('minute')}: [{i.get('kind')}] {i.get('message')}" for i in incidents]
    print("\n".join(lines))
    print(f"results: {run_dir / 'results.yaml'}" + (f"\nfigure: {run_dir / 'drift_per_minute.png'}" if results else ""))
    if failure is not None or results is None:
        return 2
    return 0 if results["gate"]["passed"] else 1


def plot(run_dir, t_min, F, minutes, drift):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 7), sharex=True, facecolor=SURFACE,
                                   gridspec_kw={"height_ratios": [3, 2], "hspace": 0.12})
    for ax in (ax1, ax2):
        ax.set_facecolor(SURFACE)
        ax.grid(True, color="#e4e3df", linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color("#b9b8b2")
        ax.tick_params(colors=MUTED, labelsize=9)

    # top: 1-s medians (thin), per-minute medians (markers), direct labels at the end
    edges = np.arange(0.0, t_min[-1] + 1e-9, 1.0 / 60.0)
    idx = np.digitize(t_min, edges)
    sec_t = np.array([t_min[idx == i].mean() for i in np.unique(idx)])
    sec_F = np.array([np.median(F[idx == i], axis=0) for i in np.unique(idx)])
    for i, (name, col) in enumerate(zip(AXES, COLORS, strict=True)):
        ax1.plot(sec_t, sec_F[:, i], color=col, linewidth=1.2, alpha=0.55)
        if len(minutes):
            ax1.plot(minutes[:, 0] - 0.5, minutes[:, 1 + i], "o", color=col, markersize=8,
                     markeredgecolor=SURFACE, markeredgewidth=2, label=name)
        ax1.annotate(name, (sec_t[-1], sec_F[-1, i]), xytext=(6, 0),
                     textcoords="offset points", va="center", fontsize=9, color=INK)
    ax1.axhline(0.0, color="#b9b8b2", linewidth=1)
    ax1.set_ylabel("Force (N)", color=MUTED, fontsize=10)
    ax1.legend(loc="upper left", frameon=False, fontsize=9, labelcolor=INK, ncol=3)
    ax1.set_title("Drift at rest", loc="left", fontsize=11, color=INK)

    # bottom: drift per minute, grouped bars, gate band
    if len(minutes) >= 2:
        w = 0.26
        for i, (name, col) in enumerate(zip(AXES, COLORS, strict=True)):
            ax2.bar(minutes[1:, 0] - 0.5 + (i - 1) * w, drift[1:, i], width=w - 0.04, color=col,
                    label=name, edgecolor=SURFACE, linewidth=1)
    for g in (GATE, -GATE):
        ax2.axhline(g, color="#d03b3b", linewidth=1.2, linestyle="--")
    ax2.annotate(f"±{GATE} gate", (0.0, GATE), xytext=(2, 4), textcoords="offset points",
                 fontsize=9, color=INK)
    ax2.axhline(0.0, color="#b9b8b2", linewidth=1)
    ax2.set_ylabel("Drift (N/min)", color=MUTED, fontsize=10)
    ax2.set_xlabel("Time (min)", color=MUTED, fontsize=10)
    lim = max(GATE * 1.6, float(np.nanmax(np.abs(drift[:, :3]))) * 1.2 if len(minutes) >= 2 else 0.0)
    ax2.set_ylim(-lim, lim)
    ax2.set_xlim(0.0, max(1.0, t_min[-1]) * 1.06)
    fig.savefig(run_dir / "drift_per_minute.png", dpi=130, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    sys.exit(main(Path(sys.argv[1]).resolve()))
