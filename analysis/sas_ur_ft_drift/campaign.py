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
The raw-reading repeatability campaign: cold-start sessions at rest over several
days (recorder/ft_drift_recorder.py), each logged in one ledger,
and every session compared with every other at the temperatures they share.

The question: with nothing changed on the system, does the raw F/T reading read
the same at the same tool-flange temperature, session after session?

  record RUN_DIR --session morning|afternoon [--room C] [--calibration-from RUN]
      appends the run to the ledger (failed runs too, marked; they are left out of
      the comparisons) and gives it the next experiment number
  report
      compares every pair of usable sessions (compare_raw_sessions.py, model-free,
      over their common temperature range - partial overlap is fine) and writes the
      campaign summary and figure
  list
      prints the ledger

Everything is in CAMPAIGN_DIR (default: ./data/campaign):

  ledger.yaml          one entry per session, in order: experiment number, day of the
                       campaign and session of the day, date and times (start, end,
                       duration, hours since the previous session ended), the run
                       folder, room temperature, the tool-flange temperatures, the
                       outcome, the provenance (repository commit and uncommitted
                       changes, driver image, host, user, the command), when recorded
  ledger.csv           the same, one row per session
  pairs/<A>__<B>/      each pair's raw_repeatability.yaml / .csv / .png
  campaign_summary.yaml  the sessions, every pair (common range, bins, difference at the
                       same temperature per force axis, verdict) and the totals
  campaign_raw.png     every session's raw Fx, Fy, Fz against temperature (bin medians)
  campaign_pairs.png   per pair, the largest Fz difference at the same temperature
"""

import argparse
import contextlib
import csv
import getpass
import io
import os
import socket
import sys
import time
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import calibrate_temperature as cal_mod  # noqa: E402
import compare_raw_sessions as cmp_mod  # noqa: E402

REPO = HERE.parents[1]  # the sas_ur_ft_drift folder
CAMPAIGN = Path(os.environ.get("CAMPAIGN_DIR") or Path.cwd() / "data" / "campaign")
LEDGER = CAMPAIGN / "ledger.yaml"
DAY_COLORS = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300")
INK, MUTED, SURFACE = cal_mod.INK, cal_mod.MUTED, cal_mod.SURFACE


def load_ledger() -> list[dict]:
    return (yaml.safe_load(LEDGER.read_text()) or []) if LEDGER.is_file() else []


def save_ledger(entries: list[dict]) -> None:
    CAMPAIGN.mkdir(parents=True, exist_ok=True)
    tmp = LEDGER.with_suffix(".yaml.tmp")
    tmp.write_text(yaml.safe_dump(entries, sort_keys=False))
    tmp.replace(LEDGER)  # atomic: a crash never leaves half a ledger
    cols = ["experiment", "day", "session_of_day", "session", "date", "start", "end", "duration_min",
            "hours_since_previous", "run", "status", "usable", "room_c", "tool_c_start", "tool_c_end",
            "tool_c_min", "tool_c_max", "commit", "uncommitted_changes"]
    with open(CAMPAIGN / "ledger.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for e in entries:
            flat = {**e, **(e.get("provenance", {}).get("repository") or {})}
            flat.update({"tool_c_start": e.get("temperature_c", {}).get("start"),
                         "tool_c_end": e.get("temperature_c", {}).get("end"),
                         "tool_c_min": e.get("temperature_c", {}).get("min"),
                         "tool_c_max": e.get("temperature_c", {}).get("max")})
            w.writerow([flat.get(c, "") for c in cols])


def _user() -> str:
    """The user's name, or uid:N in a container without a passwd entry for the host's uid."""
    try:
        return getpass.getuser()
    except (KeyError, OSError):
        return os.environ.get("USER") or f"uid:{os.getuid()}"


def _sh(*cmd: str) -> str:
    import subprocess

    try:
        return subprocess.run(cmd, capture_output=True, text=True, cwd=REPO, check=False).stdout.strip()
    except OSError:
        return ""


def record(run_dir: Path, session: str, room: float | None, calibration_from: Path | None) -> dict:
    run_dir = run_dir.resolve()
    entries = load_ledger()
    if any(e["run"] == str(run_dir) for e in entries):
        raise SystemExit(f"{run_dir.name} is already in the ledger")
    run = yaml.safe_load((run_dir / "run.json").read_text()) if (run_dir / "run.json").is_file() else {}
    res = yaml.safe_load((run_dir / "results.yaml").read_text()) if (run_dir / "results.yaml").is_file() else {}
    outcome = (res or {}).get("outcome") or {}
    status = outcome.get("status", "unknown")

    # start and end of the recording, and the temperatures, from the logs themselves
    start = end = None
    temps, raw_ok = {}, False
    w = run_dir / "wrench.csv"
    if w.is_file():
        a = np.genfromtxt(w, delimiter=",", skip_header=1)
        if a.ndim == 2 and len(a):
            start, end = float(a[0, 0]), float(a[-1, 0])
    try:
        d = cal_mod.load_run(run_dir)
        T = d["T"]
        temps = {k: round(float(v), 3) for k, v in
                 (("start", T[0]), ("end", T[-1]), ("min", T.min()), ("max", T.max()))}
        raw_ok = d["R"] is not None
        if start is None:
            start, end = float(d["wall"][0]), float(d["wall"][-1])
    except (FileNotFoundError, ValueError) as exc:
        temps = {"unavailable": str(exc)}
    if start is None:
        start = end = time.time()

    date = time.strftime("%Y-%m-%d", time.localtime(start))
    dates = sorted({e["date"] for e in entries} | {date})
    prev = entries[-1] if entries else None
    usable = status in ("completed", "completed_with_incidents", "stopped_early") and raw_ok
    entry = {
        "experiment": len(entries) + 1,
        "day": dates.index(date) + 1,
        "session_of_day": sum(1 for e in entries if e["date"] == date) + 1,
        "session": session,
        "date": date,
        "start": time.strftime("%H:%M:%S", time.localtime(start)),
        "end": time.strftime("%H:%M:%S", time.localtime(end)),
        "start_epoch": round(start, 1),
        "end_epoch": round(end, 1),
        "duration_min": round((end - start) / 60.0, 2),
        "hours_since_previous": round((start - prev["end_epoch"]) / 3600.0, 2) if prev else None,
        "run": str(run_dir),
        "stamp": run_dir.name,
        "status": status,
        "usable": usable,
        "failure": outcome.get("failure"),
        "room_c": room,
        "temperature_c": temps,
        "calibration_from": str(calibration_from.resolve()) if calibration_from else None,
        "note": run.get("note"),
        "provenance": {
            "repository": {"commit": (run.get("repository") or {}).get("commit"),
                           "branch": (run.get("repository") or {}).get("branch"),
                           "uncommitted_changes": (run.get("repository") or {}).get("uncommitted_changes"),
                           "changed_files": (run.get("repository") or {}).get("changed_files")},
            "command": run.get("command"),
            "driver_image": run.get("driver_image"),
            "zeroed": run.get("zeroed"),
            "minutes_planned": run.get("minutes"),
            "host": socket.gethostname(),
            "user": _user(),
            "recorded_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "recorded_by": {"script": Path(__file__).name, "commit": _sh("git", "rev-parse", "HEAD"),
                            "uncommitted_changes": bool(_sh("git", "status", "--porcelain", "--", "analysis"))},
        },
    }
    entries.append(entry)
    save_ledger(entries)
    n_days = len({e["date"] for e in entries})
    print(f"ledger: experiment {entry['experiment']} recorded - day {entry['day']}, {session} "
          f"(session {entry['session_of_day']} of {date}), {entry['duration_min']:.0f} min, status {status}"
          f"{'' if usable else ', NOT usable for the comparison'}")
    print(f"        campaign so far: {len(entries)} sessions over {n_days} day(s), "
          f"{sum(e['usable'] for e in entries)} usable  ({LEDGER})")
    return entry


def report() -> int:
    entries = load_ledger()
    sessions = [e for e in entries if e.get("usable")]
    print(f"campaign: {len(entries)} sessions over {len({e['date'] for e in entries})} day(s), "
          f"{len(sessions)} usable")
    pairs = []
    for i in range(len(sessions)):
        for j in range(i + 1, len(sessions)):
            A, B = sessions[i], sessions[j]
            out = CAMPAIGN / "pairs" / f"{A['stamp']}__{B['stamp']}"
            out.mkdir(parents=True, exist_ok=True)
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                try:
                    code = cmp_mod.main(Path(A["run"]), Path(B["run"]), out, 0.25)
                except (FileNotFoundError, ValueError) as exc:
                    code, buf = 2, io.StringIO(str(exc))
            r = yaml.safe_load((out / "raw_repeatability.yaml").read_text()) \
                if (out / "raw_repeatability.yaml").is_file() else {}
            p = {"a": A["experiment"], "b": B["experiment"], "a_stamp": A["stamp"], "b_stamp": B["stamp"],
                 "common_c": (r.get("temperature_c") or {}).get("common"), "bins": r.get("bins_compared", 0),
                 "repeatable": r.get("repeatable") if code in (0, 1) else None}
            for ax in ("Fx", "Fy", "Fz"):
                dd = ((r.get("axes") or {}).get(ax) or {}).get("difference_b_minus_a")
                if dd:
                    p[ax] = {"median": dd["median"], "largest_abs": dd["largest_abs"]}
            pairs.append(p)

    compared = [p for p in pairs if p["repeatable"] is not None]
    summary = {
        "question": "with nothing changed, does the raw F/T reading read the same at the same tool-flange "
                    "temperature, session after session?",
        "criterion": f"forces: every common 0.25 C bin within +-{cmp_mod.PRECISION_N:g} (raw units ~ N)",
        "totals": {"sessions": len(entries), "days": len({e["date"] for e in entries}),
                   "usable": len(sessions), "pairs": len(pairs), "pairs_compared": len(compared),
                   "pairs_repeatable": sum(bool(p["repeatable"]) for p in compared),
                   "pairs_without_common_range": len(pairs) - len(compared)},
        "sessions": [{k: e.get(k) for k in ("experiment", "day", "session", "date", "start", "duration_min",
                                            "stamp", "status", "usable", "room_c", "temperature_c")}
                     for e in entries],
        "pairs": pairs,
        "produced_by": {"script": Path(__file__).name, "commit": _sh("git", "rev-parse", "HEAD"),
                        "at": time.strftime("%Y-%m-%dT%H:%M:%S%z")},
    }
    CAMPAIGN.mkdir(parents=True, exist_ok=True)
    (CAMPAIGN / "campaign_summary.yaml").write_text(yaml.safe_dump(summary, sort_keys=False))

    if pairs:
        print("  pair      common range (C)  bins   Fz B-A median / largest    verdict")
        for p in pairs:
            rng = f"{p['common_c'][0]:.2f}..{p['common_c'][1]:.2f}" if p["common_c"] else "none"
            fz = p.get("Fz")
            fzs = f"{fz['median']:+8.2f} / {fz['largest_abs']:6.2f}" if fz else f"{'':>17}"
            verdict = {True: "repeatable", False: "NOT repeatable", None: "no common range"}[p["repeatable"]]
            print(f"  {p['a']:>2} - {p['b']:<2}  {rng:>16}  {p['bins']:>4}   {fzs}       {verdict}")
    t = summary["totals"]
    print(f"repeatable pairs: {t['pairs_repeatable']} of {t['pairs_compared']} compared "
          f"({t['pairs_without_common_range']} without a common temperature range)")
    if sessions:
        plot(sessions, pairs)
    print(f"wrote {CAMPAIGN / 'campaign_summary.yaml'}")
    return 0


def plot(sessions: list[dict], pairs: list[dict]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axs = plt.subplots(3, 1, figsize=(10, 10), sharex=True, facecolor=SURFACE, gridspec_kw={"hspace": 0.15})
    for e in sessions:
        try:
            d = cal_mod.load_run(Path(e["run"]))
        except (FileNotFoundError, ValueError):
            continue
        names = [cal_mod.AXES[i] for i in d["raw_axes"]]
        edges = np.arange(np.floor(d["T"].min() / 0.25) * 0.25, d["T"].max() + 0.25, 0.25)
        med, n, _ = cmp_mod.binned(d["T"], d["R"], edges)
        ok = np.isfinite(med[:, 0])
        centres = 0.5 * (edges[:-1] + edges[1:])
        col = DAY_COLORS[(e["day"] - 1) % len(DAY_COLORS)]
        for r, ax_name in enumerate(("Fx", "Fy", "Fz")):
            if ax_name in names:
                axs[r].plot(centres[ok], med[ok, names.index(ax_name)], "o-" if e["session"] == "morning" else "s--",
                            color=col, markersize=4, linewidth=1.4,
                            label=f"#{e['experiment']} day {e['day']} {e['session']} ({e['date']})")
    for r, ax_name in enumerate(("Fx", "Fy", "Fz")):
        cal_mod._style(axs[r])
        axs[r].set_ylabel(f"raw {ax_name}", color=MUTED, fontsize=10)
        axs[r].ticklabel_format(axis="y", useOffset=False)
    axs[0].set_title("Raw reading against temperature, every session (0.25 C bin medians; "
                     "colour: day, solid: morning, dashed: afternoon)", loc="left", fontsize=10, color=INK)
    axs[0].legend(loc="best", frameon=False, fontsize=7, labelcolor=INK)
    axs[-1].set_xlabel("Tool-flange temperature (C)", color=MUTED, fontsize=10)
    fig.savefig(CAMPAIGN / "campaign_raw.png", dpi=130, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)

    done = [p for p in pairs if p.get("Fz")]
    if done:
        fig, ax = plt.subplots(figsize=(max(6, 0.6 * len(done) + 2), 4), facecolor=SURFACE)
        cal_mod._style(ax)
        x = np.arange(len(done))
        ax.axhspan(0, cmp_mod.PRECISION_N, color="#e4e3df", alpha=0.7, linewidth=0)
        ax.bar(x, [p["Fz"]["largest_abs"] for p in done], color=DAY_COLORS[0], width=0.6)
        ax.set_xticks(x, [f"{p['a']}-{p['b']}" for p in done], fontsize=8)
        ax.set_ylabel("largest |B - A| raw Fz", color=MUTED, fontsize=10)
        ax.set_xlabel("pair of sessions (experiment numbers)", color=MUTED, fontsize=10)
        ax.set_title(f"Fz at the same temperature, every pair (band: +-{cmp_mod.PRECISION_N:g})", loc="left",
                     fontsize=11, color=INK)
        fig.savefig(CAMPAIGN / "campaign_pairs.png", dpi=130, bbox_inches="tight", facecolor=SURFACE)
        plt.close(fig)


def show_list() -> int:
    entries = load_ledger()
    if not entries:
        print(f"no sessions yet ({LEDGER})")
        return 0
    print("  #  day  date        start     min  session    status                 room   tool C start..max  usable")
    for e in entries:
        t = e.get("temperature_c") or {}
        tt = f"{t['start']:.2f}..{t['max']:.2f}" if "start" in t else "-"
        print(f" {e['experiment']:>2}  {e['day']:>3}  {e['date']}  {e['start']}  {e['duration_min']:>4.0f}  "
              f"{e['session']:<9}  {e['status']:<21}  {e['room_c'] if e['room_c'] is not None else '-':>5}  "
              f"{tt:>17}  {'yes' if e['usable'] else 'no'}")
    print(f"{len(entries)} sessions over {len({e['date'] for e in entries})} day(s)")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="the raw-reading repeatability campaign (ledger and report)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("record", help="add a run to the ledger")
    r.add_argument("run_dir", type=Path)
    r.add_argument("--session", choices=("morning", "afternoon", "cooldown", "other"), required=True)
    r.add_argument("--room", type=float, default=None, help="room temperature near the robot, C")
    r.add_argument("--calibration-from", type=Path, default=None, help="the run whose calibration it was evaluated with")
    sub.add_parser("report", help="compare every pair of sessions")
    sub.add_parser("list", help="print the ledger")
    args = ap.parse_args()
    if args.cmd == "record":
        record(args.run_dir, args.session, args.room, args.calibration_from)
        sys.exit(0)
    sys.exit(report() if args.cmd == "report" else show_list())
