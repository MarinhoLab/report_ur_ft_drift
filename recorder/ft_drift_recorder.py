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
One thermal-drift session of a UR e-Series flange F/T sensor, at rest. Runs in
the sas image beside the ur_driver service (compose.yml) and talks to the driver
only through sas clients - no raw topics, and it never commands motion:

  sas::ForceSensorClient  on /<ROBOT_NAME>      the compensated wrench (actual_TCP_force);
                                                 send_zero_signal -> zero_ftsensor()
  sas::ForceSensorClient  on /<ROBOT_NAME>/raw  the raw F/T reading (ft_raw_wrench)
  sas::URTemperatureClient on /<ROBOT_NAME>     tool-flange and joint temperatures

Writes DATA_DIR/runs/<stamp>/ (/data in the container), read by the analysis
(analysis/analyze.sh):

  run.json        conditions and provenance: date, time, timezone, session, note,
                  room temperature, robot, settings, recorder version, image, host
  zero.log        the wrench before and after the zero (ZERO=yes)
  wrench.csv      the compensated wrench at RATE_HZ: wall, fx, fy, fz, mx, my, mz, age
  drift_aux.csv   1 Hz: wall, tool_c, j0_c..j5_c, raw_fx..raw_mz, tcp_fx..tcp_mz, temp_age
  outcome.json    status (running, completed, completed_with_incidents, stopped_early,
                  failed), failure, incidents - kept current while it runs

Environment: ROBOT_NAME (ur_1), MINUTES (90), RATE_HZ (20), ZERO (yes|no),
SESSION (auto|morning|afternoon|cooldown|other), NOTE, ROOM_C, ASSUME_YES (no).
Ends after MINUTES, or on Ctrl-C / docker stop (stopped_early, data kept).
Exit: 0 completed, 1 stopped early, 2 failed, 3 aborted before the start.
"""

import hashlib
import json
import math
import os
import signal
import socket
import sys
import time
from pathlib import Path

import numpy as np
from dqrobotics import vec3
from sas_common import rclcpp_init, rclcpp_Node, rclcpp_shutdown, rclcpp_spin_some
from sas_force_sensor import ForceSensorClient

DATA = Path(os.environ.get("DATA_DIR_IN_CONTAINER", "/data"))
WRENCH_HEADER = "wall,fx,fy,fz,mx,my,mz,age"
AUX_HEADER = ("wall,tool_c,j0_c,j1_c,j2_c,j3_c,j4_c,j5_c,raw_fx,raw_fy,raw_fz,raw_mx,raw_my,raw_mz,"
              "tcp_fx,tcp_fy,tcp_fz,tcp_mx,tcp_my,tcp_mz,temp_age")
STALE_S = 1.0  # a reading older than this is an incident
NAN6 = [math.nan] * 6

_stop = False


def _on_signal(signum, _frame):
    global _stop
    _stop = True


def env(name: str, default: str) -> str:
    return os.environ.get(name, default).strip()


def wrench(client) -> np.ndarray:
    return np.concatenate([vec3(client.get_force()), vec3(client.get_torque())]).astype(float)


def age(client) -> float:
    try:
        return float(client.get_time_since_last_reading())
    except AttributeError:
        return math.nan


def spin_for(node, seconds: float) -> None:
    t_end = time.monotonic() + seconds
    while time.monotonic() < t_end:
        rclcpp_spin_some(node)
        time.sleep(0.01)


def wait_enabled(node, clients: list, timeout_s: float) -> bool:
    t_end = time.monotonic() + timeout_s
    while time.monotonic() < t_end and not all(c.is_enabled() for c in clients):
        rclcpp_spin_some(node)
        time.sleep(0.01)
    return all(c.is_enabled() for c in clients)


def median_over(node, client, seconds: float) -> np.ndarray:
    rows, t_end = [], time.monotonic() + seconds
    while time.monotonic() < t_end:
        rclcpp_spin_some(node)
        rows.append(wrench(client))
        time.sleep(0.01)
    return np.median(np.stack(rows), axis=0)


class Outcome:
    def __init__(self, path: Path):
        self.path, self.d = path, {"status": "running", "stopped_early": False, "failure": None, "incidents": []}
        self.save()

    def save(self) -> None:
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.d, indent=2))
        tmp.replace(self.path)

    def incident(self, minute: float, kind: str, message: str) -> None:
        self.d["incidents"].append({"minute": round(minute, 2), "kind": kind, "message": message})
        self.save()

    def end(self, status: str, failure: dict | None = None) -> None:
        self.d.update(status=status, failure=failure, stopped_early=status == "stopped_early")
        self.save()


def main() -> int:
    name = env("ROBOT_NAME", "ur_1")
    prefix = "/" + name.lstrip("/")
    minutes, rate = float(env("MINUTES", "90")), float(env("RATE_HZ", "20"))
    zero = env("ZERO", "yes").lower() in ("yes", "y", "true", "1")
    session = env("SESSION", "auto").lower()
    if session == "auto":
        session = "morning" if time.localtime().tm_hour < 12 else "afternoon"
    room = env("ROOM_C", "")
    note = env("NOTE", "")

    print(f"\n>> THERMAL DRIFT SESSION ({session}) on {prefix}: {minutes:g} min, "
          f"{'zeroed on the robot first' if zero else 'NOT zeroed'}.\n"
          "   The arm powered and idle (no program moving it), the tool at rest and clear of\n"
          "   contact, nothing touching the tool or its cable. Nothing is moved by this tool.\n"
          "   Leave it alone for the run.", flush=True)
    if env("ASSUME_YES", "no").lower() not in ("yes", "y", "true", "1"):
        try:
            answer = input("   [y] start   anything else: abort: ").strip()
        except EOFError:
            answer = ""
        if answer != "y":
            print("aborted - nothing recorded")
            return 3

    signal.signal(signal.SIGINT, _on_signal)
    signal.signal(signal.SIGTERM, _on_signal)

    stamp = time.strftime("%Y%m%d_%H%M%S")
    out = DATA / "runs" / stamp
    out.mkdir(parents=True, exist_ok=False)
    outcome = Outcome(out / "outcome.json")
    me = Path(__file__).read_bytes()
    lt = time.localtime()
    run = {
        "experiment": "sas_ur_ft_drift", "stamp": stamp,
        "started": time.strftime("%Y-%m-%dT%H:%M:%S%z", lt), "date": time.strftime("%Y-%m-%d", lt),
        "time": time.strftime("%H:%M:%S", lt), "timezone": time.strftime("%Z (UTC%z)", lt),
        "session": session, "note": note, "room_c": float(room) if room else None,
        "robot": {"name": name, "prefix": prefix},
        "minutes": minutes, "rate_hz": rate, "zeroed": zero,
        "recorder": {"script": "recorder/ft_drift_recorder.py",
                     "sha256": hashlib.sha256(me).hexdigest()},
        "image": env("SAS_IMAGE", ""), "host": socket.gethostname(),
        "ros_domain_id": env("ROS_DOMAIN_ID", "0"),
    }
    (out / "run.json").write_text(json.dumps(run, indent=2))
    print(f"run folder: {out}", flush=True)

    rclcpp_init()
    node = rclcpp_Node(f"ft_drift_recorder_{os.getpid()}")
    try:
        tcp = ForceSensorClient(node, prefix)
        raw = ForceSensorClient(node, f"{prefix}/raw")
        try:
            from sas_robot_driver_ur import URTemperatureClient

            temp = URTemperatureClient(node, prefix)
        except ImportError:
            temp = None
        if not wait_enabled(node, [tcp], 20.0):
            outcome.end("failed", {"stage": "setup", "kind": "hardware",
                                   "message": f"no compensated wrench on {prefix} within 20 s - is ur_driver up and "
                                              "connected (docker compose logs ur_driver)?"})
            print(outcome.d["failure"]["message"], file=sys.stderr)
            return 2
        if temp is None or not wait_enabled(node, [raw, temp], 15.0):
            outcome.end("failed", {"stage": "setup", "kind": "software",
                                   "message": "no temperatures or raw F/T reading from the driver: sas_robot_driver_ur "
                                              "without URTemperatureServer, or an output recipe without "
                                              "joint_temperatures and ft_raw_wrench"})
            print(outcome.d["failure"]["message"], file=sys.stderr)
            return 2
        print("temperatures yes, raw wrench yes", flush=True)

        # the aux log starts before the zero, so the trailing temperature mean is warm at t0
        aux_f = open(out / "drift_aux.csv", "w", buffering=1)
        aux_f.write(AUX_HEADER + "\n")

        def aux_row() -> None:
            joints = [float(v) for v in np.ravel(temp.get_joint_temperatures())]
            row = [time.time(), float(temp.get_tool_temperature()), *joints, *wrench(raw), *wrench(tcp),
                   float(temp.get_time_since_last_reading())]
            aux_f.write(",".join(f"{v:.4f}" for v in row) + "\n")

        for _ in range(3):
            spin_for(node, 1.0)
            aux_row()

        if zero:
            before = median_over(node, tcp, 1.0)
            if not tcp.send_zero_signal():
                msg = "the driver does not accept zero signals on this prefix"
                (out / "zero.log").write_text(msg + "\n")
                outcome.end("failed", {"stage": "zero", "kind": "software", "message": msg})
                print(msg, file=sys.stderr)
                return 2
            spin_for(node, 1.0)
            after = median_over(node, tcp, 1.0)
            line = (f"zero: before F {np.round(before[:3], 2)} N  after F {np.round(after[:3], 2)} N "
                    f"(M {np.round(after[3:], 3)} N m)")
            (out / "zero.log").write_text(line + "\n")
            print(line, flush=True)

        print(f"recording {minutes:g} min - one line a minute (Ctrl-C ends early, keeping what was recorded)",
              flush=True)
        w_f = open(out / "wrench.csv", "w", buffering=1)
        w_f.write(WRENCH_HEADER + "\n")
        t0 = time.time()
        t_end = t0 + 60.0 * minutes
        next_w, next_aux, next_min = t0, t0, t0 + 60.0
        minute_rows, minute = [], 1
        while not _stop and time.time() < t_end:
            rclcpp_spin_some(node)
            now = time.time()
            if now >= next_w:
                next_w += 1.0 / rate
                w, a = wrench(tcp), age(tcp)
                w_f.write(f"{now:.4f}," + ",".join(f"{v:.5f}" for v in w) + f",{a:.4f}\n")
                minute_rows.append(w)
                if math.isfinite(a) and a > STALE_S:
                    outcome.incident((now - t0) / 60.0, "hardware", f"compensated wrench {a:.1f} s old")
            if now >= next_aux:
                next_aux += 1.0
                aux_row()
                t_age = float(temp.get_time_since_last_reading())
                if t_age > 5.0:
                    outcome.incident((now - t0) / 60.0, "hardware", f"temperatures {t_age:.1f} s old")
            if now >= next_min:
                next_min += 60.0
                if not minute_rows:
                    outcome.incident(float(minute), "software", "no samples in the last minute")
                else:
                    m = np.median(np.stack(minute_rows), axis=0)
                    print(f"  min {minute:3d}: Fx {m[0]:+.3f} Fy {m[1]:+.3f} Fz {m[2]:+.3f} N   "
                          f"tool {float(temp.get_tool_temperature()):.2f} C", flush=True)
                minute_rows, minute = [], minute + 1
            time.sleep(0.002)
        w_f.close()
        aux_f.close()
        if _stop:
            outcome.end("stopped_early")
            print(f"stopped early after {(time.time() - t0) / 60.0:.1f} min - kept: {out}")
            return 1
        outcome.end("completed_with_incidents" if outcome.d["incidents"] else "completed")
        print(f"done: {out}  ({outcome.d['status']})\nnext: docker compose run --rm analysis")
        return 0
    except Exception as exc:  # keep what was recorded, say why it ended
        outcome.end("failed", {"stage": "record", "kind": "software", "message": f"{type(exc).__name__}: {exc}"})
        raise
    finally:
        rclcpp_shutdown()


if __name__ == "__main__":
    sys.exit(main())
