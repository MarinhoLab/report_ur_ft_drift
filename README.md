# report_ur_ft_drift - thermal drift of a UR e-Series flange F/T sensor

Measures how the built-in force/torque sensor of a UR e-Series arm drifts with
temperature while the arm stands still, and whether the raw sensor reading is
the same at the same temperature from one session to the next. It **never moves
the robot**: the arm is powered and idle, and the tool touches nothing.

Per session it records:

| what | where it comes from |
|---|---|
| the compensated wrench (what the controller reports, payload removed, zeroed) | RTDE `actual_TCP_force` |
| the sensor's raw reading (not payload-compensated, not zeroed) | RTDE `ft_raw_wrench` |
| the tool-flange and the six joint temperatures | RTDE `tool_temperature`, `joint_temperatures` |

All three come from `sas_robot_driver_ur` through
sas clients (`ForceSensorClient` on `/<robot>` and `/<robot>/raw`,
`URTemperatureClient` on `/<robot>`).

## Requirements

- A UR e-Series arm on PolyScope/URControl 5.9 or later (`ft_raw_wrench`), reachable
  from this machine. The arm must be set up for remote control (external control).
- Docker with compose v2.
- The `murilomarinho/sas:jazzy` image: a `sas_robot_driver_ur` with
  `URTemperatureServer` and the packaged `rtde_output_recipe_5_21.txt` (it adds
  `joint_temperatures` and `ft_raw_wrench`). The recorder refuses to start
  without them.

## Use

```bash
cp .env.example .env        # ROBOT_IP, HOST_UID/HOST_GID (id -u, id -g), DATA_DIR, ...
```

**One session** (90 min by default). Start from a **cold** arm: powered off for
3 h or more, or overnight.

1. On the pendant, power the arm on, release the brakes, and leave it idle with
   no program running. The tool must be at rest and touch nothing, and the cable
   must not drag.
2. Bring up the driver, then record the session:

   ```bash
   docker compose up -d ur_driver
   docker compose run --rm recorder        # asks y, then records; Ctrl-C ends early and keeps the data
   ```

3. Analyse it and update the campaign. This runs offline, with no robot needed:

   ```bash
   docker compose run --rm analysis        # the latest session; RUN=<stamp> for another
   ```

4. Bring everything down:

   ```bash
   docker compose down
   ```

   Then shut the robot down completely (the control box, not just the arm) if
   another cold session follows.

Run several trials (T1, T2, ...), each from a cold arm, over several days. The
day's **first** session fits the force-against-temperature calibration. Every later
session is compared with it at the same flange temperatures.

## What it writes (`DATA_DIR`)

```
runs/<stamp>/        one session
  run.json           conditions and provenance (date, time, session, note, robot, settings,
                     recorder version, image, host)
  wrench.csv         the compensated wrench at RATE_HZ (NaN where the stream stalled)
  drift_aux.csv      1 Hz: temperatures, raw reading, compensated wrench (NaN likewise)
  *_as_recorded.csv  the two files before the NaNs, only when there was a stall (mask_stalls.py)
  zero.log           the zero (ZERO=yes)
  outcome.json       completed / completed_with_incidents / stopped_early / failed
  results.yaml, *.png, support_table.md     (analysis) the drift per minute, the temperatures
  temperature_calibration.yaml, calibration_*.png   (analysis, the day's first session)
  raw_repeatability.yaml/.png               (analysis, later sessions)
campaign/
  ledger.yaml/.csv   every session, numbered, with its date, times and provenance
  campaign_summary.yaml, campaign_raw.png, campaign_pairs.png   every pair of sessions
```

## How to read it

- **The result that matters is the raw reading at the same flange temperature,
  session against session** (`raw_repeatability.*`, `campaign_*`). The raw reading
  is absolute; the zero never touches it. The compensated wrench is relative to
  each session's zero, and the zeros land at different temperatures, so it is not
  compared across sessions.
- **The calibration** is the force-against-temperature model chosen by blocked
  5-fold cross-validation over equal-width temperature bands. The candidates are
  linear, lagged, exponential and polynomial in temperature.

## Settings (`.env`)

| variable | default | |
|---|---|---|
| `ROBOT_IP` | (required) | |
| `ROBOT_NAME` | `ur_1` | the driver's node name and topic prefix |
| `ROS_DOMAIN_ID` | 0 | |
| `CALIBRATION_CHECKSUM` | empty | the robot's kinematic calibration checksum |
| `HOST_UID`, `HOST_GID` | 1000 | the files in `DATA_DIR` are written as this user |
| `DATA_DIR` | `./data` | |
| `MINUTES`, `RATE_HZ` | 90, 20 | session length; compensated-wrench sampling rate |
| `ZERO` | `yes` | zero the sensor on the robot at the start; `no` keeps the robot's offset (and is needed with the brakes on) |
| `SESSION` | `trial` | `trial`, `cooldown`, `other` |
| `NOTE`, `ROOM_C` | empty | kept in `run.json` and the ledger |
| `ASSUME_YES` | `no` | `yes` skips the confirmation (unattended runs) |

## Results page

`docs/index.html` explains the results so far (cold-start trials on two UR3e arms) as a
project page; serve `docs/` (GitHub Pages, or `python3 -m http.server` in it). It is built
from the Academic Project Page Template and is CC BY-SA 4.0 (`docs/README.md`).

## Layout

```
compose.yml, .env.example     the three services and their settings
config/                       the driver's parameter template and start script
recorder/ft_drift_recorder.py one session, through sas clients (runs in the sas image)
analysis/                     the analysis image: Dockerfile, analyze.sh and the
                              report_ur_ft_drift/ scripts (mask_stalls, analyze_drift, analyze_temperature,
                              calibrate_temperature, compare_raw_sessions, campaign)
```

The analysis has its own small Python image. The sas image's Ubuntu matplotlib
and pandas are broken by the pip numpy 2 that sas installs. Once that is fixed in
the sas image, the analysis can move into it.

## Status

Repository: https://github.com/MarinhoLab/report_ur_ft_drift. A preview, meant to move into
`sas_robot_driver_ur`. `replicate.sh`, the `ur_driver` service and the recorder recorded R1-T3
(PolyScope 5.21) and R2-T1 to R2-T3 (PolyScope 5.14.5) on two UR3e arms. R1-T1 and R1-T2 were recorded
with an earlier set of scripts in another repository that writes the same files. Each robot's
trials are kept in their own data folder (`DATA_DIR`), so that the analysis does not compare
trials across robots.

## License

GNU Lesser General Public License v3 or later, like sas: `COPYING.LESSER`, which
builds on the GNU GPL v3 in `COPYING`. Exception: the project page in `docs/` is
CC BY-SA 4.0 (it is built from a CC BY-SA template; see `docs/README.md`).
