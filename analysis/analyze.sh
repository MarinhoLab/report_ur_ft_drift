#!/usr/bin/env bash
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
#
# analysis service entry point: analyse one session and update the campaign.
#   RUN=<stamp> (default: the latest folder in /data/runs)
#
#   0. held readings (a stalled stream) set to NaN (mask_stalls.py)
#   1. per-run analysis: drift per minute, temperatures, support table, figures
#      (analyze_drift.py, analyze_temperature.py) -> results.yaml
#   2. the campaign ledger (campaign.py record): numbered, dated, with provenance
#   3. the day's first session fits the force-temperature calibration
#      (calibrate_temperature.py: models selected by blocked cross-validation over
#      temperature bands); a later session is compared with it - the RAW reading at
#      the same flange temperature (compare_raw_sessions.py): the result that matters
#   4. every pair of sessions (campaign.py report)
set -uo pipefail
A=/app/report_ur_ft_drift
RUNS=/data/runs
export CAMPAIGN_DIR="${CAMPAIGN_DIR:-/data/campaign}"

if [[ -n "${RUN:-}" ]]; then
    RUN_DIR="$RUNS/$RUN"
else
    RUN_DIR="$(ls -1d "$RUNS"/*/ 2>/dev/null | sort | tail -1)"
    RUN_DIR="${RUN_DIR%/}"
fi
[[ -n "$RUN_DIR" && -d "$RUN_DIR" ]] || { echo "no session to analyse in $RUNS"; exit 2; }
echo "== $RUN_DIR =="

python3 "$A/mask_stalls.py" "$RUN_DIR" || { echo "mask_stalls.py failed - stopping"; exit 2; }
python3 "$A/analyze_drift.py" "$RUN_DIR"
rc=$?  # 0 gate passed, 1 gate failed (a result, not an error)
(( rc <= 1 )) || echo "analyze_drift.py failed (exit $rc) - continuing"

# the session kind: run.json's, else a trial
SESSION="$(python3 -c '
import json, sys
r = json.load(open(sys.argv[1]))
s = r.get("session")
if not s:
    s = "trial"
print(s)' "$RUN_DIR/run.json" 2>/dev/null || echo other)"
case "$SESSION" in trial|cooldown|other) ;; *) SESSION=trial ;; esac
ROOM="$(python3 -c 'import json,sys; v=json.load(open(sys.argv[1])).get("room_c"); print("" if v is None else v)' "$RUN_DIR/run.json" 2>/dev/null)"
python3 "$A/campaign.py" record "$RUN_DIR" --session "$SESSION" ${ROOM:+--room "$ROOM"} \
    || echo "(already in the ledger, or not recordable)"

FIRST="$(python3 - "$RUN_DIR" <<'PY'
import os, sys, json
sys.path.insert(0, "/app/report_ur_ft_drift")
import campaign
run = os.path.realpath(sys.argv[1])
date = json.load(open(os.path.join(run, "run.json"))).get("date")
hits = [e for e in campaign.load_ledger() if e.get("usable") and e["date"] == date and e["session"] != "cooldown"]
print(hits[0]["run"] if hits else "")
PY
)"

if [[ -z "$FIRST" || "$(realpath "$FIRST")" == "$(realpath "$RUN_DIR")" ]]; then
    echo; echo "== The day's first session: its force-temperature calibration =="
    python3 "$A/calibrate_temperature.py" "$RUN_DIR" || echo "calibration failed"
else
    echo; echo "== Same raw reading at the same temperature as the day's first session ($FIRST)? =="
    python3 "$A/compare_raw_sessions.py" "$FIRST" "$RUN_DIR"
fi

echo; echo "== Every session so far =="
python3 "$A/campaign.py" report
python3 "$A/campaign.py" list
echo; echo "figures: $RUN_DIR/*.png and $CAMPAIGN_DIR/*.png (DATA_DIR on the host)"
