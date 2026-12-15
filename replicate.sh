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
# One complete session: driver up, recording (asks y), analysis, everything down.
#
#   ROBOT_IP=192.168.0.5 ./replicate.sh      # first time: writes .env
#   ./replicate.sh                           # afterwards (settings in .env)
#
# A person must stay at the robot for the whole session. The robot is never
# commanded to move, but the arm is powered with the brakes released.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
CONNECT_TIMEOUT_S="${CONNECT_TIMEOUT_S:-120}"

if [[ ! -f .env ]]; then
    [[ -n "${ROBOT_IP:-}" ]] || { echo "first run: give the robot's address, e.g.  ROBOT_IP=192.168.0.5 ./replicate.sh"; exit 2; }
    sed -e "s|^ROBOT_IP=.*|ROBOT_IP=${ROBOT_IP}|" \
        -e "s|^HOST_UID=.*|HOST_UID=$(id -u)|" -e "s|^HOST_GID=.*|HOST_GID=$(id -g)|" .env.example > .env
    echo "wrote .env (ROBOT_IP=${ROBOT_IP}); edit it for the other settings"
fi

# the data folder must exist before Docker mounts it, or Docker creates it as root and the
# recorder (running as HOST_UID) cannot write to it
data_dir="$(sed -n 's/^DATA_DIR=//p' .env | tail -1)"
mkdir -p "${data_dir:-./data}" || exit 2

cleanup() { echo; echo "== bringing everything down =="; docker compose down; }
trap cleanup EXIT

cat <<'MSG'

== Before continuing ==
 - A person stays at the robot for the whole session, with the emergency stop in reach.
 - Pendant: arm powered on, brakes released, no program running.
 - Tool at rest and not in contact with anything; cable not touching anything that moves.
 - For comparisons between sessions: the robot powered off (control box shut down) for
   3 h or more before this session, and nothing changed on the robot since the last one.
MSG
read -r -p "Continue? [y/N] " ok
[[ "$ok" == y ]] || { echo "stopped"; exit 3; }

echo "== starting the driver =="
docker compose up -d ur_driver || exit 2
for ((t = 0; t < CONNECT_TIMEOUT_S; t += 2)); do
    docker compose logs ur_driver 2>&1 | grep -q "Connected to robot" && break
    sleep 2
done
docker compose logs ur_driver 2>&1 | grep -q "Connected to robot" || {
    echo "the driver did not connect to the robot within ${CONNECT_TIMEOUT_S} s:"
    docker compose logs --tail 15 ur_driver
    exit 2
}
if docker compose logs ur_driver 2>&1 | grep -q "Current robot mode: POWER_OFF"; then
    echo "the driver reports the arm powered off: power it on from the pendant and run again"
    exit 2
fi
echo "driver connected"

echo "== recording =="
docker compose run --rm recorder
rc=$?
(( rc == 3 )) && exit 3                  # aborted at the recorder's prompt: nothing recorded
(( rc == 2 )) && echo "the recording failed; analysing what was kept"

echo "== analysis =="
docker compose run --rm analysis
