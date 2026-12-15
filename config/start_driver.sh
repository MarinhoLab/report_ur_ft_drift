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
# ur_driver service entry point: fills the parameter template from the
# environment (.env) and launches sas_robot_driver_ur.
# ROS's setup script reads unset variables: load it before turning on set -u
source /opt/ros/jazzy/setup.bash
set -eu
sed -e "s|__ROBOT_NAME__|${ROBOT_NAME}|" \
    -e "s|__ROBOT_IP__|${ROBOT_IP}|" \
    -e "s|__CALIBRATION_CHECKSUM__|${CALIBRATION_CHECKSUM:-}|" \
    /config/ur_driver.yaml.in > /tmp/ur_driver.yaml
exec ros2 launch sas_robot_driver_ur robot_launch.py name:="${ROBOT_NAME}" config_file:=/tmp/ur_driver.yaml
