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
#
# The offline analysis of sas_ur_ft_drift: plain Python with numpy, matplotlib and
# PyYAML (the sas image's matplotlib is broken: a pip numpy 2 over Ubuntu's
# numpy-1 build). git only to record the scripts' commit. Floating tags and
# unpinned packages on purpose: it must always work with the latest.
FROM python:3.12-slim
RUN apt-get update \
    && apt-get install -y --no-install-recommends git \
    && rm -rf /var/lib/apt/lists/* \
    && pip install --no-cache-dir numpy matplotlib pyyaml \
    && git config --system --add safe.directory '*'
COPY sas_ur_ft_drift /app/sas_ur_ft_drift
COPY analyze.sh /app/analyze.sh
WORKDIR /data
