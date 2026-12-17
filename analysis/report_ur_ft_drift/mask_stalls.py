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
Replace held readings with NaN in a trial's wrench.csv and drift_aux.csv.

When the stream from the driver stalls, or the recorder itself pauses, the clients return the last value they
received and the recorder writes it again with a new time. Those rows are not measurements. A row is masked when:

  wrench.csv      the reading is older than WRENCH_AGE_S, or its six channels all equal the previous row's
  drift_aux.csv   the temperatures are older than TEMP_AGE_S, or the six raw (or the six compensated) channels all
                  equal the previous row's, or the wrench.csv row nearest in time is masked. The raw wrench has no
                  age of its own in this file, so the whole row is masked.

The times and the ages are kept, so the number of rows does not change. The other rows are left byte for byte.
The file as recorded is kept beside the masked one as <name>_as_recorded.csv (only when something was masked).
Running it again changes nothing.

Limits: in trials without a stall the wrench age is at most 0.0023 s and the temperature age at most 0.113 s
(the temperatures are published at 10 Hz).

usage: mask_stalls.py RUN_DIR [RUN_DIR ...]
"""

import shutil
import sys
from pathlib import Path

import numpy as np

WRENCH_AGE_S = 0.010
TEMP_AGE_S = 0.15


def _read(path: Path) -> tuple[list[str], list[str], np.ndarray]:
    lines = path.read_text().splitlines()
    head = lines[0].split(",")
    rows = [ln for ln in lines[1:] if ln.count(",") == len(head) - 1]  # a last line cut short is dropped
    return head, rows, np.array([[float(v) for v in ln.split(",")] for ln in rows]).reshape(len(rows), len(head))


def _repeats(v: np.ndarray) -> np.ndarray:
    """Rows equal to the previous one in every column (NaN is never equal)."""
    out = np.zeros(len(v), bool)
    out[1:] = (v[1:] == v[:-1]).all(axis=1)
    return out


def _write(path: Path, head: list[str], rows: list[str], d: np.ndarray, held: np.ndarray, keep: tuple[str, ...]) -> int:
    cols = [i for i, h in enumerate(head) if h not in keep]
    new = held & np.isfinite(d[:, cols]).any(axis=1)
    if new.any():
        original = path.with_name(path.stem + "_as_recorded.csv")
        if not original.exists():
            shutil.copy2(path, original)
        for k in np.flatnonzero(new):
            f = rows[k].split(",")
            for i in cols:
                f[i] = "nan"
            rows[k] = ",".join(f)
        tmp = path.with_suffix(".tmp")
        tmp.write_text("\n".join([",".join(head), *rows]) + "\n")
        tmp.replace(path)
    return int(new.sum())


def mask(run_dir: Path) -> dict:
    wf, af = run_dir / "wrench.csv", run_dir / "drift_aux.csv"
    out = {"wrench_rows": 0, "wrench_held": 0, "aux_rows": 0, "aux_held": 0, "newly_masked": 0}
    w_wall = w_held = None
    if wf.is_file():
        head, rows, d = _read(wf)
        if len(rows):
            w_wall = d[:, 0]
            w_held = (d[:, head.index("age")] > WRENCH_AGE_S) | _repeats(d[:, 1:7])
            out.update(wrench_rows=len(rows), wrench_held=int(w_held.sum()))
            out["newly_masked"] += _write(wf, head, rows, d, w_held, ("wall", "age"))
    if af.is_file():
        head, rows, d = _read(af)
        if len(rows):
            ix = {h: i for i, h in enumerate(head)}
            held = np.zeros(len(rows), bool)
            if "temp_age" in ix:
                held |= d[:, ix["temp_age"]] > TEMP_AGE_S
            for s in ("raw", "tcp"):
                c = [ix[f"{s}_{a}"] for a in ("fx", "fy", "fz", "mx", "my", "mz") if f"{s}_{a}" in ix]
                if len(c) == 6:
                    held |= _repeats(d[:, c])
            if w_wall is not None:
                k = np.clip(np.searchsorted(w_wall, d[:, 0]), 1, len(w_wall) - 1)
                k -= (d[:, 0] - w_wall[k - 1]) < (w_wall[k] - d[:, 0])
                held |= w_held[k] & (np.abs(w_wall[k] - d[:, 0]) < 0.1)
            out.update(aux_rows=len(rows), aux_held=int(held.sum()))
            out["newly_masked"] += _write(af, head, rows, d, held, ("wall", "temp_age"))
    return out


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    for a in sys.argv[1:]:
        r = mask(Path(a).resolve())
        print(f"{Path(a).name}: held readings {r['wrench_held']} of {r['wrench_rows']} in wrench.csv, "
              f"{r['aux_held']} of {r['aux_rows']} in drift_aux.csv ({r['newly_masked']} newly set to NaN)")
