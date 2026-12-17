# Project page

`index.html` is the project page for report_ur_ft_drift: the results of the trials so far (two
UR3e arms), as a static page. Open it through a web server (for
example `python3 -m http.server` in this folder) or GitHub Pages (source: `docs/`),
not as a local file: the browser blocks its CSS and figures then.

## Licenses

- **This page (`docs/`)** is built from the
  [Academic Project Page Template](https://github.com/eliahuhorwitz/Academic-project-page-template),
  adopted from the [Nerfies](https://nerfies.github.io) project page, and is therefore
  licensed under [CC BY-SA 4.0](http://creativecommons.org/licenses/by-sa/4.0/).
- `static/css/bulma.min.css`: [Bulma](https://bulma.io), MIT.
- `static/js/fontawesome.all.min.js`: [Font Awesome Free](https://fontawesome.com/license/free)
  (icons CC BY 4.0, code MIT).
- The code of report_ur_ft_drift (everything outside `docs/`) is LGPL v3 or later.

The numbers quoted on the page that the analysis does not print itself are computed by
`make_numbers.py` and written to `numbers.yaml`, with the same arguments as `make_figures.py`. Every trial needs a
`temperature_calibration.yaml`. The analysis writes it for the first trial of a day, and
`analysis/report_ur_ft_drift/calibrate_temperature.py RUN_DIR` writes it for a later one.

The figures in `static/figures/` are made by `make_figures.py` from the trial
folders: `python3 docs/make_figures.py T1_DIR T2_DIR [T3_DIR ...] [--other R2_T1_DIR ...]` (the first robot's trials in order, then `--other` and a second robot's trials for figures 5 to 9).
With only `--other R2_T1_DIR ...`, both scripts update the second robot's part alone: the first robot's numbers are kept
from `numbers.yaml`, and figures 1 to 5 are left as they are.
