# SPCC response curves — BENCHMARK ONLY (not redistributed)

Source: Siril SPCC database (https://gitlab.com/free-astro/siril-spcc-database), GPLv3.
Files: ZWO_Seestar_S50.json (sensor R/G/B), ZWO_Seestar_LP.json (filter),
Average_spiral_galaxy.json (white reference).
Used only by scripts/bench_spcc_reimpl_20261115.py to reproduce Siril's
SPCC algorithm for the head-to-head benchmark (card 43 §12). Do NOT ship
these files in the exe; a production implementation must use user-installed
or user-supplied response curves.
