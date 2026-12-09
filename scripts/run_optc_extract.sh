#!/bin/bash
# Three resumable OpTC extraction streams (red-team days first). Safe to relaunch: finished members are skipped.
cd "$(dirname "$0")/.."
PY=.venv/bin/python
$PY scripts/optc_extract.py 2019-09-23 2019-09-21 2019-09-17 >> runs/optc_extract_a.log 2>&1 &
$PY scripts/optc_extract.py 2019-09-24 2019-09-20 2019-09-16 >> runs/optc_extract_b.log 2>&1 &
$PY scripts/optc_extract.py 2019-09-25 2019-09-19 2019-09-22 2019-09-18 >> runs/optc_extract_c.log 2>&1 &
wait
