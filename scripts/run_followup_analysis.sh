#!/usr/bin/env bash
# All CPU analyses that depend on the follow-up runs (1% genre labels, instrument-label mirror).
# Usage (on the server, from the project root; no GPU):
#     nohup setsid bash code_v5/run_followup_analysis.sh > runs/diagnostics/final/run.log 2>&1 &
# Safe to run again: everything is recomputed from the saved test scores. The mirror part of
# followup_tests.py is skipped while its runs are missing. Ends with "ANALYSIS FINISHED".
set -u
cd /path/to/project
PY=/path/to/envs/ece661-project/bin/python
D=runs/diagnostics/final
mkdir -p $D
nice -n 5 $PY -I code_v5/followup_tests.py data/processed $D/followup_tests > $D/followup_tests.log 2>&1 &
nice -n 5 $PY -I code_v5/case_analysis.py data/processed data/pdmx_metadata/PDMX.csv $D/cases > $D/cases.log 2>&1 &
nice -n 5 $PY -I code_v5/paired_tests.py data/processed $D/paired_tests --seeds 0 1 2 3 4 > $D/paired_tests.log 2>&1
wait
echo "$(date '+%m-%d %H:%M:%S') ANALYSIS FINISHED"
