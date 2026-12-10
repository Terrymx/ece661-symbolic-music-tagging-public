#!/usr/bin/env bash
# Local side (Git Bash) of the follow-up collection: run after the mirror experiment has finished.
#     KEY=/c/Users/<you>/.ssh/<key file> bash scripts/collect_followup.sh
# 1. checks that every follow-up run ended with DONE (stops otherwise),
# 2. reruns the CPU analyses on the server (code_v5/run_followup_analysis.sh) and waits,
# 3. copies metrics, logs and the analysis files into results/,
# 4. regenerates results/report_tables.md.
# Only the path of the key is used; nothing is trained and no GPU is touched.
set -eu
HOST=${HOST:-user@gpu-server}
ROOT=/path/to/project
SSH="ssh -o ConnectTimeout=12 -o BatchMode=yes -i $KEY $HOST"
cd "$(dirname "$0")/.."

$SSH 'cd '"$ROOT"' && n=0; m=0; while IFS="|" read -r out _; do case "$out" in "#"*|"") continue;; esac; n=$((n+1)); grep -q "^DONE" "$out/train.log" 2>/dev/null || { m=$((m+1)); echo "not finished: $out"; }; done < code_v4/followup_runs.txt; echo "$n runs listed, $m not finished"; [ $m = 0 ]'
$SSH "cd $ROOT && mkdir -p runs/diagnostics/final && bash code_v5/run_followup_analysis.sh > runs/diagnostics/final/run.log 2>&1; tail -n 1 runs/diagnostics/final/run.log"
mkdir -p results/v2_sweep_insteff results/v3_sweep_insteff results/diagnostics
$SSH "cd $ROOT/runs && tar -cf - v{2,3}_sweep_insteff/*/metrics.json v{2,3}_sweep_insteff/*/train.log v{2,3}_sweep_labeleff/*_g0.01_s*/metrics.json v{2,3}_sweep_labeleff/*_g0.01_s*/train.log" | tar -xf - -C results
$SSH "cd $ROOT/runs/diagnostics/final && tar -cf - paired_tests.md paired_tests.json followup_tests.md followup_tests.json cases/cases.md cases/genre_audit.csv" | tar -xf - -C results/diagnostics
PYTHONIOENCODING=utf-8 python scripts/make_report_tables.py > /dev/null
echo "collected; see results/report_tables.md (section 6) and results/diagnostics/followup_tests.md (family C)"
