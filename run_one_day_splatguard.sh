#!/usr/bin/env bash

ROOT="/home/tahiti/SplaTAM"
BASELINE_HOURS="${SG_BASELINE_HOURS:-18}"
FINAL_HOURS="${SG_FINAL_HOURS:-5}"

cd "$ROOT" || {
  echo "Cannot open $ROOT"
}

mkdir -p "$ROOT/splatguard_artifacts/logs"
MASTER_LOG="$ROOT/splatguard_artifacts/logs/one_day_$(date +%Y%m%d_%H%M%S).log"

echo "One-day protocol. Baseline budget: ${BASELINE_HOURS} h; final budget: ${FINAL_HOURS} h"
echo "Master log: $MASTER_LOG"

if /home/tahiti/SplaTAM/.conda_splatguard/bin/python -m splatguard.cli doctor 2>&1 | tee -a "$MASTER_LOG"; then
  /home/tahiti/SplaTAM/.conda_splatguard/bin/python -m splatguard.cli build-baseline 2>&1 | tee -a "$MASTER_LOG"
  /home/tahiti/SplaTAM/.conda_splatguard/bin/python -m splatguard.cli run-baseline --max-hours "$BASELINE_HOURS" --retry-failed 2>&1 | tee -a "$MASTER_LOG"
  /home/tahiti/SplaTAM/.conda_splatguard/bin/python -m splatguard.cli status 2>&1 | tee -a "$MASTER_LOG"

  if /home/tahiti/SplaTAM/.conda_splatguard/bin/python -m splatguard.cli label --horizon 10 2>&1 | tee -a "$MASTER_LOG"; then
    if /home/tahiti/SplaTAM/.conda_splatguard/bin/python -m splatguard.cli train --window 10 2>&1 | tee -a "$MASTER_LOG"; then
      /home/tahiti/SplaTAM/.conda_splatguard/bin/python -m splatguard.cli ablate 2>&1 | tee -a "$MASTER_LOG"
      if /home/tahiti/SplaTAM/.conda_splatguard/bin/python -m splatguard.cli optimize 2>&1 | tee -a "$MASTER_LOG"; then
        /home/tahiti/SplaTAM/.conda_splatguard/bin/python -m splatguard.cli build-final 2>&1 | tee -a "$MASTER_LOG"
        /home/tahiti/SplaTAM/.conda_splatguard/bin/python -m splatguard.cli run-final --max-hours "$FINAL_HOURS" --retry-failed 2>&1 | tee -a "$MASTER_LOG"
      fi
    fi
  fi
else
  echo "Doctor failed. Fix the reported environment checks, then rerun this script." | tee -a "$MASTER_LOG"
fi

/home/tahiti/SplaTAM/.conda_splatguard/bin/python -m splatguard.cli report 2>&1 | tee -a "$MASTER_LOG"
/home/tahiti/SplaTAM/.conda_splatguard/bin/python -m splatguard.cli status 2>&1 | tee -a "$MASTER_LOG"
/home/tahiti/SplaTAM/.conda_splatguard/bin/python -m splatguard.cli status --final 2>&1 | tee -a "$MASTER_LOG"

echo "The same script can be run again: completed runs are skipped and pending runs resume."
