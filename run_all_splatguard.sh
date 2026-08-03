#!/usr/bin/env bash

ROOT="/home/tahiti/SplaTAM"
cd "$ROOT" || {
  echo "Cannot open $ROOT"
}

mkdir -p "$ROOT/splatguard_artifacts/logs"
MASTER_LOG="$ROOT/splatguard_artifacts/logs/master_$(date +%Y%m%d_%H%M%S).log"

echo "Master log: $MASTER_LOG"

if /home/tahiti/SplaTAM/.conda_splatguard/bin/python -m splatguard.cli doctor 2>&1 | tee -a "$MASTER_LOG"; then
  echo "=== BUILD 41-RUN BASELINE MANIFEST ===" | tee -a "$MASTER_LOG"
  if /home/tahiti/SplaTAM/.conda_splatguard/bin/python -m splatguard.cli build-baseline 2>&1 | tee -a "$MASTER_LOG"; then
    echo "=== RUN BASELINE / RESUME COMPLETED RUNS ===" | tee -a "$MASTER_LOG"
    /home/tahiti/SplaTAM/.conda_splatguard/bin/python -m splatguard.cli run-baseline --retry-failed 2>&1 | tee -a "$MASTER_LOG"

    echo "=== LABEL FAILURES ===" | tee -a "$MASTER_LOG"
    if /home/tahiti/SplaTAM/.conda_splatguard/bin/python -m splatguard.cli label --horizon 10 2>&1 | tee -a "$MASTER_LOG"; then
      echo "=== TRAIN LOGISTIC, XGBOOST, AND TCN ===" | tee -a "$MASTER_LOG"
      if /home/tahiti/SplaTAM/.conda_splatguard/bin/python -m splatguard.cli train --window 10 2>&1 | tee -a "$MASTER_LOG"; then
        echo "=== FAST FEATURE ABLATIONS ===" | tee -a "$MASTER_LOG"
        /home/tahiti/SplaTAM/.conda_splatguard/bin/python -m splatguard.cli ablate 2>&1 | tee -a "$MASTER_LOG"

        echo "=== NSGA-II POLICY OPTIMIZATION ===" | tee -a "$MASTER_LOG"
        if /home/tahiti/SplaTAM/.conda_splatguard/bin/python -m splatguard.cli optimize 2>&1 | tee -a "$MASTER_LOG"; then
          echo "=== BUILD 14-RUN FINAL ONLINE MANIFEST ===" | tee -a "$MASTER_LOG"
          if /home/tahiti/SplaTAM/.conda_splatguard/bin/python -m splatguard.cli build-final 2>&1 | tee -a "$MASTER_LOG"; then
            echo "=== RUN FINAL ONLINE POLICIES / RESUME ===" | tee -a "$MASTER_LOG"
            /home/tahiti/SplaTAM/.conda_splatguard/bin/python -m splatguard.cli run-final --retry-failed 2>&1 | tee -a "$MASTER_LOG"
          fi
        fi
      fi
    fi
  fi
else
  echo "Doctor failed. Fix the reported environment checks, then rerun this script." | tee -a "$MASTER_LOG"
fi

echo "=== REPORTS AND STATUS ===" | tee -a "$MASTER_LOG"
/home/tahiti/SplaTAM/.conda_splatguard/bin/python -m splatguard.cli report 2>&1 | tee -a "$MASTER_LOG"
/home/tahiti/SplaTAM/.conda_splatguard/bin/python -m splatguard.cli status 2>&1 | tee -a "$MASTER_LOG"
/home/tahiti/SplaTAM/.conda_splatguard/bin/python -m splatguard.cli status --final 2>&1 | tee -a "$MASTER_LOG"

echo "=== FINISHED ===" | tee -a "$MASTER_LOG"
