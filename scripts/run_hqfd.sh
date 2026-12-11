#!/usr/bin/env bash
# Every method on the four HQFD orders (Tab. 1 and Tab. 2 of the paper).
#
#   HQFD_ROOT=/path/to/HQFD bash scripts/run_hqfd.sh
#   METHODS="cfd_rr" ORDERS="chronological random" SEEDS="0 1 2" bash scripts/run_hqfd.sh
#
# Runs are sequential on the GPU selected by CUDA_VISIBLE_DEVICES. Logs go to logs/.
set -euo pipefail
cd "$(dirname "$0")/.."

METHODS=${METHODS:-"cfd_rr finetune icarl"}
ORDERS=${ORDERS:-"chronological gan_first diffusion_first random"}
SEEDS=${SEEDS:-"0"}
PYTHON=${PYTHON:-python}

mkdir -p logs
for seed in $SEEDS; do
  for order in $ORDERS; do
    for method in $METHODS; do
      log="logs/hqfd_${order}_${method}_seed${seed}.log"
      echo ">>> $method | $order | seed $seed  (log: $log)"
      "$PYTHON" train.py --method "$method" --order "$order" --seed "$seed" "$@" 2>&1 | tee "$log"
    done
  done
done
"$PYTHON" summarize.py
