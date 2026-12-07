#!/bin/bash
# Замеры для Лаб 6
set -e
cd "$(dirname "$0")"
LOG=run_all.log
: > "$LOG"

SETS="1000x500"
PROCS="1 4 9 16"

echo "== Замеры cg_cart ==" | tee -a "$LOG"
rm -f data/*/timings.csv
for d in $SETS; do
  for p in $PROCS; do
    for k in 1 2 3 4 5; do
      mpiexec --oversubscribe -n $p python3 cg_cart.py $d --max-iter 200 >> "$LOG"
    done
    echo "готово: набор $d, p=$p"
  done
done

echo "== Таблица и графики ==" | tee -a "$LOG"
python3 plot.py
