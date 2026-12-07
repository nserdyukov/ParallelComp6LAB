#!/usr/bin/env bash
# ЛР6: последовательный прогон сравнительного бенчмарка по наборам и числам процессов.
# Запускать ВНУТРИ WSL, чтобы избежать искажения переменных interop Windows->bash.
set -u
cd "$(dirname "$0")"

DATASET="${1:-2000x1000}"
PROCS="${2:-1 2 4 9 16}"

# Удаляем старые строки этого набора из CSV, чтобы не смешивать прогоны.
if [ -f report/compare.csv ]; then
  grep -v "^${DATASET}," report/compare.csv > report/compare.tmp && mv report/compare.tmp report/compare.csv
fi

# ВАЖНО: без --oversubscribe. На этой машине 16 ядер, p<=16 помещается штатно.
# --oversubscribe меняет привязку рангов к ядрам и для малых p (2..4) упаковывает
# их на несколько ядер -> ложное 100x замедление, не связанное с алгоритмом.
for p in ${PROCS}; do
  echo ">>> ${DATASET} p=${p}"
  mpiexec -n "${p}" python3 compare.py "${DATASET}"
done
