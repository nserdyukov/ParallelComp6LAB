#!/usr/bin/env python3
"""
ЛР6, диагностика. Замеряем ТОЛЬКО cg_full на наборе 2000x1000 и печатаем
каждый повтор, чтобы увидеть: стабильно ли медленно (структурно) или
один выброс (контейнер/планировщик).

Запуск: mpiexec [-n p] [--oversubscribe] python3 diag.py [reps]
"""
import common  # noqa: F401  (ставит OMP_NUM_THREADS=1 до numpy)
import sys
import numpy as np
from mpi4py import MPI
from compare import cg_full

def main():
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()
    reps = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    data_dir = common.resolve_dir("2000x1000")
    M, N = common.read_header(data_dir)
    A, b = common.read_data(data_dir, M, N)
    _ = A @ np.zeros(N)
    _ = A.T @ np.zeros(M)
    comm.Barrier()
    ts = []
    for _ in range(reps):
        comm.Barrier()
        t, it, rn = cg_full(comm, A, b, M, N, 1e-10, 500)
        ts.append(t)
    if rank == 0:
        print(f"p={size}  times=" + " ".join(f"{x:.4f}" for x in ts))
        print(f"p={size}  min={min(ts):.4f}  median={np.median(ts):.4f}  max={max(ts):.4f}")

if __name__ == "__main__":
    main()
