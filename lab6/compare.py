#!/usr/bin/env python3
"""
ЛР6, Этап 3.2: честное сравнение трёх реализаций МСГ на ОДНОМ наборе данных,
в ОДНОЙ среде, с прогревом BLAS перед замером.

Варианты:
  - cg_full  (ЛР3): 1D декомпозиция строк, Allreduce
  - cg_2d    (ЛР5): 2D блочная декомпозиция (Split), Reduce/Bcast
  - cg_cart  (ЛР6): 2D декартов тор (Create_cart), Sendrecv_replace

Запуск: mpiexec -n <p> python3 compare.py <M> <N>
"""
import common  # ставит OMP_NUM_THREADS=1 до numpy

import sys
import time
import numpy as np
from mpi4py import MPI


def aux(M, num):
    base, rem = divmod(M, num)
    rc = [base + (1 if i < rem else 0) for i in range(num)]
    dp = [sum(rc[:i]) for i in range(num)]
    return rc, dp


def cg_full(comm, A, b, M, N, tol, max_iter):
    """1D декомпозиция по строкам (ЛР3)."""
    size = comm.Get_size()
    rank = comm.Get_rank()
    rc, dp = aux(M, size)
    local = rc[rank]
    A_part = A[dp[rank]:dp[rank] + local, :]
    b_part = b[dp[rank]:dp[rank] + local]

    # Нормальные уравнения: (A^T A) x = A^T b
    x = np.zeros(N)
    r = comm.allreduce(A_part.T @ b_part, MPI.SUM)   # A^T b (полный, длина N)
    p = r.copy()
    rs = comm.allreduce(np.dot(r, r), MPI.SUM)
    iters = 0
    t = MPI.Wtime()
    for it in range(max_iter):
        iters = it + 1
        Ap_local = A_part @ p                         # локальные строки (A p)
        Mp = comm.allreduce(A_part.T @ Ap_local, MPI.SUM)  # A^T (A p), длина N
        pMp = comm.allreduce(np.dot(p, Mp), MPI.SUM)
        alpha = rs / pMp
        x += alpha * p
        r -= alpha * Mp
        rs_new = comm.allreduce(np.dot(r, r), MPI.SUM)
        if np.sqrt(rs_new) < tol:
            rs = rs_new
            break
        p = r + (rs_new / rs) * p
        rs = rs_new
    return MPI.Wtime() - t, iters, np.sqrt(rs)


def cg_2d(comm, A, b, M, N, tol, max_iter):
    """2D блочная декомпозиция через Split (ЛР5)."""
    size = comm.Get_size()
    rank = comm.Get_rank()
    nr = nc = int(round(np.sqrt(size)))
    gr, gc = divmod(rank, nc)
    rcM, dpM = aux(M, nr)
    rcN, dpN = aux(N, nc)
    rM, cN = rcM[gr], rcN[gc]
    A_part = A[dpM[gr]:dpM[gr] + rM, dpN[gc]:dpN[gc] + cN]
    b_part = b[dpM[gr]:dpM[gr] + rM] if gc == 0 else None

    comm_row = comm.Split(gr, rank)
    comm_col = comm.Split(gc, rank)

    def matvec(x):
        y = A_part @ x
        out = np.empty(rM)
        comm_row.Reduce([y, MPI.DOUBLE], [out, MPI.DOUBLE] if gc == 0 else None, MPI.SUM, 0)
        return out

    def matvecT(y):
        yrow = np.empty(rM)
        if gc == 0:
            yrow[:] = y
        comm_row.Bcast([yrow, MPI.DOUBLE], 0)
        x = A_part.T @ yrow
        out = np.empty(cN)
        comm_col.Reduce([x, MPI.DOUBLE], [out, MPI.DOUBLE] if gr == 0 else None, MPI.SUM, 0)
        return out

    x = np.zeros(cN) if gr == 0 else None
    r = matvecT(b_part)
    # r живёт в первой строке (gr==0)
    p = r.copy() if gr == 0 else None
    rs = comm.allreduce(np.dot(r, r) if gr == 0 else 0.0, MPI.SUM)
    iters = 0
    t = MPI.Wtime()
    for it in range(max_iter):
        iters = it + 1
        pcol = np.empty(cN)
        if gr == 0:
            pcol[:] = p
        comm_col.Bcast([pcol, MPI.DOUBLE], 0)
        y = matvec(pcol)
        q = matvecT(y)
        pq = comm.allreduce(np.dot(p, q) if gr == 0 else 0.0, MPI.SUM)
        alpha = rs / pq
        if gr == 0:
            x += alpha * p
            r -= alpha * q
        rs_new = comm.allreduce(np.dot(r, r) if gr == 0 else 0.0, MPI.SUM)
        if np.sqrt(rs_new) < tol:
            rs = rs_new
            break
        if gr == 0:
            p = r + (rs_new / rs) * p
        rs = rs_new
    return MPI.Wtime() - t, iters, np.sqrt(rs)


def cg_cart(comm, A, b, M, N, tol, max_iter):
    """2D декартов тор + Sendrecv_replace (ЛР6)."""
    size = comm.Get_size()
    rank = comm.Get_rank()
    nr = nc = int(round(np.sqrt(size)))
    cart = comm.Create_cart((nr, nc), (True, True), True)
    cr = cart.Get_rank()
    gr, gc = cart.Get_coords(cr)
    up, down = cart.Shift(0, 1)      # вертикаль (направление 0)
    left, right = cart.Shift(1, 1)   # горизонталь (направление 1)
    rcM, dpM = aux(M, nr)
    rcN, dpN = aux(N, nc)
    rM, cN = rcM[gr], rcN[gc]
    A_part = A[dpM[gr]:dpM[gr] + rM, dpN[gc]:dpN[gc] + cN]
    b_part = b[dpM[gr]:dpM[gr] + rM] if gc == 0 else np.zeros(rM)

    comm_row = cart.Sub((False, True))
    comm_col = cart.Sub((True, False))

    def ring_h(y):
        """Суммирование вдоль строки тора (по gc) через Sendrecv_replace."""
        s = y.copy(); buf = y.copy()
        for _ in range(nc - 1):
            cart.Sendrecv_replace(buf, dest=right, source=left)
            s += buf
        return s

    def ring_v(x):
        """Суммирование вдоль столбца тора (по gr) через Sendrecv_replace."""
        s = x.copy(); buf = x.copy()
        for _ in range(nr - 1):
            cart.Sendrecv_replace(buf, dest=down, source=up)
            s += buf
        return s

    def matvec(pcol):
        # y = A p : локально (rM), сумма по горизонтали -> на gc==0
        return ring_h(A_part @ pcol)

    def matvecT(y):
        # x = A^T y : вход y на gc==0, рассылка по строке, локально (cN),
        # сумма по вертикали -> на gr==0
        yrow = np.empty(rM)
        if gc == 0:
            yrow[:] = y
        comm_row.Bcast([yrow, MPI.DOUBLE], 0)
        return ring_v(A_part.T @ yrow)

    x = np.zeros(cN) if gr == 0 else None
    r = matvecT(b_part)
    p = r.copy() if gr == 0 else None
    rs = cart.allreduce(np.dot(r, r) if gr == 0 else 0.0, MPI.SUM)
    iters = 0
    t = MPI.Wtime()
    for it in range(max_iter):
        iters = it + 1
        pcol = np.empty(cN)
        if gr == 0:
            pcol[:] = p
        comm_col.Bcast([pcol, MPI.DOUBLE], 0)
        y = matvec(pcol)
        q = matvecT(y)
        pq = cart.allreduce(np.dot(p, q) if gr == 0 else 0.0, MPI.SUM)
        alpha = rs / pq
        if gr == 0:
            x += alpha * p
            r -= alpha * q
        rs_new = cart.allreduce(np.dot(r, r) if gr == 0 else 0.0, MPI.SUM)
        if np.sqrt(rs_new) < tol:
            rs = rs_new
            break
        if gr == 0:
            p = r + (rs_new / rs) * p
        rs = rs_new
    return MPI.Wtime() - t, iters, np.sqrt(rs)


def main():
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()
    dataset_name = sys.argv[1] if len(sys.argv) > 1 else "1000x500"
    data_dir = common.resolve_dir(dataset_name)
    M, N = common.read_header(data_dir)
    tol, max_iter = 1e-10, 500
    reps = 5

    A, b = common.read_data(data_dir, M, N)

    # Прогрев BLAS (снимает cold-start)
    _ = A @ np.zeros(N)
    _ = A.T @ np.zeros(M)
    comm.Barrier()

    results = {}
    for name, fn in [("cg_full", cg_full), ("cg_2d", cg_2d), ("cg_cart", cg_cart)]:
        if name in ("cg_2d", "cg_cart") and not common.is_perfect_square(size):
            continue
        try:
            fn(comm, A, b, M, N, tol, max_iter)  # прогрев функции
            ts = []
            for _ in range(reps):
                comm.Barrier()
                t, it, rn = fn(comm, A, b, M, N, tol, max_iter)
                ts.append(t)
            results[name] = (min(ts), it, rn)
        except Exception as e:
            if rank == 0:
                print(f"ОШИБКА {name}: {e}")
        comm.Barrier()

    if rank == 0:
        import csv
        from pathlib import Path
        out = Path(__file__).resolve().parent / "report" / "compare.csv"
        out.parent.mkdir(exist_ok=True)
        new = not out.exists()
        with open(out, "a", newline="") as f:
            w = csv.writer(f)
            if new:
                w.writerow(["dataset", "program", "procs", "M", "N", "t_kernel", "iters"])
            for name, (t, it, rn) in results.items():
                w.writerow([dataset_name, name, size, M, N, f"{t:.9f}", it])
        print(f"[{dataset_name}] p={size}: " + "  ".join(f"{n}={t:.6f}s(it={it})" for n, (t, it, rn) in results.items()))


if __name__ == "__main__":
    main()
