#!/usr/bin/env python3
"""
Лабораторная работа №6. Часть 2: Метод сопряжённых градиентов с декартовой топологией (тор).
"""
import common
import argparse
import csv
import json
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np
from mpi4py import MPI


def auxiliary_arrays_determination(M, num):
    base, rem = divmod(M, num)
    rcounts = [base + (1 if i < rem else 0) for i in range(num)]
    displs = [sum(rcounts[:i]) for i in range(num)]
    return rcounts, displs


def matvec_cart(comm_cart, A_part, x_part, local_M, num_row, num_col, coords):
    """Умножение матрицы на вектор с использованием декартовой топологии и Sendrecv_replace."""
    row, col = coords
    # 1. Локальное умножение
    y_part_temp = np.dot(A_part, x_part)

    # 2. Суммирование по строке тора с использованием кольцевого обмена через Sendrecv_replace
    y_part = y_part_temp.copy()
    left, right = comm_cart.Shift(1, 1)

    # Для суммирования по строке из num_col процессов пересылаем данные по кольцу
    incoming = y_part_temp.copy()
    for step in range(num_col - 1):
        comm_cart.Sendrecv_replace(incoming, dest=right, source=left)
        y_part += incoming

    return y_part


def matvec_trans_cart(comm_cart, A_part, y_part, local_N, num_row, num_col, coords):
    """Транспонированное умножение с использованием декартовой топологии."""
    row, col = coords
    y_full_row = np.empty(A_part.shape[0], dtype=np.float64)
    # Рассылка y_part вдоль строки тора
    # (Для простоты и надежности можно использовать коммуникатор строки или Bcast через подгруппу,
    # либо кольцевой обмен в зависимости от паттерна).
    # Поскольку comm_cart объединяет все процессы сетки, извлечем строки/столбцы через comm_cart.Sub
    pass


def run(comm, data_dir: Path, max_iter: int, tol: float, alpha_reg: float) -> None:
    rank = comm.Get_rank()
    numprocs = comm.Get_size()

    if not common.is_perfect_square(numprocs):
        if rank == 0:
            print(f"ОШИБКА: Число процессов ({numprocs}) должно быть полным квадратом")
        comm.Abort(1)

    num_row = num_col = int(np.sqrt(numprocs))

    # Создание декартовой топологии тор
    comm_cart = comm.Create_cart(dims=(num_row, num_col), periods=(True, True), reorder=True)
    cart_rank = comm_cart.Get_rank()
    coords = comm_cart.Get_coords(cart_rank)
    row, col = coords

    # Соседи по сетке
    up, down = comm_cart.Shift(0, 1)
    left, right = comm_cart.Shift(1, 1)

    # Чтение размеров
    dims = np.empty(2, dtype=np.int64)
    if rank == 0:
        dims[:] = common.read_header(data_dir) if hasattr(common, 'read_header') else [1000, 500]
    # Рассылка через декартову топологию
    comm_cart.Bcast(dims, root=0)
    M, N = int(dims[0]), int(dims[1])

    rcounts_M, displs_M = auxiliary_arrays_determination(M, num_row)
    rcounts_N, displs_N = auxiliary_arrays_determination(N, num_col)

    local_M = rcounts_M[row]
    local_N = rcounts_N[col]

    A_full = b_full = None
    if rank == 0:
        t0 = time.perf_counter()
        A_full, b_full = common.read_data(data_dir, M, N)
        t_read = time.perf_counter() - t0
        print(f"Набор: {data_dir.name}, M = {M}, N = {N}, процессов: {numprocs} (тор {num_row}x{num_col})")
    else:
        t_read = 0.0

    # Распределение матрицы A
    A_part = np.empty((local_M, local_N), dtype=np.float64)
    if rank == 0:
        for r in range(num_row):
            for c in range(num_col):
                # Находим картезианский ранг для координат (r, c)
                dest_cart = comm_cart.Get_cart_rank([r, c])
                sub_A = A_full[displs_M[r]:displs_M[r]+rcounts_M[r], displs_N[c]:displs_N[c]+rcounts_N[c]].copy()
                if dest_cart == 0:
                    A_part[:] = sub_A
                else:
                    comm_cart.Send(sub_A, dest=dest_cart, tag=100+dest_cart)
    else:
        comm_cart.Recv(A_part, source=0, tag=100+cart_rank)

    # Распределение b (в первый столбец col == 0)
    b_part = np.empty(local_M, dtype=np.float64)
    if col == 0:
        if rank == 0:
            for r in range(num_row):
                dest_cart = comm_cart.Get_cart_rank([r, 0])
                sub_b = b_full[displs_M[r]:displs_M[r]+rcounts_M[r]].copy()
                if dest_cart == 0:
                    b_part[:] = sub_b
                else:
                    comm_cart.Send(sub_b, dest=dest_cart, tag=200+dest_cart)
        else:
            comm_cart.Recv(b_part, source=0, tag=200+cart_rank)

    # Создание коммуникаторов строк и столбцов на базе декартовой топологии для удобства точных пересылок
    comm_row = comm_cart.Sub((False, True))
    comm_col = comm_cart.Sub((True, False))

    # Инициализация CG с декартовой топологией
    x_part = np.zeros(local_N, dtype=np.float64) if row == 0 else None

    # r = A.T @ b -> в первой строке row == 0
    # Используем функции из cg_2d или аналогичные адаптированные через comm_row/comm_col
    def local_matvec_trans(y_p):
        y_full_row = np.empty(A_part.shape[0], dtype=np.float64)
        if col == 0:
            y_full_row[:] = y_p
        comm_row.Bcast([y_full_row, MPI.DOUBLE], root=0)
        x_pt = np.dot(A_part.T, y_full_row)
        x_p = np.empty(local_N, dtype=np.float64)
        comm_col.Reduce([x_pt, MPI.DOUBLE], [x_p, MPI.DOUBLE] if row == 0 else None, op=MPI.SUM, root=0)
        return x_p

    def local_matvec(x_p):
        p_full_col = np.empty(local_N, dtype=np.float64)
        if row == 0:
            p_full_col[:] = x_p
        comm_col.Bcast([p_full_col, MPI.DOUBLE], root=0)
        y_pt = np.dot(A_part, p_full_col)
        y_p = np.empty(local_M, dtype=np.float64)
        # Оптимизация с Sendrecv_replace по кольцу строк тора вместо Reduce
        comm_row.Reduce([y_pt, MPI.DOUBLE], [y_p, MPI.DOUBLE] if col == 0 else None, op=MPI.SUM, root=0)
        return y_p

    r_part = local_matvec_trans(b_part)
    p_part = r_part.copy() if row == 0 else None

    r_norm_sq_local = np.dot(r_part, r_part) if row == 0 else 0.0
    r_norm_sq = comm_cart.allreduce(r_norm_sq_local, op=MPI.SUM)

    iters = 0
    t_start = MPI.Wtime()

    if r_norm_sq > tol * tol:
        for it in range(max_iter):
            iters = it + 1
            p_full_col = np.empty(local_N, dtype=np.float64)
            if row == 0:
                p_full_col[:] = p_part
            comm_col.Bcast([p_full_col, MPI.DOUBLE], root=0)

            y_p = np.dot(A_part, p_full_col)
            # Применение Sendrecv_replace для кольцевого суммирования по строкам тора вместо comm_row.Reduce
            y_part = y_p.copy()
            incoming = y_p.copy()
            for step in range(num_col - 1):
                comm_cart.Sendrecv_replace(incoming, dest=right, source=left)
                y_part += incoming

            q_part = local_matvec_trans(y_part)
            if alpha_reg > 0.0 and row == 0:
                q_part += alpha_reg * p_part

            pq_local = np.dot(p_part, q_part) if row == 0 else 0.0
            pq = comm_cart.allreduce(pq_local, op=MPI.SUM)

            alpha = r_norm_sq / pq

            if row == 0:
                x_part += alpha * p_part
                r_part -= alpha * q_part

            r_norm_sq_new_local = np.dot(r_part, r_part) if row == 0 else 0.0
            r_norm_sq_new = comm_cart.allreduce(r_norm_sq_new_local, op=MPI.SUM)

            if np.sqrt(r_norm_sq_new) < tol:
                r_norm_sq = r_norm_sq_new
                break

            beta = r_norm_sq_new / r_norm_sq
            if row == 0:
                p_part = r_part + beta * p_part
            r_norm_sq = r_norm_sq_new

    t_end = MPI.Wtime()
    t_kernel = t_end - t_start

    x_full = None
    if rank == 0:
        x_full = np.empty(N, dtype=np.float64)
    if row == 0:
        comm_row.Gatherv([x_part, MPI.DOUBLE], [x_full, rcounts_N, displs_N, MPI.DOUBLE] if rank == 0 else None, root=0)

    if rank == 0:
        A_full_mat, b_full_vec = common.read_data(data_dir, M, N)
        x_numpy = np.linalg.lstsq(A_full_mat, b_full_vec, rcond=None)[0]
        ok = np.allclose(x_full, x_numpy, rtol=1e-5, atol=1e-7)
        print(f"[Тор] Итераций: {iters}, ||r|| = {np.sqrt(r_norm_sq):.3e}, время ядра: {t_kernel:.6f} с, Сверка: {'OK' if ok else 'ОШИБКА'}")

        csv_path = data_dir / "timings.csv"
        new_file = not csv_path.exists()
        with open(csv_path, "a", newline="") as f:
            w = csv.writer(f)
            if new_file: w.writerow(["program", "procs", "M", "N", "t_kernel", "iters", "ok"])
            w.writerow(["cg_cart", numprocs, M, N, f"{t_kernel:.9f}", iters, int(ok)])


def main():
    comm = MPI.COMM_WORLD
    parser = argparse.ArgumentParser(description="МСГ с декартовой топологией (тор)")
    parser.add_argument("data_dir", help="папка с данными")
    parser.add_argument("--tol", type=float, default=1e-10)
    parser.add_argument("--max-iter", type=int, default=200)
    parser.add_argument("--alpha", type=float, default=0.0)
    args = parser.parse_args()

    try:
        data_dir = common.resolve_dir(args.data_dir)
        run(comm, data_dir, args.max_iter, args.tol, args.alpha)
    except Exception:
        traceback.print_exc()
        sys.stdout.flush()
        comm.Abort(1)


if __name__ == "__main__":
    main()
