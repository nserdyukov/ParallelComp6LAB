#!/usr/bin/env python3
"""
Лабораторная работа №6. Часть 1: Базовые операции с декартовой топологией (Create_cart, Shift, Sendrecv_replace).
"""
import common
import sys
import argparse
import numpy as np
from mpi4py import MPI


def run_cart_demo(comm):
    rank = comm.Get_rank()
    numprocs = comm.Get_size()

    if not common.is_perfect_square(numprocs):
        if rank == 0:
            print(f"ОШИБКА: Число процессов ({numprocs}) должно быть полным квадратом.")
        comm.Abort(1)

    num_row = num_col = int(np.sqrt(numprocs))

    # Этап 1.1: Создание декартовой топологии типа "тор"
    comm_cart = comm.Create_cart(dims=(num_row, num_col), periods=(True, True), reorder=True)
    cart_rank = comm_cart.Get_rank()
    coords = comm_cart.Get_coords(cart_rank)

    # Этап 1.2: Определение соседей с помощью Shift
    # направление 0 (вертикаль): смещение на 1 (вверх/вниз)
    up, down = comm_cart.Shift(0, 1)
    # направление 1 (горизонталь): смещение на 1 (влево/вправо)
    left, right = comm_cart.Shift(1, 1)

    print(f"Исходный rank {rank:2d} -> Картезианский rank {cart_rank:2d}, coords={coords} | "
          f"Up={up}, Down={down}, Left={left}, Right={right}")

    # Этап 1.3: Кольцевой обмен с использованием Sendrecv_replace (по горизонтали)
    # Каждый процесс создает число, равное своему декартовому рангу
    val = np.array([float(cart_rank)], dtype=np.float64)
    total_sum = val[0]

    current_val = val.copy()
    for step in range(num_col - 1):
        # Передаем правому соседу, принимаем от левого
        comm_cart.Sendrecv_replace(current_val, dest=right, source=left)
        total_sum += current_val[0]

    print(f"Картезианский rank {cart_rank}: сумма по кольцу = {total_sum}")


def main():
    comm = MPI.COMM_WORLD
    try:
        run_cart_demo(comm)
    except Exception as e:
        import traceback
        traceback.print_exc()
        comm.Abort(1)


if __name__ == "__main__":
    main()
