#!/usr/bin/env python3
"""
Общие утилиты и вспомогательные функции для Лабораторной работы №6.
"""
import os
import sys
from pathlib import Path
import numpy as np

# Принудительно отключаем многопоточность BLAS во избежание конфликтов с MPI
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"


def is_perfect_square(n: int) -> bool:
    root = int(np.sqrt(n))
    return root * root == n


def auxiliary_arrays_determination(M, num):
    base, rem = divmod(M, num)
    rcounts = [base + (1 if i < rem else 0) for i in range(num)]
    displs = [sum(rcounts[:i]) for i in range(num)]
    return rcounts, displs


def resolve_dir(arg: str) -> Path:
    p = Path(arg)
    if p.is_dir():
        return p.resolve()
    p = Path(__file__).resolve().parent / "data" / arg
    if p.is_dir():
        return p
    sys.exit(f"Папка с данными не найдена: {arg}")


def read_header(data_dir: Path):
    M, N = (int(v) for v in (data_dir / "in.dat").read_text().split()[:2])
    return M, N


def read_array(path: Path, count: int) -> np.ndarray:
    if path.stat().st_size == count * 8:
        return np.fromfile(path, dtype=np.float64)
    return np.fromfile(path, dtype=np.float64, sep=" ")


def read_data(data_dir: Path, M: int, N: int):
    A = np.loadtxt(data_dir / "AData.dat") if (data_dir / "AData.dat").exists() else np.load(data_dir / "matrix_A.npy")
    b = np.loadtxt(data_dir / "bData.dat") if (data_dir / "bData.dat").exists() else np.load(data_dir / "vector_b.npy")
    return A, b
