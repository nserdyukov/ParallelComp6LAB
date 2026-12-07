#!/usr/bin/env python3
"""
Генератор тестовых данных для ЛР №6.
"""
import sys
import argparse
import numpy as np
from pathlib import Path
import common

def main():
    parser = argparse.ArgumentParser(description="Генератор тестовых данных для ЛР6")
    parser.add_argument("M", type=int, default=1000, nargs="?")
    parser.add_argument("N", type=int, default=500, nargs="?")
    args = parser.parse_args()

    M, N = args.M, args.N
    name = f"{M}x{N}"
    out_dir = common.resolve_dir(name)
    out_dir.mkdir(parents=True, exist_ok=True)

    np.random.seed(42)
    A = np.random.randn(M, N) * 10.0
    # Сделаем матрицу хорошо обусловленной для CG
    # A^T A + alpha * I
    # Для простоты генерируем случайную систему
    b = np.random.randn(M) * 5.0

    np.save(out_dir / "matrix_A.npy", A)
    np.save(out_dir / "vector_b.npy", b)

    # Заголовок
    (out_dir / "in.dat").write_text(f"{M}\n{N}\n", encoding="utf-8")
    np.savetxt(out_dir / "AData.dat", A, fmt="%.15e")
    np.savetxt(out_dir / "bData.dat", b, fmt="%.15e")

    print(f"Сгенерирован набор {name} в {out_dir}")

if __name__ == "__main__":
    main()
