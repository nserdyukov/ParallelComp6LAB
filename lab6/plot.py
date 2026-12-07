#!/usr/bin/env python3
"""
ЛР6. Сравнительные графики МСГ по данным report/compare.csv для наборов 1000x500 и 2000x1000.
"""
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
REPORT = HERE / "report"
OUT = REPORT / "plots"
OUT.mkdir(parents=True, exist_ok=True)
CSV = REPORT / "compare.csv"

LABELS = {
    "cg_full": "МСГ 1D (ЛР3, Allreduce)",
    "cg_2d": "МСГ 2D (ЛР5, Split)",
    "cg_cart": "МСГ тор (ЛР6, Sendrecv_replace)",
}
ORDER = ["cg_full", "cg_2d", "cg_cart"]


def load():
    datasets = {}  # ds_name -> prog -> {p: (t, iters)}
    with open(CSV, newline="") as f:
        for r in csv.DictReader(f):
            ds = r["dataset"]
            prog = r["program"]
            p = int(r["procs"])
            t = float(r["t_kernel"])
            it = int(r["iters"])
            dprog = datasets.setdefault(ds, {}).setdefault(prog, {})
            cur = dprog.get(p)
            if cur is None or t < cur[0]:
                dprog[p] = (t, it)
    return datasets


def main():
    datasets = load()
    if not datasets:
        print("Нет данных в report/compare.csv")
        return

    md = ["# Сравнение МСГ: ЛР3 vs ЛР5 vs ЛР6 (Все наборы)\n\n"]

    for ds, data in datasets.items():
        md.append(f"## Набор данных: {ds}\n\n")
        md.append("| Реализация | p | Время ядра, с | Итерации | Ускорение | Эффективность |\n")
        md.append("|---|---|---|---|---|---|\n")
        for prog in ORDER:
            if prog not in data or 1 not in data[prog]:
                continue
            t1 = data[prog][1][0]
            for p in sorted(data[prog]):
                t, it = data[prog][p]
                sp = t1 / t if t > 0 else 0.0
                eff = sp / p
                md.append(f"| {LABELS[prog]} | {p} | {t:.6f} | {it} | {sp:.3f} | {eff:.3f} |\n")
        md.append("\n")

        # Графики для каждого набора
        all_ps = sorted({p for prog in data for p in data[prog]})
        if not all_ps:
            continue

        # Ускорение
        fig, ax = plt.subplots(figsize=(7, 4.5))
        for prog in ORDER:
            if prog not in data or 1 not in data[prog]:
                continue
            t1 = data[prog][1][0]
            ps = sorted(data[prog])
            sps = [t1 / data[prog][p][0] for p in ps]
            ax.plot(ps, sps, "-o", label=LABELS[prog], markersize=5)
        ax.plot([1, max(all_ps)], [1, max(all_ps)], "k--", alpha=0.5, label="идеал y = p")
        ax.set_xlabel("число процессов p")
        ax.set_ylabel("Speedup")
        ax.set_title(f"Ускорение МСГ (набор {ds})")
        ax.set_xticks(all_ps)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(OUT / f"speedup_{ds}.png", dpi=150)
        plt.close(fig)

        # Эффективность
        fig, ax = plt.subplots(figsize=(7, 4.5))
        for prog in ORDER:
            if prog not in data or 1 not in data[prog]:
                continue
            t1 = data[prog][1][0]
            ps = sorted(data[prog])
            effs = [(t1 / data[prog][p][0]) / p for p in ps]
            ax.plot(ps, effs, "-o", label=LABELS[prog], markersize=5)
        ax.axhline(1.0, color="k", ls="--", alpha=0.5, label="эффективность 1.0")
        ax.set_xlabel("число процессов p")
        ax.set_ylabel("Efficiency")
        ax.set_title(f"Эффективность МСГ (набор {ds})")
        ax.set_xticks(all_ps)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(OUT / f"efficiency_{ds}.png", dpi=150)
        plt.close(fig)

    (REPORT / "results.md").write_text("".join(md), encoding="utf-8")
    print("Таблица и графики для всех наборов успешно сохранены.")


if __name__ == "__main__":
    main()
