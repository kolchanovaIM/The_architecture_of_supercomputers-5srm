#!/usr/bin/env python3
from __future__ import annotations

import argparse
import glob
import os
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def parse_mpstat(path: str) -> dict[str, list[tuple[int, float]]]:
    # Возвращает {имя_ядра: [(шаг_сек, загрузка_pct), ...]}
    per_core: dict[str, list[tuple[int, float]]] = defaultdict(list)
    tick_counter: dict[str, int] = defaultdict(int)

    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            parts = line.split()
            if len(parts) < 4:
                continue
            # Типичная строка sysstat: <время> <CPU> %usr ... %idle
            cpu_idx = None
            for idx, tok in enumerate(parts):
                if tok == "all" or tok.isdigit():
                    cpu_idx = idx
                    break
            if cpu_idx is None:
                continue
            cpu_name = parts[cpu_idx]
            try:
                idle_val = float(parts[-1].replace(",", "."))
            except ValueError:
                continue
            busy_pct = max(0.0, min(100.0, 100.0 - idle_val))
            t_sec = tick_counter[cpu_name]
            tick_counter[cpu_name] += 1
            per_core[cpu_name].append((t_sec, busy_pct))

    return per_core


def main() -> None:
    parser = argparse.ArgumentParser(description="Графики загрузки ядер CPU по логам mpstat")
    parser.add_argument("--logs-glob", default="out/cpu_mpstat_*.log", help="Шаблон логов mpstat")
    parser.add_argument("--out-dir", default="out", help="Каталог сохранения PNG")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    files = sorted(glob.glob(args.logs_glob))
    if not files:
        print("Логи mpstat не найдены.")
        return

    for path in files:
        host = os.path.basename(path).replace("cpu_mpstat_", "").replace(".log", "")
        cores_data = parse_mpstat(path)
        core_ids = sorted([c for c in cores_data.keys() if c != "all"], key=lambda x: int(x))
        if not core_ids:
            continue

        fig, ax = plt.subplots(figsize=(10.5, 5.2))
        for cid in core_ids:
            pts = cores_data[cid]
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            ax.plot(xs, ys, marker="o", linewidth=1.8, label=f"Ядро {cid}")

        ax.set_xlabel("Время от начала замера, с")
        ax.set_ylabel("Загрузка ядра (100% - idle), %")
        ax.set_title(f"Загруженность ядер процессора на узле {host}")
        ax.set_ylim(0, 105)
        ax.grid(True, linestyle="--", alpha=0.45)
        ax.legend(loc="best", fontsize=8.5)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        fig.tight_layout()
        out_png = os.path.join(args.out_dir, f"core_usage_{host}.png")
        fig.savefig(out_png, dpi=200)
        plt.close(fig)

    print("Графики загрузки ядер сохранены.")


if __name__ == "__main__":
    main()
