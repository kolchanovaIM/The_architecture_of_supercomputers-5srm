#!/usr/bin/env python3
from __future__ import annotations

import argparse
import glob
import math
import os
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def parse_proc_stat(path: str) -> dict[str, list[tuple[int, float]]]:
    snapshots: list[dict[str, tuple[int, int]]] = []
    cur: dict[str, tuple[int, int]] = {}

    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if line.startswith("===") and line.endswith("==="):
                if cur:
                    snapshots.append(cur)
                    cur = {}
                continue
            parts = line.split()
            if len(parts) < 5 or not parts[0].startswith("cpu") or parts[0] == "cpu":
                continue
            cpu = parts[0]
            vals = [int(x) for x in parts[1:] if x.isdigit()]
            if len(vals) < 4:
                continue
            idle_all = vals[3] + (vals[4] if len(vals) > 4 else 0)
            total_all = sum(vals)
            cur[cpu] = (total_all, idle_all)

    if cur:
        snapshots.append(cur)

    series: dict[str, list[tuple[int, float]]] = defaultdict(list)
    for i in range(1, len(snapshots)):
        prev = snapshots[i - 1]
        curr = snapshots[i]
        for cpu, (t1, i1) in curr.items():
            if cpu not in prev:
                continue
            t0, i0 = prev[cpu]
            dt = t1 - t0
            di = i1 - i0
            if dt > 0:
                busy = max(0.0, min(100.0, (dt - di) / dt * 100.0))
                series[cpu].append((i, round(busy, 1)))

    return series


def build_step_points(vals: list[float]) -> tuple[list[float], list[float]]:
    if not vals:
        return [0.0], [0.0]
    xs = [0.0]
    ys = [vals[0]]
    for idx, v in enumerate(vals, start=1):
        xs.extend([float(idx - 1), float(idx)])
        ys.extend([v, v])
    return xs, ys


def main() -> None:
    parser = argparse.ArgumentParser(description="Ступенчатые графики нагрузки ядер по /proc/stat")
    parser.add_argument("--stat-glob", default="out/proc_stat_*.log")
    parser.add_argument("--out-dir", default="out")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    files = sorted(glob.glob(args.stat_glob))

    for path in files:
        host = os.path.basename(path).replace("proc_stat_", "").replace(".log", "")
        cores = parse_proc_stat(path)
        core_names = sorted(cores.keys(), key=lambda c: int(c.replace("cpu", "")))
        if not core_names:
            continue

        n = len(core_names)
        cols = min(2, n)
        rows = math.ceil(n / cols)
        fig, axes = plt.subplots(rows, cols, figsize=(6.2 * cols, 4.2 * rows), squeeze=False)

        for idx, cname in enumerate(core_names):
            r_i, c_i = divmod(idx, cols)
            ax = axes[r_i][c_i]
            raw_vals = [p[1] for p in cores[cname]]
            if not raw_vals:
                continue

            avg_val = round(sum(raw_vals) / len(raw_vals), 1)
            avg_vals = [avg_val for _ in raw_vals]

            xs_main, ys_main = build_step_points(raw_vals)
            xs_avg, ys_avg = build_step_points(avg_vals)

            ax.plot(xs_main, ys_main, color="#111111", linewidth=2.4)
            ax.plot(xs_avg, ys_avg, color="#111111", linewidth=1.6, linestyle=":")

            ax.set_xlim(0, len(raw_vals))
            ax.set_ylim(0, max(105.0, max(raw_vals) * 1.15))
            ax.set_xlabel("Время, с")
            ax.set_ylabel("Загрузка, %")
            ax.set_title(f"График нагрузки {cname} ({host})", fontsize=10)
            ax.grid(True, linestyle="-", linewidth=0.5, alpha=0.5)

        for idx in range(n, rows * cols):
            r_i, c_i = divmod(idx, cols)
            axes[r_i][c_i].set_visible(False)

        fig.tight_layout()
        fig.savefig(os.path.join(args.out_dir, f"core_load_{host}.png"), dpi=200)
        plt.close(fig)

    print("Все файлы сохранены.")


if __name__ == "__main__":
    main()
