#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import glob
import os
import statistics
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

MODE_ORDER = {"seq": 0, "omp": 1, "mpi": 2, "mpi+omp": 3}
MODE_COLORS = {
    "seq": "#4c78a8",
    "omp": "#54a24b",
    "mpi": "#e45756",
    "mpi+omp": "#f58518",
}
RANK_COLORS = {
    1: "#54a24b",
    2: "#2b5c8f",
    3: "#805ad5",
    4: "#f58518",
}
DEFAULT_COLOR = "#72b7b2"


def read_top_nodes(top_csv: str) -> list[dict]:
    rows = []
    with open(top_csv, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if not row or not row.get("node_id") or not row.get("betweenness"):
                continue
            rows.append(
                {
                    "rank": int(row["rank"].strip()),
                    "node_id": row["node_id"].strip(),
                    "betweenness": float(row["betweenness"].strip()),
                }
            )
    rows.sort(key=lambda r: r["rank"])
    return rows


def plot_top_100(top_csv: str, out_png: str) -> None:
    rows = read_top_nodes(top_csv)
    if not rows:
        return

    ranks = [r["rank"] for r in rows]
    values = [r["betweenness"] for r in rows]

    v_min = min(values)
    v_max = max(values)
    span = v_max - v_min
    pad = span * 0.15 if span > 0 else max(abs(v_max) * 0.01, 1.0)
    y_min = max(0.0, v_min - pad)
    y_max = v_max + pad

    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    ax.set_axisbelow(True)
    ax.bar(ranks, values, color="#2b5c8f", width=0.82, alpha=0.85)
    ax.plot(ranks, values, color="#c92a2a", linewidth=1.4)

    ax.set_xlabel("Ранг узла")
    ax.set_ylabel("Betweenness Centrality")
    ax.set_title(f"Распределение центральности по посредничеству для топ-{len(rows)} узлов", pad=12)
    ax.set_xlim(0, len(rows) + 1)
    ax.set_ylim(y_min, y_max)
    ax.ticklabel_format(axis="y", style="sci", scilimits=(0, 0), useOffset=False)
    ax.grid(axis="y", linestyle="--", alpha=0.45)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout()
    fig.savefig(out_png, dpi=200)
    plt.close(fig)

def plot_top_nodes(top_csv: str, out_png: str) -> None:
    rows = read_top_nodes(top_csv)[:10]
    if not rows:
        return

    ordered = list(reversed(rows))
    labels = [f"Узел {r['node_id']} (#{r['rank']})" for r in ordered]
    values = [r["betweenness"] for r in ordered]

    fig, ax = plt.subplots(figsize=(9.8, 5.5))
    ax.set_axisbelow(True)
    bars = ax.barh(labels, values, color="#2b5c8f", height=0.68)

    for bar in bars:
        w = bar.get_width()
        ax.text(
            w,
            bar.get_y() + bar.get_height() / 2.0,
            f"  {w:.2f}",
            va="center",
            ha="left",
            fontsize=9,
        )

    ax.set_xlabel("Betweenness Centrality")
    ax.set_title("Топ критических перекрёстков по центральности по посредничеству", pad=12)
    ax.grid(axis="x", linestyle="--", alpha=0.45)
    ax.margins(x=0.22)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout()
    fig.savefig(out_png, dpi=200)
    plt.close(fig)


def read_runs(runs_csv: str) -> list[dict]:
    rows = []
    with open(runs_csv, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if not row or not row.get("mode") or not row.get("compute_sec"):
                continue
            rows.append(
                {
                    "mode": row["mode"].strip(),
                    "vertices": int(row["vertices"].strip()),
                    "edges": int(row["edges"].strip()),
                    "k": int(row["k"].strip()),
                    "mpi_ranks": int(row["mpi_ranks"].strip()),
                    "omp_threads": int(row["omp_threads"].strip()),
                    "compute_sec": float(row["compute_sec"].strip()),
                    "checksum": row["checksum"].strip(),
                }
            )
    return rows


def filter_latest_dataset(rows: list[dict], k_filter: int | None) -> list[dict]:
    filtered = [r for r in rows if k_filter is None or r["k"] == k_filter]
    if not filtered:
        return []
    last = filtered[-1]
    target = (last["vertices"], last["edges"], last["k"])
    return [r for r in filtered if (r["vertices"], r["edges"], r["k"]) == target]


def find_strict_seq_time(rows: list[dict]) -> float:
    for r in rows:
        if (
            r["mode"] == "seq"
            and r["mpi_ranks"] == 1
            and r["omp_threads"] == 1
            and r["compute_sec"] > 0.0
        ):
            return r["compute_sec"]

    available = ", ".join(f"{r['mode']}(r={r['mpi_ranks']},t={r['omp_threads']})" for r in rows)
    raise ValueError(
        "В выбранной серии замеров отсутствует базовая запись seq (r=1, t=1). "
        f"Доступные конфигурации: [{available}]."
    )


def aggregate_runs_detailed(rows: list[dict]) -> tuple[list[dict], float]:
    grouped: dict[tuple[str, int, int], list[dict]] = {}
    for item in rows:
        key = (item["mode"], item["mpi_ranks"], item["omp_threads"])
        grouped.setdefault(key, []).append(item)

    agg = []
    for (mode, ranks, threads), group in grouped.items():
        times = [g["compute_sec"] for g in group]
        med = statistics.median(times)
        total_p = ranks * threads

        agg.append(
            {
                "mode": mode,
                "vertices": group[0]["vertices"],
                "edges": group[0]["edges"],
                "k": group[0]["k"],
                "mpi_ranks": ranks,
                "omp_threads": threads,
                "total_threads": total_p,
                "repeats": len(times),
                "compute_sec": med,
                "min_sec": min(times),
                "max_sec": max(times),
            }
        )

    agg.sort(
        key=lambda r: (
            MODE_ORDER.get(r["mode"], 99),
            r["mpi_ranks"],
            r["omp_threads"],
        )
    )

    seq_time = find_strict_seq_time(agg)

    for r in agg:
        t_med = r["compute_sec"]
        r["speedup_total"] = (seq_time / t_med) if t_med > 0.0 else 0.0

    return agg, seq_time


def make_bar_label(row: dict) -> str:
    if row["mode"] == "mpi":
        return f"mpi\nr={row['mpi_ranks']}\n({row['total_threads']}p)"
    return f"{row['mode']}\nr={row['mpi_ranks']}, t={row['omp_threads']}\n({row['total_threads']}p)"


def plot_scaling_and_speedup(
    rows: list[dict],
    seq_time: float,
    out_png: str,
    title_suffix: str = "",
) -> None:
    labels = [make_bar_label(r) for r in rows]
    times = [r["compute_sec"] for r in rows]
    speedups = [r["speedup_total"] for r in rows]
    colors = [MODE_COLORS.get(r["mode"], DEFAULT_COLOR) for r in rows]

    has_repeats = any(r["repeats"] > 1 for r in rows)
    yerr = (
        [
            [max(0.0, r["compute_sec"] - r["min_sec"]) for r in rows],
            [max(0.0, r["max_sec"] - r["compute_sec"]) for r in rows],
        ]
        if has_repeats
        else None
    )

    fig_w = max(12.0, 1.35 * len(rows) + 3.5)
    fig, (ax_t, ax_s) = plt.subplots(1, 2, figsize=(fig_w, 6.2))

    ax_t.set_axisbelow(True)
    bars_t = ax_t.bar(
        range(len(rows)),
        times,
        color=colors,
        edgecolor="#2d3748",
        linewidth=0.6,
        yerr=yerr,
        capsize=3 if has_repeats else 0,
        error_kw={"ecolor": "#1a202c", "elinewidth": 0.9},
    )
    max_y_t = max(r["max_sec"] for r in rows) if rows else 1.0
    for idx, bar in enumerate(bars_t):
        top_y = rows[idx]["max_sec"] if has_repeats else bar.get_height()
        ax_t.text(
            bar.get_x() + bar.get_width() / 2.0,
            top_y + max_y_t * 0.018,
            f"{times[idx]:.3f} с",
            ha="center",
            va="bottom",
            fontsize=8.2,
        )
    ax_t.set_xticks(range(len(rows)))
    ax_t.set_xticklabels(labels, fontsize=8.2)
    ax_t.set_ylabel("Время вычислений, с")
    ax_t.set_title("Время выполнения", pad=10)
    ax_t.set_ylim(0, max_y_t * 1.18)
    ax_t.grid(axis="y", linestyle="--", alpha=0.45)
    ax_t.spines["top"].set_visible(False)
    ax_t.spines["right"].set_visible(False)

    ax_s.set_axisbelow(True)
    bars_s = ax_s.bar(
        range(len(rows)),
        speedups,
        color=colors,
        edgecolor="#2d3748",
        linewidth=0.6,
    )
    max_y_s = max(speedups) if speedups else 1.0
    for idx, bar in enumerate(bars_s):
        ax_s.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + max_y_s * 0.018,
            f"{speedups[idx]:.2f}x",
            ha="center",
            va="bottom",
            fontsize=8.2,
        )
    ax_s.axhline(1.0, color="#4a5568", linestyle=":", linewidth=1.1)
    ax_s.set_xticks(range(len(rows)))
    ax_s.set_xticklabels(labels, fontsize=8.2)
    ax_s.set_ylabel("Ускорение")
    ax_s.set_title("Ускорение относительно seq", pad=10)
    ax_s.set_ylim(0, max_y_s * 1.18)
    ax_s.grid(axis="y", linestyle="--", alpha=0.45)
    ax_s.spines["top"].set_visible(False)
    ax_s.spines["right"].set_visible(False)

    legend_handles = [
        Patch(facecolor=MODE_COLORS[m], edgecolor="#2d3748", label=m)
        for m in ("seq", "omp", "mpi", "mpi+omp")
        if any(r["mode"] == m for r in rows)
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.99),
        ncol=len(legend_handles),
        frameon=False,
        fontsize=9.5,
    )

    suffix_str = f" — {title_suffix}" if title_suffix else ""
    fig.suptitle(
        f"Масштабирование алгоритма Брандеса{suffix_str}",
        y=0.935,
        fontsize=11.5,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.88])
    fig.savefig(out_png, dpi=200)
    plt.close(fig)


def plot_scaling_mpi_only(rows: list[dict], seq_time: float, out_dir: str) -> None:
    mpi_rows = [r for r in rows if r["mode"] == "mpi"]
    if not mpi_rows:
        return

    seq_rows = [r for r in rows if r["mode"] == "seq" and r["mpi_ranks"] == 1 and r["omp_threads"] == 1]
    subset = seq_rows + mpi_rows
    subset.sort(
        key=lambda r: (
            MODE_ORDER.get(r["mode"], 99),
            r["mpi_ranks"],
            r["omp_threads"],
        )
    )

    plot_scaling_and_speedup(
        subset,
        seq_time,
        os.path.join(out_dir, "scaling_speedup_mpi.png"),
        title_suffix="чистый MPI (без OpenMP)",
    )


def plot_scaling_by_omp_threads(rows: list[dict], seq_time: float, out_dir: str) -> None:
    by_t: dict[int, list[dict]] = {}
    for r in rows:
        by_t.setdefault(r["omp_threads"], []).append(r)

    seq_rows = [r for r in rows if r["mode"] == "seq" and r["mpi_ranks"] == 1 and r["omp_threads"] == 1]

    for t_val, group in sorted(by_t.items()):
        subset = list(group)
        if t_val != 1 and seq_rows and not any(r["mode"] == "seq" for r in subset):
            subset = seq_rows + subset

        subset.sort(
            key=lambda r: (
                MODE_ORDER.get(r["mode"], 99),
                r["mpi_ranks"],
                r["omp_threads"],
            )
        )

        suffix = f"t = {t_val} поток/узел" if t_val == 1 else f"t = {t_val} потоков/узел"
        plot_scaling_and_speedup(
            subset,
            seq_time,
            os.path.join(out_dir, f"scaling_speedup_t{t_val}.png"),
            title_suffix=suffix,
        )


def plot_thread_analysis(rows: list[dict], out_png: str) -> None:
    series: dict[tuple[str, int], list[dict]] = {}
    for r in rows:
        if r["mode"] in ("seq", "mpi"):
            continue
        series.setdefault((r["mode"], r["mpi_ranks"]), []).append(r)

    if not series:
        return

    fig, ax = plt.subplots(figsize=(8.6, 5.8))

    all_t_vals = sorted({r["omp_threads"] for items in series.values() for r in items})
    for (mode, ranks), items in sorted(series.items(), key=lambda kv: (kv[0][1], kv[0][0])):
        items.sort(key=lambda x: x["omp_threads"])
        ts = [x["omp_threads"] for x in items]
        meds = [x["compute_sec"] for x in items]
        mins = [x["min_sec"] for x in items]
        maxs = [x["max_sec"] for x in items]
        color = RANK_COLORS.get(ranks, DEFAULT_COLOR)
        lbl = f"{mode} (r={ranks})"
        ax.plot(ts, meds, marker="o", linewidth=2.0, markersize=6, color=color, label=lbl)
        if any(x["repeats"] > 1 for x in items):
            ax.fill_between(ts, mins, maxs, color=color, alpha=0.16)
        for x_val, y_val in zip(ts, meds):
            ax.annotate(
                f"{y_val:.2f} с",
                (x_val, y_val),
                textcoords="offset points",
                xytext=(0, 7),
                ha="center",
                fontsize=8.2,
                color=color,
                fontweight="bold",
            )

    ax.set_xticks(all_t_vals)
    ax.set_xlabel("Число потоков OpenMP на один MPI-ранг")
    ax.set_ylabel("Медианное время вычислений, с")
    ax.set_title("Влияние числа потоков OpenMP внутри узла", pad=12)
    ax.grid(True, linestyle="--", alpha=0.45)
    ax.legend(loc="best", fontsize=8.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout()
    fig.savefig(out_png, dpi=200)
    plt.close(fig)


def read_trace(trace_csv: str) -> list[dict]:
    rows = []
    with open(trace_csv, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if not row or not row.get("start_sec") or not row.get("end_sec"):
                continue
            rows.append(
                {
                    "mode": row["mode"].strip(),
                    "mpi_ranks": int(row["mpi_ranks"].strip()),
                    "omp_threads": int(row["omp_threads"].strip()),
                    "k": int(row["k"].strip()),
                    "rank": int(row["rank"].strip()),
                    "tid": int(row["tid"].strip()),
                    "start_sec": float(row["start_sec"].strip()),
                    "end_sec": float(row["end_sec"].strip()),
                    "dur_sec": float(row["dur_sec"].strip()),
                    "total_compute_sec": float(row["total_compute_sec"].strip()),
                }
            )
    return rows


def compute_thread_breakdown(trace_rows: list[dict]) -> tuple[list[dict], float]:
    mode = trace_rows[0]["mode"]
    mpi_ranks = trace_rows[0]["mpi_ranks"]
    omp_threads = trace_rows[0]["omp_threads"]
    total_time = max(
        max(r["total_compute_sec"] for r in trace_rows),
        max(r["end_sec"] for r in trace_rows),
    )

    by_worker: dict[tuple[int, int], list[dict]] = {
        (r, t): [] for r in range(mpi_ranks) for t in range(omp_threads)
    }
    for row in trace_rows:
        by_worker.setdefault((row["rank"], row["tid"]), []).append(row)

    stats = []
    for (rank, tid), items in sorted(by_worker.items()):
        items.sort(key=lambda x: x["start_sec"])
        if items:
            init_sec = max(0.0, items[0]["start_sec"])
            work_sec = sum(x["dur_sec"] for x in items)
            gap_sec = sum(
                max(0.0, items[i]["start_sec"] - items[i - 1]["end_sec"])
                for i in range(1, len(items))
            )
            tail_sec = max(0.0, total_time - items[-1]["end_sec"])
            durs = [x["dur_sec"] for x in items]
            mean_src = statistics.mean(durs)
        else:
            init_sec = 0.0
            work_sec = 0.0
            gap_sec = 0.0
            tail_sec = total_time
            mean_src = 0.0

        stats.append(
            {
                "label": f"R{rank}" if mode == "mpi" else f"R{rank}-T{tid}",
                "sources": len(items),
                "init_sec": init_sec,
                "work_sec": work_sec,
                "gap_sec": gap_sec,
                "tail_sec": tail_sec,
                "util_pct": (work_sec / total_time * 100.0) if total_time > 0.0 else 0.0,
                "mean_src_sec": mean_src,
            }
        )
    return stats, total_time


def plot_thread_balance(trace_rows: list[dict], out_png: str) -> None:
    stats, total_time = compute_thread_breakdown(trace_rows)
    meta = trace_rows[0]
    is_mpi_only = meta["mode"] == "mpi"
    labels = [s["label"] for s in stats]
    x = list(range(len(stats)))

    inits = [s["init_sec"] for s in stats]
    works = [s["work_sec"] for s in stats]
    gaps = [s["gap_sec"] for s in stats]
    tails = [s["tail_sec"] for s in stats]
    sources = [s["sources"] for s in stats]

    avg_work = statistics.mean(works) if works else 0.0
    imbalance = (max(works) / avg_work) if avg_work > 0.0 else 1.0

    fig_w = max(13.5, 0.75 * len(stats) + 6.5)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(fig_w, 5.8))

    b_init = inits
    b_work = [i + w for i, w in zip(inits, works)]
    b_gap = [bw + g for bw, g in zip(b_work, gaps)]

    ax1.set_axisbelow(True)
    ax1.bar(x, inits, color="#a0aec0", edgecolor="#2d3748", linewidth=0.5)
    ax1.bar(x, works, bottom=b_init, color="#54a24b", edgecolor="#2d3748", linewidth=0.5)
    ax1.bar(x, gaps, bottom=b_work, color="#ecc94b", edgecolor="#2d3748", linewidth=0.5)
    ax1.bar(x, tails, bottom=b_gap, color="#fc8181", edgecolor="#2d3748", linewidth=0.5)

    for idx, s in enumerate(stats):
        ax1.text(idx, total_time * 1.015, f"{s['util_pct']:.0f}%", ha="center", va="bottom", fontsize=8.0, fontweight="bold")

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=35 if len(stats) > 8 else 0, fontsize=8.3)
    ax1.set_ylabel("Время, с")
    ax1.set_ylim(0, total_time * 1.16)
    entity_gen = "процессам" if is_mpi_only else "потокам"
    ax1.set_title(f"Разложение времени по {entity_gen} (дисбаланс = {imbalance:.3f})", pad=10)
    ax1.grid(axis="y", linestyle="--", alpha=0.45)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    ax2.set_axisbelow(True)
    bars2 = ax2.bar(x, sources, color="#4c78a8", edgecolor="#2d3748", linewidth=0.6)
    ideal_k = meta["k"] / len(stats) if stats else 0.0
    ax2.axhline(ideal_k, color="#c53030", linestyle="--", linewidth=1.2)
    max_s = max(sources) if sources else 1
    for idx, bar in enumerate(bars2):
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + max_s * 0.02,
            f"{sources[idx]}\n({stats[idx]['mean_src_sec']:.3f}с)",
            ha="center",
            va="bottom",
            fontsize=7.6,
        )

    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, rotation=35 if len(stats) > 8 else 0, fontsize=8.3)
    ax2.set_ylabel("Число обработанных источников")
    ax2.set_ylim(0, max_s * 1.24)
    ax2.set_title("Распределение источников и среднее время на источник", pad=10)
    ax2.grid(axis="y", linestyle="--", alpha=0.45)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.suptitle(
        "Балансировка нагрузки процессов MPI" if is_mpi_only else "Балансировка нагрузки потоков",
        y=0.985,
        fontsize=12,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])
    fig.savefig(out_png, dpi=200)
    plt.close(fig)


def process_single_trace(trace_csv: str, out_dir: str, suffix: str = "") -> None:
    if not trace_csv or not os.path.exists(trace_csv):
        return
    trace_rows = read_trace(trace_csv)
    if not trace_rows:
        return

    tag = f"_{suffix}" if suffix else ""
    plot_thread_balance(trace_rows, os.path.join(out_dir, f"thread_balance{tag}.png"))


def main() -> None:
    parser = argparse.ArgumentParser(description="Построение графиков по результатам brandes")
    parser.add_argument("--top-csv", default="out/top_nodes_FLA.csv", help="Путь к top_nodes.csv")
    parser.add_argument("--runs-csv", default="out/runs.csv", help="Путь к runs.csv")
    parser.add_argument("--trace-csv", default=None, help="Опциональный путь к отдельному trace.csv")
    parser.add_argument("--traces-dir", default=None, help="Каталог с файлами трасс trace_*.csv")
    parser.add_argument("--out-dir", default="out", help="Каталог для сохранения PNG")
    parser.add_argument("--k", type=int, default=None, help="Фильтр по значению K")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    if args.top_csv and os.path.exists(args.top_csv):
        plot_top_nodes(args.top_csv, os.path.join(args.out_dir, "top_intersections.png"))
        plot_top_100(args.top_csv, os.path.join(args.out_dir, "top_intersections_100.png"))

    if args.runs_csv and os.path.exists(args.runs_csv):
        all_rows = read_runs(args.runs_csv)
        selected_raw = filter_latest_dataset(all_rows, args.k)
        if selected_raw:
            try:
                agg, seq_time = aggregate_runs_detailed(selected_raw)
            except ValueError as err:
                print(f"Ошибка: {err}", file=sys.stderr)
                sys.exit(1)

            plot_scaling_and_speedup(agg, seq_time, os.path.join(args.out_dir, "scaling_speedup.png"))
            plot_scaling_mpi_only(agg, seq_time, args.out_dir)
            plot_scaling_by_omp_threads(agg, seq_time, args.out_dir)
            plot_thread_analysis(agg, os.path.join(args.out_dir, "thread_analysis.png"))

    if args.traces_dir and os.path.isdir(args.traces_dir):
        traces_out_dir = os.path.join(args.out_dir, "traces")
        os.makedirs(traces_out_dir, exist_ok=True)
        for tf in sorted(glob.glob(os.path.join(args.traces_dir, "trace_*.csv"))):
            stem = os.path.splitext(os.path.basename(tf))[0]
            if stem.startswith("trace_"):
                stem = stem[len("trace_") :]
            process_single_trace(tf, traces_out_dir, suffix=stem)

    if args.trace_csv and os.path.exists(args.trace_csv):
        process_single_trace(args.trace_csv, args.out_dir, suffix="")

    print("Графики сохранены.")


if __name__ == "__main__":
    main()
