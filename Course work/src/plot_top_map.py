#!/usr/bin/env python3
import argparse
import array
import csv
import gzip
import math
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def open_text(path: str):
    if path.endswith(".gz"):
        return gzip.open(path, "rt", encoding="utf-8", errors="replace")
    return open(path, "r", encoding="utf-8", errors="replace")


def read_top_nodes(top_csv: str) -> list[dict]:
    rows = []
    with open(top_csv, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if not row or not row.get("node_id") or not row.get("betweenness"):
                continue
            rows.append(
                {
                    "rank": int(row["rank"].strip()),
                    "node_id": int(row["node_id"].strip()),
                    "betweenness": float(row["betweenness"].strip()),
                }
            )
    rows.sort(key=lambda r: r["rank"])
    return rows


def read_coords_co(co_path: str, scale: float = 1e6) -> tuple[array.array, array.array]:
    """Читает DIMACS .co/.co.gz в компактные массивы array('d'), индексированные по 1-based node_id."""
    lons = array.array("d")
    lats = array.array("d")

    with open_text(co_path) as f:
        for line in f:
            if not line:
                continue
            c0 = line[0]
            if c0 == "p":
                parts = line.split()
                if len(parts) >= 5 and parts[-1].isdigit():
                    n_nodes = int(parts[-1])
                    if len(lons) <= n_nodes:
                        need = (n_nodes + 1) - len(lons)
                        lons.extend([math.nan] * need)
                        lats.extend([math.nan] * need)
            elif c0 == "v":
                parts = line.split()
                if len(parts) < 4:
                    continue
                node_id = int(parts[1])
                if node_id >= len(lons):
                    need = (node_id + 1) - len(lons)
                    lons.extend([math.nan] * need)
                    lats.extend([math.nan] * need)
                lons[node_id] = float(parts[2]) / scale
                lats[node_id] = float(parts[3]) / scale

    return lons, lats


def in_box(x: float, y: float, box: tuple[float, float, float, float]) -> bool:
    return box[0] <= x <= box[1] and box[2] <= y <= box[3]


def collect_edges_in_box(
    gr_path: str,
    lons: array.array,
    lats: array.array,
    box: tuple[float, float, float, float],
) -> tuple[list[float | None], list[float | None]]:
    """За один проход собирает все рёбра графа, попадающие в область отображения."""
    xs: list[float | None] = []
    ys: list[float | None] = []
    n_limit = len(lons)

    with open_text(gr_path) as f:
        for line in f:
            if not line or line[0] != "a":
                continue
            parts = line.split()
            if len(parts) < 3:
                continue
            u = int(parts[1])
            v = int(parts[2])
            if u <= 0 or v <= 0 or u >= n_limit or v >= n_limit:
                continue

            ux, uy = lons[u], lats[u]
            vx, vy = lons[v], lats[v]
            if math.isnan(ux) or math.isnan(vx):
                continue

            if in_box(ux, uy, box) or in_box(vx, vy, box):
                xs.extend((ux, vx, None))
                ys.extend((uy, vy, None))

    return xs, ys


def spread_positions(
    orig_ys: list[float],
    min_gap: float = 0.065,
    lo: float = 0.04,
    hi: float = 0.96,
) -> list[float]:
    """Разводит отсортированные по возрастанию координаты Y, сохраняя порядок и минимальный зазор."""
    n = len(orig_ys)
    if n == 0:
        return []
    if n == 1:
        return [min(hi, max(lo, orig_ys[0]))]

    gap = min(min_gap, (hi - lo) / (n - 1))
    pos = [min(hi, max(lo, y)) for y in orig_ys]

    for _ in range(80):
        for i in range(n):
            pos[i] += 0.15 * (orig_ys[i] - pos[i])
        for i in range(1, n):
            diff = pos[i] - pos[i - 1]
            if diff < gap:
                shift = (gap - diff) * 0.5
                pos[i - 1] -= shift
                pos[i] += shift
        if pos[0] < lo:
            pos[0] = lo
        for i in range(1, n):
            if pos[i] < pos[i - 1] + gap:
                pos[i] = pos[i - 1] + gap
        if pos[-1] > hi:
            pos[-1] = hi
        for i in range(n - 2, -1, -1):
            if pos[i] > pos[i + 1] - gap:
                pos[i] = pos[i + 1] - gap

    return pos


def annotate_ranks(
    ax,
    items: list[tuple[dict, float, float]],
    box: tuple[float, float, float, float],
) -> None:
    """Подписывает точки краткими метками #N по левую и правую стороны без перекрытий."""
    xmin, xmax, ymin, ymax = box
    dx_span = xmax - xmin
    dy_span = ymax - ymin

    ordered = sorted(items, key=lambda item: item[2])
    left_items: list[tuple[dict, float, float]] = []
    right_items: list[tuple[dict, float, float]] = []

    i = 0
    while i < len(ordered):
        if i + 1 < len(ordered):
            a, b = ordered[i], ordered[i + 1]
            if a[1] <= b[1]:
                left_items.append(a)
                right_items.append(b)
            else:
                left_items.append(b)
                right_items.append(a)
            i += 2
        else:
            if len(left_items) <= len(right_items):
                left_items.append(ordered[i])
            else:
                right_items.append(ordered[i])
            i += 1

    left_items.sort(key=lambda item: item[2])
    right_items.sort(key=lambda item: item[2])

    x_fracs = [(item[1] - xmin) / dx_span for item in items]
    left_x = max(0.09, min(x_fracs) - 0.07)
    right_x = min(0.91, max(x_fracs) + 0.07)

    for side_items, x_frac, ha in ((left_items, left_x, "right"), (right_items, right_x, "left")):
        if not side_items:
            continue
        orig_ys = [(item[2] - ymin) / dy_span for item in side_items]
        label_ys = spread_positions(orig_ys, min_gap=0.065, lo=0.05, hi=0.95)

        for (r, lon, lat), y_frac in zip(side_items, label_ys):
            is_leader = r["rank"] == 1
            color = "#c92a2a" if is_leader else "#d9480f"
            ax.annotate(
                f"#{r['rank']}",
                xy=(lon, lat),
                xycoords="data",
                xytext=(x_frac, y_frac),
                textcoords="axes fraction",
                ha=ha,
                va="center",
                fontsize=8.5,
                fontweight="bold" if is_leader else "normal",
                color="#1f2933",
                arrowprops={
                    "arrowstyle": "-",
                    "color": color,
                    "linewidth": 0.75,
                    "shrinkA": 1.5,
                    "shrinkB": 2.5,
                },
                bbox={
                    "boxstyle": "round,pad=0.18",
                    "facecolor": "#fff5f5" if is_leader else "#ffffff",
                    "edgecolor": color,
                    "linewidth": 1.0 if is_leader else 0.75,
                    "alpha": 0.94,
                },
                zorder=6,
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="Отрисовка топ-10 перекрёстков на одном графике (координаты DIMACS)")
    parser.add_argument("--top-csv", required=True, help="Путь к top_nodes.csv")
    parser.add_argument("--co", required=True, help="Путь к файлу координат (.co или .co.gz)")
    parser.add_argument("--gr", default=None, help="Путь к файлу графа (.gr или .gr.gz) для сетки дорог")
    parser.add_argument("--out-dir", default="out", help="Каталог для сохранения PNG")
    parser.add_argument("--scale", type=float, default=1e6, help="Делитель координат (для DIMACS = 1e6)")
    parser.add_argument("--margin", type=float, default=0.12, help="Относительный отступ по вертикали вокруг топ-10")
    parser.add_argument("--dot-size", type=float, default=14.0, help="Размер точек для узлов #2..#10")
    args = parser.parse_args()

    top_rows = read_top_nodes(args.top_csv)
    if not top_rows:
        print(f"Файл {args.top_csv} пуст.")
        return

    lons, lats = read_coords_co(args.co, scale=args.scale)
    if len(lons) <= 1:
        print(f"Не удалось прочитать координаты из {args.co}.")
        return

    valid_top: list[tuple[dict, float, float]] = []
    for r in top_rows:
        nid = r["node_id"]
        if 0 < nid < len(lons) and not math.isnan(lons[nid]):
            valid_top.append((r, lons[nid], lats[nid]))

    if not valid_top:
        print("Ни один узел из top_csv не найден в файле координат.")
        return

    top_lons = [item[1] for item in valid_top]
    top_lats = [item[2] for item in valid_top]

    min_lon, max_lon = min(top_lons), max(top_lons)
    min_lat, max_lat = min(top_lats), max(top_lats)
    span_x = max(max_lon - min_lon, 0.01)
    span_y = max(max_lat - min_lat, 0.01)

    pad_y = max(span_y * max(0.05, args.margin), 0.008)
    pad_x = max(span_x * 0.50, span_y * 0.28, 0.015)
    box = (min_lon - pad_x, max_lon + pad_x, min_lat - pad_y, max_lat + pad_y)

    edge_x: list[float | None] = []
    edge_y: list[float | None] = []
    if args.gr and os.path.exists(args.gr):
        edge_x, edge_y = collect_edges_in_box(args.gr, lons, lats, box)

    mid_lat = (min_lat + max_lat) / 2.0
    aspect = 1.0 / max(0.2, math.cos(math.radians(mid_lat)))

    os.makedirs(args.out_dir, exist_ok=True)

    fig, ax = plt.subplots(figsize=(9.5, 9.5))
    if edge_x:
        ax.plot(edge_x, edge_y, color="#9fb3c8", linewidth=0.55, alpha=0.75, zorder=1)

    leader_x = [lon for r, lon, _ in valid_top if r["rank"] == 1]
    leader_y = [lat for r, _, lat in valid_top if r["rank"] == 1]
    other_x = [lon for r, lon, _ in valid_top if r["rank"] != 1]
    other_y = [lat for r, _, lat in valid_top if r["rank"] != 1]

    if other_x:
        ax.scatter(
            other_x,
            other_y,
            s=args.dot_size,
            color="#e8590c",
            edgecolors="#ffffff",
            linewidth=0.45,
            zorder=4,
            label="Узлы #2–#10",
        )
    if leader_x:
        ax.scatter(
            leader_x,
            leader_y,
            s=args.dot_size * 1.55,
            color="#c92a2a",
            edgecolors="#ffffff",
            linewidth=0.55,
            zorder=5,
            label="Лидер (#1)",
        )

    ax.set_xlim(box[0], box[1])
    ax.set_ylim(box[2], box[3])
    ax.set_aspect(aspect, adjustable="box")

    annotate_ranks(ax, valid_top, box)

    ax.set_xlabel("Долгота, град.")
    ax.set_ylabel("Широта, град.")
    ax.set_title("Расположение топ-10 критических перекрёстков (координаты DIMACS)", pad=10)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="lower right", fontsize=8.5, frameon=True)
    fig.tight_layout()

    out_png = os.path.join(args.out_dir, "top10_map.png")
    fig.savefig(out_png, dpi=250)
    plt.close(fig)
    print(f"Сохранено: {out_png}")


if __name__ == "__main__":
    main()
