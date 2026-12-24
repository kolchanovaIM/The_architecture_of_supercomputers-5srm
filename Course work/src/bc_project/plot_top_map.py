#!/usr/bin/env python3
from __future__ import annotations

import argparse
import array
import csv
import gzip
import math
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
import numpy as np


def open_text(path: str):
    if path.endswith(".gz"):
        return gzip.open(path, "rt", encoding="utf-8", errors="replace")
    return open(path, "r", encoding="utf-8", errors="replace")


def graph_stem(gr_path: str | None) -> str:
    if not gr_path:
        return ""
    name = os.path.basename(gr_path)
    for ext in (".gr.gz", ".gr"):
        if name.endswith(ext):
            return name[: -len(ext)]
    return name


def read_top_nodes(top_csv: str, limit: int = 10) -> list[dict]:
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
    return rows[:limit]


def load_coords_f32(
    co_path: str,
    scale: float = 1e6,
) -> tuple[np.ndarray, np.ndarray]:
    """Загружает координаты всех вершин графа в массивы float32."""
    cap = 1_200_000
    lons = np.full(cap, np.nan, dtype=np.float32)
    lats = np.full(cap, np.nan, dtype=np.float32)
    max_idx = 0
    inv_scale = 1.0 / scale

    with open_text(co_path) as f:
        for line in f:
            if not line or line[0] != "v":
                continue
            parts = line.split()
            if len(parts) < 4:
                continue
            nid = int(parts[1])
            if nid < 0:
                continue
            if nid >= cap:
                new_cap = max(cap * 2, nid + 1)
                new_lons = np.full(new_cap, np.nan, dtype=np.float32)
                new_lats = np.full(new_cap, np.nan, dtype=np.float32)
                new_lons[:cap] = lons
                new_lats[:cap] = lats
                lons, lats = new_lons, new_lats
                cap = new_cap
            lons[nid] = np.float32(float(parts[2]) * inv_scale)
            lats[nid] = np.float32(float(parts[3]) * inv_scale)
            if nid > max_idx:
                max_idx = nid

    return lons[: max_idx + 1], lats[: max_idx + 1]


def draw_full_network(
    ax,
    gr_path: str,
    lons: np.ndarray,
    lats: np.ndarray,
    stride: int = 4,
    batch_size: int = 500_000,
) -> None:
    """Отрисовывает всю дорожную сеть целиком батчами через LineCollection."""
    n_coords = len(lons)
    us_buf: list[int] = []
    vs_buf: list[int] = []
    edge_counter = 0

    def flush_batch(u_list: list[int], v_list: list[int]) -> None:
        if not u_list:
            return
        u_arr = np.asarray(u_list, dtype=np.int32)
        v_arr = np.asarray(v_list, dtype=np.int32)
        u_list.clear()
        v_list.clear()

        valid = (
            (u_arr > 0)
            & (u_arr < n_coords)
            & (v_arr > 0)
            & (v_arr < n_coords)
        )
        u_arr = u_arr[valid]
        v_arr = v_arr[valid]
        if u_arr.size == 0:
            return

        x0, y0 = lons[u_arr], lats[u_arr]
        x1, y1 = lons[v_arr], lats[v_arr]
        finite = np.isfinite(x0) & np.isfinite(y0) & np.isfinite(x1) & np.isfinite(y1)
        if not np.any(finite):
            return

        segs = np.empty((int(np.count_nonzero(finite)), 2, 2), dtype=np.float32)
        segs[:, 0, 0] = x0[finite]
        segs[:, 0, 1] = y0[finite]
        segs[:, 1, 0] = x1[finite]
        segs[:, 1, 1] = y1[finite]

        lc = LineCollection(
            segs,
            colors="#5c7d9e",
            linewidths=0.22,
            alpha=0.35,
            zorder=1,
        )
        ax.add_collection(lc)

    with open_text(gr_path) as f:
        for line in f:
            if not line or line[0] != "a":
                continue
            if stride > 1 and (edge_counter % stride) != 0:
                edge_counter += 1
                continue
            edge_counter += 1

            parts = line.split()
            if len(parts) < 3:
                continue
            us_buf.append(int(parts[1]))
            vs_buf.append(int(parts[2]))

            if len(us_buf) >= batch_size:
                flush_batch(us_buf, vs_buf)

    flush_batch(us_buf, vs_buf)


def read_target_coords(
    co_path: str,
    target_ids: set[int],
    scale: float = 1e6,
) -> dict[int, tuple[float, float]]:
    """Читает координаты только для заданных вершин."""
    found: dict[int, tuple[float, float]] = {}
    need = len(target_ids)
    if need == 0:
        return found

    with open_text(co_path) as f:
        for line in f:
            if not line or line[0] != "v":
                continue
            parts = line.split()
            if len(parts) < 4:
                continue
            node_id = int(parts[1])
            if node_id in target_ids:
                found[node_id] = (float(parts[2]) / scale, float(parts[3]) / scale)
                if len(found) == need:
                    break

    return found


def in_box(x: float, y: float, box: tuple[float, float, float, float]) -> bool:
    return box[0] <= x <= box[1] and box[2] <= y <= box[3]


def read_coords_in_box(
    co_path: str,
    box: tuple[float, float, float, float],
    scale: float = 1e6,
) -> dict[int, tuple[float, float]]:
    """Сохраняет координаты только тех вершин, которые попадают в область отображения."""
    xmin, xmax, ymin, ymax = box
    pad = 0.02
    f_xmin, f_xmax = xmin - pad, xmax + pad
    f_ymin, f_ymax = ymin - pad, ymax + pad

    coords: dict[int, tuple[float, float]] = {}
    with open_text(co_path) as f:
        for line in f:
            if not line or line[0] != "v":
                continue
            parts = line.split()
            if len(parts) < 4:
                continue
            lon = float(parts[2]) / scale
            if lon < f_xmin or lon > f_xmax:
                continue
            lat = float(parts[3]) / scale
            if lat < f_ymin or lat > f_ymax:
                continue
            coords[int(parts[1])] = (lon, lat)

    return coords


def collect_edges_in_box(
    gr_path: str,
    coords: dict[int, tuple[float, float]],
    box: tuple[float, float, float, float],
    stride: int = 1,
) -> tuple[array.array, array.array]:
    """Собирает рёбра в области отображения в массивы array('d') с разделителем NaN."""
    xs = array.array("d")
    ys = array.array("d")
    nan = math.nan
    edge_counter = 0

    with open_text(gr_path) as f:
        for line in f:
            if not line or line[0] != "a":
                continue
            if stride > 1 and (edge_counter % stride) != 0:
                edge_counter += 1
                continue
            edge_counter += 1

            parts = line.split()
            if len(parts) < 3:
                continue
            u = int(parts[1])
            cu = coords.get(u)
            if cu is None:
                continue
            v = int(parts[2])
            cv = coords.get(v)
            if cv is None:
                continue

            ux, uy = cu
            vx, vy = cv
            if in_box(ux, uy, box) or in_box(vx, vy, box):
                xs.append(ux)
                xs.append(vx)
                xs.append(nan)
                ys.append(uy)
                ys.append(vy)
                ys.append(nan)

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
    full_map: bool = False,
) -> None:
    """Подписывает точки краткими метками #N по левую и правую стороны без перекрытий."""
    if not items:
        return

    xmin, xmax, ymin, ymax = box
    dx_span = max(xmax - xmin, 1e-9)
    dy_span = max(ymax - ymin, 1e-9)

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

    if full_map:
        left_x = 0.08
        right_x = 0.92
    else:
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
    parser = argparse.ArgumentParser(
        description="Отрисовка топ-N критических перекрёстков на карте (координаты DIMACS)"
    )
    parser.add_argument("--top-csv", required=True, help="Путь к top_nodes.csv")
    parser.add_argument("--co", required=True, help="Путь к файлу координат (.co или .co.gz)")
    parser.add_argument("--gr", default=None, help="Путь к файлу графа (.gr или .gr.gz) для сетки дорог")
    parser.add_argument("--out-dir", default="out", help="Каталог для сохранения PNG")
    parser.add_argument("--out-name", default=None, help="Имя выходного PNG (по умолчанию top{N}_full_map.png / top{N}_map.png)")
    parser.add_argument("--top-n", type=int, default=10, help="Количество верхних узлов для отрисовки")
    parser.add_argument(
        "--annotate-n",
        type=int,
        default=None,
        help="Сколько первых узлов подписывать метками #N (по умолчанию: top-n при <= 10, 0 при > 10)",
    )
    parser.add_argument("--full-map", action="store_true", help="Строить поверх всей дорожной сети целиком без обрезки")
    parser.add_argument(
        "--edge-stride",
        type=int,
        default=None,
        help="Шаг отбора рёбер фоновой сетки (по умолчанию: 4 для top-n >= 100 или --full-map, иначе 1)",
    )
    parser.add_argument("--batch-size", type=int, default=500_000, help="Размер батча рёбер в режиме --full-map")
    parser.add_argument("--scale", type=float, default=1e6, help="Делитель координат (для DIMACS = 1e6)")
    parser.add_argument("--margin", type=float, default=0.12, help="Относительный отступ в приближённом режиме")
    parser.add_argument(
        "--dot-size",
        type=float,
        default=None,
        help="Размер точек для узлов #2..#N (по умолчанию: 22.0 при top-n >= 100, иначе 18.0)",
    )
    parser.add_argument("--dpi", type=int, default=250, help="Разрешение выходного PNG (DPI)")
    args = parser.parse_args()

    annotate_n = args.annotate_n if args.annotate_n is not None else (0 if args.top_n > 10 else args.top_n)
    edge_stride = args.edge_stride if args.edge_stride is not None else (4 if (args.top_n >= 100 or args.full_map) else 1)
    dot_size = args.dot_size if args.dot_size is not None else (22.0 if args.top_n >= 100 else 18.0)

    top_rows = read_top_nodes(args.top_csv, limit=args.top_n)
    if not top_rows:
        print(f"Файл {args.top_csv} пуст.")
        return

    os.makedirs(args.out_dir, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10.5, 10.5))
    ax.set_facecolor("#f8fafc")

    valid_top: list[tuple[dict, float, float]] = []

    if args.full_map:
        lons, lats = load_coords_f32(args.co, scale=args.scale)
        n_coords = len(lons)

        for r in top_rows:
            nid = r["node_id"]
            if 0 <= nid < n_coords and np.isfinite(lons[nid]) and np.isfinite(lats[nid]):
                valid_top.append((r, float(lons[nid]), float(lats[nid])))

        if not valid_top:
            print("Ни один узел из top_csv не найден в файле координат.")
            plt.close(fig)
            return

        if args.gr and os.path.exists(args.gr):
            draw_full_network(
                ax,
                gr_path=args.gr,
                lons=lons,
                lats=lats,
                stride=max(1, edge_stride),
                batch_size=max(10_000, args.batch_size),
            )

        valid_nodes = np.isfinite(lons) & np.isfinite(lats)
        min_lon = float(np.min(lons[valid_nodes]))
        max_lon = float(np.max(lons[valid_nodes]))
        min_lat = float(np.min(lats[valid_nodes]))
        max_lat = float(np.max(lats[valid_nodes]))

        span_x = max(max_lon - min_lon, 0.01)
        span_y = max(max_lat - min_lat, 0.01)
        pad_x = span_x * 0.03
        pad_y = span_y * 0.03
        box = (min_lon - pad_x, max_lon + pad_x, min_lat - pad_y, max_lat + pad_y)
    else:
        target_ids = {r["node_id"] for r in top_rows}
        top_coords = read_target_coords(args.co, target_ids, scale=args.scale)

        for r in top_rows:
            c = top_coords.get(r["node_id"])
            if c is not None:
                valid_top.append((r, c[0], c[1]))

        if not valid_top:
            print("Ни один узел из top_csv не найден в файле координат.")
            plt.close(fig)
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

        if args.gr and os.path.exists(args.gr):
            box_coords = read_coords_in_box(args.co, box, scale=args.scale)
            edge_x, edge_y = collect_edges_in_box(
                args.gr,
                box_coords,
                box,
                stride=max(1, edge_stride),
            )
            del box_coords
            if edge_x:
                ax.plot(edge_x, edge_y, color="#9fb3c8", linewidth=0.55, alpha=0.75, zorder=1)

    leader_x = [lon for r, lon, _ in valid_top if r["rank"] == 1]
    leader_y = [lat for r, _, lat in valid_top if r["rank"] == 1]
    other_x = [lon for r, lon, _ in valid_top if r["rank"] >= 2]
    other_y = [lat for r, _, lat in valid_top if r["rank"] >= 2]

    if other_x:
        ax.scatter(
            other_x,
            other_y,
            s=dot_size,
            color="#e8590c",
            edgecolors="#ffffff",
            linewidth=0.45,
            alpha=0.92,
            zorder=4,
            label=f"Узлы #2–#{len(valid_top)}",
        )
    if leader_x:
        ax.scatter(
            leader_x,
            leader_y,
            s=dot_size * 1.55,
            color="#c92a2a",
            edgecolors="#ffffff",
            linewidth=0.6,
            zorder=5,
            label="Лидер (#1)",
        )

    mid_lat = (box[2] + box[3]) / 2.0
    aspect = 1.0 / max(0.2, math.cos(math.radians(mid_lat)))
    ax.set_xlim(box[0], box[1])
    ax.set_ylim(box[2], box[3])
    ax.set_aspect(aspect, adjustable="box")

    if annotate_n > 0:
        annotate_ranks(ax, valid_top[:annotate_n], box, full_map=args.full_map)

    stem = graph_stem(args.gr)
    title_suffix = f" ({stem})" if stem else ""
    ax.set_xlabel("Долгота, град.")
    ax.set_ylabel("Широта, град.")
    ax.set_title(f"Расположение топ-{len(valid_top)} критических перекрёстков{title_suffix}", pad=10)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="lower right", fontsize=8.5, frameon=True)
    fig.tight_layout()

    default_name = f"top{args.top_n}_full_map.png" if args.full_map else f"top{args.top_n}_map.png"
    out_name = args.out_name or default_name
    out_png = os.path.join(args.out_dir, out_name)
    fig.savefig(out_png, dpi=args.dpi)
    plt.close(fig)
    print(f"Сохранено: {out_png}")


if __name__ == "__main__":
    main()
