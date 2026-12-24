#!/usr/bin/env python3
from __future__ import annotations

import argparse
import math
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
import numpy as np


def load_coords_f32(co_path: str) -> tuple[np.ndarray, np.ndarray]:
    cap = 6_262_105
    lons = np.full(cap, np.nan, dtype=np.float32)
    lats = np.full(cap, np.nan, dtype=np.float32)
    max_idx = 0

    with open(co_path, "r", encoding="utf-8", errors="replace") as f:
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
            lons[nid] = np.float32(float(parts[2]) * 1e-6)
            lats[nid] = np.float32(float(parts[3]) * 1e-6)
            if nid > max_idx:
                max_idx = nid

    return lons[: max_idx + 1], lats[: max_idx + 1]


def graph_stem(gr_path: str) -> str:
    name = os.path.basename(gr_path)
    for ext in (".gr.gz", ".gr"):
        if name.endswith(ext):
            return name[: -len(ext)]
    return name


def plot_full_map(
    co_path: str,
    gr_path: str,
    out_png: str,
    stride: int = 4,
    batch_size: int = 500_000,
    dpi: int = 200,
    title: str | None = None,
) -> None:
    lons, lats = load_coords_f32(co_path)
    n_coords = len(lons)

    fig, ax = plt.subplots(figsize=(10.5, 10.5))
    ax.set_facecolor("#f8fafc")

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
            colors="#2b5c8f",
            linewidths=0.18,
            alpha=0.25,
        )
        ax.add_collection(lc)

    with open(gr_path, "r", encoding="utf-8", errors="replace") as f:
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

    valid_nodes = np.isfinite(lons) & np.isfinite(lats)
    if np.any(valid_nodes):
        min_lon = float(np.min(lons[valid_nodes]))
        max_lon = float(np.max(lons[valid_nodes]))
        min_lat = float(np.min(lats[valid_nodes]))
        max_lat = float(np.max(lats[valid_nodes]))
        ax.set_xlim(min_lon, max_lon)
        ax.set_ylim(min_lat, max_lat)
        mid_lat = (min_lat + max_lat) / 2.0
        aspect = 1.0 / max(0.2, math.cos(math.radians(mid_lat)))
        ax.set_aspect(aspect, adjustable="box")
    else:
        ax.set_aspect("equal", adjustable="box")

    ax.set_xlabel("Долгота, град.")
    ax.set_ylabel("Широта, град.")
    ax.set_title(title or f"Дорожная сеть ({graph_stem(gr_path)})", pad=12)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout()
    fig.savefig(out_png, dpi=dpi)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Построение карты всего дорожного графа без критических перекрёстков"
    )
    parser.add_argument("--co", default="data/USA-road-d.FLA.co", help="Путь к файлу координат .co")
    parser.add_argument("--gr", default="data/USA-road-t.FLA.gr", help="Путь к файлу графа .gr")
    parser.add_argument("--out", default="out/road_map.png", help="Путь к выходному PNG")
    parser.add_argument("--stride", type=int, default=4, help="Шаг отбора рёбер (1 — все рёбра)")
    parser.add_argument("--batch-size", type=int, default=500_000, help="Размер батча рёбер")
    parser.add_argument("--dpi", type=int, default=200, help="Разрешение изображения DPI")
    parser.add_argument("--title", default=None, help="Заголовок графика")
    args = parser.parse_args()

    out_dir = os.path.dirname(os.path.abspath(args.out))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    plot_full_map(
        co_path=args.co,
        gr_path=args.gr,
        out_png=args.out,
        stride=max(1, args.stride),
        batch_size=max(10_000, args.batch_size),
        dpi=args.dpi,
        title=args.title,
    )
    print(f"Карта сохранена в {args.out}")


if __name__ == "__main__":
    main()
