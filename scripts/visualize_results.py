#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Visualize FFN modality-probe outputs with matplotlib.")
    parser.add_argument(
        "--project_dir",
        type=str,
        default=".",
        help="Project root directory (contains outputs/).",
    )
    parser.add_argument(
        "--run_dir",
        type=str,
        default="",
        help="Specific run directory, e.g., outputs/run_20260430_223930. Default: latest run_* under outputs/.",
    )
    parser.add_argument(
        "--fig_dir_name",
        type=str,
        default="figures",
        help="Output figure directory name under run_dir.",
    )
    return parser.parse_args()


def find_latest_run_dir(outputs_dir: Path) -> Path:
    run_dirs = [p for p in outputs_dir.glob("run_*") if p.is_dir()]
    if not run_dirs:
        raise FileNotFoundError(f"No run_* directory found under: {outputs_dir}")
    run_dirs.sort(key=lambda p: p.stat().st_mtime)
    return run_dirs[-1]


def load_pairwise(pairwise_path: Path):
    with pairwise_path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not data:
        raise ValueError(f"pairwise file is empty: {pairwise_path}")
    return data


def stable_unique(values: List[str]) -> List[str]:
    seen = set()
    out = []
    for v in values:
        if v in seen:
            continue
        seen.add(v)
        out.append(v)
    return out


def build_pairwise_matrices(pairwise: Dict[str, dict]) -> Tuple[List[str], np.ndarray, np.ndarray, np.ndarray]:
    bucket_order: List[str] = []
    for v in pairwise.values():
        bucket_order.append(v["bucket_a"])
        bucket_order.append(v["bucket_b"])
    buckets = stable_unique(bucket_order)
    n = len(buckets)
    b2i = {b: i for i, b in enumerate(buckets)}

    jaccard = np.full((n, n), np.nan, dtype=np.float64)
    spearman = np.full((n, n), np.nan, dtype=np.float64)
    overlap = np.full((n, n), np.nan, dtype=np.float64)  # directional: row in col

    np.fill_diagonal(jaccard, 1.0)
    np.fill_diagonal(spearman, 1.0)
    np.fill_diagonal(overlap, 1.0)

    for v in pairwise.values():
        a = b2i[v["bucket_a"]]
        b = b2i[v["bucket_b"]]

        j = float(v["jaccard_topk"])
        s = float(v["spearman"]) if v["spearman"] is not None else np.nan
        oab = float(v["overlap_a_in_b"])
        oba = float(v["overlap_b_in_a"])

        jaccard[a, b] = j
        jaccard[b, a] = j

        spearman[a, b] = s
        spearman[b, a] = s

        overlap[a, b] = oab
        overlap[b, a] = oba

    return buckets, jaccard, spearman, overlap


def annotate_matrix(ax, m: np.ndarray, fmt: str = ".2f") -> None:
    rows, cols = m.shape
    for i in range(rows):
        for j in range(cols):
            if np.isnan(m[i, j]):
                text = "NA"
            else:
                text = format(float(m[i, j]), fmt)
            ax.text(j, i, text, ha="center", va="center", fontsize=8, color="black")


def plot_pairwise_heatmaps(buckets: List[str], jaccard: np.ndarray, spearman: np.ndarray, overlap: np.ndarray, fig_path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(18, 5), dpi=180)

    im0 = axes[0].imshow(jaccard, vmin=0, vmax=1, cmap="YlGnBu")
    axes[0].set_title("Top-K Jaccard")
    axes[0].set_xticks(range(len(buckets)), buckets, rotation=30, ha="right")
    axes[0].set_yticks(range(len(buckets)), buckets)
    annotate_matrix(axes[0], jaccard)
    fig.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04)

    im1 = axes[1].imshow(spearman, vmin=-1, vmax=1, cmap="coolwarm")
    axes[1].set_title("Spearman Rank Corr")
    axes[1].set_xticks(range(len(buckets)), buckets, rotation=30, ha="right")
    axes[1].set_yticks(range(len(buckets)), buckets)
    annotate_matrix(axes[1], spearman)
    fig.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)

    im2 = axes[2].imshow(overlap, vmin=0, vmax=1, cmap="OrRd")
    axes[2].set_title("Top-K Overlap (row in col)")
    axes[2].set_xticks(range(len(buckets)), buckets, rotation=30, ha="right")
    axes[2].set_yticks(range(len(buckets)), buckets)
    annotate_matrix(axes[2], overlap)
    fig.colorbar(im2, ax=axes[2], fraction=0.046, pad=0.04)

    fig.tight_layout()
    fig.savefig(fig_path)
    plt.close(fig)


def read_layerwise_csv(path: Path) -> Tuple[np.ndarray, np.ndarray]:
    layers: List[int] = []
    scores: List[float] = []
    with path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            layers.append(int(row["layer_id"]))
            scores.append(float(row["jaccard_topk"]))
    return np.asarray(layers), np.asarray(scores)


def plot_layerwise(run_dir: Path, fig_path: Path) -> None:
    files = sorted(run_dir.glob("layerwise_jaccard_*.csv"))
    if not files:
        return

    n = len(files)
    ncols = math.ceil(math.sqrt(n))
    nrows = math.ceil(n / ncols)

    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 3.6 * nrows), dpi=180)
    axes = np.array(axes).reshape(-1)

    for i, f in enumerate(files):
        x, y = read_layerwise_csv(f)
        ax = axes[i]
        ax.plot(x, y, linewidth=1.8, color="#2E6FBB")
        ax.set_ylim(0, 1)
        ax.grid(alpha=0.3)
        ax.set_xlabel("Layer")
        ax.set_ylabel("Jaccard")
        ax.set_title(f.stem.replace("layerwise_jaccard_", ""))

    for j in range(i + 1, len(axes)):
        axes[j].axis("off")

    fig.tight_layout()
    fig.savefig(fig_path)
    plt.close(fig)


def read_top_neurons_layer_ids(path: Path) -> np.ndarray:
    layer_ids: List[int] = []
    with path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            layer_ids.append(int(row["layer_id"]))
    return np.asarray(layer_ids, dtype=np.int64)


def plot_top_layer_distribution(run_dir: Path, fig_path: Path) -> None:
    files = sorted(run_dir.glob("top_neurons_*.csv"))
    if not files:
        return

    all_ids = []
    for f in files:
        ids = read_top_neurons_layer_ids(f)
        if ids.size > 0:
            all_ids.append(ids)
    if not all_ids:
        return

    max_layer = int(np.max(np.concatenate(all_ids)))

    n = len(files)
    fig, axes = plt.subplots(n, 1, figsize=(14, max(3.2 * n, 5)), dpi=180, squeeze=False)

    for i, f in enumerate(files):
        ids = read_top_neurons_layer_ids(f)
        ax = axes[i, 0]
        if ids.size == 0:
            ax.text(0.5, 0.5, "empty", ha="center", va="center")
            ax.axis("off")
            continue

        counts = np.bincount(ids, minlength=max_layer + 1).astype(np.float64)
        ratios = counts / max(1.0, counts.sum())

        ax.bar(np.arange(max_layer + 1), ratios, color="#3F8EFC")
        ax.grid(axis="y", alpha=0.3)
        ax.set_xlim(-0.5, max_layer + 0.5)
        ax.set_xlabel("Layer")
        ax.set_ylabel("Ratio in Top-K")
        ax.set_title(f.stem.replace("top_neurons_", ""))

    fig.tight_layout()
    fig.savefig(fig_path)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    project_dir = Path(args.project_dir).resolve()

    if args.run_dir:
        run_dir = Path(args.run_dir).resolve()
    else:
        run_dir = find_latest_run_dir(project_dir / "outputs")

    if not run_dir.is_dir():
        raise FileNotFoundError(f"Run directory not found: {run_dir}")

    fig_dir = run_dir / args.fig_dir_name
    fig_dir.mkdir(parents=True, exist_ok=True)

    pairwise_path = run_dir / "pairwise_comparison.json"
    pairwise = load_pairwise(pairwise_path)
    buckets, jaccard, spearman, overlap = build_pairwise_matrices(pairwise)

    plot_pairwise_heatmaps(buckets, jaccard, spearman, overlap, fig_dir / "pairwise_heatmaps.png")
    plot_layerwise(run_dir, fig_dir / "layerwise_jaccard.png")
    plot_top_layer_distribution(run_dir, fig_dir / "top_neuron_layer_distribution.png")

    print(f"[OK] Figures saved to: {fig_dir}")


if __name__ == "__main__":
    main()
