from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence, Tuple

import numpy as np
import torch


@dataclass
class PairwiseMetrics:
    jaccard_topk: float
    overlap_a_in_b: float
    overlap_b_in_a: float
    spearman: float


def flatten_layer_scores(layer_scores: Sequence[torch.Tensor]) -> np.ndarray:
    if not layer_scores:
        return np.array([], dtype=np.float32)
    chunks = [x.detach().cpu().numpy().astype(np.float32, copy=False).reshape(-1) for x in layer_scores]
    return np.concatenate(chunks, axis=0)


def layer_sizes(layer_scores: Sequence[torch.Tensor]) -> List[int]:
    return [int(x.numel()) for x in layer_scores]


def global_index_to_layer_neuron(index: int, sizes: Sequence[int]) -> Tuple[int, int]:
    cur = int(index)
    for layer_id, size in enumerate(sizes):
        if cur < size:
            return layer_id, cur
        cur -= size
    raise IndexError(f"Global neuron index out of range: {index}")


def topk_indices(values: np.ndarray, k: int) -> np.ndarray:
    if values.size == 0:
        return np.array([], dtype=np.int64)
    k = max(1, min(int(k), int(values.size)))
    part = np.argpartition(-values, k - 1)[:k]
    return part[np.argsort(-values[part])]


def jaccard_of_topk(a: np.ndarray, b: np.ndarray, k: int) -> float:
    a_idx = set(topk_indices(a, k).tolist())
    b_idx = set(topk_indices(b, k).tolist())
    union = len(a_idx | b_idx)
    if union == 0:
        return 0.0
    return float(len(a_idx & b_idx) / union)


def overlap_ratio(a: np.ndarray, b: np.ndarray, k: int) -> float:
    a_idx = set(topk_indices(a, k).tolist())
    b_idx = set(topk_indices(b, k).tolist())
    if not a_idx:
        return 0.0
    return float(len(a_idx & b_idx) / len(a_idx))


def _rankdata(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(values.shape[0], dtype=np.float64)

    i = 0
    n = values.shape[0]
    while i < n:
        j = i
        while j + 1 < n and values[order[j + 1]] == values[order[i]]:
            j += 1
        # average rank for ties, 1-based rank
        rank_val = 0.5 * (i + j) + 1.0
        ranks[order[i : j + 1]] = rank_val
        i = j + 1
    return ranks


def spearman_corr(a: np.ndarray, b: np.ndarray) -> float:
    if a.size == 0 or b.size == 0 or a.size != b.size:
        return float("nan")
    ra = _rankdata(a)
    rb = _rankdata(b)
    sa = float(np.std(ra))
    sb = float(np.std(rb))
    if sa == 0.0 or sb == 0.0:
        return float("nan")
    corr = np.corrcoef(ra, rb)[0, 1]
    return float(corr)


def compute_pairwise_metrics(a: np.ndarray, b: np.ndarray, topk: int) -> PairwiseMetrics:
    return PairwiseMetrics(
        jaccard_topk=jaccard_of_topk(a, b, topk),
        overlap_a_in_b=overlap_ratio(a, b, topk),
        overlap_b_in_a=overlap_ratio(b, a, topk),
        spearman=spearman_corr(a, b),
    )


def layerwise_jaccard(
    a_layers: Sequence[torch.Tensor],
    b_layers: Sequence[torch.Tensor],
    topk: int,
) -> List[float]:
    if len(a_layers) != len(b_layers):
        raise ValueError("Layer count mismatch when computing layer-wise jaccard")

    out: List[float] = []
    for a, b in zip(a_layers, b_layers):
        a_np = a.detach().cpu().numpy().reshape(-1)
        b_np = b.detach().cpu().numpy().reshape(-1)
        local_k = min(topk, int(a_np.size), int(b_np.size))
        if local_k <= 0:
            out.append(0.0)
            continue
        out.append(jaccard_of_topk(a_np, b_np, local_k))
    return out
