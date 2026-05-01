from __future__ import annotations

import argparse
import csv
import json
from itertools import combinations
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoProcessor, AutoTokenizer

from .ffn_hooks import FFNActivationCollector
from .io_utils import Sample, load_samples, resolve_image_path
from .metrics import (
    compute_pairwise_metrics,
    flatten_layer_scores,
    global_index_to_layer_neuron,
    layer_sizes,
    layerwise_jaccard,
    topk_indices,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Probe FFN neuron importance and test cross-modality inconsistency."
    )
    parser.add_argument("--model_name_or_path", type=str, required=True)
    parser.add_argument("--samples_jsonl", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--topk", type=int, default=256)
    parser.add_argument("--max_samples", type=int, default=0)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument(
        "--dtype",
        type=str,
        default="auto",
        choices=["auto", "bfloat16", "float16", "float32"],
    )
    parser.add_argument(
        "--attn_implementation",
        type=str,
        default="sdpa",
        choices=["sdpa", "flash_attention_2", "eager"],
    )
    parser.add_argument("--trust_remote_code", action="store_true")
    return parser.parse_args()


def choose_device(device: str) -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def choose_dtype(dtype_str: str, device: torch.device) -> torch.dtype:
    if dtype_str != "auto":
        return {
            "bfloat16": torch.bfloat16,
            "float16": torch.float16,
            "float32": torch.float32,
        }[dtype_str]

    if device.type == "cuda":
        if torch.cuda.is_bf16_supported():
            return torch.bfloat16
        return torch.float16
    return torch.float32


def to_python_float(value: float) -> Optional[float]:
    if value is None:
        return None
    if np.isnan(value):
        return None
    return float(value)


def build_inputs(
    sample: Sample,
    samples_jsonl: str,
    processor,
    tokenizer,
):
    image = None
    image_path = None
    if sample.modality == "vision":
        image_path = resolve_image_path(samples_jsonl, sample.image)
        if not Path(image_path).exists():
            raise FileNotFoundError(f"Image not found for sample {sample.sample_id}: {image_path}")
        image = Image.open(image_path).convert("RGB")

    if processor is not None and hasattr(processor, "apply_chat_template"):
        if sample.modality == "vision":
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": image},
                        {"type": "text", "text": sample.text},
                    ],
                }
            ]
        else:
            messages = [
                {
                    "role": "user",
                    "content": [{"type": "text", "text": sample.text}],
                }
            ]

        inputs = processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=False,
            return_dict=True,
            return_tensors="pt",
        )
    elif processor is not None:
        if sample.modality == "vision":
            inputs = processor(text=sample.text, images=image, return_tensors="pt")
        else:
            inputs = processor(text=sample.text, return_tensors="pt")
    else:
        if sample.modality == "vision":
            raise RuntimeError("Vision sample requires a processor but AutoProcessor was not loaded.")
        inputs = tokenizer(sample.text, return_tensors="pt")

    if "attention_mask" not in inputs and "input_ids" in inputs:
        inputs["attention_mask"] = torch.ones_like(inputs["input_ids"], dtype=torch.long)

    return inputs


def build_bucket_masks(sample: Sample, inputs: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    if "attention_mask" in inputs:
        attn = inputs["attention_mask"].bool()
    elif "input_ids" in inputs:
        attn = torch.ones_like(inputs["input_ids"], dtype=torch.bool)
    else:
        raise RuntimeError("Cannot infer token masks: no attention_mask/input_ids found in inputs.")

    if sample.modality == "text":
        return {"text_only": attn}

    masks: Dict[str, torch.Tensor] = {"vision_all_tokens": attn}
    mm_token_type_ids = inputs.get("mm_token_type_ids")
    if mm_token_type_ids is not None:
        mm = mm_token_type_ids
        masks["vision_text_tokens"] = (mm == 0) & attn
        masks["vision_image_tokens"] = (mm == 1) & attn
    return masks


def write_topk_csv(
    output_path: Path,
    bucket_name: str,
    layers: List[torch.Tensor],
    k: int,
) -> None:
    flat = flatten_layer_scores(layers)
    sizes = layer_sizes(layers)
    idx = topk_indices(flat, k)

    with output_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["bucket", "rank", "global_index", "layer_id", "neuron_id", "score"])
        for rank, global_idx in enumerate(idx.tolist(), start=1):
            layer_id, neuron_id = global_index_to_layer_neuron(global_idx, sizes)
            writer.writerow(
                [
                    bucket_name,
                    rank,
                    int(global_idx),
                    int(layer_id),
                    int(neuron_id),
                    float(flat[global_idx]),
                ]
            )


def main() -> None:
    args = parse_args()
    outdir = Path(args.output_dir)
    outdir.mkdir(parents=True, exist_ok=True)

    samples = load_samples(args.samples_jsonl)
    if args.max_samples > 0:
        cnt = {"text": 0, "vision": 0}
        filtered = []
        for s in samples:
            if cnt[s.modality] >= args.max_samples:
                continue
            filtered.append(s)
            cnt[s.modality] += 1
        samples = filtered

    device = choose_device(args.device)
    dtype = choose_dtype(args.dtype, device)

    print(f"[INFO] loading model from: {args.model_name_or_path}")
    print(f"[INFO] device={device}, dtype={dtype}, attn={args.attn_implementation}")

    model = AutoModelForCausalLM.from_pretrained(
        args.model_name_or_path,
        torch_dtype=dtype,
        trust_remote_code=args.trust_remote_code,
        attn_implementation=args.attn_implementation,
    )
    model.eval()
    model.to(device)

    processor = None
    tokenizer = None
    try:
        processor = AutoProcessor.from_pretrained(
            args.model_name_or_path,
            trust_remote_code=args.trust_remote_code,
        )
    except Exception as e:
        print(f"[WARN] failed to load AutoProcessor: {e}")

    try:
        tokenizer = AutoTokenizer.from_pretrained(
            args.model_name_or_path,
            trust_remote_code=args.trust_remote_code,
        )
    except Exception as e:
        print(f"[WARN] failed to load AutoTokenizer: {e}")

    if processor is None and tokenizer is None:
        raise RuntimeError("Both AutoProcessor and AutoTokenizer failed to load.")

    collector = FFNActivationCollector(model)
    collector.register_hooks()

    try:
        for sample in tqdm(samples, desc="Probing samples"):
            inputs = build_inputs(sample, args.samples_jsonl, processor, tokenizer)
            inputs = {
                k: (v.to(device) if isinstance(v, torch.Tensor) else v)
                for k, v in inputs.items()
            }

            masks = build_bucket_masks(sample, inputs)
            collector.set_current_masks(masks)

            with torch.no_grad():
                _ = model(**inputs)

            collector.clear_current_masks()

    finally:
        collector.remove_hooks()

    bucket_layers = collector.compute_importance()

    # Save raw vectors
    npz_payload = {}
    for bucket, layers in bucket_layers.items():
        npz_payload[bucket] = flatten_layer_scores(layers)
    np.savez(outdir / "importance_vectors.npz", **npz_payload)

    # Save bucket stats
    stats = {}
    for bucket, layers in bucket_layers.items():
        token_counts = collector.token_counts.get(bucket, [])
        stats[bucket] = {
            "sample_count": int(collector.sample_counts.get(bucket, 0)),
            "layer_count": int(len(layers)),
            "neurons_per_layer": [int(x.numel()) for x in layers],
            "token_count_per_layer": [int(x) for x in token_counts],
            "total_tokens": int(sum(token_counts)),
        }
    with (outdir / "bucket_stats.json").open("w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)

    # Save top-k per bucket
    for bucket, layers in bucket_layers.items():
        write_topk_csv(outdir / f"top_neurons_{bucket}.csv", bucket, layers, args.topk)

    # Pairwise comparison
    buckets = sorted(bucket_layers.keys())
    pairwise = {}
    for a, b in combinations(buckets, 2):
        va = flatten_layer_scores(bucket_layers[a])
        vb = flatten_layer_scores(bucket_layers[b])
        m = compute_pairwise_metrics(va, vb, args.topk)
        key = f"{a}__vs__{b}"
        pairwise[key] = {
            "bucket_a": a,
            "bucket_b": b,
            "topk": int(args.topk),
            "jaccard_topk": to_python_float(m.jaccard_topk),
            "overlap_a_in_b": to_python_float(m.overlap_a_in_b),
            "overlap_b_in_a": to_python_float(m.overlap_b_in_a),
            "spearman": to_python_float(m.spearman),
        }

        layer_j = layerwise_jaccard(bucket_layers[a], bucket_layers[b], args.topk)
        with (outdir / f"layerwise_jaccard_{key}.csv").open("w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["layer_id", "jaccard_topk"])
            for layer_id, score in enumerate(layer_j):
                writer.writerow([layer_id, float(score)])

    with (outdir / "pairwise_comparison.json").open("w", encoding="utf-8") as f:
        json.dump(pairwise, f, ensure_ascii=False, indent=2)

    print("[INFO] finished")
    print(f"[INFO] outputs saved to: {outdir}")


if __name__ == "__main__":
    main()
