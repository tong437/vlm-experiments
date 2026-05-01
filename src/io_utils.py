from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional


@dataclass
class Sample:
    sample_id: str
    modality: str  # text | vision
    text: str
    image: Optional[str] = None


def load_samples(jsonl_path: str) -> List[Sample]:
    path = Path(jsonl_path)
    if not path.exists():
        raise FileNotFoundError(f"samples_jsonl not found: {jsonl_path}")

    samples: List[Sample] = []
    with path.open("r", encoding="utf-8") as f:
        for lineno, raw in enumerate(f, start=1):
            line = raw.strip()
            if not line:
                continue
            row = json.loads(line)
            modality = row.get("modality")
            if modality not in {"text", "vision"}:
                raise ValueError(
                    f"Invalid modality at line {lineno}: {modality}, expected 'text' or 'vision'"
                )
            text = row.get("text")
            if not isinstance(text, str) or not text.strip():
                raise ValueError(f"Invalid text at line {lineno}")

            image = row.get("image")
            if modality == "vision" and (not isinstance(image, str) or not image.strip()):
                raise ValueError(f"Vision sample must have image path at line {lineno}")

            sample_id = str(row.get("id") or f"line_{lineno}")
            samples.append(Sample(sample_id=sample_id, modality=modality, text=text, image=image))

    if not samples:
        raise ValueError("No samples loaded from jsonl")

    return samples


def resolve_image_path(samples_jsonl: str, image_path: str) -> str:
    base_dir = Path(samples_jsonl).resolve().parent
    candidate = Path(image_path)
    if not candidate.is_absolute():
        candidate = base_dir / candidate
    return str(candidate.resolve())
