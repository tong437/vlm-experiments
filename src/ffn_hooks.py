from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List, Tuple

import torch


_LAYER_PATTERN = re.compile(r"\.layers\.(\d+)\.mlp\.down_proj$")


@dataclass
class LayerInfo:
    layer_id: int
    module_name: str
    neuron_count: int


class FFNActivationCollector:
    """Collect mean absolute FFN activations from inputs of each layer's down_proj."""

    def __init__(self, model: torch.nn.Module):
        self.model = model
        self.layer_infos, self.down_proj_modules = self._find_down_proj_modules(model)
        if not self.layer_infos:
            raise RuntimeError("No FFN down_proj modules were found. Check model architecture.")

        self.hook_handles: List[torch.utils.hooks.RemovableHandle] = []
        self.current_masks: Dict[str, torch.Tensor] = {}

        self.sum_abs: Dict[str, List[torch.Tensor]] = {}
        self.token_counts: Dict[str, List[int]] = {}
        self.sample_counts: Dict[str, int] = {}

    @staticmethod
    def _find_down_proj_modules(
        model: torch.nn.Module,
    ) -> Tuple[List[LayerInfo], List[torch.nn.Module]]:
        tmp: List[Tuple[int, str, torch.nn.Module]] = []
        for name, module in model.named_modules():
            if not hasattr(module, "in_features"):
                continue
            if _LAYER_PATTERN.search(name):
                layer_id = int(_LAYER_PATTERN.search(name).group(1))
                tmp.append((layer_id, name, module))

        tmp.sort(key=lambda x: x[0])
        infos: List[LayerInfo] = []
        modules: List[torch.nn.Module] = []
        for layer_id, name, module in tmp:
            infos.append(LayerInfo(layer_id=layer_id, module_name=name, neuron_count=module.in_features))
            modules.append(module)
        return infos, modules

    def _init_bucket_if_needed(self, bucket: str) -> None:
        if bucket in self.sum_abs:
            return
        self.sum_abs[bucket] = [
            torch.zeros(info.neuron_count, dtype=torch.float64) for info in self.layer_infos
        ]
        self.token_counts[bucket] = [0 for _ in self.layer_infos]
        self.sample_counts[bucket] = 0

    def set_current_masks(self, masks: Dict[str, torch.Tensor]) -> None:
        self.current_masks = masks
        for bucket in masks.keys():
            self._init_bucket_if_needed(bucket)
            self.sample_counts[bucket] += 1

    def clear_current_masks(self) -> None:
        self.current_masks = {}

    def register_hooks(self) -> None:
        for idx, module in enumerate(self.down_proj_modules):
            handle = module.register_forward_pre_hook(self._make_hook(idx))
            self.hook_handles.append(handle)

    def remove_hooks(self) -> None:
        for handle in self.hook_handles:
            handle.remove()
        self.hook_handles.clear()

    def _make_hook(self, layer_idx: int):
        def hook(_module, inputs):
            if not self.current_masks:
                return
            x = inputs[0]
            if not isinstance(x, torch.Tensor):
                return
            if x.dim() == 2:
                x = x.unsqueeze(0)
            if x.dim() != 3:
                return

            # x: [batch, seq, intermediate_size]
            for bucket, mask in self.current_masks.items():
                if mask.shape[:2] != x.shape[:2]:
                    continue
                mask_on_device = mask.to(device=x.device, dtype=torch.bool)
                selected = x[mask_on_device]
                if selected.numel() == 0:
                    continue

                self.sum_abs[bucket][layer_idx] += selected.detach().abs().sum(dim=0).float().cpu()
                self.token_counts[bucket][layer_idx] += int(selected.shape[0])

        return hook

    def compute_importance(self) -> Dict[str, List[torch.Tensor]]:
        output: Dict[str, List[torch.Tensor]] = {}
        for bucket, layer_sums in self.sum_abs.items():
            layer_scores: List[torch.Tensor] = []
            for i, s in enumerate(layer_sums):
                n = max(1, self.token_counts[bucket][i])
                layer_scores.append((s / n).to(dtype=torch.float32))
            output[bucket] = layer_scores
        return output
