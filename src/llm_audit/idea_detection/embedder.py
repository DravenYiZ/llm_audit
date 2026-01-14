from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Optional

import torch
from transformers import AutoModel, AutoTokenizer

from llm_audit.utils.hf_device import prepare_inputs_for_hf_model, model_uses_device_map


@dataclass
class EmbedderConfig:
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    device: str = "cpu"
    batch_size: int = 32
    max_length: int = 256
    normalize: bool = True
    dtype: Optional[str] = None
    prefix: str = ""


def _mean_pool(last_hidden: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    mask = attention_mask.unsqueeze(-1).type_as(last_hidden)
    summed = (last_hidden * mask).sum(dim=1)
    denom = mask.sum(dim=1).clamp_min(1e-9)
    return summed / denom


class HFTextEmbedder:
    def __init__(self, cfg: EmbedderConfig):
        self.cfg = cfg
        self.tokenizer = AutoTokenizer.from_pretrained(cfg.model_name)
        self.model = AutoModel.from_pretrained(cfg.model_name)

        self.base_device = torch.device(cfg.device)
        try:
            if not model_uses_device_map(self.model):
                self.model.to(self.base_device)
        except Exception:
            pass
        self.model.eval()

        if cfg.dtype:
            dt = {
                "float16": torch.float16,
                "fp16": torch.float16,
                "bfloat16": torch.bfloat16,
                "bf16": torch.bfloat16,
                "float32": torch.float32,
                "fp32": torch.float32,
            }.get(cfg.dtype.lower())
            if dt is None:
                raise ValueError(f"Unknown embedder dtype: {cfg.dtype}")
            try:
                self.model.to(dt)
            except Exception:
                pass

    @torch.no_grad()
    def encode(self, texts: Iterable[str]) -> torch.Tensor:
        texts_list = list(texts)
        if len(texts_list) == 0:
            return torch.empty((0, 0))

        all_vecs: List[torch.Tensor] = []
        bs = int(self.cfg.batch_size)
        pref = self.cfg.prefix or ""

        for i in range(0, len(texts_list), bs):
            batch = [pref + (t if isinstance(t, str) else str(t)) for t in texts_list[i : i + bs]]
            enc = self.tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=int(self.cfg.max_length),
                return_tensors="pt",
            )

            inputs = prepare_inputs_for_hf_model(enc, self.model, fallback=self.base_device)
            out = self.model(**inputs)

            attn = inputs.get("attention_mask")
            if attn is None:
                attn = torch.ones(out.last_hidden_state.shape[:2], dtype=torch.long, device=out.last_hidden_state.device)

            pooled = _mean_pool(out.last_hidden_state, attn)
            if self.cfg.normalize:
                pooled = torch.nn.functional.normalize(pooled, p=2, dim=-1)
            all_vecs.append(pooled.detach().cpu())

        return torch.cat(all_vecs, dim=0)
