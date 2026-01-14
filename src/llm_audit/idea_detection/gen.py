from __future__ import annotations

import inspect
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set

from tqdm import tqdm

from llm_audit.data.datasets import load_time_split_jsonl
from llm_audit.idea_detection.clean import CleanConfig, clean_text
from llm_audit.idea_detection.rewrite import RewriteConfig, rewrite_text
from llm_audit.llm_clients.factory import make_target_client
from llm_audit.utils.jsonl import read_jsonl, write_jsonl, append_jsonl
from llm_audit.utils.seed import set_seed


def _count_lines(p: Path) -> int:
    n = 0
    with p.open("r", encoding="utf-8") as f:
        for _ in f:
            n += 1
    return n


def _read_existing_ids(out_jsonl: Path) -> Set[str]:
    ids: Set[str] = set()
    if not out_jsonl.exists():
        return ids
    for r in read_jsonl(out_jsonl):
        rid = r.get("id")
        if rid is not None:
            ids.add(str(rid))
    return ids


def _filter_kwargs_for(cls, kwargs: Dict[str, Any]) -> Dict[str, Any]:
    """Drop unexpected keys to keep configs forward/backward compatible."""
    sig = inspect.signature(cls)
    allowed = set(sig.parameters.keys())
    return {k: v for k, v in (kwargs or {}).items() if k in allowed}


def _alias_clean_kwargs(kw: Dict[str, Any]) -> Dict[str, Any]:
    kw = dict(kw or {})
    if "normalize_whitespace" in kw and "collapse_whitespace" not in kw:
        kw["collapse_whitespace"] = kw.pop("normalize_whitespace")
    return kw


def _alias_rewrite_kwargs(kw: Dict[str, Any]) -> Dict[str, Any]:
    kw = dict(kw or {})
    if "n_rewrites" in kw and "n" not in kw:
        kw["n"] = kw.pop("n_rewrites")
    if "num_rewrites" in kw and "n" not in kw:
        kw["n"] = kw.pop("num_rewrites")
    return kw


def generate_step2_pairs(cfg: Dict[str, Any], out_jsonl: Path, *, force: bool = False) -> Path:
    """Generate Step2 jsonl with rewrites and model outputs.

    The pipeline is idempotent: if `out_jsonl` already exists and `force=False`,
    we will resume and only append missing ids.
    """

    run = cfg.get("run", {}) or {}
    seed = int(run.get("seed", 42))
    set_seed(seed)

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    existing = set() if force else _read_existing_ids(out_jsonl)

    ds_cfg = cfg.get("dataset", {}) or {}
    storage_dir = Path(str(ds_cfg.get("storage_dir", "data/datasets")))
    split_name = str(ds_cfg.get("name", "arxiv_time_split"))

    # Expect the dataset loader to have produced a time-split jsonl.
    input_jsonl = load_time_split_jsonl(storage_dir=storage_dir, name=split_name)

    step2 = cfg.get("step2", {}) or {}

    clean_cfg = CleanConfig(**_filter_kwargs_for(CleanConfig, _alias_clean_kwargs(step2.get("clean", {}) or {})))

    rw_cfg = RewriteConfig(**_filter_kwargs_for(RewriteConfig, _alias_rewrite_kwargs(step2.get("rewrite", {}) or {})))

    target = make_target_client(cfg)

    total = _count_lines(input_jsonl)

    buf: List[Dict[str, Any]] = []
    with tqdm(total=total, desc="step2_gen") as pbar:
        for r in read_jsonl(input_jsonl):
            pbar.update(1)
            rid = str(r.get("id"))
            if rid in existing:
                continue

            text = clean_text(str(r.get("text", "")), clean_cfg)
            label = int(r.get("label", 0))

            # 1) Get rewrites of the *prompt* (not the model output) so that
            # downstream vector-space comparisons are well-defined.
            rewrites: List[str] = []
            for _ in range(int(rw_cfg.n)):
                rew = rewrite_text(text, target=target, cfg=rw_cfg)
                rewrites.append(clean_text(rew, clean_cfg))

            # 2) Get model outputs for original + rewrites
            out_orig = target.generate(text, rw_cfg.to_generation_cfg())[0]
            outs_rewrites: List[str] = []
            for rw in rewrites:
                outs_rewrites.append(target.generate(rw, rw_cfg.to_generation_cfg())[0])

            row = {
                "id": rid,
                "label": label,
                "text": text,
                "rewrites": rewrites,
                "out_orig": out_orig,
                "outs_rewrites": outs_rewrites,
            }

            buf.append(row)
            if len(buf) >= 10:
                append_jsonl(out_jsonl, buf)
                buf = []

    if buf:
        append_jsonl(out_jsonl, buf)

    return out_jsonl
