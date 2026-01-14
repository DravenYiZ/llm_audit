from __future__ import annotations

import gc
import json
import os
import random
from pathlib import Path
from typing import Any, Dict, List, Set

import torch
from tqdm import tqdm

from llm_audit.data.datasets import load_dataset, prepare_dataset
from llm_audit.llm_clients.base import GenerationConfig
from llm_audit.llm_clients.factory import create_proxy_clients, create_target_client
from llm_audit.utils.config import dump_config
from llm_audit.utils.dataclasses import dataclass_from_dict
from llm_audit.utils.jsonl import append_jsonl, read_jsonl, write_jsonl
from llm_audit.utils.seed import set_seed
from llm_audit.veilprobe.classifier.train import train_protonet
from llm_audit.veilprobe.features.build import FeatureBuildConfig, build_features
from llm_audit.veilprobe.mapper.dataset import pairs_to_hf_dataset
from llm_audit.veilprobe.mapper.train import MapperTrainConfig, train_mapper
from llm_audit.veilprobe.perturbation.perturb import perturb_text_multi
from llm_audit.veilprobe.sampling import sample_pairs


def _apply_thread_limits(max_threads: int) -> None:
    """Conservative thread limits for shared servers."""
    max_threads = int(max_threads)
    for k in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"]:
        os.environ.setdefault(k, str(max_threads))
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


def _ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def _cuda_cleanup() -> None:
    """Release Python references + CUDA cache to avoid cross-stage GPU OOM."""
    gc.collect()
    if torch.cuda.is_available():
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass
        try:
            torch.cuda.ipc_collect()
        except Exception:
            pass


def _write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


def _read_existing_ids(path: Path) -> Set[str]:
    ids: Set[str] = set()
    if not path.exists():
        return ids

    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except Exception:
                # interrupted write left a partial line; ignore it
                continue
            rid = obj.get("id", None)
            if rid is not None:
                ids.add(str(rid))
    return ids


def _build_input_texts(dataset_storage_dir: Path, out_jsonl: Path, *, force: bool) -> None:
    """Create the unified input_texts.jsonl consumed by VeilProbe sampling.

    IMPORTANT (DE-COP arXivTection):
    HF 数据里常见的 id 是“paper/resource-level id”（大约只有 50 个 unique），
    但样本量是 ~1549。若直接复用该 id，Stage2 的 resume/dedup 逻辑会把大量样本跳过，
    导致 pairs_original.jsonl 只有 ~50 行。

    因此这里强制给每一行生成唯一 id，并保留原始 id 到 source_id 用于追溯。

    Output schema（多字段安全，后续读取不会受影响）:
      {"id": str, "source_id": str|None, "text": str, "raw_text": str, "label": 0/1}
    """
    if out_jsonl.exists() and not force:
        return

    members_path, nonmembers_path = load_dataset(dataset_storage_dir)
    members = list(read_jsonl(members_path))
    nonmembers = list(read_jsonl(nonmembers_path))

    rows: List[Dict[str, Any]] = []
    for i, r in enumerate(members + nonmembers):
        base_id = r.get("id", None)
        base_id = str(base_id) if base_id is not None else None

        # 强制逐行唯一：保留 base_id 以便追溯，同时把 i 拼进去
        uid = f"{base_id}__{i}" if base_id else str(i)

        text = str(r.get("text", ""))
        raw_text = str(r.get("raw_text", text))
        rows.append(
            {
                "id": uid,
                "source_id": base_id,
                "text": text,
                "raw_text": raw_text,
                "label": int(r.get("label", 0)),
            }
        )

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(out_jsonl, rows)


def _choose_ground_truth_ids(pairs_jsonl: Path, gt_total: int, seed: int) -> Dict[str, List[str]]:
    rows = list(read_jsonl(pairs_jsonl))
    pos = [str(r["id"]) for r in rows if int(r.get("label", 0)) == 1]
    neg = [str(r["id"]) for r in rows if int(r.get("label", 0)) == 0]

    rnd = random.Random(int(seed))
    rnd.shuffle(pos)
    rnd.shuffle(neg)

    per_class = max(1, int(gt_total) // 2)
    pos_ids = pos[:per_class]
    neg_ids = neg[:per_class]
    return {"pos_ids": pos_ids, "neg_ids": neg_ids}


def run_step1(cfg: Dict[str, Any], force: bool = False) -> Dict[str, float]:
    run = cfg.get("run", {}) or {}
    seed = int(run.get("seed", 42))
    set_seed(seed)
    _apply_thread_limits(int(run.get("max_threads", 16)))

    artifact_root = Path(str(run.get("artifact_root", "runs"))).expanduser()
    run_name = str(run.get("name", "step1_run"))
    run_dir = artifact_root / run_name
    _ensure_dir(run_dir)

    dump_config(run_dir / "config_resolved.yaml", cfg)

    ds_cfg = cfg.get("dataset", {}) or {}
    dataset_storage_dir = Path(str(ds_cfg.get("storage_dir", run_dir / "datasets"))).expanduser()
    _ensure_dir(dataset_storage_dir)

    if force or not (
        (dataset_storage_dir / "members.jsonl").exists() and (dataset_storage_dir / "nonmembers.jsonl").exists()
    ):
        prepare_dataset(cfg, force=force)

    generated_dir = run_dir / "generated"
    pairs_dir = run_dir / "pairs"
    mapper_dir = run_dir / "mapper"
    feat_dir = run_dir / "features"
    clf_dir = run_dir / "classifier"
    for d in [generated_dir, pairs_dir, mapper_dir, feat_dir, clf_dir]:
        _ensure_dir(d)

    input_texts = generated_dir / "input_texts.jsonl"
    pairs_original = pairs_dir / "pairs_original.jsonl"
    pairs_perturbed = pairs_dir / "pairs_perturbed.jsonl"
    gt_json = run_dir / "ground_truth.json"
    features_jsonl = feat_dir / "features.jsonl"

    # --- 1) build inputs ---
    _build_input_texts(dataset_storage_dir, input_texts, force=force)

    # --- 2) sampling (original) ---
    if force or not pairs_original.exists():
        target = create_target_client(cfg)
        sample_pairs(
            target,
            input_jsonl=input_texts,
            output_pairs_jsonl=pairs_original,
            cfg=(cfg.get("sampling", {}) or {}),
            limit=None,
            force=force,
        )
        del target
        _cuda_cleanup()

    # --- 3) perturb + sampling (perturbed) ---
    rows_o = list(read_jsonl(pairs_original))
    total = len(rows_o)

    if force and pairs_perturbed.exists():
        pairs_perturbed.unlink()

    existing = _read_existing_ids(pairs_perturbed) if pairs_perturbed.exists() and not force else set()

    if (not pairs_perturbed.exists()) or force or (len(existing) < total):
        print(
            f"[Step1] Stage3 perturb+sampling start: total={total}, already_done={len(existing)}, out={pairs_perturbed}",
            flush=True,
        )

        target = create_target_client(cfg)
        proxies = create_proxy_clients(cfg)

        samp = cfg.get("sampling", {}) or {}
        gen_cfg = GenerationConfig(
            max_new_tokens=int(samp.get("max_new_tokens", 512)),
            n_suffixes=int(samp.get("n_suffixes", 3)),
            temperature=float(samp.get("temperature", 0.0)),
            top_p=float(samp.get("top_p", 1.0)),
        )

        pert_cfg = cfg.get("perturbation", {}) or {}

        batch_size = int((cfg.get("sampling", {}) or {}).get("batch_size", 1) or 1)
        batch_size = max(1, batch_size)
        use_batch = hasattr(target, "generate_batch")

        pending = []  # list of dicts without suffixes_perturbed yet

        def _flush_pending():
            nonlocal pending
            if not pending:
                return
            pert_prompts = [x["perturbed_text"] for x in pending]
            if use_batch:
                # type: ignore[attr-defined]
                suf_lists = target.generate_batch(pert_prompts, gen_cfg)
            else:
                suf_lists = [target.generate(p, gen_cfg) for p in pert_prompts]

            out_rows = []
            for item, suffixes_perturbed in zip(pending, suf_lists):
                out = {
                    "id": item["id"],
                    "label": item["label"],
                    "text": item["text"],
                    "raw_text": item["raw_text"],
                    "suffixes_perturbed": suffixes_perturbed,
                    "perturbed_text": item["perturbed_text"],
                    "changes": item["changes"],
                }
                out_rows.append(out)
                existing.add(item["id"])

            append_jsonl(pairs_perturbed, out_rows)
            pending = []

        for r in tqdm(rows_o, desc="perturb+sampling", total=total):
            rid = str(r.get("id"))
            if rid in existing:
                continue

            prompt_text = str(r.get("text", ""))
            pert_text, changes = perturb_text_multi(prompt_text, proxies, pert_cfg)

            pending.append(
                {
                    "id": rid,
                    "label": int(r.get("label", 0)),
                    "text": str(r.get("text", "")),
                    "raw_text": str(r.get("raw_text", r.get("text", ""))),
                    "perturbed_text": pert_text,
                    "changes": changes,
                }
            )

            if len(pending) >= batch_size:
                _flush_pending()

        _flush_pending()
        del target, proxies
        _cuda_cleanup()
        print(
            f"[Step1] Stage3 perturb+sampling done: wrote={len(existing)}/{total} rows to {pairs_perturbed}",
            flush=True,
        )
    else:
        print(
            f"[Step1] Stage3 perturb+sampling skipped: already complete ({len(existing)}/{total})",
            flush=True,
        )

    _cuda_cleanup()

    # --- 4) mapper training ---
    mcfg = dataclass_from_dict(MapperTrainConfig, (cfg.get("mapper", {}) or {}))
    train_mapper(pairs_original, pairs_perturbed, mapper_dir, mcfg, force=force)
    _cuda_cleanup()

    # --- 5) choose ground truth split ---
    gt_cfg = cfg.get("ground_truth", {}) or {}
    gt_total = int(gt_cfg.get("total", 50))
    if force or not gt_json.exists():
        gt = _choose_ground_truth_ids(pairs_original, gt_total=gt_total, seed=seed)
        _write_json(gt_json, gt)

    # --- 6) build features ---
    fcfg = dataclass_from_dict(FeatureBuildConfig, (cfg.get("features", {}) or {}))
    build_features(
        pairs_original_jsonl=pairs_original,
        pairs_perturbed_jsonl=pairs_perturbed,
        mapper_dir=mapper_dir,
        out_features_jsonl=features_jsonl,
        cfg=fcfg,
        device=str(run.get("device", "cuda")),
        ground_truth_json=gt_json,
    )
    _cuda_cleanup()

    # --- 7) train classifier ---
    ccfg = cfg.get("classifier", {}) or {}
    metrics = train_protonet(
        features_jsonl=features_jsonl,
        ground_truth_json=gt_json,
        out_dir=clf_dir,
        cfg=ccfg,
        force=force,
    )
    return metrics
