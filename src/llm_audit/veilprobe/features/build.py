# src/llm_audit/veilprobe/features/build.py
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import math
import numpy as np

from llm_audit.utils.dataclasses import dataclass_from_dict
from llm_audit.utils.jsonl import read_jsonl, write_jsonl
from llm_audit.veilprobe.mapper.extract import MappingFeatureConfig, extract_mapping_features


@dataclass
class FeatureBuildConfig:
    """
    VeilProbe (IJCAI'25) paper-style feature construction.

    Paper feature:
      Z = Zs ⊕ Zec
        Zs  = avg_k Z_map(s, s_out_k)
        Zr  = avg_k Z_map(r, r_out_k)
        Zc  = Zs - Zr
        Zec = Zc with non-critical dims set to 0 (same dim D)
    """
    # extraction
    encode_batch_size: int = 16  # keep this name for YAML backward-compat
    max_src_len: int = 256
    max_tgt_len: int = 256
    representation: str = "full"  # full / full-lt / ll / llt
    max_suffixes: int = 3

    # selection
    ttest_alpha: float = 0.05
    min_effect: float = 0.0
    min_critical_dims: int = 1  # avoid empty mask


def _read_gt_ids(path: Path) -> Tuple[set, set]:
    d = json.loads(path.read_text(encoding="utf-8"))
    pos = set(map(str, d.get("pos_ids", [])))
    neg = set(map(str, d.get("neg_ids", [])))
    return pos, neg


def _first_k_suffixes(suffixes: Any, k: int) -> List[str]:
    if suffixes is None:
        return []
    if isinstance(suffixes, list):
        out: List[str] = []
        for x in suffixes:
            if x is None:
                continue
            out.append(str(x))
            if len(out) >= k:
                break
        return out
    return [str(suffixes)]


def _align_pairs_by_id(pairs_o: List[dict], pairs_r: List[dict]) -> Tuple[List[dict], List[dict]]:
    """Align perturbed rows by id; keep original order."""
    r_by_id: Dict[str, dict] = {}
    for r in pairs_r:
        rid = r.get("id")
        if isinstance(rid, str) and rid not in r_by_id:
            r_by_id[rid] = r

    aligned_o: List[dict] = []
    aligned_r: List[dict] = []
    miss = 0
    for o in pairs_o:
        oid = o.get("id")
        if not isinstance(oid, str):
            continue
        rr = r_by_id.get(oid)
        if rr is None:
            miss += 1
            continue
        aligned_o.append(o)
        aligned_r.append(rr)

    if len(aligned_o) == 0:
        raise ValueError("No aligned pairs found between original and perturbed (by id).")
    if miss > 0:
        print(f"[build_features] warning: missing perturbed rows for {miss} ids (skipped).")

    return aligned_o, aligned_r


def _extract_avg_over_suffixes(
    texts: Sequence[str],
    suffixes_list: Sequence[List[str]],
    mapper_model_dir: Path,
    cfg: FeatureBuildConfig,
    device: Optional[str] = None,
) -> np.ndarray:
    """
    Extract mapping features for (text, suffix) pairs and average over suffixes.
    Returns Z: [N, D]
    """
    flat_texts: List[str] = []
    flat_suffixes: List[str] = []
    counts: List[int] = []

    for t, sfxs in zip(texts, suffixes_list):
        sfxs = sfxs or []
        if len(sfxs) == 0:
            flat_texts.append(t)
            flat_suffixes.append("")
            counts.append(1)
        else:
            for s in sfxs:
                flat_texts.append(t)
                flat_suffixes.append(s)
            counts.append(len(sfxs))

    mcfg = MappingFeatureConfig(
        model_dir=str(mapper_model_dir),
        batch_size=int(cfg.encode_batch_size),
        max_src_len=int(cfg.max_src_len),
        max_tgt_len=int(cfg.max_tgt_len),
        device=str(device or "cuda"),
        representation=str(cfg.representation),
    )

    flat_z = extract_mapping_features(flat_texts, flat_suffixes, mcfg)
    flat_z = np.asarray(flat_z, dtype=np.float32)
    if flat_z.ndim != 2:
        raise ValueError(f"Expected mapping features to be 2D [N, D], got {flat_z.shape}")

    out = np.zeros((len(texts), flat_z.shape[1]), dtype=np.float32)
    idx = 0
    for i, c in enumerate(counts):
        a, b = idx, idx + c
        idx = b
        out[i] = flat_z[a:b].mean(axis=0)
    return out


def _welch_ttest_pvals_and_effect(Zp: np.ndarray, Zn: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    Zp = np.asarray(Zp, dtype=np.float64)
    Zn = np.asarray(Zn, dtype=np.float64)
    n1 = max(1, Zp.shape[0])
    n2 = max(1, Zn.shape[0])

    mu1 = np.nanmean(Zp, axis=0)
    mu2 = np.nanmean(Zn, axis=0)
    v1 = np.nanvar(Zp, axis=0, ddof=1) if n1 > 1 else np.nanvar(Zp, axis=0, ddof=0)
    v2 = np.nanvar(Zn, axis=0, ddof=1) if n2 > 1 else np.nanvar(Zn, axis=0, ddof=0)

    se2 = (v1 / n1) + (v2 / n2)
    se = np.sqrt(np.maximum(se2, 1e-12))
    t = (mu1 - mu2) / se

    num = se2**2
    den = (v1**2) / (n1**2 * max(n1 - 1, 1)) + (v2**2) / (n2**2 * max(n2 - 1, 1))
    df = np.where(den > 0, num / den, 1.0)
    df = np.clip(df, 1.0, 1e9)

    at = np.abs(t)

    try:
        from scipy.stats import t as student_t  # type: ignore

        p = 2.0 * student_t.sf(at, df)
        p = np.clip(p, 0.0, 1.0)
    except Exception:
        p = 2.0 * (1.0 - 0.5 * (1.0 + np.vectorize(math.erf)(at / np.sqrt(2.0))))
        p = np.clip(p, 0.0, 1.0)

    effect = np.abs(mu1 - mu2)
    return p.astype(np.float64), effect.astype(np.float64)


def _select_critical_dims(
    Zc: np.ndarray,
    idx_pos: np.ndarray,
    idx_neg: np.ndarray,
    alpha: float,
    min_effect: float,
) -> List[int]:
    if idx_pos.size == 0 or idx_neg.size == 0:
        return []
    Zp = Zc[idx_pos]
    Zn = Zc[idx_neg]
    pvals, effect = _welch_ttest_pvals_and_effect(Zp, Zn)
    keep = (pvals < float(alpha)) & (effect >= float(min_effect))
    return np.where(keep)[0].astype(int).tolist()


def build_features(
    pairs_original_jsonl: Path,
    pairs_perturbed_jsonl: Path,
    mapper_dir: Path,
    out_features_jsonl: Path,
    cfg: Union[FeatureBuildConfig, Dict[str, Any]],
    device: Optional[str] = None,
    ground_truth_json: Optional[Path] = None,
) -> None:
    if isinstance(cfg, dict):
        cfg = dataclass_from_dict(FeatureBuildConfig, cfg)

    # Use mapper/original if present. Paper-aligned: use the SAME mapper for Zs and Zr.
    mapper_dir_o = mapper_dir / "original" if (mapper_dir / "original").exists() else mapper_dir
    if not mapper_dir_o.exists():
        raise FileNotFoundError(f"mapper_dir does not exist: {mapper_dir_o}")

    pairs_o = read_jsonl(pairs_original_jsonl)
    pairs_r = read_jsonl(pairs_perturbed_jsonl)
    pairs_o, pairs_r = _align_pairs_by_id(pairs_o, pairs_r)

    ids = [str(x["id"]) for x in pairs_o]
    labels = np.array([int(x.get("label", 0)) for x in pairs_o], dtype=np.int64)

    s_texts = [str(x.get("text", "")) for x in pairs_o]
    r_texts = [str(x.get("perturbed_text", x.get("text", ""))) for x in pairs_r]

    k = int(cfg.max_suffixes)
    s_suffixes = [_first_k_suffixes(x.get("suffixes", []), k) for x in pairs_o]
    r_suffixes = [_first_k_suffixes(x.get("suffixes_perturbed", x.get("suffixes", [])), k) for x in pairs_r]

    # IMPORTANT FIX: use mapper_dir_o (NOT mapper_dir root)
    Zs = _extract_avg_over_suffixes(s_texts, s_suffixes, mapper_dir_o, cfg, device=device)
    Zr = _extract_avg_over_suffixes(r_texts, r_suffixes, mapper_dir_o, cfg, device=device)

    if Zs.shape != Zr.shape:
        raise ValueError(f"Zs/Zr shape mismatch: {Zs.shape} vs {Zr.shape}")

    Zc = (Zs - Zr).astype(np.float32)

    if ground_truth_json is None:
        raise ValueError("ground_truth_json is required")
    pos_ids, neg_ids = _read_gt_ids(ground_truth_json)

    idx_pos = np.array([i for i, _id in enumerate(ids) if _id in pos_ids], dtype=np.int64)
    idx_neg = np.array([i for i, _id in enumerate(ids) if _id in neg_ids], dtype=np.int64)

    critical_idx = _select_critical_dims(
        Zc=Zc,
        idx_pos=idx_pos,
        idx_neg=idx_neg,
        alpha=float(cfg.ttest_alpha),
        min_effect=float(cfg.min_effect),
    )

    if len(critical_idx) < int(cfg.min_critical_dims):
        # stable fallback: pick top-|mean diff| dims
        if idx_pos.size > 0 and idx_neg.size > 0:
            diff = np.abs(np.mean(Zc[idx_pos], axis=0) - np.mean(Zc[idx_neg], axis=0))
            topk = int(cfg.min_critical_dims)
            critical_idx = np.argsort(-diff)[:topk].astype(int).tolist()
        else:
            critical_idx = [0]

    mask = np.zeros((Zc.shape[1],), dtype=np.float32)
    mask[np.array(critical_idx, dtype=np.int64)] = 1.0

    Zec = (Zc * mask[None, :]).astype(np.float32)
    Z = np.concatenate([Zs, Zec], axis=1).astype(np.float32)

    meta = {
        "mapping_dir_used": str(mapper_dir_o),
        "mapping_dim": int(Zs.shape[1]),
        "feature_dim": int(Z.shape[1]),
        "zc_dim_selected": int(mask.sum()),
        "ttest_alpha": float(cfg.ttest_alpha),
        "min_effect": float(cfg.min_effect),
        "max_suffixes": int(cfg.max_suffixes),
        "encode_batch_size": int(cfg.encode_batch_size),
    }
    (out_features_jsonl.parent / "features_meta.json").write_text(
        json.dumps(meta, indent=2), encoding="utf-8"
    )

    rows = [{"id": ids[i], "label": int(labels[i]), "z": Z[i].astype(float).tolist()} for i in range(len(ids))]
    write_jsonl(out_features_jsonl, rows)
