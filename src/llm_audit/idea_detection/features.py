from __future__ import annotations

from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import Dict, List, Tuple

import numpy as np


@dataclass
class FeatureConfig:
    """Feature engineering options for the Step2 Idea detector.

    The goal is to keep features:
      - black-box (use only text I/O),
      - robust on small n,
      - extensible for later Post-train removal (Step4+).
    """

    eps: float = 1e-6

    # Output / prompt sensitivity ratio: dist(output) / dist(prompt)
    use_prompt_norm: bool = True
    ratio_agg: str = "median"  # median | trimmed_mean | max
    trimmed_frac: float = 0.2

    # Lexical features (often surprisingly helpful on small n)
    use_lexical: bool = True
    ngram_n: int = 4

    # Self-consistency across multiple samples per prompt (k>1)
    use_self_consistency: bool = True

    # Ground-truth continuation similarity features
    # (only active when dataset rows include gt_suffix, produced by dataset.split.enabled)
    use_gt: bool = True
    gt_use_lexical: bool = True


def _normalize(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float32)
    n = float(np.linalg.norm(v) + 1e-9)
    return v / n


def _normalize_rows(mat: np.ndarray) -> np.ndarray:
    mat = np.asarray(mat, dtype=np.float32)
    if mat.ndim != 2 or mat.size == 0:
        return mat
    n = np.linalg.norm(mat, axis=1, keepdims=True) + 1e-9
    return mat / n


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    a = _normalize(a)
    b = _normalize(b)
    return float(np.dot(a, b))


def cos_dist(a: np.ndarray, b: np.ndarray) -> float:
    return float(1.0 - cosine(a, b))


def mean_vec(mat: np.ndarray) -> np.ndarray:
    if mat is None or np.asarray(mat).size == 0:
        return np.zeros((0,), dtype=np.float32)
    mat = np.asarray(mat, dtype=np.float32)
    if mat.ndim == 1:
        return _normalize(mat)
    m = np.mean(mat, axis=0)
    return _normalize(m)


def aggregate(vals: List[float], how: str = "median", trimmed_frac: float = 0.2) -> float:
    if not vals:
        return 0.0
    x = np.asarray(vals, dtype=np.float32)
    how = (how or "median").lower()
    if how == "max":
        return float(np.max(x))
    if how == "median":
        return float(np.median(x))
    if how in {"trimmed_mean", "trimmean", "trim"}:
        k = int(round(float(trimmed_frac) * len(x)))
        if 2 * k >= len(x):
            return float(np.mean(x))
        xs = np.sort(x)[k : len(x) - k]
        return float(np.mean(xs))
    return float(np.mean(x))


def pairwise_mean_cosine(mat: np.ndarray) -> float:
    mat = _normalize_rows(mat)
    if mat is None or mat.size == 0 or mat.shape[0] <= 1:
        return 1.0
    sims = []
    for i in range(mat.shape[0]):
        for j in range(i + 1, mat.shape[0]):
            sims.append(float(mat[i] @ mat[j]))
    return float(np.mean(sims)) if sims else 1.0


def copy_rate(a: str, b: str, n: int = 4) -> float:
    """A cheap lexical overlap proxy (robust for scientific text)."""
    a = (a or "").lower()
    b = (b or "").lower()
    if len(a) < n or len(b) < n:
        return 1.0 if a == b else 0.0

    def grams(s: str) -> set:
        return {s[i : i + n] for i in range(0, len(s) - n + 1)}

    ga = grams(a)
    gb = grams(b)
    if not ga and not gb:
        return 1.0
    return float(len(ga & gb) / (len(ga | gb) + 1e-9))


def seqmatch_ratio(a: str, b: str) -> float:
    return float(SequenceMatcher(a=(a or ""), b=(b or "")).ratio())


def mean_cos_to_target(mat: np.ndarray, tgt: np.ndarray) -> float:
    mat = _normalize_rows(mat)
    tgt = _normalize(tgt)
    if mat is None or mat.size == 0:
        return 0.0
    return float(np.mean(mat @ tgt))


def build_features_for_sample(
    prompt: str,
    prompt_vec: np.ndarray,
    s_out_vecs: np.ndarray,
    s_out_texts: List[str],
    rewrites: List[Tuple[str, np.ndarray, np.ndarray, List[str]]],
    cfg: FeatureConfig,
    gt_suffix: str = "",
    gt_vec: np.ndarray | None = None,
) -> Dict[str, float]:
    """Compute scalar features for a single sample.

    rewrites: list of tuples (rewrite_prompt, rewrite_prompt_vec, rewrite_out_vecs, rewrite_out_texts)
    where all vectors are expected to be L2-normalized row-wise.
    """

    feats: Dict[str, float] = {}

    prompt = prompt or ""
    s_out_texts = s_out_texts or []
    gt_suffix = gt_suffix or ""

    # --- core ratio features (CAP/VeilProbe spirit, but vector-based) ---
    s_mean = mean_vec(s_out_vecs) if np.asarray(s_out_vecs).size else np.zeros_like(prompt_vec)
    d_outs: List[float] = []
    d_prompts: List[float] = []
    ratios: List[float] = []
    prompt_sims: List[float] = []

    for (rp, rp_vec, r_out_vecs, r_out_texts) in (rewrites or []):
        r_mean = mean_vec(r_out_vecs) if np.asarray(r_out_vecs).size else s_mean

        d_out = cos_dist(s_mean, r_mean)
        d_outs.append(d_out)

        d_prompt = cos_dist(prompt_vec, rp_vec)
        d_prompts.append(d_prompt)
        prompt_sims.append(float(1.0 - d_prompt))

        if cfg.use_prompt_norm:
            ratios.append(float(d_out / (d_prompt + float(cfg.eps))))
        else:
            ratios.append(float(d_out))

    feats["n_rewrites"] = float(len(rewrites or []))
    feats["agg_out_dist"] = aggregate(d_outs, how=cfg.ratio_agg, trimmed_frac=cfg.trimmed_frac)
    feats["agg_prompt_dist"] = aggregate(d_prompts, how=cfg.ratio_agg, trimmed_frac=cfg.trimmed_frac)
    feats["agg_ratio"] = aggregate(ratios, how=cfg.ratio_agg, trimmed_frac=cfg.trimmed_frac)
    feats["max_ratio"] = float(np.max(ratios)) if ratios else 0.0
    feats["std_ratio"] = float(np.std(ratios)) if ratios else 0.0
    feats["min_prompt_sim"] = float(np.min(prompt_sims)) if prompt_sims else 0.0
    feats["mean_prompt_sim"] = float(np.mean(prompt_sims)) if prompt_sims else 0.0

    # --- self-consistency (if k>1 outputs per prompt) ---
    if cfg.use_self_consistency:
        feats["cons_s"] = pairwise_mean_cosine(s_out_vecs) if np.asarray(s_out_vecs).size else 1.0
        cons_r = []
        for (_, _rp_vec, r_out_vecs, _r_out_texts) in (rewrites or []):
            if np.asarray(r_out_vecs).size and np.asarray(r_out_vecs).shape[0] > 1:
                cons_r.append(pairwise_mean_cosine(r_out_vecs))
        feats["cons_r_mean"] = float(np.mean(cons_r)) if cons_r else 1.0
        feats["cons_gap"] = float(feats["cons_s"] - feats["cons_r_mean"])

    # --- lexical overlap proxies ---
    if cfg.use_lexical:
        s0 = s_out_texts[0] if len(s_out_texts) > 0 else ""
        feats["copy_s"] = copy_rate(prompt, s0, n=int(cfg.ngram_n))
        feats["seqmatch_s"] = seqmatch_ratio(prompt, s0)

        r_copies = []
        r_seq = []
        for (rp, _rp_vec, _r_out_vecs, r_out_texts) in (rewrites or []):
            r0 = r_out_texts[0] if len(r_out_texts) > 0 else ""
            r_copies.append(copy_rate(rp, r0, n=int(cfg.ngram_n)))
            r_seq.append(seqmatch_ratio(rp, r0))

        feats["copy_r_mean"] = float(np.mean(r_copies)) if r_copies else 0.0
        feats["copy_gap"] = float(feats["copy_s"] - feats["copy_r_mean"])
        feats["seqmatch_r_mean"] = float(np.mean(r_seq)) if r_seq else 0.0
        feats["seqmatch_gap"] = float(feats["seqmatch_s"] - feats["seqmatch_r_mean"])

    # --- ground-truth continuation similarity (stronger than rewrite-stability alone) ---
    if cfg.use_gt and gt_vec is not None and np.asarray(gt_vec).size:
        feats["gt_sim_s"] = mean_cos_to_target(s_out_vecs, gt_vec) if np.asarray(s_out_vecs).size else cosine(s_mean, gt_vec)
        r_gt = []
        for (_rp, _rp_vec, r_out_vecs, _r_out_texts) in (rewrites or []):
            if np.asarray(r_out_vecs).size:
                r_gt.append(mean_cos_to_target(r_out_vecs, gt_vec))
        feats["gt_sim_r_mean"] = float(np.mean(r_gt)) if r_gt else 0.0
        feats["gt_sim_gap"] = float(feats["gt_sim_s"] - feats["gt_sim_r_mean"])

        if cfg.gt_use_lexical:
            s0 = s_out_texts[0] if len(s_out_texts) > 0 else ""
            feats["gt_copy_s"] = copy_rate(gt_suffix, s0, n=int(cfg.ngram_n))
            feats["gt_seqmatch_s"] = seqmatch_ratio(gt_suffix, s0)
            feats["gt_len_ratio_s"] = float((len(s0) + 1e-6) / (len(gt_suffix) + 1e-6))
    else:
        feats["gt_sim_s"] = 0.0
        feats["gt_sim_r_mean"] = 0.0
        feats["gt_sim_gap"] = 0.0

    # --- basic lengths (often stabilizes models on tiny n) ---
    feats["len_prompt"] = float(len(prompt))
    feats["len_sout0"] = float(len(s_out_texts[0]) if s_out_texts else 0)

    return feats
