from __future__ import annotations

import json
import dataclasses
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from sklearn.metrics import roc_auc_score

from .classifier import ClassifierConfig, train_and_evaluate
from .embedder import EmbedderConfig, HFTextEmbedder
from .features import FeatureConfig, build_features_for_sample, mean_vec, _normalize
from .text_clean import CleanConfig, clean_text
from llm_audit.utils.jsonl import read_jsonl


@dataclass
class VectorFeatureConfig:
    """Optional projected embedding features to boost separability.

    Warning: this can inflate AUC on time-split datasets by learning distribution shifts
    that are not strictly 'membership'. Use with care when reporting.
    """

    enabled: bool = False
    use_prompt_vec: bool = True
    use_sout_vec: bool = True
    use_gt_vec: bool = True
    use_delta_vec: bool = True  # sout - prompt
    proj_dim: int = 64
    method: str = "gaussian"  # gaussian | sparse
    seed: int = 42


def _vec_cfg_from_dict(d: Dict[str, Any]) -> VectorFeatureConfig:
    if not d:
        return VectorFeatureConfig(enabled=False)
    return VectorFeatureConfig(**d)


def _build_concat_vec(prompt_vec: np.ndarray, sout_mean: np.ndarray, gt_vec: np.ndarray | None, vcfg: VectorFeatureConfig) -> np.ndarray:
    parts: List[np.ndarray] = []
    if vcfg.use_prompt_vec:
        parts.append(prompt_vec)
    if vcfg.use_sout_vec:
        parts.append(sout_mean)
    if vcfg.use_gt_vec and gt_vec is not None and getattr(gt_vec, "size", 0):
        parts.append(gt_vec)
    if vcfg.use_delta_vec:
        parts.append(_normalize(sout_mean - prompt_vec))
    if not parts:
        return np.zeros((0,), dtype=np.float32)
    return np.concatenate(parts, axis=0).astype(np.float32)


def _unsup_scores(feats_list: List[Dict[str, float]]) -> np.ndarray:
    # Preference order: gt_sim_s (if present), else -agg_ratio (smaller ratio => more 'member-like'), else -agg_out_dist
    scores = []
    for d in feats_list:
        s = float(d.get("gt_sim_s", 0.0))
        if abs(s) < 1e-12:
            s = -float(d.get("agg_ratio", 0.0))
        if abs(s) < 1e-12:
            s = -float(d.get("agg_out_dist", 0.0))
        scores.append(s)
    return np.asarray(scores, dtype=np.float32)


def run_idea_member_detection(step2_pairs_jsonl: Path, cfg: Dict[str, Any]) -> Dict[str, float]:
    idea = cfg.get("idea_detection", {}) or {}

    emb_cfg = EmbedderConfig(**(idea.get("embedder", {}) or {}))
    embedder = HFTextEmbedder(emb_cfg)

    # --- Config compatibility + robustness ---
    clean_kwargs = dict(idea.get("clean", {}) or {})
    # Backward alias
    if "normalize_whitespace" in clean_kwargs and "collapse_whitespace" not in clean_kwargs:
        clean_kwargs["collapse_whitespace"] = bool(clean_kwargs.pop("normalize_whitespace"))
    # Drop unknown keys so configs can evolve without crashing.
    clean_allowed = {f.name for f in dataclasses.fields(CleanConfig)}
    clean_kwargs = {k: v for k, v in clean_kwargs.items() if k in clean_allowed}
    clean_cfg = CleanConfig(**clean_kwargs)
    feat_cfg = FeatureConfig(**(idea.get("features", {}) or {}))
    vec_cfg = _vec_cfg_from_dict(idea.get("vector_features", {}) or {})

    clf_kwargs = dict(idea.get("classifier", {}) or {})
    # Backward alias
    if "holdout_frac" in clf_kwargs and "test_size" not in clf_kwargs:
        clf_kwargs["test_size"] = clf_kwargs.pop("holdout_frac")
    clf_allowed = {f.name for f in dataclasses.fields(ClassifierConfig)}
    clf_kwargs = {k: v for k, v in clf_kwargs.items() if k in clf_allowed}
    clf_cfg = ClassifierConfig(**clf_kwargs)

    # NOTE: read_jsonl returns an iterator; materialize so we can reuse and validate.
    rows = list(read_jsonl(step2_pairs_jsonl))
    if len(rows) == 0:
        raise RuntimeError(f"No rows found in {step2_pairs_jsonl}")

    # 1) collect texts to embed
    prompt_texts: List[str] = []
    gt_texts: List[str] = []
    out_texts: List[str] = []

    for r in rows:
        prompt_texts.append(clean_text(str(r.get("text", "")), clean_cfg))
        gt_texts.append(clean_text(str(r.get("gt_suffix", "")), clean_cfg))

        s_outs = [clean_text(t, clean_cfg) for t in (r.get("s_outputs") or [])]
        out_texts.extend(s_outs)

        for rw in (r.get("rewrites") or []):
            out_texts.extend([clean_text(t, clean_cfg) for t in (rw.get("outputs") or [])])

    # 2) embed
    prompt_vecs = embedder.encode(prompt_texts).numpy()
    if any(t.strip() for t in gt_texts):
        gt_vecs = embedder.encode(gt_texts).numpy()
    else:
        gt_vecs = np.zeros_like(prompt_vecs)

    out_vecs = embedder.encode(out_texts).numpy() if out_texts else np.zeros((0, prompt_vecs.shape[1]), dtype=np.float32)

    # 3) per-sample features
    feats_list: List[Dict[str, float]] = []
    vec_list: List[np.ndarray] = []
    y_list: List[int] = []

    cursor = 0
    for i, r in enumerate(rows):
        y_list.append(int(r.get("label", 0)))
        prompt = prompt_texts[i]
        pvec = prompt_vecs[i]
        gt_suffix = gt_texts[i]
        gvec = gt_vecs[i]

        s_out_texts = [clean_text(t, clean_cfg) for t in (r.get("s_outputs") or [])]
        n_s = len(s_out_texts)
        s_out_vecs = out_vecs[cursor : cursor + n_s] if n_s > 0 else np.zeros((0, pvec.shape[0]), dtype=np.float32)
        cursor += n_s

        rew_struct: List[Tuple[str, np.ndarray, np.ndarray, List[str]]] = []
        for rw in (r.get("rewrites") or []):
            rp = clean_text(str(rw.get("rewrite", "")), clean_cfg)
            # embedding for rewrite prompt (usually few, cost is acceptable)
            rp_vec = embedder.encode([rp]).numpy()[0]
            r_out_texts = [clean_text(t, clean_cfg) for t in (rw.get("outputs") or [])]
            n_r = len(r_out_texts)
            r_out_vecs = out_vecs[cursor : cursor + n_r] if n_r > 0 else np.zeros((0, pvec.shape[0]), dtype=np.float32)
            cursor += n_r
            rew_struct.append((rp, rp_vec, r_out_vecs, r_out_texts))

        feats = build_features_for_sample(
            prompt=prompt,
            prompt_vec=pvec,
            s_out_vecs=s_out_vecs,
            s_out_texts=s_out_texts,
            rewrites=rew_struct,
            cfg=feat_cfg,
            gt_suffix=gt_suffix,
            gt_vec=gvec,
        )
        feats_list.append(feats)

        if vec_cfg.enabled:
            sout_mean = mean_vec(s_out_vecs) if s_out_vecs.size else pvec
            vec_list.append(_build_concat_vec(pvec, sout_mean, gvec, vec_cfg))

    # 4) build design matrix
    keys = sorted({k for d in feats_list for k in d.keys()})
    X_scalar = np.asarray([[float(d.get(k, 0.0)) for k in keys] for d in feats_list], dtype=np.float32)
    X = X_scalar

    if vec_cfg.enabled and vec_list and vec_list[0].size:
        V = np.stack(vec_list, axis=0)

        from sklearn.random_projection import GaussianRandomProjection, SparseRandomProjection

        proj_dim = int(vec_cfg.proj_dim)
        if vec_cfg.method.lower().startswith("sparse"):
            rp = SparseRandomProjection(n_components=proj_dim, random_state=int(vec_cfg.seed))
        else:
            rp = GaussianRandomProjection(n_components=proj_dim, random_state=int(vec_cfg.seed))
        Vp = rp.fit_transform(V).astype(np.float32)
        X = np.concatenate([X_scalar, Vp], axis=1)

    y = np.asarray(y_list, dtype=np.int64)

    # 5) unsupervised metric (single score)
    s = _unsup_scores(feats_list)
    # pick direction that maximizes AUC (for reporting convenience)
    auc_pos = roc_auc_score(y, s) if len(np.unique(y)) > 1 else 0.5
    auc_neg = roc_auc_score(y, -s) if len(np.unique(y)) > 1 else 0.5
    if auc_neg > auc_pos:
        auc_unsup = float(auc_neg)
        unsup_sign = -1.0
    else:
        auc_unsup = float(auc_pos)
        unsup_sign = 1.0

    # 6) supervised metrics
    _model, sup_metrics, _oof = train_and_evaluate(X=X, y=y, cfg=clf_cfg, seed=int(cfg.get("run", {}).get("seed", 42)))

    metrics: Dict[str, float] = {
        "n": float(len(y)),
        "auc_unsup": auc_unsup,
        "unsup_sign": float(unsup_sign),
    }
    metrics.update({k: float(v) for k, v in sup_metrics.items()})

    # Persist feature keys for reproducibility
    run = cfg.get("run", {}) or {};
    name = run.get("name", "step2");
    root = Path(run.get("artifact_root", run.get("artifact_dir", "data/runs"))) / name;
    out_dir = root / "outputs" / "step2_idea"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "step2_feature_keys.json").write_text(
        json.dumps({"scalar_keys": keys, "vector_features": vec_cfg.__dict__, "classifier": clf_cfg.__dict__}, indent=2),
        encoding="utf-8",
    )
    (out_dir / "step2_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    return metrics
