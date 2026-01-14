from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Dict, Optional, Tuple

import numpy as np
from sklearn.model_selection import StratifiedKFold, train_test_split, cross_val_predict
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, roc_curve


@dataclass
class ClassifierConfig:
    """Supervised detector used in Step2.

    We keep this config intentionally flexible because you will iterate heavily in Step2.
    Unknown keys should be filtered out by the pipeline before constructing this dataclass.
    """

    # --- General ---
    kind: str = "logreg"  # logreg | hgb
    test_size: float = 0.2
    cv_folds: int = 5
    fpr_target: float = 0.05
    seed: int = 42

    # --- Logistic Regression ---
    logreg_C: float = 1.0
    logreg_max_iter: int = 2000
    logreg_solver: str = "lbfgs"
    logreg_class_weight: str | None = "balanced"

    # --- HistGradientBoosting ---
    hgb_learning_rate: float = 0.1
    hgb_max_depth: int = 3
    hgb_max_iter: int = 300
    hgb_l2_regularization: float = 0.0


def _make_model(cfg: ClassifierConfig) -> Pipeline:
    kind = (cfg.kind or "logreg").lower()

    if kind == "hgb":
        clf = HistGradientBoostingClassifier(
            learning_rate=float(cfg.hgb_learning_rate),
            max_depth=int(cfg.hgb_max_depth),
            max_iter=int(cfg.hgb_max_iter),
            l2_regularization=float(cfg.hgb_l2_regularization),
            random_state=int(cfg.seed),
        )
        return Pipeline([("scaler", StandardScaler()), ("clf", clf)])

    if kind == "logreg":
        clf = LogisticRegression(
            C=float(cfg.logreg_C),
            max_iter=int(cfg.logreg_max_iter),
            class_weight=cfg.logreg_class_weight,
            solver=str(cfg.logreg_solver),
        )
        return Pipeline([("scaler", StandardScaler()), ("clf", clf)])

    raise ValueError(f"Unknown classifier kind: {cfg.kind}")


def _tpr_at_fpr(y_true: np.ndarray, y_score: np.ndarray, fpr_target: float) -> float:
    fpr, tpr, _ = roc_curve(y_true, y_score)
    idx = np.where(fpr <= fpr_target)[0]
    return float(tpr[idx[-1]]) if len(idx) else float(tpr[0])


def train_and_evaluate(
    X: np.ndarray,
    y: np.ndarray,
    cfg: ClassifierConfig,
    seed: Optional[int] = None,
) -> Tuple[Pipeline, Dict[str, float], Optional[np.ndarray]]:
    """Train a supervised detector and report holdout + CV metrics."""

    if seed is not None and int(seed) != int(cfg.seed):
        cfg = replace(cfg, seed=int(seed))

    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y, dtype=np.int64)
    if X.ndim != 2:
        raise ValueError("X must be a 2D feature matrix")

    # Holdout
    X_tr, X_te, y_tr, y_te = train_test_split(
        X,
        y,
        test_size=float(cfg.test_size),
        random_state=int(cfg.seed),
        stratify=y,
        shuffle=True,
    )
    m_hold = _make_model(cfg)
    m_hold.fit(X_tr, y_tr)
    p_te = m_hold.predict_proba(X_te)[:, 1]

    auc_hold = float(roc_auc_score(y_te, p_te)) if len(np.unique(y_te)) > 1 else 0.5
    tpr_hold = _tpr_at_fpr(y_te, p_te, float(cfg.fpr_target))

    metrics: Dict[str, float] = {
        "auc_holdout": auc_hold,
        f"tpr@fpr{cfg.fpr_target}_holdout": tpr_hold,
        "n": float(len(y)),
    }

    # CV
    oof = None
    if int(cfg.cv_folds) >= 2 and len(np.unique(y)) > 1:
        cv = StratifiedKFold(n_splits=int(cfg.cv_folds), shuffle=True, random_state=int(cfg.seed))
        base_model = _make_model(cfg)
        oof = cross_val_predict(base_model, X, y, cv=cv, method="predict_proba")[:, 1]
        metrics["auc_cv"] = float(roc_auc_score(y, oof))
        metrics[f"tpr@fpr{cfg.fpr_target}_cv"] = _tpr_at_fpr(y, oof, float(cfg.fpr_target))

    # Final model on all data for later inference
    model = _make_model(cfg)
    model.fit(X, y)
    return model, metrics, oof
