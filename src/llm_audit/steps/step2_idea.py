from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

from llm_audit.idea_detection.gen import generate_step2_pairs
from llm_audit.idea_detection.pipeline import run_idea_member_detection
from llm_audit.utils.jsonl import write_jsonl


def _artifact_root(cfg: Dict[str, Any]) -> Path:
    run = cfg.get("run", {}) or {}
    name = run.get("name", "run")
    root = run.get("artifact_root") or run.get("artifact_dir") or "data/runs"
    return Path(root) / str(name)


def run_step2(cfg: Dict[str, Any], force: bool = False, stage: str = "all") -> Dict[str, float]:
    artifact_root = _artifact_root(cfg)
    gen_dir = artifact_root / "generated"
    out_dir = artifact_root / "outputs"
    gen_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    pairs_path = gen_dir / "step2_pairs.jsonl"

    if stage in ("all", "gen"):
        generate_step2_pairs(cfg, pairs_path, force=force)

    metrics: Dict[str, float] = {}
    if stage in ("all", "detect"):
        metrics = run_idea_member_detection(step2_pairs_jsonl=pairs_path, cfg=cfg)
        metrics_path = out_dir / "step2_metrics.json"
        write_jsonl(metrics_path, [{"metrics": metrics}])
        print(f"[Step2] Metrics: {metrics}")

    return metrics
