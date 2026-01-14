#!/usr/bin/env python3
from __future__ import annotations

import argparse
import random
from pathlib import Path
from typing import Any, Dict, List


def _load_cfg(cfg_path: Path) -> Dict[str, Any]:
    """
    Load config with the project's loader if available; otherwise fall back to PyYAML.
    """
    try:
        from llm_audit.utils.config import load_config  # type: ignore
        return load_config(cfg_path)
    except Exception:
        import yaml  # type: ignore
        with cfg_path.open("r", encoding="utf-8") as f:
            return yaml.safe_load(f)


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    try:
        from llm_audit.utils.jsonl import read_jsonl  # type: ignore
        return list(read_jsonl(path))
    except Exception:
        # Fallback reader (in case utils.jsonl isn't available for some reason)
        import json
        rows: List[Dict[str, Any]] = []
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rows.append(json.loads(line))
        return rows


def _write_jsonl(path: Path, rows: List[Dict[str, Any]]) -> None:
    try:
        from llm_audit.utils.jsonl import write_jsonl  # type: ignore
        write_jsonl(path, rows)
        return
    except Exception:
        import json
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")


def _resolve_artifact_root(run_cfg: Dict[str, Any]) -> Path:
    """
    The repo historically used either artifact_root or artifact_dir.
    Prefer artifact_root, but accept artifact_dir for compatibility.
    """
    root = run_cfg.get("artifact_root") or run_cfg.get("artifact_dir")
    if not root:
        raise KeyError("Missing `run.artifact_root` (or legacy `run.artifact_dir`) in config.")
    return Path(root)


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Build runs/<run.name>/generated/input_texts.jsonl from dataset members/nonmembers."
    )
    ap.add_argument("--config", "-c", required=True, help="Path to the Step1 config YAML.")
    ap.add_argument(
        "--out",
        default=None,
        help="Optional explicit output path. Default: <artifact_root>/<run.name>/generated/input_texts.jsonl",
    )
    ap.add_argument("--limit", type=int, default=None, help="Optional max number of rows to write.")
    ap.add_argument(
        "--shuffle",
        dest="shuffle",
        action="store_true",
        default=True,
        help="Shuffle rows before writing (default: enabled).",
    )
    ap.add_argument(
        "--no-shuffle",
        dest="shuffle",
        action="store_false",
        help="Disable shuffling.",
    )
    ap.add_argument(
        "--force",
        action="store_true",
        help="Overwrite output file if it already exists.",
    )
    args = ap.parse_args()

    cfg_path = Path(args.config).expanduser().resolve()
    if not cfg_path.exists():
        raise FileNotFoundError(f"Config not found: {cfg_path}")

    cfg = _load_cfg(cfg_path)
    run_cfg = cfg.get("run") or {}
    ds_cfg = cfg.get("dataset") or {}

    run_name = run_cfg.get("name")
    if not run_name:
        raise KeyError("Missing `run.name` in config.")

    artifact_root = _resolve_artifact_root(run_cfg)

    storage_dir = ds_cfg.get("storage_dir")
    if not storage_dir:
        raise KeyError("Missing `dataset.storage_dir` in config.")
    storage_dir = Path(storage_dir)

    members_path = storage_dir / "members.jsonl"
    nonmembers_path = storage_dir / "nonmembers.jsonl"

    if not members_path.exists():
        raise FileNotFoundError(f"Missing members.jsonl: {members_path}")
    if not nonmembers_path.exists():
        raise FileNotFoundError(f"Missing nonmembers.jsonl: {nonmembers_path}")

    members = _read_jsonl(members_path)
    nonmembers = _read_jsonl(nonmembers_path)

    rows: List[Dict[str, Any]] = []
    for r in members + nonmembers:
        # Normalize to the fields Step1 expects.
        # - id: string
        # - text: prompt/content
        # - label: 1 for member, 0 for nonmember
        rows.append(
            {
                "id": str(r.get("id")),
                "text": str(r.get("text", "")),
                "label": int(r.get("label", 0)),
            }
        )

    if args.shuffle:
        seed = int(run_cfg.get("seed", 42))
        random.Random(seed).shuffle(rows)

    if args.limit is not None:
        rows = rows[: int(args.limit)]

    if args.out:
        out_path = Path(args.out).expanduser().resolve()
    else:
        out_path = artifact_root / str(run_name) / "generated" / "input_texts.jsonl"

    if out_path.exists() and not args.force:
        raise FileExistsError(
            f"Output already exists: {out_path}\n"
            f"Use --force to overwrite, or pass --out to write elsewhere."
        )

    _write_jsonl(out_path, rows)

    print("Config:", cfg_path)
    print("Dataset storage_dir:", storage_dir)
    print("Members:", len(members), "Nonmembers:", len(nonmembers))
    print("Wrote:", len(rows), "rows")
    print("Output:", out_path)


if __name__ == "__main__":
    main()
