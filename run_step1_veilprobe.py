#!/usr/bin/env python
# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

# Allow running from project root without `pip install -e .`
ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if SRC.exists() and str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from llm_audit.utils.config import load_config


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    cfg = load_config(Path(args.config))

    # Optional: respect config-based CUDA_VISIBLE_DEVICES before importing torch in downstream modules
    run = cfg.get("run", {}) or {}
    cuda_visible = str(run.get("cuda_visible_devices", "")).strip()
    if cuda_visible:
        os.environ["CUDA_VISIBLE_DEVICES"] = cuda_visible

    from llm_audit.steps.step1_veilprobe import run_step1

    run_step1(cfg, force=args.force)


if __name__ == "__main__":
    main()
