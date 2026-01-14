#!/usr/bin/env python
# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
from pathlib import Path

from llm_audit.utils.config import load_config
from llm_audit.data.datasets import prepare_dataset

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    cfg = load_config(Path(args.config))
    prepare_dataset(cfg)

if __name__ == "__main__":
    main()
