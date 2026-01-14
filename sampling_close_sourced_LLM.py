#!/usr/bin/env python
# -*- coding: utf-8 -*-
import argparse
from pathlib import Path
from llm_audit.utils.config import load_config
from llm_audit.llm_clients.factory import make_target_client
from llm_audit.veilprobe.sampling import sample_pairs

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--limit", type=int, default=None)
    args=ap.parse_args()
    cfg=load_config(Path(args.config))
    client=make_target_client(cfg)
    sample_pairs(client, Path(args.input), Path(args.output), cfg.get("sampling",{}), limit=args.limit)

if __name__=="__main__":
    main()
