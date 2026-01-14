#!/usr/bin/env python
# -*- coding: utf-8 -*-
import argparse
from pathlib import Path
from llm_audit.utils.config import load_config
from llm_audit.llm_clients.factory import make_proxy_clients
from llm_audit.veilprobe.perturbation.io import load_pairs_as_texts
from llm_audit.veilprobe.perturbation.perturb import perturb_batch
from llm_audit.utils.jsonl import write_jsonl

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--proxy-device", default=None)
    args=ap.parse_args()
    cfg=load_config(Path(args.config))
    if args.proxy_device is not None:
        cfg.setdefault("perturbation", {})["proxy_device"]=args.proxy_device
    proxy=make_proxy_clients(cfg)
    texts=load_pairs_as_texts(Path(args.input))
    out=perturb_batch(texts, cfg.get("perturbation",{}), proxy, seed=args.seed)
    write_jsonl(Path(args.output), out)

if __name__=="__main__":
    main()
