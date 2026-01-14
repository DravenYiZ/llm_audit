#!/usr/bin/env python
# -*- coding: utf-8 -*-
import argparse
from pathlib import Path
from llm_audit.utils.config import load_config
from llm_audit.veilprobe.classifier.train import train_protonet

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--features", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--device", default=None)
    args=ap.parse_args()
    cfg=load_config(Path(args.config))
    if args.device is not None:
        cfg.setdefault("run", {})["device"]=args.device
    seed=int(cfg.get("run",{}).get("seed",42))
    device=str(cfg.get("run",{}).get("device","cpu"))
    m=train_protonet(Path(args.features), Path(args.outdir), cfg, seed=seed, device=device)
    print("metrics:", m)

if __name__=="__main__":
    main()
