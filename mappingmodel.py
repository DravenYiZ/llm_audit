#!/usr/bin/env python
# -*- coding: utf-8 -*-
import argparse
from pathlib import Path
from llm_audit.utils.config import load_config
from llm_audit.veilprobe.mapper.dataset import pairs_to_hf_dataset
from llm_audit.veilprobe.mapper.train import MapperTrainConfig, train_mapper

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--pairs-original", required=True)
    ap.add_argument("--pairs-perturbed", required=True)
    ap.add_argument("--outdir", required=True)
    args=ap.parse_args()
    cfg=load_config(Path(args.config))
    map_cfg=cfg.get("mapper",{})
    tc=MapperTrainConfig(
        base_model=str(map_cfg.get("base_model","t5-small")),
        max_src_len=int(map_cfg.get("max_src_len",256)),
        max_tgt_len=int(map_cfg.get("max_tgt_len",256)),
        train_batch_size=int(map_cfg.get("train_batch_size",8)),
        eval_batch_size=int(map_cfg.get("eval_batch_size",8)),
        lr=float(map_cfg.get("lr",3e-4)),
        num_train_epochs=int(map_cfg.get("num_train_epochs",2)),
        fp16=bool(map_cfg.get("fp16",False)),
        seed=int(cfg.get("run",{}).get("seed",42)),
    )
    outdir=Path(args.outdir)
    ds_o=pairs_to_hf_dataset(Path(args.pairs_original), src_field="text", max_suffixes=int(cfg.get("sampling",{}).get("n_suffixes",1)))
    ds_p=pairs_to_hf_dataset(Path(args.pairs_perturbed), src_field="perturbed_text", max_suffixes=int(cfg.get("sampling",{}).get("n_suffixes",1)))
    train_mapper(ds_o, outdir/"mapper_original", tc)
    train_mapper(ds_p, outdir/"mapper_perturbed", tc)

if __name__=="__main__":
    main()
