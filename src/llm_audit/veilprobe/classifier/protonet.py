from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

@dataclass
class EpisodeConfig:
    n_way: int = 2
    n_support: int = 10
    n_query: int = 10
    episodes: int = 200

class ProtoNet(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim=dim
    def forward(self, support_x: torch.Tensor, support_y: torch.Tensor, query_x: torch.Tensor) -> torch.Tensor:
        classes=torch.unique(support_y)
        protos=[]
        for c in classes:
            protos.append(support_x[support_y==c].mean(dim=0))
        protos=torch.stack(protos,dim=0)
        d=((query_x[:,None,:]-protos[None,:,:])**2).sum(dim=-1)
        return -d

def sample_episode(X: np.ndarray, y: np.ndarray, cfg: EpisodeConfig, rng: np.random.RandomState):
    classes=np.array([0,1])
    sx=[]; sy=[]; qx=[]; qy=[]
    for c in classes:
        idx=np.where(y==c)[0]
        if len(idx)<cfg.n_support+cfg.n_query:
            raise ValueError(f"Not enough samples for class {c}")
        chosen=rng.choice(idx,size=cfg.n_support+cfg.n_query,replace=False)
        sx.append(X[chosen[:cfg.n_support]]); sy.append(np.full(cfg.n_support,c))
        qx.append(X[chosen[cfg.n_support:]]); qy.append(np.full(cfg.n_query,c))
    return np.concatenate(sx,0), np.concatenate(sy,0), np.concatenate(qx,0), np.concatenate(qy,0)
