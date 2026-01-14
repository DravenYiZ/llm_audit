from __future__ import annotations
import numpy as np
from scipy.stats import ttest_ind

def welch_ttest_mask(Zc: np.ndarray, y: np.ndarray, alpha: float = 0.01, min_effect: float = 0.1) -> np.ndarray:
    z1=Zc[y==1]; z0=Zc[y==0]
    if len(z1)<2 or len(z0)<2:
        return np.ones((Zc.shape[1],), dtype=bool)
    t,p=ttest_ind(z1,z0,axis=0,equal_var=False,nan_policy="omit")
    m1,m0=np.nanmean(z1,0),np.nanmean(z0,0)
    s1,s0=np.nanstd(z1,0)+1e-8,np.nanstd(z0,0)+1e-8
    pooled=np.sqrt((s1**2+s0**2)/2.0)
    eff=np.abs(m1-m0)/pooled
    mask=(p<alpha) & (eff>=min_effect)
    if mask.sum()==0:
        topk=min(64,Zc.shape[1]); idx=np.argsort(-eff)[:topk]
        mask=np.zeros((Zc.shape[1],),dtype=bool); mask[idx]=True
    return mask
