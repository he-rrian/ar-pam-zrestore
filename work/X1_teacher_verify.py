# -*- coding: utf-8 -*-
"""验证：只用单帧原声光 ZG[k] 能否精确复现 v24 结果（不需要光片/其它帧）"""
import sys, time; sys.path.insert(0,r"D:/tmp/work")
import numpy as np
from scipy.ndimage import gaussian_filter
exec(open(r"D:/tmp/work/P1_diag.py",encoding="utf-8").read().split("for k in (300")[0])
from S1_surf import raw_env, loess_robust
from U12_v24 import process_layers24
from Z_clean import prune_weak, spike_clean, clean23

def teacher(k, P=None):
    if P is None: P=gaussian_filter(np.asarray(ZG[k],np.float32),(0.7,0.8))
    L256=post(P,rl(P,256,3.3,0.0),0.20).astype(np.float32)
    hi=float(np.percentile(L256,99.5))
    raw=raw_env(P); s,rob=loess_robust(raw,bw=28.0)
    o=process_layers24(L256,s,hi)
    a=prune_weak(o,hi); b,_,_=spike_clean(a,hi); b=b.astype(np.float32)
    fin=clean23(b,hi,s)
    return dict(P=P,L256=L256,hi=hi,s=s,raw=o.astype(np.float32),fin=fin)

if __name__=="__main__":
    q16=np.load("q16_cache.npz"); q24=np.load("q24_cache.npz")
    for k in (150,350,750):
        t=time.time(); d=teacher(k); dt=time.time()-t
        s0=q16["k%d_s"%k]; f0=q24["k%d_out24f"%k]; hi0=float(q24["k%d_hi24"%k])
        print("k=%d %.2fs | hi %.6f vs %.6f | max|s diff| %.2e | max|fin diff| %.2e | sum ratio %.6f"%(
            k,dt,d["hi"],hi0,np.abs(d["s"]-s0).max(),np.abs(d["fin"]-f0).max(),d["fin"].sum()/f0.sum()),flush=True)
    # frame-to-frame variation
    z=np.load(r"D:/tmp/work/1_pam_v2.npy",mmap_mode="r")
    def corr(a,b):
        a=a.ravel()-a.mean(); b=b.ravel()-b.mean(); return float(a@b/(np.linalg.norm(a)*np.linalg.norm(b)+1e-9))
    for a,b in ((350,351),(350,355),(350,450),(150,850),(0,999)):
        print("corr(%d,%d)=%.3f  mean=%.5f vs %.5f"%(a,b,corr(np.asarray(z[a],np.float32),np.asarray(z[b],np.float32)),float(np.asarray(z[a]).mean()),float(np.asarray(z[b]).mean())))
