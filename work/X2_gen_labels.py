# -*- coding: utf-8 -*-
"""对全部 1000 帧原声光运行 v24 教师（单帧、无光片），缓存 (P→L256,s,hi,v24 mask) 用于蒸馏训练"""
import sys, os, time; sys.path.insert(0,r"D:/tmp/work")
import numpy as np
from scipy.ndimage import gaussian_filter
from multiprocessing import Pool
H,W=457,1000
_ZG=None
def _init():
    global _ZG
    _ZG=np.load(r"D:/tmp/work/1_pam_v2.npy",mmap_mode="r")
def _work(k):
    import sys as _s
    if r"D:/tmp/work" not in _s.path: _s.path.insert(0,r"D:/tmp/work")
    from P1_diag import rl, post
    from S1_surf import raw_env, loess_robust
    from U12_v24 import process_layers24
    from Z_clean import prune_weak, spike_clean, clean23
    P=gaussian_filter(np.asarray(_ZG[k],np.float32),(0.7,0.8))
    L256=post(P,rl(P,256,3.3,0.0),0.20).astype(np.float32)
    hi=float(np.percentile(L256,99.5))
    raw=raw_env(P); s,rob=loess_robust(raw,bw=28.0)
    o=process_layers24(L256,s,hi)
    a=prune_weak(o,hi); b,_,_=spike_clean(a,hi); b=b.astype(np.float32)
    fin=clean23(b,hi,s)
    mask=(fin>0).astype(np.uint8)
    l16=np.clip(L256/max(hi,1e-6),0,8).astype(np.float16)
    return k, mask, l16, s.astype(np.float32), np.float32(hi)

if __name__=="__main__":
    N=1000
    out_mask=np.zeros((N,H,W),np.uint8); out_l=np.zeros((N,H,W),np.float16)
    out_s=np.zeros((N,W),np.float32); out_hi=np.zeros(N,np.float32)
    t0=time.time(); done=0
    with Pool(24, initializer=_init) as pool:
        for k,mask,l16,s,hi in pool.imap_unordered(_work, range(N), chunksize=4):
            out_mask[k]=mask; out_l[k]=l16; out_s[k]=s; out_hi[k]=hi
            done+=1
            if done%100==0: print("done %d/%d  %.0fs"%(done,N,time.time()-t0),flush=True)
    np.save(r"D:/tmp/work/X_mask.npy", out_mask)
    np.save(r"D:/tmp/work/X_L16.npy", out_l)
    np.save(r"D:/tmp/work/X_s.npy", out_s)
    np.save(r"D:/tmp/work/X_hi.npy", out_hi)
    print("saved all labels %.0fs"%(time.time()-t0))
