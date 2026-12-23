# -*- coding: utf-8 -*-
"""小鼠4 抽样帧教师 v24 标签（用于零样本评测，不用于训练）"""
import sys, os, time
sys.path.insert(0, r"D:/tmp/work")
import numpy as np
from multiprocessing import Pool
FR=[50,150,250,350,450,550,650,750,850,900,930,950,970,980,990,995]
_G={}
def _init():
    import sys as _s; _s.path.insert(0, r"D:/tmp/work")
    import numpy as _np
    from scipy.ndimage import gaussian_filter
    ns={}
    exec(open(r"D:/tmp/work/P1_diag.py",encoding="utf-8").read().split("for k in (300")[0], ns)
    from S1_surf import raw_env, loess_robust
    from U12_v24 import process_layers24
    from Z_clean import prune_weak, spike_clean, clean23
    _G.update(dict(np=_np, gaussian_filter=gaussian_filter, rl=ns["rl"], post=ns["post"],
                   raw_env=raw_env, loess_robust=loess_robust, process_layers24=process_layers24,
                   prune_weak=prune_weak, spike_clean=spike_clean, clean23=clean23,
                   Z4=_np.load(r"D:/tmp/work/4_pam_v2.npy",mmap_mode="r")))
def _work(k):
    g=_G; np=g["np"]
    P=g["gaussian_filter"](np.asarray(g["Z4"][k],np.float32),(0.7,0.8))
    L256=g["post"](P,g["rl"](P,256,3.3,0.0),0.20).astype(np.float32)
    hi=float(np.percentile(L256,99.5))
    raw=g["raw_env"](P); s,rob=g["loess_robust"](raw,bw=28.0)
    o=g["process_layers24"](L256,s,hi)
    a=g["prune_weak"](o,hi); b,_,_=g["spike_clean"](a,hi); b=b.astype(np.float32)
    fin=g["clean23"](b,hi,s)
    return k, fin.astype(np.float16), L256.astype(np.float16), s.astype(np.float32), np.float32(hi)
if __name__=="__main__":
    t0=time.time(); out={}
    with Pool(min(12,len(FR)), initializer=_init) as p:
        for k,fin,L256,s,hi in p.imap_unordered(_work, FR):
            out[k]=(fin,L256,s,float(hi)); print("done k=%d hi=%.4f pos=%.3f"%(k,hi,float((fin>0).mean())),flush=True)
    d={}
    for k,(fin,L256,s,hi) in out.items():
        d["k%d_fin"%k]=fin; d["k%d_L256"%k]=L256; d["k%d_s"%k]=s; d["k%d_hi"%k]=np.float32(hi)
    np.savez_compressed(r"D:/tmp/work/q4_mouse4_eval.npz", **d)
    print("saved q4_mouse4_eval.npz  %.1fs"%(time.time()-t0))
