# -*- coding: utf-8 -*-
"""小鼠4 全部 998 帧：只算表面弧 s（供 D 模型输入深度通道），不算教师 RL/层链接。
输出：Z16_m4_S.npy (998,1000) float32
"""
import sys, time
sys.path.insert(0, r"D:/tmp/work")
import numpy as np
from multiprocessing import Pool
from scipy.ndimage import gaussian_filter

Z4 = None

def _init():
    global Z4
    Z4 = np.load(r"D:/tmp/work/4_pam_v2.npy", mmap_mode="r")

def _work(k):
    import sys as _s
    if r"D:/tmp/work" not in _s.path:
        _s.path.insert(0, r"D:/tmp/work")
    from S1_surf import raw_env, loess_robust
    P = gaussian_filter(np.asarray(Z4[k], np.float32), (0.7, 0.8))
    raw = raw_env(P)
    s, rob = loess_robust(raw, bw=28.0)
    return k, s.astype(np.float32)

if __name__ == "__main__":
    N = 998
    out = np.zeros((N, 1000), np.float32)
    t0 = time.time(); done = 0
    with Pool(24, initializer=_init) as p:
        for k, s in p.imap_unordered(_work, range(N), chunksize=4):
            out[k] = s; done += 1
            if done % 100 == 0:
                print("%d/%d %.0fs" % (done, N, time.time() - t0), flush=True)
    np.save(r"D:/tmp/work/Z16_m4_S.npy", out)
    print("saved Z16_m4_S.npy %.0fs" % (time.time() - t0), flush=True)
