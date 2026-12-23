# -*- coding: utf-8 -*-
"""后处理清理函数（从 S10_v18 / U11_v23 提取，供 v24 变体复用）"""
import numpy as np
from scipy.ndimage import label, median_filter

def prune_weak(out, hi, thr=0.04, ratio=0.5, absf=0.12):
    o = np.array(out, dtype=np.float64, copy=True)
    for x in range(o.shape[1]):
        col = o[:, x]; M = col > thr * hi
        if not M.any(): continue
        lab, n = label(M)
        if n <= 1: continue
        peaks = [float(col[lab == j].max()) for j in range(1, n + 1)]
        es = [float(col[lab == j].sum()) for j in range(1, n + 1)]
        jm = int(np.argmax(es))
        for j in range(1, n + 1):
            if j - 1 == jm: continue
            if peaks[j - 1] < ratio * peaks[jm] or peaks[j - 1] < absf * hi:
                col[lab == j] = 0.0
    return o

def spike_clean(out, hi, thr=0.04, tol=4, maxw=2, win=7):
    o = out.copy(); M = o > thr * hi; W = o.shape[1]
    def clip_side(side):
        e = np.full(W, np.nan)
        for x in range(W):
            w = np.where(M[:, x])[0]
            if w.size: e[x] = w.max() if side == "bot" else -w.min()
        ok = np.isfinite(e)
        if ok.sum() < 10: return 0
        v = e[ok]; med = median_filter(v, size=win, mode="nearest")
        flag = (v - med) > tol; nclip = 0; i = 0; idx = np.where(ok)[0]
        while i < flag.size:
            if not flag[i]: i += 1; continue
            j = i
            while j + 1 < flag.size and flag[j + 1]: j += 1
            if (j - i + 1) <= maxw:
                for t in range(i, j + 1):
                    x = idx[t]; lim = med[t] + 1.0
                    if side == "bot":
                        r1 = int(np.floor(lim)); o[r1 + 1:, x] = 0.0
                    else:
                        r0 = int(np.ceil(-lim)); o[:max(r0 - 1, 0), x] = 0.0
                    nclip += 1
            i = j + 1
        return nclip
    nb = clip_side("bot"); M[:] = o > thr * hi; nt = clip_side("top")
    return o, nb, nt

def clean23(out, hi, s, d_cut=12.0, thin_w=4, tol=3.0, maxw=6, win=11):
    M0 = out > 0.04 * hi; H, W = out.shape
    lab, n = label(M0, structure=np.ones((3, 3), int)); keep = M0.copy()
    for j in range(1, n + 1):
        ys, xs = np.where(lab == j)
        if not ys.size: continue
        w = int(xs.max() - xs.min() + 1)
        if (ys - s[xs]).min() > d_cut and w <= thin_w: keep[lab == j] = False
    def side(mask, which):
        e = np.full(W, np.nan)
        for x in range(W):
            w = np.where(mask[:, x])[0]
            if w.size: e[x] = w.max() if which == "bot" else w.min()
        ok = np.isfinite(e)
        if ok.sum() < 10: return mask, 0
        xs = np.arange(W); v = e[ok]; vi = np.interp(xs, xs[ok], v); vs = median_filter(vi, size=win, mode="nearest")
        exc = (vi - vs) if which == "bot" else (vs - vi)
        flag = (exc > tol) & ok; nclip = 0; i = 0
        while i < W:
            if flag[i]:
                j = i
                while j + 1 < W and flag[j + 1]: j += 1
                if (j - i + 1) <= maxw:
                    for x in range(i, j + 1):
                        lim = vs[x]
                        if which == "bot":
                            r0 = int(np.floor(lim)) + 1; mask[r0:, x] = False
                        else:
                            r1 = int(np.ceil(lim)) - 1; mask[:max(r1 + 1, 0), x] = False
                    nclip += j - i + 1
                i = j + 1
            else: i += 1
        return mask, nclip
    keep, _ = side(keep, "bot"); keep, _ = side(keep, "top")
    return np.where(keep, out, 0.0).astype(np.float32)
