# -*- coding: utf-8 -*-
"""v24：统一“振荡组”口径，消除灰区半留半删
  链接判据（同一列峰 i 浅、j 深，gap=rows[j]-rows[i]）：
    A. 相似复制：7<=gap<=55 且 patch_corr>=0.68              （v16 原规则）
    B. 灰区振荡副本：10<=gap<=16 且 hts[j]<hts[i] 且 patch_corr>=0.55
  连通分组：组内>=2 峰 → 判振荡组 → 整组只保留最靠表面 s 的一层，其余层整个 basin 清零；
            单峰组 → 主峰或 hts>=0.40*hmax 保留（弱孤立拖尾丢弃），保留层写回完整 basin。
  不再做 v21/v23 的 11 列中值包络裁剪（那会把已判保留的真实厚层削薄/挖洞）。
"""
import sys; sys.path.insert(0, r"D:/tmp/work")
import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_filter1d, label
from scipy.signal import find_peaks
from S3_v15 import patch_corr, SIG_C, DIST, MIN_AMP_FRAC, MIN_AMP_LOCAL, MIN_PROM_LOCAL, ZONE_MIN, A_OFF, B_OFF, MAX_HALF

C_HI, C_LO, G_LO, G_HI, R_MAIN = 0.68, 0.55, 10, 16, 0.40

def process_layers24(LG, s, hi, c_hi=C_HI, c_lo=C_LO, g_lo=G_LO, g_hi=G_HI, r_main=R_MAIN, stats=None):
    H, W = LG.shape
    out = np.zeros_like(LG)
    for x in range(W):
        A = int(max(s[x] + A_OFF, 2)); B = int(min(s[x] + B_OFF, H - 3))
        if B - A < 12: continue
        col = LG[:, x].astype(np.float32)
        c = gaussian_filter1d(col, SIG_C, mode="nearest")[A:B]
        zm = c.max()
        if zm <= ZONE_MIN * hi: continue
        pk, _ = find_peaks(c, height=max(MIN_AMP_FRAC * hi, MIN_AMP_LOCAL * zm),
                           prominence=MIN_PROM_LOCAL * zm, distance=DIST)
        if pk.size == 0: continue
        rows = pk + A; hts = c[pk]; m = len(pk)
        parent = list(range(m))
        def find(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]; i = parent[i]
            return i
        nA = nB = 0
        for i in range(m):
            for j in range(i + 1, m):
                dd = int(rows[j] - rows[i])
                if dd < 7 or dd > 55: continue
                cc = patch_corr(LG, int(rows[i]), int(rows[j]), x)
                hitA = cc >= c_hi
                hitB = (not hitA) and (g_lo <= dd <= g_hi) and (hts[j] < hts[i]) and (cc >= c_lo)
                if hitA or hitB:
                    if hitB: nB += 1
                    else: nA += 1
                    ra, rb = find(i), find(j)
                    if ra != rb: parent[ra] = rb
        if stats is not None:
            stats["A"] += nA; stats["B"] += nB
        near = np.where(np.abs(rows - s[x]) <= 12)[0]
        imain = int(near[np.argmax(hts[near])]) if near.size else int(np.argmin(np.abs(rows - s[x])))
        hmax = float(hts[imain])
        groups = {}
        for i in range(m): groups.setdefault(find(i), []).append(i)
        keep = np.zeros(m, bool)
        for g in groups.values():
            if len(g) == 1:
                i = g[0]
                if i == imain or hts[i] >= r_main * hmax: keep[i] = True
            else:
                idx = np.array(g)
                j = idx[np.argmin(np.abs(rows[idx] - s[x]))]
                keep[j] = True
                if stats is not None: stats["osc_groups"] += 1
        # basin 边界按全部峰划分
        up = np.empty(m, np.int32); dn = np.empty(m, np.int32)
        for i in range(m):
            if i == 0:
                r = int(pk[0]); lim = max(0, r - MAX_HALF)
                while r - 1 > lim and c[r - 1] <= c[r]: r -= 1
                up[i] = A + r
            else:
                r = int(np.argmin(c[int(pk[i - 1]):int(pk[i]) + 1])) + int(pk[i - 1]); up[i] = A + r
            if i == m - 1:
                r = int(pk[-1]); lim = min(len(c) - 1, r + MAX_HALF)
                while r + 1 < lim and c[r + 1] <= c[r]: r += 1
                dn[i] = A + r
            else:
                r = int(np.argmin(c[int(pk[i]):int(pk[i + 1]) + 1])) + int(pk[i]); dn[i] = A + r
        for i in range(m):
            if keep[i]:
                a, b = int(up[i]), int(dn[i]) + 1
                if b > a: out[a:b, x] = LG[a:b, x]
    return out

if __name__ == "__main__":
    exec(open(r"D:/tmp/work/P1_diag.py", encoding="utf-8").read().split("for k in (300")[0])
    q16 = np.load(r"D:/tmp/work/q16_cache.npz"); q20 = np.load(r"D:/tmp/work/q20_cache.npz"); q23 = np.load(r"D:/tmp/work/q23_cache.npz")
    KS = (150, 250, 350, 450, 550, 650, 750, 850)
    res = {}
    for k in KS:
        P = gaussian_filter(np.asarray(ZG[k], np.float32), (0.7, 0.8))
        L256 = post(P, rl(P, 256, 3.3, 0.0), 0.20).astype(np.float32)
        hi = float(q20["k%d_hi20" % k]); s = q16["k%d_s" % k]
        st = dict(A=0, B=0, osc_groups=0)
        o24 = process_layers24(L256, s, hi, stats=st)
        res[k] = o24
        print("k=%3d 能%.2f%% (v20 %.2f%% / v23 %.2f%%) 链接 A=%d B(灰区新)=%d osc组=%d" % (
            k, 100*o24.sum()/L256.sum(), 100*q20["k%d_out20"%k].sum()/L256.sum(), 100*q23["k%d_out23"%k].sum()/L256.sum(), st["A"], st["B"], st["osc_groups"]), flush=True)
    np.savez_compressed(r"D:/tmp/work/q24_cache.npz", **{("k%d_out24" % k): res[k] for k in KS})
    print("saved q24")
