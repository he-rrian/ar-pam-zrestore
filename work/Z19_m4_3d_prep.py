# -*- coding: utf-8 -*-
"""小鼠4零样本重建体：2x 显示降采样 -> 原始体，并统计原始/轻接续后的连通性与逐帧连续性。"""
import time
import numpy as np
from scipy.ndimage import gaussian_filter1d, maximum_filter1d, minimum_filter1d, label

SRC = r"D:/tmp/work/Z17_m4_D10.npy"
z = np.load(SRC, mmap_mode="r")
N, H, W = z.shape
NY, NX = N // 2, W // 2
V = np.empty((NY, H, NX), np.float32)
t0 = time.time()
for i in range(NY):
    a = (np.asarray(z[2 * i], np.float32) + np.asarray(z[2 * i + 1], np.float32)) * 0.5
    V[i] = a[:, :2 * NX].reshape(H, NX, 2).mean(2)
if N % 2 == 1:
    V = np.concatenate([V, np.asarray(z[-1], np.float32)[:, :2 * NX].reshape(H, NX, 2).mean(2)[None]], 0)
print("raw volume", V.shape, "%.1fs" % (time.time() - t0), flush=True)
np.save(r"D:/tmp/work/Z19_m4_3d_raw.npy", V.astype(np.float16))

# ---- raw connectivity (threshold 0.04) ----
def stats(m, name):
    lab, n = label(m, structure=np.ones((3, 3, 3), bool))
    cnt = np.bincount(lab.ravel()); cnt[0] = 0
    s = cnt.sum(); order = np.argsort(cnt)[::-1]
    dice = []
    for i in range(len(m) - 1):
        a, b = m[i], m[i + 1]
        dice.append(2.0 * (a & b).sum() / max(a.sum() + b.sum(), 1))
    dice = np.asarray(dice)
    print("%s: vox %.2f%% comps %d largest %.1f%% >=200vox %d share %.1f%% | dice mean %.3f p5 %.3f min %.3f | dice<0.6 %d | per-Y area min/med/max %d/%d/%d" % (
        name, 100 * m.mean(), n, 100 * cnt[order[0]] / max(s, 1), (cnt >= 200).sum(),
        100 * cnt[cnt >= 200].sum() / max(s, 1), dice.mean(), np.percentile(dice, 5), dice.min(),
        (dice < 0.6).sum(), m.sum((1, 2)).min(), int(np.median(m.sum((1, 2)))), m.sum((1, 2)).max()), flush=True)
    return dict(comps=int(n), largest_frac=float(cnt[order[0]] / max(s, 1)),
                big_comps=int((cnt >= 200).sum()), big_share=float(cnt[cnt >= 200].sum() / max(s, 1)),
                dice=dice, mask_frac=float(m.mean()))

mraw = V > 0.04
sr = stats(mraw, "RAW ")

# ---- light cleanup (same as mouse1): Y sigma=1.3, closing 5 frames, remove <200 voxel ----
Vc = gaussian_filter1d(V, 1.3, axis=0, mode="nearest")
m0 = Vc > 0.04
m = maximum_filter1d(m0.astype(np.uint8), 5, axis=0, mode="nearest") > 0
m = minimum_filter1d(m.astype(np.uint8), 5, axis=0, mode="nearest") > 0
lab, n = label(m, np.ones((3, 3, 3), bool))
cnt = np.bincount(lab.ravel(), minlength=n + 1)
keep = cnt >= 200; keep[0] = False
m2 = keep[lab]
Vclean = np.where(m2, Vc, 0).astype(np.float16)
np.save(r"D:/tmp/work/Z19_m4_3d_clean.npy", Vclean)
sc = stats(m2, "CLN ")
np.savez(r"D:/tmp/work/Z19_m4_cont_stats.npz", dice_raw=sr["dice"], dice_cl=sc["dice"],
         n_raw=sr["comps"], n_cl=sc["comps"], largest_raw=sr["largest_frac"], largest_cl=sc["largest_frac"],
         big_raw=sr["big_comps"], big_cl=sc["big_comps"], big_share_raw=sr["big_share"], big_share_cl=sc["big_share"])
print("saved stats and volumes", flush=True)
