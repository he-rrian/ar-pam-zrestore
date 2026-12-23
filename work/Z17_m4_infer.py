# -*- coding: utf-8 -*-
"""用小鼠1训练的 10 帧伪标签 D 模型（Z3_D_strat10.pth）零样本处理小鼠4全部 998 帧。
输出：Z17_m4_D10.npy (998,457,1000) float16，归一化层强度（与小鼠1 Z9 同口径）
      Z17_m4_D10_stats.json 含逐帧 sum/max 与估计的 hi_hat（供 txt 换算物理包络幅度）
"""
import sys, time, json
sys.path.insert(0, r"D:/tmp/work")
import numpy as np, torch
from scipy.ndimage import gaussian_filter
from X5_e2e import Net

OUT = r"D:/tmp/work/Z17_m4_D10.npy"
ZG = np.load(r"D:/tmp/work/4_pam_v2.npy", mmap_mode="r")
S = np.load(r"D:/tmp/work/Z16_m4_S.npy", mmap_mode="r")
N, H, W = ZG.shape
print("ZG", N, H, W, "S", S.shape, flush=True)

model = Net(3, base=32).cuda()
sd = torch.load(r"D:/tmp/work/Z3_D_strat10.pth", map_location="cuda")
model.load_state_dict(sd); model.eval()

mm = np.lib.format.open_memmap(OUT, mode="w+", dtype=np.float16, shape=(N, H, W))
stats = {"frame_sum": [], "frame_max": [], "hi_hat": []}
rows = np.arange(H, dtype=np.float32)[:, None]
t0 = time.time()
with torch.no_grad():
    for k in range(N):
        z = np.asarray(ZG[k], np.float32)
        Praw = gaussian_filter(z, (0.7, 0.8))
        p995 = float(np.percentile(Praw, 99.5))
        hi_hat = max(0.8734 * p995 - 0.0033, 1e-4)      # 由小鼠1拟合的 hi 估计，用于 txt 尺度
        P = Praw / max(p995, 1e-6)
        hp = P - gaussian_filter(P, 3.0)
        s = np.asarray(S[k], np.float32)
        d = np.clip((rows - s[None, :]) / 40.0, -1.5, 2.5)
        x = np.stack([P.astype(np.float32), hp.astype(np.float32), d.astype(np.float32)], 0)
        y = model(torch.from_numpy(x[None]).cuda())
        y = torch.clamp(y[0, 0], min=0).float().cpu().numpy().astype(np.float16)
        mm[k] = y
        stats["frame_sum"].append(float(y.sum(dtype=np.float32)))
        stats["frame_max"].append(float(y.max()))
        stats["hi_hat"].append(float(hi_hat))
        if (k + 1) % 100 == 0 or k == 0:
            print("k=%4d/%d sum=%.0f %.1fs" % (k + 1, N, stats["frame_sum"][-1], time.time() - t0), flush=True)
mm.flush(); del mm
stats["seconds"] = time.time() - t0
json.dump(stats, open(r"D:/tmp/work/Z17_m4_D10_stats.json", "w"))
print("DONE %d frames in %.1fs -> %s" % (N, time.time() - t0, OUT), flush=True)
