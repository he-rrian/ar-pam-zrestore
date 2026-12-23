# -*- coding: utf-8 -*-
"""用 10 帧分层伪标签训练的 D 模型（Z3_D_strat10.pth）处理小鼠1 全部 1000 帧。
输出：Z9_m1_D10.npy  (1000, 457, 1000) float16，值为按各帧 hi 归一化的 v24 层强度。
"""
import sys, time, json
sys.path.insert(0, r"D:/tmp/work")
import numpy as np, torch
from scipy.ndimage import gaussian_filter
from X5_e2e import Net

OUT = r"D:/tmp/work/Z9_m1_D10.npy"
ZG = np.load(r"D:/tmp/work/1_pam_v2.npy", mmap_mode="r")
S = np.load(r"D:/tmp/work/X_s.npy", mmap_mode="r")
HI = np.load(r"D:/tmp/work/X_hi.npy")
N, H, W = ZG.shape
print("ZG", N, H, W, "S", S.shape, flush=True)

model = Net(3, base=32).cuda()
sd = torch.load(r"D:/tmp/work/Z3_D_strat10.pth", map_location="cuda")
model.load_state_dict(sd); model.eval()

mm = np.lib.format.open_memmap(OUT, mode="w+", dtype=np.float16, shape=(N, H, W))
stats = {"frame_sum": [], "frame_max": []}
t0 = time.time()
rows = np.arange(H, dtype=np.float32)[:, None]
with torch.no_grad():
    for k in range(N):
        z = np.asarray(ZG[k], np.float32)
        p5 = float(np.percentile(z, 99.5))
        P = gaussian_filter(z, (0.7, 0.8)) / max(p5, 1e-6)
        hp = P - gaussian_filter(P, 3.0)
        s = np.asarray(S[k], np.float32)
        d = np.clip((rows - s[None, :]) / 40.0, -1.5, 2.5)
        x = np.stack([P.astype(np.float32), hp.astype(np.float32), d.astype(np.float32)], 0)
        y = model(torch.from_numpy(x[None]).cuda())
        y = torch.clamp(y[0, 0], min=0).float().cpu().numpy().astype(np.float16)
        mm[k] = y
        stats["frame_sum"].append(float(y.sum(dtype=np.float32)))
        stats["frame_max"].append(float(y.max()))
        if (k + 1) % 100 == 0 or k == 0:
            print("k=%4d/%d  sum=%.0f  %.1fs" % (k + 1, N, stats["frame_sum"][-1], time.time() - t0), flush=True)
mm.flush(); del mm
stats["seconds"] = time.time() - t0
stats["hi"] = HI.tolist()
json.dump(stats, open(r"D:/tmp/work/Z9_m1_D10_stats.json", "w"))
print("DONE %d frames in %.1fs -> %s" % (N, time.time() - t0, OUT), flush=True)
