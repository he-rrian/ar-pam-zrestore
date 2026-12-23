# -*- coding: utf-8 -*-
"""为 3D 显示准备小鼠1（10 帧模型全量输出）：
   1) X/Y 各 2x 平均降采样 -> (500 Y, 457 Z, 500 X)
   2) 沿 Y 轻度高斯平滑（σ=1.3 帧=26 μm）抑制逐帧闪烁
   3) 阈值 0.04 得掩膜，沿 Y 做 5 帧闭运算（~100 μm）把断开的血管接上
   4) 去掉 3D 小连通块（<200 体素）后写回平滑强度
输出：Z11_m1_3d_clean.npy  float16 (500,457,500), 轴顺序 (Y,Z,X)
"""
import time
import numpy as np
from scipy.ndimage import gaussian_filter1d, maximum_filter1d, minimum_filter1d, label

SRC = r"D:/tmp/work/Z9_m1_D10.npy"
OUT = r"D:/tmp/work/Z11_m1_3d_clean.npy"
z = np.load(SRC, mmap_mode="r")
NY, NZ, NX = 500, 457, 500
t0 = time.time()
V = np.empty((NY, NZ, NX), np.float32)
for i in range(NY):
    a = np.asarray(z[2 * i], np.float32) + np.asarray(z[2 * i + 1], np.float32)
    V[i] = a[:, :2 * NX].reshape(NZ, NX, 2).mean(2)
print("downsample %.0fs" % (time.time() - t0), flush=True)

V = gaussian_filter1d(V, 1.3, axis=0, mode="nearest")
m0 = V > 0.04
print("raw mask frac %.4f  voxels %d" % (m0.mean(), m0.sum()), flush=True)

m = maximum_filter1d(m0.astype(np.uint8), 5, axis=0, mode="nearest") > 0
m = minimum_filter1d(m.astype(np.uint8), 5, axis=0, mode="nearest") > 0
print("after Y-closing frac %.4f voxels %d (added %.1f%%)" % (m.mean(), m.sum(), 100 * (m.sum() - m0.sum()) / max(m0.sum(), 1)), flush=True)

lab, n = label(m, structure=np.ones((3, 3, 3), bool))
cnt = np.bincount(lab.ravel(), minlength=n + 1)
keep = cnt >= 200
keep[0] = False
m2 = keep[lab]
print("components %d  kept %d (>=200 vox)  removed vox %.1f%%" % (n, int(keep.sum() - 0), 100 * (1 - m2.sum() / max(m.sum(), 1))), flush=True)

Vc = np.where(m2, V, 0).astype(np.float16)
np.save(OUT, Vc)
print("saved", OUT, Vc.shape, "%.0fs" % (time.time() - t0), flush=True)
