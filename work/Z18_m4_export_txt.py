# -*- coding: utf-8 -*-
"""将小鼠4零样本结果按 data/4 原始声光 txt 的样子导出。
规格同 data/4：1000 行 (X) × 500 列 (RF)，tab 分隔，3 位小数，帧号 0~997 与原始一致。
数值换算：out * hi_hat * gain（物理包络幅度）；奇数帧翻回原始反扫方向。
"""
import os, json, time
import numpy as np
from scipy.ndimage import zoom

SRC = r"D:/tmp/work/Z17_m4_D10.npy"
ST = json.load(open(r"D:/tmp/work/Z17_m4_D10_stats.json", encoding="utf-8"))
HI = np.asarray(ST["hi_hat"], np.float32)
META = json.load(open(r"D:/tmp/work/4_pam_v2.npy.json", encoding="utf-8"))
GAIN = float(META["gain"])
Z0, Z1 = int(META["z_start"]), int(META["z_end"])   # 20, 340
NS = Z1 - Z0
OUT = r"D:/tmp/result/mouse4_processed_txt"
os.makedirs(OUT, exist_ok=True)

z = np.load(SRC, mmap_mode="r")
N, H, W = z.shape
t0 = time.time()
for k in range(N):
    a = np.asarray(z[k], np.float32) * (float(HI[k]) * GAIN)
    b = zoom(a, (NS / float(H), 1.0), order=1)
    b = np.maximum(b, 0.0)
    frame = np.zeros((1000, 500), np.float32)
    frame[:, Z0:Z1] = b.T
    if k % 2 == 1:
        frame = frame[::-1, :]
    np.savetxt(os.path.join(OUT, "%d.txt" % k), frame, fmt="%.3f", delimiter="\t")
    if (k + 1) % 100 == 0:
        print("%d/%d %.0fs" % (k + 1, N, time.time() - t0), flush=True)

with open(os.path.join(OUT, "README.txt"), "w", encoding="utf-8") as f:
    f.write(
        "小鼠4 声光处理结果（由小鼠1 数据训练出的快速重建网络零样本推理，未用小鼠4 任何标签）\n"
        "按原始 data/4 的 txt 格式导出\n"
        "文件：0.txt ~ 997.txt，共 998 帧，帧号与 data/4 一一对应\n"
        "尺寸：每帧 1000 行（X，10 um/line）× 500 列（深度采样，3 um/sample；第 20–339 列为有效深度窗）\n"
        "格式：tab 分隔，3 位小数，与 data/4 的 txt 相同\n"
        "方向：奇数帧已按原始扫描方向翻回，与同编号 data/4 原始帧左右一致，可直接叠看\n"
        "数值：去背景后的物理包络幅度（非负，量级约 0~0.12）；原始 txt 是带正负号的射频信号，这里是处理后的包络，不会出现负值\n"
        "空白：第 0–19 列与第 340–499 列无数值，置 0\n"
        "其他：README.txt 为说明文件，数据处理结果共 998 个 txt\n"
    )
print("DONE %d txt in %.0fs -> %s" % (N, time.time() - t0, OUT), flush=True)
