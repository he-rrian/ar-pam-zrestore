# -*- coding: utf-8 -*-
"""把小鼠1 的 10 帧模型结果按 data/1 原始声光 txt 的样子导出，供做光同事直接对照查看。

规格与 data/1 一致：
  * 每帧 1000 行 (X A-line) x 500 列 (RF 深度采样)，tab 分隔，3 位小数；
  * 文件名 0.txt ~ 999.txt，帧号与原始一致；
  * 奇数帧为反扫，这里按 pam_io 的规则翻回原始 data/1 方向（逐帧左右一致）；
  * 数值换算回原始包络物理尺度：out * hi[k] * gain（gain 来自 1_pam_v2.npy.json），
    即“去背景后的声光包络幅度”，非负；深度列 20:340 对应原声光窗口，其余列为 0。
"""
import os, json, time
import numpy as np
from scipy.ndimage import zoom

SRC = r"D:/tmp/work/Z9_m1_D10.npy"
HI = np.load(r"D:/tmp/work/X_hi.npy")
META = json.load(open(r"D:/tmp/work/1_pam_v2.npy.json", encoding="utf-8"))
GAIN = float(META["gain"])
Z0, Z1 = int(META["z_start"]), int(META["z_end"])   # 20, 340
NS = Z1 - Z0                                        # 320 个 RF 采样
OUT = r"D:/tmp/result/mouse1_processed_txt"
os.makedirs(OUT, exist_ok=True)

z = np.load(SRC, mmap_mode="r")
N, H, W = z.shape
assert H == 457 and W == 1000
t0 = time.time()
for k in range(N):
    a = np.asarray(z[k], np.float32) * (float(HI[k]) * GAIN)   # (457,1000) 物理包络幅度
    b = zoom(a, (NS / float(H), 1.0), order=1)                 # (320,1000)
    b = np.maximum(b, 0.0)
    frame = np.zeros((1000, 500), np.float32)
    frame[:, Z0:Z1] = b.T
    if k % 2 == 1:                                             # 奇数帧与原始 data/1 同向
        frame = frame[::-1, :]
    np.savetxt(os.path.join(OUT, "%d.txt" % k), frame, fmt="%.3f", delimiter="\t")
    if (k + 1) % 100 == 0:
        print("%d/%d  %.0fs" % (k + 1, N, time.time() - t0), flush=True)

with open(os.path.join(OUT, "README.txt"), "w", encoding="utf-8") as f:
    f.write(
        "小鼠1 声光处理结果（由 10 帧规则分层结果作标准答案训练出的快速重建网络，处理全部 1000 帧）\n"
        "按原始 data/1 的 txt 格式导出\n"
        "文件：0.txt ~ 999.txt，共 1000 帧，帧号与 data/1 一一对应\n"
        "尺寸：每帧 1000 行（X，10 um/line）× 500 列（深度采样，3 um/sample；第 20–339 列为有效深度窗）\n"
        "格式：tab 分隔，3 位小数，与 data/1 的 txt 相同\n"
        "方向：奇数帧已按原始扫描方向翻回，与同编号 data/1 原始帧左右一致，可直接叠看\n"
        "数值：去背景后的物理包络幅度（非负，量级约 0~0.16）；原始 txt 是带正负号的射频信号，这里是处理后的包络，不会出现负值\n"
        "空白：第 0–19 列与第 340–499 列无数值，置 0\n"
        "其他：README.txt 为说明文件，数据处理结果共 1000 个 txt\n"
    )
print("DONE %d txt in %.0fs -> %s" % (N, time.time() - t0, OUT), flush=True)
