# -*- coding: utf-8 -*-
"""生成给做光同事说明用的单帧对照图（清晰大字号）"""
import sys, json
sys.path.insert(0, r"D:/tmp/work")
import numpy as np, torch
from scipy.ndimage import gaussian_filter
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from X3_train_unet import load_all, H, W
from X5_e2e import Net, infer_full
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]; plt.rcParams["axes.unicode_minus"] = False

def red(img, g=0.9):
    a = np.clip(np.asarray(img, np.float32), 0, 1) ** g
    return np.stack([a, a * 0.12, a * 0.04], -1)

ZG, mask, L16, S, HI = load_all()
q24 = np.load(r"D:/tmp/work/q24_cache.npz")
m10 = Net(3, base=32).cuda(); m10.load_state_dict(torch.load(r"D:/tmp/work/Z3_D_strat10.pth")); m10.eval()
m800 = Net(3, base=32).cuda(); m800.load_state_dict(torch.load(r"D:/tmp/work/X5_e2e_D.pth")); m800.eval()

rows = [(350, (240, 600, 50, 250), "k=350（Y=3.50 mm，中段）"),
        (750, (330, 620, 70, 270), "k=750（Y=7.50 mm，后段）")]
names = ["原声光（原始单帧）", "规则方法结果（参考）", "重建网络：10 帧标签", "重建网络：800 帧标签"]
fig, axs = plt.subplots(len(rows), len(names), figsize=(16.6, 8.6), facecolor="white")
for i, (k, (x0, x1, y0, y1), lab) in enumerate(rows):
    z = np.asarray(ZG[k], np.float32)
    P = gaussian_filter(z, (0.7, 0.8)); P = P / max(np.percentile(P, 99.5), 1e-6)
    t = np.asarray(q24["k%dk_out24f" % k] if False else q24["k%d_out24f" % k], np.float32) / float(q24["k%d_hi24" % k])
    with torch.no_grad():
        y10 = np.clip(infer_full(m10, k, "D", ZG, L16, S), 0, None)
        y800 = np.clip(infer_full(m800, k, "D", ZG, L16, S), 0, None)
    imgs = [P, t, y10, y800]
    for j, (nm, img) in enumerate(zip(names, imgs)):
        ax = axs[i, j]
        ax.imshow(red(img[y0:y1, x0:x1]), interpolation="nearest", extent=[x0, x1, y1, y0], aspect="auto")
        ax.plot(np.arange(x0, x1) + 0.5, np.asarray(S[k], np.float32)[x0:x1], color="#4aa3ff", lw=0.9)
        if i == 0:
            ax.set_title(nm, fontsize=14.5, pad=10)
        if j == 0:
            ax.set_ylabel(lab, fontsize=12.5)
        if j >= 2:
            r = json.load(open(r"D:/tmp/work/Z3_res_strat%d.json" % (10 if j == 2 else 800)))
            v = r["per"][str(k)]
            ax.text(0.985, 0.04, "IoU %.2f  能量 %.0f%%" % (v["iou"], v["e"]), transform=ax.transAxes,
                    ha="right", va="bottom", color="#ffe0a3", fontsize=10.5)
        ax.tick_params(labelsize=8); ax.grid(alpha=0.12, lw=0.4)
fig.suptitle("10 帧分层伪标签训练出的模型，与 800 帧全量标签训练几乎看不出差别", fontsize=15.5, y=0.985)
fig.text(0.5, 0.006, "每格为同一帧同一区域放大；蓝线为表面位置；IoU / 能量为与规则方法结果的一致性（IoU 越高越重合，能量 100% 表示总量相符）",
         ha="center", fontsize=10, color="#444")
fig.tight_layout(rect=[0, 0.025, 1, 0.965])
fig.savefig(r"D:/tmp/result/7/Z22_report_example.png", dpi=150, facecolor="white")
print("saved Z22_report_example.png")
