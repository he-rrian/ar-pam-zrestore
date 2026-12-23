# -*- coding: utf-8 -*-
"""小鼠4 处理效果对比图（在 Z6 四列之后追加第 5 列：小鼠4 光片 yf/4）。
每行：原声光 / 处理前 RL256 / 教师 v24 / 重建网络（仅小鼠1训练）/ 光片 yf/4（按表面弧配准到同一 PAM 网格）
"""
import sys, json
sys.path.insert(0, r"D:/tmp/work")
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, map_coordinates
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from X5_e2e import get_p_hp
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]; plt.rcParams["axes.unicode_minus"] = False

H, W = 457, 1000
DX_P, DZ_P = 10.0, 3.0
DX_L, DZ_L = 6.284, 2.10


def red(img, hi, g=0.9):
    a = np.clip(np.asarray(img, np.float32) / max(hi, 1e-9), 0, 1) ** g
    return np.stack([a, a * 0.12, a * 0.04], -1)


def band_curve(a, frac=0.5, sigz=2.0, sigx=6.0, pkmin=0.0, edge=4):
    s = gaussian_filter(np.asarray(a, np.float32), (sigz, sigx))
    Hs, Ws = s.shape
    out = np.full(Ws, np.nan)
    for x in range(Ws):
        col = s[:, x]; mx = col.max()
        if mx <= pkmin:
            continue
        idx = np.where(col > frac * mx)[0]
        if idx.size == 0 or idx.min() <= edge or idx.max() >= Hs - edge:
            continue
        w = col[idx] - frac * mx
        out[x] = (w * idx).sum() / w.sum()
    return out


def warp_ls_m4(k, s):
    """读 yf/4 第 k 帧，按表面弧顶点与深度把光片配准到 PAM 457x1000 网格。"""
    F = np.array(Image.open(r"D:/tmp/data/yf/4/4_%04d.tif" % k).convert("L"), np.float32)
    cl = band_curve(F, pkmin=12)
    cl[:300] = np.nan          # 去掉左下角比例尺
    cl[cl > 1200] = np.nan     # 排除下方零星亮点
    xs = np.where(np.isfinite(cl))[0]
    xpk_l = xs[np.argmin(cl[xs])]
    xpk_p = int(np.argmin(s))
    xl = xs * DX_L
    zl = cl[xs] * DZ_L
    sh = xpk_p * DX_P - xpk_l * DX_L            # 横向平移：顶点对顶点
    zp = np.asarray(s, np.float32) * DZ_P
    xc = xl + sh
    m = (xc >= 0) & (xc <= (W - 1) * DX_P)
    xq = xc[m] / DX_P
    i0 = np.clip(np.floor(xq).astype(int), 0, W - 2); t = xq - i0
    zpq = zp[i0] * (1 - t) + zp[i0 + 1] * t
    dz = float(np.median(zpq - zl[m]))          # 深度平移
    rr = (np.arange(H) * DZ_P - dz) / DZ_L
    cc = (np.arange(W) * DX_P - sh) / DX_L
    C, R = np.meshgrid(cc, rr)
    Lw = map_coordinates(F, [R, C], order=1, mode="constant", cval=0.0)
    C2, R2 = np.meshgrid((xl + sh) / DX_P * 1.0, (zl + dz) / DZ_P)
    return Lw, (sh / 1000.0, dz, float(np.sqrt(np.mean(((zpq - dz - zl[m])) ** 2))))


q = np.load(r"D:/tmp/work/q4_mouse4_eval.npz")
P_pred = np.load(r"D:/tmp/work/Z2_mouse4_pred.npz")
Z4 = np.load(r"D:/tmp/work/4_pam_v2.npy", mmap_mode="r")
rows = {r["k"]: r for r in json.load(open(r"D:/tmp/work/Z2_mouse4_zero_metrics.json"))}

def panel(k):
    hi = float(q["k%d_hi" % k])
    L256 = np.asarray(q["k%d_L256" % k], np.float32)
    fin = np.asarray(q["k%d_fin" % k], np.float32)
    s = np.asarray(q["k%d_s" % k], np.float32)
    tgt = np.where(fin > 0, np.clip(L256, 0, hi * 4), 0)
    P_raw, _ = get_p_hp(k, Z4)
    yD = np.asarray(P_pred["D_k%d" % k], np.float32)
    Lw, geo = warp_ls_m4(k, s)
    ls_hi = float(max(np.percentile(Lw, 99.5), 1e-6))
    return dict(raw=(red(P_raw, 1.0), "原声光"), before=(red(L256, hi), "处理前 RL256"),
                teach=(red(tgt, hi), "规则方法结果（小鼠4参考）"), pred=(red(yD * hi, hi), "重建网络（仅小鼠1训练）"),
                ls=(red(Lw, ls_hi), "光片 yf/4（小鼠4，同网格）")), hi, geo

sel = [450, 850]
n = len(sel)
fig = plt.figure(figsize=(15.5, 3.4 * n + 0.8))
gs = fig.add_gridspec(n, 4, top=0.905, bottom=0.015, left=0.01, right=0.99, hspace=0.13, wspace=0.035)
for i, k in enumerate(sel):
    d, hi, geo = panel(k)
    m = rows[k]["D"]
    for j, key in enumerate(("raw", "teach", "pred", "ls")):
        if key == "before": continue
        rgb, ttl = d[key]
        ax = fig.add_subplot(gs[i, j])
        ax.imshow(rgb, aspect="auto", interpolation="nearest")
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values(): sp.set_visible(False)
        if i == 0: ax.set_title(ttl, fontsize=14, pad=6)
        if j == 0:
            ax.text(0.01, 0.04, "k=%d  Y=%.2f mm" % (k, k * 0.01), transform=ax.transAxes,
                    color="#e8e8e8", fontsize=11, va="bottom")
        if j == 2:
            ax.text(0.99, 0.04, "IoU %.2f  能量 %.0f%%" % (m["iou"], m["e"]), transform=ax.transAxes,
                    color="#e8e8e8", fontsize=11, va="bottom", ha="right")
        if j == 3:
            ax.text(0.01, 0.93, "k=%d" % k, transform=ax.transAxes, color="#ffd27a", fontsize=11, va="top")
fig.suptitle("小鼠4 零样本结果与小鼠4 光片 yf/4（同网格）对照：仅用小鼠1 数据训练的网络，未用小鼠4 任何标签", fontsize=15, y=0.975)
fig.savefig(r"D:/tmp/result/7/Z23_report_mouse4_ls.png", dpi=150, bbox_inches="tight"); plt.close(fig)
print("saved Z23_report_mouse4_ls.png")
for k in sel:
    d, hi, geo = panel(k)
    print("k", k, "sh %.2fmm dz %.0fum rms %.1fum" % geo)
