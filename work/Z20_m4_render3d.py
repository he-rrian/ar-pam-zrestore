# -*- coding: utf-8 -*-
"""对比：不额外处理的原始模型输出 vs 平滑+闭运算接续后，3D 显示中的血管连贯性。
原始体只做显示用 2x 降采样（Z19_m4_3d_raw.npy），无平滑、无闭运算、无去碎片。
"""
import time
import numpy as np
from scipy.ndimage import affine_transform, gaussian_filter
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

DX = 0.02; DY = 0.02; DZ = 0.003


def render(V, az, el, ez=3.5, ww=11.6, hh=10.4, step=0.04, wdepth=13.0, sd=0.04, zoom=None):
    NY, NZ, NX = V.shape
    az = np.deg2rad(az); el = np.deg2rad(el)
    d = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
    r = np.array([-np.sin(az), np.cos(az), 0.0])
    u = np.cross(d, r)
    if zoom is not None:
        cx, cy = (zoom[0] + zoom[1]) / 2, (zoom[2] + zoom[3]) / 2
    else:
        cx, cy = 5.0, 5.0
    cz = 0.78 * ez
    C = np.array([cx, cy, cz])
    Un = int(round(ww / step)); Vn = int(round(hh / step)); Wn = int(round(wdepth / sd))
    uc, vc, wc = (Un - 1) / 2, (Vn - 1) / 2, (Wn - 1) / 2
    rows = [
        np.array([-u[1] * step / DY, r[1] * step / DY, d[1] * sd / DY]),
        np.array([-u[2] * step / (DZ * ez), r[2] * step / (DZ * ez), d[2] * sd / (DZ * ez)]),
        np.array([-u[0] * step / DX, r[0] * step / DX, d[0] * sd / DX]),
    ]
    off = np.array([
        (C[1] + r[1] * (-uc) * step + u[1] * vc * step + d[1] * (-wc) * sd) / DY,
        (C[2] + r[2] * (-uc) * step + u[2] * vc * step + d[2] * (-wc) * sd) / (DZ * ez),
        (C[0] + r[0] * (-uc) * step + u[0] * vc * step + d[0] * (-wc) * sd) / DX,
    ])
    out = affine_transform(V, np.stack(rows, 0), offset=off, output_shape=(Vn, Un, Wn),
                           order=1, mode="constant", cval=0.0, prefilter=False)
    vmax = 2.6; tau = 0.30
    In = np.clip((out - 0.08) / (vmax - 0.08), 0, 1)
    alpha = 1.0 - np.exp(-tau * In ** 1.1)
    c0 = np.array([0.42, 0.05, 0.035]); c1 = np.array([1.00, 0.62, 0.22])
    Col = np.zeros((Vn, Un, 3), np.float32); T = np.ones((Vn, Un), np.float32)
    Dsum = np.zeros((Vn, Un), np.float32); Wsum = np.zeros((Vn, Un), np.float32)
    for iw in range(Wn - 1, -1, -1):
        a = alpha[:, :, iw]; em = T * a
        tt = iw / max(Wn - 1, 1)
        col = c0 + (c1 - c0) * (tt ** 1.15)
        Col += em[:, :, None] * col[None, None, :]
        Dsum += em * tt; Wsum += em; T *= (1.0 - a)
    depth = Dsum / np.maximum(Wsum, 1e-6)
    ds = gaussian_filter(depth, 0.8)
    gy, gx = np.gradient(ds)
    k = 26.0
    n = np.stack([-gx * k, gy * k, np.ones_like(gx)], -1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True) + 1e-9
    L = np.array([-0.45, 0.45, 0.77]); L /= np.linalg.norm(L)
    lam = np.clip((n * L).sum(-1), 0, 1)
    shade = 0.30 + 0.70 * lam
    vis = np.clip(Wsum / 0.45, 0, 1) ** 0.55
    rgb = Col * (shade * vis)[..., None] * 2.35
    glow = np.stack([gaussian_filter(rgb[..., c], 2.0) for c in range(3)], -1)
    rgb = np.clip(rgb + 0.28 * glow, 0, 1) ** (1 / 1.10)
    return rgb, ww


def clean_axes(ax):
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values(): sp.set_visible(False)


V_raw = np.asarray(np.load(r"D:/tmp/work/Z19_m4_3d_raw.npy"), np.float32)
V_cl = np.asarray(np.load(r"D:/tmp/work/Z19_m4_3d_clean.npy"), np.float32)

views = [
    ("斜视图（右前上方）", dict(az=-65, el=30, ww=11.6, hh=10.4, step=0.04, wdepth=13, sd=0.04)),
    ("俯视图（X-Y 平面，看连通）", dict(az=-90, el=90, ww=10.6, hh=10.6, step=0.04, wdepth=6, sd=0.04)),
]
rows = [("不额外处理（仅显示用 2× 降采样）", V_raw), ("平滑 σ=1.3 帧 + 闭运算 5 帧 + 去碎片", V_cl)]
fig, axs = plt.subplots(2, 2, figsize=(13.2, 12.0), facecolor="#05060a")
fig.subplots_adjust(left=0.01, right=0.99, top=0.895, bottom=0.012, wspace=0.02, hspace=0.10)
for i, (rttl, V) in enumerate(rows):
    for j, (vttl, kw) in enumerate(views):
        ax = axs[i, j]
        rgb, ww = render(V, **kw)
        ax.imshow(rgb, interpolation="bilinear"); clean_axes(ax); ax.set_facecolor("#05060a")
        ax.set_title("%s%s" % ("ab"[j] + "  " if i == 0 else "cd"[j] + "  ", vttl), color="#f2f2f2", fontsize=12, pad=6, loc="left")
        ax.text(0.03, 0.94, rttl, transform=ax.transAxes, color="#ffe2b0" if i == 0 else "#b9f0c9", fontsize=10.2,
                va="top", ha="left", bbox=dict(fc="#000000", ec="none", alpha=0.45, pad=3))
        frac = 2.0 / ww
        ax.plot([0.03, 0.03 + frac], [0.05, 0.05], color="white", lw=2.2, transform=ax.transAxes, solid_capstyle="butt")
        ax.text(0.03 + frac / 2, 0.07, "2 mm", color="white", fontsize=8.5, ha="center", va="bottom", transform=ax.transAxes)
fig.suptitle("小鼠4 全卷 3D：零样本网络输出，不额外处理 vs 轻接续后（998 帧）", color="#f5f5f5", fontsize=13.5, y=0.975)
fig.text(0.5, 0.947, "原始输出：相邻 Y 帧 Dice 0.825（最低 0.403），最大连通块占 92.2%；接续后：Dice 0.946（最低 0.796），最大块 96.3%",
         color="#bdbdbd", fontsize=9.5, ha="center")
fig.savefig(r"D:/tmp/result/7/Z20_mouse4_raw_vs_clean_3d.png", dpi=130, facecolor=fig.get_facecolor())
plt.close(fig)
print("saved Z20_mouse4_raw_vs_clean_3d.png", flush=True)
