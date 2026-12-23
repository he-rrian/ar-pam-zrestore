# -*- coding: utf-8 -*-
"""小鼠1（10 帧分层伪标签 D 模型）全量 1000 帧重建体的 3D 显示。
输入：Z11_m1_3d_clean.npy（已沿 Y 平滑 σ=1.3 帧 + 沿 Y 闭运算 5 帧 + 去小连通块）
方法：任意视角正交投影的最大强度投影（MIP）+ 深度图伪法线光照 + 深度/强度暖色着色。
"""
import time
import numpy as np
from scipy.ndimage import affine_transform, gaussian_filter
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1.anchored_artists import AnchoredSizeBar
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

V = np.load(r"D:/tmp/work/Z11_m1_3d_clean.npy")   # (Y=500, Z=457, X=500) float16
V = np.asarray(V, np.float32)
NY, NZ, NX = V.shape
DX = 0.02; DY = 0.02; DZ = 0.003           # mm / voxel (X,Y 降采样 2x 后)
print("V", V.shape, flush=True)


def render(az, el, ez=3.5, ww=12.0, hh=12.0, step=0.04, wdepth=13.0, sd=0.04,
           zoom=None, p998=None):
    """az, el 度；ww,hh 视野 mm；step 横向采样 mm；sd 深度采样 mm；zoom=(x0,x1,y0,y1) mm 可选。"""
    az = np.deg2rad(az); el = np.deg2rad(el)
    d = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
    r = np.array([-np.sin(az), np.cos(az), 0.0])
    u = np.cross(d, r)
    if zoom is not None:
        cx, cy = (zoom[0] + zoom[1]) / 2, (zoom[2] + zoom[3]) / 2
    else:
        cx, cy = 5.0, 5.0
    cz = 0.78 * ez                              # 深度中心（mm，夸张后）
    C = np.array([cx, cy, cz])
    Un = int(round(ww / step)); Vn = int(round(hh / step))
    Wn = int(round(wdepth / sd))
    uc, vc, wc = (Un - 1) / 2, (Vn - 1) / 2, (Wn - 1) / 2

    # p = C + r*(iu-uc)*step + u*(vc-iv)*step + d*(iw-wc)*sd
    # 输入轴顺序 (Y, Z, X) -> 物理 (Y mm, Z mm/ez, X mm)
    def row(comp, vec, scale, cval):
        # comp = 0:x 1:y 2:z_world(mm)
        return np.array([cval * vec[0] * (-u[comp] * step / scale),
                         cval * vec[1] * (r[comp] * step / scale),
                         cval * vec[2] * (d[comp] * sd / scale)])
    # 注意：输入索引 = 物理坐标 / scale；物理坐标 = C + ...
    off_p = C.copy()
    rows = []
    # row 0: Y index = (C_y + r_y*(iu-uc)*step + u_y*(vc-iv)*step + d_y*(iw-wc)*sd) / DY
    rows.append(np.array([-u[1] * step / DY, r[1] * step / DY, d[1] * sd / DY]))
    # row 1: Z index = (p_z) / (DZ*ez)
    rows.append(np.array([-u[2] * step / (DZ * ez), r[2] * step / (DZ * ez), d[2] * sd / (DZ * ez)]))
    # row 2: X index
    rows.append(np.array([-u[0] * step / DX, r[0] * step / DX, d[0] * sd / DX]))
    M = np.stack(rows, 0)
    off = np.array([
        (C[1] + r[1] * (-uc) * step + u[1] * vc * step + d[1] * (-wc) * sd) / DY,
        (C[2] + r[2] * (-uc) * step + u[2] * vc * step + d[2] * (-wc) * sd) / (DZ * ez),
        (C[0] + r[0] * (-uc) * step + u[0] * vc * step + d[0] * (-wc) * sd) / DX,
    ])
    t0 = time.time()
    out = affine_transform(V, M, offset=off, output_shape=(Vn, Un, Wn),
                           order=1, mode="constant", cval=0.0, prefilter=False)
    print("  transform %s in %.1fs" % (out.shape, time.time() - t0), flush=True)

    # ---- 发射-吸收体渲染（近->远 累加，避免 MIP 在厚层里饱和成一片黄） ----
    vmax = 2.6
    tau = 0.30
    In = np.clip((out - 0.08) / (vmax - 0.08), 0, 1)
    alpha = 1.0 - np.exp(-tau * In ** 1.1)
    c0 = np.array([0.42, 0.05, 0.035])      # 远：暗红
    c1 = np.array([1.00, 0.62, 0.22])       # 近：橙金
    C = np.zeros((Vn, Un, 3), np.float32)
    T = np.ones((Vn, Un), np.float32)
    Dsum = np.zeros((Vn, Un), np.float32)
    Wsum = np.zeros((Vn, Un), np.float32)
    for iw in range(Wn - 1, -1, -1):        # iw 越大越靠近观察者
        a = alpha[:, :, iw]
        em = T * a
        tt = iw / max(Wn - 1, 1)
        col = c0 + (c1 - c0) * (tt ** 1.15)
        C += em[:, :, None] * col[None, None, :]
        Dsum += em * tt
        Wsum += em
        T *= (1.0 - a)
    print("  volume render %.1fs" % (time.time() - t0), flush=True)

    depth = Dsum / np.maximum(Wsum, 1e-6)     # 0 far -> 1 near（加权命中深度）
    ds = gaussian_filter(depth, 0.8)
    gy, gx = np.gradient(ds)
    k = 26.0
    n = np.stack([-gx * k, gy * k, np.ones_like(gx)], -1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True) + 1e-9
    L = np.array([-0.45, 0.45, 0.77]); L /= np.linalg.norm(L)
    lam = np.clip((n * L).sum(-1), 0, 1)
    shade = 0.30 + 0.70 * lam
    vis = np.clip(Wsum / 0.45, 0, 1) ** 0.55    # 射线总覆盖度，压低极暗区
    rgb = C * (shade * vis)[..., None] * 2.35
    glow = np.stack([gaussian_filter(rgb[..., c], 2.0) for c in range(3)], -1)
    rgb = np.clip(rgb + 0.28 * glow, 0, 1)
    rgb = rgb ** (1 / 1.10)
    return rgb, ww, hh


def clean_axes(ax):
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values(): sp.set_visible(False)


views = [
    dict(name="a", az=-65, el=30, ez=3.5, ww=11.6, hh=10.4, step=0.04, wdepth=13, sd=0.04, zoom=None,
         ttl="a  斜视图（从右前上方）"),
    dict(name="b", az=-115, el=26, ez=3.5, ww=11.6, hh=10.4, step=0.04, wdepth=13, sd=0.04, zoom=None,
         ttl="b  斜视图（从左前上方）"),
    dict(name="c", az=-90, el=90, ez=3.5, ww=10.6, hh=10.6, step=0.04, wdepth=6, sd=0.04, zoom=None,
         ttl="c  俯视图（X-Y 平面，检查血管连通）"),
    dict(name="d", az=-62, el=34, ez=3.5, ww=5.2, hh=4.6, step=0.025, wdepth=6, sd=0.025, zoom=(1.6, 6.8, 1.4, 6.0),
         ttl="d  局部放大（中央皮层区）"),
]
fig, axs = plt.subplots(2, 2, figsize=(13.2, 12.4), facecolor="#05060a")
fig.subplots_adjust(left=0.01, right=0.99, top=0.905, bottom=0.012, wspace=0.02, hspace=0.08)
for ax, v in zip(axs.ravel(), views):
    rgb, ww, hh = render(v["az"], v["el"], ez=v["ez"], ww=v["ww"], hh=v["hh"], step=v["step"],
                         wdepth=v["wdepth"], sd=v["sd"], zoom=v.get("zoom"))
    ax.imshow(rgb, interpolation="bilinear")
    clean_axes(ax)
    ax.set_facecolor("#05060a")
    ax.set_title(v["ttl"], color="#f2f2f2", fontsize=12.5, pad=6, loc="left")
    # 2 mm 标尺
    frac = 2.0 / ww
    ax.plot([0.03, 0.03 + frac], [0.05, 0.05], color="white", lw=2.2, transform=ax.transAxes, solid_capstyle="butt")
    ax.text(0.03 + frac / 2, 0.07, "2 mm", color="white", fontsize=8.5, ha="center", va="bottom", transform=ax.transAxes)
fig.suptitle("小鼠1 全卷 3D 重建（10 帧伪标签训练的网络，1000 帧；沿 Y 平滑 σ=1.3 帧 + 闭运算接续；深度 ×3.5）",
             color="#f5f5f5", fontsize=13.5, y=0.978)
fig.text(0.5, 0.951, "亮橙金 = 靠近观察者/强信号，暗红 = 远离；标尺 2 mm 为横向真实尺度",
         color="#bdbdbd", fontsize=9.5, ha="center")
fig.savefig(r"D:/tmp/result/7/Z12_mouse1_3d.png", dpi=130, facecolor=fig.get_facecolor())
plt.close(fig)
print("saved Z12_mouse1_3d.png", flush=True)
