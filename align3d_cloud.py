"""3D 点云对齐：光片 vs 声光，旋转/缩放/平移后用同一变换切面。

用法:  python align3d_cloud.py --mouse 4
操作:  滑块调 光片的 3 个旋转 + 3 个平移 + 缩放；鼠标拖动可环绕观察；按 Print params 输出。
"""
import argparse
import os

import numpy as np
import matplotlib
matplotlib.use(__import__("os").environ.get("ALIGN_BACKEND", "TkAgg"))
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa
from matplotlib.widgets import Slider, Button

import config as C
import pam_io

P = argparse.ArgumentParser()
P.add_argument("--mouse", default="4")
P.add_argument("--maxpts", type=int, default=25000)
A = P.parse_args()

# ---- 光片（降采样） ----
ls = np.load(os.path.join(C.WORK_DIR, f"{A.mouse}_ls_grid.npy"), mmap_mode="r")
SZ, SY, SX = 5, 20, 4                       # 步长：Z 5 层、Y 20 行、X 4 列
sub = np.asarray(ls[::SZ, ::SY, ::SX], dtype=np.float32)
print("LS sub", sub.shape)
zz, yy, xx = np.meshgrid(np.arange(sub.shape[0]) * C.LS_PITCH_UM * SZ,
                         np.arange(sub.shape[1]) * C.LS_PITCH_UM * SY,
                         np.arange(sub.shape[2]) * C.LS_X_BIN_UM * SX, indexing="ij")
thr = np.percentile(sub, 98)
m = sub > thr
idx = np.flatnonzero(m)
if len(idx) > A.maxpts:
    idx = np.random.default_rng(0).choice(idx, A.maxpts, replace=False)
LS_P = np.stack([xx.ravel()[idx], yy.ravel()[idx], zz.ravel()[idx]], axis=1)

# ---- 声光（大幅降采样） ----
pam, _ = pam_io.load_cache(os.path.join(C.WORK_DIR, f"{A.mouse}_pam_v2.npy"))
N, NZ, NX = pam.shape
TZ, TY, TX = 5, 12, 4
psub = np.asarray(pam[::TY, ::TZ, ::TX], dtype=np.float32)
print("PAM sub", psub.shape)
pz, py, px = np.meshgrid(np.arange(psub.shape[1]) * C.LS_PITCH_UM * TZ,
                         np.arange(psub.shape[0]) * C.PAM_FRAME_PITCH_UM * TY,
                         np.arange(psub.shape[2]) * C.LS_X_BIN_UM * TX, indexing="ij")
thr2 = np.percentile(psub, 98)
m2 = psub > thr2
i2 = np.flatnonzero(m2)
if len(i2) > A.maxpts:
    i2 = np.random.default_rng(1).choice(i2, A.maxpts, replace=False)
PAM_P = np.stack([px.ravel()[i2], py.ravel()[i2], pz.ravel()[i2]], axis=1)
print("points", LS_P.shape, PAM_P.shape)

st = dict(rot_x=0.0, rot_y=0.0, rot_z=0.0, sx=1.0, tx=0.0, ty=0.0, tz=0.0)


def transform(p, s):
    rx, ry, rz = np.deg2rad([s["rot_x"], s["rot_y"], s["rot_z"]])
    Rx = np.array([[1, 0, 0], [0, np.cos(rx), -np.sin(rx)], [0, np.sin(rx), np.cos(rx)]])
    Ry = np.array([[np.cos(ry), 0, np.sin(ry)], [0, 1, 0], [-np.sin(ry), 0, np.cos(ry)]])
    Rz = np.array([[np.cos(rz), -np.sin(rz), 0], [np.sin(rz), np.cos(rz), 0], [0, 0, 1]])
    q = p * s["sx"]
    q = q @ (Rz @ Ry @ Rx).T
    return q + np.array([s["tx"], s["ty"], s["tz"]])


fig = plt.figure(figsize=(11, 9))
ax = fig.add_axes([0.02, 0.24, 0.96, 0.74], projection="3d")
sc_p = ax.scatter(PAM_P[:, 0], PAM_P[:, 1], PAM_P[:, 2], s=1, c="red", alpha=0.25, label="PAM")
q0 = transform(LS_P, st)
sc_l = ax.scatter(q0[:, 0], q0[:, 1], q0[:, 2], s=1, c="lime", alpha=0.4, label="LS")
ax.set_xlabel("X (um)"); ax.set_ylabel("Y (um)"); ax.set_zlabel("Z (um)")
ax.legend(markerscale=8)
allp = np.vstack([PAM_P, LS_P])
c = (allp.max(axis=0) + allp.min(axis=0)) / 2
r = (allp.max(axis=0) - allp.min(axis=0)).max() / 2
span = allp.max(axis=0) - allp.min(axis=0)
ax.set_box_aspect((span[0], span[1], span[2]))
ax.set_xlim(allp[:, 0].min(), allp[:, 0].max())
ax.set_ylim(allp[:, 1].min(), allp[:, 1].max())
ax.set_zlim(allp[:, 2].min(), allp[:, 2].max())
ax.view_init(elev=22, azim=-60)

defs = [("rot_x", -40, 40, 0, 0.5), ("rot_y", -40, 40, 0, 0.5), ("rot_z", -40, 40, 0, 0.5),
        ("sx", 0.7, 1.4, 1.0, 0.01), ("tx", -3000, 3000, 0, 50),
        ("ty", -3000, 3000, 0, 50), ("tz", -1000, 1000, 0, 20)]
sliders = {}
for i, (k, lo, hi, v0, stp) in enumerate(defs):
    a = fig.add_axes([0.03 + 0.135 * (i % 4), 0.16 - 0.045 * (i // 4), 0.12, 0.016])
    sliders[k] = Slider(a, k, lo, hi, valinit=v0, valstep=stp)
    a.set_title(k, fontsize=7)


def redraw(_=None):
    for k in st:
        st[k] = float(sliders[k].val)
    q = transform(LS_P, st)
    sc_l._offsets3d = (q[:, 0], q[:, 1], q[:, 2])
    fig.canvas.draw_idle()


for s in sliders.values():
    s.on_changed(redraw)

Button(fig.add_axes([0.03, 0.02, 0.13, 0.03]), "Print params").on_clicked(
    lambda _: print("\n=== 3D params ===\n" + "\n".join(f"  {k} = {v}" for k, v in st.items()) + "\n"))
redraw()
if __import__('os').environ.get('ALIGN_BACKEND', 'TkAgg') != 'Agg':
    plt.show()
else:
    fig.savefig(r'D:\tmp\work\cloud_test.png', dpi=90); print('rendered')
