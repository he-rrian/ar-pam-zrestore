"""3D 表面渲染对齐：光片实体面 vs 声光实体面（旋转/平移后比较）。

用法:  python align3d_surface.py --mouse 4
操作:  滑块调光片的 3 个旋转 + 缩放 + 3 个平移；鼠标拖动环绕；Print params 输出。
"""
import argparse
import os

import numpy as np
import matplotlib
matplotlib.use(os.environ.get("ALIGN_BACKEND", "TkAgg"))
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, Button
from scipy.ndimage import gaussian_filter

from skimage import measure

import config as C
import pam_io

P = argparse.ArgumentParser()
P.add_argument("--mouse", default="4")
A = P.parse_args()

# ---------------- 光片表面 ----------------
ls = np.load(os.path.join(C.WORK_DIR, f"{A.mouse}_ls_grid.npy"), mmap_mode="r")
SZ, SY, SX = 6, 24, 6
vol = np.asarray(ls[::SZ, ::SY, ::SX], dtype=np.float32)
mask = (vol > np.percentile(vol, 55)).astype(np.float32)
vol = gaussian_filter(mask, (2.0, 2.0, 2.0))
lvl = 0.5
print("LS vol", vol.shape, "level", round(float(lvl), 4))
v_ls, f_ls, _, _ = measure.marching_cubes(vol, level=lvl, spacing=(C.LS_PITCH_UM * SZ,
                                                                 C.LS_PITCH_UM * SY,
                                                                 C.LS_X_BIN_UM * SX))
print("LS mesh", v_ls.shape, f_ls.shape)

# ---------------- 声光表面 ----------------
pam, _ = pam_io.load_cache(os.path.join(C.WORK_DIR, f"{A.mouse}_pam_v2.npy"))
N, NZ, NX = pam.shape
TZ, TY, TX = 5, 18, 6
pvol = np.asarray(pam[::TY, ::TZ, ::TX], dtype=np.float32)
pmask = (pvol > np.percentile(pvol, 75)).astype(np.float32)
pvol = gaussian_filter(pmask, (2.0, 1.5, 2.0))
plvl = 0.5
print("PAM vol", pvol.shape, "level", round(float(plvl), 4))
v_p, f_p, _, _ = measure.marching_cubes(pvol, level=plvl, spacing=(C.PAM_FRAME_PITCH_UM * TY,
                                                                  C.LS_PITCH_UM * TZ,
                                                                  C.LS_X_BIN_UM * TX))
print("PAM mesh", v_p.shape, f_p.shape)

st = dict(rot_x=0.0, rot_y=0.0, rot_z=0.0, sx=1.0, tx=0.0, ty=0.0, tz=0.0)


def tf(p, s):
    rx, ry, rz = np.deg2rad([s["rot_x"], s["rot_y"], s["rot_z"]])
    Rx = np.array([[1, 0, 0], [0, np.cos(rx), -np.sin(rx)], [0, np.sin(rx), np.cos(rx)]])
    Ry = np.array([[np.cos(ry), 0, np.sin(ry)], [0, 1, 0], [-np.sin(ry), 0, np.cos(ry)]])
    Rz = np.array([[np.cos(rz), -np.sin(rz), 0], [np.sin(rz), np.cos(rz), 0], [0, 0, 1]])
    return (p * s["sx"]) @ (Rz @ Ry @ Rx).T + np.array([s["tx"], s["ty"], s["tz"]])


fig = plt.figure(figsize=(11, 9))
ax = fig.add_axes([0.02, 0.22, 0.96, 0.76], projection="3d")
# 声光：半透明灰红
ax.plot_trisurf(v_p[:, 2], v_p[:, 0], v_p[:, 1], triangles=f_p,
                color="red", alpha=0.25, linewidth=0, shade=True)
q = tf(v_ls, st)
surf = ax.plot_trisurf(q[:, 2], q[:, 1], q[:, 0], triangles=f_ls,
                       color="lime", alpha=0.55, linewidth=0, shade=True)
ax.set_xlabel("X (um)"); ax.set_ylabel("Y (um)"); ax.set_zlabel("Z (um)")
allv = np.vstack([v_p, v_ls])
span = allv.max(axis=0) - allv.min(axis=0)
ax.set_box_aspect((span[0], span[1], span[2]))
ax.view_init(elev=25, azim=-60)

defs = [("rot_x", -40, 40, 0, 0.5), ("rot_y", -40, 40, 0, 0.5), ("rot_z", -40, 40, 0, 0.5),
        ("sx", 0.7, 1.4, 1.0, 0.01), ("tx", -4000, 4000, 0, 50),
        ("ty", -4000, 4000, 0, 50), ("tz", -1500, 1500, 0, 20)]
sl = {}
for i, (k, lo, hi, v0, stp) in enumerate(defs):
    a = fig.add_axes([0.03 + 0.135 * (i % 4), 0.15 - 0.045 * (i // 4), 0.12, 0.016])
    sl[k] = Slider(a, k, lo, hi, valinit=v0, valstep=stp)
    a.set_title(k, fontsize=7)


def redraw(_=None):
    global surf
    for k in st:
        st[k] = float(sl[k].val)
    q = tf(v_ls, st)
    surf.remove()
    surf = ax.plot_trisurf(q[:, 2], q[:, 1], q[:, 0], triangles=f_ls,
                           color="lime", alpha=0.55, linewidth=0, shade=True)
    fig.canvas.draw_idle()


for s in sl.values():
    s.on_changed(redraw)

Button(fig.add_axes([0.03, 0.02, 0.13, 0.03]), "Print params").on_clicked(
    lambda _: print("\n=== surface params ===\n" + "\n".join(f"  {k} = {v}" for k, v in st.items()) + "\n"))
redraw()
if os.environ.get("ALIGN_BACKEND", "TkAgg") != "Agg":
    plt.show()
else:
    fig.savefig(r"D:\tmp\work\surface_test.png", dpi=90)
    print("rendered")
