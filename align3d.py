"""交互式 3D 对齐：光片切面 vs 声光 XZ。

用法:  python align3d.py --mouse 4
界面:  左=声光(固定)  右=光片切面(随滑块)  下=叠加(绿光片/红声光)
调好后按 "Print params"，参数会打印到控制台。
"""
import argparse
import os

import numpy as np
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, Button
from scipy.ndimage import map_coordinates

import config as C
import pam_io

P = argparse.ArgumentParser()
P.add_argument("--mouse", default="4")
A = P.parse_args()

# ---- 光片：降采样成 float32 轻量体积 ----
ls_raw = np.load(os.path.join(C.WORK_DIR, f"{A.mouse}_ls_grid.npy"), mmap_mode="r")
STEP_Y, STEP_X = 2, 2                                   # 抽稀（Y、X 各 2 倍）
VOL = np.asarray(ls_raw[::1, ::STEP_Y, ::STEP_X], dtype=np.float32)
ZS, YSd, XSd = VOL.shape
PZ, PY, PX = C.LS_PITCH_UM, C.LS_PITCH_UM * STEP_Y, C.LS_X_BIN_UM * STEP_X
print(f"LS 轻量体积 {VOL.shape}, 像素 {PZ}x{PY}x{PX} um")

pam, _ = pam_io.load_cache(os.path.join(C.WORK_DIR, f"{A.mouse}_pam_v2.npy"))
N, NZ, NX = pam.shape
print(f"PAM {pam.shape}")

state = dict(frame=N // 2, y0=900.0, step=5.0, tilt_x=0.0, tilt_z=0.0,
             sx=1.0, shiftx=0.0, shiftz=0.0)


def ls_plane(p, frame):
    ax = np.deg2rad(p["tilt_x"]); az = np.deg2rad(p["tilt_z"])
    n = np.array([np.sin(az) * np.cos(ax), np.cos(az) * np.cos(ax), -np.sin(ax)])
    n /= np.linalg.norm(n)
    u = np.cross(n, np.array([0.0, 0.0, 1.0])); u /= (np.linalg.norm(u) + 1e-9)   # 面内横向
    v = np.cross(u, n); v /= (np.linalg.norm(v) + 1e-9)                            # 面内纵向

    y_phys = (p["y0"] + frame * p["step"]) * C.LS_PITCH_UM          # um
    uu = (np.arange(NX) - NX / 2) * C.LS_X_BIN_UM * p["sx"] + p["shiftx"]     # um
    vv = (np.arange(NZ) - NZ / 2) * C.LS_PITCH_UM + p["shiftz"] * C.LS_PITCH_UM
    # 平面中心：X、Z 居中
    cx, cy, cz = (XSd * PX) / 2, y_phys, (ZS * PZ) / 2
    X = cx + u[0] * uu[None, :] + v[0] * vv[:, None]
    Y = cy + u[1] * uu[None, :] + v[1] * vv[:, None]
    Z = cz + u[2] * uu[None, :] + v[2] * vv[:, None]
    coords = (Z / PZ, Y / PY, X / PX)
    return map_coordinates(VOL, coords, order=1, mode="constant", cval=0.0).astype(np.float32)


fig = plt.figure(figsize=(14, 7.6))
ax1 = fig.add_axes([0.04, 0.50, 0.42, 0.46])
ax2 = fig.add_axes([0.53, 0.50, 0.42, 0.46])
ax3 = fig.add_axes([0.04, 0.03, 0.91, 0.30])
pm0 = np.asarray(pam[state["frame"]], np.float32)
im1 = ax1.imshow(pm0, cmap="magma", aspect="auto"); ax1.set_title("PAM XZ")
im2 = ax2.imshow(ls_plane(state, state["frame"]), cmap="magma", aspect="auto"); ax2.set_title("LS plane")
rgb = np.zeros((NZ, NX, 3), np.float32)
im3 = ax3.imshow(rgb, aspect="auto"); ax3.set_title("overlay: green=LS, red=PAM")

defs = [("frame", 0, N - 1, state["frame"], 1), ("y0", 0, 4600, state["y0"], 1),
        ("step", 2.0, 9.0, state["step"], 0.1), ("tilt_x", -12, 12, state["tilt_x"], 0.2),
        ("tilt_z", -12, 12, state["tilt_z"], 0.2), ("sx", 0.8, 1.3, state["sx"], 0.01),
        ("shiftx", -300, 300, state["shiftx"], 1), ("shiftz", -200, 200, state["shiftz"], 1)]
sliders = {}
for i, (k, lo, hi, v0, st) in enumerate(defs):
    row, col = divmod(i, 4)
    a = fig.add_axes([0.04 + 0.235 * col, 0.455 - 0.035 * row, 0.20, 0.016])
    sliders[k] = Slider(a, k, lo, hi, valinit=v0, valstep=st)
    a.set_title(k, fontsize=7)


def redraw(_=None):
    for k in state:
        state[k] = float(sliders[k].val)
    state["frame"] = int(state["frame"])
    pm = np.asarray(pam[state["frame"]], np.float32)
    lp = ls_plane(state, state["frame"])
    im1.set_data(pm); im1.set_clim(0, np.percentile(pm, 99.9))
    im2.set_data(lp); im2.set_clim(0, np.percentile(lp, 99.9))
    rgb[..., 1] = np.clip(lp / (np.percentile(lp, 99.5) + 1e-9), 0, 1)
    rgb[..., 0] = np.clip(pm / (np.percentile(pm, 99.5) + 1e-9), 0, 1)
    im3.set_data(rgb)
    ax1.set_title(f"PAM XZ frame {state['frame']}"); ax2.set_title("LS plane")
    fig.canvas.draw_idle()


for s in sliders.values():
    s.on_changed(redraw)

btn = Button(fig.add_axes([0.04, 0.36, 0.14, 0.026]), "Print params")
btn.on_clicked(lambda _: print("\n=== params ===\n" + "\n".join(f"  {k} = {v}" for k, v in state.items())
                               + "\n==============\n"))
redraw()
plt.show()
