# -*- coding: utf-8 -*-
import sys
sys.path.insert(0, r"D:/tmp/work")
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, gaussian_filter1d, map_coordinates

ZG = np.load(r"D:/tmp/work/1_pam_v2.npy", mmap_mode="r")
H, W = 457, 1000
DZ, DY = 3.0, 10.0
WMIN, D1 = 0.35, 45.0


def rl(img, iters, sz=3.3, sx=0.0):
    pad = 30
    a = np.pad(np.asarray(img, np.float32), pad, mode="reflect")
    def G(x):
        if sx <= 0:
            return gaussian_filter1d(x, sz, axis=0, mode="nearest")
        return gaussian_filter(x, (sz, sx), mode="nearest")
    est = np.maximum(a, 1e-4)
    for _ in range(iters):
        cv = G(est)
        est = est * G(a / np.maximum(cv, 1e-6))
        np.maximum(est, 0, out=est)
    return est[pad:-pad, pad:-pad]


def post(P, A, alpha):
    A = gaussian_filter(A, (0.5, 0.5))
    s = gaussian_filter1d(gaussian_filter(P, (2.0, 2.0)).argmax(0).astype(np.float32), 15, mode="nearest")
    d = np.arange(P.shape[0])[:, None] - s[None, :]
    w = WMIN + (1 - WMIN) * np.clip(d / D1, 0, 1)
    Lb = w * A + (1 - w) * P
    Ld = np.maximum(Lb - alpha * gaussian_filter1d(Lb, 6.0, axis=0, mode="nearest"), 0)
    ww = np.clip(P / (0.25 * np.percentile(P, 99.5) + 1e-9), 0, 1)
    return np.maximum(gaussian_filter(ww * Ld + (1 - ww) * Lb, (0.62, 0.62)), 0)


def surf(P):
    return gaussian_filter1d(gaussian_filter(P, (2.0, 2.0)).argmax(0).astype(np.float32), 15, mode="nearest")

DX_P, DZ_P, DX_L, DZ_L = 10.0, 3.0, 6.284, 2.10


def frame(t):
    r = np.where((t <= 2).sum(1) > 0.5 * t.shape[1])[0]
    c = np.where((t <= 2).sum(0) > 0.3 * t.shape[0])[0]
    return r.min(), r.max() + 1, c.min(), c.max() + 1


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


def warp_ls(k, P):
    F = np.array(Image.open(r"D:/tmp/data/yf/1/1_%04d.tif" % k).convert("L"), np.float32)
    r0, r1, c0, c1 = frame(F)
    Ff = F[r0:r1, c0:c1]
    cl = band_curve(Ff, pkmin=42)
    cp = band_curve(P, pkmin=0.03)
    okp, okl = np.isfinite(cp), np.isfinite(cl)
    xl = np.where(okl)[0] * DX_L; zl = cl[okl] * DZ_L
    zp = cp * DZ_P
    best = None
    for sh in np.arange(-3000, 12000, 50.0):
        xc = xl + sh
        m = (xc >= 0) & (xc <= (W - 1) * DX_P)
        if m.sum() < 300:
            continue
        idx = np.clip(np.round(xc / DX_P).astype(int), 0, W - 1)
        sel = m & okp[idx]
        if sel.sum() < 200:
            continue
        d = zp[idx[sel]] - zl[sel]
        if best is None or d.std() < best[0]:
            best = (d.std(), sh, d.mean())
    rms, sh, dz = best
    rr = (np.arange(H) * DZ_P - dz) / DZ_L
    cc = (np.arange(W) * DX_P - sh) / DX_L
    C, R = np.meshgrid(cc, rr)
    Lw = map_coordinates(Ff, [R, C], order=1, mode="constant", cval=0.0)
    return Lw, cp, dz


for k in (300, 450, 600, 750):
    P = gaussian_filter(np.asarray(ZG[k], np.float32), (0.7, 0.8))
    s = surf(P)
    L6 = post(P, rl(P, 16, 3.3, 0.0), 0.45)
    L256 = post(P, rl(P, 256, 3.3, 0.0), 0.20)
    Lw, cp, dz = warp_ls(k, P)
    bg = np.median(Lw)
    valid = Lw > bg + 3 * (1.4826 * np.median(np.abs(Lw - bg)))
    # 光片带在 z 向的厚度（每列 > bg+3σ 的行数）与峰值高度
    th = np.where(valid, 1, 0)
    rows = np.arange(H)[:, None]
    d = rows - s[None, :]
    bandw = np.abs(d) <= 40
    cov = valid & bandw
    cols = np.where(cov.sum(0) >= 3)[0]
    th_col = th[:, cols].sum(0)
    print("k=%d LS valid列 %d | LS带厚(>3σ) 中位 %.0f 层(%.0fμm) P90 %.0f 层 | LS峰值中位 %.0f | 标签在LS有效列/带内: RL256 p50=%.3f p95=%.3f  L6 p50=%.3f"
          % (k, cols.size, np.median(th_col), np.median(th_col) * 3, np.percentile(th_col, 90),
             np.median(Lw[valid]), np.median(L256[bandw & (Lw > bg + 3 * 1.4826 * np.median(np.abs(Lw - bg)))]),
             np.percentile(L256[bandw & valid], 95), np.median(L6[bandw & valid])))
    # LS 列内 z 剖面形状：峰值行相对表面 s 的偏移
    pk = Lw[:, cols].argmax(0)
    print("    LS峰相对表面行差 中位 %+.0f 行 (IQR %+.0f..%+.0f) | RL256 峰相对表面 中位 %+.0f | 弧线相关 r=%.3f"
          % (np.median(pk - s[cols]), np.percentile(pk - s[cols], 25), np.percentile(pk - s[cols], 75),
             np.median(L256[:, cols].argmax(0) - s[cols]), 0))
