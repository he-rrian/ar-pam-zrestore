# -*- coding: utf-8 -*-
"""S1：新表面弧提取
   1) PAM 平滑后，从顶部找第一个超过阈值的行 r（表面是 A-line 中最先到达的强回波）
   2) 在 [r, r+amp_rows] 内取局部最强峰作为该列表面主层
   3) 对逐列结果做 3 轮稳健离群剔除（与中值趋势差 > tol_rows 视为离群）+ 插值
   4) 中值滤波 + 高斯平滑，得到沿整个宽度（含陡峭两翼）的表面弧 s
"""
import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_filter1d, median_filter


def surf_env(P, thr_frac=0.09, amp_rows=36, med=25, sig=4.0, tol=9.0, med_out=41, n_iter=3):
    P_s = gaussian_filter(np.asarray(P, np.float32), (1.4, 2.0))
    p995 = np.percentile(P_s, 99.5)
    med0 = np.median(P_s); sd = 1.4826 * np.median(np.abs(P_s - med0))
    thr = max(thr_frac * p995, 5 * sd)
    H, W = P_s.shape
    raw = np.full(W, np.nan, np.float32)
    for x in range(W):
        col = P_s[:, x]
        idx = np.where(col > thr)[0]
        if idx.size == 0:
            continue
        r = int(idx[0])
        seg = col[r:min(r + amp_rows, H)]
        raw[x] = r + int(np.argmax(seg))
    ok = np.isfinite(raw); xi = np.arange(W)
    if ok.sum() < 30:
        return np.zeros(W, np.float32), raw
    r = np.interp(xi, xi[ok], raw[ok])
    # 稳健剔除离群列（相对平滑趋势）
    for _ in range(n_iter):
        trend = median_filter(r, med_out, mode="nearest")
        good = np.abs(r - trend) <= tol
        if good.sum() < 30:
            break
        r = np.interp(xi, xi[good], r[good])
    r = median_filter(r, med, mode="nearest")
    r = gaussian_filter1d(r, sig, mode="nearest")
    return r.astype(np.float32), raw


def raw_env(P, thr_frac=0.09, amp_rows=36):
    """只做逐列顶部包络+局部峰检测，返回 raw(W,)（NaN=该列无信号）"""
    P_s = gaussian_filter(np.asarray(P, np.float32), (1.4, 2.0))
    p995 = np.percentile(P_s, 99.5)
    med0 = np.median(P_s); sd = 1.4826 * np.median(np.abs(P_s - med0))
    thr = max(thr_frac * p995, 5 * sd)
    H, W = P_s.shape
    raw = np.full(W, np.nan, np.float32)
    for x in range(W):
        col = P_s[:, x]
        idx = np.where(col > thr)[0]
        if idx.size == 0:
            continue
        r = int(idx[0])
        seg = col[r:min(r + amp_rows, H)]
        raw[x] = r + int(np.argmax(seg))
    return raw


def loess_robust(raw, bw=30.0, n_iter=6, c=4.685, floor=2.0, deg=1):
    """对逐列 raw 点做稳健局部线性回归（LOESS），插值到全部列。返回 s(W,), rob(W,)"""
    W = len(raw)
    xi = np.arange(W, dtype=np.float64)
    ok = np.isfinite(raw)
    if ok.sum() < 30:
        return np.zeros(W, np.float32), np.zeros(W)
    xj = xi[ok]; yj = raw[ok].astype(np.float64)
    rob = np.ones(xj.size)
    for _ in range(n_iter):
        s = np.empty(W)
        for x in range(W):
            dx = xj - x
            w = np.exp(-0.5 * (dx / bw) ** 2) * rob
            sw = w.sum()
            if sw < 1e-6:
                s[x] = np.nan; continue
            if deg == 0:
                s[x] = (w * yj).sum() / sw; continue
            m1 = (w * dx).sum(); m2 = (w * dx * dx).sum()
            t0 = (w * yj).sum(); t1 = (w * dx * yj).sum()
            den = m2 - m1 * m1 / sw
            if abs(den) < 1e-6:
                s[x] = t0 / sw
            else:
                b = (t1 - m1 * t0 / sw) / den
                a = (t0 - b * m1) / sw
                s[x] = a
        # 稳健权重（按列评估残差）
        r = np.interp(xj, xi, s) - yj
        sc = max(1.4826 * np.median(np.abs(r - np.median(r))), floor)
        u = r / (c * sc)
        rob = np.where(np.abs(u) < 1, (1 - u * u) ** 2, 0.0)
        rob = np.maximum(rob, 0.05)
    # 远处无数据列（NaN）用最近有效值延拓
    okx = np.isfinite(s)
    if okx.sum() > 0:
        s = np.interp(xi, xi[okx], s[okx])
    return s.astype(np.float32), np.interp(xi, xj, rob).astype(np.float32)
