# -*- coding: utf-8 -*-
"""X5: 端到端（输入仅单帧原声光的确定性派生量，不含 RL256）→ 直接回归 v24/hi
  改进点(vs X3 mode C): 输入加局部高通通道；正类加权 L1 + 输出梯度 L1；ReLU 输出；base32/4000步
  mode D: 输入 [P, highpass(P), depth d] -> v24/hi
  mode E: 输入 [P, d]（同 C 输入，仅换损失/容量/步数，用于消融）
"""
import sys, os, time, argparse
sys.path.insert(0, r"D:/tmp/work")
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter
from X3_train_unet import UNet, load_all, H, W

RUN = r"D:/tmp/work"

def get_p_hp(k, ZG, cache={}):
    if k not in cache:
        p5 = float(np.percentile(np.asarray(ZG[k], np.float32), 99.5))
        P = gaussian_filter(np.asarray(ZG[k], np.float32), (0.7, 0.8)) / max(p5, 1e-6)
        hp = P - gaussian_filter(P, 3.0)
        cache[k] = (P.astype(np.float32), hp.astype(np.float32))
        if len(cache) > 900: cache.pop(next(iter(cache)))
    return cache[k]

def make_patch(k, mode, ZG, mask, L16, S, rng, size=256, train=True):
    P, hp = get_p_hp(k, ZG)
    s = np.asarray(S[k], np.float32)
    if train:
        xc = rng.integers(0, W)
        y0 = int(round(s[xc] - size * 0.45 + rng.integers(-70, 70)))
        y0 = int(np.clip(y0, 0, H - size)); x0 = int(rng.integers(0, W - size + 1))
    else:
        x0, y0 = 100, 20
    sl = (slice(y0, y0 + size), slice(x0, x0 + size))
    pp = P[sl].copy(); hh = hp[sl].copy()
    ll = np.clip(np.asarray(L16[k, y0:y0 + size, x0:x0 + size], np.float32), 0, 4.0)
    mm = np.asarray(mask[k, y0:y0 + size, x0:x0 + size], np.float32)
    ss = s[x0:x0 + size]
    dd = np.clip(((np.arange(y0, y0 + size)[:, None] - ss[None, :]).astype(np.float32)) / 40.0, -1.5, 2.5)
    if train:
        if rng.random() < 0.5:
            pp = pp[:, ::-1].copy(); hh = hh[:, ::-1].copy(); ll = ll[:, ::-1].copy(); mm = mm[:, ::-1].copy(); dd = dd[:, ::-1].copy()
        g = rng.uniform(0.85, 1.15)
        pp = pp * g; hh = hh * g; ll = ll * g
        pp = pp + rng.normal(0, 0.008, pp.shape).astype(np.float32)
    if mode == "D": x = np.stack([pp, hh, dd], 0)
    else: x = np.stack([pp, dd], 0)
    y = (ll * mm)[None].astype(np.float32)
    return x, y

def infer_full(model, k, mode, ZG, L16, S, dev="cuda"):
    P, hp = get_p_hp(k, ZG)
    s = np.asarray(S[k], np.float32)
    d = np.clip((np.arange(H, dtype=np.float32)[:, None] - s[None, :]) / 40.0, -1.5, 2.5)
    x = np.stack([P, hp, d], 0) if mode == "D" else np.stack([P, d], 0)
    with torch.no_grad():
        y = model(torch.from_numpy(x[None]).to(dev))
    return y[0, 0].float().cpu().numpy()

def evaluate(model, frames, mode, ZG, mask, L16, S, HI, dev="cuda"):
    tp = fp = fn = 0.0; e_t = e_p = 0.0; l1 = 0.0; n = 0
    for k in frames:
        y = infer_full(model, k, mode, ZG, L16, S, dev)
        l = np.clip(np.asarray(L16[k], np.float32), 0, 4.0); m = np.asarray(mask[k], np.float32)
        tgt = l * m
        l1 += float(np.abs(y - tgt).mean()); n += 1
        mp = y > 0.04; mm = m > 0.5
        e_t += float(tgt.sum()); e_p += float(np.where(mp, y, 0).sum())
        tp += float((mp & mm).sum()); fp += float((mp & ~mm).sum()); fn += float((~mp & mm).sum())
    return dict(iou=tp / max(tp + fp + fn, 1.0), prec=tp / max(tp + fp, 1.0), rec=tp / max(tp + fn, 1.0),
                eratio=e_p / max(e_t, 1e-9), l1=l1 / max(n, 1))

def loss_fn(out, y, w):
    l1 = (w * (out - y).abs()).mean()
    grad = ((out[:, :, :, 1:] - out[:, :, :, :-1]) - (y[:, :, :, 1:] - y[:, :, :, :-1])).abs().mean() \
         + ((out[:, :, 1:, :] - out[:, :, :-1, :]) - (y[:, :, 1:, :] - y[:, :, :-1, :])).abs().mean()
    return l1 + 0.5 * grad

class Net(nn.Module):
    def __init__(self, cin, base=32):
        super().__init__()
        self.u = UNet(cin, 1, base=base)
    def forward(self, x):
        return F.relu(self.u(x))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="D"); ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--base", type=int, default=32); ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=4e-4); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default=""); ap.add_argument("--valn", type=int, default=12)
    args = ap.parse_args()
    torch.manual_seed(args.seed); rng = np.random.default_rng(args.seed)
    ZG, mask, L16, S, HI = load_all()
    ntrain = 800
    val_frames = np.linspace(800, 999, 40).astype(int)
    ev_frames = val_frames[::max(len(val_frames) // args.valn, 1)]
    cin = 3 if args.mode == "D" else 2
    model = Net(cin, base=args.base).cuda()
    print("params %.2fM mode %s" % (sum(p.numel() for p in model.parameters()) / 1e6, args.mode), flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps)
    t0 = time.time()
    for step in range(1, args.steps + 1):
        xs = []; ys = []
        ks = rng.integers(0, ntrain, args.bs)
        for k in ks:
            x, y = make_patch(int(k), args.mode, ZG, mask, L16, S, rng)
            xs.append(x); ys.append(y)
        x = torch.from_numpy(np.stack(xs)).cuda(); y = torch.from_numpy(np.stack(ys)).cuda()
        w = 1.0 + 4.0 * (y > 0.02).float()
        out = model(x)
        loss = loss_fn(out, y, w)
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if step % 200 == 0:
            print("step %4d loss %.4f  %.0fs" % (step, loss.item(), time.time() - t0), flush=True)
        if step % 500 == 0 or step == args.steps:
            model.eval()
            with torch.no_grad():
                m = evaluate(model, ev_frames[:6], args.mode, ZG, mask, L16, S, HI)
            print("  [val] step %4d iou %.3f prec %.3f rec %.3f eratio %.3f l1 %.4f" % (step, m["iou"], m["prec"], m["rec"], m["eratio"], m["l1"]), flush=True)
            model.train()
    model.eval()
    with torch.no_grad():
        full = evaluate(model, val_frames, args.mode, ZG, mask, L16, S, HI)
        tr = evaluate(model, np.linspace(0, 799, 30).astype(int), args.mode, ZG, mask, L16, S, HI)
    print("FINAL[%s%s] train iou %.3f er %.3f | val iou %.3f prec %.3f rec %.3f eratio %.3f l1 %.4f" % (
        args.mode, args.tag, tr["iou"], tr["eratio"], full["iou"], full["prec"], full["rec"], full["eratio"], full["l1"]), flush=True)
    torch.save(model.state_dict(), os.path.join(RUN, "X5_e2e_%s%s.pth" % (args.mode, args.tag)))

if __name__ == "__main__":
    main()
