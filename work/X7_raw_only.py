# -*- coding: utf-8 -*-
"""X7: 严格 1 通道端到端模型 R —— 输入只有单帧原声光归一化图，无表面弧/深度/高通通道
   input:  P = gaussian(ZG,(0.7,0.8)) / p99.5(ZG)      [1,H,W]
   target: v24/hi = L16 * mask                        [1,H,W]
"""
import sys, os, time, argparse
sys.path.insert(0, r"D:/tmp/work")
import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter
from X3_train_unet import UNet, load_all, H, W

RUN = r"D:/tmp/work"
_PC = {}

def get_raw_p(k, ZG):
    if k not in _PC:
        z = np.asarray(ZG[k], np.float32)
        p99 = float(np.percentile(z, 99.5))
        P = gaussian_filter(z, (0.7, 0.8)) / max(p99, 1e-6)
        _PC[k] = P.astype(np.float32)
        if len(_PC) > 900: _PC.pop(next(iter(_PC)))
    return _PC[k]

def make_patch(k, ZG, mask, L16, S, rng, size=256, train=True):
    P = get_raw_p(k, ZG); s = np.asarray(S[k], np.float32)
    if train:
        xc = rng.integers(0, W)
        y0 = int(round(s[xc] - size * 0.45 + rng.integers(-70, 70)))
        y0 = int(np.clip(y0, 0, H - size)); x0 = int(rng.integers(0, W - size + 1))
    else:
        x0, y0 = 100, 20
    sl = (slice(y0, y0 + size), slice(x0, x0 + size))
    pp = P[sl].copy()
    ll = np.clip(np.asarray(L16[k, y0:y0 + size, x0:x0 + size], np.float32), 0, 4.0)
    mm = np.asarray(mask[k, y0:y0 + size, x0:x0 + size], np.float32)
    if train:
        if rng.random() < 0.5: pp = pp[:, ::-1].copy(); ll = ll[:, ::-1].copy(); mm = mm[:, ::-1].copy()
        g = rng.uniform(0.85, 1.15); pp = pp * g; ll = ll * g
        pp = pp + rng.normal(0, 0.008, pp.shape).astype(np.float32)
    return np.stack([pp], 0), (ll * mm)[None].astype(np.float32)

class NetR(torch.nn.Module):
    def __init__(self, base=32):
        super().__init__(); self.u = UNet(1, 1, base=base)
    def forward(self, x): return F.relu(self.u(x))

def infer_full(model, k, ZG, dev="cuda"):
    P = get_raw_p(k, ZG)
    with torch.no_grad():
        y = model(torch.from_numpy(P[None, None]).to(dev))
    return y[0, 0].float().cpu().numpy()

def loss_fn(out, y, w):
    l1 = (w * (out - y).abs()).mean()
    grad = ((out[:, :, :, 1:] - out[:, :, :, :-1]) - (y[:, :, :, 1:] - y[:, :, :, :-1])).abs().mean() \
         + ((out[:, :, 1:, :] - out[:, :, :-1, :]) - (y[:, :, 1:, :] - y[:, :, :-1, :])).abs().mean()
    return l1 + 0.5 * grad

def evaluate(model, frames, ZG, mask, L16, dev="cuda"):
    tp = fp = fn = 0.0; e_t = e_p = 0.0; l1 = 0.0; n = 0
    for k in frames:
        y = infer_full(model, k, ZG, dev)
        l = np.clip(np.asarray(L16[k], np.float32), 0, 4.0); m = np.asarray(mask[k], np.float32)
        tgt = l * m; l1 += float(np.abs(y - tgt).mean()); n += 1
        mp = y > 0.04; mm = m > 0.5
        e_t += float(tgt.sum()); e_p += float(np.where(mp, y, 0).sum())
        tp += float((mp & mm).sum()); fp += float((mp & ~mm).sum()); fn += float((~mp & mm).sum())
    return dict(iou=tp / max(tp + fp + fn, 1.0), prec=tp / max(tp + fp, 1.0), rec=tp / max(tp + fn, 1.0),
                eratio=e_p / max(e_t, 1e-9), l1=l1 / max(n, 1))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=3000); ap.add_argument("--base", type=int, default=32)
    ap.add_argument("--bs", type=int, default=8); ap.add_argument("--lr", type=float, default=4e-4)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--tag", default="")
    args = ap.parse_args()
    torch.manual_seed(args.seed); rng = np.random.default_rng(args.seed)
    ZG, mask, L16, S, HI = load_all()
    ntrain = 800
    val_frames = np.linspace(800, 999, 40).astype(int)
    model = NetR(args.base).cuda()
    print("params %.2fM RAW-ONLY 1-ch" % (sum(p.numel() for p in model.parameters()) / 1e6), flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps)
    t0 = time.time()
    for step in range(1, args.steps + 1):
        xs = []; ys = []
        for k in rng.integers(0, ntrain, args.bs):
            x, y = make_patch(int(k), ZG, mask, L16, S, rng); xs.append(x); ys.append(y)
        x = torch.from_numpy(np.stack(xs)).cuda(); y = torch.from_numpy(np.stack(ys)).cuda()
        w = 1.0 + 4.0 * (y > 0.02).float()
        out = model(x); loss = loss_fn(out, y, w)
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if step % 200 == 0: print("step %4d loss %.4f  %.0fs" % (step, loss.item(), time.time() - t0), flush=True)
        if step % 500 == 0 or step == args.steps:
            model.eval()
            with torch.no_grad():
                m = evaluate(model, val_frames[::6][:6], ZG, mask, L16)
            print("  [val] step %4d iou %.3f prec %.3f rec %.3f eratio %.3f l1 %.4f" % (step, m["iou"], m["prec"], m["rec"], m["eratio"], m["l1"]), flush=True)
            model.train()
    model.eval()
    with torch.no_grad():
        full = evaluate(model, val_frames, ZG, mask, L16)
        tr = evaluate(model, np.linspace(0, 799, 30).astype(int), ZG, mask, L16)
    print("FINAL[R%s] train iou %.3f er %.3f | val iou %.3f prec %.3f rec %.3f eratio %.3f l1 %.4f" % (
        args.tag, tr["iou"], tr["eratio"], full["iou"], full["prec"], full["rec"], full["eratio"], full["l1"]), flush=True)
    torch.save(model.state_dict(), os.path.join(RUN, "X7_raw_only%s.pth" % args.tag))

if __name__ == "__main__":
    main()
