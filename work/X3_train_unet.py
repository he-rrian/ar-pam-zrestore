# -*- coding: utf-8 -*-
"""X3: 蒸馏 v24 教师 —— 输入只用单帧原声光(及其确定性派生: P, RL256, 表面弧d) → 输出 v24 保留掩膜
   mode A: 输入 [P, L256, d] -> mask
   mode B: 输入 [P, d]       -> mask   (严格不含 RL256)
   mode C: 输入 [P, d]       -> 直接回归 v24/hi (端到端像素输出)
"""
import sys, os, time, argparse, math
sys.path.insert(0, r"D:/tmp/work")
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter

H, W = 457, 1000
RUN = r"D:/tmp/work"

class RBlock(nn.Module):
    def __init__(self, ci, co):
        super().__init__()
        self.c1 = nn.Conv2d(ci, co, 3, 1, 1); self.g1 = nn.GroupNorm(8, co)
        self.c2 = nn.Conv2d(co, co, 3, 1, 1); self.g2 = nn.GroupNorm(8, co)
        self.sk = nn.Conv2d(ci, co, 1) if ci != co else nn.Identity()
    def forward(self, x):
        h = F.silu(self.g1(self.c1(x)))
        h = self.g2(self.c2(h))
        return F.silu(h + self.sk(x))

class UNet(nn.Module):
    def __init__(self, cin, cout=1, base=24, depth=4):
        super().__init__()
        ch = [base * (2 ** i) for i in range(depth + 1)]
        self.enc = nn.ModuleList()
        c = cin
        for i in range(depth):
            self.enc.append(RBlock(c, ch[i])); c = ch[i]
        self.mid = RBlock(c, ch[depth])
        self.dec = nn.ModuleList(); self.fuse = nn.ModuleList()
        for i in range(depth - 1, -1, -1):
            self.dec.append(RBlock(ch[i + 1] + ch[i], ch[i]))
        self.head = nn.Conv2d(ch[0], cout, 3, 1, 1)
    def forward(self, x):
        sk = []
        for i, e in enumerate(self.enc):
            x = e(x); sk.append(x); x = F.avg_pool2d(x, 2)
        x = self.mid(x)
        for i, d in enumerate(self.dec):
            s = sk[-1 - i]
            x = F.interpolate(x, size=s.shape[-2:], mode="bilinear", align_corners=False)
            x = d(torch.cat([x, s], 1))
        return self.head(x)

def load_all():
    ZG = np.load(os.path.join(RUN, "1_pam_v2.npy"), mmap_mode="r")
    mask = np.load(os.path.join(RUN, "X_mask.npy"), mmap_mode="r")
    L16 = np.load(os.path.join(RUN, "X_L16.npy"), mmap_mode="r")
    S = np.load(os.path.join(RUN, "X_s.npy"), mmap_mode="r")
    HI = np.load(os.path.join(RUN, "X_hi.npy"), mmap_mode="r")
    return ZG, mask, L16, S, HI

_P995 = {}
_PCACHE = {}
def get_p(k, ZG):
    if k not in _PCACHE:
        _P995[k] = float(np.percentile(np.asarray(ZG[k], np.float32), 99.5))
        P = gaussian_filter(np.asarray(ZG[k], np.float32), (0.7, 0.8))
        _PCACHE[k] = (P / max(_P995[k], 1e-6)).astype(np.float32)
        if len(_PCACHE) > 900:
            _PCACHE.pop(next(iter(_PCACHE)))
    return _PCACHE[k]

def make_patch(k, mode, ZG, mask, L16, S, rng, size=256, train=True):
    p = get_p(k, ZG); s = np.asarray(S[k], np.float32)
    if train:
        xc = rng.integers(0, W)
        y0 = int(round(s[xc] - size * 0.45 + rng.integers(-70, 70)))
        y0 = int(np.clip(y0, 0, H - size)); x0 = int(rng.integers(0, W - size + 1))
    else:
        x0, y0 = 100, 20
    sl = (slice(y0, y0 + size), slice(x0, x0 + size))
    pp = p[sl]; ll = np.clip(np.asarray(L16[k, y0:y0 + size, x0:x0 + size], np.float32), 0, 4.0)
    mm = np.asarray(mask[k, y0:y0 + size, x0:x0 + size], np.float32); ss = s[x0:x0 + size]
    rows = (np.arange(y0, y0 + size)[:, None] - ss[None, :]).astype(np.float32) / 40.0
    dd = np.clip(rows, -1.5, 2.5)
    if train:
        if rng.random() < 0.5:
            pp = pp[:, ::-1].copy(); ll = ll[:, ::-1].copy(); mm = mm[:, ::-1].copy(); dd = dd[:, ::-1].copy()
        g = rng.uniform(0.85, 1.15)
        pp = pp * g; ll = ll * g
        pp = pp + rng.normal(0, 0.008, pp.shape).astype(np.float32)
    if mode == "A": x = np.stack([pp, ll, dd], 0)
    else: x = np.stack([pp, dd], 0)
    if mode == "C": y = (ll * mm)[None].astype(np.float32)
    else: y = mm[None].astype(np.float32)
    return x, y

def infer_full(model, k, mode, ZG, L16, S, dev="cuda"):
    p = get_p(k, ZG); l = np.clip(np.asarray(L16[k], np.float32), 0, 4.0); s = np.asarray(S[k], np.float32)
    d = np.clip((np.arange(H, dtype=np.float32)[:, None] - s[None, :]) / 40.0, -1.5, 2.5)
    if mode == "A": x = np.stack([p, l, d], 0)
    else: x = np.stack([p, d], 0)
    t = torch.from_numpy(x[None]).to(dev)
    with torch.no_grad():
        y = model(t)
        if mode != "C": y = torch.sigmoid(y)
    return y[0, 0].float().cpu().numpy()

def evaluate(model, frames, mode, ZG, mask, L16, S, HI, dev="cuda", vis=0):
    tp = fp = fn = 0.0; e_t = e_p = 0.0; l1 = 0.0; n = 0
    for k in frames:
        y = infer_full(model, k, mode, ZG, L16, S, dev)
        l = np.clip(np.asarray(L16[k], np.float32), 0, 4.0); m = np.asarray(mask[k], np.float32)
        if mode == "C":
            pred = y; tgt = l * m
            l1 += float(np.abs(pred - tgt).mean()); n += 1
            pm = (pred > 0.04 * np.asarray(HI[k], np.float32) / max(np.asarray(HI[k], np.float32), 1e-6) * 1.0) & False
            mp = (pred * np.asarray(HI[k], np.float32) > 0.04 * np.asarray(HI[k], np.float32))  # >4% hi
            mm = m > 0.5
            e_t += float((l * m).sum()); e_p += float(np.where(mp, pred, 0).sum())
            tp += float((mp & mm).sum()); fp += float((mp & ~mm).sum()); fn += float((~mp & mm).sum())
        else:
            mp = y > 0.5; mm = m > 0.5
            tp += float((mp & mm).sum()); fp += float((mp & ~mm).sum()); fn += float((~mp & mm).sum())
            e_t += float((l * m).sum()); e_p += float((l * mp).sum())
    iou = tp / max(tp + fp + fn, 1.0); prec = tp / max(tp + fp, 1.0); rec = tp / max(tp + fn, 1.0)
    er = e_p / max(e_t, 1e-9)
    return dict(iou=iou, prec=prec, rec=rec, eratio=er, l1=l1 / max(n, 1))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="A"); ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--base", type=int, default=24); ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default=""); ap.add_argument("--valn", type=int, default=12)
    args = ap.parse_args()
    torch.manual_seed(args.seed); rng = np.random.default_rng(args.seed)
    ZG, mask, L16, S, HI = load_all()
    ntrain = 800
    val_frames = np.linspace(800, 999, 40).astype(int)
    ev_frames = val_frames[::max(len(val_frames) // args.valn, 1)]
    cin = 3 if args.mode == "A" else 2
    model = UNet(cin, 1, base=args.base).cuda()
    print("params %.2fM  mode %s" % (sum(p.numel() for p in model.parameters()) / 1e6, args.mode), flush=True)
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
        out = model(x)
        if args.mode == "C":
            loss = F.l1_loss(out, y)
        else:
            bce = F.binary_cross_entropy_with_logits(out, y)
            pr = torch.sigmoid(out)
            dice = 1 - (2 * (pr * y).sum() + 1.0) / (pr.sum() + y.sum() + 1.0)
            loss = bce + dice
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if step % 100 == 0:
            print("step %4d loss %.4f  %.0fs" % (step, loss.item(), time.time() - t0), flush=True)
        if step % 300 == 0 or step == args.steps:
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
    torch.save(model.state_dict(), os.path.join(RUN, "X3_unet_%s%s.pth" % (args.mode, args.tag)))
    np.savez_compressed(os.path.join(RUN, "X3_pred_%s%s.npz" % (args.mode, args.tag)),
                        frames=val_frames[::5],
                        **{("k%d" % k): infer_full(model, int(k), args.mode, ZG, L16, S)[::2, ::2].astype(np.float16) for k in val_frames[::5]})

if __name__ == "__main__":
    main()
