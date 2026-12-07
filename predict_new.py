"""对新数据做预测：txt 文件夹 -> 缓存 -> 增强。

用法:
  python predict_new.py --txt-dir data/4 --ckpt models/ck_ep10.pth --out work/new_enh.npy

要求（必须与训练一致，否则结果不可信）:
  * 每个 txt = 1000 A-line x 500 采样（3 μm/采样）
  * 奇数帧（按文件名序号）自动做 X 翻转
  * RF 窗口 20:500（s114 模型）或 20:340（457 模型）
  * 窗口重采样到 TARGET_Z 行（s114: 686 行 = 1264 μm @1.842 μm）
  * 整卷统一 gain（脚本自动按本卷 p99.9 标定，并归一到训练尺度）
"""
import argparse
import os
import sys

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--txt-dir", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--z-start", type=int, default=20)
    ap.add_argument("--z-end", type=int, default=500)
    ap.add_argument("--grid-z", type=int, default=686)
    ap.add_argument("--target-mean", type=float, default=0.0165,
                    help="训练时缓存的均值（s114 为 0.0165），用于尺度归一")
    ap.add_argument("--batch", type=int, default=8)
    args = ap.parse_args()

    import config as C
    C.TARGET_Z = args.grid_z
    import pam_io
    pam_io.C.TARGET_Z = args.grid_z

    cache = os.path.join(C.WORK_DIR, "_predict_cache.npy")
    print(f"[1/3] 构建缓存: {args.txt_dir} -> {cache}  ({args.z_start}:{args.z_end} -> {args.grid_z} px)")
    pam_io.build_cache(args.txt_dir, cache, z_start=args.z_start, z_end=args.z_end, force=True)

    arr = np.load(cache, mmap_mode="r")
    scale = args.target_mean / max(float(np.asarray(arr[::50]).mean()), 1e-9)
    print(f"[2/3] 强度归一: 本卷均值 {float(np.asarray(arr[::50]).mean()):.4f} -> 乘 {scale:.3f}")

    import torch
    from model import AxialNAFNet
    from simulate import rl_deconv

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[3/3] 推理 ({dev}) ...")
    m = AxialNAFNet(in_ch=6, base_ch=-1).to(dev)
    m.load_state_dict(torch.load(args.ckpt, map_location=dev, weights_only=True))
    m.eval()

    n, Z, X = arr.shape
    out = np.zeros((n, Z, X), np.float32)
    with torch.no_grad():
        for s in range(0, n, args.batch):
            e = min(s + args.batch, n)
            block = []
            for i in range(s, e):
                idx = [int(np.clip(i + k, 0, n - 1)) for k in (-2, -1, 0, 1, 2)]
                block.append(np.stack([np.asarray(arr[j], np.float32) * scale for j in idx]))
            x = torch.from_numpy(np.stack(block)).to(dev)
            rl = np.stack([rl_deconv(x[i, 2].cpu().numpy(), C.PSF_SIGMA_Z) for i in range(x.shape[0])])[:, None]
            x = torch.cat([x, torch.from_numpy(rl).to(dev)], dim=1)
            out[s:e] = m(x).squeeze(1).cpu().numpy()
            if (s // args.batch) % 20 == 0:
                print(f"   {e}/{n}", flush=True)

    outp = args.out or os.path.join(C.WORK_DIR, "predict_enhanced.npy")
    np.save(outp, out)
    print(f"保存: {outp} {out.shape}  mean {out.mean():.4f}")
    print("下一步可运行: python evaluate_real.py --raw", cache, "--enh", outp)


if __name__ == "__main__":
    main()
