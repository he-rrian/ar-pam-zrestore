# -*- coding: utf-8 -*-
import json, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]; plt.rcParams["axes.unicode_minus"] = False
R = {}
for t in ("5","10","15","20","50","100","200","800","front50"):
    R[t] = json.load(open(r"D:/tmp/work/Z3_res_strat%s.json" % t if t != "front50" else r"D:/tmp/work/Z3_res_front50.json"))
Ns = [5, 10, 15, 20, 50, 100, 200, 800]
fig, axs = plt.subplots(1, 3, figsize=(15.2, 4.4), facecolor="white")
ax = axs[0]
ax.plot(Ns, [R[str(n)]["ev40"]["iou"] for n in Ns], "o-", color="#1f4e79", lw=1.8, ms=5, label="尾段 40 帧（800–999）")
ax.plot(Ns, [R[str(n)]["late3"]["iou"] for n in Ns], "s--", color="#c0392b", lw=1.5, ms=4.5, label="尾段 3 帧（950/980/995）")
ax.plot(Ns, [np.mean([v["iou"] for v in R[str(n)]["per"].values()]) for n in Ns], "^-", color="#2e8b57", lw=1.5, ms=4.5, label="12 个抽样帧")
ax.scatter([50], [R["front50"]["ev40"]["iou"]], marker="x", s=80, c="#666", zorder=5, label="反例：只用前段 50 帧")
ax.set_xscale("log"); ax.set_xticks(Ns); ax.set_xticklabels([str(n) for n in Ns], fontsize=10)
ax.set_xlabel("伪标签帧数 N（沿 Y 均匀抽取）", fontsize=11); ax.set_ylabel("与规则方法结果的 IoU", fontsize=11)
ax.set_ylim(0.5, 0.73); ax.grid(alpha=0.3); ax.legend(fontsize=8.2, loc="lower right")
ax.set_title("a  IoU：10 帧已到平台", fontsize=12, loc="left")

ax = axs[1]
ax.plot(Ns, [100 * R[str(n)]["ev40"]["eratio"] for n in Ns], "o-", color="#1f4e79", lw=1.8, ms=5, label="尾段 40 帧 能量 / 参考")
ax.plot(Ns, [100 * R[str(n)]["late3"]["eratio"] for n in Ns], "s--", color="#c0392b", lw=1.5, ms=4.5, label="尾段 3 帧 能量 / 参考")
ax.scatter([50], [100 * R["front50"]["ev40"]["eratio"]], marker="x", s=80, c="#666", zorder=5, label="反例：只用前段 50 帧")
ax.axhline(100, ls=":", c="#333", lw=1.2)
ax.axhspan(90, 110, color="#2e8b57", alpha=0.07)
ax.set_xscale("log"); ax.set_xticks(Ns); ax.set_xticklabels([str(n) for n in Ns], fontsize=10)
ax.set_xlabel("伪标签帧数 N", fontsize=11); ax.set_ylabel("输出总能量 / 参考结果 (%)", fontsize=11)
ax.set_ylim(90, 165); ax.grid(alpha=0.3); ax.legend(fontsize=8.2, loc="upper left")
ax.set_title("b  能量比：越接近 100% 越好", fontsize=12, loc="left")

ax = axs[2]
deep = [np.mean([v["deep40"] for v in R[str(n)]["per"].values()]) for n in Ns]
ax.plot(Ns, deep, "o-", color="#8e44ad", lw=1.8, ms=5, label="深部 >40 行残留能量占比 %")
ax.scatter([50], [np.mean([v["deep40"] for v in R["front50"]["per"].values()])], marker="x", s=80, c="#8e44ad", zorder=5, label="只取前 50 帧（反例）")
ax.set_xscale("log"); ax.set_xticks(Ns); ax.set_xticklabels([str(n) for n in Ns], fontsize=10)
ax.set_xlabel("伪标签帧数 N", fontsize=11); ax.set_ylabel("占整帧能量 (%)", fontsize=11)
ax.set_ylim(0, 1.6); ax.grid(alpha=0.3); ax.legend(fontsize=8.2, loc="upper left")
ax.set_title("c  深尾残留能量（× = 反例）", fontsize=12, loc="left")
fig.suptitle("多少帧伪标签才够？——10 帧（1%）沿 Y 均匀铺开，就与 800 帧全量训练持平", fontsize=14, y=0.99)
fig.tight_layout(rect=[0, 0, 1, 0.95]); fig.savefig(r"D:/tmp/result/7/Z24_report_curve.png", dpi=150, bbox_inches="tight", facecolor="white")
print("saved Z24_report_curve.png")
