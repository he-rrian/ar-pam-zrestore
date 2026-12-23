# -*- coding: utf-8 -*-
import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif']=['Microsoft YaHei']; plt.rcParams['axes.unicode_minus']=False
V=np.load(r'D:/tmp/work/Z19_m4_3d_raw.npy',mmap_mode='r')
d=np.load(r'D:/tmp/work/Z19_m4_cont_stats.npz')
fig=plt.figure(figsize=(14.5,9.4),facecolor='white')
gs=fig.add_gridspec(2,2,height_ratios=[1,1.12],hspace=0.34,wspace=0.24)
ax=fig.add_subplot(gs[0,0])
y=(np.arange(len(d['dice_raw']))*2+0.5)*0.01
ax.plot(y,d['dice_raw'],color='#9aa0a6',lw=.9,label='原始零样本输出 (均值 0.825, 最低 0.403)')
ax.plot(y,d['dice_cl'],color='#c0392b',lw=1.2,label='轻接续后 (均值 0.946, 最低 0.796)')
ax.axvspan(0.7,1.35,color='#f39c12',alpha=.16,label='前段不稳定区 k≈72–132')
ax.set_xlabel('Y (mm)'); ax.set_ylabel('相邻帧掩膜 Dice'); ax.set_ylim(0.35,1.02); ax.grid(alpha=.3)
ax.legend(fontsize=7.8,loc='lower right'); ax.set_title('a  相邻 Y 帧重叠度',fontsize=11,loc='left')
ax=fig.add_subplot(gs[0,1])
sub=np.asarray(V[:,:,240:280],np.float32).max(axis=2)
ax.imshow(sub.T,aspect='auto',extent=[0,10,457,0],cmap='inferno',vmin=0,vmax=2.2,interpolation='bilinear')
ax.set_xlabel('Y (mm)'); ax.set_ylabel('深度采样行 (3 μm/行)')
ax.set_title('b  X≈4.8–5.6 mm 窄带的 Y–Z 投影（原始输出）',fontsize=11,loc='left')
ax=fig.add_subplot(gs[1,0])
mip=np.asarray(V[:,:,:],np.float32).max(axis=1)
ax.imshow(mip,cmap='inferno',vmin=0,vmax=2.4,aspect='equal',extent=[0,10,10,0])
ax.set_xlabel('X (mm)'); ax.set_ylabel('Y (mm)'); ax.set_title('c  原始输出俯视 MIP（Z 向最大）',fontsize=11,loc='left')
ax=fig.add_subplot(gs[1,1]); ax.axis('off')
txt=("小鼠4 零样本 3D 连续性核对（998 帧，仅 2× 显示降采样）\n\n"
     "· 原始输出：连通块 3098 个；最大块占 92.2%；\n"
     "  ≥200 体素的 150 个块覆盖 99.0% 体素，其余 2948 个小碎片仅占 1.0%。\n"
     "  相邻 Y 帧 Dice = 0.825（5% 分位 0.664，最低 0.403）；\n"
     "  Dice<0.6 的相邻对 20 个，集中在 k≈72–132（Y 0.72–1.32 mm）。\n\n"
     "· 不稳定区特征：该段预测面积升至中位的 2–3 倍、有效列更多，\n"
     "  且教师表面弧出现负值/跳变（如 k=90 s_min=-71，k=112 s_min=-195），\n"
     "  深度通道受污染 → 与小鼠1 尾段类似，属表面拟合异常而非血管本身断裂。\n\n"
     "· 轻度接续（沿 Y 平滑 σ=1.3 帧 + 闭运算 5 帧 + 去<200 体素）：\n"
     "  连通块 84 个，最大块占 96.3%，Dice=0.946（最低 0.796），无 Dice<0.6。\n\n"
     "· 与小鼠1 原始输出（Dice 0.858、最大块 98.4%）相比，零样本小鼠4\n"
     "  整体略逊，主要差距在前段 0.7–1.3 mm；中后段（k>150）连续性与小鼠1 接近。\n\n"
     "结论：主干与分支整体连贯，可用于 3D 展示；前段局部有帧间抖动，\n"
     "可用轻度接续或 20–50 帧小鼠4伪标签微调改善（不改变主干结构）。")
ax.text(0,0.99,txt,va='top',ha='left',fontsize=9.6,linespacing=1.62)
fig.suptitle('小鼠4 零样本重建（小鼠1训练的 10 帧 D 模型）血管连续性核对',fontsize=13.5,y=0.985)
fig.savefig(r'D:/tmp/result/7/Z21_mouse4_3d_continuity_check.png',dpi=135,bbox_inches='tight')
print('saved')
