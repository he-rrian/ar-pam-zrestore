# -*- coding: utf-8 -*-
"""小鼠4 零样本评测：小鼠1训练的 D / R 直接推理小鼠4，vs 小鼠4教师 v24"""
import sys, os, json
sys.path.insert(0, r"D:/tmp/work")
import numpy as np, torch
from scipy.ndimage import gaussian_filter, label, median_filter
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from X5_e2e import Net, infer_full as inferD, get_p_hp
from X7_raw_only import NetR, infer_full as inferR, get_raw_p
H,W=457,1000
plt.rcParams["font.sans-serif"]=["Microsoft YaHei"]; plt.rcParams["axes.unicode_minus"]=False
def red(img,hi,g=0.9):
    a=np.clip(np.asarray(img,np.float32)/max(hi,1e-9),0,1)**g
    return np.stack([a,a*0.12,a*0.04],-1)
def metrics(pred,tgt,hi,s):
    mp=pred>0.04; mt=tgt>0.02
    tp=float((mp&mt).sum()); fp=float((mp&~mt).sum()); fn=float((~mp&mt).sum())
    iou=tp/max(tp+fp+fn,1); prec=tp/max(tp+fp,1); rec=tp/max(tp+fn,1)
    e=100*pred.sum()/max(tgt.sum(),1e-9)
    d=np.arange(H)[:,None]-s[None,:]
    cols=0; mr=0; bot=np.full(W,np.nan)
    for x in range(W):
        if mp[:,x].any():
            cols+=1; mr+=int(label(mp[:,x])[1]>1); w=np.where(mp[:,x])[0]; bot[x]=w.max()-s[x]
    ok=np.isfinite(bot); v=bot[ok]
    hair=100*np.mean((v-median_filter(v,size=11,mode="nearest"))>3) if ok.sum()>10 else np.nan
    return dict(iou=iou,prec=prec,rec=rec,e=e,deep40=100*pred[d>40].sum()/max(pred.sum(),1e-9),
                mult=100*mr/max(cols,1),hair=float(hair))
def main():
    q=np.load(r"D:/tmp/work/q4_mouse4_eval.npz"); Z4=np.load(r"D:/tmp/work/4_pam_v2.npy",mmap_mode="r")
    frames=sorted(int(k[1:].split("_")[0]) for k in q.files if k.startswith("k") and k.endswith("_fin"))
    S=np.zeros((Z4.shape[0],W),np.float32)
    for k in frames: S[k]=q["k%d_s"%k]
    mD=Net(3,base=32).cuda(); mD.load_state_dict(torch.load(r"D:/tmp/work/Z3_D_strat10.pth")); mD.eval()
    mR=NetR(base=32).cuda(); mR.load_state_dict(torch.load(r"D:/tmp/work/X7_raw_only.pth")); mR.eval()
    preds={"D":{}, "R":{}}; rows=[]
    for k in frames:
        hi=float(q["k%d_hi"%k]); s=np.asarray(q["k%d_s"%k],np.float32)
        L256=np.asarray(q["k%d_L256"%k],np.float32); fin=np.asarray(q["k%d_fin"%k],np.float32)
        tgt=np.where(fin>0,np.clip(L256/hi,0,4),0).astype(np.float32)
        with torch.no_grad():
            yD=np.clip(inferD(mD,k,"D",Z4,None,S),0,None)
            yR=np.clip(inferR(mR,k,Z4),0,None)
        preds["D"][k]=yD; preds["R"][k]=yR
        mD_=metrics(yD,tgt,hi,s); mR_=metrics(yR,tgt,hi,s)
        rows.append(dict(k=k,hi=hi,D=mD_,R=mR_))
        print("k=%3d hi=%.3f | D IoU %.3f e%5.1f%% P%.2f R%.2f deep40 %.1f mul %.0f hair %.1f | R IoU %.3f e%5.1f%% P%.2f R%.2f deep40 %.1f mul %.0f hair %.1f"%(
            k,hi,mD_["iou"],mD_["e"],mD_["prec"],mD_["rec"],mD_["deep40"],mD_["mult"],mD_["hair"],
            mR_["iou"],mR_["e"],mR_["prec"],mR_["rec"],mR_["deep40"],mR_["mult"],mR_["hair"]),flush=True)
    for nm in ("D","R"):
        print("MEAN %s: IoU %.3f e%.1f%% P%.3f R%.3f deep40 %.2f mul %.0f hair %.1f | late(950+) IoU %.3f e%.1f%% deep40 %.2f"%(
            nm,np.mean([r[nm]["iou"] for r in rows]),np.mean([r[nm]["e"] for r in rows]),np.mean([r[nm]["prec"] for r in rows]),
            np.mean([r[nm]["rec"] for r in rows]),np.mean([r[nm]["deep40"] for r in rows]),np.mean([r[nm]["mult"] for r in rows]),
            np.mean([r[nm]["hair"] for r in rows]),np.mean([r[nm]["iou"] for r in rows if r["k"]>=950]),
            np.mean([r[nm]["e"] for r in rows if r["k"]>=950]),np.mean([r[nm]["deep40"] for r in rows if r["k"]>=950])))
    json.dump(rows,open(r"D:/tmp/work/Z2_mouse4_zero_metrics.json","w"),indent=1,default=float)
    np.savez_compressed(r"D:/tmp/work/Z2_mouse4_pred.npz",
        **{("D_k%d"%k):preds["D"][k].astype(np.float16) for k in frames},
        **{("R_k%d"%k):preds["R"][k].astype(np.float16) for k in frames})
    # overview figure 8 frames
    sel=[50,150,250,350,550,750,850,950]
    n=len(sel); fig=plt.figure(figsize=(22,2.45*n+0.8))
    gs=fig.add_gridspec(n,5,top=0.955,bottom=0.006,left=0.004,right=0.997,hspace=0.075,wspace=0.02)
    for i,k in enumerate(sel):
        hi=float(q["k%d_hi"%k]); P,_=get_p_hp(k,Z4)
        L256=np.asarray(q["k%d_L256"%k],np.float32); fin=np.asarray(q["k%d_fin"%k],np.float32)
        tgt=np.where(fin>0,np.clip(L256,0,hi*4),0)
        for j,(rgb,ttl) in enumerate(((red(P,1.0),"原声光（小鼠4）"),(red(L256,hi),"处理前 RL256"),(red(tgt,hi),"教师 v24（小鼠4）"),
                                      (red(preds["D"][k]*hi,hi),"模型 D 零样本"),(red(preds["R"][k]*hi,hi),"模型 R 零样本"))):
            ax=fig.add_subplot(gs[i,j]); ax.imshow(rgb,aspect="auto",interpolation="nearest"); ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values(): sp.set_visible(False)
            if i==0: ax.set_title(ttl,fontsize=11,pad=4)
            if j==0: ax.text(0.008,0.05,"k=%d"%k,transform=ax.transAxes,color="#ddd",fontsize=9.5,va="bottom")
    fig.suptitle("小鼠4 零样本：仅用小鼠1训练的 D / R 直接推理小鼠4 vs 小鼠4教师 v24（8 帧）",fontsize=12.8,y=0.988)
    fig.tight_layout(); fig.savefig(r"D:/tmp/result/7/Z2_mouse4_zero_overview.png",dpi=105,bbox_inches="tight"); plt.close(fig)
    # zooms
    for tag,k,(x0,x1,y0,y1) in (("k350_Y",350,(285,440,55,175)),("k350_B",350,(715,860,60,205)),("k750",750,(340,500,90,270)),("k950",950,(280,640,30,240))):
        hi=float(q["k%d_hi"%k]); s=np.asarray(q["k%d_s"%k],np.float32)
        L256=np.asarray(q["k%d_L256"%k],np.float32); fin=np.asarray(q["k%d_fin"%k],np.float32)
        tgt=np.where(fin>0,np.clip(L256,0,hi*4),0)
        fig,axs=plt.subplots(1,4,figsize=(23,5.6))
        for ax,(t,img) in zip(axs,(("处理前 RL256",L256),("教师 v24",tgt),("模型 D 零样本",preds["D"][k]*hi),("模型 R 零样本",preds["R"][k]*hi))):
            ax.imshow(red(img[y0:y1,x0:x1],hi),interpolation="nearest",extent=[x0,x1,y1,y0],aspect="auto")
            ax.plot(np.arange(x0,x1)+0.5,s[x0:x1],color="#4aa3ff",lw=0.7)
            ax.set_title("小鼠4 k=%d %s  %s"%(k,tag,t),fontsize=11)
            ax.set_xticks(range((x0//20)*20,x1+1,20)); ax.set_yticks(range((y0//20)*20,y1+1,20)); ax.grid(alpha=0.12)
        fig.tight_layout(); fig.savefig(r"D:/tmp/result/7/Z2_mouse4_zero_%s.png"%tag,dpi=110); plt.close(fig)
    print("figs saved")
if __name__=="__main__": main()
