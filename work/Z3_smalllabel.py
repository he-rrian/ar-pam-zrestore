# -*- coding: utf-8 -*-
"""猜想1：小鼠1 少量分层伪标签训练 D（3通道），评测全量分布上的表现"""
import sys, os, time, argparse, json
sys.path.insert(0, r"D:/tmp/work")
import numpy as np, torch
from scipy.ndimage import label, median_filter
from X3_train_unet import load_all, H, W
from X5_e2e import Net, make_patch, loss_fn, infer_full, evaluate

def metrics_full(o, tgt, hi, s):
    d=np.arange(H)[:,None]-s[None,:]; mp=o>0.04; mt=tgt>0.02
    tp=float((mp&mt).sum()); fp=float((mp&~mt).sum()); fn=float((~mp&mt).sum())
    cols=0; mr=0; bot=np.full(W,np.nan)
    for x in range(W):
        if mp[:,x].any():
            cols+=1; mr+=int(label(mp[:,x])[1]>1); w=np.where(mp[:,x])[0]; bot[x]=w.max()-s[x]
    ok=np.isfinite(bot); v=bot[ok]
    hair=100*np.mean((v-median_filter(v,size=11,mode="nearest"))>3) if ok.sum()>10 else np.nan
    return dict(iou=tp/max(tp+fp+fn,1),prec=tp/max(tp+fp,1),rec=tp/max(tp+fn,1),
                e=100*o.sum()/max(tgt.sum(),1e-9),deep40=100*o[d>40].sum()/max(o.sum(),1e-9),
                mult=100*mr/max(cols,1),hair=float(hair))

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--n",type=int,default=50); ap.add_argument("--sampling",default="strat")
    ap.add_argument("--steps",type=int,default=3000); ap.add_argument("--base",type=int,default=32)
    ap.add_argument("--bs",type=int,default=8); ap.add_argument("--lr",type=float,default=4e-4)
    ap.add_argument("--seed",type=int,default=0); ap.add_argument("--tag",default="")
    args=ap.parse_args()
    torch.manual_seed(args.seed); rng=np.random.default_rng(args.seed)
    ZG,mask,L16,S,HI=load_all()
    if args.sampling=="strat":
        sub=np.unique(np.linspace(0,799,args.n).round().astype(int))
    else:
        sub=np.arange(0,args.n,dtype=int)
    print("TRAIN[%s] n=%d frames=%s steps=%d"%(args.tag,len(sub),list(sub[:12]),args.steps),flush=True)
    ev12=[150,250,350,450,550,650,750,850,900,950,980,995]
    val40=np.linspace(800,999,40).astype(int); late3=[950,980,995]
    model=Net(3,base=args.base).cuda()
    opt=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=1e-4)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,args.steps)
    t0=time.time()
    for step in range(1,args.steps+1):
        xs=[]; ys=[]
        for k in rng.choice(sub,args.bs,replace=True):
            x,y=make_patch(int(k),"D",ZG,mask,L16,S,rng); xs.append(x); ys.append(y)
        x=torch.from_numpy(np.stack(xs)).cuda(); y=torch.from_numpy(np.stack(ys)).cuda()
        w=1.0+4.0*(y>0.02).float(); out=model(x); loss=loss_fn(out,y,w)
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if step%500==0 or step==args.steps:
            print("  step %4d loss %.4f %.0fs"%(step,loss.item(),time.time()-t0),flush=True)
    model.eval()
    with torch.no_grad():
        ev=evaluate(model,val40,"D",ZG,mask,L16,S,HI)
        late=evaluate(model,late3,"D",ZG,mask,L16,S,HI)
    print("VAL40[%s] iou %.3f prec %.3f rec %.3f er %.3f l1 %.4f | late3 iou %.3f er %.3f"%(args.tag,ev["iou"],ev["prec"],ev["rec"],ev["eratio"],ev["l1"],late["iou"],late["eratio"]),flush=True)
    per={}
    for k in ev12:
        hi=float(HI[k]); s=np.asarray(S[k],np.float32)
        y=np.clip(infer_full(model,k,"D",ZG,L16,S),0,None)
        l=np.clip(np.asarray(L16[k],np.float32),0,4.0); mm=np.asarray(mask[k])>0
        tgt=np.where(mm,l,0).astype(np.float32)
        per[k]=metrics_full(y,tgt,hi,s)
    res=dict(tag=args.tag,n=args.n,sampling=args.sampling,frames=[int(x) for x in sub],ev40=ev,late3=late,per=per)
    json.dump(res,open(r"D:/tmp/work/Z3_res_%s.json"%args.tag,"w"),indent=1,default=float)
    torch.save(model.state_dict(),r"D:/tmp/work/Z3_D_%s.pth"%args.tag)
    print("DONE[%s] ev12 mean IoU %.3f energy %.1f%% deep40 %.2f%% mult %.0f%% hair %.1f%%"%(
        args.tag,np.mean([per[k]["iou"] for k in ev12]),np.mean([per[k]["e"] for k in ev12]),
        np.mean([per[k]["deep40"] for k in ev12]),np.mean([per[k]["mult"] for k in ev12]),np.mean([per[k]["hair"] for k in ev12])),flush=True)
if __name__=="__main__": main()
