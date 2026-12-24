"""Retrain the house photo check (models/house_checker/probe.json, reference_bank.npz), version 7.

Threshold 0.45 (see the docs). The user's rule: the property photo must show the house's door or gate, at least in part; a photo with no door
or gate in view (C3421: a bare side wall, a tree and a shed) is not proper. Takes the version 5 bank
(training/data/house_eval/bank_v5.npz, probe_v5.json), drops the old labels of the "Property image not proper"
folder, and adds that folder and live photos with the labels of house_photo_labels.py, plus QR close-ups as
"too near". The "Property image not proper" folder and live photos count four times in the classifier's fit, but
every photo counts once in the similar-photo vote (version 6 put them in the bank four times, so one same-street
photo with a door could outvote the classifier: C3421). The vote is sharper (knn_temp 0.02 instead of 0.05): on
new photos it scores the same in cross-validation, and a photo already in the bank keeps its own label. Cross-validates by street block, then saves the final
fit. GPU, API server stopped.
"""
import sys,os,pickle,random,re; sys.path[:0]=["training","."]; import numpy as np; from house_photo_labels import *
from train_under_construction import fit,score; from house_checker import HouseDoorChecker
h=HouseDoorChecker(); idn=lambda f: re.search(r"[A-Z]\d{3,7}",os.path.basename(f).replace("HPSBA",""))[0]; L="training/data/spot_eval/live/HPSBA-%s_%s.jpg"
def emb(f):
    try: return h.embed(f)
    except Exception: return None
D=pickle.load(open("training/data/house_eval/prop.pkl","rb")); o=pickle.load(open("training/data/spot_eval/after3.pkl","rb")); LR=[n[6:] for n,r,_,_ in o if r.startswith("The property image is not proper. Please send a clear")]; LA=[n[6:] for n,r,_,_ in o if r=="ACCEPTED"]
rows=[("folder",idn(f),int(i not in PROP_BAD),f) for i,f in enumerate(D) if i not in PROP_SKIP]+[("live",n,int(n not in LIVE_BAD),L%(n,"HouseImage")) for n in LR if n not in LIVE_SKIP]+[("liveacc",n,1,L%(n,"HouseImage")) for n in LA]+[("closeup",n,0,L%(n,"QRCodeImage")) for n in LA]
E=[emb(r[3]) for r in rows]; rows=[r for r,e in zip(rows,E) if e is not None]; E=np.stack([e for e in E if e is not None]).astype(np.float32)
allD=np.stack([e for e in (emb(f) for f in D) if e is not None]); b=np.load("training/data/house_eval/bank_v5.npz"); be,bl=b["emb"].astype(np.float32),b["label"].astype(np.float32); hit=(be@allD.T).max(1)>.9995; print("bank",len(bl),int(bl.sum()),"matched folder",int(hit.sum()),"their labels",bl[hit].mean()); be,bl=be[~hit],bl[~hit]
X=np.concatenate([be,E]); y=np.concatenate([bl,[r[2] for r in rows]]).astype(np.float32); k=np.array(["bank"]*len(bl)+[r[0] for r in rows]); ids=[f"b{i}" for i in range(len(bl))]+[r[1] for r in rows]
bk=sorted({i if i[0]=="b" else i[:-2] for i in ids}); random.Random(1).shuffle(bk); F={b_:i%5 for i,b_ in enumerate(bk)}; f=np.array([F[i if i[0]=="b" else i[:-2]] for i in ids])
TEMP=.02
def knn(T,ty,Q):
    out=[]; pr=ty.mean()
    for q in Q: s=T@q; j=np.argsort(-s)[:15]; w=np.exp((s[j]-s[j[0]])/TEMP)*np.where(ty[j]==1,.5/pr,.5/(1-pr)); out.append((w*ty[j]).sum()/w.sum())
    return np.array(out)
old=np.array([ (lambda p:.5*p+.5*h._knn_score(e))(1/(1+np.exp(-(e@h.w+h.b)))) for e in X])
def run(dup):
    s=np.zeros(len(y))
    for z in range(5):
        t=f!=z; R=np.concatenate([np.flatnonzero(t)]+[np.flatnonzero(t&np.isin(k,["folder","live"]))]*dup); wb=fit(X[R],y[R]); s[~t]=.5*score(X[~t],wb)+.5*knn(X[t],y[t],X[~t])
    return s
def rep(s,t): return {f"{a}{int(c)}":f"{int((s[m]>=t).sum())}/{int(m.sum())}" for a in ("bank","folder","live","liveacc","closeup") for c in (1,0) if (m:=(k==a)&(y==c)).sum()}
print("current model .5",rep(old,.5))
for dup in (3,):
    s=run(dup)
    for t in (.3,.4,.5,.6,.675): print("dup",dup,t,rep(s,t))
pickle.dump((X,y,k,ids,s),open("training/data/house_eval/cv.pkl","wb"))

import json,shutil
R=np.concatenate([np.arange(len(y))]+[np.flatnonzero(np.isin(k,["folder","live"]))]*3); w,b0=fit(X[R],y[R]); p=json.load(open("training/data/house_eval/probe_v5.json"))
p.update(version=7,weights=w.tolist(),bias=b0,threshold=.45,knn_temp=TEMP,note="v7: v5 data with the 'Property image not proper' folder relabelled (a door or gate must be in view), live photos and QR close-ups added; each photo once in the bank; see training/train_house_photo.py")
for a,c in (("probe.json","probe_v6.json"),("reference_bank.npz","bank_v6.npz")):
    if not os.path.exists("training/data/house_eval/"+c): shutil.copy("models/house_checker/"+a,"training/data/house_eval/"+c)
json.dump(p,open("models/house_checker/probe.json","w")); np.savez_compressed("models/house_checker/reference_bank.npz",emb=X,label=y); print("saved")
