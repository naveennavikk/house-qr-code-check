"""Train the checks for plates glued on without nails (models/door_check/).

door.json: the plate is on a house door (not a shop shutter, counter or wall); both photos.
wall.json: there is a masonry wall beside the door (a plate belongs there, with nails), not only tin
sheets, wood or cloth; property photo. Pairs: training/data/house_eval/glued.pkl, labels by eye in
house_photo_labels.py. Cross-validates by street block, then saves the final fit. GPU, API server stopped.
"""
import sys,os,pickle,random,re,glob; sys.path[:0]=["training","."]; import numpy as np; from house_photo_labels import *
from train_under_construction import fit,score,DATA,pairs_in,qr_width; from concurrent.futures import ProcessPoolExecutor
def main():
    from house_checker import HouseDoorChecker
    h=HouseDoorChecker(); G=pickle.load(open("training/data/house_eval/glued.pkl","rb")); N=pickle.load(open("training/data/spot_eval/none.pkl","rb")); L="training/data/spot_eval/live/HPSBA-%s_%s.jpg"
    nw,w,sk=[{x//2 for x in z} for z in (DOOR_NOWALL,DOOR_WALL,DOOR_SKIP)]
    P=np.stack([np.concatenate([h.embed(a),h.embed(b)]) for _,a,b in G]).astype(np.float32); ids=[g[0] for g in G]
    live=[n[6:] for n,s,_ in N if s["flat"]>=.95 and os.path.exists(L%(n[6:],"HouseImage"))]; EL=np.stack([h.embed(L%(n,"HouseImage")) for n in live]).astype(np.float32)
    random.seed(4); acc=pairs_in([f for d in ("Accept","Acc","Accept-","accept--") for f in glob.glob(str(DATA/d/"*"))]); acc=random.sample(acc,500)
    with ProcessPoolExecutor(10) as ex: q=dict(ex.map(qr_width,sorted({f for p in acc for f in p}),chunksize=8))
    idn=lambda f: re.search(r"[A-Z]\d{3,7}",os.path.basename(f))[0]; gl=set(ids); acc=[(a if q[a]<=q[b] else b) for a,b in acc if idn(a) not in gl]; EA=np.stack([h.embed(f) for f in acc]).astype(np.float32)
    def cv(X,y,i):
        B=sorted({a[:-2] for a in i}); random.Random(2).shuffle(B); F={b:n%5 for n,b in enumerate(B)}; f=np.array([F[a[:-2]] for a in i]); s=np.zeros(len(y))
        for z in range(5): s[f==z]=score(X[f==z],fit(X[f!=z],y[f!=z]))
        return s
    u=[j for j in range(len(G)) if j not in sk]; yd=np.array([float(j in nw or j in w) for j in u],np.float32); Xd=P[u]; sd=cv(Xd,yd,[ids[j] for j in u])
    for t in (.3,.5,.7,.8,.9): print("door>=",t,"doors",int((sd[yd==1]>=t).sum()),int(yd.sum()),"shutters/shops",int((sd[yd==0]>=t).sum()),int((yd==0).sum()))
    dj=[j for j in u if j in nw or j in w]; Xw=np.concatenate([P[dj][:,512:],EL,EA]); yw=np.array([float(j in w) for j in dj]+[1.]*(len(EL)+len(EA)),np.float32); iw=[ids[j] for j in dj]+live+[idn(f) for f in acc]; sw=cv(Xw,yw,iw); n=len(dj)
    for t in (.2,.3,.5,.7,.8): print("wall>=",t,"no-wall doors",int((sw[:n][yw[:n]==0]>=t).sum()),int((yw[:n]==0).sum()),"wall doors",int((sw[:n][yw[:n]==1]>=t).sum()),int(yw[:n].sum()),"live nailed",int((sw[n:n+len(EL)]>=t).sum()),len(EL),"accepted",int((sw[n+len(EL):]>=t).sum()),len(EA))
    print("no-wall called wall",[(iw[j],round(float(sw[j]),2)) for j in range(n) if yw[j]==0 and sw[j]>=.5]); print("wall called none",[(iw[j],round(float(sw[j]),2)) for j in range(n) if yw[j]==1 and sw[j]<.5]); print("doors missed",[(ids[j],round(float(a),2)) for j,a,b in zip(u,sd,yd) if b and a<.5]); print("false doors",[(ids[j],round(float(a),2)) for j,a,b in zip(u,sd,yd) if not b and a>=.5]); print("live nailed low",[(iw[j],round(float(sw[j]),2)) for j in range(n,n+len(EL)) if sw[j]<.3])
    import json; os.makedirs("models/door_check",exist_ok=True)
    for name,X,y,t,ft in (("door",Xd,yd,.7,"concat(CLIP(reference), CLIP(property))"),("wall",Xw,yw,.5,"CLIP(property)")):
        a,b=fit(X,y); json.dump({"weights":a.tolist(),"bias":b,"threshold":t,"features":ft},open(f"models/door_check/{name}.json","w"))
    print("saved")
    pickle.dump((Xd,yd,Xw,yw),open("training/data/house_eval/door.pkl","wb"))
if __name__=="__main__": main()
