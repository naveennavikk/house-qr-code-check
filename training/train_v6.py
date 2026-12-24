"""Train inspector v6: YOLO26n + YOLO11n, continued from v4 on training/data/prepared_v6 (see add_accept_images.py)."""
import os,time
from ultralytics import YOLO
R="/home/rik/Downloads/QR-plate-match-and-inspect-with-C-main/"
for a in ("26n","11n"):
    for v in ("v6",):
        n=f"yolo{a}_{v}"; w=f"{R}training/runs/v6/{n}/weights"
        if os.path.exists(f"{R}training/runs/v6/{n}/DONE"): continue
        t=time.time(); last=w+"/last.pt"
        if os.path.exists(last): YOLO(last).train(resume=True)
        else: YOLO(f"{R}models/v4_backup/yolo{a}_cls_best.pt").train(data=f"{R}training/data/prepared_{v}",epochs=40,imgsz=224,batch=32,device=0,workers=8,patience=10,project=R+"training/runs/v6",name=n,exist_ok=True,plots=False,amp=False,seed=42,fliplr=0.0,verbose=False)
        open(f"{R}training/runs/v6/{n}/DONE","w").write("ok"); print("RESULT",n,round(time.time()-t),"s",flush=True)
