"""Cache straightened ID strips: strips/<group>/<house>__<name>.png"""
import sys,os,glob,re,random,hashlib; R="/home/rik/Downloads/QR-plate-match-and-inspect-with-C-main"; sys.path.insert(0,R); os.chdir(R)
import numpy as np,cv2; from PIL import Image,ImageOps
from concurrent.futures import ThreadPoolExecutor
from matcher import HybridImageMatcher as M
import plate_id as P
cv2.setNumThreads(1); mm=M(device="cuda:0"); O=R+"/training/data/id_check/strips/"
I="/home/rik/Downloads/Images for qr plate and qr plate house/"; D="/home/rik/Downloads/house qr plate images/"
ID=re.compile(r"HPSBA[-_ ]*([A-Z]\d{3,7})"); ext=(".jpg",".jpeg",".jfif",".png")
def files(d): return sorted(p for p in glob.glob(glob.escape(d)+"/**/*",recursive=True) if p.lower().endswith(ext) and "house" not in os.path.basename(p).lower())
def go(g,ps):
    os.makedirs(O+g,exist_ok=True); seen=set()
    def f(p):
        try:
            im=ImageOps.exif_transpose(Image.open(p)).convert("RGB"); h=hashlib.md5(im.tobytes()).hexdigest()
            if h in seen: return 0
            seen.add(h); b=P.qr_box(mm,im)
            if b is None or (b[2]-b[0])<.1*im.width: return 0
            m=ID.search(os.path.basename(p).upper()); s=P.id_strip(im,b)
            Image.fromarray(s).save(f"{O}{g}/{m[1] if m else h[:8]}__{h[:6]}_{(b[2]-b[0])}.png"); return 1
        except Exception as x: print("ERR",p,x); return 0
    with ThreadPoolExecutor(10) as e: print(g,len(ps),"->",sum(e.map(f,ps)),flush=True)
go("scratched",files(D+"scrach house id(Write House id number on plate)")+glob.glob(I+"Ahilyanagar/Ahilyanagar/write house*/*")+glob.glob(I+"Rejection plate photos 1/WRITE HOUSE*/*I846326*"))
go("live",glob.glob("training/data/faint_plate_eval/nov/*_QRCodeImage.jpg")+glob.glob("training/data/faint_plate_eval/live/*_QRCodeImage.jpg"))
random.seed(3)
a=files(I+"accepted images for house plates"); random.shuffle(a); go("accepted",a[:1300])
a=files(I+"Accept"); random.shuffle(a); go("accept2",a[:300])
for g,d in (("nails_ok",D+"Approved nails"),("gap",D+"Gap Between Plate and wall"),("nailbar",D+"Nail on barcode"),("damage",D+"DAMAGE PLATES")): go(g,files(d))
for d in sorted(glob.glob(I+"Rejection plate photos 1/*/")+glob.glob(I+"rejection rules data train/*/")):
    n=os.path.basename(d.rstrip("/")); 
    if "WRITE HOUSE" in n.upper(): continue
    a=files(d); random.shuffle(a); go("rej_"+re.sub(r"\W+","_",n.lower()),a[:160])
