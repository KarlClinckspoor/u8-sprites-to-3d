import numpy as np, json
from PIL import Image, ImageDraw
from u8cam import *; from outline import *
G=np.load('gt.npz'); OFF=json.load(open('offsets.json'))
def coverage(T,k,shape,ox,oy,ss=8):
    h,w=shape; p=project(T,k,ox,oy)*ss
    im=Image.new('L',(w*ss,h*ss),0); dr=ImageDraw.Draw(im)
    for t in p: dr.polygon([tuple(v) for v in t],fill=255)
    return np.asarray(im,float).reshape(h,ss,w,ss).mean((1,3))/255
res={}
for j in [0,2,4,6]:
  for k in range(8):
    im=load(dir_for_view(k),j); raw=im[...,3]>0; strip=mask(im)
    ox,oy=OFF[f'{j},{k}'][1:]
    covs={(dx,dy):coverage(G[f'pose{j}'],k,raw.shape,ox+dx,oy+dy) for dx in (-0.5,0,0.5) for dy in (-0.5,0,0.5)}
    for t in [0.02,0.15,0.3,0.5,0.7]:
      for nm,m in [('raw',raw),('stripped',strip)]:
        b=max(((c>t)&m).sum()/((c>t)|m).sum() for c in covs.values())
        res.setdefault((t,nm),[]).append(b)
for (t,nm),v in sorted(res.items()): print(f'coverage>{t:.2f} vs {nm:8s}: IoU {np.mean(v):.3f}')
