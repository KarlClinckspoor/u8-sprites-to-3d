import numpy as np
from PIL import Image
E='../../export/shape_0001'   # run from feasibility/blender, renders in ./r80c (render80.py)
hi={n:Image.fromarray(np.array(Image.open(f'r80c/n{n:02d}.png'))[...,3]) for n in range(80)}
def rmask(n,sx,sy): return np.array(hi[n].resize((int(round(128*sx)),int(round(128*sy))),Image.BOX))>127
S={(d,s):np.array(Image.open(f'{E}/views/00_walk/d{d}_s{s:02d}.png'))[...,3]>0 for d in range(8) for s in range(9)}
def crop(m): ys,xs=np.where(m); return m[ys.min():ys.max()+1, xs.min():xs.max()+1]
def best_iou(a,b,r=3):
    a=crop(a); b=crop(b); H=max(a.shape[0],b.shape[0])+2*r; W=max(a.shape[1],b.shape[1])+2*r
    A=np.zeros((H,W),bool); A[r:r+a.shape[0], r:r+a.shape[1]]=a; best=0
    for dy in range(-r,r+1):
      for dx in range(-r,r+1):
        y0=r+dy; x0=r+dx
        if y0<0 or x0<0 or y0+b.shape[0]>H or x0+b.shape[1]>W: continue
        B=np.zeros((H,W),bool); B[y0:y0+b.shape[0], x0:x0+b.shape[1]]=b
        best=max(best,(A&B).sum()/(A|B).sum())
    return best
# 1) scale fit on az0<->d3 and az180<->d7
best=None
for sx in np.arange(1.18,1.40,0.03):
  for sy in [0.97,1.0,1.03]:
    v=np.mean([best_iou(rmask(10*k+1+i,sx,sy),S[(d,i)]) for k,d in [(0,3),(4,7)] for i in range(9)])
    if not best or v>best[0]: best=(v,sx,sy)
print('scale fit', best)
_,sx,sy=best
R={n:rmask(n,sx,sy) for n in range(80)}
for k in range(8):
    row=sorted(((np.mean([best_iou(R[10*k+1+i], S[(d,i)][:, ::-1] if f else S[(d,i)]) for i in range(9)]),d,f) for d in range(8) for f in (0,1)),reverse=True)
    print(f'az{45*k:3d}: '+'  '.join(f"d{d}{'m' if f else ' '} {v:.3f}" for v,d,f in row[:4]))
print('per-direction horizontal scale, mapping d=(3+k)%8')
for k in range(8):
    d=(3+k)%8; out=[]
    for sxx in [0.95,1.0,1.05,1.1,1.15,1.2,1.27,1.33]:
        out.append((np.mean([best_iou(rmask(10*k+1+i,sxx,sy),S[(d,i)]) for i in range(9)]),sxx))
    print(f'az{45*k:3d} d{d}: '+' '.join(f'{s:.2f}:{v:.3f}' for v,s in out))
