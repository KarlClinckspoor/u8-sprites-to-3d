"""Re-project the true mesh with u8cam and compare with the sprites; find each view's offset."""
import numpy as np, json, sys
from PIL import Image
from u8cam import *
E='../export/shape_0001'; G=np.load(sys.argv[1])
meta=json.load(open(f'{E}/shape.json')); hx0,hy0=meta['canvas']['hotspotX'],meta['canvas']['hotspotY']
def sprite(d,j): return np.array(Image.open(f'{E}/views/00_walk/d{d}_s{j:02d}.png'))[...,3]>0
out={}
for j in range(9):
    T=G[f'pose{j}']
    for k in range(8):
        d=dir_for_view(k); S=sprite(d,j)
        # coarse: put the ground point (0.84,-0.16,-0.7)... use mesh centroid of bbox, align bbox centres
        P=project(T.reshape(-1,3),k)
        best=(0,0,0)
        ys,xs=np.where(S); cx=(xs.min()+xs.max())/2; cy=(ys.min()+ys.max())/2
        bx=(P[:,0].min()+P[:,0].max())/2; by=(P[:,1].min()+P[:,1].max())/2
        for dy in np.arange(-2,2.01,0.5):
            for dx in np.arange(-2,2.01,0.5):
                ox,oy=cx-bx+dx, cy-by+dy
                M=raster_tris(T,k,S.shape,ox,oy)
                v=(M&S).sum()/(M|S).sum()
                if v>best[0]: best=(v,ox,oy)
        out[(j,k)]=best
    print('pose',j,'IoU per view',' '.join(f'{out[(j,k)][0]:.3f}' for k in range(8)),flush=True)
iou=[v[0] for v in out.values()]; print('mean IoU',np.mean(iou))
json.dump({f'{j},{k}':v for (j,k),v in out.items()},open('offsets.json','w'))
