exec(open('match3.py').read().split('# 1)')[0])
def nfor(k,j): return 10*k+1+((j+1)%9)
best=None
for sx in np.arange(1.20,1.36,0.02):
  for sy in [0.99,1.01,1.03,1.05]:
    v=np.mean([best_iou(rmask(nfor(k,j),sx,sy),S[((3+k)%8,j)]) for k in (0,2,4,6) for j in range(0,9,2)])
    if not best or v>best[0]: best=(v,sx,sy)
print('fit sx=%.2f sy=%.2f'%best[1:])
sx,sy=best[1:]; allv=[]
for k in range(8):
    d=(3+k)%8; v=[best_iou(rmask(nfor(k,j),sx,sy),S[(d,j)]) for j in range(9)]; allv+=v
    wrong=np.mean([best_iou(rmask(nfor(k,j),sx,sy),S[((d+4)%8,j)]) for j in range(9)])
    print(f'az{45*k:3d} -> dir {d}: IoU mean {np.mean(v):.3f} min {min(v):.3f}   (opposite dir {wrong:.3f})')
print('overall', np.mean(allv))
