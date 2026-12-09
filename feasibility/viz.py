"""Shaded pictures of the voxel volumes from a few directions, side by side."""
import numpy as np, sys
from PIL import Image, ImageDraw
from scipy import ndimage
def render(occ, az, el, s=6):
    # orthographic: rotate voxel coordinates, z-buffer, shade by depth gradient
    idx = np.argwhere(occ & ~ndimage.binary_erosion(occ)).astype(float); idx -= np.array(occ.shape) / 2
    a, e = np.radians(az), np.radians(el)
    r = np.array([np.cos(a), np.sin(a), 0]); c = np.array([np.sin(a)*np.cos(e), -np.cos(a)*np.cos(e), np.sin(e)]); u = np.cross(c, r)
    x = idx @ r; y = -(idx @ u); z = idx @ c
    W = int(max(occ.shape) * 1.3); img = np.full((W, W), -1e9)
    xi = (x + W/2).astype(int); yi = (y + W/2).astype(int)
    np.maximum.at(img, (yi, xi), z)
    m = img > -1e8; d = np.where(m, img, np.nan)
    gy, gx = np.gradient(np.nan_to_num(d, nan=np.nanmin(d)))
    shade = np.clip(0.75 + 0.12*gx - 0.12*gy, 0.2, 1) * np.where(m, 1, 0)
    out = (shade * 230).astype(np.uint8); out[~m] = 40
    im = Image.fromarray(out)
    ys, xs = np.where(m); return im.crop((xs.min()-3, ys.min()-3, xs.max()+4, ys.max()+4)).resize(((xs.max()-xs.min()+7)*s//3, (ys.max()-ys.min()+7)*s//3), Image.NEAREST)
j = int(sys.argv[1]) if len(sys.argv) > 1 else 0
H = np.load(f'hull_pose{j}.npz')
views = [(0, 26.65, 'game view az0'), (45, 26.65, 'game az45'), (90, 0, 'side, level'), (22, 60, 'from above 60°'), (200, -20, 'from below')]
rows = [('true shape', H['solid']), ('from 8 sprites', H['sprites']), ('from 8 perfect renders', H['gt8'])]
tiles = [[render(v, az, el) for az, el, _ in views] for _, v in rows]
cw = max(t.width for r in tiles for t in r) + 10; ch = max(t.height for r in tiles for t in r) + 24
W = Image.new('L', (130 + cw * len(views), ch * len(rows) + 20), 25); D = ImageDraw.Draw(W)
for i, (_, _, n) in enumerate(views): D.text((130 + i*cw, 4), n, fill=220)
for r, (name, _) in enumerate(rows):
    D.text((6, 20 + r*ch + ch//2), name, fill=220)
    for i, t in enumerate(tiles[r]): W.paste(t, (130 + i*cw, 20 + r*ch))
W.save(f'viz_pose{j}.png'); print('saved', W.size)
