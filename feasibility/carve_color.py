"""Step 1b: photo-consistency (space) carving of the sprite hull.

The lights in Origin's scene hang off the camera rig, so shading changes with the view: compare
chromaticity (r, g, b)/(r+g+b) only, and only for pixels bright enough to have one. A surface voxel
is seen by view k when nothing in the current volume lies in front of it at its pixel (within TOL).
Voxels seen by >= 2 views whose colours spread more than TAU are carved; repeat until stable."""
import numpy as np, json, sys
from scipy import ndimage
from u8cam import *; from outline import load
from hull import grid, carve, gt_solid, scores, sprite, OFF, G, VOX

def chroma(im):
    rgb = im[..., :3].astype(float); s = rgb.sum(-1)
    ok = (im[..., 3] > 0) & (s > 90)          # dark pixels (outline, deep shadow) cast no vote
    return rgb / np.maximum(s, 1)[..., None], ok

def visible(occ, C, k, ox, oy, shape, tol=1.5 * VOX):
    idx = np.argwhere(occ); P = C[tuple(idx.T)]
    p = project(P, k, ox, oy); xi = np.floor(p[:, 0]).astype(int); yi = np.floor(p[:, 1]).astype(int)
    _, _, c = axes(k); depth = P @ c
    ok = (xi >= 0) & (yi >= 0) & (xi < shape[1]) & (yi < shape[0])
    zb = np.full(shape, -1e9); np.maximum.at(zb, (yi[ok], xi[ok]), depth[ok])
    vis = ok.copy(); vis[ok] = depth[ok] >= zb[yi[ok], xi[ok]] - tol
    return idx, vis, xi, yi

def color_carve(occ, C, ims, offs, tau, iters=30):
    occ = occ.copy()
    for it in range(iters):
        surf = occ & ~ndimage.binary_erosion(occ)
        n = np.zeros(occ.shape, int); lo = np.full(occ.shape + (3,), 9.0); hi = np.full(occ.shape + (3,), -9.0)
        for k, im in ims.items():
            ch, okc = chroma(im)
            idx, vis, xi, yi = visible(occ, C, k, *offs[k], im.shape[:2])
            sel = vis & surf[tuple(idx.T)]
            sel[sel] &= okc[yi[sel], xi[sel]]
            ii = tuple(idx[sel].T); col = ch[yi[sel], xi[sel]]
            n[ii] += 1; lo[ii] = np.minimum(lo[ii], col); hi[ii] = np.maximum(hi[ii], col)
        spread = np.where(n >= 2, (hi - lo).max(-1), 0)
        bad = surf & (spread > tau)
        if not bad.any(): break
        occ &= ~bad
    return occ, it

if __name__ == '__main__':
    poses = [int(x) for x in sys.argv[1:]] or [0, 4]
    for j in poses:
        T = G[f'pose{j}']; C, lo = grid(T)
        ims = {k: load(dir_for_view(k), j) for k in range(8)}
        offs = {k: OFF[f'{j},{k}'][1:] for k in range(8)}
        H0 = carve(C, {k: ims[k][..., 3] > 0 for k in range(8)}, offs, range(8))
        S = gt_solid(T, C, lo)
        s = scores(H0, S); print(f"pose {j} hull      : vol x{s['volume_ratio']:.2f} IoU {s['iou']:.3f} compl {s['completeness']:.3f} excess {s['excess_mean_px']:.2f}px", flush=True)
        for tau in [0.20, 0.12, 0.08, 0.05]:
            H, it = color_carve(H0, C, ims, offs, tau)
            s = scores(H, S)
            print(f"pose {j} tau {tau:.2f} : vol x{s['volume_ratio']:.2f} IoU {s['iou']:.3f} compl {s['completeness']:.3f} excess {s['excess_mean_px']:.2f}px  ({it+1} passes)", flush=True)
            np.savez_compressed(f'color_pose{j}_tau{int(tau*100):02d}.npz', occ=H, solid=S)
