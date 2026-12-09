"""Feasibility of sprites -> 3D: visual hulls of the walk poses from the 8 game sprites, scored
against the true mesh (U8Avatar.fbx). See README.md for what each number means."""
import numpy as np, json, sys
from PIL import Image, ImageDraw
from scipy import ndimage
from u8cam import *

E = '../export/shape_0001'
G = np.load('gt.npz'); OFF = json.load(open('offsets.json'))
meta = json.load(open(f'{E}/shape.json')); HOT = np.array([meta['canvas']['hotspotX'], meta['canvas']['hotspotY']], float)
VOX = 0.02

def sprite(d, j): return np.array(Image.open(f'{E}/views/00_walk/d{d}_s{j:02d}.png'))[..., 3] > 0

def grid(T, margin=0.15):
    P = T.reshape(-1, 3); lo = P.min(0) - margin; hi = P.max(0) + margin
    axes_ = [np.arange(lo[i], hi[i], VOX) + VOX / 2 for i in range(3)]
    X, Y, Z = np.meshgrid(*axes_, indexing='ij')
    return np.stack([X, Y, Z], -1), lo

def carve(C, masks, offs, views):
    occ = np.ones(C.shape[:3], bool)
    for k in views:
        M = masks[k]; ox, oy = offs[k]
        p = project(C, k, ox, oy); xi = np.floor(p[..., 0]).astype(int); yi = np.floor(p[..., 1]).astype(int)
        inside = (xi >= 0) & (yi >= 0) & (xi < M.shape[1]) & (yi < M.shape[0])
        hit = np.zeros_like(occ); hit[inside] = M[yi[inside], xi[inside]]
        occ &= hit
    return occ

def hull_reproject(occ, C, k, shape, ox, oy):
    P = project(C[occ], k, ox, oy)
    m = np.zeros(shape, bool)
    # splat voxel footprints (a voxel is ~0.5 px across): mark the 2x2 neighbourhood of subsamples
    for dx in (-VOX / 2, VOX / 2):
        for dz in (-VOX / 2, VOX / 2):
            q = project(C[occ] + np.array([dx, dx, dz]) * 0.7, k, ox, oy)
            xi = np.floor(q[:, 0]).astype(int); yi = np.floor(q[:, 1]).astype(int)
            ok = (xi >= 0) & (yi >= 0) & (xi < shape[1]) & (yi < shape[0]); m[yi[ok], xi[ok]] = True
    return m

def gt_solid(T, C, lo, nviews=60):
    """The true shape as voxels: the hull of the mesh from 60 directions over the whole sphere at
    0.005 units a pixel (so it misses only concavities no direction sees into)."""
    occ = np.ones(C.shape[:3], bool); s = 0.005
    g = (1 + 5 ** 0.5) / 2
    for i in range(nviews):
        z = 1 - 2 * (i + 0.5) / nviews; rr = np.sqrt(1 - z * z); th = 2 * np.pi * i / g
        v = np.array([rr * np.cos(th), rr * np.sin(th), z])
        a = np.cross(v, [0, 0, 1] if abs(z) < 0.9 else [1, 0, 0]); a /= np.linalg.norm(a); b = np.cross(v, a)
        P = T.reshape(-1, 3); pa, pb = P @ a, P @ b; amin, bmin = pa.min() - 0.05, pb.min() - 0.05
        W = int((pa.max() - amin + 0.05) / s) + 1; H = int((pb.max() - bmin + 0.05) / s) + 1
        im = Image.new('L', (W, H), 0); dr = ImageDraw.Draw(im)
        q = np.stack([(T @ a - amin) / s, (T @ b - bmin) / s], -1)
        for t in q: dr.polygon([tuple(x) for x in t], fill=255)
        M = np.asarray(im) > 0
        ca = np.floor((C @ a - amin) / s).astype(int); cb = np.floor((C @ b - bmin) / s).astype(int)
        ok = (ca >= 0) & (cb >= 0) & (ca < W) & (cb < H)
        hit = np.zeros_like(occ); hit[ok] = M[cb[ok], ca[ok]]; occ &= hit
    return occ

def scores(H, S):
    inter = (H & S).sum(); dist_out = ndimage.distance_transform_edt(~S) * VOX
    surf = H & ~ndimage.binary_erosion(H)
    return dict(volume_ratio=H.sum() / S.sum(), iou=inter / (H | S).sum(), completeness=inter / S.sum(),
                excess_mean_px=float(dist_out[surf].mean() / HX), excess_p95_px=float(np.percentile(dist_out[surf], 95) / HX))

def iou(a, b): return (a & b).sum() / (a | b).sum()

if __name__ == '__main__':
    poses = [int(x) for x in sys.argv[1:]] or list(range(9))
    report = {}
    for j in poses:
        T = G[f'pose{j}']; C, lo = grid(T)
        masks = {k: sprite(dir_for_view(k), j) for k in range(8)}
        oracle = {k: OFF[f'{j},{k}'][1:] for k in range(8)}
        # hotspot registration: solve the 3D point A that the hotspot is, from the oracle offsets
        Arows, brows = [], []
        for k in range(8):
            r, u, _ = axes(k); ox, oy = oracle[k]
            Arows += [r / HX, -u / HY]; brows += [HOT[0] - ox, HOT[1] - oy]
        A, *_ = np.linalg.lstsq(np.array(Arows), np.array(brows), rcond=None)
        resid = np.array(Arows) @ A - np.array(brows)
        hot = {k: tuple(HOT - project(A, k)) for k in range(8)}   # same A for all views
        gtm = {k: raster_tris(T, k, masks[k].shape, *oracle[k]) for k in range(8)}
        S = gt_solid(T, C, lo)
        Hs = carve(C, masks, oracle, range(8)); Hh = carve(C, masks, hot, range(8)); Hg = carve(C, gtm, oracle, range(8))
        held = []
        for k in range(8):
            Hk = carve(C, masks, oracle, [v for v in range(8) if v != k])
            held.append(iou(hull_reproject(Hk, C, k, masks[k].shape, *oracle[k]), masks[k]))
        rep = dict(hotspot_point=A.round(3).tolist(), hotspot_resid_px=np.abs(resid).round(2).tolist(),
                   sprites_oracle=scores(Hs, S), sprites_hotspot=scores(Hh, S), gt_renders_8views=scores(Hg, S),
                   heldout_iou=np.round(held, 3).tolist(), heldout_mean=float(np.mean(held)),
                   model_vs_sprite_iou=float(np.mean([OFF[f'{j},{k}'][0] for k in range(8)])))
        report[j] = rep
        print(f'pose {j}: hotspot resid max {np.abs(resid).max():.2f}px | ' + ' | '.join(
            f"{n}: vol x{rep[n]['volume_ratio']:.2f} IoU {rep[n]['iou']:.2f} compl {rep[n]['completeness']:.2f} excess {rep[n]['excess_mean_px']:.2f}px"
            for n in ['sprites_oracle', 'sprites_hotspot', 'gt_renders_8views']) + f" | held-out IoU {rep['heldout_mean']:.3f}", flush=True)
        np.savez_compressed(f'hull_pose{j}.npz', sprites=Hs, hotspot=Hh, gt8=Hg, solid=S, lo=lo, vox=VOX)
    json.dump(report, open('hull_report.json', 'w'), indent=1)
