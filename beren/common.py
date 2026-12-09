"""Shared pieces for building Beren (shape 192) from his sprites with the Avatar's calibrated
camera (../feasibility/u8cam.py)."""
import sys, json, numpy as np
sys.path.insert(0, '../feasibility')
from PIL import Image
from scipy import ndimage
from u8cam import *

SHAPE = 192
E = f'../export/shape_{SHAPE:04d}'
META = json.load(open(f'{E}/shape.json'))
HOT = np.array([META['canvas']['hotspotX'], META['canvas']['hotspotY']], float)
ACTS = {a['action']: f"{a['action']:02d}_{a['name']}" for a in META['actions']}

def sprite(act, d, j=0):
    return np.array(Image.open(f'{E}/views/{ACTS[act]}/d{d}_s{j:02d}.png')).astype(int)

def views(act, j=0):
    """The 8 views of a pose, by camera index k (u8cam), as RGBA arrays."""
    return {k: sprite(act, dir_for_view(k), j) for k in range(8)}

def hull(ims, vox=0.02, lo=(-1.0, -1.0, -0.6), hi=(1.0, 1.0, 3.4)):
    """Visual hull, registered by the hot spot (the world origin projects onto it)."""
    ax = [np.arange(lo[i], hi[i], vox) + vox / 2 for i in range(3)]
    C = np.stack(np.meshgrid(*ax, indexing='ij'), -1); occ = np.ones(C.shape[:3], bool)
    for k, im in ims.items():
        m = im[..., 3] > 0; p = project(C, k) + HOT
        xi = np.floor(p[..., 0]).astype(int); yi = np.floor(p[..., 1]).astype(int)
        ok = (xi >= 0) & (yi >= 0) & (xi < m.shape[1]) & (yi < m.shape[0])
        hit = np.zeros_like(occ); hit[ok] = m[yi[ok], xi[ok]]; occ &= hit
    return occ, np.array(lo), vox

def colour_vertices(V, N, ims, depth_ref, tol=0.06):
    """Colour each vertex from the views that see it, weighted by how squarely they see it.
    depth_ref: points (the mesh's own vertices) used for the z-buffer visibility test."""
    acc = np.zeros((len(V), 3)); wsum = np.zeros(len(V))
    for k, im in ims.items():
        _, _, c = axes(k)
        p = project(V, k) + HOT; xi = np.floor(p[:, 0]).astype(int); yi = np.floor(p[:, 1]).astype(int)
        h, w = im.shape[:2]; ok = (xi >= 0) & (yi >= 0) & (xi < w) & (yi < h)
        d = V @ c; zb = np.full((h, w), -1e9)
        q = project(depth_ref, k) + HOT; qx = np.floor(q[:, 0]).astype(int); qy = np.floor(q[:, 1]).astype(int)
        qok = (qx >= 0) & (qy >= 0) & (qx < w) & (qy < h); np.maximum.at(zb, (qy[qok], qx[qok]), (depth_ref @ c)[qok])
        vis = ok.copy(); vis[ok] &= d[ok] >= zb[yi[ok], xi[ok]] - tol
        rgb = np.zeros((len(V), 4)); rgb[vis] = im[yi[vis], xi[vis]]
        vis &= rgb[:, 3] > 0
        wt = np.clip(N @ c, 0, None) ** 2 * vis
        wt *= np.where(rgb[:, :3].max(1) > 0, 1.0, 0.05)        # the black outline only as a last resort
        acc += wt[:, None] * rgb[:, :3]; wsum += wt
    col = acc / np.maximum(wsum, 1e-9)[:, None]
    return col, wsum > 0

def write_ply(path, V, F, col):
    with open(path, 'w') as f:
        f.write(f'ply\nformat ascii 1.0\nelement vertex {len(V)}\nproperty float x\nproperty float y\nproperty float z\n'
                'property uchar red\nproperty uchar green\nproperty uchar blue\n'
                f'element face {len(F)}\nproperty list uchar int vertex_indices\nend_header\n')
        for v, c in zip(V, np.clip(col, 0, 255).astype(int)): f.write(f'{v[0]:.4f} {v[1]:.4f} {v[2]:.4f} {c[0]} {c[1]} {c[2]}\n')
        for t in F: f.write(f'3 {t[0]} {t[1]} {t[2]}\n')
