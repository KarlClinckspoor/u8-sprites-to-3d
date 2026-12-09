"""Colour the fitted template from Beren's sprites, write meshes, and draw it the way the game
would (u8cam at sprite size) next to his real sprites.

Colour: each vertex, in its part's frame, gathers the sprite colour from every fitted step and
view that sees it (weighted by how squarely), so all the steps vote. Unseen vertices take the
nearest seen colour of the same part."""
import numpy as np, json
from PIL import Image, ImageDraw
from scipy.spatial import cKDTree
import template_fit as T
from common import *

fit = np.load('beren_fit.npz'); s = fit['s']; xs = fit['xs']; picks = fit['picks']; steps = fit['steps']
F = T.F; F.pose_world(F.mean_pose(), np.zeros(6 + 3 * len(F.JI)))

# the template's full mesh, part by part (local coordinates)
parts = sorted(T.TRIS); Vl, own, Fc = [], [], []
for i in parts:
    t = T.TRIS[i].reshape(-1, 3); base = sum(len(v) for v in Vl)
    Vl.append(t); own.append(np.full(len(t), i)); Fc.append(np.arange(len(t)).reshape(-1, 3) + base)
Vl = np.concatenate(Vl); own = np.concatenate(own); Fc = np.concatenate(Fc)

def posed(L0, x):
    return T.world_pts(T.pose_world(L0, x, s), s, Vl, own)

def normals(V):
    n = np.zeros_like(V); fn = np.cross(V[Fc[:, 1]] - V[Fc[:, 0]], V[Fc[:, 2]] - V[Fc[:, 0]])
    for c in range(3): np.add.at(n, Fc[:, c], fn)
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)

acc = np.zeros((len(Vl), 3)); wsum = np.zeros(len(Vl))
for j, x, c in zip(steps, xs, picks):
    L0 = F.local(F.walk_frame(int(c))); V = posed(L0, x); N = normals(V)
    # the template's parts are separate shells: a normal can face inward; flip those pointing at the part's centre
    for i in parts:
        m = own == i; ctr = V[m].mean(0); flip = ((V[m] - ctr) * N[m]).sum(1) < 0; N[np.where(m)[0][flip]] *= -1
    ref = np.concatenate([V, T.world_pts(T.pose_world(L0, x, s), s)])
    col, seen = colour_vertices(V, N, views(0, int(j)), ref, tol=0.05)
    w = seen.astype(float); acc += col * w[:, None]; wsum += w
seen = wsum > 0; col = acc / np.maximum(wsum, 1e-9)[:, None]
for i in parts:
    m = own == i; ms, mu = m & seen, m & ~seen
    if ms.any() and mu.any():
        _, nn = cKDTree(Vl[ms]).query(Vl[mu]); col[mu] = col[ms][nn]
    elif mu.any(): col[mu] = col[seen].mean(0)
print(f'vertices {len(Vl)}  seen {seen.mean():.1%}')

# meshes: the first fitted pose, and Beren in the Avatar's average walk pose
L0 = F.local(F.walk_frame(int(picks[0]))); write_ply('beren_template_step0.ply', posed(L0, xs[0]), Fc, col)
Lm = F.mean_pose(); write_ply('beren_template_mean.ply', posed(Lm, np.r_[xs[0][:3], np.zeros(len(xs[0]) - 3)]), Fc, col)

# drawn by the game camera (painter's algorithm, flat colour per triangle) beside the sprites
def draw(V, k, shape):
    h, w = shape; ss = 4; im = Image.new('RGBA', (w * ss, h * ss), (0, 0, 0, 0)); dr = ImageDraw.Draw(im)
    p = (project(V, k) + HOT) * ss; _, _, c = axes(k); depth = (V @ c)[Fc].mean(1)
    tc = col[Fc].mean(1).astype(int)
    for t in np.argsort(depth): dr.polygon([tuple(q) for q in p[Fc[t]]], fill=tuple(tc[t]) + (255,))
    return im.resize((w, h), Image.BOX)
rows = []
for j, x, c in zip(steps, xs, picks):
    L0 = F.local(F.walk_frame(int(c))); V = posed(L0, x); ims = views(0, int(j))
    rows.append([Image.fromarray(ims[k].astype(np.uint8)) for k in range(8)])
    rows.append([draw(V, k, ims[k].shape[:2]) for k in range(8)])
cw, ch = rows[0][0].size; S = 3
W = Image.new('RGBA', (8 * cw * S, len(rows) * ch * S), (45, 45, 55, 255))
for r, row in enumerate(rows):
    for k, im in enumerate(row):
        im = im.resize((cw * S, ch * S), Image.NEAREST); W.paste(im, (k * cw * S, r * ch * S), im)
W.save('renders/template_vs_sprites.png'); print('saved renders/template_vs_sprites.png')
