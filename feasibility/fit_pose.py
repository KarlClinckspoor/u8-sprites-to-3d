"""Step 2: fit the Avatar's rigid parts to the 8 sprites of a pose, and score the fit against the
true pose of the walk (U8Avatar.fbx).

Model: the part hierarchy from parts.npz. Each child keeps its offset from its parent; the walk
is only rotations. Parameters: root translation and rotation, and a rotation vector for each
joint in JOINTS, applied after the joint's starting rotation. Everything else (fingers, pads,
torso parts) rides along with its parent at its starting local transform.

Registration: the hot spot only (what a shape with no model gives): world origin -> hot spot.

Loss (pixels): surface points that fall outside a sprite's silhouette (distance to it), and
sprite pixels with no model point nearby (distance to the nearest point beyond 0.5 px), in all 8
views, plus a weak pull of each joint towards its starting rotation."""
import numpy as np, json, sys, time
from scipy import ndimage, optimize
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as Rot
from u8cam import *; from outline import load

D = np.load('parts.npz')
NAMES = list(D['names']); PARENT = D['parent']; WORLD = D['world']
meta = json.load(open('../export/shape_0001/shape.json'))
HOT = np.array([meta['canvas']['hotspotX'], meta['canvas']['hotspotY']], float)
JOINTS = ['GLThigh', 'GLThigh01', 'GreaveL', 'GreaveR', 'GLfoot', 'GRfoot', 'GLtoe', 'GRtoe',
          'upperarml', 'upperarmr', 'Glforearm', 'Grforearm', 'Glpalm', 'Grpalm01']
JI = [NAMES.index(n) for n in JOINTS]
HINGES = {'GreaveL', 'GreaveR', 'Glforearm', 'Grforearm', 'GLtoe', 'GRtoe'}   # 1 degree of freedom
ROOT = NAMES.index('Object03')
ORDER = []                      # parents before children
def _visit(i):
    ORDER.append(i)
    for c in np.where(PARENT == i)[0]: _visit(c)
for r in np.where(PARENT < 0)[0]: _visit(r)

def local(n):
    """Every part's transform relative to its parent at original frame n."""
    W = WORLD[n]; L = W.copy()
    for i in range(len(NAMES)):
        if PARENT[i] >= 0: L[i] = np.linalg.inv(W[PARENT[i]]) @ W[i]
    return L

def walk_frame(j): return 1 + ((j + 1) % 9)

def mean_pose():
    """The walk's average pose: each local rotation averaged over one cycle (frames 1..9)."""
    Ls = np.array([local(n) for n in range(1, 10)]); L = Ls[0].copy()
    for i in range(len(NAMES)):
        M = Ls[:, i, :3, :3]; s = np.linalg.norm(M[0], axis=0).mean()
        q = Rot.from_matrix(M / s).mean().as_matrix(); L[i, :3, :3] = q * s
    return L

def surface_points(n_total=12000, seed=0):
    rng = np.random.default_rng(seed); pts, owner, area = [], [], []
    tris = {i: D[f'V_{i}'][D[f'T_{i}']] for i in range(len(NAMES)) if f'T_{i}' in D.files and len(D[f'T_{i}'])}
    W1 = WORLD[1]
    for i, t in tris.items():   # area in world units, to share the samples fairly
        tw = np.einsum('ij,nkj->nki', W1[i][:3, :3], t)
        area.append(0.5 * np.linalg.norm(np.cross(tw[:, 1] - tw[:, 0], tw[:, 2] - tw[:, 0]), axis=1))
    tot = sum(a.sum() for a in area)
    for (i, t), a in zip(tris.items(), area):
        k = max(3, int(n_total * a.sum() / tot)); f = rng.choice(len(t), k, p=a / a.sum())
        u, v = rng.random(k), rng.random(k); m = u + v > 1; u[m], v[m] = 1 - u[m], 1 - v[m]
        p = t[f, 0] + u[:, None] * (t[f, 1] - t[f, 0]) + v[:, None] * (t[f, 2] - t[f, 0])
        pts.append(p); owner.append(np.full(k, i))
    return np.concatenate(pts), np.concatenate(owner)

def joint_bases(L0):
    """Each joint's allowed rotation axes in its local frame: all three for ball joints; for a
    hinge, the axis it turns on most in the Avatar's own animation (a property of the rig, which
    Beren inherits)."""
    B = []
    for name, i in zip(JOINTS, JI):
        if name not in HINGES: B.append(np.eye(3)); continue
        R0 = L0[i, :3, :3] / np.linalg.norm(L0[i, :3, 0])
        v = []
        for n in range(1, 80):
            Rn = local(n)[i, :3, :3]; Rn = Rn / np.linalg.norm(Rn[:, 0]); v.append(Rot.from_matrix(R0.T @ Rn).as_rotvec())
        _, _, vt = np.linalg.svd(np.array(v) - 0, full_matrices=False); B.append(vt[:1].T)
    return B

PTS, OWN = surface_points()
PTSH = np.c_[PTS, np.ones(len(PTS))]

BASES = None
def nparams(): return 6 + sum(b.shape[1] for b in BASES)

def pose_world(L0, x):
    """World matrices for parameters x = [root t(3), root rotvec(3), joint angles (1 or 3 each)]."""
    global BASES
    if BASES is None: BASES = joint_bases(mean_pose())
    L = L0.copy(); o = 6
    for b, i in zip(BASES, JI):
        L[i, :3, :3] = L[i, :3, :3] @ Rot.from_rotvec(b @ x[o:o + b.shape[1]]).as_matrix(); o += b.shape[1]
    W = np.zeros_like(L)
    for i in ORDER:
        W[i] = L[i] if PARENT[i] < 0 else W[PARENT[i]] @ L[i]
    # root motion about the torso's origin, in world space
    c = W[ROOT][:3, 3].copy(); R = Rot.from_rotvec(x[3:6]).as_matrix()
    G = np.eye(4); G[:3, :3] = R; G[:3, 3] = c - R @ c + x[:3]
    return np.einsum('ij,njk->nik', G, W)

def world_points(W): return np.einsum('nij,nj->ni', W[OWN], PTSH)[:, :3]

class Target:
    def __init__(self, j, act='00_walk', views=range(8)):
        self.views = list(views); self.m = {}; self.dt = {}; self.pix = {}
        for k in self.views:
            im = load(dir_for_view(k), j, act); m = im[..., 3] > 0
            self.m[k] = m; self.dt[k] = ndimage.distance_transform_edt(~m)
            self.pix[k] = np.argwhere(m)[:, ::-1] + 0.5

def residuals(x, L0, tgt, x0, w_prior=0.3):
    P = world_points(pose_world(L0, x)); res = []
    for k in tgt.views:
        p = project(P, k) + HOT
        out = ndimage.map_coordinates(tgt.dt[k], [p[:, 1] - 0.5, p[:, 0] - 0.5], order=1, mode='nearest')
        res.append(out / np.sqrt(len(p)))
        d, _ = cKDTree(p).query(tgt.pix[k]); res.append(np.maximum(d - 0.5, 0) / np.sqrt(len(d)))
    res.append(w_prior * (x[6:] - x0[6:]))
    res.append(3.0 * x[3:5])          # the torso stays upright: tilt is expensive, turning is free
    return np.concatenate(res)

def fit(L0, tgt, x0=None, verbose=False):
    pose_world(L0, np.zeros(6 + 3 * len(JI)))   # build BASES
    x0 = np.zeros(nparams()) if x0 is None else x0
    # 1) translation only, from the centroids, then 2) everything
    P = world_points(pose_world(L0, x0)); shift = []
    for k in tgt.views:
        r, u, _ = axes(k); c = project(P, k).mean(0) + HOT; s = tgt.pix[k].mean(0)
        shift.append((r / HX, -u / HY, s - c))
    A = np.array([row for r, u, _ in shift for row in (r, u)]); b = np.array([v for *_, s in shift for v in s])
    x0 = x0.copy(); x0[:3] += np.linalg.lstsq(A, b, rcond=None)[0]
    t = optimize.least_squares(residuals, x0, args=(L0, tgt, x0), diff_step=1e-3, max_nfev=60,
                               x_scale=np.r_[[0.05] * 3, [0.2] * 3, [0.3] * (nparams() - 6)])
    return t.x, t

def evaluate(W, j):
    """Mean vertex distance (sprite px, after removing the best translation) and joint angle errors."""
    Wt = WORLD[walk_frame(j)]
    Pf = world_points(W); Pt = world_points(Wt); off = (Pt - Pf).mean(0)
    vert = np.linalg.norm(Pf + off - Pt, axis=1).mean() / HX
    # per-joint world orientation error (ignoring the root's), in degrees
    ang = []
    for i in JI:
        Rf = W[i][:3, :3] / np.linalg.norm(W[i][:3, 0]); Rt = Wt[i][:3, :3] / np.linalg.norm(Wt[i][:3, 0])
        ang.append(np.degrees(Rot.from_matrix(Rf.T @ Rt).magnitude()))
    return vert, np.array(ang)

def silhouette_iou(W, tgt):
    P = world_points(W); v = []
    for k in tgt.views:
        p = np.floor(project(P, k) + HOT).astype(int); m = np.zeros_like(tgt.m[k])
        ok = (p[:, 0] >= 0) & (p[:, 1] >= 0) & (p[:, 0] < m.shape[1]) & (p[:, 1] < m.shape[0])
        m[p[ok, 1], p[ok, 0]] = True; m = ndimage.binary_closing(m, iterations=1) | m
        v.append((m & tgt.m[k]).sum() / (m | tgt.m[k]).sum())
    return np.mean(v)

if __name__ == '__main__':
    args = sys.argv[1:]; opposite = '--opposite' in args
    steps = [int(a) for a in args if a != '--opposite'] or list(range(9))
    start = 'opposite' if opposite else 'mean'
    out = {}
    for j in steps:
        L0 = mean_pose() if start == 'mean' else local(walk_frame((j + 4) % 9))
        tgt = Target(j); t0 = time.time()
        W0 = pose_world(L0, np.zeros(6 + 3 * len(JI))); W0 = pose_world(L0, np.zeros(nparams()))
        v0, a0 = evaluate(W0, j)
        x, res = fit(L0, tgt)
        W = pose_world(L0, x); v, a = evaluate(W, j)
        out[j] = dict(start_vertex_px=v0, fit_vertex_px=v, start_joint_deg=a0.round(1).tolist(), fit_joint_deg=a.round(1).tolist(),
                      iou=silhouette_iou(W, tgt), seconds=time.time() - t0, x=x.tolist())
        print(f'step {j}: vertex error {v0:.2f} -> {v:.2f} px | joint error mean {a0.mean():.1f} -> {a.mean():.1f} deg, '
              f'worst {JOINTS[a.argmax()]} {a.max():.0f} | IoU {out[j]["iou"]:.3f} | {out[j]["seconds"]:.0f}s', flush=True)
    json.dump(out, open(f'fit_report_{start}.json', 'w'), indent=1)
