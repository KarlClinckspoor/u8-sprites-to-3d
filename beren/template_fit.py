"""Pass B: Beren as the Avatar's rigid parts, re-proportioned and posed to fit his sprites.

Template: the Avatar's part hierarchy (../feasibility/parts.npz) without the backpack (the torso's
BACKPACK triangles), the scabbard and the sword handle. Shape: 8 log-scales shared by every pose
(overall, head, arm, forearm, leg, shin, torso width, torso depth). Pose: per walk step, root
translation and rotation and the 14 joints of fit_pose (hinges for knees, elbows and toes),
started from the Avatar walk pose whose silhouettes best match. Pose and shape are fitted in turn.
Registration: the hot spot. Loss: soft-L1 (the mace on Beren's back has no part in the template).

Writes beren_fit.npz (scales, poses), beren_fit.json (scores) and coloured meshes (PLY)."""
import os, sys, json, time, numpy as np
from scipy import ndimage, optimize
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as Rot

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(os.path.join(HERE, '../feasibility')); sys.path.insert(0, '.')
import fit_pose as F                                   # loads parts.npz and the Avatar's rig
os.chdir(HERE)
from common import *

D = F.D; NAMES = F.NAMES
DROP_PARTS = {'scabbard', 'handle', 'Buckle'}
GROUPS = {'all': ['Object03'], 'head': ['Gneck'], 'arm': ['upperarml', 'upperarmr'],
          'forearm': ['Glforearm', 'Grforearm'], 'leg': ['GLThigh', 'GLThigh01'], 'shin': ['GreaveL', 'GreaveR']}
GNAMES = list(GROUPS) + ['torso_w', 'torso_d']
TORSO = [NAMES.index(n) for n in ('Object03', 'skirt', 'Gbelt')]
FIT_STEPS = [0, 3, 6]; HELD_OUT = 8

def template_points(n_total=8000, seed=0):
    """Surface samples of the template in each part's local frame, area-weighted."""
    rng = np.random.default_rng(seed); W1 = F.WORLD[1]; tris = {}
    for i, name in enumerate(NAMES):
        if f'T_{i}' not in D.files or not len(D[f'T_{i}']) or name in DROP_PARTS: continue
        T = D[f'T_{i}']; keep = np.ones(len(T), bool)
        mn = D[f'MN_{i}']; mi = D[f'M_{i}']
        for s, n in enumerate(mn):
            if 'BACKPACK' in str(n): keep &= mi != s
        tris[i] = D[f'V_{i}'][T[keep]]
    area = {}
    for i, t in tris.items():
        tw = np.einsum('ij,nkj->nki', W1[i][:3, :3], t)
        area[i] = 0.5 * np.linalg.norm(np.cross(tw[:, 1] - tw[:, 0], tw[:, 2] - tw[:, 0]), axis=1)
    tot = sum(a.sum() for a in area.values()); P, O = [], []
    for i, t in tris.items():
        a = area[i]; k = max(3, int(n_total * a.sum() / tot)); f = rng.choice(len(t), k, p=a / a.sum())
        u, v = rng.random(k), rng.random(k); m = u + v > 1; u[m], v[m] = 1 - u[m], 1 - v[m]
        P.append(t[f, 0] + u[:, None] * (t[f, 1] - t[f, 0]) + v[:, None] * (t[f, 2] - t[f, 0])); O.append(np.full(k, i))
    return np.concatenate(P), np.concatenate(O), tris

PTS, OWN, TRIS = template_points()
TORSO_MASK = np.isin(OWN, TORSO)

def local_points(P, own, s):
    """Torso width (local x) and depth (local z) scales act on the torso pieces' geometry."""
    P = P.copy(); m = np.isin(own, TORSO)
    P[m, 0] *= np.exp(s[6]); P[m, 2] *= np.exp(s[7]); return P

def pose_world(L0, x, s):
    L = L0.copy()
    for g, (gname, parts) in enumerate(GROUPS.items()):
        for n in parts: L[NAMES.index(n), :3, :3] *= np.exp(s[g])
    return F.pose_world(L, x)

def world_pts(W, s, P=None, own=None):
    P = PTS if P is None else P; own = OWN if own is None else own
    Ph = np.c_[local_points(P, own, s), np.ones(len(P))]
    return np.einsum('nij,nj->ni', W[own], Ph)[:, :3]

class Target:
    def __init__(self, act, j):
        self.ims = views(act, j); self.m = {}; self.dt = {}; self.pix = {}
        for k, im in self.ims.items():
            m = im[..., 3] > 0; self.m[k] = m
            self.dt[k] = ndimage.distance_transform_edt(~m); self.pix[k] = np.argwhere(m)[:, ::-1] + 0.5

def resid_views(P, tgt):
    res = []
    for k in range(8):
        p = project(P, k) + HOT
        out = ndimage.map_coordinates(tgt.dt[k], [p[:, 1] - 0.5, p[:, 0] - 0.5], order=1, mode='nearest')
        res.append(out / np.sqrt(len(p)))
        d, _ = cKDTree(p).query(tgt.pix[k]); res.append(np.maximum(d - 0.5, 0) / np.sqrt(len(d)))
    return np.concatenate(res)

def iou(P, tgt):
    v = []
    for k in range(8):
        p = np.floor(project(P, k) + HOT).astype(int); m = np.zeros_like(tgt.m[k])
        ok = (p[:, 0] >= 0) & (p[:, 1] >= 0) & (p[:, 0] < m.shape[1]) & (p[:, 1] < m.shape[0])
        m[p[ok, 1], p[ok, 0]] = True; m = ndimage.binary_closing(m) | m
        v.append((m & tgt.m[k]).sum() / (m | tgt.m[k]).sum())
    return float(np.mean(v))

def fit_pose_step(L0, tgt, s, x0, nfev=40):
    def r(x):
        return np.r_[resid_views(world_pts(pose_world(L0, x, s), s), tgt), 0.3 * (x[6:] - x0[6:]), 3.0 * x[3:5]]
    t = optimize.least_squares(r, x0, loss='soft_l1', f_scale=0.05, diff_step=1e-3, max_nfev=nfev,
                               x_scale=np.r_[[0.05] * 3, [0.2] * 3, [0.3] * (len(x0) - 6)])
    return t.x

def fit_scales(L0s, tgts, xs, s0, nfev=30):
    def r(s):
        return np.concatenate([resid_views(world_pts(pose_world(L0, x, s), s), t) for L0, t, x in zip(L0s, tgts, xs)] + [1.0 * s])
    t = optimize.least_squares(r, s0, loss='soft_l1', f_scale=0.05, diff_step=1e-3, max_nfev=nfev, x_scale=0.1)
    return t.x

def translate_only(L0, tgt, s, x):
    f = lambda t: resid_views(world_pts(pose_world(L0, np.r_[t, x[3:]], s), s), tgt)
    t = optimize.least_squares(f, x[:3], diff_step=1e-3, max_nfev=30)
    return np.r_[t.x, x[3:]], t.cost

if __name__ == '__main__':
    t0 = time.time()
    F.pose_world(F.mean_pose(), np.zeros(6 + 3 * len(F.JI))); NP = F.nparams()
    s = np.zeros(len(GNAMES)); z = np.zeros(NP)
    tgts = [Target(0, j) for j in FIT_STEPS]
    # library start: the Avatar walk pose that best matches each Beren step
    L0s, xs, picks = [], [], []
    for tgt in tgts:
        best = min(((translate_only(F.local(F.walk_frame(c)), tgt, s, z), c) for c in range(9)), key=lambda b: b[0][1])
        (x, _), c = best; L0s.append(F.local(F.walk_frame(c))); xs.append(x); picks.append(c)
    report = {'library_picks': picks, 'rounds': []}
    def score(tag):
        v = [iou(world_pts(pose_world(L0, x, s), s), t) for L0, t, x in zip(L0s, tgts, xs)]
        report['rounds'].append({'stage': tag, 'iou': v, 'scales': dict(zip(GNAMES, np.exp(s).round(3).tolist()))})
        print(f'{tag:22s} IoU per step {np.round(v, 3)}  scales {dict(zip(GNAMES, np.exp(s).round(2)))}  [{time.time()-t0:.0f}s]', flush=True)
    score('start (Avatar as is)')
    xs = [fit_pose_step(L0, t, s, x) for L0, t, x in zip(L0s, tgts, xs)]; score('pose only')
    for rnd in range(3):
        s = fit_scales(L0s, tgts, xs, s); score(f'round {rnd+1}: shape')
        xs = [fit_pose_step(L0, t, s, x, nfev=25) for L0, t, x in zip(L0s, tgts, xs)]; score(f'round {rnd+1}: pose')
    # held-out step: pose fitted with the shape frozen, against the Avatar's proportions
    th = Target(0, HELD_OUT); held = {}
    for tag, ss in [('avatar proportions', np.zeros_like(s)), ('beren proportions', s)]:
        (x, _), c = min(((translate_only(F.local(F.walk_frame(c)), th, ss, z), c) for c in range(9)), key=lambda b: b[0][1])
        L0 = F.local(F.walk_frame(c)); x = fit_pose_step(L0, th, ss, x)
        held[tag] = iou(world_pts(pose_world(L0, x, ss), ss), th)
    print('held-out step', HELD_OUT, {k: round(v, 3) for k, v in held.items()})
    report['held_out'] = held
    json.dump(report, open('beren_fit.json', 'w'), indent=1)
    np.savez('beren_fit.npz', s=s, xs=np.array(xs), picks=np.array(picks), steps=np.array(FIT_STEPS))
