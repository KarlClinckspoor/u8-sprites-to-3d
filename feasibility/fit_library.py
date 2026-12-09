"""Step 2b: start the fit from the best-matching pose in a library (the other walk steps; the
step being fitted is left out), then refine with fit_pose.fit."""
import numpy as np, json, time
from scipy import optimize
import fit_pose as F
out = {}
for j in range(9):
    tgt = F.Target(j); t0 = time.time(); F.pose_world(F.mean_pose(), np.zeros(6 + 3 * len(F.JI)))
    z = np.zeros(F.nparams()); best = None
    for c in [c for c in range(9) if c != j]:
        L = F.local(F.walk_frame(c))
        f = lambda t: F.residuals(np.r_[t, z[3:]], L, tgt, z)
        r = optimize.least_squares(f, np.zeros(3), diff_step=1e-3, max_nfev=30)
        if best is None or r.cost < best[0]: best = (r.cost, c, L)
    _, c, L0 = best
    v0, a0 = F.evaluate(F.pose_world(L0, z), j)
    x, _ = F.fit(L0, tgt); W = F.pose_world(L0, x); v, a = F.evaluate(W, j)
    out[j] = dict(library_pick=c, start_vertex_px=v0, fit_vertex_px=v, start_joint_deg=float(a0.mean()), fit_joint_deg=float(a.mean()), iou=F.silhouette_iou(W, tgt))
    print(f'step {j}: picked step {c} | vertex error {v0:.2f} -> {v:.2f} px | joint error {a0.mean():.1f} -> {a.mean():.1f} deg | IoU {out[j]["iou"]:.3f} | {time.time()-t0:.0f}s', flush=True)
json.dump(out, open('fit_report_library.json', 'w'), indent=1)
