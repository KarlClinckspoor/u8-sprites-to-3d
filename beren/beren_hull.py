"""Pass A: Beren's visual hull from his 8 standing sprites, coloured from them -> beren_hull.ply."""
import numpy as np
from skimage import measure
from scipy import ndimage
from common import *

ims = views(2)                                    # action 2: stand
occ, lo, vox = hull(ims)
occ = ndimage.binary_opening(occ)                 # drop voxel-thin slivers
lab, n = ndimage.label(occ); occ = lab == (np.bincount(lab.ravel())[1:].argmax() + 1)
V, F, N, _ = measure.marching_cubes(np.pad(occ, 1).astype(float), 0.5, spacing=(vox,) * 3)
V = V + lo - vox                                  # skimage's normals point outward here
col, seen = colour_vertices(V, N, ims, V)
from scipy.spatial import cKDTree                 # unseen undersides: the nearest seen colour
_, nn = cKDTree(V[seen]).query(V[~seen]); col[~seen] = col[seen][nn]
print(f'voxels {occ.sum()}  vertices {len(V)}  faces {len(F)}  coloured {seen.mean():.1%}  height {np.ptp(V[:,2]):.2f}')
write_ply('beren_hull.ply', V, F, col)
