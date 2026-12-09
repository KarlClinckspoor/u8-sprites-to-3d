"""The camera that made the Avatar's sprites, as recovered from U8Avatar.fbx (camera01) and fitted
against the exported walk sprites (feasibility/README.md).

Orthographic, elevation 26.65 deg, camera azimuth 45*k deg (k=0: camera on -Y looking +Y),
game direction d = (3 + k) % 8. Sprite pixels are anisotropic: HX world units per pixel across,
HY down. Model units are the FBX's (Blender metres)."""
import numpy as np
from PIL import Image, ImageDraw

ELEV = np.radians(26.65)
UNITS_PER_RENDER_PX = 0.0528           # fitted scale before the anisotropic stretch
SX, SY = 1.30, 1.03                    # fitted horizontal / vertical stretch
HX, HY = UNITS_PER_RENDER_PX / SX, UNITS_PER_RENDER_PX / SY

def dir_for_view(k): return (3 + k) % 8
def view_for_dir(d): return (d - 3) % 8

def axes(k):
    a = np.radians(45 * k); e = ELEV
    r = np.array([np.cos(a), np.sin(a), 0.0])
    u = np.array([-np.sin(e) * np.sin(a), np.sin(e) * np.cos(a), np.cos(e)])
    c = np.array([np.sin(a) * np.cos(e), -np.cos(a) * np.cos(e), np.sin(e)])  # towards the camera
    return r, u, c

def project(P, k, ox=0.0, oy=0.0):
    """World points (...,3) -> sprite pixel coords (x right, y down)."""
    r, u, _ = axes(k)
    return np.stack([P @ r / HX + ox, -(P @ u) / HY + oy], -1)

def raster_tris(tris, k, shape, ox, oy, ss=4):
    """Silhouette of triangles (N,3,3) in view k, on a canvas of shape (h,w), area coverage > 0.5."""
    h, w = shape
    p = project(tris, k, ox, oy) * ss
    im = Image.new('L', (w * ss, h * ss), 0); dr = ImageDraw.Draw(im)
    for t in p:
        dr.polygon([tuple(v) for v in t], fill=255)
    a = np.asarray(im, float).reshape(h, ss, w, ss).mean((1, 3))
    return a > 127
