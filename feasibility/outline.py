"""Sprite masks without the 1 px black outline Origin drew around each frame."""
import numpy as np
from PIL import Image
from scipy import ndimage
E = '../export/shape_0001'
N8 = np.ones((3, 3), bool)
def load(d, j, act='00_walk'):
    return np.array(Image.open(f'{E}/views/{act}/d{d}_s{j:02d}.png')).astype(int)
def mask(im, passes=1, conn=N8, thr=0):
    m = im[..., 3] > 0; black = (im[..., :3].max(-1) <= thr) & m
    for _ in range(passes):
        edge = m & ndimage.binary_dilation(~m, conn)
        m = m & ~(edge & black)
    return m
