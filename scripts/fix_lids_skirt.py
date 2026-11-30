"""Art cleanups for rig parts (run after fix_eye_overlap.py):
1. UpperLid_L/R: drop the iris outline baked under the lash line (caused the hard iris edge and the dark drip on blink).
2. Skirt: cut everything below the hem (dark thigh-gap shadow + background stubs at the hem corners).
3. Skirt side edges faded; Watch background box removed.
Usage (after fix_eye_overlap.py): python scripts/fix_lids_skirt.py rig"""
import json, sys
from pathlib import Path
from PIL import Image
import numpy as np

rig = Path(sys.argv[1] if len(sys.argv) > 1 else 'rig')
parts = {p['name']: p for p in json.loads((rig / 'rig.json').read_text())['parts']}
UP_L = [(905, 437), (917, 425), (935, 416), (955, 414), (975, 417), (987, 432), (996, 451)]  # same as EYE_L.up in maya-rig.js
UP_R = [(2088 - x, y) for x, y in reversed(UP_L)]

def load(name):
    p = parts[name]; return p, rig / p['file'], np.array(Image.open(rig / p['file']).convert('RGBA')).astype(np.float32)

for side, up in (('L', UP_L), ('R', UP_R)):
    p, f, a = load(f'UpperLid_{side}')
    xs = p['x'] + np.arange(a.shape[1]) + 0.5
    lid = np.interp(xs, [q[0] for q in up], [q[1] for q in up])      # lash-line top per column
    ys = p['y'] + np.arange(a.shape[0])[:, None] + 0.5
    keep = np.clip((lid[None, :] + 12 - ys) / 3, 0, 1)                 # keep 9px lash band, 3px fade
    a[..., 3] *= keep
    Image.fromarray(a.astype(np.uint8)).save(f); print('cleaned', f.name)

p, f, a = load('Skirt')
rgb, al = a[..., :3], a[..., 3]
lum = rgb.mean(-1); skin = (al > 128) & (lum > 85) & (rgb[..., 0] > rgb[..., 2] + 12)
H, W = al.shape; top = 2450 - p['y']                                     # hem lies below this row
hem = np.full(W, np.nan)
for x in range(W):
    s = np.nonzero(skin[top:, x])[0]
    if len(s): hem[x] = top + s[0]
ok = ~np.isnan(hem); xs = np.arange(W)
cols = xs[ok]; hem = np.interp(xs, cols, hem[ok])                        # bridge the thigh gap / corners
from scipy.ndimage import median_filter
hem = median_filter(hem, size=31, mode='nearest')
mid = (xs > W * 0.15) & (xs < W * 0.85) & ok
fit = np.polyval(np.polyfit(xs[mid], hem[mid], 4), xs)
hem = np.where((xs > W * 0.15) & (xs < W * 0.85), np.minimum(hem, fit + 3), hem)   # no notch over the thigh gap
ys = np.arange(H)[:, None]
a[..., 3] *= np.clip((hem[None, :] + 1 - ys) / 2, 0, 1)
# straight cut at the skirt's left/right bbox edge showed as a dark seam line beside the arms: fade the outer 22px
ramp = np.clip(np.minimum(xs, W - 1 - xs) / 22, 0, 1)
a[..., 3] *= ramp[None, :]
Image.fromarray(a.astype(np.uint8)).save(f); print('cleaned', f.name, 'hem y range', int(hem.min() + p['y']), int(hem.max() + p['y']))

# Watch: drop the dark background box baked around the strap (connected to the layer border)
import cv2
p, f, a = load('Watch')
bgd = ((a[..., :3].max(-1) < 60) & (a[..., 3] > 0)).astype(np.uint8)
n, lab = cv2.connectedComponents(bgd)
edge = set(np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))) - {0}
kill = np.isin(lab, list(edge)).astype(np.float32)
a[..., 3] *= 1 - cv2.GaussianBlur(kill, (0, 0), 1)
Image.fromarray(a.astype(np.uint8)).save(f); print('cleaned', f.name)
