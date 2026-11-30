"""Hair layers (Bangs, FaceStrand) had a frozen copy of the eyes baked in.
1. Erase the eye area from those hair layers (eye layers drawn underneath now show and move).
2. Re-tone the Face layer under the eyes to match the hair-veiled skin around them,
   so no lighter eye-shaped patch appears when she blinks.
Run on freshly exported PNGs:  python scripts/fix_eye_overlap.py rig"""
import json, sys
from pathlib import Path
import numpy as np, cv2
from PIL import Image, ImageFilter

rig = Path(sys.argv[1] if len(sys.argv) > 1 else 'rig')
parts = {p['name']: p for p in json.loads((rig / 'rig.json').read_text())['parts']}
W, H = 2048, 3072
def load(n):
    p = parts[n]; im = Image.open(rig / p['file']).convert('RGBA')
    return p, np.array(im.resize((p['w'], p['h']))).astype(np.float32) / 255, im.size
def box(p): return (slice(p['y'], p['y'] + p['h']), slice(p['x'], p['x'] + p['w']))

mask = np.zeros((H, W), np.float32)
for s in 'LR':
    for n in ('EyeWhite', 'Iris', 'UpperLid', 'LowerLid'):
        p, a, _ = load(f'{n}_{s}'); mask[box(p)] = np.maximum(mask[box(p)], a[..., 3])
m = Image.fromarray((mask > 0.15).astype(np.uint8) * 255).filter(ImageFilter.MaxFilter(5)).filter(ImageFilter.GaussianBlur(1.5))
mask = np.array(m).astype(np.float32) / 255

# visible skin = Face with the (already eye-free) hair layers over it
pf, face, fsize = load('Face'); fs = box(pf)
vis = np.zeros((H, W, 3), np.float32); vis[fs] = face[..., :3]
for name in ('Bangs', 'FaceStrand'):
    p, a, size = load(name); sl = box(p)
    a[..., 3] *= 1 - mask[sl]
    Image.fromarray((a * 255 + .5).astype(np.uint8)).resize(size).save(rig / p['file']); print('erased eyes from', name)
    vis[sl] = a[..., :3] * a[..., 3:] + vis[sl] * (1 - a[..., 3:])

hole = (mask[fs] > 0.02).astype(np.uint8) * 255
tone = cv2.inpaint((vis[fs] * 255).astype(np.uint8), cv2.dilate(hole, np.ones((5, 5), np.uint8)), 6, cv2.INPAINT_TELEA).astype(np.float32) / 255
k = cv2.GaussianBlur(hole.astype(np.float32) / 255, (0, 0), 3)[..., None]
face[..., :3] = tone * k + face[..., :3] * (1 - k)
Image.fromarray((face * 255 + .5).astype(np.uint8)).resize(fsize).save(rig / pf['file']); print('re-toned Face under eyes')
