"""Arm art prep for gestures (run after fix_body_seams.py, on fresh exports):
1. UpperArm_L/R: paint out hair strands baked onto the skin; Skirt: remove arm skin left at its sides.
2. Forearm and Hand tops feathered so bent elbows / rotated wrists blend instead of showing straight cuts.
3. BackHair: remove the skin-coloured arm ghost painted behind the arms (showed when an arm moves away).
4. Elbow caps (new parts Elbow_L/R) so bent elbows never open a gap.
5. rig.json: elbow caps, forearms, hands and watch draw in front of the side hair (needed when a hand touches the hair).
Usage: python scripts/fix_arms.py rig"""
import json, sys
from pathlib import Path
import numpy as np, cv2
from PIL import Image

rig = Path(sys.argv[1] if len(sys.argv) > 1 else 'rig')
spec = json.loads((rig / 'rig.json').read_text()); parts = {p['name']: p for p in spec['parts']}
def load(n): return np.array(Image.open(rig / parts[n]['file']).convert('RGBA')).astype(np.float32)
def save(n, a): Image.fromarray(np.clip(a + .5, 0, 255).astype(np.uint8)).save(rig / parts[n]['file'])

# ---- 1. upper arms: smooth the ragged inner edge (it was cut by the torso/hair outline), paint out hair strands
#          baked on the skin, soften the bottom cut (it shows when the elbow bends) ----
for s_ in 'LR':
    n = f'UpperArm_{s_}'; p = parts[n]; a = load(n); H, W = a.shape[:2]; al = a[..., 3]
    solid = al > 128; rows = np.nonzero(solid.any(1))[0]
    inner = np.array([(np.nonzero(solid[y])[0].max() if s_ == 'L' else np.nonzero(solid[y])[0].min()) if solid[y].any() else -1 for y in range(H)], np.float32)
    outer = np.array([(np.nonzero(solid[y])[0].min() if s_ == 'L' else np.nonzero(solid[y])[0].max()) if solid[y].any() else -1 for y in range(H)], np.float32)
    ok = inner >= 0; yy = np.arange(H)
    # upper envelope of the inner edge (ignore dents), then smooth
    env = cv2.dilate(inner[None, :] if s_ == 'L' else -inner[None, :], np.ones((1, 31), np.float32))[0]
    env = env if s_ == 'L' else -env
    sm_ = np.convolve(np.pad(env, 25, mode='edge'), np.ones(51) / 51, mode='same')[25:-25]
    sm_ = np.where(ok, sm_, inner)
    xx = np.arange(W)[None, :]
    if s_ == 'L': inside = (xx >= outer[:, None]) & (xx <= sm_[:, None]); cov = np.clip(sm_[:, None] - xx + 0.5, 0, 1)
    else: inside = (xx <= outer[:, None]) & (xx >= sm_[:, None]); cov = np.clip(xx - sm_[:, None] + 0.5, 0, 1)
    inside &= ok[:, None]
    lum = a[..., :3].mean(-1); blur = cv2.GaussianBlur(lum, (0, 0), 6)
    hair = solid & ((lum < 95) | (lum < blur * 0.82))
    hair = cv2.dilate(hair.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool) & solid
    unknown = (inside & ~solid) | hair
    fill = cv2.inpaint(a[..., :3].astype(np.uint8), unknown.astype(np.uint8) * 255, 7, cv2.INPAINT_TELEA).astype(np.float32)
    a[..., :3] = np.where(unknown[..., None], fill, a[..., :3])
    edge_band = inside & ~solid
    a[..., 3] = np.where(inside, np.maximum(al, 255 * cov), np.where(solid, al * cov, al))
    a[..., 3] = np.where(hair, 255, a[..., 3])
    r = np.clip((H - 0.5 - yy) / 18, 0, 1); a[..., 3] *= (r * r * (3 - 2 * r))[:, None]          # soft bottom
    save(n, a); print('upper arm', s_, 'filled', int(edge_band.sum()), 'hair', int(hair.sum()))

# Skirt: arm skin left at its side edges (shows when an arm lifts away)
a = load('Skirt'); rgb = a[..., :3]; lum = rgb.mean(-1)
skin = (a[..., 3] > 5) & (lum > 62) & (rgb[..., 0] > rgb[..., 2] + 18)
xs_ = np.arange(a.shape[1])[None, :]; side = (xs_ < 120) | (xs_ > a.shape[1] - 120)
kill = cv2.GaussianBlur((skin & side).astype(np.float32), (0, 0), 1.2)
a[..., 3] *= 1 - np.clip(kill, 0, 1); save('Skirt', a); print('skirt side skin removed', int((skin & side).sum()))

# ---- 2. feather joint tops ----
for n, rows in (('Forearm_L', 34), ('Forearm_R', 34), ('Hand_L', 22), ('Hand_R', 22)):
    a = load(n); r = np.clip((np.arange(a.shape[0]) + 0.5) / rows, 0, 1); r = r * r * (3 - 2 * r)
    a[..., 3] *= r[:, None]; save(n, a); print('feathered', n)

# ---- 3. BackHair arm ghost ----
zone = np.zeros((3072, 2048), np.uint8)
for n in ('UpperArm_L', 'Forearm_L', 'Hand_L', 'UpperArm_R', 'Forearm_R', 'Hand_R'):
    p = parts[n]; al = (load(n)[..., 3] > 20).astype(np.uint8)
    zone[p['y']:p['y'] + p['h'], p['x']:p['x'] + p['w']] |= al
zone = cv2.dilate(zone, np.ones((41, 41), np.uint8))
p = parts['BackHair']; a = load('BackHair'); z = zone[p['y']:p['y'] + p['h'], p['x']:p['x'] + p['w']].astype(bool)
ghost = z & (a[..., :3].mean(-1) > 58) & (a[..., 3] > 5)
k = cv2.GaussianBlur(ghost.astype(np.float32), (0, 0), 1.2)
a[..., 3] *= 1 - np.clip(k, 0, 1); save('BackHair', a); print('backhair ghost removed', int(ghost.sum()), 'px')

# ---- 3b. elbow caps: skin disc at each elbow, drawn under the forearm and turned half-way with the bend,
#          so the inner/outer elbow never opens a gap when the arm bends ----
ELB = {'L': (544, 1810), 'R': (1522, 1810)}
for s_ in 'LR':
    ex, ey = ELB[s_]; R_ = 92; x0, y0 = ex - R_ - 4, ey - R_ - 4; W_ = H_ = 2 * R_ + 8
    comp = np.zeros((H_, W_, 4), np.float32)
    for n in (f'UpperArm_{s_}', f'Forearm_{s_}'):
        p = parts[n]; a = load(n)
        sx0, sy0 = max(x0, p['x']), max(y0, p['y']); sx1, sy1 = min(x0 + W_, p['x'] + p['w']), min(y0 + H_, p['y'] + p['h'])
        src = a[sy0 - p['y']:sy1 - p['y'], sx0 - p['x']:sx1 - p['x']]; dst = comp[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0]
        sa = src[..., 3:] / 255; da = dst[..., 3:] / 255; oa = sa + da * (1 - sa)
        dst[..., :3] = (src[..., :3] * sa + dst[..., :3] * da * (1 - sa)) / np.maximum(oa, 1e-6); dst[..., 3:] = oa * 255
    yy, xx = np.mgrid[0:H_, 0:W_]; disc = np.clip(R_ - np.hypot(xx + x0 - ex, yy + y0 - ey) + 0.5, 0, 1)
    known = (comp[..., 3] > 200).astype(np.uint8)
    rgb = cv2.inpaint(comp[..., :3].astype(np.uint8), (1 - known) * 255, 7, cv2.INPAINT_TELEA).astype(np.float32)
    cap = np.dstack([rgb, 255 * disc * np.clip(comp[..., 3] / 255 * 1.4, 0, 1)])
    cap[..., 3] = cv2.GaussianBlur(cap[..., 3], (0, 0), 1.0)
    fn = f'parts/Elbow_{s_}.png'; Image.fromarray(np.clip(cap + .5, 0, 255).astype(np.uint8)).save(rig / fn)
    q = {'name': f'Elbow_{s_}', 'file': fn, 'group': f'arm{s_}', 'x': x0, 'y': y0, 'w': W_, 'h': H_, 'z': 0, 'cell': 12}
    spec['parts'] = [p for p in spec['parts'] if p['name'] != q['name']] + [q]; parts[q['name']] = q
    print('elbow cap', s_)
for n in ('UpperArm_L', 'UpperArm_R', 'Forearm_L', 'Forearm_R'): parts[n]['cell'] = 12

# ---- 4. draw order: forearms/hands/watch after side hair ----
front = ['Elbow_L', 'Forearm_L', 'Hand_L', 'Elbow_R', 'Forearm_R', 'Hand_R', 'Watch']
order = [q for q in spec['parts'] if q['name'] not in front]
i = [q['name'] for q in order].index('SideHair_R') + 1
spec['parts'] = order[:i] + [parts[n] for n in front] + order[i:]
(rig / 'rig.json').write_text(json.dumps(spec, indent=0)); print('order:', [q['name'] for q in spec['parts']][-9:])
