"""Body art repairs (run after fix_eye_overlap.py and fix_lids_skirt.py):
1. Neck: skin / collar / chain pieces that were cut into SideHair_L/R move into the Neck layer
   (they drew hard lines over the neck and didn't move with it). Neck bbox in rig.json grows to fit.
2. Thighs: close the dark triangle under the hem (inner thighs continue up to the skirt, soft skirt shadow).
3. Seams: layers that were split along one contour (arm|skirt, arm|body, neck|body...) both had
   half-transparent edges there, so the background showed through as a dark line. Each body layer
   now bleeds 3px of its own colour under the layers drawn after it.
Usage: python scripts/fix_body_seams.py rig"""
import json, sys
from pathlib import Path
import numpy as np, cv2
from PIL import Image

rig = Path(sys.argv[1] if len(sys.argv) > 1 else 'rig')
spec = json.loads((rig / 'rig.json').read_text()); parts = {p['name']: p for p in spec['parts']}
def load(n): p = parts[n]; return np.array(Image.open(rig / p['file']).convert('RGBA')).astype(np.float32)
def save(n, a): Image.fromarray(np.clip(a + .5, 0, 255).astype(np.uint8)).save(rig / parts[n]['file'])
sm = lambda e0, e1, x: np.clip((x - e0) / (e1 - e0), 0, 1) ** 2 * (3 - 2 * np.clip((x - e0) / (e1 - e0), 0, 1))

# ---- 0. Bangs holds the jaw shading down to a straight cut at y=720 (showed as a line on the neck): feather it ----
p = parts['Bangs']; bg_ = load('Bangs'); by = np.arange(bg_.shape[0])[:, None] + p['y']; bx = np.arange(bg_.shape[1])[None, :] + p['x']
zone = (bx > 925) & (bx < 1175)
bg_[..., 3] *= np.where(zone, sm(721, 696, by), 1); save('Bangs', bg_); print('bangs: bottom edge feathered')

# ---- 1. side-hair skin -> Neck (upper part, follows the head) and Body (collar part) ----
n = parts['Neck']; neck = load('Neck'); body = load('Body'); b = parts['Body']
X0, Y0, X1, Y1 = min(n['x'], 828), n['y'], max(n['x'] + n['w'], 1272), max(n['y'] + n['h'], 812)
big = np.zeros((Y1 - Y0, X1 - X0, 4), np.float32)
big[n['y'] - Y0:n['y'] - Y0 + n['h'], n['x'] - X0:n['x'] - X0 + n['w']] = neck
def over(dst, src, al):  # straight-alpha "src over dst"
    da = dst[:, 3:] / 255; oa = al + da * (1 - al)
    dst[:, :3] = (src[:, :3] * al + dst[:, :3] * da * (1 - al)) / np.maximum(oa, 1e-6); dst[:, 3] = oa[:, 0] * 255; return dst
for name, (x0, x1) in (('SideHair_L', (900, 1048)), ('SideHair_R', (1048, 1200))):
    p = parts[name]; a = load(name)
    reg = np.zeros(a.shape[:2], bool); reg[560 - p['y']:1012 - p['y'], x0 - p['x']:x1 - p['x']] = True
    sel = (reg & (a[..., 3] > 10) & (a[..., :3].mean(-1) > 70)).astype(np.float32)
    wide = np.zeros(a.shape[:2], bool); wide[700 - p['y']:1012 - p['y'], max(0, x0 - 70 - p['x']) if x0 < 1000 else x1 - p['x']:(x0 - p['x']) if x0 < 1000 else min(a.shape[1], x1 + 70 - p['x'])] = True
    rgb = a[..., :3]; shirt = (rgb.mean(-1) > 140) & (rgb.max(-1) - rgb.min(-1) < 45)       # white collar, not hair highlights
    sel = np.maximum(sel, (wide & shirt & (a[..., 3] > 10)).astype(np.float32)); reg = reg | wide
    sel = np.maximum(sel, cv2.dilate(sel, np.ones((3, 3))) * reg)
    ys, xs = np.nonzero(sel); src = a[ys, xs]; al = src[:, 3:] / 255 * sel[ys, xs, None]
    gy, gx = ys + p['y'], xs + p['x']
    k = gy < 812; big[gy[k] - Y0, gx[k] - X0] = over(big[gy[k] - Y0, gx[k] - X0], src[k], al[k])
    k = gy >= 792; body[gy[k] - b['y'], gx[k] - b['x']] = over(body[gy[k] - b['y'], gx[k] - b['x']], src[k], al[k])
    a[..., 3] *= 1 - sel; save(name, a)
ry = np.arange(body.shape[0])[:, None] + b['y']; rx = np.arange(body.shape[1])[None, :] + b['x']
body[..., 3] *= np.where((rx > 925) & (rx < 1175), sm(797, 836, ry), 1)   # soft neck->body join (no line on head turns)
R0 = 772 - Y0; ny = np.arange(R0)[:, None] + Y0
src = big[R0, :, :3][None]; m = (big[R0, :, 3] > 200)[None, :] & (big[:R0, :, 3] > 0)
w = (1 - sm(752, 772, ny)) * m                                          # extrude the clean neck up under the jaw
big[:R0, :, :3] = big[:R0, :, :3] * (1 - w[..., None]) + src * (0.82 + 0.18 * sm(690, 772, ny))[..., None] * w[..., None]
f = parts['Face']; face = load('Face'); fb = f['y'] + f['h'] - 1                 # match the Face layer's straight bottom edge
fcol = np.zeros((X1 - X0, 3), np.float32); fok = np.zeros(X1 - X0, bool)
xx = np.arange(X1 - X0) + X0; inn = (xx >= f['x']) & (xx < f['x'] + f['w'])
fcol[inn] = face[f['h'] - 2, xx[inn] - f['x'], :3]; fok[inn] = face[f['h'] - 2, xx[inn] - f['x'], 3] > 200
FY = fb - Y0 + 26; ny2 = np.arange(FY)[:, None] + Y0
wf = (1 - sm(fb, fb + 26, ny2)) * fok[None, :] * (big[:FY, :, 3] > 0)
big[:FY, :, :3] = big[:FY, :, :3] * (1 - wf[..., None]) + fcol[None] * wf[..., None]
# collar under the side hair still had dark hair remnants -> inpaint them (shows when the head turns)
lum = body[..., :3].mean(-1); by_ = np.arange(body.shape[0])[:, None] + b['y']
collar = ((lum > 140) & (body[..., 3] > 200)).astype(np.uint8)
near = cv2.dilate(collar, np.ones((25, 25), np.uint8)).astype(bool)
holes = (near & (lum < 90) & (body[..., 3] > 20) & (by_ < 1060)).astype(np.uint8) * 255
body[..., :3] = cv2.inpaint(body[..., :3].astype(np.uint8), holes, 5, cv2.INPAINT_TELEA).astype(np.float32)
body[..., 3] = np.where(holes > 0, 255, body[..., 3])
n.update(x=X0, y=Y0, w=X1 - X0, h=Y1 - Y0); save('Neck', big); save('Body', body)
(rig / 'rig.json').write_text(json.dumps(spec, indent=0)); print('neck now', X0, Y0, X1 - X0, Y1 - Y0)

# ---- 2. thighs: inner thighs taper together up to the hem (no dark triangle), soft skirt shadow ----
p = parts['Thighs']; t = load('Thighs'); H, W = t.shape[:2]; ty = p['y']
REF, TOP, HEM = 2830 - ty, 2696 - ty, 2700
def runs(row):
    d = np.diff(np.r_[0, (row > 128).astype(int), 0]); st, en = np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]
    return [(a_, b_) for a_, b_ in zip(st, en) if b_ - a_ > 20]
(ol, il), (ir, orr) = runs(t[REF, :, 3])[:2]
_, (oltop, _), (_, ortop) = None, runs(t[TOP, :, 3])[0], runs(t[TOP, :, 3])[-1]
xm = (il + ir) / 2; xs = np.arange(W) + 0.5; new = np.zeros((H, W), np.float32)
for y in range(REF):
    yab = y + ty; k = sm(2830, 2690, yab)                              # 0 at REF .. 1 at the hem: edges meet under it
    a_, b_ = il + (xm - il) * k, ir - (ir - xm) * k
    lo, hi = (oltop + 120, ortop - 120) if y >= TOP else (oltop, ortop)  # keep real outer contour below TOP
    new[y] = np.clip(np.minimum(xs - lo, a_ - xs) + 0.5, 0, 1) + np.clip(np.minimum(xs - b_, hi - xs) + 0.5, 0, 1)
keep = t[:REF, :, 3] / 255 * (np.arange(REF)[:, None] >= TOP)
alpha = np.maximum(np.clip(new[:REF], 0, 1), keep)
hole = ((t[:REF, :, 3] < 200) | (np.arange(REF)[:, None] < TOP)).astype(np.uint8) * 255  # ignore old band above TOP
seed = t[:REF, :, :3].astype(np.uint8).copy()
fill = cv2.inpaint(seed, hole, 9, cv2.INPAINT_TELEA).astype(np.float32)
t[:REF, :, :3] = np.where(hole[..., None] > 0, fill, t[:REF, :, :3]); t[:REF, :, 3] = alpha * 255
yy = np.arange(H) + ty
t[..., :3] *= (0.62 + 0.38 * sm(2672, 2770, yy))[:, None, None]          # skirt shadow under the hem
save('Thighs', t); print('thighs rebuilt, inner edges', il + p['x'], ir + p['x'])

# ---- 3. seam bleed: each layer grows 3px under the layers drawn after it ----
BODY = ['Body', 'Skirt', 'Thighs', 'Neck', 'UpperArm_L', 'Forearm_L', 'Hand_L', 'UpperArm_R', 'Forearm_R', 'Hand_R']
order = [q['name'] for q in spec['parts']]
for nm in BODY:
    q = parts[nm]; a = load(nm); al = a[..., 3] / 255
    later = np.zeros(al.shape, np.float32)
    for other in order[order.index(nm) + 1:]:
        if other not in BODY: continue
        o = parts[other]; oa = load(other)[..., 3] / 255
        x0, y0 = max(q['x'], o['x']), max(q['y'], o['y']); x1, y1 = min(q['x'] + q['w'], o['x'] + o['w']), min(q['y'] + q['h'], o['y'] + o['h'])
        if x0 >= x1 or y0 >= y1: continue
        later[y0 - q['y']:y1 - q['y'], x0 - q['x']:x1 - q['x']] = np.maximum(later[y0 - q['y']:y1 - q['y'], x0 - q['x']:x1 - q['x']], oa[y0 - o['y']:y1 - o['y'], x0 - o['x']:x1 - o['x']])
    solid = (al > 0.6).astype(np.uint8)
    grow = cv2.dilate(solid, np.ones((7, 7), np.uint8)).astype(bool) & (later > 0.05) & (al < 0.99)
    if not grow.any(): continue
    fill = cv2.inpaint(a[..., :3].astype(np.uint8), ((al < 0.6) * 255).astype(np.uint8), 3, cv2.INPAINT_TELEA).astype(np.float32)
    a[grow, :3] = np.where(al[grow, None] > 0.6, a[grow, :3], fill[grow]); a[grow, 3] = 255
    save(nm, a); print('bled', nm, int(grow.sum()), 'px under later layers')
