import numpy as np, cv2, torch, json, warnings
from PIL import Image
warnings.filterwarnings('ignore')
torch.set_num_threads(2)
W, H = 2048, 3072
rgb = np.array(Image.open('base2x.png').convert('RGB'))
alpha = np.array(Image.open('cut2x.png'))[..., 3]
# keep largest component only (drops stray background strip)
n, lab_, st, _ = cv2.connectedComponentsWithStats((alpha > 128).astype(np.uint8))
big = 1 + np.argmax(st[1:, cv2.CC_STAT_AREA])
alpha = np.where(lab_ == big, alpha, 0).astype(np.uint8)
alpha = cv2.morphologyEx(alpha, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
fg = alpha > 128
lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
L = lab[..., 0] * 100 / 255; A = lab[..., 1] - 128; B = lab[..., 2] - 128
C = np.hypot(A, B)
YY, XX = np.mgrid[0:H, 0:W]
lama = torch.jit.load('big-lama.pt', map_location='cpu')

def poly(pts, dil=0):
    m = np.zeros((H, W), np.uint8)
    cv2.fillPoly(m, [np.array(pts, np.int32)], 1)
    if dil: m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*dil+1, 2*dil+1)))
    return m.astype(bool)

def ellipse(cx, cy, rx, ry):
    return ((XX - cx) / rx) ** 2 + ((YY - cy) / ry) ** 2 <= 1

def mirror_m(a): return np.roll(a[:, ::-1], 2088 - (W - 1), axis=1)
def dil(m, r): return cv2.dilate(m.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*r+1, 2*r+1))).astype(bool)

def fill(img, hole, bg_outside=None, keep=None, margin=48, scale=1.0):
    """LaMa-inpaint `hole`. Pixels outside `keep` are replaced by bg_outside colour so context stays on-material."""
    ys, xs = np.where(hole)
    if len(ys) == 0: return img
    y0, y1 = max(ys.min()-margin, 0), min(ys.max()+margin, H); x0, x1 = max(xs.min()-margin, 0), min(xs.max()+margin, W)
    crop = img[y0:y1, x0:x1].astype(np.float32) / 255
    hm = hole[y0:y1, x0:x1].astype(np.float32)
    if keep is not None and bg_outside is not None:
        k = keep[y0:y1, x0:x1]
        crop[~k & (hm < .5)] = np.array(bg_outside, np.float32) / 255
    h, w = hm.shape
    if scale != 1:
        crop_s = cv2.resize(crop, (int(w*scale), int(h*scale)), interpolation=cv2.INTER_AREA)
        hm_s = (cv2.resize(hm, (int(w*scale), int(h*scale))) > 0.01).astype(np.float32)
    else: crop_s, hm_s = crop, hm
    hs, ws = hm_s.shape; ph, pw = (8 - hs % 8) % 8, (8 - ws % 8) % 8
    crop_s = crop_s * (1 - hm_s[..., None])
    ci = np.pad(crop_s, ((0, ph), (0, pw), (0, 0)), mode='reflect'); mi = np.pad(hm_s, ((0, ph), (0, pw)))
    with torch.no_grad():
        o = lama(torch.from_numpy(ci).permute(2, 0, 1)[None], torch.from_numpy(mi)[None, None])
    o = o[0].permute(1, 2, 0).numpy()[:hs, :ws]
    if o.max() > 2: o = o / 255
    if scale != 1: o = cv2.resize(o, (w, h), interpolation=cv2.INTER_CUBIC)
    out = img.copy()
    reg = out[y0:y1, x0:x1].astype(np.float32) / 255
    sm = cv2.GaussianBlur(hm, (5, 5), 0)[..., None]
    sm = np.maximum(sm, hm[..., None])
    reg = reg * (1 - sm) + np.clip(o, 0, 1) * sm
    out[y0:y1, x0:x1] = (reg * 255).round().astype(np.uint8)
    return out

layers = []  # (name, rgba, visible)
def add(name, img, mask, feather=1.0, visible=True, base_alpha=None):
    m = mask.astype(np.float32)
    if feather: m = np.maximum(cv2.GaussianBlur(m, (0, 0), feather) * 1.0, 0)
    m = np.clip(m, 0, 1)
    if base_alpha is not None: m = m * base_alpha
    rgba = np.dstack([img, (m * 255).round().astype(np.uint8)])
    layers.append((name, rgba, visible)); print('layer', name, int(mask.sum()), flush=True)

afg = alpha.astype(np.float32) / 255
from scipy.ndimage import median_filter, gaussian_filter1d
def row_hull(mask, y0, y1, k=41, minpx=10):
    lo = np.full(H, np.nan); hi = np.full(H, np.nan)
    for y in range(y0, y1):
        xs = np.where(mask[y])[0]
        if len(xs) > minpx: lo[y], hi[y] = xs.min(), xs.max()
    ys = np.arange(H); ok = ~np.isnan(lo)
    if ok.sum() < 2: return np.zeros((H, W), bool)
    r = np.zeros((H, W), bool)
    yr = np.arange(ys[ok].min(), ys[ok].max() + 1)
    l = np.interp(yr, ys[ok], lo[ok]); h = np.interp(yr, ys[ok], hi[ok])
    l = gaussian_filter1d(median_filter(l, k), k / 4); h = gaussian_filter1d(median_filter(h, k), k / 4)
    for y, a_, b_ in zip(yr, l, h): r[y, int(a_):int(b_) + 1] = True
    return r

# ---------- regions ----------
face_poly = [(860,380),(852,510),(880,590),(930,650),(990,695),(1050,712),(1110,695),(1170,640),(1210,570),(1222,500),(1218,380),(1160,270),(1050,240),(930,270)]
face = poly(face_poly)
skin = fg & (L > 45) & (A > 6) & (C > 10)
dark = fg & (L < 38)
light = fg & (C <= 12) & (L > 55)
SKIRT_TOP = 1752
# torso hull from shirt + chest skin, rows 760..SKIRT_TOP
shirtish = fg & (C <= 12) & (L > 50) & ~skin & (YY > 760) & (YY < SKIRT_TOP) & (XX > 470) & (XX < 1580)
neckchest = skin & (YY > 700) & (YY < 1150) & (XX > 930) & (XX < 1170)
core = cv2.morphologyEx((shirtish | neckchest).astype(np.uint8), cv2.MORPH_OPEN, np.ones((9, 9), np.uint8)).astype(bool)
hull = row_hull(core, 760, SKIRT_TOP, k=61, minpx=30)
# arms: skin outside hull, below shoulders
legzone = (YY > 2640) & (XX >= 548 + (YY - 2680) * 0.12) & (XX <= 1512 - (YY - 2680) * 0.05)
armskin = skin & ~hull & (YY > 1150) & (YY < 2900) & ~ellipse(1048, 900, 140, 260) & ~legzone & ((XX < 680) | (XX > 1400))
def largest(m):
    n_, lb, st_, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8))
    return np.isin(lb, [i for i in range(1, n_) if st_[i, cv2.CC_STAT_AREA] >= 4000]) if n_ > 1 else m
armL_all = largest(armskin & (XX < 1024)); armR_all = largest(armskin & (XX >= 1024))
# sleeves: light pixels outside torso core near shoulders
legs = skin & legzone
skirt_m = fg & (YY >= SKIRT_TOP - 10) & ~skin & ~legs & ~armskin & (XX > 520) & (XX < 1560)
skirt_m = cv2.morphologyEx(skirt_m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)).astype(bool)
watch = fg & ~skin & (XX > 1540) & (XX < 1720) & (YY > 2250) & (YY < 2370)
skirt_m &= ~watch
skirt_m &= (YY < 2700)
armR_all |= watch & False

# chain / pendant
chain_zone = poly([(930,760),(1170,760),(1170,960),(1120,1120),(990,1120),(930,960)])
chain = chain_zone & fg & (C < 11) & (L > 30) & (L < 82)
chain |= fg & ellipse(1046, 1040, 34, 62) & ~skin & ~(L > 86)
chain = cv2.morphologyEx(chain.astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8)).astype(bool)
_n, _lb, _st, _ = cv2.connectedComponentsWithStats(chain.astype(np.uint8))
chain = np.isin(_lb, [i for i in range(1, _n) if _st[i, cv2.CC_STAT_AREA] >= 40])

# hair = everything in upper region not claimed
eyeL_poly = [(905,437),(917,425),(935,416),(955,414),(975,417),(987,432),(996,451),(980,450),(955,452),(930,450),(912,444)]
eyeR_poly = [(2088-x, y) for x, y in eyeL_poly]
browband = ellipse(945, 382, 64, 14)
browL_exact = browband & (L < 52)
eyezoneL = poly(eyeL_poly, 9); eyezoneR = poly(eyeR_poly, 9)
lipzone = ellipse(1048, 614, 60, 28) & ((A > 14) & (C > 18) | (L < 40))
claimed_face_skin = face & skin & ~dark
neck_poly = poly([(975,640),(1125,640),(1150,780),(1180,870),(920,870),(950,780)])
neck_skin = skin & neck_poly & ~face
hair = fg & (YY < SKIRT_TOP + 40) & ~claimed_face_skin & ~neck_skin & ~armL_all & ~armR_all & ~chain
hair &= ~(hull & ~dark & ~(L < 48))            # shirt/chest inside hull is body, unless dark
hair &= ~(face & ~(dark | (L < 48)))           # inside face only dark = hair strands
# facial features are not hair
_unused = [(905,437),(917,425),(935,416),(955,414),(975,417),(987,432),(996,451),(980,450),(955,452),(930,450),(912,444)]
eyeR_poly = [(2088-x, y) for x, y in eyeL_poly]
feat = eyezoneL | (eyezoneR & (L >= 30)) | browL_exact | lipzone | ellipse(896, 487, 7, 7)
feat_hole = dil(eyezoneL, 3) | dil(eyezoneR, 3) | dil(browL_exact, 4) | dil(mirror_m(browL_exact), 4) | dil(lipzone, 4) | ellipse(896, 487, 7, 7)
nostr = ellipse(1048, 545, 40, 18)
hair_raw = hair.copy()
hair &= ~(feat & face) & ~(nostr)
hair = cv2.morphologyEx(hair.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)).astype(bool)
hair_on_face = hair & face

# ---------- BackHair: silhouette filled ----------
sil = row_hull(hair, 100, SKIRT_TOP, k=31, minpx=4) & (dil(fg, 6))
sil |= hair
hole = sil & ~hair
hair_col = np.median(rgb[hair & (L < 30)], 0)
hw = hair.astype(np.float32)
num = cv2.GaussianBlur(rgb.astype(np.float32) * hw[..., None], (0, 0), 30); den = cv2.GaussianBlur(hw, (0, 0), 30)[..., None]
blurfill = np.where(den > 1e-3, num / np.maximum(den, 1e-3), hair_col) * 0.85
backhair_img = np.where(hole[..., None], blurfill, rgb).clip(0, 255).astype(np.uint8)
add('BackHair', backhair_img, sil, base_alpha=None)

# ---------- Legs (extend up under skirt) ----------
legs = cv2.morphologyEx(legs.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8)).astype(bool)
legs_ext = legs | (dil(legs, 60) & (YY < 2696) & (XX > 560) & (XX < 1520))
legs_ext &= (YY > 2560)
legs_ok = legs & (L > 45) & ~dil(fg & (L < 30), 4)
img = fill(rgb, legs_ext & ~legs_ok, bg_outside=np.median(rgb[legs_ok], 0), keep=legs_ok)
add('Thighs', img, legs_ext)

# ---------- Skirt (fill under hair tips / arms) ----------
skirt_hull = row_hull(skirt_m, SKIRT_TOP - 10, 2760, k=21, minpx=20) & dil(skirt_m, 22)
skirt_hull |= skirt_m
skirt_hull &= (YY < 2706) & ~(legzone & (L > 40))
img = fill(rgb, skirt_hull & ~skirt_m, bg_outside=np.median(rgb[skirt_m], 0), keep=skirt_m)
add('Skirt', img, skirt_hull)

# ---------- Body (shirt + chest), filled under hair & chain ----------
shoulder_top = np.full(W, 760.0)
xl = np.clip((930 - XX[0]) / (930 - 500), 0, 1); xr = np.clip((XX[0] - 1166) / (1596 - 1166), 0, 1)
shoulder_top = np.maximum(shoulder_top, 800 + 105 * np.sin(np.maximum(xl, xr) * np.pi / 2) * (np.maximum(xl, xr) > 0))
shoulder_top[(XX[0] <= 930) & (XX[0] > 900) | (XX[0] >= 1166) & (XX[0] < 1196)] = 790
body = (hull | (shirtish & dil(hull, 120))) & ~face & (YY < SKIRT_TOP + 30) & ~armL_all & ~armR_all & (YY >= shoulder_top[None, :])
body |= skin & (YY > 820) & (YY < 1150) & (XX > 900) & (XX < 1200)
from scipy.ndimage import binary_fill_holes
body = row_hull(body, 760, SKIRT_TOP + 30, k=21, minpx=10) & (YY >= shoulder_top[None, :]) & ~armL_all & ~armR_all
body = binary_fill_holes(body) & ~legs
body_known = body & (((C <= 10) & (L > 62)) | (skin & (L > 55))) & ~dil(dark, 8) & ~chain
body_img = fill(rgb, body & ~body_known, bg_outside=np.median(rgb[body_known & (C <= 10)], 0), keep=body_known, margin=64, scale=0.6)
add('Body', body_img, body)

# ---------- Arms ----------
for side, arm in (('L', armL_all), ('R', armR_all)):
    arm = cv2.morphologyEx(arm.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8)).astype(bool)
    up = arm & (YY < 1830); fo = arm & (YY >= 1790) & (YY < 2430); ha = arm & (YY >= 2390)
    add(f'UpperArm_{side}', rgb, up); add(f'Forearm_{side}', rgb, fo); add(f'Hand_{side}', rgb, ha)
add('Watch', rgb, watch)

# ---------- Neck (extended up under chin) ----------
neck_full = neck_poly & ~(YY > 880)
neck_full |= ellipse(1050, 700, 72, 105) & (YY > 600)
neck_known = neck_skin & (L > 55) & ~dil(dark, 4) & ~chain
img_neck = fill(rgb, neck_full & ~neck_known, bg_outside=np.median(rgb[neck_known], 0), keep=neck_known)
_sh = (0.80 + 0.20 * np.clip((YY - 650) / 110, 0, 1))[..., None]
img_neck = np.where((neck_full & face)[..., None], img_neck * _sh, img_neck).astype(np.uint8)
add('Neck', img_neck, neck_full)
add('Chain', rgb, chain, feather=0.6)

# ---------- Face base ----------
_zone = (poly(eyeL_poly, 16) | poly(eyeR_poly, 16) | dil(browband, 6) | dil(mirror_m(browband), 6) | dil(lipzone, 6)).astype(np.uint8)
_L8 = np.clip(L * 2.55, 0, 255).astype(np.uint8)
_L8 = cv2.inpaint(_L8, _zone, 12, cv2.INPAINT_TELEA)
Lref = cv2.GaussianBlur(cv2.medianBlur(_L8, 31), (0, 0), 6).astype(np.float32) / 2.55
drk = np.clip((Lref - L - 6) / 16, 0, 1)            # soft darkness vs local skin
eyeL = poly(eyeL_poly); eyeRo = poly(eyeR_poly)
lidzoneL = poly(eyeL_poly, 13) & ~eyeL
lidzoneL |= poly([(905,447),(1000,452),(995,482),(905,480)]) & ~eyeL
upL = lidzoneL & (YY < 444); loL = lidzoneL & (YY >= 444)
irisL0 = ellipse(947.5, 438.5, 19.5, 18)
lashin = eyeL & ~irisL0 & (YY < 442) & (drk > .35)
lashin = dil(lashin, 1) & eyeL & ~irisL0 & (YY < 442) & (drk > .15)
_top = np.full(W, 10**6)
for x in range(890, 1010):
    ys_ = np.where(lashin[:, x])[0]
    if len(ys_): _top[x] = ys_.min()
ew_mask = eyeL & (YY >= _top[None, :])
lidzoneL |= lashin; upL = lidzoneL & (YY < 444)
lidA = np.where(lidzoneL, drk, 0)
_sk = (XX > 880) & (XX < 1010) & (YY > 396) & (YY < 412) & (L > 34)
Lskin_brow = float(np.median(L[_sk]))
browA = np.where(browband & (L > 9), np.clip((Lskin_brow - L - 8) / 18, 0, 1), 0)
lidzoneR_orig = (poly(eyeR_poly, 13) | poly([(2088-905,447),(2088-1000,452),(2088-995,482),(2088-905,480)])) & ~eyeRo
hair_cand = face & ((L < 42) | (C < 11)) & ~eyeL & ~eyeRo & ~lidzoneL & ~dil(browband, 3) & ~lipzone
feat_hole = (dil(eyeL, 3) | dil(eyeRo, 3) | dil(lidA > .08, 3) | dil(lidzoneR_orig & (drk > .08), 3) | dil(browA > .08, 3)
             | dil(mirror_m(browA > .08), 3) | dil(dil(browband, 3) & ~mirror_m(browband) & (XX > 1048) & (drk > .08), 3)
             | dil(lipzone, 4) | ellipse(896, 487, 7, 7) | dil(hair_cand, 3) | (face & (YY < 372) & ((drk > .05) | (C < 12))))
face_known = face & ~feat_hole
face_hole = face & ~face_known
skin_col = np.median(rgb[face_known], 0)
face_img = fill(rgb, face_hole, bg_outside=skin_col, keep=face_known, margin=40)
ez = (poly(eyeL_poly, 10) | poly(eyeR_poly, 10)).astype(np.uint8)
tel = cv2.inpaint(face_img, ez, 15, cv2.INPAINT_TELEA)
tel = cv2.GaussianBlur(tel, (0, 0), 3)
w_ = cv2.GaussianBlur(ez.astype(np.float32), (0, 0), 3)[..., None]
face_img = (face_img * (1 - w_) + tel * w_).astype(np.uint8)
add('Face', face_img, face)

# mole
add('Mole', rgb, ellipse(896, 487, 5, 5) & (L < 60), feather=0.8)

# blush (generated, hidden)
bl = np.zeros((H, W), np.float32)
for cx in (928, 1168):
    bl += np.exp(-(((XX - cx) / 50.) ** 2 + ((YY - 560) / 24.) ** 2))
blimg = np.zeros((H, W, 3), np.uint8); blimg[:] = (232, 110, 125)
layers.append(('Blush', np.dstack([blimg, (np.clip(bl, 0, 1) * 150).astype(np.uint8)]), False)); print('layer Blush')

# ---------- Eyes ----------
eyeL = poly(eyeL_poly)
irisL = ellipse(947.5, 438.5, 19.5, 18)
sclera_hole = irisL & eyeL
ew_img = fill(rgb, (dil(sclera_hole, 2) | dil(lashin, 1)) & eyeL, bg_outside=np.median(rgb[eyeL & ~irisL & (L > 55)], 0), keep=ew_mask & ~dil(irisL, 2) & ~dil(lashin, 1), margin=20)
iris_known = irisL & eyeL
iris_img = fill(rgb, irisL & ~iris_known, bg_outside=np.median(rgb[iris_known], 0), keep=iris_known, margin=12)
hl = irisL & eyeL & (L > 80)
band_up = upL & (lidA > .02); band_lo = loL & (lidA > .02); lashes_lo = np.zeros_like(band_lo)

def mirror(img_or_mask):
    a = img_or_mask[:, ::-1]
    return np.roll(a, 2088 - (W - 1), axis=1)   # x' = 2088 - x

for side in ('L', 'R'):
    if side == 'L':
        add('EyeWhite_L', ew_img, ew_mask, feather=0.7)
        add('Iris_L', iris_img, irisL, feather=0.7)
        add('Highlight_L', rgb, hl, feather=0.5)
        add('UpperLid_L', rgb, band_up, feather=0, base_alpha=lidA)
        add('LowerLid_L', rgb, band_lo, feather=0, base_alpha=lidA)
    else:
        add('EyeWhite_R', mirror(ew_img), mirror(ew_mask), feather=0.7)
        dx, dy = int(round(1138 - 947.5)), int(round(436 - 438.5))
        sh = lambda a: np.roll(np.roll(a, dx, axis=1), dy, axis=0)
        add('Iris_R', sh(iris_img), sh(irisL), feather=0.7)
        add('Highlight_R', sh(rgb), sh(hl), feather=0.5)
        add('UpperLid_R', mirror(rgb), mirror(band_up), feather=0, base_alpha=mirror(lidA))
        add('LowerLid_R', mirror(rgb), mirror(band_lo), feather=0, base_alpha=mirror(lidA))

# ---------- Brows ----------
_tap = np.clip((XX - 902) / 14, 0, 1) * np.clip((996 - XX) / 10, 0, 1)
browA = browA * _tap
_core = cv2.morphologyEx((browA > .25).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
_core = cv2.dilate(_core, np.ones((5, 5), np.uint8)).astype(bool)
browA = np.where(_core, browA, 0)
browL = browA > .02
add('Brow_L', rgb, browL, feather=0, base_alpha=browA)
add('Brow_R', mirror(rgb), mirror(browL), feather=0, base_alpha=mirror(browA))

# ---------- Mouth ----------
mbox = ellipse(1048, 614, 62, 30)
lips = mbox & (((A > 14) & (C > 18)) | (L < 40))
lips = cv2.morphologyEx(lips.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)).astype(bool)
lips = cv2.morphologyEx(lips.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)).astype(bool)
# split on darkest row per column
line_y = np.full(W, 610)
for x in range(985, 1110):
    col = L[598:624, x]; line_y[x] = 598 + int(np.argmin(col))
upper = lips & (YY <= line_y[None, :]); lower = lips & (YY > line_y[None, :])
inner = ellipse(1048, 613, 48, 19)
inner_img = np.zeros((H, W, 3), np.uint8)
g = np.clip((YY - 594) / 38., 0, 1)[..., None]
inner_img[:] = ((1 - g) * np.array([70, 18, 28]) + g * np.array([150, 55, 70])).astype(np.uint8)
_lh = np.zeros((H, W), np.uint8)
_cnts, _ = cv2.findContours(lips.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
cv2.fillPoly(_lh, [cv2.convexHull(np.vstack(_cnts))], 1)
inner = inner & cv2.erode(_lh, np.ones((7, 7), np.uint8)).astype(bool)
teeth = ellipse(1048, 600, 34, 8) & inner
teeth_img = np.zeros((H, W, 3), np.uint8); teeth_img[:] = (226, 216, 214)
add('MouthInner', inner_img, inner, feather=1.2)
add('Teeth', teeth_img, teeth, feather=1.0)
add('LipLower', rgb, lower, feather=0.8)
add('LipUpper', rgb, upper, feather=0.8)

# ---------- Front hair (soft alpha from difference vs filled base) ----------
def labf(x): 
    l = cv2.cvtColor(x, cv2.COLOR_RGB2LAB).astype(np.float32); l[..., 0] *= 100 / 255; l[..., 1:] -= 128; return l
LO = labf(rgb)
dF = np.linalg.norm(LO - labf(face_img), axis=2); dB = np.linalg.norm(LO - labf(body_img), axis=2)
soft = np.zeros((H, W), np.float32)
featx = eyeL | eyeRo | (lidzoneL & (lidA > .05)) | (lidzoneR_orig & (drk > .05)) | (browA > .05) | (dil(browband, 3) & (XX > 1048) & (drk > .05)) | lips | ellipse(896, 487, 6, 6) | nostr
fsoft = np.clip((dF - 7) / 12, 0, 1); fsoft[featx & ~((L < 30) & poly(eyeR_poly, 12))] = 0
soft[face] = fsoft[face]
Lb = labf(body_img)[..., 0]
bsoft = np.clip((dB - 8) / 14, 0, 1) * np.clip((Lb - LO[..., 0] - 4) / 10, 0, 1) * np.clip((74 - LO[..., 0]) / 14, 0, 1); bsoft[chain] = 0
soft[body & ~face] = bsoft[body & ~face]
rest = fg & ~face & ~body & ~legs & ~skirt_hull & ~armL_all & ~armR_all & ~watch & ~neck_full & (YY < SKIRT_TOP + 40)
soft[rest] = (afg * np.clip((74 - LO[..., 0]) / 14, 0, 1))[rest]
nk = neck_full & ~face & ~body
soft[nk] = np.clip((np.linalg.norm(LO - labf(img_neck), axis=2)[nk] - 8) / 14, 0, 1)
soft = cv2.GaussianBlur(soft, (3, 3), 0)
hm = soft > 0.04
strand_zone = poly([(1030,360),(1110,360),(1120,470),(1095,560),(1040,520)])
face_strand = hm & face & strand_zone
bangs = hm & ~face_strand & ((dil(face, 24) & (YY < 720)) | ((YY < 420) & (XX > 860) & (XX < 1240)))
side_front = hm & ~bangs & ~face_strand & (YY > 420)
add('SideHair_L', rgb, side_front & (XX < 1048), feather=0, base_alpha=soft)
add('SideHair_R', rgb, side_front & (XX >= 1048), feather=0, base_alpha=soft)
add('Bangs', rgb, bangs, feather=0, base_alpha=soft)
add('FaceStrand', rgb, face_strand, feather=0, base_alpha=soft)

# neck: keep original pixels wherever the neck is actually visible
for _i, (_n, _r, _v) in enumerate(layers):
    if _n == 'Neck':
        _vis = neck_full & ~face & (soft < 0.3) & fg & ~chain
        _w = cv2.GaussianBlur(_vis.astype(np.float32), (0, 0), 2)[..., None]
        _r[..., :3] = (rgb * _w + _r[..., :3] * (1 - _w)).astype(np.uint8)
# trim face base to the real face contour (no straight polygon edges under hair)
from scipy.ndimage import binary_fill_holes as _bfh
_edge = face & ~cv2.erode(face.astype(np.uint8), np.ones((57, 57), np.uint8)).astype(bool)
_trim = face & ~(_edge & (soft > 0.45) & ~skin)
_trim = cv2.morphologyEx(_trim.astype(np.uint8), cv2.MORPH_OPEN, np.ones((7, 7), np.uint8)).astype(bool)
_trim = _bfh(_trim)
for _i, (_n, _r, _v) in enumerate(layers):
    if _n == 'Face':
        _a = cv2.GaussianBlur(_trim.astype(np.float32), (0, 0), 1.5)
        _r[..., 3] = (_r[..., 3].astype(np.float32) * np.clip(_a * 1.15, 0, 1)).astype(np.uint8)
# rebuild BackHair from final soft hair
hw = np.clip(soft, 0, 1) * (YY < SKIRT_TOP + 40)
num = cv2.GaussianBlur(rgb.astype(np.float32) * hw[..., None], (0, 0), 30); den = cv2.GaussianBlur(hw, (0, 0), 30)[..., None]
bf = np.where(den > 1e-3, num / np.maximum(den, 1e-3), hair_col) * 0.8
sil2 = row_hull(hw > .5, 100, SKIRT_TOP, k=31, minpx=4) & dil(fg, 6) | (hw > .5)
w_ = np.clip(hw, 0, 1); w_[(body | face | neck_full) & (w_ < .6)] = 0; w_ = w_[..., None]
bh = (rgb * w_ + bf * (1 - w_)).clip(0, 255).astype(np.uint8)
layers[0] = ('BackHair', np.dstack([bh, (cv2.GaussianBlur(sil2.astype(np.float32), (0, 0), 1) * 255).astype(np.uint8)]), True)
np.savez_compressed('layers.npz', **{f'{i:02d}_{n}': r for i, (n, r, v) in enumerate(layers)})
json.dump([(n, v) for n, r, v in layers], open('layers.json', 'w'))
print('DONE', len(layers))
