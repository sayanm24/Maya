// maya-rig.js — zero-dependency WebGL2 2D mesh-deform rig for Maya.
// Coordinates are in source-image pixels (2048x3072). Params are set with rig.set(name, value).

export const PARAMS = {
  HeadX: [-1, 1, 0], HeadY: [-1, 1, 0], HeadZ: [-1, 1, 0],
  BodyX: [-1, 1, 0], BodyY: [-1, 1, 0], BodyZ: [-1, 1, 0], Breath: [0, 1, 0],
  EyeL_Open: [0, 1, 1], EyeR_Open: [0, 1, 1], EyeSmile: [0, 1, 0], EyeX: [-1, 1, 0], EyeY: [-1, 1, 0],
  BrowL_Y: [-1, 1, 0], BrowR_Y: [-1, 1, 0], BrowForm: [-1, 1, 0],
  MouthOpen: [0, 1, 0], MouthForm: [-1, 1, 0], MouthWide: [-1, 1, 0],
  Blush: [0, 1, 0], ArmL_Pose: [0, 1, 0], ArmR_Pose: [0, 1, 0],
  // arms (L = viewer's left = Maya's right hand). Up: upper arm swing (+ out), Bend: elbow (0 straight .. 1 = 155°),
  // Fore: forearm toward the camera (foreshortening), Wrist: hand twist (+ inward)
  ArmL_Up: [-1, 1, 0], ArmL_Bend: [0, 1, 0], ArmL_Fore: [0, 1, 0], ArmL_Wrist: [-1, 1, 0],
  ArmR_Up: [-1, 1, 0], ArmR_Bend: [0, 1, 0], ArmR_Fore: [0, 1, 0], ArmR_Wrist: [-1, 1, 0],
  Shrug: [0, 1, 0], ShirtTug: [0, 1, 0],
  HandL_Open: [-1, 1, 0], HandR_Open: [-1, 1, 0], // fingers: -1 pinch .. 0 relaxed .. 1 open
};

const clamp = (v, a, b) => Math.min(b, Math.max(a, v));
const smooth = (e0, e1, x) => { const t = clamp((x - e0) / (e1 - e0), 0, 1); return t * t * (3 - 2 * t); };
const lerp = (a, b, t) => a + (b - a) * t;

// ---------- static geometry of the face (image px) ----------
const EYE_L = { outer: [905, 437], inner: [996, 451],
  up: [[905,437],[917,425],[935,416],[955,414],[975,417],[987,432],[996,451]],
  lo: [[905,437],[912,444],[930,450],[955,452],[980,450],[996,451]], iris: [947.5, 438.5] };
const mirrorPts = (pts) => pts.map(([x, y]) => [2088 - x, y]).reverse();
const EYE_R = { up: mirrorPts(EYE_L.up), lo: mirrorPts(EYE_L.lo), iris: [1138, 436] };
function polyY(pts, x) { // piecewise-linear y(x) over sorted pts, clamped
  if (x <= pts[0][0]) return pts[0][1];
  for (let i = 1; i < pts.length; i++) if (x <= pts[i][0]) {
    const [x0, y0] = pts[i - 1], [x1, y1] = pts[i]; return y0 + (y1 - y0) * (x - x0) / (x1 - x0); }
  return pts[pts.length - 1][1];
}
const MOUTH = { x0: 992, x1: 1104, line: 610 };
// arm joints (image px). dir: +1 when "inward" is +x
export const ARM = {
  L: { S: [540, 1110], E: [544, 1810], W: [440, 2405], C: [445, 2590], dir: 1 },
  R: { S: [1530, 1110], E: [1522, 1810], W: [1620, 2405], C: [1615, 2590], dir: -1 },
};
for (const A of Object.values(ARM)) { const dx = A.W[0] - A.E[0], dy = A.W[1] - A.E[1], l = Math.hypot(dx, dy);
  A.u = [dx / l, dy / l]; A.L2 = l; A.L1 = Math.hypot(A.E[0] - A.S[0], A.E[1] - A.S[1]); }
const rotAbout = (x, y, c, a) => { const dx = x - c[0], dy = y - c[1], cs = Math.cos(a), sn = Math.sin(a);
  return [c[0] + dx * cs - dy * sn, c[1] + dx * sn + dy * cs]; };
const sAng = (ax, ay, bx, by) => Math.atan2(ax * by - ay * bx, ax * bx + ay * by); // signed angle a -> b
const BROW_L = { x0: 902, x1: 996, cy: 382 }, BROW_R = { x0: 2088 - 996, x1: 2088 - 902, cy: 382 };

// ---------- WebGL ----------
const VS = `#version 300 es
in vec2 aPos; in vec2 aUv; uniform vec4 uView; out vec2 vUv;
void main(){ vUv=aUv; vec2 p=aPos*uView.xy+uView.zw; gl_Position=vec4(p.x,-p.y,0.,1.); }`;
const FS = `#version 300 es
precision mediump float; in vec2 vUv; uniform sampler2D uTex; uniform float uOpacity; uniform float uCut; out vec4 o;
void main(){ vec4 c=texture(uTex,vUv)*uOpacity; if(c.a<uCut) discard; o=c; }`;

function compile(gl, type, src) { const s = gl.createShader(type); gl.shaderSource(s, src); gl.compileShader(s);
  if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s)); return s; }

export class MayaRig {
  constructor(canvas, base = '.') {
    this.canvas = canvas; this.base = base;
    this.p = {}; for (const k in PARAMS) this.p[k] = PARAMS[k][2];
    this.view = { x0: 330, y0: 0, x1: 1720, y1: 3072 }; // framing in image px
    this.time = 0;
    this.phys = {};
    this.turnFollow = 0.75; // 0..1: higher = less far-side squash on head turn (0.75 ≈ 10%)
  }
  set(name, v) { if (name in PARAMS) this.p[name] = clamp(v, PARAMS[name][0], PARAMS[name][1]); }
  get(name) { return this.p[name]; }

  async load() {
    const gl = this.gl = this.canvas.getContext('webgl2', { premultipliedAlpha: true, alpha: true, stencil: true, antialias: true });
    if (!gl) throw new Error('WebGL2 not available');
    const pr = this.prog = gl.createProgram();
    gl.attachShader(pr, compile(gl, gl.VERTEX_SHADER, VS)); gl.attachShader(pr, compile(gl, gl.FRAGMENT_SHADER, FS));
    gl.linkProgram(pr); gl.useProgram(pr);
    this.loc = { aPos: gl.getAttribLocation(pr, 'aPos'), aUv: gl.getAttribLocation(pr, 'aUv'),
      uView: gl.getUniformLocation(pr, 'uView'), uOpacity: gl.getUniformLocation(pr, 'uOpacity'), uCut: gl.getUniformLocation(pr, 'uCut') };
    const rig = await (await fetch(`${this.base}/rig.json`)).json();
    this.parts = await Promise.all(rig.parts.map((d) => this._loadPart(d)));
    this.byName = Object.fromEntries(this.parts.map((p) => [p.name, p]));
  }

  async _loadPart(d) {
    const gl = this.gl;
    const img = new Image(); img.src = `${this.base}/${d.file}`; await img.decode();
    const tex = gl.createTexture(); gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, true);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, img);
    gl.generateMipmap(gl.TEXTURE_2D);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    // grid mesh
    const nx = Math.max(2, Math.ceil(d.w / d.cell) + 1), ny = Math.max(2, Math.ceil(d.h / d.cell) + 1);
    const rest = new Float32Array(nx * ny * 2), uv = new Float32Array(nx * ny * 2);
    for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
      const k = (j * nx + i) * 2, u = i / (nx - 1), v = j / (ny - 1);
      rest[k] = d.x + u * d.w; rest[k + 1] = d.y + v * d.h; uv[k] = u; uv[k + 1] = v; }
    const idx = new Uint32Array((nx - 1) * (ny - 1) * 6); let n = 0;
    for (let j = 0; j < ny - 1; j++) for (let i = 0; i < nx - 1; i++) {
      const a = j * nx + i, b = a + 1, c = a + nx, e = c + 1; idx.set([a, b, c, b, e, c], n); n += 6; }
    const vao = gl.createVertexArray(); gl.bindVertexArray(vao);
    const pb = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, pb); gl.bufferData(gl.ARRAY_BUFFER, rest, gl.DYNAMIC_DRAW);
    gl.enableVertexAttribArray(this.loc.aPos); gl.vertexAttribPointer(this.loc.aPos, 2, gl.FLOAT, false, 0, 0);
    const ub = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, ub); gl.bufferData(gl.ARRAY_BUFFER, uv, gl.STATIC_DRAW);
    gl.enableVertexAttribArray(this.loc.aUv); gl.vertexAttribPointer(this.loc.aUv, 2, gl.FLOAT, false, 0, 0);
    const ib = gl.createBuffer(); gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, ib); gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, idx, gl.STATIC_DRAW);
    gl.bindVertexArray(null);
    return { ...d, tex, vao, pb, rest, pos: new Float32Array(rest.length), count: idx.length };
  }

  // ---------- transforms ----------
  // Pseudo-3D turn. Old asin version folded the mesh past the silhouette (far side squashed ~30%).
  // Now: centre shifts most, edges shift EDGE_FOLLOW of it; parabolic falloff keeps it monotonic (no folds).
  _cyl(d, R, ang) { const r = clamp(d / R, -1, 1), EDGE_FOLLOW = this.turnFollow;
    const shift = R * Math.sin(ang) * (EDGE_FOLLOW + (1 - EDGE_FOLLOW) * (1 - r * r));
    return shift + r * R * (Math.cos(ang) - 1); }

  _head(x, y, z, out) { const P = this.p;
    const th = P.HeadX * 0.30, ph = -P.HeadY * 0.20, rz = -P.HeadZ * 0.15;
    let nx = x + this._cyl(x - 1048, 205, th) + z * 95 * Math.sin(th);
    let ny = y + this._cyl(y - 470, 270, ph) + z * 70 * Math.sin(ph);
    const dx = nx - 1048, dy = ny - 780, c = Math.cos(rz), s = Math.sin(rz);
    out[0] = 1048 + dx * c - dy * s; out[1] = 780 + dx * s + dy * c; }

  _body(x, y, z, out) { const P = this.p;
    const w = smooth(2780, 2150, y);
    const th = P.BodyX * 0.10;
    let nx = x + (this._cyl(x - 1048, 560, th) + z * 40 * Math.sin(th)) * w;
    let ny = y - P.BodyY * 14 * smooth(2400, 1200, y);
    const br = P.Breath, chest = smooth(1850, 950, y);
    ny -= br * 7 * chest; nx += (x - 1048) * br * 0.006 * chest;
    const rz = -P.BodyZ * 0.06 * w, dx = nx - 1048, dy = ny - 2250, c = Math.cos(rz), s = Math.sin(rz);
    out[0] = 1048 + dx * c - dy * s; out[1] = 2250 + dx * s + dy * c; }

  // ---------- arms: skinned 2-bone chain (upper arm -> forearm -> hand) ----------
  _armAngles(side) { const P = this.p, A = ARM[side], d = A.dir, t = this.time;
    const pose = P[`Arm${side}_Pose`];
    return { up: d * (P[`Arm${side}_Up`] * 0.4 - pose * 0.1 + 0.0012 * Math.sin(t * 0.7 + (side === 'L' ? 0 : 2))),
      bend: -d * (P[`Arm${side}_Bend`] * 2.7 + pose * 0.12), f: P[`Arm${side}_Fore`] * 0.6,
      wr: -d * P[`Arm${side}_Wrist`] * 0.9, sh: P.Shrug * 16 }; }
  // wF: forearm weight, wH: hand weight (linear-blend skinning keeps elbow / wrist bends smooth)
  _armXf(x, y, side, wF, wH, out, ang) { const A = ARM[side], g = ang || this._armAngles(side);
    let fx = x, fy = y, hx = x, hy = y;
    if (wH > 0) { [hx, hy] = rotAbout(x, y, A.W, g.wr); const k = 1 + 0.18 * g.f;          // hand: twist + closer = bigger
      hx = A.W[0] + (hx - A.W[0]) * k; hy = A.W[1] + (hy - A.W[1]) * k; }
    const fore = (px, py) => { const dx = px - A.E[0], dy = py - A.E[1], al = dx * A.u[0] + dy * A.u[1];
      const qx = dx - al * A.u[0], qy = dy - al * A.u[1], k = 1 - g.f, wk = 1 + 0.1 * g.f;   // foreshorten along the forearm
      return rotAbout(A.E[0] + al * k * A.u[0] + qx * wk, A.E[1] + al * k * A.u[1] + qy * wk, A.E, g.bend); };
    if (wF > 0) { [fx, fy] = fore(x, y); if (wH > 0) [hx, hy] = fore(hx, hy); }
    let px = lerp(x, fx, wF), py = lerp(y, fy, wF);
    if (wH > 0) { px = lerp(px, hx, wH); py = lerp(py, hy, wH); }
    [px, py] = rotAbout(px, py, A.S, g.up);
    out[0] = px; out[1] = py - g.sh; return out; }
  // finger rig on the hand drawing: two digit groups (index finger / thumb curl) rotate about their knuckles
  _fingers(part, x, y) { const side = part.name.slice(-1), o = this.p[`Hand${side}_Open`]; if (Math.abs(o) < 1e-3) return [x, y];
    const mir = side === 'R', ox = part.x, oy = part.y, lx = mir ? (ox + part.w - 1 - x) * (171 / part.w) : x - ox, ly = y - oy;
    const tI = o > 0 ? -0.2 * o : -0.14 * o, tT = o > 0 ? 0.14 * o : 0.14 * o;         // radians in the L drawing's frame
    const wI = smooth(90, 116, lx) * smooth(170, 216, ly) * smooth(352, 337, ly);
    const wT = smooth(180, 228, ly) * Math.max(smooth(110, 84, lx), smooth(337, 352, ly));
    let dx = 0, dy = 0;
    for (const [w, c, t] of [[wI, [128, 190], tI], [wT, [45, 195], tT]]) if (w > 0) {
      const [rx, ry] = rotAbout(lx, ly, c, t); dx += (rx - lx) * w; dy += (ry - ly) * w; }
    return [x + (mir ? -dx * part.w / 171 : dx), y + dy]; }
  // where the hand's palm centre is (rest space, before body sway) – for contacts like hair
  handPoint(side) { const A = ARM[side]; return this._armXf(A.C[0], A.C[1], side, 1, 1, [0, 0]); }
  wristPoint(side) { const A = ARM[side]; return this._armXf(A.W[0], A.W[1], side, 1, 1, [0, 0]); }
  // 2-bone IK: put the wrist at (tx, ty) with forearm foreshortening f (0..1). Elbow stays on the outer side.
  solveArm(side, tx, ty, fore = 0) { const A = ARM[side], d = A.dir, L1 = A.L1, L2 = A.L2 * (1 - fore * 0.6);
    let vx = tx - A.S[0], vy = ty - A.S[1], D = Math.hypot(vx, vy);
    const Dc = clamp(D, Math.abs(L1 - L2) + 1, L1 + L2 - 1); vx *= Dc / D; vy *= Dc / D;
    const al = Math.acos(clamp((L1 * L1 + Dc * Dc - L2 * L2) / (2 * L1 * Dc), -1, 1));
    let best = null;
    for (const sg of [1, -1]) { const [ux, uy] = rotAbout(vx / Dc, vy / Dc, [0, 0], sg * al);
      const ex = A.S[0] + ux * L1; if (!best || (d > 0 ? ex < best.ex : ex > best.ex)) best = { ux, uy, ex, ey: A.S[1] + uy * L1 }; }
    const r0x = (A.E[0] - A.S[0]) / L1, r0y = (A.E[1] - A.S[1]) / L1;
    const up = sAng(r0x, r0y, best.ux, best.uy);
    const [f0x, f0y] = rotAbout(A.u[0], A.u[1], [0, 0], up);
    const fx = A.S[0] + vx - best.ex, fy = A.S[1] + vy - best.ey;
    const bend = sAng(f0x, f0y, fx, fy);
    this.set(`Arm${side}_Up`, up / (d * 0.4)); this.set(`Arm${side}_Bend`, -bend / (d * 2.7)); this.set(`Arm${side}_Fore`, fore);
    return { up: this.p[`Arm${side}_Up`], bend: this.p[`Arm${side}_Bend`] }; }

  // torso extras: shirt tug, shrug, sleeves following the upper arms
  _torso(x, y) { const P = this.p;
    y += P.ShirtTug * 9 * smooth(1150, 1600, y) * smooth(1765, 1690, y);
    y -= P.Shrug * 16 * smooth(1400, 1050, y) * clamp(Math.abs(x - 1048) / 380, 0, 1);
    for (const sd of 'LR') { const w = smooth(980, 1290, y) * (sd === 'L' ? smooth(690, 590, x) : smooth(1400, 1500, x)) * 0.9;
      if (w > 0) [x, y] = rotAbout(x, y, ARM[sd].S, this._armAngles(sd).up * w); }
    return [x, y]; }

  // hand-on-hair contact: set by the gesture player (anchor + offset in rest space)
  _grabDisp(side, x, y, target) { const G = this.grab && this.grab[side]; if (!G || G.w <= 0 || G.target !== target) return [0, 0];
    let w;
    if (target === 'hair') w = Math.exp(-(((x - G.ax) / 95) ** 2)) * smooth(G.ay - 260, G.ay - 30, y) * smooth(G.ay + 520, G.ay + 200, y);
    else if (target === 'chain') w = Math.exp(-(((x - G.ax) / 70) ** 2 + ((y - G.ay) / 110) ** 2)) * smooth(870, 960, y);
    else w = 0.8 * Math.exp(-(((x - G.ax) / 75) ** 2 + ((y - G.ay) / 75) ** 2));          // shirt fabric pinch
    w *= G.w; return [G.ox * w, G.oy * w]; }
  _anyGrab(target, x, y) { const a = this._grabDisp('L', x, y, target), b = this._grabDisp('R', x, y, target); return [a[0] + b[0], a[1] + b[1]]; }

  // ---------- local face deformers (before head transform) ----------
  _eye(part, x, y, side) { const P = this.p;
    const E = side === 'L' ? EYE_L : EYE_R;
    const open = side === 'L' ? P.EyeL_Open : P.EyeR_Open, smile = P.EyeSmile;
    const xc = clamp(x, E.up[0][0], E.up[E.up.length - 1][0]);
    const up = polyY(E.up, xc), lo = polyY(E.lo, xc);
    const x0 = E.up[0][0], x1 = E.up[E.up.length - 1][0], tt = clamp((x - x0) / (x1 - x0), 0, 1);
    const bump = Math.sin(Math.PI * tt);
    const fall = smooth(x0 - 26, x0 + 4, x) * smooth(x1 + 26, x1 - 4, x);
    const closed = lerp(up, lo, 0.78) + 2 * bump;
    const o = clamp(open * (1 - 0.55 * smile), 0, 1);
    const newUp = lerp(closed, up, o) + 0 * fall;
    const newLo = lo - smile * 7 * bump;
    const name = part.name;
    if (name.startsWith('UpperLid')) {
      const w = smooth(up - 34, up - 8, y) * fall;           // crease moves less
      return [x, y + (newUp - up) * lerp(0.35, 1, w) * (fall > 0 ? 1 : 0) - smile * 2 * bump * fall]; }
    if (name.startsWith('LowerLid')) return [x, y + (newLo - lo) * fall];
    if (name.startsWith('EyeWhite')) {
      const t = (y - up) / Math.max(lo - up, 1);
      return [x, newUp + t * (newLo - newUp)]; }
    if (name.startsWith('Iris') || name.startsWith('Highlight')) {
      const k = name.startsWith('Highlight') ? 0.85 : 1;
      return [x + P.EyeX * 14 * k, y - P.EyeY * 6 * k]; }
    return [x, y];
  }

  _mouth(part, x, y) { const P = this.p;
    const t = clamp((x - MOUTH.x0) / (MOUTH.x1 - MOUTH.x0), -0.15, 1.15), tc = clamp(t, 0, 1);
    const prof = Math.pow(Math.sin(Math.PI * tc), 0.8), corner = Math.pow(1 - Math.sin(Math.PI * tc), 2);
    const m = P.MouthOpen, f = P.MouthForm, wd = P.MouthWide;
    const side = 2 * tc - 1;
    const dyU = -m * 6 * prof - f * 7 * corner + (wd < 0 ? wd * 2 * prof : 0);
    const dyL = m * 34 * prof * (1 - 0.25 * Math.max(wd, 0)) - f * 7 * corner - (wd < 0 ? wd * 3 * prof : 0);
    const dx = side * (wd * 9 + f * 2) * (0.4 + 0.6 * corner) * smooth(-0.3, 0.1, t) * smooth(1.3, 0.9, t);
    const n = part.name;
    if (n === 'LipUpper') return [x + dx, y + dyU];
    if (n === 'LipLower') return [x + dx, y + dyL];
    const upEdge = MOUTH.line + dyU - 4, loEdge = MOUTH.line + dyL + 6;
    if (n === 'MouthInner') { const ty = (y - 593) / 41; return [x + dx * 0.9, lerp(upEdge, loEdge, ty)]; }
    if (n === 'Teeth') return [x + dx * 0.8, y + dyU + 2];
    if (n === 'Face') { // jaw drop + mouth corner skin follow
      const r = Math.hypot((x - 1048) / 120, (y - 640) / 90);
      const wJaw = smooth(600, 660, y) * smooth(1.6, 0.5, r);
      const wNear = smooth(1.0, 0.3, Math.hypot((x - 1048) / 75, (y - 612) / 34));
      return [x + dx * wNear * 0.6, y + m * 9 * wJaw + (dyU * 0.5) * wNear * smooth(612, 590, y) + (dyL * 0.35) * wNear * smooth(612, 640, y)]; }
    return [x, y];
  }

  _brow(x, y, side) { const P = this.p, B = side === 'L' ? BROW_L : BROW_R;
    const by = side === 'L' ? P.BrowL_Y : P.BrowR_Y;
    const t = clamp((x - B.x0) / (B.x1 - B.x0), 0, 1), inner = side === 'L' ? t : 1 - t;
    return [x, y - by * 10 + P.BrowForm * 8 * (2 * inner - 1) - P.EyeSmile * 3]; }

  // ---------- physics ----------
  _physStep(dt) {
    const groups = this.physDefs || (this.physDefs = {
      bangs: { root: [1048, 300], k: 70, c: 9, g: 0.028, max: 22, head: true },
      strand: { root: [1070, 380], k: 55, c: 7, g: 0.04, max: 26, head: true },
      sideL: { root: [905, 520], k: 26, c: 5, g: 0.06, max: 55, head: true },
      sideR: { root: [1190, 520], k: 26, c: 5, g: 0.06, max: 55, head: true },
      back: { root: [1048, 420], k: 22, c: 4.5, g: 0.05, max: 45, head: true },
      chain: { root: [1048, 820], k: 45, c: 6, g: 0.03, max: 14, head: false } });
    const tmp = [0, 0];
    for (const key in groups) {
      const G = groups[key], s = this.phys[key] || (this.phys[key] = { d: [0, 0], v: [0, 0], prev: null, pv: [0, 0] });
      if (G.head) { this._head(G.root[0], G.root[1], 0, tmp); this._body(tmp[0], tmp[1], 0, tmp); }
      else this._body(G.root[0], G.root[1], 0, tmp);
      const cur = [tmp[0], tmp[1]];
      if (!s.prev) s.prev = cur;
      const vel = [(cur[0] - s.prev[0]) / dt, (cur[1] - s.prev[1]) / dt];
      const acc = [(vel[0] - s.pv[0]) / dt, (vel[1] - s.pv[1]) / dt];
      s.prev = cur; s.pv = vel;
      for (let i = 0; i < 2; i++) {
        const a = -G.k * s.d[i] - G.c * s.v[i] - clamp(acc[i], -4000, 4000) * G.g;
        s.v[i] += a * dt; s.d[i] = clamp(s.d[i] + s.v[i] * dt, -G.max, G.max); }
    }
  }
  _hairDisp(key, x, y, y0, y1) { const s = this.phys[key]; if (!s) return [0, 0];
    const w = Math.pow(clamp((y - y0) / (y1 - y0), 0, 1), 1.4), t = this.time;
    const breeze = Math.sin(t * 0.9 + y * 0.004 + (key === 'sideR' ? 1.7 : 0)) * 2.5 * w;
    return [(s.d[0] + breeze) * w, s.d[1] * 0.35 * w]; }

  // ---------- per-vertex pipeline ----------
  _deformPart(part) {
    const R = part.rest, O = part.pos, n = R.length, g = part.group, name = part.name, z = part.z;
    const t1 = [0, 0], t2 = [0, 0], ang = { L: this._armAngles('L'), R: this._armAngles('R') };
    const eyeSide = /_(L|R)$/.test(name) && /Eye|Iris|Highlight|Lid/.test(name) ? name.slice(-1) : null;
    const mouth = /^(Lip|MouthInner|Teeth)/.test(name) || name === 'Face';
    const brow = name.startsWith('Brow') ? name.slice(-1) : null;
    for (let k = 0; k < n; k += 2) {
      let x = R[k], y = R[k + 1];
      if (g === 'head') {
        if (eyeSide) [x, y] = this._eye(part, x, y, eyeSide);
        else if (brow) [x, y] = this._brow(x, y, brow);
        if (mouth) [x, y] = this._mouth(part, x, y);
        if (name === 'Bangs') { const d = this._hairDisp('bangs', x, y, 320, 720); x += d[0]; y += d[1]; }
        if (name === 'FaceStrand') { const d = this._hairDisp('strand', x, y, 380, 570); x += d[0]; y += d[1]; }
        this._head(x, y, z, t1); this._body(t1[0], t1[1], 0, t2);
      } else if (g === 'neck') {
        this._head(x, y, z, t1); this._body(t1[0], t1[1], 0, t1);
        this._body(x, y, 0, t2); const w = smooth(860, 650, y);
        t2[0] = lerp(t2[0], t1[0], w); t2[1] = lerp(t2[1], t1[1], w);
      } else if (g === 'hairSide' || g === 'hairBack') {
        const key = g === 'hairBack' ? 'back' : (name.endsWith('L') ? 'sideL' : 'sideR');
        const d = g === 'hairBack' ? this._hairDisp(key, x, y, 650, 1760) : this._hairDisp(key, x, y, 560, 1760);
        x += d[0]; y += d[1];
        if (g === 'hairSide') { const gd = this._grabDisp(name.slice(-1), x, y, 'hair'); x += gd[0]; y += gd[1];
          y -= this.p.Shrug * 12 * smooth(1700, 1050, y) * smooth(600, 1000, y); }
        // side hair's top edge is a hard cut over BackHair: fade its parallax depth into BackHair's there (no step on turns)
        const zz = g === 'hairSide' ? lerp(this.byName.BackHair.z, z, smooth(part.y, part.y + 110, R[k + 1])) : z;
        this._head(x, y, zz, t1); this._body(t1[0], t1[1], zz, t1);
        this._body(x, y, zz, t2); const w = g === 'hairBack' ? smooth(1050, 640, y) : smooth(1000, 560, y);
        t2[0] = lerp(t2[0], t1[0], w); t2[1] = lerp(t2[1], t1[1], w);
      } else if (g === 'armL' || g === 'armR') {
        const sd = g.slice(-1), A = ARM[sd]; let wF, wH;
        if (name.startsWith('UpperArm')) { wF = 0.85 * smooth(A.E[1] - 110, A.E[1] + 30, y); wH = 0; }
        else if (name.startsWith('Elbow')) { wF = 0.5; wH = 0; }
        else if (name.startsWith('Forearm')) { wF = 0.3 + 0.7 * smooth(A.E[1] - 40, A.E[1] + 90, y); wH = smooth(A.W[1] - 50, A.W[1] + 10, y); }
        else { wF = 1; wH = smooth(A.W[1] - (name === 'Watch' ? 50 : 40), A.W[1] + (name === 'Watch' ? 10 : 20), y); }
        if (name.startsWith('Hand')) [x, y] = this._fingers(part, x, y);
        this._armXf(x, y, sd, wF, wH, t1, ang[sd]); this._body(t1[0], t1[1], 0, t2);
      } else if (g === 'chain') {
        const d = this._hairDisp('chain', x, y, 860, 1110), gd = this._anyGrab('chain', x, y); this._body(x + d[0] + gd[0], y + d[1] + gd[1], z, t2);
      } else { if (name === 'Body') { [x, y] = this._torso(x, y); const gd = this._anyGrab('shirt', x, y); x += gd[0]; y += gd[1]; } this._body(x, y, z, t2); }
      O[k] = t2[0]; O[k + 1] = t2[1];
    }
  }

  update(dt) {
    dt = clamp(dt, 1 / 240, 1 / 20); this.time += dt;
    this._physStep(dt);
    for (const p of this.parts) this._deformPart(p);
  }

  render() {
    const gl = this.gl, c = this.canvas, dpr = window.devicePixelRatio || 1;
    const W = Math.round(c.clientWidth * dpr), H = Math.round(c.clientHeight * dpr);
    if (c.width !== W || c.height !== H) { c.width = W; c.height = H; }
    gl.viewport(0, 0, W, H);
    gl.clearColor(0, 0, 0, 0); gl.clearStencil(0); gl.clear(gl.COLOR_BUFFER_BIT | gl.STENCIL_BUFFER_BIT);
    const v = this.view, vw = v.x1 - v.x0, vh = v.y1 - v.y0;
    const s = Math.min(W / vw, H / vh); const sx = 2 * s / W, sy = 2 * s / H;
    const ox = -1 + (W - vw * s) / W - v.x0 * sx, oy = -1 + (H - vh * s) / H - v.y0 * sy;
    gl.useProgram(this.prog); gl.uniform4f(this.loc.uView, sx, sy, ox, oy);
    gl.enable(gl.BLEND); gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
    gl.enable(gl.STENCIL_TEST);
    for (const p of this.parts) {
      const op = p.opacityParam ? this.p[p.opacityParam] * 0.5 : 1; if (op <= 0.001) continue;
      gl.bindVertexArray(p.vao); gl.bindBuffer(gl.ARRAY_BUFFER, p.pb); gl.bufferSubData(gl.ARRAY_BUFFER, 0, p.pos);
      gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, p.tex);
      gl.uniform1f(this.loc.uOpacity, op);
      if (p.clipTest) { gl.stencilFunc(gl.EQUAL, p.clipTest, 0xff); gl.stencilOp(gl.KEEP, gl.KEEP, gl.KEEP); }
      else { gl.stencilFunc(gl.ALWAYS, 0, 0xff); gl.stencilOp(gl.KEEP, gl.KEEP, gl.KEEP); }
      gl.uniform1f(this.loc.uCut, 0.0);
      gl.drawElements(gl.TRIANGLES, p.count, gl.UNSIGNED_INT, 0);
      if (p.clipWrite) { // second pass: write stencil where the part is solid
        gl.colorMask(false, false, false, false); gl.uniform1f(this.loc.uCut, 0.35);
        gl.stencilFunc(gl.ALWAYS, p.clipWrite, 0xff); gl.stencilOp(gl.KEEP, gl.KEEP, gl.REPLACE);
        gl.drawElements(gl.TRIANGLES, p.count, gl.UNSIGNED_INT, 0);
        gl.colorMask(true, true, true, true); }
    }
    gl.bindVertexArray(null);
  }
}

// ---------- Idle / expression driver (smooth targets, blinks, breath, saccades, talk) ----------
export const EMOTIONS = {
  neutral: {},
  happy: { EyeSmile: 0.75, MouthForm: 0.8, BrowForm: -0.2, BrowL_Y: 0.3, BrowR_Y: 0.3, Blush: 0.25, HeadZ: 0.15 },
  sad: { MouthForm: -0.7, BrowForm: -0.9, BrowL_Y: 0.2, BrowR_Y: 0.2, HeadY: -0.35, EyeY: -0.4, EyeL_Open: 0.75, EyeR_Open: 0.75 },
  angry: { MouthForm: -0.5, BrowForm: 1, BrowL_Y: -0.4, BrowR_Y: -0.4, EyeL_Open: 0.8, EyeR_Open: 0.8, HeadY: -0.15 },
  surprised: { BrowL_Y: 1, BrowR_Y: 1, MouthOpen: 0.45, MouthWide: -0.6, HeadY: 0.15 },
  shy: { Blush: 1, EyeX: -0.6, EyeY: -0.4, HeadZ: 0.35, HeadX: -0.25, MouthForm: 0.35, EyeL_Open: 0.8, EyeR_Open: 0.8 },
  thinking: { EyeX: 0.5, EyeY: 0.7, HeadZ: -0.2, HeadX: 0.2, BrowL_Y: 0.4, BrowForm: 0.2, MouthForm: -0.15, MouthWide: -0.3 },
  smug: { EyeSmile: 0.35, MouthForm: 0.55, MouthWide: 0.3, BrowL_Y: 0.5, BrowR_Y: -0.1, HeadZ: -0.2, HeadY: 0.15, EyeL_Open: 0.85, EyeR_Open: 0.85 },
};

// lip shapes: [MouthOpen, MouthWide (+ = wide/smile-ish, - = round)]
export const VISEMES = { A: [0.85, 0.1], I: [0.35, 0.8], U: [0.3, -0.85], E: [0.5, 0.55], O: [0.65, -0.6], M: [0, 0], F: [0.12, 0.35], rest: [0.04, 0] };
const VISEME_POOL = ['A', 'A', 'E', 'E', 'I', 'O', 'U', 'M'];

// ---------- gestures: keyframed clips (absolute for arm params, additive for the rest) ----------
// keys: [[time, value], ...] eased (smoothstep) between keys. osc: wiggle on top. grab: hand pulls a hair lock.
const K = (...pairs) => pairs;
// pose helper: arm keys from [time, bend, fore, up, wrist] rows
const arm = (side, rows) => ({ [`Arm${side}_Bend`]: rows.map((r) => [r[0], r[1]]), [`Arm${side}_Fore`]: rows.map((r) => [r[0], r[2]]),
  [`Arm${side}_Up`]: rows.map((r) => [r[0], r[3]]), [`Arm${side}_Wrist`]: rows.map((r) => [r[0], r[4]]) });
const hold = (a, b, v, d) => K([0, 0], [a, v], [b, v], [d, 0]);
export const GESTURES = {
  wave: { dur: 3.2, keys: { ...arm('L', [[0, 0, 0, 0, 0], [0.6, 1, 0.5, 0.32, 0.25], [2.6, 1, 0.5, 0.32, 0.25], [3.2, 0, 0, 0, 0]]), HandL_Open: hold(0.6, 2.6, 0.45, 3.2) },
    osc: [{ p: 'ArmL_Wrist', amp: 0.38, hz: 2.4, t0: 0.65, t1: 2.55 }, { p: 'ArmL_Bend', amp: 0.02, hz: 2.4, t0: 0.65, t1: 2.55 }],
    add: { EyeSmile: hold(0.5, 2.8, 0.25, 3.2), MouthForm: hold(0.5, 2.8, 0.4, 3.2), HeadZ: hold(0.6, 2.6, 0.22, 3.2),
      BrowL_Y: hold(0.5, 2.8, 0.35, 3.2), BrowR_Y: hold(0.5, 2.8, 0.35, 3.2), Blush: hold(0.6, 2.6, 0.2, 3.2) } },
  hairTouch: { dur: 4.6, keys: { ...arm('L', [[0, 0, 0, 0, 0], [0.95, 1, 0.55, 0.08, 0.5], [1.3, 1, 0.55, 0.08, 0.5], [2.7, 0.86, 0.7, 0.28, 0.6], [3.1, 0.82, 0.62, 0.22, 0.45], [4.6, 0, 0, 0, 0]]),
      HandL_Open: K([0, 0], [0.6, 0.4], [1.0, 0.3], [1.2, -1], [2.75, -1], [3.1, 0.35], [4.6, 0]) },
    grab: { side: 'L', target: 'hair', t0: 1.05, t1: 2.8 },
    add: { HeadZ: hold(1.0, 3.3, 0.2, 4.6), HeadX: hold(1.0, 3.3, -0.12, 4.6), EyeX: hold(0.8, 2.7, -0.55, 3.5), EyeY: hold(0.8, 2.7, -0.4, 3.5),
      MouthForm: hold(1.2, 3.4, 0.3, 4.6), EyeSmile: hold(1.4, 3.4, 0.2, 4.6) } },
  adjustShirt: { dur: 3.9, keys: { ...arm('L', [[0, 0, 0, 0, 0], [0.8, 0.7, 0.7, 0.3, 0], [1.35, 0.68, 0.7, 0.32, -0.25], [1.7, 0.7, 0.7, 0.3, 0], [2.05, 0.68, 0.7, 0.32, -0.25], [2.9, 0.7, 0.7, 0.3, 0], [3.9, 0, 0, 0, 0]]),
      ...arm('R', [[0, 0, 0, 0, 0], [0.85, 0.7, 0.7, 0.3, 0], [1.35, 0.68, 0.7, 0.32, -0.25], [1.7, 0.7, 0.7, 0.3, 0], [2.05, 0.68, 0.7, 0.32, -0.25], [2.9, 0.7, 0.7, 0.3, 0], [3.9, 0, 0, 0, 0]]),
      ShirtTug: K([0, 0], [1.0, 0], [1.35, 1], [1.7, 0.25], [2.05, 1], [2.6, 0], [3.9, 0]),
      HandL_Open: K([0, 0], [0.6, 0.3], [0.95, -1], [2.7, -1], [3.2, 0]), HandR_Open: K([0, 0], [0.6, 0.3], [0.95, -1], [2.7, -1], [3.2, 0]) },
    add: { HeadY: hold(0.8, 2.6, -0.35, 3.4), EyeY: hold(0.7, 2.6, -0.8, 3.2), BodyY: K([0, 0], [1.35, -0.25], [1.7, 0], [2.05, -0.25], [2.6, 0]),
      MouthForm: K([2.6, 0], [3.0, 0.3], [3.9, 0]) } },
  adjustCollar: { dur: 3.4, keys: { ...arm('L', [[0, 0, 0, 0, 0], [0.8, 1, 0, -0.2, 0.5], [1.2, 1, 0, -0.2, 0.5], [1.7, 0.97, 0.05, -0.14, 0.35], [2.3, 0.97, 0.05, -0.14, 0.35], [3.4, 0, 0, 0, 0]]),
      HandL_Open: K([0, 0], [0.6, 0.35], [1.1, -1], [2.35, -1], [2.8, 0.3], [3.4, 0]) },
    grab: { side: 'L', target: 'shirt', t0: 1.15, t1: 2.35 },
    add: { HeadZ: hold(0.7, 2.6, 0.25, 3.4), HeadX: hold(0.7, 2.6, -0.15, 3.4), EyeY: hold(0.6, 2.5, -0.7, 3.2), EyeX: hold(0.6, 2.5, -0.4, 3.2) } },
  touchNecklace: { dur: 4.0, keys: { ...arm('R', [[0, 0, 0, 0, 0], [0.9, 1, 0, -0.2, -0.1], [1.3, 1, 0, -0.2, -0.1], [2.0, 0.98, 0.04, -0.16, 0.15], [2.7, 1, 0, -0.2, -0.1], [4.0, 0, 0, 0, 0]]),
      HandR_Open: K([0, 0], [0.7, 0.35], [1.15, -1], [2.9, -1], [3.3, 0.3], [4.0, 0]) },
    grab: { side: 'R', target: 'chain', t0: 1.2, t1: 2.9 },
    add: { EyeY: hold(0.7, 2.8, -0.75, 3.5), EyeX: hold(0.7, 2.8, 0.2, 3.5), HeadY: hold(0.8, 2.8, -0.25, 3.6), MouthForm: hold(1.0, 3.0, 0.35, 4.0), Blush: hold(1.0, 3.0, 0.3, 4.0) } },
  selfIntro: { dur: 3.2, keys: { ...arm('R', [[0, 0, 0, 0, 0], [0.7, 0.96, 0.3, 0.08, 0.1], [2.4, 0.96, 0.3, 0.08, 0.1], [3.2, 0, 0, 0, 0]]), HandR_Open: hold(0.6, 2.4, 0.45, 3.2) },
    add: { HeadZ: hold(0.7, 2.4, 0.15, 3.2), EyeSmile: hold(0.6, 2.6, 0.4, 3.2), MouthForm: hold(0.6, 2.6, 0.6, 3.2) } },
  clasp: { dur: 4.6, keys: { ...arm('L', [[0, 0, 0, 0, 0], [0.8, 0.4, 0.45, 0.08, 0.2], [3.8, 0.4, 0.45, 0.08, 0.2], [4.6, 0, 0, 0, 0]]),
      ...arm('R', [[0, 0, 0, 0, 0], [0.85, 0.4, 0.55, 0, -0.1], [3.8, 0.4, 0.55, 0, -0.1], [4.6, 0, 0, 0, 0]]) },
    add: { HeadZ: hold(0.8, 3.7, 0.12, 4.6) } },
  shrug: { dur: 2.2, keys: { Shrug: hold(0.45, 1.4, 1, 2.2), HandL_Open: hold(0.45, 1.4, 0.45, 2.2), HandR_Open: hold(0.45, 1.4, 0.45, 2.2), ...arm('L', [[0, 0, 0, 0, 0], [0.5, 0.3, 0.15, 0.25, -0.6], [1.4, 0.3, 0.15, 0.25, -0.6], [2.2, 0, 0, 0, 0]]),
      ...arm('R', [[0, 0, 0, 0, 0], [0.5, 0.3, 0.15, 0.25, -0.6], [1.4, 0.3, 0.15, 0.25, -0.6], [2.2, 0, 0, 0, 0]]) },
    add: { BrowL_Y: hold(0.4, 1.5, 0.8, 2.2), BrowR_Y: hold(0.4, 1.5, 0.8, 2.2), HeadZ: hold(0.45, 1.5, -0.3, 2.2),
      MouthForm: hold(0.4, 1.5, -0.2, 2.2), MouthWide: hold(0.4, 1.5, 0.3, 2.2) } },
  nod: { dur: 1.3, keys: {}, add: { HeadY: K([0, 0], [0.22, -0.55], [0.48, 0.1], [0.74, -0.45], [1.0, 0.05], [1.3, 0]), EyeSmile: hold(0.3, 1.0, 0.3, 1.3) } },
  shake: { dur: 1.5, keys: {}, add: { HeadX: K([0, 0], [0.25, -0.5], [0.55, 0.5], [0.85, -0.45], [1.15, 0.3], [1.5, 0]), BrowForm: hold(0.3, 1.2, 0.5, 1.5) } },
};
const evalKeys = (keys, t) => { if (t <= keys[0][0]) return keys[0][1];
  for (let i = 1; i < keys.length; i++) if (t <= keys[i][0]) { const [t0, v0] = keys[i - 1], [t1, v1] = keys[i];
    const u = (t - t0) / Math.max(t1 - t0, 1e-6); return v0 + (v1 - v0) * u * u * (3 - 2 * u); }
  return keys[keys.length - 1][1]; };
const IDLE_GESTURES = ['hairTouch', 'adjustShirt', 'clasp', 'adjustCollar', 'touchNecklace', 'hairTouch'];

export class IdleDriver {
  constructor(rig) {
    this.rig = rig; this.t = 0; this.cur = {}; this.targets = {};
    for (const k in PARAMS) this.cur[k] = rig.p[k];
    this.emotion = 'neutral'; this.intensity = 1; this.look = null; this.followHead = false; this.talk = 0; this.mouthLevel = null; this.viseme = null; this.audio = null; this.syl = VISEMES.rest; this.sylT = 0;
    this.nextBlink = 1.5; this.blinkT = -1; this.sacc = [0, 0]; this.nextSacc = 1; this.manual = {};
    this.gesture = null; this.queue = []; this.autoGestures = true; this.nextIdleGesture = 9 + Math.random() * 8; this.nextBeat = 1;
    this.onGesture = null; rig.grab = { L: null, R: null };
  }
  // play a named gesture (or a clip object). Queued if one is already running.
  play(name, opts = {}) { const clip = typeof name === 'string' ? GESTURES[name] : name; if (!clip) return false;
    const g = { clip, name: typeof name === 'string' ? name : 'custom', t: 0, speed: opts.speed || 1 };
    if (this.gesture && !opts.interrupt) this.queue.push(g); else { this._endGrab(); this.gesture = g; if (this.onGesture) this.onGesture(g.name); }
    return true; }
  stopGestures() { this.queue = []; this._endGrab(); this.gesture = null; }
  get busy() { return !!this.gesture; }
  _endGrab() { const G = this.rig.grab; for (const s of 'LR') if (G[s]) { // hand lets go: the lock springs back
      const ph = this.rig.phys[s === 'L' ? 'sideL' : 'sideR']; if (ph) { ph.d[0] += G[s].ox * G[s].w * 0.6; ph.d[1] += G[s].oy * G[s].w * 0.3; }
      G[s] = null; } }
  _beatClip() { const side = Math.random() < 0.6 ? 'R' : 'L', b = 0.12 + Math.random() * 0.14, f = 0.08 + Math.random() * 0.12, w = (Math.random() - 0.3) * 0.5;
    const d = 0.75 + Math.random() * 0.35;
    return { dur: d, keys: { [`Arm${side}_Bend`]: K([0, 0], [d * 0.35, b], [d, 0]), [`Arm${side}_Fore`]: K([0, 0], [d * 0.35, f], [d, 0]),
      [`Arm${side}_Wrist`]: K([0, 0], [d * 0.35, w], [d, 0]) }, add: {} }; }
  setEmotion(name, intensity = 1) { this.emotion = EMOTIONS[name] ? name : 'neutral'; this.intensity = intensity; }
  lookAt(nx, ny) { this.look = nx == null ? null : [clamp(nx, -1, 1), clamp(ny, -1, 1)]; } // normalized -1..1
  setTalking(on) { this.talk = on ? 1 : 0; }
  setMouthLevel(v) { this.mouthLevel = v; } // external lip-sync (0..1), null = auto
  setViseme(v, w = 1) { this.viseme = v && VISEMES[v] ? [VISEMES[v][0] * w, VISEMES[v][1] * w] : null; } // TTS phoneme timings
  setVisemeMix(a, wa, b, wb) { const A = VISEMES[a] || VISEMES.rest, B = VISEMES[b] || VISEMES.rest;
    this.viseme = [A[0] * wa + B[0] * wb, A[1] * wa + B[1] * wb]; }
  // Live lip-sync from any audio: pass an <audio>/<video> element or a WebAudio node (e.g. TTS output). Returns the AudioContext.
  attachAudio(source, ctx) {
    const ac = ctx || new AudioContext(), isNode = source instanceof AudioNode;
    const src = isNode ? source : ac.createMediaElementSource(source), an = ac.createAnalyser();
    an.fftSize = 1024; an.smoothingTimeConstant = 0.3; src.connect(an); if (!isNode) an.connect(ac.destination);
    this.audio = { ac, an, buf: new Float32Array(an.fftSize), spec: new Float32Array(an.frequencyBinCount), peak: 0.05 };
    return ac; }
  detachAudio() { this.audio = null; }
  _readAudio() {
    const A = this.audio, an = A.an; an.getFloatTimeDomainData(A.buf);
    let e = 0; for (const v of A.buf) e += v * v; const rms = Math.sqrt(e / A.buf.length);
    A.peak = Math.max(rms, A.peak * 0.997, 0.02);                       // adaptive gain: works for quiet or loud TTS
    const lvl = clamp((rms - 0.01) / (A.peak * 0.75 - 0.01), 0, 1);     // gate breath/noise
    if (lvl <= 0) return VISEMES.rest;
    an.getFloatFrequencyData(A.spec); const hz = A.ac.sampleRate / an.fftSize, band = (a, b) => {
      let s = 0; for (let i = Math.round(a / hz); i < Math.round(b / hz); i++) s += 10 ** (A.spec[i] / 10); return s; };
    const lo = band(200, 900), mid = band(900, 2200), hi = band(2200, 5500);
    const bright = (hi + 0.5 * mid) / (lo + mid + hi + 1e-12);          // O/U dark, I/E/S bright
    const wide = clamp((bright - 0.3) * 3.2, -1, 1);
    return [0.85 * Math.pow(lvl, 0.7) * (1 - 0.35 * Math.max(wide, 0)), wide]; }
  update(dt) {
    const r = this.rig, t = (this.t += dt), E = EMOTIONS[this.emotion], I = this.intensity;
    const tg = {}; for (const k in PARAMS) tg[k] = PARAMS[k][2];
    for (const k in E) tg[k] = lerp(PARAMS[k][2], E[k], I);
    // breath + sway
    tg.Breath = 0.5 + 0.5 * Math.sin(t * Math.PI * 2 * 0.22);
    const hs = this.look && !this.followHead ? 0.35 : 1; // head nearly still while eyes track the cursor
    tg.HeadX += hs * (0.08 * Math.sin(t * 0.31) + 0.05 * Math.sin(t * 0.73));
    tg.HeadY += hs * 0.06 * Math.sin(t * 0.43 + 1);
    tg.HeadZ += hs * 0.07 * Math.sin(t * 0.27 + 2);
    tg.BodyX += 0.12 * Math.sin(t * 0.21); tg.BodyZ += 0.15 * Math.sin(t * 0.17 + 1);
    // look target
    if (this.look) { // followHead=false: only the irises track the cursor
      if (this.followHead) { tg.HeadX += this.look[0] * 0.6; tg.HeadY += this.look[1] * 0.45; tg.BodyX += this.look[0] * 0.25; tg.EyeX += this.look[0] * 0.7; tg.EyeY += this.look[1] * 0.6; }
      else { tg.EyeX += this.look[0]; tg.EyeY += this.look[1] * 0.9; } }
    // saccades
    if ((this.nextSacc -= dt) <= 0) { this.sacc = [(Math.random() - .5) * 0.5, (Math.random() - .5) * 0.3]; this.nextSacc = 0.8 + Math.random() * 2.2; }
    const sk = this.look ? 0.25 : 1; tg.EyeX += this.sacc[0] * sk; tg.EyeY += this.sacc[1] * sk; // tiny saccades while tracking
    // talking: explicit viseme > live audio > external level > generated syllables
    let lip = null;
    if (this.viseme) lip = this.viseme;
    else if (this.audio) lip = this._readAudio();
    else if (this.mouthLevel != null) lip = [this.mouthLevel, 0];
    else if (this.talk) {
      if ((this.sylT -= dt) <= 0) {
        if (Math.random() < 0.12) { this.syl = VISEMES.rest; this.sylT = 0.2 + Math.random() * 0.25; } // word gap
        else { const v = VISEME_POOL[(Math.random() * VISEME_POOL.length) | 0], k = 0.7 + 0.3 * Math.random();
          this.syl = [VISEMES[v][0] * k, VISEMES[v][1]]; this.sylT = 0.09 + Math.random() * 0.12; } }
      lip = this.syl; }
    if (lip) {
      tg.MouthOpen = Math.max(tg.MouthOpen, lip[0]);
      tg.MouthWide = clamp(tg.MouthWide * 0.3 + lip[1], -1, 1);
      tg.HeadY += 0.05 * lip[0]; }
    // gestures: talk beats + idle gestures + the current clip
    const speaking = !!(this.talk || this.viseme || (this.audio && lip && lip[0] > 0.05));
    if (!this.gesture && this.queue.length) { this.gesture = this.queue.shift(); if (this.onGesture) this.onGesture(this.gesture.name); }
    if (!this.gesture && speaking && (this.nextBeat -= dt) <= 0) { this.gesture = { clip: this._beatClip(), name: 'beat', t: 0, speed: 1 }; this.nextBeat = 0.6 + Math.random() * 1.6; }
    if (!this.gesture && !speaking && this.autoGestures && (this.nextIdleGesture -= dt) <= 0) {
      this.play(IDLE_GESTURES[(Math.random() * IDLE_GESTURES.length) | 0]); this.nextIdleGesture = 14 + Math.random() * 14; }
    if (this.gesture) { const G = this.gesture, C = G.clip; G.t += dt * G.speed; const gt = G.t;
      for (const k in C.keys) tg[k] = evalKeys(C.keys[k], gt);
      for (const k in (C.add || {})) tg[k] += evalKeys(C.add[k], gt);
      for (const o of (C.osc || [])) if (gt > o.t0 && gt < o.t1) { const e = Math.min(1, (gt - o.t0) / 0.25, (o.t1 - gt) / 0.25);
        tg[o.p] += o.amp * e * Math.sin((gt - o.t0) * o.hz * Math.PI * 2); }
      if (C.grab) { const s = C.grab.side, R = this.rig;
        if (gt >= C.grab.t0 && gt < C.grab.t1) { const hp = R.handPoint(s);
          if (!R.grab[s]) R.grab[s] = { ax: hp[0], ay: hp[1], ox: 0, oy: 0, w: 0, target: C.grab.target || 'hair' };
          const g = R.grab[s]; g.ox = hp[0] - g.ax; g.oy = hp[1] - g.ay; g.w = Math.min(1, (gt - C.grab.t0) / 0.15); }
        else if (gt >= C.grab.t1 && R.grab[s]) this._endGrab(); }
      if (gt >= C.dur) { this._endGrab(); this.gesture = null; } }
    tg.EyeSmile = Math.min(tg.EyeSmile, 0.8);
    for (const k in this.manual) tg[k] = this.manual[k];
    // smoothing (critically-damped-ish)
    for (const k in tg) { // jaw opens fast, closes slower; lip shape in between
      const rate = k === 'MouthOpen' ? (tg[k] > this.cur[k] ? 30 : 14) : k === 'MouthWide' ? 16 : (k.startsWith('Eye') ? 18 : (k.startsWith('Arm') || k.startsWith('Hand') || k === 'ShirtTug' || k === 'Shrug') ? 14 : 6);
      this.cur[k] = lerp(this.cur[k], tg[k], 1 - Math.exp(-dt * rate)); r.set(k, this.cur[k]); }
    // blinking (overrides open)
    if ((this.nextBlink -= dt) <= 0 && this.blinkT < 0) { this.blinkT = 0; this.nextBlink = (this.talk ? 3 : 2) + Math.random() * 4; this.double = Math.random() < 0.15; }
    if (this.blinkT >= 0) {
      this.blinkT += dt; const T = 0.075, H = 0.04, O = 0.13; let b;
      const bt = this.blinkT;
      if (bt < T) b = bt / T; else if (bt < T + H) b = 1; else if (bt < T + H + O) b = 1 - (bt - T - H) / O; else { b = 0; this.blinkT = this.double ? -0.0001 : -1; if (this.double) { this.double = false; this.blinkT = -1; this.nextBlink = 0.12; } }
      if (!('EyeL_Open' in this.manual)) { r.set('EyeL_Open', this.cur.EyeL_Open * (1 - b)); r.set('EyeR_Open', this.cur.EyeR_Open * (1 - b)); }
    }
  }
}
