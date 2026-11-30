// maya-rig.js — zero-dependency WebGL2 2D mesh-deform rig for Maya.
// Coordinates are in source-image pixels (2048x3072). Params are set with rig.set(name, value).

export const PARAMS = {
  HeadX: [-1, 1, 0], HeadY: [-1, 1, 0], HeadZ: [-1, 1, 0],
  BodyX: [-1, 1, 0], BodyY: [-1, 1, 0], BodyZ: [-1, 1, 0], Breath: [0, 1, 0],
  EyeL_Open: [0, 1, 1], EyeR_Open: [0, 1, 1], EyeSmile: [0, 1, 0], EyeX: [-1, 1, 0], EyeY: [-1, 1, 0],
  BrowL_Y: [-1, 1, 0], BrowR_Y: [-1, 1, 0], BrowForm: [-1, 1, 0],
  MouthOpen: [0, 1, 0], MouthForm: [-1, 1, 0], MouthWide: [-1, 1, 0],
  Blush: [0, 1, 0], ArmL_Pose: [0, 1, 0], ArmR_Pose: [0, 1, 0],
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

  _arm(x, y, side, out) { const P = this.p, t = this.time;
    const pose = side === 'L' ? P.ArmL_Pose : P.ArmR_Pose, sg = side === 'L' ? 1 : -1;
    const sh = side === 'L' ? [600, 1020] : [1496, 1020], el = side === 'L' ? [545, 1800] : [1550, 1800];
    const a1 = sg * (pose * 0.10 + 0.0012 * Math.sin(t * 0.7 + (side === 'L' ? 0 : 2))) ;
    const a2 = sg * pose * 0.12 * smooth(1700, 1900, y);
    // elbow bend first (below elbow), then whole arm about shoulder
    let dx = x - el[0], dy = y - el[1], c = Math.cos(a2), s = Math.sin(a2);
    let px = el[0] + dx * c - dy * s, py = el[1] + dx * s + dy * c;
    const wsh = smooth(1000, 1250, y);
    dx = px - sh[0]; dy = py - sh[1]; c = Math.cos(a1 * wsh); s = Math.sin(a1 * wsh);
    out[0] = sh[0] + dx * c - dy * s; out[1] = sh[1] + dx * s + dy * c; }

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
    const t1 = [0, 0], t2 = [0, 0];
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
        // side hair's top edge is a hard cut over BackHair: fade its parallax depth into BackHair's there (no step on turns)
        const zz = g === 'hairSide' ? lerp(this.byName.BackHair.z, z, smooth(part.y, part.y + 110, R[k + 1])) : z;
        this._head(x, y, zz, t1); this._body(t1[0], t1[1], zz, t1);
        this._body(x, y, zz, t2); const w = g === 'hairBack' ? smooth(1050, 640, y) : smooth(1000, 560, y);
        t2[0] = lerp(t2[0], t1[0], w); t2[1] = lerp(t2[1], t1[1], w);
      } else if (g === 'armL' || g === 'armR') {
        this._arm(x, y, g.slice(-1), t1); this._body(t1[0], t1[1], 0, t2);
      } else if (g === 'chain') {
        const d = this._hairDisp('chain', x, y, 860, 1110); this._body(x + d[0], y + d[1], z, t2);
      } else { this._body(x, y, z, t2); }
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
export const VISEMES = { A: [0.85, 0.1], I: [0.35, 0.8], U: [0.3, -0.85], E: [0.5, 0.55], O: [0.65, -0.6], M: [0, 0], rest: [0.04, 0] };
const VISEME_POOL = ['A', 'A', 'E', 'E', 'I', 'O', 'U', 'M'];

export class IdleDriver {
  constructor(rig) {
    this.rig = rig; this.t = 0; this.cur = {}; this.targets = {};
    for (const k in PARAMS) this.cur[k] = rig.p[k];
    this.emotion = 'neutral'; this.intensity = 1; this.look = null; this.followHead = false; this.talk = 0; this.mouthLevel = null; this.viseme = null; this.audio = null; this.syl = VISEMES.rest; this.sylT = 0;
    this.nextBlink = 1.5; this.blinkT = -1; this.sacc = [0, 0]; this.nextSacc = 1; this.manual = {};
  }
  setEmotion(name, intensity = 1) { this.emotion = EMOTIONS[name] ? name : 'neutral'; this.intensity = intensity; }
  lookAt(nx, ny) { this.look = nx == null ? null : [clamp(nx, -1, 1), clamp(ny, -1, 1)]; } // normalized -1..1
  setTalking(on) { this.talk = on ? 1 : 0; }
  setMouthLevel(v) { this.mouthLevel = v; } // external lip-sync (0..1), null = auto
  setViseme(v, w = 1) { this.viseme = v && VISEMES[v] ? [VISEMES[v][0] * w, VISEMES[v][1] * w] : null; } // TTS phoneme timings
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
    for (const k in this.manual) tg[k] = this.manual[k];
    // smoothing (critically-damped-ish)
    for (const k in tg) { // jaw opens fast, closes slower; lip shape in between
      const rate = k === 'MouthOpen' ? (tg[k] > this.cur[k] ? 30 : 14) : k === 'MouthWide' ? 16 : (k.startsWith('Eye') ? 18 : 6);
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
