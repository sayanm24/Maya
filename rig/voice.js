// voice.js — speech + text-driven lip sync for Maya.
// Works with any TTS: Claude voices (artifact `tts` capability), the browser's speechSynthesis, or none (silent timing).
// The mouth follows a viseme timeline built from the text; it is re-synced by word boundaries / playback position.

// ---------- text -> visemes ----------
// [viseme, weight, duration units]
const DIGRAPH = { th: ['E', 0.35, 0.7], sh: ['U', 0.4, 0.8], ch: ['U', 0.45, 0.7], ph: ['F', 1, 0.6], oo: ['U', 1, 1.1], ee: ['I', 1, 1.1],
  ou: ['O', 1, 1.1], ow: ['O', 1, 1.0], ai: ['E', 1, 1.0], ay: ['E', 1, 1.0], ea: ['I', 1, 1.0], oa: ['O', 1, 1.1], ng: ['E', 0.25, 0.6] };
const CHAR = { a: ['A', 1, 1], e: ['E', 0.9, 0.9], i: ['I', 0.9, 0.85], y: ['I', 0.7, 0.7], o: ['O', 1, 1], u: ['U', 0.9, 0.9], w: ['U', 0.8, 0.6],
  m: ['M', 1, 0.7], b: ['M', 1, 0.55], p: ['M', 1, 0.55], f: ['F', 1, 0.6], v: ['F', 1, 0.55],
  s: ['I', 0.3, 0.6], z: ['I', 0.3, 0.55], c: ['I', 0.3, 0.5], x: ['I', 0.35, 0.6], j: ['U', 0.4, 0.6],
  l: ['E', 0.4, 0.5], n: ['E', 0.3, 0.5], t: ['E', 0.3, 0.45], d: ['E', 0.35, 0.45], r: ['O', 0.35, 0.5],
  k: ['A', 0.3, 0.5], g: ['A', 0.3, 0.5], h: ['A', 0.35, 0.4], q: ['U', 0.5, 0.6] };
// Devanagari vowels/matras + a few consonant groups so Hindi lines move the mouth too
const DEVA = [[/[अआा]/, 'A'], [/[इईिी]/, 'I'], [/[उऊुू]/, 'U'], [/[एऐेै]/, 'E'], [/[ओऔोौ]/, 'O'], [/[पफबभम]/, 'M'], [/[ऀ-ॿ]/, 'E']];

export function textToVisemes(text) {
  const segs = []; let u = 0; const s = text.toLowerCase();
  const push = (v, w, d, ci) => { segs.push({ v, w, start: u, dur: d, ci }); u += d; };
  for (let i = 0; i < s.length; i++) {
    const c = s[i], two = s.slice(i, i + 2);
    if (DIGRAPH[two]) { const [v, w, d] = DIGRAPH[two]; push(v, w, d, i); i++; continue; }
    if (CHAR[c]) { const [v, w, d] = CHAR[c]; if (c === 'e' && /[a-z]/.test(s[i - 1] || '') && !/[a-z]/.test(s[i + 1] || '')) continue; // silent final e
      push(v, w, d, i); continue; }
    if (/[0-9]/.test(c)) { push('E', 0.7, 1.4, i); continue; }
    if (/\s/.test(c)) { push('rest', 0, 0.35, i); continue; }
    if (/[,;:—–-]/.test(c)) { push('rest', 0, 2.2, i); continue; }
    if (/[.!?।…]/.test(c)) { push('rest', 0, 3.6, i); continue; }
    const d = DEVA.find(([re]) => re.test(c)); if (d) { push(d[1], d[1] === 'E' ? 0.45 : 0.95, 0.75, i); continue; }
  }
  return { segs, total: u };
}

// ---------- lip sync player ----------
export class LipSync {
  constructor(driver) { this.drv = driver; this.msPerUnit = 78; this.line = null; }
  begin(text) { const tl = textToVisemes(text); this.line = { ...tl, text, t0: performance.now(), pos: 0, clockAt: performance.now(), anchor: 0 }; }
  // playback position from the TTS (ms into this line)
  position(ms) { if (this.line) { this.line.anchor = ms / this.msPerUnit; this.line.clockAt = performance.now(); } }
  // word boundary from speechSynthesis: jump to that character
  boundary(charIndex) { const L = this.line; if (!L) return; const sg = L.segs.find((x) => x.ci >= charIndex); if (sg) { L.anchor = sg.start; L.clockAt = performance.now(); } }
  end() { const L = this.line; if (!L) return; const ms = performance.now() - L.t0;   // learn the voice's real pace
    if (L.total > 8 && ms > 300) this.msPerUnit = Math.min(140, Math.max(45, this.msPerUnit * 0.5 + (ms / L.total) * 0.5));
    this.line = null; this.drv.setViseme(null); }
  update() { const L = this.line; if (!L) return;
    const u = L.anchor + (performance.now() - L.clockAt) / this.msPerUnit;
    if (u >= L.total) { this.drv.setViseme('rest'); return; }
    let i = L.segs.findIndex((x) => x.start + x.dur > u); if (i < 0) i = L.segs.length - 1;
    const sg = L.segs[i], nx = L.segs[i + 1], k = (u - sg.start) / sg.dur;
    // ease into the next shape over the last 35% of each segment
    if (nx && k > 0.65 && nx.v !== sg.v) { const m = (k - 0.65) / 0.35; this.drv.setVisemeMix(sg.v, sg.w * (1 - m), nx.v, nx.w * m); }
    else this.drv.setViseme(sg.v, sg.w); }
}

// ---------- speaker: Claude voices > browser voices > silent ----------
export const splitSentences = (text) => (text.match(/[^.!?।…]+[.!?।…]*\s*/g) || [text]).map((x) => x.trim()).filter(Boolean);

export class Speaker {
  constructor(lip, { tts = null, onState = () => {} } = {}) {
    this.lip = lip; this.tts = tts; this.onState = onState; this.voice = 'airy'; this.rate = 1; this.muted = false; this.busy = false; this._tok = 0;
    if (tts) {
      tts.onLine(({ id }) => { const L = this.lines && this.lines[id]; if (L != null) { if (this.lip.line) this.lip.end(); this.lip.begin(L); } });
      tts.onPosition(({ ms }) => this.lip.position(ms));
      tts.onState(({ state }) => { if (state === 'idle') { this.lip.end(); } });
    }
  }
  get mode() { return this.muted ? 'silent' : this.tts ? 'claude' : ('speechSynthesis' in window ? 'browser' : 'silent'); }
  stop() { this._tok++; try { this.tts && this.tts.stop(); } catch {} try { window.speechSynthesis && speechSynthesis.cancel(); } catch {} this.lip.end(); this.busy = false; this.onState('idle'); }
  async say(text) {
    const tok = ++this._tok, parts = splitSentences(text); this.busy = true; this.onState('speaking');
    try {
      if (this.mode === 'claude') {
        this.lines = Object.fromEntries(parts.map((p, i) => [`l${tok}_${i}`, p]));
        await this.tts.speak(parts.map((p, i) => ({ text: p, id: `l${tok}_${i}`, voice: this.voice, rate: this.rate })));
      } else if (this.mode === 'browser') {
        for (const p of parts) { if (tok !== this._tok) break; await this._browser(p); }
      } else {
        for (const p of parts) { if (tok !== this._tok) break; this.lip.begin(p);
          await new Promise((r) => setTimeout(r, textToVisemes(p).total * this.lip.msPerUnit / this.rate)); if (tok === this._tok) this.lip.end(); }
      }
    } catch (e) { if (tok === this._tok && this.mode === 'claude' && e && e.code !== 'viewer_stopped') { this.tts = null; return this.say(text); } }
    finally { if (tok === this._tok) { this.lip.end(); this.busy = false; this.onState('idle'); } }
  }
  _browser(text) { const tok = this._tok; return new Promise((resolve) => {
    const u = new SpeechSynthesisUtterance(text), vs = speechSynthesis.getVoices();
    const pick = vs.find((v) => /female|zira|aria|jenny|samantha|google uk english female|neerja|swara|heera/i.test(v.name)) || vs.find((v) => /^en/i.test(v.lang));
    if (/[ऀ-ॿ]/.test(text)) { const hi = vs.find((v) => /^hi/i.test(v.lang)); if (hi) u.voice = hi; } else if (pick) u.voice = pick;
    u.rate = this.rate; u.pitch = 1.08;
    u.onstart = () => this.lip.begin(text); u.onboundary = (e) => this.lip.boundary(e.charIndex);
    u.onend = u.onerror = () => { if (tok === this._tok) this.lip.end(); resolve(); };
    setTimeout(resolve, 2000 + text.length * 160);                           // some engines never fire onend
    speechSynthesis.speak(u); }); }
}
