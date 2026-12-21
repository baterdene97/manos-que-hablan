// Reconocimiento de signos de LSE con un modelo entrenado sobre SWL-LSE
// (SignaMed, CC BY 4.0, https://zenodo.org/records/13691887).
// Los rasgos de cada imagen deben calcularse exactamente igual que en train/extract.py.

const POSE = [13, 14, 15, 16, 19, 20, 0];   // codos, muñecas, índices y nariz
export const D = 143;

// Rasgos de una imagen: forma de cada mano (coordenadas 3D en metros, relativas a la muñeca
// y escaladas por el tamaño de la palma) + posición de brazos y cabeza respecto a los hombros.
export function frameFeatures(hands, pose) {
  const v = new Float32Array(D);
  const slots = {};
  (hands?.worldLandmarks || []).forEach((lm, i) => {
    let side = hands.handedness[i]?.[0]?.categoryName || "Right";
    if (slots[side]) side = side === "Right" ? "Left" : "Right";
    slots[side] ??= lm;
  });
  ["Left", "Right"].forEach((side, k) => {
    const lm = slots[side]; if (!lm) return;
    const w = lm[0], m = lm[9];
    const s = Math.hypot(m.x - w.x, m.y - w.y, m.z - w.z) || 1e-6;
    for (let i = 1; i < 21; i++) {
      const o = k * 61 + (i - 1) * 3;
      v[o] = (lm[i].x - w.x) / s; v[o + 1] = (lm[i].y - w.y) / s; v[o + 2] = (lm[i].z - w.z) / s;
    }
    v[k * 61 + 60] = 1;
  });
  const b = pose?.worldLandmarks?.[0];
  if (b) {
    const cx = (b[11].x + b[12].x) / 2, cy = (b[11].y + b[12].y) / 2, cz = (b[11].z + b[12].z) / 2;
    const s = Math.hypot(b[11].x - b[12].x, b[11].y - b[12].y, b[11].z - b[12].z) || 1e-6;
    POSE.forEach((j, n) => {
      v[122 + n * 3] = (b[j].x - cx) / s; v[123 + n * 3] = (b[j].y - cy) / s; v[124 + n * 3] = (b[j].z - cz) / s;
    });
  }
  return v;
}

export async function loadLSE(base = "./model/") {
  const meta = await (await fetch(base + "lse.json")).json();
  const buf = await (await fetch(base + "lse.bin")).arrayBuffer();
  const i8 = new Int8Array(buf);
  const layers = meta.layers.map(L => ({ ...L, W: i8.subarray(L.offset, L.offset + L.in * L.out) }));
  return { ...meta, layers };
}

function forward(model, x) {
  let h = x;
  model.layers.forEach((L, li) => {
    const acc = new Float32Array(L.out);
    for (let i = 0; i < L.in; i++) {
      const hi = h[i]; if (hi === 0) continue;
      const row = i * L.out;
      for (let j = 0; j < L.out; j++) acc[j] += hi * L.W[row + j];
    }
    const o = new Float32Array(L.out);
    for (let j = 0; j < L.out; j++) {
      const z = acc[j] * L.scale[j] + L.b[j];
      o[j] = li < model.layers.length - 1 ? Math.max(0, z) : z;
    }
    h = o;
  });
  let mx = -Infinity; for (const z of h) mx = Math.max(mx, z);
  let sum = 0; const p = h.map(z => { const e = Math.exp(z - mx); sum += e; return e; });
  return p.map(e => e / sum);
}

// Va guardando las últimas imágenes y, cada poco, clasifica la ventana más reciente.
export class LSERecognizer {
  constructor(model, { windowMs = 1500, everyMs = 150 } = {}) {
    this.m = model; this.windowMs = windowMs; this.everyMs = everyMs;
    this.frames = []; this.lastRun = 0; this.prevTop = null;
  }
  push(t, v) {
    this.frames.push({ t, v });
    while (this.frames.length && this.frames[0].t < t - this.windowMs - 200) this.frames.shift();
  }
  reset() { this.frames = []; this.prevTop = null; }
  // Devuelve { top: [{label, p}], stable } o null si aún no toca.
  run(t) {
    if (t - this.lastRun < this.everyMs) return null;
    this.lastRun = t;
    const win = this.frames.filter(f => f.t >= t - this.windowMs);
    const withHands = win.filter(f => f.v[60] || f.v[121]).length;
    if (win.length < 4 || withHands < win.length * 0.4) { this.prevTop = null; return { top: [], stable: null }; }
    const { T, D: d, mu, sd } = this.m;
    const x = new Float32Array(T * d);
    for (let k = 0; k < T; k++) {
      const f = win[Math.round(k * (win.length - 1) / (T - 1))].v;
      for (let j = 0; j < d; j++) x[k * d + j] = (f[j] - mu[k * d + j]) / sd[k * d + j];
    }
    const p = forward(this.m, x);
    // Varias clases son variantes del mismo signo ("garganta", "garganta2"): se suman.
    const byName = new Map();
    p.forEach((v, i) => { const n = this.m.names[i]; if (n) byName.set(n, (byName.get(n) || 0) + v); });
    const top = [...byName].sort((a, b) => b[1] - a[1]).slice(0, 3).map(([label, v]) => ({ label, p: v }));
    const best = top[0];
    // Solo se da por bueno si el mismo signo gana, con mucha confianza, tres veces seguidas.
    this.streak = best && best.p >= this.m.threshold && this.prevTop === best.label ? (this.streak || 1) + 1 : 1;
    this.prevTop = best?.label ?? null;
    const stable = this.streak >= 3 ? best.label : null;
    return { top, stable };
  }
}
