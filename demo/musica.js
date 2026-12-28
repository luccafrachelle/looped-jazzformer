// Notas <-> tokens, MIDI y sonido. Mismas reglas que jazzloop (tokenizer.py, notes.py, midi_io.py).
// Nota: {t, d, p, v} con t y d en pasos de 10 ms.
const redondear = (x) => { const f = Math.floor(x), r = x - f; return r < 0.5 ? f : r > 0.5 ? f + 1 : f % 2 ? f + 1 : f; }; // como np.rint

export function crearTok({ tipo, ticks, altura, vel }) {
  const de = (k, arr) => new Map(tipo.flatMap((t, i) => (t === k ? [[arr[i], i]] : [])));
  const T = de(1, ticks), P = de(2, altura), VE = de(3, vel), Du = de(4, ticks);
  const pasos = [...T.keys()].sort((a, b) => b - a), vels = [...VE.keys()].sort((a, b) => a - b);
  const cuerpo = (notas) => { // notas ya ajustadas y ordenadas
    const s = []; let t = 0;
    for (const n of notas) {
      for (let r = n.t - t; r > 0;) { const k = pasos.find((x) => x <= r); s.push(T.get(k)); r -= k; }
      t = n.t; s.push(P.get(n.p), VE.get(n.v), Du.get(n.d));
    }
    return s;
  };
  const ajustar = (n) => ({ ...n, v: vels.reduce((a, b) => (Math.abs(b - n.v) < Math.abs(a - n.v) ? b : a)),
    d: Math.min(600, Math.max(1, n.d <= 200 ? n.d : redondear(n.d / 5) * 5)) });
  return {
    BOS: 1, EOS: 2,
    // notas en ms {t, d, p, v} -> tokens; si no entra completo, el final, empezando en una nota completa
    codificar(ms, max = 512) {
      ms = ms.filter((n) => n.d > 0 && n.p >= 21 && n.p <= 108);
      const t0 = ms.reduce((a, n) => Math.min(a, n.t), Infinity), vistas = new Map();
      for (const n of ms) {
        const q = { t: redondear((n.t - t0) / 10), d: Math.max(1, redondear(Math.min(n.d, 6000) / 10)), p: n.p, v: n.v }, k = q.t * 128 + q.p;
        if (!vistas.has(k) || vistas.get(k).d < q.d) vistas.set(k, q);
      }
      const c = cuerpo([...vistas.values()].sort((a, b) => a.t - b.t || a.p - b.p).map(ajustar));
      if (c.length < max) return [1, ...c];
      let i = c.length - max; while (i < c.length && tipo[c[i - 1]] !== 4) i++;
      return c.slice(i);
    },
    // lector incremental: dar(token) devuelve la nota cuando se completa
    lector() {
      let t = 0, p = null, v = null;
      return { get t() { return t; }, dar(i) {
        const k = tipo[i];
        if (k === 0) return null;
        if (k === 1) { p = v = null; t += ticks[i]; }
        else if (k === 2) { p = altura[i]; v = null; }
        else if (k === 3) { if (p === null || v !== null) p = v = null; else v = vel[i]; }
        else { const n = p !== null && v !== null ? { t, d: ticks[i], p, v } : null; p = v = null; return n; }
        return null;
      } };
    },
  };
}

export function leerMidi(b) { // Uint8Array -> notas en ms, con el pedal pasado a duraciones
  const v = new DataView(b.buffer, b.byteOffset, b.byteLength), txt = (i) => String.fromCharCode(...b.subarray(i, i + 4));
  if (b.length < 14 || txt(0) !== "MThd") throw new Error("midi");
  const div = v.getInt16(12); if (div <= 0) throw new Error("midi");
  let i = 8 + v.getUint32(4); const notas = [], tempos = [[0, 500000]], pedal = [];
  for (; i + 8 <= b.length;) {
    const largo = v.getUint32(i + 4), fin = i + 8 + largo, pista = txt(i) === "MTrk"; let k = i + 8; i = fin;
    if (!pista) continue; if (fin > b.length) throw new Error("midi");
    const vlq = () => { let x = 0, c; do { if (k >= fin) throw new Error("midi"); c = b[k++]; x = x * 128 + (c & 127); } while (c & 128); return x; };
    let t = 0, st = 0; const abiertas = new Map();
    while (k < fin) {
      t += vlq(); let s = st; if (b[k] & 128) { s = b[k++]; if (s < 0xf0) st = s; } // hay archivos que siguen con el estado anterior tras un metaevento
      if (s === 0xff) { const m = b[k++], n = vlq(); if (m === 0x51 && n === 3) tempos.push([t, (b[k] << 16) | (b[k + 1] << 8) | b[k + 2]]); k += n; if (m === 0x2f) break; continue; }
      if (s === 0xf0 || s === 0xf7) { k += vlq(); continue; }
      const h = s >> 4, c = s & 15, a = b[k++], w = h === 12 || h === 13 ? 0 : b[k++];
      if (h < 8 || k > fin) throw new Error("midi");
      if (c === 9) continue;
      if (h === 11 && a === 64) pedal.push([t, w]);
      const q = c * 128 + a;
      if (h === 9 && w > 0) { if (!abiertas.has(q)) abiertas.set(q, []); abiertas.get(q).push([t, w]); }
      else if ((h === 8 || h === 9) && abiertas.get(q)?.length) { const [t0, x] = abiertas.get(q).shift(); if (t > t0) notas.push([t0, t, a, x]); }
    }
  }
  tempos.sort((a, b) => a[0] - b[0]);
  const ac = [0]; for (let j = 1; j < tempos.length; j++) ac[j] = ac[j - 1] + ((tempos[j][0] - tempos[j - 1][0]) * tempos[j - 1][1]) / div / 1000;
  const ms = (t) => { let lo = 0, hi = tempos.length - 1; while (lo < hi) { const m = (lo + hi + 1) >> 1; if (tempos[m][0] <= t) lo = m; else hi = m - 1; } return ac[lo] + ((t - tempos[lo][0]) * tempos[lo][1]) / div / 1000; };
  const N = notas.map(([a, z, p, x]) => { const t = redondear(ms(a)); return { t, f: redondear(ms(z)), p, v: x }; }).sort((a, b) => a.t - b.t || a.p - b.p);
  const tramos = []; let baja = null; pedal.sort((a, b) => a[0] - b[0]);
  for (const [t, x] of pedal) { const m = ms(t); if (x >= 64) baja ??= m; else if (baja !== null) { if (m > baja) tramos.push([baja, m]); baja = null; } }
  const fin = N.reduce((a, n) => Math.max(a, n.f), 0); if (baja !== null && fin > baja) tramos.push([baja, fin]);
  const sig = new Map(); let j;
  for (let q = N.length - 1; q >= 0; q--) {
    const n = N[q], prox = sig.get(n.p) ?? Infinity; sig.set(n.p, n.t); let f = n.f;
    let lo = 0, hi = tramos.length; while (lo < hi) { const m = (lo + hi) >> 1; if (tramos[m][0] <= n.f) lo = m + 1; else hi = m; } j = lo - 1;
    if (j >= 0 && n.f < tramos[j][1]) f = tramos[j][1];
    if (f > prox && prox > n.t) f = Math.max(prox, n.f);
    n.d = redondear(f - n.t);
  }
  return N;
}

export function escribirMidi(notas) { // 120 pulsos por minuto, un tick = 10 ms
  const ev = notas.flatMap((n) => [[n.t, 1, 0x90, n.p, n.v], [n.t + n.d, 0, 0x80, n.p, 0]]).sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  const vlq = (x) => { const s = [x & 127]; while ((x >>= 7)) s.unshift((x & 127) | 128); return s; };
  const c = [0, 0xff, 0x51, 3, 7, 0xa1, 0x20, 0, 0xc0, 0]; let t = 0;
  for (const [a, , s, p, v] of ev) { c.push(...vlq(a - t), s, p, v); t = a; }
  c.push(0, 0xff, 0x2f, 0);
  const n = c.length; return new Uint8Array([77, 84, 104, 100, 0, 0, 0, 6, 0, 0, 0, 1, 0, 50, 77, 84, 114, 107, n >>> 24, (n >> 16) & 255, (n >> 8) & 255, n & 255, ...c]);
}

export const SR = 22050;
export function sintetizar(notas) { // piano aditivo simple, sin muestras de terceros
  const fin = notas.reduce((a, n) => Math.max(a, n.t + Math.min(n.d, 250)), 0) / 100 + 1, N = Math.ceil(fin * SR), x = new Float32Array(N);
  for (const n of notas) {
    const v = n.v / 127, f0 = 440 * 2 ** ((n.p - 69) / 12), dur = n.d / 100, rel = 0.12, i0 = Math.floor((n.t / 100) * SR);
    const L = Math.min(N - i0, Math.floor(Math.min(dur + 5 * rel, 9) * SR)), off = Math.floor(dur * SR), g = v ** 1.7 * (1.15 - 0.006 * (n.p - 60));
    const tau = 3.2 * 2 ** (-(n.p - 48) / 17), B = 2e-4 * 2 ** (((n.p - 49) / 12) * 0.9);
    for (let k = 1; k <= 16; k++) {
      const fk = k * f0 * Math.sqrt(1 + B * k * k); if (fk > SR * 0.42) break;
      const a = (g * Math.exp(-(k - 1) * (0.62 - 0.38 * v)) * Math.abs(Math.sin((Math.PI * k) / 8.3))) / Math.abs(Math.sin(Math.PI / 8.3)); if (a < 1e-4) continue;
      const tk = tau / (1 + 0.22 * (k - 1)), d1 = Math.exp(-1 / (tk * 0.35 * SR)), d2 = Math.exp(-1 / (tk * 1.8 * SR)), dr = Math.exp(-1 / (rel * SR));
      const w = (2 * Math.PI * fk) / SR, c = Math.cos(w), s = Math.sin(w), fase = (n.p * 7.13 + k * 2.39) % 6.283;
      let re = Math.cos(fase), im = Math.sin(fase), e1 = 0.7 * a, e2 = 0.3 * a;
      for (let i = 0; i < L; i++) {
        x[i0 + i] += (e1 + e2) * im * (i < 66 ? i / 66 : 1);
        const r = re * c - im * s; im = re * s + im * c; re = r; e1 *= d1; e2 *= d2; if (i >= off) { e1 *= dr; e2 *= dr; }
      }
    }
  }
  const eco = new Float32Array(N); // reverberación corta: cuatro peines y dos pasa-todo
  for (const [M, r] of [[1116, 0.72], [1188, 0.71], [1277, 0.7], [1356, 0.69]]) { const b = new Float32Array(M); let lp = 0; for (let i = 0, j = 0; i < N; i++, j = (j + 1) % M) { const y = b[j]; lp = y * 0.7 + lp * 0.3; b[j] = x[i] + lp * r; eco[i] += y * 0.25; } }
  for (const M of [556, 225]) { const b = new Float32Array(M); for (let i = 0, j = 0; i < N; i++, j = (j + 1) % M) { const y = b[j], u = eco[i]; eco[i] = y - u * 0.5; b[j] = u + y * 0.5; } }
  let e = 0; for (let i = 0; i < N; i++) { x[i] += eco[i] * 0.22; e += x[i] * x[i]; }
  const k = 0.09 / Math.sqrt(e / N + 1e-12), F = SR / 2; for (let i = 0; i < N; i++) x[i] = Math.tanh(x[i] * k) * Math.min(1, (N - i) / F);
  return x;
}
export function wav(x) {
  const b = new DataView(new ArrayBuffer(44 + x.length * 2)), s = (o, t) => [...t].forEach((c, i) => b.setUint8(o + i, c.charCodeAt(0)));
  s(0, "RIFF"); b.setUint32(4, 36 + x.length * 2, true); s(8, "WAVEfmt "); b.setUint32(16, 16, true); b.setUint16(20, 1, true); b.setUint16(22, 1, true);
  b.setUint32(24, SR, true); b.setUint32(28, SR * 2, true); b.setUint16(32, 2, true); b.setUint16(34, 16, true); s(36, "data"); b.setUint32(40, x.length * 2, true);
  for (let i = 0; i < x.length; i++) b.setInt16(44 + i * 2, Math.round(x[i] * 32000), true);
  return b.buffer;
}
