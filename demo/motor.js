// Envoltura de motor.wasm: carga, un paso por token y muestreo.
export const MODELOS = { L4: { bloques: 8, looped: 1, vueltas: 4 }, G8: { bloques: 8, looped: 0, vueltas: 0 } };

export async function crear(modulo, pesos, nombre, tMax) {
  const m = MODELOS[nombre], { exports: x } = await WebAssembly.instantiate(modulo, {});
  const p = x.reservar(pesos.length);
  if (!p) throw new Error("memoria");
  new Uint8Array(x.memory.buffer, p, pesos.length).set(pesos);
  const leidos = x.iniciar(p, m.bloques, m.looped, tMax, m.vueltas);
  if (!leidos) throw new Error("memoria");
  if (leidos !== pesos.length) throw new Error("pesos incompletos");
  const c = new Float32Array(x.memory.buffer, x.tabla_cos(), tMax * 64), s = new Float32Array(x.memory.buffer, x.tabla_sen(), tMax * 64);
  for (let t = 0; t < tMax; t++) for (let i = 0; i < 64; i++) {
    const a = t / 10000 ** ((2 * (i % 32)) / 64);
    c[t * 64 + i] = Math.cos(a); s[t * 64 + i] = Math.sin(a);
  }
  return { paso: (tok, pos) => new Float32Array(x.memory.buffer, x.paso(tok, pos, m.vueltas), 676) };
}

export function azar(semilla) { // mulberry32
  let a = semilla >>> 0;
  return () => { a = (a + 0x6d2b79f5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
}

export function muestrear(logits, temperatura, topP, rnd) {
  let mx = -Infinity; for (const v of logits) if (v > mx) mx = v;
  const p = Array.from(logits, (v, i) => [Math.exp((v - mx) / temperatura), i]).sort((a, b) => b[0] - a[0]);
  let z = 0; for (const q of p) z += q[0];
  let ac = 0, n = 0; while (n < p.length && ac < topP * z) ac += p[n++][0];
  let u = rnd() * ac; for (let i = 0; i < n; i++) if ((u -= p[i][0]) < 0) return p[i][1];
  return p[0][1];
}
