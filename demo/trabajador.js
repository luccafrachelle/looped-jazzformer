// Corre el modelo y arma el audio fuera del hilo de la página.
// Entran {tipo: "generar" | "sonido", pedido, ...} y {tipo: "parar"}; cada respuesta lleva el número de su pedido.
import { crear, muestrear, azar } from "./motor.js?v=6092ba91";
import { sintetizar, wav } from "./musica.js?v=6092ba91";

const REVISION = "120d959ed8f5ade58e38c53def1ce5a7216e0ae1";
const ORIGEN = `https://huggingface.co/spaces/frachee/looped-jazzformer/resolve/${REVISION}/`;
const PESOS = {
  L4: { largo: 60198912, sha: "f60061c0fdfc06c80c334f49105a539e45110bcff22a520d55ea3373e7969b55" },
  G8: { largo: 59010048, sha: "9ca5f95a29150a9450aabe6ec15119ca49f08669bc9866cf73f4fe399e03b14d" },
};

let modulo, enMemoria = null, control = null; // en memoria queda un solo modelo

const respirar = () => new Promise((r) => setTimeout(r)); // deja entrar los mensajes
const falla = (causa) => Object.assign(new Error(causa), { causa });

async function pedir(url, opciones) {
  try {
    const r = await fetch(url, opciones);
    if (r.ok) return r;
  } catch (e) {
    if (opciones.signal.aborted) throw e;
  }
  throw falla("descarga");
}

async function esElModelo(b, { largo, sha }) {
  if (b.length !== largo) return false;
  if (!globalThis.crypto?.subtle) throw falla("navegador");
  const h = new Uint8Array(await crypto.subtle.digest("SHA-256", b));
  return Array.from(h, (x) => x.toString(16).padStart(2, "0")).join("") === sha;
}

async function descargar(url, largo, signal, avisar) {
  const r = await pedir(url, { signal, cache: "no-store" }), b = new Uint8Array(largo);
  let n = 0, avisado = 0;
  avisar({ tipo: "descarga", hecho: 0, total: largo });
  try {
    for (const l = r.body.getReader(); ;) {
      const { done, value } = await l.read();
      if (done) break;
      if (n + value.length > largo) { l.cancel().catch(() => {}); throw falla("descarga"); }
      b.set(value, n); n += value.length;
      if (n - avisado > largo / 200 || n === largo) { avisado = n; avisar({ tipo: "descarga", hecho: n, total: largo }); }
    }
  } catch (e) {
    throw signal.aborted ? e : falla("descarga");
  }
  if (n !== largo) throw falla("descarga");
  return b;
}

async function traerPesos(nombre, signal, avisar) {
  if (enMemoria?.nombre === nombre) return enMemoria.b;
  enMemoria = null;
  const url = `${ORIGEN}${nombre}.bin`, dato = PESOS[nombre];
  let cache = null, b = null;
  try {
    cache = await caches.open(`jazzformer-${REVISION.slice(0, 7)}`);
    const r = await cache.match(url);
    if (r) { b = new Uint8Array(await r.arrayBuffer()); if (!(await esElModelo(b, dato))) { b = null; await cache.delete(url); } }
  } catch { b = null; /* sin caché se baja igual */ }
  if (!b) {
    b = await descargar(url, dato.largo, signal, avisar);
    if (!(await esElModelo(b, dato))) throw falla("descarga");
    try { await cache?.put(url, new Response(b, { headers: { "content-length": String(b.length) } })); } catch { /* sin espacio */ }
  }
  enMemoria = { nombre, b };
  return b;
}

async function generar({ modelo, ids, n, temperatura, topP, semilla }, signal, avisar) {
  const pesos = await traerPesos(modelo, signal, avisar);
  modulo ??= await WebAssembly.compile(await (await pedir(new URL("./motor.wasm?v=6092ba91", import.meta.url), { signal })).arrayBuffer());
  signal.throwIfAborted();
  const M = await crear(modulo, pesos, modelo, ids.length + n), rnd = azar(semilla);
  let logits;
  for (let i = 0; i < ids.length; i++) {
    logits = M.paso(ids[i], i);
    if (i % 4 === 3) { avisar({ tipo: "lectura", hecho: i + 1, total: ids.length }); await respirar(); signal.throwIfAborted(); }
  }
  const t0 = performance.now();
  let k = 0;
  while (k < n && !signal.aborted) {
    const id = muestrear(logits, temperatura, topP, rnd);
    if (id === 2) break; // fin de la pieza
    avisar({ tipo: "ficha", id, hecho: ++k, total: n });
    if (k < n) logits = M.paso(id, ids.length + k - 1);
    if (k % 4 === 0) await respirar();
  }
  return k ? (1000 * k) / Math.max(1, performance.now() - t0) : 0;
}

function causaDe(e) {
  if (e.causa) return e.causa;
  if (e instanceof RangeError || /memor|alloc|bounds/i.test(e.message)) return "memoria";
  if (e instanceof WebAssembly.CompileError || e instanceof WebAssembly.LinkError) return "navegador";
  return "otra";
}

onmessage = async ({ data }) => {
  if (data.tipo === "parar") return void control?.abort();
  const { pedido } = data, avisar = (m, pasar = []) => postMessage({ ...m, pedido }, pasar);
  let signal;
  try {
    if (data.tipo === "sonido") {
      const b = wav(sintetizar(data.notas));
      return avisar({ tipo: "sonido", wav: b }, [b]);
    }
    control?.abort(); // un pedido nuevo reemplaza al anterior
    control = new AbortController();
    signal = control.signal;
    const porSegundo = await generar(data, signal, avisar);
    avisar({ tipo: "fin", porSegundo, detenido: signal.aborted });
  } catch (e) {
    if (signal?.aborted) return avisar({ tipo: "fin", porSegundo: 0, detenido: true });
    avisar({ tipo: "error", causa: causaDe(e), detalle: String(e?.message ?? e) });
  }
};
