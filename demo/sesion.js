// Estado de la demo: el comienzo, el pedido al modelo y el resultado. No toca el DOM de la página.
import { crearTok, leerMidi, escribirMidi } from "./musica.js?v=a5a6f2c0";

const DESDE_CERO = "Desde cero", MAX_BYTES = 500000, MAX_FICHAS = 2048, FICHAS_POR_NOTA = 3.7, UN_DIA = 864e5, SILENCIO = 5000, MAX_NOTA = 6000;
const ERRORES = {
  descarga: "No se pudo descargar el modelo. Revisá la conexión y probá de nuevo.",
  memoria: "No alcanzó la memoria del navegador. Cerrá otras pestañas o probá con menos notas.",
  navegador: "Este navegador no puede correr el modelo. Probá con una versión reciente de Chrome, Firefox o Safari.",
  arranque: "No se pudo iniciar el modelo. Recargá la página o probá con una versión reciente de Chrome, Firefox o Safari.",
  otra: "Algo falló al generar. Recargá la página y probá de nuevo.",
};
const OCUPADAS = new Set(["descargando", "leyendo", "generando", "sintetizando"]);

const entre = (x, min, max, porDefecto) => { const n = parseFloat(x); return Number.isFinite(n) ? Math.min(max, Math.max(min, n)) : porDefecto; };
const cuantasNotas = (n) => (n === 1 ? "1 nota" : `${n} notas`);

// notas en ms: ningún silencio pasa de 5 s; lo demás queda igual
function acortarSilencios(notas) {
  let fin = Infinity, quitado = 0;
  return notas.filter((n) => n.d > 0 && n.p >= 21 && n.p <= 108).sort((a, b) => a.t - b.t).map((n) => {
    quitado += Math.max(0, n.t - quitado - fin - SILENCIO);
    const t = n.t - quitado, f = t + Math.min(n.d, MAX_NOTA); // el tokenizador corta cada nota a 6 s
    fin = fin === Infinity ? f : Math.max(fin, f);
    return { ...n, t };
  });
}

class Sesion extends EventTarget {
  #datos; #tok; #trabajador = null; #ids = [1]; #lector = null;
  #pedido = 0; // lo que llega con otro número es de un pedido viejo y se descarta
  #cambio = 0; // lo mismo para los comienzos que tardan en leerse
  #deteniendo = false; #fin = null;
  antes = []; despues = []; urls = null; fase = "quieto"; audio = new Audio();

  constructor(datos) {
    super();
    this.#datos = datos; this.#tok = crearTok(datos.tok);
    this.comienzos = [...Object.keys(datos.comienzos), DESDE_CERO];
    this.audio.preload = "auto";
    this.elegirComienzo(this.comienzos[0]);
  }

  elegirComienzo(nombre) {
    if (!this.comienzos.includes(nombre)) throw new Error("Ese comienzo no existe. Elegí otro de la lista.");
    this.#cambio++;
    this.#poner(nombre === DESDE_CERO ? [1] : this.#datos.comienzos[nombre]);
  }

  async cargarMidi(archivo) {
    const cambio = ++this.#cambio;
    if (archivo.size > MAX_BYTES) throw new Error("Ese MIDI es demasiado grande: el máximo es 500 KB.");
    let notas;
    try {
      notas = leerMidi(new Uint8Array(await archivo.arrayBuffer()));
      if (!notas.every((n) => n.t < UN_DIA)) throw new Error("midi");
    } catch { throw new Error("No se pudo leer ese archivo como MIDI. Probá con otro .mid."); }
    const ids = this.#tok.codificar(acortarSilencios(notas));
    if (!this.#leer(ids)[0].length) throw new Error("Ese MIDI no tiene notas de piano. Probá con otro.");
    if (cambio === this.#cambio) this.#poner(ids); // si mientras tanto se eligió otro comienzo, vale el último
  }

  usarNotas(notasMs) {
    const notas = notasMs.filter((n) => [n.t, n.d, n.p, n.v].every(Number.isFinite) && n.t < UN_DIA);
    const ids = this.#tok.codificar(acortarSilencios(notas));
    if (!this.#leer(ids)[0].length) throw new Error("Todavía no hay notas. Tocá algo en el teclado y probá de nuevo.");
    this.#cambio++;
    this.#poner(ids);
  }

  generar({ modelo = "L4", notas, temperatura, topP, semilla } = {}) {
    if (OCUPADAS.has(this.fase)) return;
    if (modelo !== "L4" && modelo !== "G8") throw new Error("Elegí el modelo L4 o el G8.");
    this.#limpiar();
    [, this.#lector] = this.#leer(this.#ids);
    const n = Math.min(Math.round(entre(notas, 40, 400, 130) * FICHAS_POR_NOTA), MAX_FICHAS - this.#ids.length);
    this.#pedido++;
    this.#cambiarFase("leyendo", "Preparando el modelo", null);
    this.#enviar({
      tipo: "generar", modelo, ids: this.#ids, n,
      temperatura: entre(temperatura, 0.7, 1.2, 1), topP: entre(topP, 0.8, 1, 0.95), semilla: Math.floor(entre(semilla, 0, 4294967295, 1)),
    });
  }

  parar() { // lo que ya se generó queda para escuchar
    if (this.#deteniendo || !OCUPADAS.has(this.fase) || this.fase === "sintetizando") return;
    this.#deteniendo = true;
    this.#trabajador?.postMessage({ tipo: "parar" });
    this.#cambiarFase(this.fase, "Deteniendo", null);
  }

  #leer(ids) {
    const lector = this.#tok.lector(), notas = [];
    for (const i of ids) { const n = lector.dar(i); if (n) notas.push(n); }
    return [notas, lector];
  }

  #poner(ids) {
    if (OCUPADAS.has(this.fase)) this.#trabajador?.postMessage({ tipo: "parar" });
    this.#pedido++;
    this.#limpiar();
    this.#ids = ids; [this.antes] = this.#leer(ids);
    const recortado = ids[0] !== this.#tok.BOS; // no entró completo: el tokenizador deja sólo el final
    this.#cambiarFase("quieto", recortado ? `Es largo: uso las últimas ${cuantasNotas(this.antes.length)}.` : "", null);
    this.#avisar("comienzo", { antes: this.antes });
  }

  #limpiar() {
    this.despues = []; this.#fin = null; this.#deteniendo = false;
    if (!this.urls) return;
    this.audio.pause(); this.audio.removeAttribute("src"); this.audio.load();
    URL.revokeObjectURL(this.urls.wav); URL.revokeObjectURL(this.urls.mid);
    this.urls = null;
  }

  #enviar(mensaje) {
    try {
      if (!this.#trabajador) {
        const w = this.#trabajador = new Worker(new URL("./trabajador.js?v=a5a6f2c0", import.meta.url), { type: "module" });
        w.onmessage = ({ data }) => { if (data.pedido === this.#pedido) this.#recibir(data); };
        w.onerror = (e) => { // no cargó: el próximo intento crea otro
          e.preventDefault?.(); w.terminate();
          if (this.#trabajador === w) this.#trabajador = null;
          if (OCUPADAS.has(this.fase)) this.#fallar("arranque", e.message);
        };
      }
      this.#trabajador.postMessage({ ...mensaje, pedido: this.#pedido });
    } catch (e) { this.#fallar("arranque", e.message); }
  }

  #recibir(m) {
    const avance = m.hecho / m.total;
    if (m.tipo === "descarga") {
      if (!this.#deteniendo) this.#cambiarFase("descargando", `Descargando el modelo: ${Math.round(m.hecho / 1e6)} de ${Math.round(m.total / 1e6)} MB`, avance);
    } else if (m.tipo === "lectura") {
      if (!this.#deteniendo) this.#cambiarFase("leyendo", "Leyendo el comienzo", avance);
    } else if (m.tipo === "ficha") {
      const nota = this.#lector.dar(m.id);
      if (nota) { this.despues.push(nota); this.#avisar("nota", { nota, cuantas: this.despues.length }); }
      // quien escucha "nota" puede haber cambiado el comienzo
      if (m.pedido === this.#pedido && !this.#deteniendo && (nota || m.hecho === 1)) this.#cambiarFase("generando", `Generando: ${cuantasNotas(this.despues.length)}`, avance);
    } else if (m.tipo === "fin") this.#terminar(m);
    else if (m.tipo === "sonido") this.#mostrar(m.wav);
    else if (m.tipo === "error") this.#fallar(m.causa, m.detalle);
  }

  #terminar({ porSegundo, detenido }) {
    this.#deteniendo = false;
    if (!this.despues.length) {
      return detenido ? this.#cambiarFase("quieto", "Detenido.", null) : this.#cambiarFase("error", "El modelo dio la pieza por terminada. Probá con otra versión.", null);
    }
    this.#fin = { cuantas: this.despues.length, porSegundo, detenido };
    this.#cambiarFase("sintetizando", "Armando el audio", null);
    if (this.#fin) this.#enviar({ tipo: "sonido", notas: [...this.antes, ...this.despues] });
  }

  #mostrar(wav) {
    const url = (datos, type) => URL.createObjectURL(new Blob([datos], { type }));
    this.urls = { wav: url(wav, "audio/wav"), mid: url(escribirMidi([...this.antes, ...this.despues]), "audio/midi") };
    this.audio.src = this.urls.wav;
    const fin = this.#fin, pedido = this.#pedido;
    this.#cambiarFase("listo", `${fin.detenido ? "Detenido" : "Listo"}: ${cuantasNotas(fin.cuantas)} ${fin.cuantas === 1 ? "nueva" : "nuevas"}.`, null);
    if (pedido === this.#pedido) this.#avisar("listo", fin);
  }

  #fallar(causa, detalle) {
    console.error("demo:", causa, detalle ?? "");
    this.#deteniendo = false;
    this.#cambiarFase("error", ERRORES[causa] ?? ERRORES.otra, null);
  }

  #cambiarFase(fase, texto, avance) { this.fase = fase; this.#avisar("fase", { fase, texto, avance }); }
  #avisar(tipo, detail) { this.dispatchEvent(new CustomEvent(tipo, { detail })); }
}

export async function crearSesion() {
  let datos;
  try {
    const r = await fetch(new URL("./datos.json?v=a5a6f2c0", import.meta.url));
    if (!r.ok) throw new Error(String(r.status));
    datos = await r.json();
  } catch { throw new Error("No se pudo cargar la demo. Revisá la conexión y recargá la página."); }
  return new Sesion(datos);
}
