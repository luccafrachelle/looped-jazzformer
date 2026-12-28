// La página: une la sesión (modelo), la escena (disco) y el piano (sonido en vivo) con los controles.
const VERSION = "62c24fe3"; // la escribe scripts/version_demo.sh
const $ = (id) => document.getElementById(id);

// GitHub Pages guarda cada archivo diez minutos: si la página es de otra versión que este código, se pide de nuevo (una sola vez).
const pagina = document.querySelector("meta[name=version]")?.content;
const primeraVez = () => { try { const k = `demo-${VERSION}`, ya = sessionStorage.getItem(k); sessionStorage.setItem(k, "1"); return !ya; } catch { return false; } };
if (pagina !== VERSION && primeraVez()) {
  try { await fetch(location.href, { cache: "reload" }); } catch { /* sin red queda lo que hay */ }
  location.reload();
  await new Promise(() => {});
}
const OCUPADAS = new Set(["descargando", "leyendo", "generando", "sintetizando"]);
const PESO = "La primera vez baja unos 60\u00a0MB por modelo.";
const calmo = matchMedia("(prefers-reduced-motion: reduce)");
const lienzo = $("disco");

let sesion = null, escena = null, piano = { bajar() {}, soltar() {}, callar() {} };
let comienzoActual = "", modeloUsado = null, inicioPedido = 0, ultimoPedido = "", porDibujar = false, avisado = "", porAvisar = 0;
const descargados = new Set();

// Si el disco falla, el resto de la página sigue andando.
const enEscena = (metodo, ...datos) => { try { return escena?.[metodo](...datos); } catch (e) { console.error("escena:", e); return null; } };
const elegido = (nombre) => document.querySelector(`input[name=${nombre}]:checked`)?.value;
const marcar = (valor) => { for (const r of document.querySelectorAll("input[name=comienzo]")) r.checked = r.value === valor; alElegir(); };
const modelo = () => elegido("modelo") ?? "L4";
const reloj = (s) => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, "0")}`;
const cuantas = (n) => (n === 1 ? "1 nota" : `${n} notas`);

// ---------- estado: una sola línea a la vista y un aviso aparte, que no se repite con cada nota ----------
function decir(texto, { mal = false, aviso = texto } = {}) {
  $("estado").textContent = texto;
  $("estado").classList.toggle("mal", mal);
  if (aviso !== null && (mal || aviso !== avisado)) avisar(aviso);
}
function avisar(texto) { // se vacía antes, así un mensaje repetido también se lee
  avisado = texto; $("aviso").textContent = "";
  clearTimeout(porAvisar); porAvisar = setTimeout(() => { $("aviso").textContent = texto; }, 60);
}
const textoInicio = () => (descargados.has(modelo()) ? "" : PESO);

function cara(nombre) {
  const nueva = $(`cara-${nombre}`), vieja = document.querySelector(".cara.activa");
  if (nueva === vieja) return;
  const teniaFoco = vieja.contains(document.activeElement);
  vieja.classList.remove("activa"); nueva.classList.add("activa");
  if (teniaFoco) nueva.querySelector(".principal").focus({ preventScroll: true });
}

function describirDisco() {
  lienzo.setAttribute("aria-label", `Un disco donde cada nota es un arco: el ángulo es el tiempo y el radio, la altura. Tiene ${cuantas(sesion.antes.length)} del comienzo y ${cuantas(sesion.despues.length)} del modelo.`);
}

// En pantallas chicas el disco puede haber quedado arriba, fuera de la vista.
function mostrarDisco() {
  if (matchMedia("(max-width: 899px)").matches) $("escena").scrollIntoView({ block: "start", behavior: calmo.matches ? "auto" : "smooth" });
}

function alCambiarFase({ detail: { fase, texto, avance } }) {
  const ocupado = OCUPADAS.has(fase);
  if (fase === "generando" || (fase === "leyendo" && avance !== null)) descargados.add(modeloUsado);
  $("escena").classList.toggle("salta", fase === "listo");
  $("otra-inicio").hidden = !(fase === "error" && /otra versión/.test(texto));
  enEscena("fase", fase, avance);
  if (porDibujar) { porDibujar = false; enEscena("poner", { antes: sesion.antes, despues: [] }); describirDisco(); }

  if (ocupado) {
    $("parar").setAttribute("aria-disabled", fase === "sintetizando"); // con disabled se perdería el foco
    cara("curso"); // antes de apagar los controles, así el foco pasa a "Parar"
    if (avance === null) $("avance").removeAttribute("value"); else $("avance").value = avance;
    const quieto = texto === "Deteniendo" || avance === null;
    decir(texto, { aviso: quieto ? texto : fase === "descargando" ? `Descargando el modelo: ${Math.floor(avance * 4) * 25} %` : fase === "generando" ? "Generando" : texto });
  } else if (fase === "listo") {
    ponerDuracion(); pintarTiempo(); rotularOtra(); cara("listo"); describirDisco();
    decir(texto);
  } else {
    cara("inicio");
    decir(texto || textoInicio(), { mal: fase === "error", aviso: texto });
  }
  document.body.classList.toggle("ocupado", ocupado);
  for (const id of ["pistas", "modelos", "perillas"]) $(id).disabled = ocupado;
}

// ---------- pedir ----------
function pedir({ otra = false } = {}) {
  if (OCUPADAS.has(sesion.fase)) return;
  if (elegido("comienzo") === "midi" && comienzoActual !== "midi") return $("archivo").click(); // falta el archivo
  const semilla = $("semilla"), valor = Math.min(999999, Math.max(0, Math.floor(+semilla.value) || 0));
  const pedido = (s) => JSON.stringify([modelo(), $("notas").value, $("temperatura").value, $("top-p").value, s]);
  // la semilla avanza sola únicamente si no se cambió nada: así L4 y G8 se comparan con la misma
  semilla.value = otra && pedido(valor) === ultimoPedido ? (valor + 1) % 1000000 : valor;
  ultimoPedido = pedido(+semilla.value); modeloUsado = modelo(); porDibujar = true; inicioPedido = performance.now();
  try {
    sesion.generar({ modelo: modeloUsado, notas: +$("notas").value, temperatura: +$("temperatura").value, topP: +$("top-p").value, semilla: +semilla.value });
    mostrarDisco();
  } catch (e) { porDibujar = false; decir(e.message, { mal: true }); }
}
const rotularOtra = () => { $("otra").textContent = modelo() === modeloUsado ? "Otra versión" : `Otra con ${modelo()}`; };

function alElegirModelo() {
  enEscena("modelo", modelo());
  if (sesion.fase !== "listo") return decir(textoInicio());
  rotularOtra(); decir(descargados.has(modelo()) ? "" : `${modelo()} también baja unos 60\u00a0MB la primera vez.`);
}

// ---------- comienzos ----------
function alElegir() { $("elegir-midi").hidden = elegido("comienzo") !== "midi"; }

function elegirComienzo(valor) {
  alElegir();
  if (valor === "tocar") return abrirTeclado();
  cerrarTeclado();
  if (valor === "midi" || valor === comienzoActual) return; // el MIDI vale recién cuando se lee
  try { sesion.elegirComienzo(valor); comienzoActual = valor; } catch (e) { marcar(comienzoActual); decir(e.message, { mal: true }); }
}

async function cargarArchivo(archivo) {
  if (!archivo) return;
  try {
    const antes = sesion.antes;
    await sesion.cargarMidi(archivo);
    if (sesion.antes === antes || elegido("comienzo") !== "midi") return; // mientras leía se eligió otro
    comienzoActual = "midi"; $("nombre-midi").textContent = archivo.name; $("elegir-midi").textContent = "Cambiar";
  } catch (e) {
    if (elegido("comienzo") === "midi") marcar(comienzoActual);
    decir(e.message, { mal: true });
  }
}

// ---------- escuchar ----------
let cuadro = 0;
function ponerDuracion() {
  let fin = sesion.audio.duration;
  if (!Number.isFinite(fin)) fin = [...sesion.antes, ...sesion.despues].reduce((m, n) => Math.max(m, n.t + n.d), 100) / 100;
  $("posicion").max = fin.toFixed(1);
}
function pintarTiempo() {
  const t = sesion.audio.currentTime, r = $("posicion"), fin = +r.max;
  r.value = t; r.style.setProperty("--a", `${(100 * Math.min(1, t / fin)).toFixed(2)}%`);
  const texto = reloj(t);
  $("reloj").textContent = texto; r.setAttribute("aria-valuetext", `${texto} de ${reloj(fin)}`);
  enEscena("tiempo", t);
}
function seguir() { cuadro = 0; if (sesion.fase !== "listo" || grabando) return; pintarTiempo(); if (!sesion.audio.paused) cuadro = requestAnimationFrame(seguir); }
function alternar() { if (!sesion.urls) return; if (sesion.audio.paused) sesion.audio.play().catch(() => {}); else sesion.audio.pause(); }
function saltar(s) { if (!sesion.urls) return; sesion.audio.currentTime = Math.min(Math.max(0, s), +$("posicion").max); pintarTiempo(); }

function alSonar() {
  const suena = !sesion.audio.paused;
  $("suena").classList.toggle("suena", suena); $("suena-texto").textContent = suena ? "Pausar" : "Escuchar";
  if (sesion.fase !== "listo" || grabando) return; // la pausa de un resultado viejo puede llegar tarde
  enEscena("fase", suena ? "sonando" : "listo", null);
  if (suena && !cuadro) cuadro = requestAnimationFrame(seguir);
}

// El disco se toca como un disco: un clic salta a ese punto y arrastrar lo hace girar con el dedo.
function escucharDisco() {
  let toque = null;
  const donde = (e) => { const r = lienzo.getBoundingClientRect(); return [e.clientX - r.left, e.clientY - r.top]; };
  const segundo = (p) => { const s = enEscena("segundoEn", ...p); return Number.isFinite(s) ? s : null; };
  lienzo.addEventListener("pointerdown", (e) => {
    if (e.button !== 0 || !e.isPrimary || sesion.fase !== "listo" || grabando) return;
    const p = donde(e); if (segundo(p) === null) return;
    lienzo.setPointerCapture(e.pointerId);
    toque = { id: e.pointerId, desde: p, previo: p, arrastra: false };
  });
  lienzo.addEventListener("pointermove", (e) => {
    if (toque?.id !== e.pointerId || sesion.fase !== "listo") return;
    const p = donde(e);
    if (!toque.arrastra && Math.hypot(p[0] - toque.desde[0], p[1] - toque.desde[1]) < 6) return;
    toque.arrastra = true;
    const a = segundo(toque.previo), b = segundo(p), fin = +$("posicion").max; toque.previo = p;
    if (a === null || b === null) return;
    let d = a - b; if (Math.abs(d) > fin / 2) d -= Math.sign(d) * fin; // pasó por la unión entre el final y el principio
    saltar(sesion.audio.currentTime + (calmo.matches ? -d : d)); // con movimiento reducido el disco queda quieto y se mueve la marca
  });
  lienzo.addEventListener("pointerup", (e) => {
    if (toque?.id !== e.pointerId) return;
    const s = toque.arrastra ? null : segundo(donde(e)); toque = null;
    if (s !== null && sesion.fase === "listo") saltar(s);
  });
  lienzo.addEventListener("pointercancel", () => { toque = null; });
}

// ---------- tocar un comienzo ----------
// Z a M es la octava de abajo y Q a I la de arriba, por la posición física de cada tecla.
const LETRAS = [["KeyZ", "Z"], ["KeyS", "S"], ["KeyX", "X"], ["KeyD", "D"], ["KeyC", "C"], ["KeyV", "V"], ["KeyG", "G"], ["KeyB", "B"], ["KeyH", "H"], ["KeyN", "N"], ["KeyJ", "J"], ["KeyM", "M"],
  ["KeyQ", "Q"], ["Digit2", "2"], ["KeyW", "W"], ["Digit3", "3"], ["KeyE", "E"], ["KeyR", "R"], ["Digit5", "5"], ["KeyT", "T"], ["Digit6", "6"], ["KeyY", "Y"], ["Digit7", "7"], ["KeyU", "U"], ["KeyI", "I"]];
const DO_GRAVE = 48, POR_CODIGO = new Map(LETRAS.map(([codigo], i) => [codigo, DO_GRAVE + i]));
const NOMBRES = ["do", "do sostenido", "re", "re sostenido", "mi", "fa", "fa sostenido", "sol", "sol sostenido", "la", "la sostenido", "si"];
const esNegra = (p) => [1, 3, 6, 8, 10].includes(p % 12);
const TOCA = "Tocá algo. Graba desde la primera nota.";
const punteros = new Map(), abiertas = new Map(); // puntero → altura; altura → {t0, v, fuentes}
let octava = 60, grabando = false, grabadas = [], t0 = null, refresco = 0;

function armarTeclas() {
  const chico = matchMedia("(max-width: 659px)").matches, [de, a] = chico ? [octava, octava + 12] : [48, 72]; // en celular, ocho blancas de 44 px
  const alturas = Array.from({ length: a - de + 1 }, (_, i) => de + i), blancas = alturas.filter((p) => !esNegra(p)).length;
  let i = 0;
  $("teclas").replaceChildren(...alturas.map((p) => {
    const b = document.createElement("button"), letra = document.createElement("span"), negra = esNegra(p);
    b.type = "button"; b.tabIndex = -1; b.dataset.p = p; b.className = `tecla ${negra ? "negra" : "blanca"}`;
    b.setAttribute("aria-label", `${NOMBRES[p % 12]} ${Math.floor(p / 12) - 1}`);
    letra.className = "letra-pc"; letra.textContent = LETRAS[p - DO_GRAVE]?.[1] ?? ""; letra.setAttribute("aria-hidden", "true"); b.append(letra);
    if (chico && p % 12 === 0) { const marca = document.createElement("span"); marca.className = "marca"; marca.textContent = `do ${p / 12 - 1}`; marca.setAttribute("aria-hidden", "true"); b.append(marca); }
    if (negra) { b.style.left = `${(100 * i) / blancas}%`; b.style.width = `${(chico ? 72 : 60) / blancas}%`; } else i++;
    return b;
  }));
  $("octava-baja").setAttribute("aria-disabled", octava <= 36); $("octava-alta").setAttribute("aria-disabled", octava >= 72);
}
function cambiarOctava(cuanto) {
  const nueva = octava + cuanto; if (nueva < 36 || nueva > 72) return;
  soltarTodo(); octava = nueva; armarTeclas();
}
const teclaDe = (p) => document.querySelector(`.tecla[data-p="${p}"]`);

function bajar(p, v, fuente, t) {
  if (!grabando) return;
  const ya = abiertas.get(p);
  if (ya) return void ya.fuentes.add(fuente);
  t0 ??= t;
  abiertas.set(p, { t0: Math.max(t, t0), v, fuentes: new Set([fuente]) });
  teclaDe(p)?.classList.add("baja");
  piano.bajar(p, v); mostrarGrabado(); enEscena("pulso", p, v);
  refresco ||= setInterval(mostrarGrabado, 100);
}
function soltar(p, fuente, t) {
  const n = abiertas.get(p);
  if (!n || !n.fuentes.delete(fuente) || n.fuentes.size) return;
  abiertas.delete(p);
  grabadas.push({ t: n.t0 - t0, d: Math.max(10, t - n.t0), p, v: n.v });
  teclaDe(p)?.classList.remove("baja"); piano.soltar(p);
  if (!abiertas.size) { clearInterval(refresco); refresco = 0; }
  mostrarGrabado();
}
function soltarTodo(t = performance.now()) {
  punteros.clear();
  for (const [p, n] of [...abiertas]) for (const f of [...n.fuentes]) soltar(p, f, t);
}
function mostrarGrabado() {
  const ahora = performance.now();
  const todas = [...grabadas, ...[...abiertas].map(([p, n]) => ({ t: n.t0 - t0, d: Math.max(10, ahora - n.t0), p, v: n.v }))].sort((a, b) => a.t - b.t || a.p - b.p);
  enEscena("poner", { antes: todas.map((n) => ({ t: Math.round(n.t / 10), d: Math.max(1, Math.round(n.d / 10)), p: n.p, v: n.v })), despues: [] });
  const fin = todas.reduce((m, n) => Math.max(m, n.t + n.d), 0);
  $("toca-estado").classList.toggle("graba", todas.length > 0);
  $("toca-estado").textContent = todas.length ? `Grabando: ${cuantas(todas.length)}, ${reloj(fin / 1000)}` : TOCA;
}
function borrar() { soltarTodo(); piano.callar(); grabadas = []; t0 = null; mostrarGrabado(); }

const TAPADOS = ["modelos", "opciones", "mando"];
function abrirTeclado() {
  if (grabando || OCUPADAS.has(sesion.fase)) return;
  sesion.audio.pause();
  grabando = true; octava = 60; armarTeclas(); $("toca").hidden = false;
  for (const id of TAPADOS) $(id).inert = true;
  $("escena").classList.remove("salta");
  enEscena("fase", "quieto", null); borrar(); mostrarDisco();
}
function cerrarTeclado() { // no toca la sesión: el que cierra decide qué comienzo queda
  if (!grabando) return;
  soltarTodo(); piano.callar(); grabando = false; $("toca").hidden = true;
  for (const id of TAPADOS) $(id).inert = false;
  $("escena").classList.toggle("salta", sesion.fase === "listo");
  enEscena("fase", sesion.fase, null);
  enEscena("poner", { antes: sesion.antes, despues: sesion.despues });
  if (sesion.fase === "listo") pintarTiempo();
}
function salirDelTeclado() {
  cerrarTeclado(); marcar(comienzoActual);
  document.querySelector("input[name=comienzo]:checked")?.focus({ preventScroll: true });
}
function usarLoTocado() {
  soltarTodo();
  try { sesion.usarNotas(grabadas); } catch (e) { $("toca-estado").textContent = e.message; avisar(e.message); return; }
  comienzoActual = "tocar"; cerrarTeclado();
  $("ir").focus({ preventScroll: true });
}

function escucharTeclas() {
  const caja = $("teclas");
  const bajo = (e) => { const b = document.elementFromPoint(e.clientX, e.clientY)?.closest(".tecla"); return b && caja.contains(b) ? b : null; };
  const fuerza = (e, b) => { // un lápiz da presión de verdad; el resto toca más fuerte cuanto más cerca del borde de la tecla
    if (e.pointerType === "pen" && e.pressure > 0 && e.pressure !== 0.5) return Math.round(25 + 100 * e.pressure);
    const r = b.getBoundingClientRect(); return Math.round(45 + 70 * Math.min(1, Math.max(0, (e.clientY - r.top) / r.height)));
  };
  const mover = (e, b) => { // deslizar el dedo pasa de una tecla a la otra
    const antes = punteros.get(e.pointerId) ?? null, p = b ? +b.dataset.p : null;
    punteros.set(e.pointerId, p);
    if (antes === p) return;
    if (antes !== null) soltar(antes, e.pointerId, e.timeStamp);
    if (p !== null) bajar(p, fuerza(e, b), e.pointerId, e.timeStamp);
  };
  caja.addEventListener("pointerdown", (e) => {
    if (e.button !== 0) return;
    e.preventDefault();
    try { caja.setPointerCapture(e.pointerId); } catch { /* el puntero ya se fue */ }
    mover(e, bajo(e));
  });
  caja.addEventListener("pointermove", (e) => { if (punteros.has(e.pointerId)) mover(e, bajo(e)); });
  for (const tipo of ["pointerup", "pointercancel", "lostpointercapture"]) caja.addEventListener(tipo, (e) => { if (punteros.has(e.pointerId)) { mover(e, null); punteros.delete(e.pointerId); } });
  caja.addEventListener("contextmenu", (e) => e.preventDefault());
  caja.addEventListener("click", (e) => { // con lector de pantalla llega un clic sin puntero
    const p = +(e.target.closest(".tecla")?.dataset.p ?? 0);
    if (e.detail !== 0 || !p) return;
    bajar(p, 80, "clic", e.timeStamp); setTimeout(() => soltar(p, "clic", performance.now()), 350);
  });
}

const escribiendo = (el) => !!el?.closest?.("textarea, select, [contenteditable], input:not([type=radio], [type=range], [type=checkbox], [type=file])");
function alBajarTecla(e) {
  if (grabando) {
    if (e.key === "Meta") return soltarTodo(); // en macOS, con Cmd apretada no llega el keyup de las otras teclas
    if (e.key === "Escape") { e.preventDefault(); return salirDelTeclado(); }
    const p = POR_CODIGO.get(e.code);
    if (p === undefined || e.ctrlKey || e.metaKey || e.altKey || escribiendo(e.target)) return;
    e.preventDefault();
    if (!e.repeat) bajar(p, 80, e.code, e.timeStamp);
  } else if (e.code === "Space" && sesion.urls && !e.ctrlKey && !e.metaKey && !e.altKey && !e.target.closest?.("a, button, input, select, textarea, summary, [contenteditable]")) {
    e.preventDefault(); if (!e.repeat) alternar();
  }
}

// ---------- arranque ----------
function conectarControles() {
  const { audio } = sesion;
  sesion.addEventListener("fase", alCambiarFase);
  sesion.addEventListener("comienzo", ({ detail }) => { enEscena("poner", { antes: detail.antes, despues: [] }); describirDisco(); });
  sesion.addEventListener("nota", ({ detail }) => enEscena("agregar", detail.nota));
  sesion.addEventListener("listo", ({ detail }) => {
    $("bajar-mid").href = sesion.urls.mid; $("bajar-wav").href = sesion.urls.wav;
    const clave = (clase, texto) => { const e = document.createElement("span"); e.className = `clave ${clase}`; e.textContent = texto; return e; };
    const ritmo = detail.porSegundo > 0 ? `, ${Math.round(detail.porSegundo)} fichas/s` : "";
    $("estado").replaceChildren(clave("gris", "comienzo"), clave("coral", `modelo: ${cuantas(detail.cuantas)}${ritmo}`));
    if (!document.hidden) audio.play().catch(() => {}); // si el navegador lo frena, queda el botón
  });
  for (const tipo of ["play", "pause", "ended"]) audio.addEventListener(tipo, alSonar);
  audio.addEventListener("loadedmetadata", () => { ponerDuracion(); pintarTiempo(); });
  audio.addEventListener("error", () => { if (sesion.urls) decir("No se pudo reproducir el audio. Probá descargarlo.", { mal: true }); });

  $("ir").addEventListener("click", () => pedir());
  for (const id of ["otra", "otra-inicio"]) $(id).addEventListener("click", () => pedir({ otra: true }));
  $("parar").addEventListener("click", () => { if (performance.now() - inicioPedido > 500) sesion.parar(); }); // un doble clic en "Que siga" no lo frena
  $("suena").addEventListener("click", alternar);
  $("posicion").addEventListener("input", (e) => saltar(+e.target.value));
  $("posicion").addEventListener("keydown", (e) => {
    const paso = { ArrowRight: 1, ArrowUp: 1, ArrowLeft: -1, ArrowDown: -1, PageUp: 5, PageDown: -5 }[e.key];
    if (!paso || e.ctrlKey || e.metaKey || e.altKey) return;
    e.preventDefault(); saltar(sesion.audio.currentTime + paso);
  });
  escucharDisco();

  $("pistas").addEventListener("change", (e) => { if (e.target.name === "comienzo") elegirComienzo(e.target.value); });
  let ultimoClic = -1000;
  $("pistas").addEventListener("click", (e) => { // con mouse o dedo abre directo, también si ya estaba elegido
    const valor = e.target.closest("label")?.control?.value;
    if (e.detail === 0 || (valor !== "midi" && valor !== "tocar") || e.timeStamp - ultimoClic < 100) return; // el label repite el clic en su radio
    ultimoClic = e.timeStamp;
    if (valor === "midi") $("archivo").click(); else setTimeout(() => { if (elegido("comienzo") === "tocar") abrirTeclado(); });
  });
  $("elegir-midi").addEventListener("click", () => $("archivo").click());
  $("archivo").addEventListener("change", (e) => { const f = e.target.files[0]; cargarArchivo(f); e.target.value = ""; });
  $("archivo").addEventListener("cancel", () => { if (elegido("comienzo") === "midi") marcar(comienzoActual); });
  $("modelos").addEventListener("change", alElegirModelo);
  for (const id of ["notas", "temperatura", "top-p"]) {
    const r = $(id), pintar = () => { $(`${id}-v`).textContent = r.value.replace(".", ","); r.style.setProperty("--a", `${(100 * (r.value - r.min)) / (r.max - r.min)}%`); };
    r.addEventListener("input", pintar); pintar();
  }

  escucharTeclas();
  $("toca-listo").addEventListener("click", usarLoTocado);
  $("toca-borrar").addEventListener("click", borrar);
  $("octava-baja").addEventListener("click", () => cambiarOctava(-12));
  $("octava-alta").addEventListener("click", () => cambiarOctava(12));
  $("toca-salir").addEventListener("click", salirDelTeclado);
  document.addEventListener("keydown", alBajarTecla);
  document.addEventListener("keyup", (e) => { const p = POR_CODIGO.get(e.code); if (p !== undefined) soltar(p, e.code, e.timeStamp); });
  addEventListener("blur", () => soltarTodo());
  document.addEventListener("visibilitychange", () => { if (document.hidden) soltarTodo(); });
}

async function arrancarEscena() {
  try {
    const { crearEscena } = await import("./escena.js?v=62c24fe3");
    escena = crearEscena(lienzo, { reducido: () => calmo.matches });
    const entrada = escena.entrada(); // enseguida, para que el disco no parpadee
    enEscena("modelo", modelo());
    if (sesion) enEscena("poner", { antes: sesion.antes, despues: sesion.despues });
    new ResizeObserver(() => enEscena("medir")).observe(lienzo);
    await Promise.race([entrada, new Promise((r) => setTimeout(r, 1600))]);
  } catch (e) {
    console.error("escena:", e); escena = null;
    const fijo = document.createElement("div"); fijo.className = "disco-fijo"; lienzo.after(fijo);
  }
  $("tapa").classList.add("con-disco"); // recién ahora se aclaran las letras que quedan sobre el disco
}

async function arrancarSesion() {
  import("./teclado-audio.js?v=62c24fe3").then((m) => { piano = m.crearPiano(); }).catch((e) => console.error("piano:", e));
  try {
    sesion = await (await import("./sesion.js?v=62c24fe3")).crearSesion();
    comienzoActual = sesion.comienzos[0]; marcar(comienzoActual); conectarControles();
    enEscena("poner", { antes: sesion.antes, despues: [] }); describirDisco();
    for (const id of ["pistas", "modelos", "perillas", "ir"]) $(id).disabled = false;
  } catch (e) {
    console.error("sesión:", e);
    decir(e.message?.startsWith("No se pudo cargar la demo") ? e.message : "No se pudo cargar la demo. Recargá la página o probá con una versión reciente de Chrome, Firefox o Safari.", { mal: true });
  }
}
arrancarEscena();
arrancarSesion();
