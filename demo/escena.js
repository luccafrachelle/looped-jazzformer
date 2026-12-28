// El disco. Una vuelta es la pieza: el ángulo es el tiempo, el radio es la altura (grave adentro, agudo afuera).
// Gira en el sentido del reloj, así que lo que falta llega a la púa (fija a las 12) desde la izquierda.
// Nota: {t, d, p, v} con t y d en pasos de 10 ms.

const TAU = Math.PI * 2, ARRIBA = -Math.PI / 2, HUECO = 0.2;     // HUECO: radianes entre el final y el principio
const COLA = 250;                                                // el sonido corta las notas a 2,5 s del final (musica.js)
const TINTA = "#121110", BRAZO = "#d63222", BLANCO = "#fbf7f0", COBALTO = "#1e46b8", OCRE = "#e09f00"; // la paleta de estilo/base.css
const COL_NOTA = ["#a89c8a", "#f0624d"], FUERZA = [0.6, 0.78, 0.9, 1];
const L4 = ["#d63222", "#e09f00", "#2f7a57", "#c73668"].map(rgb);
const G8 = ["#3b3732", "#4f4a42", "#5d574d", "#6b6459", "#746c60", "#645e53", "#544f46", "#443f39"].map(rgb);
const TX_L4 = [BLANCO, TINTA, BLANCO, BLANCO], FASES = ["quieto", "descargando", "leyendo", "generando", "sintetizando", "listo", "sonando", "error"];
const PASO = 0.17;                                               // segundos por capa en la etiqueta: cámara lenta
// Proporciones: el lado del lienzo y, para lo que está adentro, el radio del disco o de la etiqueta.
const CY = 0.53, RD = 0.45, R_ETI = 0.42, R_DENTRO = 0.475, R_FUERA = 0.925, R_AVANCE = 0.965;

function rgb(h) { return [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16)); }
const css = (c, a = 1) => `rgba(${Math.round(c[0])},${Math.round(c[1])},${Math.round(c[2])},${a})`;
const mezcla = (a, b, f) => a.map((x, i) => x + (b[i] - x) * f);
const lim = (x, a = 0, b = 1) => Math.min(b, Math.max(a, x));
const modulo = (x, n) => ((x % n) + n) % n;
const corto = (a) => modulo(a + Math.PI, TAU) - Math.PI;         // el mismo ángulo por el camino más corto
const sale = (x) => 1 - (1 - lim(x)) ** 3;
const rebota = (x) => { x = lim(x) - 1; return 1 + 2.3 * x * x * x + 1.3 * x * x; };
const finDe = (n) => n.t + Math.min(n.d, COLA);
const clave = (n) => n.t * 128 + n.p;

// Pulso de la mano: cuánto se corre un trazo en cada ángulo. Se repite a cada vuelta, así que el círculo cierra.
const pulso = (a, s = 0) => 0.5 * Math.sin(3 * a + s) + 0.3 * Math.sin(7 * a + 2.1 * s + 1) + 0.2 * Math.sin(17 * a + 3.7 * s);

// Resorte con amortiguación crítica, exacto para cualquier dt.
const resorte = (x) => ({
  x, v: 0, meta: x,
  andar(dt, w) {
    const e = this.x - this.meta, b = this.v + w * e, k = Math.exp(-w * dt);
    this.x = this.meta + (e + b * dt) * k; this.v = (b - w * (e + b * dt)) * k;
  },
  fijar() { this.x = this.meta; this.v = 0; },
  quieto(eps) { return Math.abs(this.x - this.meta) < eps && Math.abs(this.v) < eps * 4; },
});

export function crearEscena(canvas, { reducido = false } = {}) {
  const ctx = canvas.getContext("2d");
  const calmo = () => !!(typeof reducido === "function" ? reducido() : reducido);
  const doc = globalThis.document;
  let ancho = 0, alto = 0, S = 0, dpr = 1, X0 = 0, Y0 = 0, base = null;
  let fase = "quieto", avance = null, muerto = false, helado = false;
  let notas = [], generadas = 0, finNotas = 0, ultima = 0, finAntes = 0, grupos = [];
  let cuadro = 0, antesMs = 0, reloj = 0;                        // reloj: segundos de animación, no avanza dormido
  // Posición: giro = ahora * escala + desfase. Todo salto se guarda en el desfase, que se apaga con suavidad.
  const largo = resorte(3000), ahora = resorte(0), desfase = resorte(0), grave = resorte(40), agudo = resorte(88);
  const brazo = resorte(1), tenue = resorte(1), punta = resorte(1);
  let sonido = 0, sonidoMs = 0, oido = 0, oidoPrevio = 0, deriva = 14, paseo = 0, lectura = 0;
  let mod = 0, modDe = 0, modA = 0, modT = 1, nombre = "L4", pasada = 0, corriendo = 0;
  let ondas = [], surcos = [], golpe = 0, vueltaLibre = 0, entrando = null, terminarEntrada = null;

  const escala = () => (TAU - HUECO) / Math.max(1, largo.x);
  const giro = () => ahora.x * escala() + desfase.x + paseo;
  const cerrada = () => ["sintetizando", "listo", "sonando"].includes(fase) || generadas > 0 && fase !== "generando" && fase !== "error";
  const radio = (p) => { const f = lim((p - grave.x) / Math.max(1, agudo.x - grave.x)); return S * RD * (R_DENTRO + (R_FUERA - R_DENTRO) * (0.03 + 0.94 * f)); };

  // ------------------------------------------------------------------ qué mostrar
  function estimar() {                                           // duración de la pieza, en pasos
    if (cerrada()) return Math.max(400, finNotas);
    const n = notas.length;
    if (!n) return 3000;
    const total = avance > 0.02 && generadas ? generadas / avance : 0, peso = lim(generadas / 12);
    const faltan = Math.max(0, total ? 130 + (total - 130) * peso - generadas : 130 - generadas);
    const ritmo = (ultima + 20 * 8) / (n + 8);                   // pasos por nota, con ocho notas supuestas para arrancar
    return Math.max(400, finNotas, ultima + faltan * ritmo + 100);
  }
  function apuntar() {
    const T = estimar();
    // sin animación, los ángulos se reacomodan sólo cuando hace falta
    if (!calmo() || cerrada() || !generadas || T > largo.meta || T < largo.meta * 0.6) largo.meta = calmo() && !cerrada() && generadas ? T * 1.1 : T;
    if (fase === "generando") ahora.meta = ultima;
    let a = 108, b = 21; for (const n of notas) { a = Math.min(a, n.p); b = Math.max(b, n.p); }
    if (!notas.length) { a = 40; b = 88; }
    const falta = Math.max(0, 30 - (b - a)) / 2; grave.meta = a - falta; agudo.meta = b + falta;
  }
  function saltar(t) { const g = giro(); ahora.meta = t; ahora.fijar(); desfase.x = corto(g - paseo - t * escala()); }
  function sumar(n, generada, nace) {
    const m = { t: +n.t || 0, d: Math.max(1, +n.d || 1), p: +n.p || 60, v: lim(+n.v || 64, 1, 127), g: generada ? 1 : 0, nace, luz: -9 };
    m.b = m.g * 4 + Math.min(3, Math.floor(m.v / 32)); notas.push(m); (grupos[m.b] ??= []).push(m);
    finNotas = Math.max(finNotas, finDe(m)); ultima = Math.max(ultima, m.t);
    if (m.g) generadas++; else finAntes = Math.max(finAntes, finDe(m));
    return m;
  }

  // ------------------------------------------------------------------ lienzos guardados
  function medir() {
    if (muerto) return;
    const r = canvas.getBoundingClientRect?.(), w = canvas.clientWidth || r?.width || 0, h = canvas.clientHeight || r?.height || w;
    const k = Math.min(2, globalThis.devicePixelRatio || 1);
    if (w !== ancho || h !== alto || k !== dpr) {
      ancho = w; alto = h; dpr = k; S = Math.min(w, h); X0 = (w - S) / 2; Y0 = (h - S) / 2; base = null;
      canvas.width = Math.round(w * k); canvas.height = Math.round(h * k);
      if (S > 0) dibujar();                                      // cambiar el tamaño borra el lienzo: que no parpadee
    }
    despertar();
  }
  function hacerBase() {                                         // disco, surcos y papel de la etiqueta
    const c = doc?.createElement ? doc.createElement("canvas") : new OffscreenCanvas(1, 1), L = S * RD, m = 2;
    c.width = c.height = Math.ceil((L + m) * 2 * dpr);
    const g = c.getContext("2d"); g.scale(dpr, dpr); g.translate(L + m, L + m);
    const trazo = (r, amp, s, a = 0, b = TAU) => { g.beginPath(); for (let i = 0, k = 180; i <= k; i++) { const t = a + (b - a) * i / k, q = r + amp * pulso(t, s); g.lineTo(q * Math.cos(t), q * Math.sin(t)); } };
    const circulo = (r, color, amp, s) => { g.fillStyle = color; trazo(r, amp, s); g.fill(); };
    circulo(L - S * 0.003, TINTA, S * 0.0022, 1);
    g.strokeStyle = COBALTO; g.globalAlpha = 0.7; g.lineWidth = Math.max(1, S * 0.0025); trazo(L - S * 0.002, S * 0.0045, 4); g.stroke(); g.globalAlpha = 1; // segunda pasada, apurada
    g.fillStyle = "rgba(255,255,255,0.035)";                     // reflejo plano, a dos lados
    for (const a of [-2.55, 0.59]) { g.beginPath(); g.moveTo(0, 0); g.arc(0, 0, L * R_FUERA, a, a + 0.42); g.closePath(); g.fill(); }
    const n = Math.max(8, Math.round(L * (R_FUERA - R_DENTRO) / 6));
    g.lineWidth = 1;
    for (let i = 0; i <= n; i++) {
      g.strokeStyle = `rgba(251,247,240,${i % 4 ? 0.07 : 0.15})`; // surcos de tiza, con la mano que se levanta
      g.setLineDash(i % 4 ? [L * 0.5, L * 0.03, L * 0.21, L * 0.05] : []); g.lineDashOffset = i * L * 0.37;
      trazo(L * (R_DENTRO + (R_FUERA - R_DENTRO) * i / n), S * 0.0011, i * 1.7); g.stroke();
    }
    g.setLineDash([]); g.lineCap = "round"; g.lineWidth = Math.max(1, S * 0.0022);
    for (const [r, a, b, c] of [[0.955, 0.3, 1.5, OCRE], [0.95, 3.5, 4.1, COBALTO], [0.452, 2.2, 3.7, OCRE]]) { g.strokeStyle = c; g.globalAlpha = 0.6; trazo(L * r, S * 0.002, r * 9, a, b); g.stroke(); }
    g.globalAlpha = 1; circulo(L * R_ETI, BLANCO, S * 0.0018, 2);
    base = { c, lado: (L + m) * 2 };
  }

  // ------------------------------------------------------------------ dibujo
  function arco(r, a, b) { ctx.moveTo(r * Math.cos(a), r * Math.sin(a)); ctx.arc(0, 0, r, a, b); }

  function dibujarNotas(cubre) {
    const k = escala(), g = ARRIBA + giro(), paso = S * RD * (R_FUERA - R_DENTRO) * 0.94 / Math.max(1, agudo.x - grave.x);
    const w = lim(paso * 1.15, Math.max(2, S * 0.0058), Math.max(3.4, S * 0.0125)), tope = largo.x * cubre;
    const leyendo = fase === "leyendo", tramo = (n, f = 1) => {  // [radio, desde, hasta], o null si todavía no se ve
      const fin = Math.min(finDe(n), tope, (TAU - 0.06) / k); if (fin <= n.t) return null;
      const r = radio(n.p), aire = Math.min(w * 0.9 / r, (fin - n.t) * k * 0.6);
      return [r, g - n.t * k - ((fin - n.t) * k - aire) * f - aire / 2, g - n.t * k - aire / 2];
    };
    ctx.lineCap = "round";
    for (let b = 0; b < 8; b++) for (let leida = leyendo ? 0 : 1; leida < 2; leida++) {
      if (!grupos[b]) continue;
      ctx.beginPath();
      for (const n of grupos[b]) {
        if (leyendo && (n.t <= ahora.x + 1 ? 1 : 0) !== leida) continue;
        const q = tramo(n, n.nace == null ? 1 : sale((reloj - n.nace) / 0.28)); if (q) arco(...q);
      }
      ctx.strokeStyle = COL_NOTA[b >> 2]; ctx.globalAlpha = FUERZA[b % 4] * tenue.x * (leida ? 1 : 0.5);
      ctx.lineWidth = w * (0.82 + 0.09 * (b % 4)); ctx.stroke();
    }
    // encendidas: la que se acaba de grabar, la que se está leyendo y la que suena
    for (const n of notas) {
      const luz = Math.min(1, 1 - (reloj - n.luz) / 0.32); if (luz <= 0) continue;
      const q = tramo(n, n.nace == null ? 1 : sale((reloj - n.nace) / 0.28)); if (!q) continue;
      ctx.beginPath(); arco(...q);
      ctx.strokeStyle = COL_NOTA[n.g]; ctx.globalAlpha = 0.38 * luz; ctx.lineWidth = w * 1.5 + S * 0.012; ctx.stroke();
      ctx.strokeStyle = BLANCO; ctx.globalAlpha = luz; ctx.lineWidth = w * 1.25; ctx.stroke();
    }
    ctx.globalAlpha = 1;
  }

  function dibujarAvance() {                                     // el surco del borde se llena con lo que va llegando
    if (fase !== "descargando" && fase !== "sintetizando") return;
    const r = S * RD * R_AVANCE, w = Math.max(3, S * 0.009);
    ctx.lineCap = "round"; ctx.lineWidth = w; ctx.strokeStyle = "rgba(255,255,255,0.16)"; ctx.beginPath(); arco(r, 0, TAU); ctx.stroke();
    const a = avance == null ? ARRIBA + vueltaLibre * 2.4 : ARRIBA, l = avance == null ? (calmo() ? 0 : 0.9) : TAU * lim(lectura);
    if (l > 0.001) { ctx.strokeStyle = fase === "descargando" ? COL_NOTA[1] : BLANCO; ctx.beginPath(); arco(r, a, a + l); ctx.stroke(); }
  }

  function letra(s, x, y, tam, peso, color, max, tipo = "\"Space Grotesk\", sans-serif") {
    ctx.font = `${peso} ${tam}px ${tipo}`; ctx.fillStyle = color;
    if (max) { const m = ctx.measureText(s).width; if (m > max) ctx.font = `${peso} ${tam * max / m}px ${tipo}`; }
    ctx.fillText(s, x, y);
  }

  function dibujarEtiqueta(arma) {
    const E = S * RD * R_ETI, g = ARRIBA + giro(), f = lim(mod), L = modA === 0;
    // recorrido: L4 entra por 2 capas, da 4 vueltas por las mismas 4 y sale por 2; G8 pasa una vez por sus 8
    const entra = L ? 2 : 0, medio = L ? 16 : 8, total = L ? 20 : 8, s = pasada / PASO, u = lim(s - entra, 0, medio);
    const anda = corriendo > 0.01, enBloque = anda && s >= entra && s < entra + medio, activo = enBloque ? Math.floor(u) % (L ? 4 : 8) : -1;
    ctx.textAlign = "center"; ctx.textBaseline = "middle";
    const sector = (i, n, medioAng, abre, color) => {
      const crece = rebota(arma * 1.6 - i / n * 0.6), sube = i === activo ? 0.045 : 0, r0 = E * (0.61 - sube * 0.4), r1 = E * (0.61 + 0.25 * crece + sube);
      if (r1 <= r0) return;
      ctx.fillStyle = color; ctx.globalAlpha = lim(arma * 3) * (corriendo && i !== activo ? 1 - 0.45 * corriendo : 1);
      const lado = (r, a, b, s) => { for (let j = 0; j <= 14; j++) { const t = a + (b - a) * j / 14, q = r + E * 0.013 * pulso(t - g, s); ctx.lineTo(q * Math.cos(t), q * Math.sin(t)); } };
      ctx.beginPath(); lado(r1, medioAng - abre, medioAng + abre, i); lado(r0, medioAng + abre, medioAng - abre, i + 5); ctx.closePath(); ctx.fill();
      ctx.strokeStyle = TINTA; ctx.lineWidth = Math.max(1, E * 0.013); ctx.lineJoin = "round"; ctx.stroke(); // contorno de tinta
    };
    const junta = 0.045;                                         // media separación entre bloques
    if (mod < 0.004 && modT >= 1) for (let i = 0; i < 4; i++) sector(i, 4, g + (i + 0.5) * TAU / 4, TAU / 8 - junta, css(L4[i]));
    else for (let i = 0; i < 8; i++) {                           // cada bloque de L4 se parte en dos de G8
      const lado = i % 2 ? 1 : -1, dentro = junta * Math.max(0, mod);
      sector(L ? i >> 1 : i, L ? 4 : 8, g + (i + 0.5) * TAU / 8 + lado * (dentro - junta) / 2, TAU / 16 - (junta + dentro) / 2, css(mezcla(L4[i >> 1], G8[i], f)));
    }
    const rl = E * 0.738, visto = lim(arma * 2 - 1);
    if (f < 0.5) for (let i = 0; i < 4; i++) { const a = g + (i + 0.5) * TAU / 4; ctx.globalAlpha = visto * (1 - 2 * f); letra("ABCD"[i], rl * Math.cos(a), rl * Math.sin(a), Math.max(10, E * 0.185), 700, TX_L4[i]); }
    else for (let i = 0; i < 8; i++) { const a = g + (i + 0.5) * TAU / 8; ctx.globalAlpha = visto * (2 * f - 1); letra(String(i + 1), rl * Math.cos(a), rl * Math.sin(a), Math.max(9, E * 0.14), 600, BLANCO); }

    if (anda) {                                                  // el punto que recorre las capas
      const a = g + u / (L ? 4 : 8) * TAU, chico = entra ? lim(s / entra) : lim(s * 2), fuera = lim((s - entra - medio) / 2);
      const r = E * (0.935 + 0.03 * fuera), t = E * 0.05 * chico * (1 - fuera);
      ctx.globalAlpha = corriendo; ctx.fillStyle = TINTA; ctx.beginPath(); ctx.arc(r * Math.cos(a), r * Math.sin(a), Math.max(0, t), 0, TAU); ctx.fill();
    }
    const quien = modT < 0.5 ? (modA ? "L4" : "G8") : nombre;    // el nombre cambia a mitad del pase
    const pase = modT < 1 ? Math.abs(modT * 2 - 1) : 1;
    let dice = quien === "L4" ? "4 vueltas" : "1 pasada";
    if (anda && corriendo > 0.5 && modT >= 1) dice = !L ? `capa ${Math.min(8, Math.floor(u) + 1)} de 8` : s < entra ? "entra" : s >= entra + medio ? "sale" : `vuelta ${Math.floor(u / 4) + 1} de 4`;
    ctx.globalAlpha = visto * pase;
    letra(quien, 0, -E * 0.235, E * 0.42, 700, TINTA);
    letra(dice, 0, E * 0.22, Math.max(14, E * 0.225), 700, COBALTO, E * 1.08, "Caveat, cursive");
    ctx.globalAlpha = 1; ctx.fillStyle = TINTA; ctx.beginPath(); ctx.arc(0, 0, E * 0.035, 0, TAU); ctx.fill();
  }

  function dibujarBrazo(llega) {                                 // coordenadas del lienzo; pivote arriba a la derecha
    const x = S * 0.5, borde = S * (CY - RD), px = S * 0.93, py = S * 0.075, baja = 1 - brazo.x;
    const a = 0.055 * brazo.x + golpe * 0.006 + 0.5 * (1 - rebota(llega));
    if (llega <= 0) return;
    // línea de lectura: todo lo que cruza se escucha
    if (baja > 0.01 && llega >= 1) {
      const y0 = S * (CY - RD * R_FUERA), y1 = S * (CY - RD * R_DENTRO);
      ctx.globalAlpha = 0.85 * baja; ctx.strokeStyle = BLANCO; ctx.lineWidth = Math.max(1, S * 0.0022); ctx.lineCap = "butt";
      ctx.beginPath(); ctx.moveTo(x, y0 - S * 0.02); ctx.lineTo(x, y0 + (y1 - y0) * baja); ctx.stroke();
      if (fase === "generando" || fase === "leyendo") {
        ctx.globalAlpha = baja; ctx.fillStyle = BLANCO; ctx.beginPath(); ctx.arc(x, y1 + (y0 - y1) * lim(punta.x), Math.max(3, S * 0.0085), 0, TAU); ctx.fill();
      }
      ctx.globalAlpha = 1;
    }
    ctx.save(); ctx.translate(px, py); ctx.rotate(a); ctx.translate(-px, -py);
    ctx.lineCap = "round"; ctx.lineJoin = "round";
    for (const [c, w, o] of [[BRAZO, 0.0105, 0], [TINTA, 0.0024, 0.0035]]) { // brazo rojo con una línea de tinta encima, como en el vinilo del portfolio
      ctx.strokeStyle = c; ctx.lineWidth = Math.max(c === BRAZO ? 3 : 1, S * w);
      ctx.beginPath(); ctx.moveTo(px, py + S * o); ctx.lineTo(x + S * 0.05, S * (0.036 + o)); ctx.quadraticCurveTo(x + S * o, S * (0.031 + o), x + S * o, S * 0.066); ctx.stroke();
    }
    const cw = S * 0.034; ctx.fillStyle = OCRE;                  // cápsula: roza el borde del disco
    ctx.beginPath(); ctx.moveTo(x - cw / 2, S * 0.053); ctx.lineTo(x + cw / 2, S * 0.053); ctx.lineTo(x + cw / 2, borde + S * 0.013);
    ctx.lineTo(x, borde + S * 0.03); ctx.lineTo(x - cw / 2, borde + S * 0.013); ctx.closePath(); ctx.fill();
    ctx.strokeStyle = TINTA; ctx.lineWidth = Math.max(1.2, S * 0.003); ctx.stroke();
    ctx.fillStyle = BLANCO; ctx.beginPath(); for (let i = 0; i <= 40; i++) { const t = i / 40 * TAU, q = S * (0.032 + 0.002 * pulso(t, 3)); ctx.lineTo(px + q * Math.cos(t), py + q * Math.sin(t)); } ctx.closePath(); ctx.fill(); ctx.stroke();
    ctx.fillStyle = TINTA; ctx.beginPath(); ctx.arc(px, py, S * 0.009, 0, TAU); ctx.fill();
    ctx.restore();
  }

  function dibujar() {
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0); ctx.clearRect(0, 0, ancho, alto);
    if (!(S > 0)) return;
    if (!base) hacerBase();
    const e = entrando ?? 9, z = rebota(e / 0.7), tam = z > 1 ? 1 + (z - 1) * 0.3 : Math.max(0.001, z);
    ctx.save(); ctx.translate(X0, Y0);
    ctx.save(); ctx.translate(S / 2, S * CY - S * 0.05 * (1 - Math.min(1, tam))); ctx.scale(tam, tam); ctx.rotate(-2.4 * (1 - sale(e / 1.1)));
    ctx.drawImage(base.c, -base.lado / 2, -base.lado / 2, base.lado, base.lado);
    dibujarAvance(); dibujarNotas(sale((e - 0.45) / 0.9));
    for (const s of surcos) {                                    // tecla en vivo: se enciende su surco entero
      const f = 1 - (reloj - s.t0) / 0.6; if (f <= 0) continue;
      ctx.globalAlpha = f * f * (0.35 + 0.65 * s.v / 127); ctx.strokeStyle = BLANCO; ctx.lineWidth = Math.max(1.5, S * 0.0045) * (0.6 + 0.7 * f);
      ctx.beginPath(); arco(radio(s.p), 0, TAU); ctx.stroke();
    }
    ctx.globalAlpha = 1; dibujarEtiqueta(lim((e - 0.4) / 0.75));
    ctx.restore();
    for (const o of ondas) {
      const f = (reloj - o.t0) / 0.5; if (f < 0 || f >= 1) continue;
      ctx.strokeStyle = o.c; ctx.globalAlpha = (1 - f) ** 1.5 * (0.35 + 0.65 * o.v / 127); ctx.lineWidth = Math.max(1, S * 0.0035) * (1 - 0.6 * f);
      ctx.beginPath(); ctx.arc(S / 2, S * CY - radio(o.p), S * (0.008 + (0.018 + 0.03 * o.v / 127) * sale(f)), 0, TAU); ctx.stroke();
    }
    ctx.globalAlpha = 1;
    if (calmo() && (fase === "sonando" || fase === "listo" && sonido > 0)) {                         // sin giro: el disco queda quieto y se mueve la marca
      const a = ARRIBA + giro() - Math.floor(sonido * 2) * 50 * escala(), r0 = S * RD * R_DENTRO, r1 = S * RD * R_FUERA;
      ctx.strokeStyle = BLANCO; ctx.lineWidth = Math.max(2, S * 0.004); ctx.lineCap = "butt"; ctx.beginPath();
      ctx.moveTo(S / 2 + r0 * Math.cos(a), S * CY + r0 * Math.sin(a)); ctx.lineTo(S / 2 + r1 * Math.cos(a), S * CY + r1 * Math.sin(a)); ctx.stroke();
    }
    dibujarBrazo(lim((e - 0.65) / 0.6));
    ctx.restore();
  }

  // ------------------------------------------------------------------ paso del tiempo
  const onda = (n) => { if (calmo()) return; ondas.push({ t0: reloj, p: n.p, v: n.v, c: COL_NOTA[n.g] }); if (ondas.length > 28) ondas.shift(); golpe = Math.max(golpe, n.v / 127); };

  function escuchar(ms) {                                        // enciende lo que está sonando
    const espera = Math.min(0.6, Math.max(0, (ms - sonidoMs) / 1000));
    const t = (sonido + espera) * 100, antes = oido; oido = t;
    for (const n of notas) {
      if (n.t > t || n.t + n.d < t && !(n.t > antes)) continue;
      if (n.t > antes && t - antes < 30) onda(n);
      if (espera < 0.6) n.luz = reloj;                           // si el audio se traba, se apagan
    }
    return espera < 0.6;
  }

  function avanzar(dt, ms) {                                     // devuelve si hay que seguir dibujando
    const c = calmo(); let sigue = false;
    reloj += dt;
    if (entrando != null) { entrando += dt; sigue = true; if (entrando >= 1.4) acabarEntrada(); }
    if (modT < 1) { modT = c ? 1 : Math.min(1, modT + dt / 0.65); mod = modT >= 1 ? modA : modDe + (modA - modDe) * rebota(modT); sigue = true; }

    const trabaja = fase === "leyendo" || fase === "generando";
    brazo.meta = !c && (trabaja || fase === "sonando") ? 0 : 1;
    tenue.meta = fase === "error" ? 0.5 : fase === "descargando" ? 0.6 : 1;
    if (fase === "leyendo") ahora.meta = finAntes * (avance == null ? lim((lectura += dt / 1.4)) : lim(avance));
    else if (avance != null && !c) { const falta = avance - lectura; lectura = Math.abs(falta) < 5e-4 ? avance : lectura + falta * (1 - Math.exp(-dt * 9)); if (lectura !== avance && fase !== "generando") sigue = true; }
    else if (avance != null) lectura = avance;

    if (fase === "sonando") {
      if (escuchar(ms)) sigue = true;
      if (!c) { const g = giro(); ahora.meta = Math.min(oido, largo.x * TAU / (TAU - HUECO)); ahora.fijar(); if (Math.abs(oido - oidoPrevio) > 30) desfase.x = corto(desfase.x + g - giro()); oidoPrevio = oido; }
    }
    if (c) {                                                     // sin animación: directo al estado final
      if (!helado) { largo.fijar(); grave.fijar(); agudo.fijar(); }
      const leido = ahora.meta; ahora.x = 0; ahora.v = 0; if (fase === "leyendo") ahora.x = leido;
      if (fase !== "leyendo") ahora.meta = 0;
      desfase.x = -ahora.x * escala(); desfase.v = paseo = 0; brazo.fijar(); tenue.fijar(); punta.fijar();
      corriendo = 0; ondas = []; golpe = 0; deriva = 0;
      return sigue || notas.some((n) => reloj - n.luz < 0.32 || n.nace != null && reloj - n.nace < 0.28) || surcos.some((s) => reloj - s.t0 < 0.6) || fase === "leyendo" && avance == null && lectura < 1 || entrando != null;
    }

    if (!helado) {
      largo.andar(dt, 5); if (!largo.quieto(0.4)) sigue = true; else largo.fijar();
      grave.andar(dt, 7); agudo.andar(dt, 7); if (!grave.quieto(0.01) || !agudo.quieto(0.01)) sigue = true;
      if (trabaja) {
        const antes = ahora.x; ahora.andar(dt, 11); if (!ahora.quieto(0.2)) sigue = true;
        if (fase === "leyendo") for (const n of notas) if (n.t <= ahora.x + 1 && n.t > antes + (antes ? 1 : -1)) { n.luz = reloj; punta.meta = altura(n.p); }
      }
      if (fase === "quieto" && deriva > 0 && entrando == null) { paseo += 0.1 * Math.min(1, deriva / 4) * dt; deriva -= dt; sigue = true; }
      desfase.andar(dt, 6); if (!desfase.quieto(5e-4)) sigue = true; else desfase.fijar();
    }
    punta.andar(dt, 26); brazo.andar(dt, 13); tenue.andar(dt, 9);
    if (!punta.quieto(0.002) || !brazo.quieto(0.002) || !tenue.quieto(0.002)) sigue = true;
    golpe = golpe < 0.01 ? 0 : golpe * Math.exp(-dt * 14); if (golpe) sigue = true;

    const meta = trabaja ? 1 : 0; corriendo += lim(meta - corriendo, -dt * 5, dt * 5); if (corriendo !== meta) sigue = true;
    if (trabaja) { pasada += dt; const fin = (modA ? 8 : 20) * PASO + 0.35; if (pasada > fin) pasada -= fin; sigue = true; }
    if ((fase === "descargando" || fase === "sintetizando") && avance == null) { vueltaLibre += dt; sigue = true; }
    if (ondas.length) { ondas = ondas.filter((o) => reloj - o.t0 < 0.5); sigue = true; }
    if (surcos.length) { surcos = surcos.filter((s) => reloj - s.t0 < 0.6); sigue = true; }
    return sigue || notas.some((n) => reloj - n.luz < 0.32 || n.nace != null && reloj - n.nace < 0.28);
  }
  const altura = (p) => lim((p - grave.meta) / Math.max(1, agudo.meta - grave.meta));

  function tic(ms) {
    cuadro = 0; if (muerto || doc?.hidden) return;
    const dt = lim((ms - antesMs) / 1000, 0, 0.05); antesMs = ms;
    const sigue = avanzar(dt, ms); dibujar();
    if (sigue) cuadro = requestAnimationFrame(tic);
  }
  function despertar() {
    if (muerto || cuadro || doc?.hidden) return;
    antesMs = performance.now(); cuadro = requestAnimationFrame(tic);
  }
  function acabarEntrada() { entrando = null; const f = terminarEntrada; terminarEntrada = null; f?.(); }
  const alVolver = () => { if (doc.hidden) { cancelAnimationFrame(cuadro); cuadro = 0; } else despertar(); };
  doc?.addEventListener?.("visibilitychange", alVolver);
  if (doc?.fonts?.load) Promise.all(["600 20px \"Space Grotesk\"", "700 20px \"Space Grotesk\"", "700 20px Caveat"].map((f) => doc.fonts.load(f))).then(despertar, () => {});

  const escena = {
    poner({ antes = [], despues = [] } = {}) {
      const previas = new Map(notas.map((n) => [clave(n) + n.g * 1e9, n])), habia = notas.length;
      notas = []; grupos = []; generadas = finNotas = ultima = finAntes = 0; helado = false;
      [antes, despues].forEach((l, g) => l.forEach((n) => {      // las que ya estaban no vuelven a aparecer
        const v = previas.get(clave(n) + g * 1e9), m = sumar(n, g, v ? v.nace : habia || g ? reloj + Math.min(0.5, n.t / 6000) : null); if (v) m.luz = v.luz;
      }));
      if (!despues.length && fase !== "leyendo" && fase !== "generando") { sonido = 0; saltar(0); desfase.x = corto(desfase.x + paseo); paseo = 0; }
      if (fase === "quieto") deriva = 14;
      apuntar(); despertar();
    },
    agregar(nota) {
      const n = sumar(nota, 1, reloj); n.luz = reloj + 0.1; helado = false; apuntar(); punta.meta = altura(n.p);
      if (!calmo()) golpe = Math.max(golpe, 0.5 * n.v / 127);
      despertar();
    },
    modelo(m) {
      const a = m === "G8" ? 1 : 0; if (a === modA) return;
      nombre = a ? "G8" : "L4"; modDe = mod; modA = a; modT = 0; pasada = 0; despertar();
    },
    fase(f, a = null) {
      if (!FASES.includes(f)) return;
      const cambia = f !== fase, previa = fase; avance = Number.isFinite(a) ? lim(a) : null;
      if (cambia) {
        desfase.x = corto(desfase.x + paseo); paseo = 0;       // el paseo del reposo se deshace por el camino corto
        const trabajaba = previa === "leyendo" || previa === "generando" || previa === "error";
        fase = f; helado = f === "error"; lectura = f === "leyendo" ? 0 : avance ?? 0;
        if (f === "leyendo") { pasada = 0; sonido = 0; saltar(0); }
        else if (f === "generando") { sonido = 0; if (!trabajaba) { pasada = 0; saltar(ahora.x); } }
        else if (f === "quieto") { deriva = 14; if (trabajaba) saltar(sonido * 100); }
        else if (f === "sonando") { sonidoMs = performance.now(); oido = oidoPrevio = sonido * 100 - 0.01; saltar(sonido * 100); }
        else if (f !== "error" && trabajaba) saltar(0);          // del final al principio hay sólo un hueco: se cierra la vuelta
      }
      if (f !== "error") apuntar();
      despertar();
    },
    tiempo(s) {
      if (!Number.isFinite(s)) return;
      sonido = Math.max(0, s); sonidoMs = performance.now();
      if (fase === "sonando") { /* el cuadro siguiente lo sigue */ } else if (fase === "listo" || fase === "quieto") saltar(sonido * 100);
      despertar();
    },
    pulso(p, v = 80) {
      surcos.push({ t0: reloj, p, v }); if (surcos.length > 16) surcos.shift();
      onda({ p, v, g: 1 }); despertar();
    },
    entrada() {
      if (calmo() || muerto) { despertar(); return Promise.resolve(); }
      acabarEntrada(); entrando = 0; despertar();
      return new Promise((r) => {                                // con la pestaña oculta no hay cuadros: igual termina
        const t = setTimeout(() => { if (terminarEntrada) { acabarEntrada(); despertar(); } }, 1900);
        terminarEntrada = () => { clearTimeout(t); r(); };
      });
    },
    medir,
    segundoEn(x, y) {
      if (!notas.length || !(S > 0)) return null;
      const dx = x - X0 - S / 2, dy = y - Y0 - S * CY, r = Math.hypot(dx, dy) / (S * RD);
      if (!(r >= R_ETI && r <= 1)) return null;
      const a = modulo(giro() + ARRIBA - Math.atan2(dy, dx), TAU), t = a / escala();
      if (t <= finNotas) return t / 100;
      if (TAU - a < HUECO / 2) return 0;
      return cerrada() ? finNotas / 100 : null;
    },
    destruir() {
      if (muerto) return;
      acabarEntrada(); muerto = true; cancelAnimationFrame(cuadro); cuadro = 0; base = null; notas = []; grupos = [];
      doc?.removeEventListener?.("visibilitychange", alVolver);
    },
  };
  medir();
  return escena;
}
