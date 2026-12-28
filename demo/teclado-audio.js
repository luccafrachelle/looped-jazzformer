// Piano liviano para el teclado en pantalla. Mismo timbre y caídas que sintetizar() en musica.js, pero en vivo.
const VOCES = 20, ATAQUE = 0.004, SOLTAR = 0.12, CORTAR = 0.012;

export function crearPiano() {
  let ctx = null, entrada = null;
  const voces = new Set(), sonando = new Map(), ondas = new Map();

  function despertar() {
    if (!ctx) {
      const Contexto = globalThis.AudioContext ?? globalThis.webkitAudioContext;
      if (!Contexto) return false;
      try { if (navigator.audioSession) navigator.audioSession.type = "playback"; } catch { /* iPhone: que suene aunque esté en silencio */ }
      ctx = new Contexto({ latencyHint: "interactive" });
      armarSalida();
    }
    if (ctx.state !== "running") ctx.resume().catch(() => {});
    return true;
  }

  function armarSalida() {
    // tanh como en el WAV: varias notas juntas no recortan. La curva cubre de -4 a 4.
    entrada = new GainNode(ctx, { gain: 0.25 });
    const curva = Float32Array.from({ length: 2049 }, (_, i) => Math.tanh((i / 1024 - 1) * 4));
    const tope = new WaveShaperNode(ctx, { curve: curva });
    const N = Math.floor(ctx.sampleRate * 0.9), sala = new AudioBuffer({ length: N, numberOfChannels: 2, sampleRate: ctx.sampleRate });
    for (let c = 0; c < 2; c++) {
      const x = sala.getChannelData(c); let suave = 0;
      for (let i = 0; i < N; i++) { suave += ((Math.random() * 2 - 1) - suave) * 0.35; x[i] = suave * Math.exp((-6 * i) / N); }
    }
    const eco = new ConvolverNode(ctx, { buffer: sala }), cuanto = new GainNode(ctx, { gain: 0.16 });
    entrada.connect(tope); entrada.connect(eco).connect(cuanto).connect(tope); tope.connect(ctx.destination);
  }

  function onda(p, f0, v) { // parciales según la fuerza, con el martillo a 1/8,3 de la cuerda
    const nivel = Math.min(4, Math.floor(v * 5)), clave = p * 8 + nivel;
    if (!ondas.has(clave)) {
      const K = Math.max(1, Math.min(16, Math.floor(Math.min(9000, ctx.sampleRate * 0.42) / f0)));
      const sen = new Float32Array(K + 1), cos = new Float32Array(K + 1), brillo = 0.62 - 0.38 * ((nivel + 0.5) / 5);
      for (let k = 1; k <= K; k++) {
        const a = Math.exp(-(k - 1) * brillo) * Math.abs(Math.sin((Math.PI * k) / 8.3)) / Math.sin(Math.PI / 8.3), fase = k * 2.39;
        sen[k] = a * Math.cos(fase); cos[k] = a * Math.sin(fase);
      }
      ondas.set(clave, ctx.createPeriodicWave(cos, sen, { disableNormalization: true }));
    }
    return ondas.get(clave);
  }

  function apagar(voz, tau) { // sin saltos: la salida va a cero de a poco y después se corta
    if (voz.tau <= tau) return;
    const t = ctx.currentTime;
    voz.tau = tau;
    voz.salida.gain.setTargetAtTime(0, t, tau);
    voz.osciladores.forEach((o) => o.stop(t + 9 * tau));
    if (sonando.get(voz.p) === voz) sonando.delete(voz.p);
  }

  function bajar(p, v = 80) {
    if (!despertar()) return;
    if (sonando.has(p)) apagar(sonando.get(p), 0.03); // la misma tecla otra vez
    const activas = [...voces].filter((x) => x.tau > CORTAR);
    if (activas.length >= VOCES) apagar(activas.find((x) => x.tau < Infinity) ?? activas[0], CORTAR); // primero una ya soltada
    const t = ctx.currentTime, f0 = 440 * 2 ** ((p - 69) / 12), x = Math.min(127, Math.max(1, v)) / 127;
    const pico = 0.085 * x ** 1.7 * (1.15 - 0.006 * (p - 60)), tau = 3.2 * 2 ** (-(p - 48) / 17), dura = Math.min(20, 9 * tau);

    const cuerpo = new GainNode(ctx, { gain: 0 }), salida = new GainNode(ctx, { gain: 1 });
    cuerpo.gain.setValueAtTime(0, t);
    cuerpo.gain.linearRampToValueAtTime(pico, t + ATAQUE);
    cuerpo.gain.setTargetAtTime(pico * 0.3, t + ATAQUE, tau * 0.3);
    cuerpo.gain.setTargetAtTime(0, t + ATAQUE + tau * 0.6, tau * 1.5);
    const agudos = Math.min(ctx.sampleRate * 0.45, 16000); // los agudos se van antes que el cuerpo
    const filtro = new BiquadFilterNode(ctx, { type: "lowpass", Q: 0.3, frequency: Math.min(agudos, f0 * 14) });
    filtro.frequency.setTargetAtTime(Math.min(agudos, f0 * 3), t + ATAQUE, tau * 0.5);

    const osciladores = [-1.2, 1.2].map((detune) => {
      const o = new OscillatorNode(ctx, { frequency: f0, detune });
      o.setPeriodicWave(onda(p, f0, x));
      o.connect(cuerpo); o.start(t); o.stop(t + dura);
      return o;
    });
    salida.gain.setTargetAtTime(0, t + dura - 1, 0.12);
    cuerpo.connect(filtro).connect(salida).connect(entrada);

    const voz = { p, salida, osciladores, tau: Infinity };
    voces.add(voz); sonando.set(p, voz);
    osciladores[1].onended = () => { salida.disconnect(); voces.delete(voz); if (sonando.get(p) === voz) sonando.delete(p); };
  }

  function soltar(p) {
    if (ctx && ctx.state !== "running") despertar(); // en táctil, recién al levantar el dedo cuenta como gesto
    const voz = sonando.get(p);
    if (voz) apagar(voz, SOLTAR);
  }

  function callar() { for (const voz of [...voces]) apagar(voz, CORTAR); }

  return { bajar, soltar, callar };
}
