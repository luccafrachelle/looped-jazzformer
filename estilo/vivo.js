// Lo que se mueve en las tres páginas: el fondo, los dibujos que siguen al puntero y lo que aparece al bajar.
// Viene del portfolio (astro/src/components/BasquiatCanvas.astro y layouts/BaseLayout.astro).
(() => {
  const canvas = document.getElementById('fondo-vivo');
  if (!canvas) return;
  const ctx = canvas.getContext('2d');
  if (!ctx) return;

  const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  const inkColors = [
    'rgba(30, 70, 184, 0.28)',   // cobalt
    'rgba(224, 159, 0, 0.32)',   // cadmium ochre
    'rgba(214, 50, 34, 0.25)',   // vermilion
    'rgba(199, 54, 104, 0.26)',  // magenta rose
    'rgba(18, 17, 16, 0.18)',    // deep graphite
  ];

  let w = 0;
  let h = 0;
  let dpr = Math.min(window.devicePixelRatio || 1, 2);

  function resize() {
    w = window.innerWidth;
    h = window.innerHeight;
    dpr = Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = Math.floor(w * dpr);
    canvas.height = Math.floor(h * dpr);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  }
  resize();
  window.addEventListener('resize', resize, { passive: true });

  // 1. Fine Brownian / random-walk trajectories continuously growing & gently fading
  function spawnWalker(idx) {
    const startX = (0.1 + Math.random() * 0.8) * w;
    const startY = (0.12 + Math.random() * 0.76) * h;
    return {
      points: [{ x: startX, y: startY }],
      maxLen: 95 + Math.floor(Math.random() * 65),
      angle: Math.random() * Math.PI * 2,
      speed: 1.05 + Math.random() * 0.65,
      color: inkColors[idx % inkColors.length],
      life: 0,
      maxLife: 340 + Math.floor(Math.random() * 180),
    };
  }

  const walkers = Array.from({ length: 4 }, (_, i) => spawnWalker(i));

  // 2. Gentle drifting scatter particles
  const dotCount = Math.min(24, Math.max(12, Math.floor(w / 70)));
  const dots = Array.from({ length: dotCount }, (_, i) => ({
    x: Math.random() * w,
    y: Math.random() * h,
    vx: (Math.random() - 0.5) * 0.28,
    vy: (Math.random() - 0.5) * 0.22 - 0.08,
    r: 1.5 + Math.random() * 1.5,
    phase: Math.random() * Math.PI * 2,
    color: inkColors[i % inkColors.length],
  }));

  // 3. Drifting fine mini Gaussian bell curves & jazz wave arcs
  const motifCount = Math.min(16, Math.max(9, Math.floor(w / 115)));
  const motifs = Array.from({ length: motifCount }, (_, i) => ({
    x: Math.random() * w,
    y: Math.random() * h,
    vx: (Math.random() - 0.5) * 0.24,
    vy: -0.11 - Math.random() * 0.18,
    size: 14 + Math.random() * 16,
    rot: (Math.random() - 0.5) * 0.35,
    vrot: (Math.random() - 0.5) * 0.0015,
    phase: Math.random() * Math.PI * 2,
    kind: i % 3, // 0: mini Gaussian bell, 1: fine scatter cross, 2: gentle jazz wave
    color: inkColors[i % inkColors.length],
  }));

  // 4. Delicate pencil cursor trail
  const trail = [];
  let colorIdx = 0;
  let lastPt = null;

  if (!reducedMotion) {
    window.addEventListener(
      'pointermove',
      (e) => {
        const x = e.clientX;
        const y = e.clientY;
        if (lastPt) {
          const dist = Math.hypot(x - lastPt.x, y - lastPt.y);
          if (dist < 5) return;
          if (dist > 140) colorIdx = (colorIdx + 1) % inkColors.length;
        }
        trail.push({
          x,
          y,
          px: lastPt ? lastPt.x : x,
          py: lastPt ? lastPt.y : y,
          life: 1,
          width: 1.45 + Math.random() * 1.1,
          color: inkColors[colorIdx],
        });
        if (trail.length > 36) trail.shift();
        lastPt = { x, y };
      },
      { passive: true }
    );
  }

  function drawMiniBell(s) {
    ctx.beginPath();
    const steps = 18;
    for (let i = 0; i <= steps; i++) {
      const u = (i / steps) * 2 - 1;
      const px = u * s;
      const py = -Math.exp(-3.4 * u * u) * s * 0.72;
      if (i === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    }
    ctx.stroke();
    ctx.beginPath();
    ctx.moveTo(-s * 1.05, 0);
    ctx.lineTo(s * 1.05, 0);
    ctx.stroke();
  }

  function drawMotif(m, time) {
    ctx.save();
    ctx.translate(m.x, m.y);
    ctx.rotate(m.rot + Math.sin(time * 0.0008 + m.phase) * 0.06);
    ctx.strokeStyle = m.color;
    ctx.lineWidth = 1.3;
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';
    const s = m.size;

    if (m.kind === 0) {
      drawMiniBell(s);
    } else if (m.kind === 1) {
      ctx.beginPath();
      ctx.moveTo(-s * 0.32, 0);
      ctx.lineTo(s * 0.32, 0);
      ctx.moveTo(0, -s * 0.32);
      ctx.lineTo(0, s * 0.32);
      ctx.stroke();
    } else {
      ctx.beginPath();
      for (let i = 0; i <= 14; i++) {
        const u = i / 14;
        const px = (u - 0.5) * s * 2.1;
        const py = Math.sin(u * Math.PI * 2 + time * 0.002 + m.phase) * (s * 0.24);
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.stroke();
    }
    ctx.restore();
  }

  function drawJazzRibbon(time) {
    ctx.save();
    ctx.strokeStyle = 'rgba(30, 70, 184, 0.16)';
    ctx.lineWidth = 1.2;
    ctx.beginPath();
    const baseY = h * 0.78;
    for (let x = 0; x <= w; x += 22) {
      const y =
        baseY +
        Math.sin(x * 0.005 + time * 0.00075) * 18 +
        Math.cos(x * 0.011 - time * 0.00055) * 8;
      if (x === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();

    ctx.strokeStyle = 'rgba(224, 159, 0, 0.18)';
    ctx.beginPath();
    const baseY2 = h * 0.28;
    for (let x = 0; x <= w; x += 26) {
      const y =
        baseY2 +
        Math.cos(x * 0.0042 + time * 0.0006) * 16 +
        Math.sin(x * 0.009 + time * 0.0008) * 6;
      if (x === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();
    ctx.restore();
  }

  function renderStatic() {
    ctx.clearRect(0, 0, w, h);
    drawJazzRibbon(0);
    for (const m of motifs) drawMotif(m, 0);
  }

  if (reducedMotion) {
    renderStatic();
    return;
  }

  let frameTick = 0;
  function frame(time) {
    if (document.hidden) {
      requestAnimationFrame(frame);
      return;
    }
    frameTick += 1;
    ctx.clearRect(0, 0, w, h);

    drawJazzRibbon(time);

    // Gently drifting scatter dots
    for (const d of dots) {
      d.x += d.vx + Math.sin(time * 0.0009 + d.phase) * 0.12;
      d.y += d.vy;
      if (d.y < -10) d.y = h + 10;
      if (d.x < -10) d.x = w + 10;
      if (d.x > w + 10) d.x = -10;
      ctx.fillStyle = d.color;
      ctx.beginPath();
      ctx.arc(d.x, d.y, d.r, 0, Math.PI * 2);
      ctx.fill();
    }

    // Fine Brownian random-walk trajectories
    for (let i = 0; i < walkers.length; i++) {
      const wk = walkers[i];
      wk.life += 1;
      if (frameTick % 2 === 0 && wk.life < wk.maxLife * 0.78) {
        const last = wk.points[wk.points.length - 1];
        wk.angle += (Math.random() - 0.5) * 0.9;
        const nx = last.x + Math.cos(wk.angle) * wk.speed * 3.1;
        const ny = last.y + Math.sin(wk.angle) * wk.speed * 3.1;
        wk.points.push({ x: nx, y: ny });
        if (wk.points.length > wk.maxLen) wk.points.shift();
      }

      const fadeIn = Math.min(1, wk.life / 45);
      const fadeOut = Math.max(0, 1 - Math.max(0, wk.life - wk.maxLife * 0.75) / (wk.maxLife * 0.25));
      const alpha = fadeIn * fadeOut;

      if (wk.points.length > 1 && alpha > 0.01) {
        ctx.save();
        ctx.globalAlpha = alpha * 0.85;
        ctx.strokeStyle = wk.color;
        ctx.lineWidth = 1.2;
        ctx.lineCap = 'round';
        ctx.lineJoin = 'round';
        ctx.beginPath();
        ctx.moveTo(wk.points[0].x, wk.points[0].y);
        for (let j = 1; j < wk.points.length; j++) {
          ctx.lineTo(wk.points[j].x, wk.points[j].y);
        }
        ctx.stroke();
        ctx.restore();
      }

      if (wk.life >= wk.maxLife) {
        walkers[i] = spawnWalker(i);
      }
    }

    for (const m of motifs) {
      m.x += m.vx;
      m.y += m.vy;
      m.rot += m.vrot;
      if (m.y < -36) {
        m.y = h + 36;
        m.x = Math.random() * w;
      }
      if (m.x < -36) m.x = w + 36;
      if (m.x > w + 36) m.x = -36;
      drawMotif(m, time);
    }

    for (let i = trail.length - 1; i >= 0; i--) {
      const p = trail[i];
      p.life -= 0.024;
      if (p.life <= 0) {
        trail.splice(i, 1);
        continue;
      }
      ctx.save();
      ctx.globalAlpha = p.life * 0.68;
      ctx.strokeStyle = p.color;
      ctx.lineWidth = p.width * p.life;
      ctx.lineCap = 'round';
      ctx.beginPath();
      ctx.moveTo(p.px, p.py);
      ctx.lineTo(p.x, p.y);
      ctx.stroke();
      ctx.restore();
    }

    requestAnimationFrame(frame);
  }

  requestAnimationFrame(frame);
})();

(() => {
  const reducido = matchMedia('(prefers-reduced-motion: reduce)').matches;

  // la página actual queda subrayada en la navegación
  const aca = (u) => new URL(u, location.href).pathname.replace(/index\.html$/, '');
  document.querySelectorAll('.bnav-enlace').forEach((a) => { if (a.origin === location.origin && aca(a.href) === aca(location.href)) a.setAttribute('aria-current', 'page'); });

  const revelar = document.querySelectorAll('.revela');
  if (reducido || !('IntersectionObserver' in window)) revelar.forEach((e) => e.classList.add('visto'));
  else {
    const io = new IntersectionObserver((v) => v.forEach((e) => { if (e.isIntersecting) { e.target.classList.add('visto'); io.unobserve(e.target); } }), { threshold: 0.14 });
    revelar.forEach((e) => io.observe(e));
  }

  // paralaje: corre sólo mientras el puntero se mueve. Usa `translate` para no pisar las animaciones, que usan `transform`.
  const capas = [...document.querySelectorAll('[data-parallax]')];
  if (reducido || !capas.length || !matchMedia('(pointer: fine)').matches) return;
  let tx = 0, ty = 0, cx = 0, cy = 0, anda = 0;
  const paso = () => {
    cx += (tx - cx) * 0.055; cy += (ty - cy) * 0.055;
    for (const c of capas) { const f = +c.dataset.parallax || 10; c.style.translate = `${(cx * f).toFixed(2)}px ${(cy * f).toFixed(2)}px`; }
    anda = Math.abs(tx - cx) + Math.abs(ty - cy) > 0.002 ? requestAnimationFrame(paso) : 0;
  };
  addEventListener('pointermove', (e) => { tx = (e.clientX / innerWidth - 0.5) * 2; ty = (e.clientY / innerHeight - 0.5) * 2; anda ||= requestAnimationFrame(paso); }, { passive: true });
})();
