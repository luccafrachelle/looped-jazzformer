"""Arma index.html (la portada): dos enlaces, dibujados con las mismas notas de L4, en línea recta y en un disco.

Uso: python scripts/portada.py
"""
import json, math, re
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
datos = (RAIZ / "widgets/datos.html").read_text()
notas = json.JSONDecoder().raw_decode(datos[datos.index("window.JAZZ = ") + 14:])[0]["notas"]["p000_L4"]
notas = [n for n in notas if n[0] >= 8]  # antes de los 8 s toca el pianista; lo de acá es todo del modelo
t0, t1 = min(n[0] for n in notas), max(n[0] + n[1] for n in notas)
graves, agudos = min(n[2] for n in notas), max(n[2] for n in notas)
alto = lambda p: (p - graves) / (agudos - graves)
COLOR = ["#ce5553", "#16213e", "#e0a106", "#2a9d8f"]


def rollo():
    """Cuatro renglones, como una página: cada uno es un cuarto de la pieza."""
    paso, salida = (t1 - t0) / 4, []
    for r in range(4):
        d = ""
        for ini, dur, p, *_ in notas:
            a, b = max(ini, t0 + r * paso), min(ini + max(dur, .12), t0 + (r + 1) * paso)
            if b - a > .03:
                x = lambda t: 4 + 392 * (t - t0 - r * paso) / paso
                d += f"M{x(a):.1f} {r * 76 + 62 - 54 * alto(p):.1f}H{max(x(b), x(a) + 1):.1f}"
        salida.append(f'<path class="r{r}" stroke="{COLOR[r]}" d="{d}"/>')
    return "".join(salida)


def disco():
    d = ""
    for ini, dur, p, *_ in notas:
        r = 82 + 98 * alto(p)
        a, b = (2 * math.pi * .97 * (t - t0) / (t1 - t0) - math.pi / 2 for t in (ini, min(ini + max(dur, .12), t1)))
        d += f"M{r * math.cos(a):.1f} {r * math.sin(a):.1f}A{r:.1f} {r:.1f} 0 0 1 {r * math.cos(b):.1f} {r * math.sin(b):.1f}"
    aro = ""
    for i, c in enumerate(["#ce5553", "#f28482", "#e0a106", "#2a9d8f"]):
        a, b = math.pi / 2 * i + .06 - math.pi / 2, math.pi / 2 * (i + 1) - .06 - math.pi / 2
        aro += f'<path stroke="{c}" d="M{46 * math.cos(a):.1f} {46 * math.sin(a):.1f}A46 46 0 0 1 {46 * math.cos(b):.1f} {46 * math.sin(b):.1f}"/>'
    return (f'<circle r="198" fill="#16213e"/><path fill="none" stroke="#f28482" stroke-width="4" stroke-linecap="round" d="{d}"/>'
            f'<circle r="66" fill="#fff"/><g fill="none" stroke-width="20">{aro}</g><circle r="4" fill="#16213e"/>')


plantilla = (RAIZ / "scripts/portada.html").read_text()
(RAIZ / "index.html").write_text(plantilla.replace("{{rollo}}", rollo()).replace("{{disco}}", disco()))
print(len(notas), "notas,", (RAIZ / "index.html").stat().st_size, "bytes")
