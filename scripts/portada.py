"""Arma lo que comparten las páginas a partir de estilo/partes/:
- index.html (la portada): dos enlaces, dibujados con las mismas notas de L4, en línea recta y en un disco;
- widgets/cabecera.html y widgets/pie.html, que blog.qmd incluye en el informe;
- los tramos de demo/index.html que están entre <!-- parte:… --> y <!-- /parte -->.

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
COLOR = ["#d63222", "#1e46b8", "#e09f00", "#2f7a57"]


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
    aro, nucleo = "", ["#d63222", "#e09f00", "#2f7a57", "#c73668"]
    for i, c in enumerate(nucleo):
        a, b = math.pi / 2 * i + .06 - math.pi / 2, math.pi / 2 * (i + 1) - .06 - math.pi / 2
        aro += f'<path stroke="{c}" d="M{46 * math.cos(a):.1f} {46 * math.sin(a):.1f}A46 46 0 0 1 {46 * math.cos(b):.1f} {46 * math.sin(b):.1f}"/>'
    # el brazo y el borde quedan quietos; giran las notas y la etiqueta
    return (f'<g filter="url(#oilstick)"><circle r="198" fill="#121110"/><circle r="202" cx="2" cy="-1" fill="none" stroke="#1e46b8" stroke-opacity=".55" stroke-width="1.6"/></g>'
            f'<g class="gira"><path fill="none" stroke="#f0624d" stroke-width="4" stroke-linecap="round" d="{d}"/>'
            f'<circle r="66" fill="#fbf7f0"/><g fill="none" stroke-width="20" filter="url(#chalk-rough)">{aro}</g><circle r="4" fill="#121110"/></g>'
            f'<g filter="url(#chalk-rough)" stroke-linecap="round"><path d="M226 -176L150 -92L118 -74" fill="none" stroke="#d63222" stroke-width="7"/><circle cx="226" cy="-176" r="13" fill="#fbf7f0" stroke="#121110" stroke-width="3.5"/></g>')


RAYA = '<svg class="raya" viewBox="0 0 110 12" preserveAspectRatio="none" fill="none" aria-hidden="true"><path d="M3 8C28 3 62 10 107 5" stroke="currentColor" stroke-width="2" stroke-linecap="round" filter="url(#chalk-rough)"/></svg>'
ICONO = "data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 32 32'%3E%3Ccircle cx='16' cy='16' r='15' fill='%23121110'/%3E%3Cpath d='M16 5a11 11 0 0 1 11 11' fill='none' stroke='%23f0624d' stroke-width='2.5'/%3E%3Ccircle cx='16' cy='16' r='5.5' fill='%23e09f00'/%3E%3Ccircle cx='16' cy='16' r='1.4' fill='%23121110'/%3E%3C/svg%3E"


def armar(texto, raiz="./"):
    """Resuelve {{parte:x}} (también dentro de otra parte), {{raya}}, {{icono}} y {{raiz}}."""
    while "{{parte:" in texto:
        texto = re.sub(r"\{\{parte:(\w+)\}\}", lambda m: (RAIZ / f"estilo/partes/{m[1]}.html").read_text().strip(), texto)
    return texto.replace("{{raya}}", RAYA).replace("{{icono}}", ICONO).replace("{{raiz}}", raiz)


plantilla = (RAIZ / "scripts/portada.html").read_text()
(RAIZ / "index.html").write_text(armar(plantilla).replace("{{rollo}}", rollo()).replace("{{disco}}", disco()))
(RAIZ / "widgets/cabecera.html").write_text(armar('{{parte:filtros}}\n{{parte:nav}}\n<div class="galeria dibujo-titulo">{{parte:saxo}}{{parte:notas}}</div>\n<script>/* Quarto pone esto dentro del texto; va al principio de la página */ document.body.prepend(...document.querySelectorAll(".filtros, #fondo-vivo, .bnav, .dibujo-titulo"));</script>\n'))
(RAIZ / "widgets/pie.html").write_text(armar('{{parte:pie}}\n<script>document.body.append(document.querySelector(".pie-sitio"));</script>\n<script src="estilo/vivo.js"></script>\n'))
demo = RAIZ / "demo/index.html"
demo.write_text(re.sub(r"(<!-- parte:(\w+) -->).*?(<!-- /parte -->)", lambda m: f"{m[1]}\n{armar('{{parte:' + m[2] + '}}', '../')}\n{m[3]}", demo.read_text(), flags=re.S))
print(len(notas), "notas,", (RAIZ / "index.html").stat().st_size, "bytes")
