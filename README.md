# Looped Jazzformer

Un transformer *looped* (recurrente en profundidad) para piano jazz en MIDI: en lugar de tener más capas, pasa varias veces por las mismas. Lucca Frachelle, diciembre de 2026.

La página, [luccafrachelle.github.io/looped-jazzformer](https://luccafrachelle.github.io/looped-jazzformer/), lleva al informe y a la demo. El repo tiene cuatro partes:

1. **Entrada de blog** interactiva: [luccafrachelle.github.io/looped-jazzformer/informe.html](https://luccafrachelle.github.io/looped-jazzformer/informe.html). Es el archivo [`informe.html`](informe.html). Se puede escuchar lo que genera cada modelo y recorrer los resultados.
2. **Experimento**: código, preregistro, configuraciones y resultados en [`experimento/`](experimento/). El informe está en [`experimento/results/informe.md`](experimento/results/informe.md).
3. **Demo** en [luccafrachelle.github.io/looped-jazzformer/demo](https://luccafrachelle.github.io/looped-jazzformer/demo/): L4 y G8 corriendo en el navegador, con un disco que se graba mientras el modelo toca. Hay una versión más simple [en Hugging Face](https://huggingface.co/spaces/frachee/looped-jazzformer).
4. **Pesos** de los tres modelos: [Hugging Face](https://huggingface.co/frachee/looped-jazzformer).

## Resultado, en breve

| Modelo | Capas | Parámetros | GFLOP por token | Bits por nota en jazz (test) |
|---|---|---|---|---|
| G8 | 8 distintas | 57,2 M | 0,14 | 12,166 |
| **L4** | 2 + 4 repetidas 4 veces + 2 | 58,3 M | 0,36 | **12,009** |
| G20 | 20 distintas | 142,1 M | 0,35 | 11,907 |

Menos es mejor. L4 le gana al modelo de igual tamaño y recupera el 61 % de la ventaja del modelo de igual cómputo (50 % antes del ajuste a jazz). Dos hipótesis preregistradas no se cumplieron: que compartir capas ayude más con pocos datos y que el modelo dedique más vueltas al movimiento armónico.

## Estructura

```
index.html                     portada; la arma scripts/portada.py desde scripts/portada.html y estilo/partes/
blog.qmd, informe.html         entrada de blog, HTML autocontenido (funciona sin internet)
demo/                          página de la demo, sin compilación ni dependencias
  escena.js                    el disco (canvas)
  sesion.js, trabajador.js     estado, descarga de los pesos (desde Hugging Face) e inferencia en un worker
  motor.c, motor.wasm          inferencia en C con SIMD; compilar.sh la compila con zig
  musica.js, teclado-audio.js  fichas, MIDI, síntesis y piano en vivo
widgets/
  nucleo.html                  librería de figuras: canvas, pasos y controles (la misma del blog de I-JEPA)
  anim.html                    base SVG + GSAP para las animaciones (también del blog de I-JEPA)
  vendor/gsap.min.js           GSAP 3.13.0, licencia estándar de GreenSock
  jazz.html                    las seis figuras de la entrada
  datos.html                   números y notas de las figuras; lo genera scripts/datos_widgets.py
audio/                         muestras en MP3 y sus notas
scripts/
  version_demo.sh              pone la misma versión en los archivos de demo/ antes de publicar
  datos_widgets.py             arma widgets/datos.html desde experimento/results/
  muestras.py                  sintetiza audio/ desde las continuaciones generadas
estilo/                        lo que comparten las tres páginas; viene del portfolio
  base.css, serif.css          paleta, botones, navegación y tipografías (fuentes/)
  vivo.js                      fondo animado, paralaje y apariciones
  partes/                      navegación, pie, filtros de trazo y dibujos en SVG
references.bib, estilo-*
experimento/                   el experimento completo
```

## Compilar

Requisitos: Quarto ≥ 1.7 y Python ≥ 3.12.

```bash
python scripts/datos_widgets.py   # sólo si cambian los resultados o las muestras
python scripts/portada.py         # si cambia algo de estilo/partes/ o scripts/portada.html
quarto render blog.qmd
scripts/version_demo.sh           # si cambia algo de demo/ o estilo/
```

`scripts/muestras.py` necesita, además, el entorno del experimento, `scipy`, `lameenc` y archivos que no se versionan (ver [`experimento/README.md`](experimento/README.md)).

## Datos y licencias

Los modelos se entrenaron con Aria-MIDI (CC BY-NC-SA 4.0) y PiJAMA (CC BY-NC 4.0). Los datos no se distribuyen. Los pesos están en [Hugging Face](https://huggingface.co/frachee/looped-jazzformer) con licencia CC BY-NC-SA 4.0, sólo para uso no comercial. Los primeros 8 segundos de cada muestra de audio son una síntesis de transcripciones de PiJAMA; el resto lo generan los modelos. Las tipografías Syne, Caveat, Space Grotesk, Space Mono y Source Serif 4 tienen licencia SIL OFL (`estilo/fuentes/`).

## Historial

El historial de `experimento/` viene del repositorio original, incorporado con `git subtree`. Ahí se puede comprobar que el preregistro se commiteó antes de la evaluación en test.
