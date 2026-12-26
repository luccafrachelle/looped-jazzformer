"""Sintetiza las muestras de audio del blog (audio/*.mp3) y guarda sus notas para la figura (audio/notas.json).

Necesita archivos que no se versionan: los fragmentos de test, el tokenizador y las continuaciones de
`scripts/generate.py` (ver experimento/README.md). Uso, desde la raíz del repo y con el entorno del experimento:

    python scripts/muestras.py --datos <carpeta con data/ y results/gen/> [--lameenc <carpeta>]

Cada muestra: 8 s reales (el final del fragmento que recibe el modelo) y hasta 40 s generados; se generan
1536 tokens, que en las piezas densas alcanzan para menos. Son los cuatro primeros
fragmentos de test y la primera continuación de cada uno, sin elegir. El sonido es un piano aditivo simple.
"""
import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.signal import fftconvolve

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "experimento" / "src"))
SR, PRE, LEN, KBPS = 22050, 8.0, 48.0, 64
MODELOS, FRAGMENTOS = ("G8", "L4", "G20"), range(4)


def tono(pitch, vel, dur):
    f, v, rel = 440 * 2 ** ((pitch - 69) / 12), vel / 127, 0.12
    t = np.arange(int(min(dur + 5 * rel, 9.0) * SR)) / SR
    tau, B = 3.2 * 2 ** (-(pitch - 48) / 17), 2e-4 * 2 ** ((pitch - 49) / 12 * 0.9)
    y, rng = np.zeros_like(t), np.random.default_rng(pitch)
    for k in range(1, 17):
        fk = k * f * np.sqrt(1 + B * k * k)
        if fk > SR * 0.42:
            break
        a = np.exp(-(k - 1) * (0.62 - 0.38 * v)) * abs(np.sin(np.pi * k / 8.3)) / abs(np.sin(np.pi / 8.3))
        tk = tau / (1 + 0.22 * (k - 1))
        env = 0.7 * np.exp(-t / (tk * 0.35)) + 0.3 * np.exp(-t / (tk * 1.8))
        y += a * env * np.sin(2 * np.pi * fk * (1 + (rng.random() - 0.5) * 4e-4) * t + rng.random() * 6.28)
    y *= np.minimum(t / 0.003, 1)
    n = int(dur * SR)
    if n < len(y):
        y[n:] *= np.exp(-(t[n:] - dur) / rel)
    return y * v ** 1.7 * (1.15 - 0.006 * (pitch - 60))


def mezcla(notas):
    N = int(min(LEN, notas[-1][0] + 2.5) * SR)  # si los tokens se acaban antes, termina con la música
    x = np.zeros(N + 10 * SR)
    for t, d, p, v in notas:
        y, s = tono(p, v, d), int(t * SR)
        x[s:s + len(y)] += y
    m = int(1.1 * SR)
    ir = np.random.default_rng(1).standard_normal(m) * np.exp(-np.arange(m) / SR / 0.22)
    x = x[:N] + 0.16 * fftconvolve(x[:N], ir / np.sqrt((ir ** 2).sum()))[:N]
    f = int(1.5 * SR)
    x[-f:] *= np.linspace(1, 0, f)
    x[:800] *= np.linspace(0, 1, 800)
    return (np.tanh(x * 0.09 / np.sqrt((x ** 2).mean())) * 32000).clip(-32767, 32767).astype("<i2")


def una(arg):
    datos, i, modelo = arg
    import lameenc
    from jazzloop.generate import truncate_eos
    from jazzloop.tokenizer import require_tok
    tok = require_tok(str(datos / "data/tokenizer/tsd10ms.json"))
    prompt = np.load(datos / "data/prompts/test_prompts.npz")["prompts"][i]
    ids = np.load(datos / f"results/gen/{modelo}/ids.npz")["ids"][i, 0]
    ids = np.concatenate([prompt, np.asarray(truncate_eos(ids, tok.eos)[0])])
    todas, _, (_, _, corte) = tok._scan(ids, len(prompt))
    t0 = corte / 100 - PRE
    notas = [(round(q["onset"] / 100 - t0, 2), round(min(q["dur"] / 100, LEN), 2), int(q["pitch"]), int(q["vel"]))
             for q in todas if 0 <= q["onset"] / 100 - t0 < LEN - 0.05]
    e = lameenc.Encoder()
    e.set_bit_rate(KBPS), e.set_in_sample_rate(SR), e.set_channels(1), e.set_quality(2)
    (RAIZ / "audio" / f"p{i:03d}_{modelo}.mp3").write_bytes(bytes(e.encode(mezcla(notas).tobytes()) + e.flush()))
    return f"p{i:03d}_{modelo}", notas


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--datos", type=Path, default=RAIZ / "experimento")
    ap.add_argument("--lameenc", type=Path)
    a = ap.parse_args()
    if a.lameenc:
        sys.path.append(str(a.lameenc.resolve()))
    tareas = [(a.datos.resolve(), i, m) for i in FRAGMENTOS for m in MODELOS]
    with ProcessPoolExecutor(6) as ex:
        res = dict(ex.map(una, tareas))
    (RAIZ / "audio" / "notas.json").write_text(json.dumps(res, separators=(",", ":")))
    print({k: len(v) for k, v in res.items()})
