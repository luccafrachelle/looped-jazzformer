"""Render a MIDI file to a WAV with FluidSynth and normalise it to -23 LUFS (PLAN §8.5, §13).

usage: render_audio.py in.mid out.wav [--sf2 tools/SalamanderGrandPiano.sf2]
                       [--fluidsynth tools/fluidsynth-env/bin/fluidsynth]

Runs ``fluidsynth -ni -R 0 -C 0 -g 0.5 -r 44100 -T wav -F out.wav <sf2> in.mid`` (reverb and chorus off), then
scales the result to -23 LUFS (ITU-R BS.1770, pyloudnorm). Output is 32-bit float WAV; if the loudness gain would
push the peak above 0.99 the clip is scaled down to peak 0.99 instead (slightly below -23 LUFS, never clipped).
Exits 1 with a message when the FluidSynth binary or the SoundFont is missing (neither is downloaded here).
"""
import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np
import pyloudnorm as pyln
from scipy.io import wavfile

ROOT = Path(__file__).resolve().parents[1]
FLUIDSYNTH = ROOT / "tools" / "fluidsynth-env" / "bin" / "fluidsynth"
SF2 = ROOT / "tools" / "SalamanderGrandPiano.sf2"
SAMPLE_RATE = 44100
TARGET_LUFS = -23.0
PEAK_CEIL = 0.99


def fluidsynth_cmd(mid, wav, fluidsynth=FLUIDSYNTH, sf2=SF2) -> list[str]:
    return [str(fluidsynth), "-ni", "-R", "0", "-C", "0", "-g", "0.5", "-r", str(SAMPLE_RATE), "-T", "wav",
            "-F", str(wav), str(sf2), str(mid)]


def read_wav_float(path) -> tuple[int, np.ndarray]:
    """WAV -> (rate, float64 array in [-1, 1], shape (n,) or (n, ch))."""
    rate, x = wavfile.read(str(path))
    if x.dtype.kind == "i":
        x = x.astype(np.float64) / np.iinfo(x.dtype).max
    elif x.dtype.kind == "u":
        x = (x.astype(np.float64) - 128.0) / 128.0
    else:
        x = x.astype(np.float64)
    return rate, x


def normalize_loudness(x: np.ndarray, rate: int, target: float = TARGET_LUFS) -> np.ndarray:
    """Scale to ``target`` LUFS; limits the gain so the peak stays <= PEAK_CEIL. Silent audio raises ValueError."""
    loud = pyln.Meter(rate).integrated_loudness(x)
    if not np.isfinite(loud):
        raise ValueError("silent audio: loudness is not defined")
    y = x * 10.0 ** ((target - loud) / 20.0)
    peak = float(np.abs(y).max())
    return y * (PEAK_CEIL / peak) if peak > PEAK_CEIL else y


def render(mid, wav, fluidsynth=FLUIDSYNTH, sf2=SF2, run=subprocess.run) -> Path:
    """MIDI -> normalised WAV. ``run`` is injectable (tests fake the FluidSynth call)."""
    mid, wav, fluidsynth, sf2 = Path(mid), Path(wav), Path(fluidsynth), Path(sf2)
    for what, p in (("FluidSynth binary", fluidsynth), ("SoundFont", sf2), ("input MIDI", mid)):
        if not p.is_file():
            raise FileNotFoundError(f"render_audio: {what} not found: {p}")
    wav.parent.mkdir(parents=True, exist_ok=True)
    run(fluidsynth_cmd(mid, wav, fluidsynth, sf2), check=True, capture_output=True)
    rate, x = read_wav_float(wav)
    wavfile.write(str(wav), rate, normalize_loudness(x, rate).astype(np.float32))
    return wav


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("mid")
    ap.add_argument("wav")
    ap.add_argument("--sf2", default=str(SF2))
    ap.add_argument("--fluidsynth", default=str(FLUIDSYNTH))
    a = ap.parse_args(argv)
    try:
        render(a.mid, a.wav, a.fluidsynth, a.sf2)
    except FileNotFoundError as e:
        print(e, file=sys.stderr)
        return 1
    except subprocess.CalledProcessError as e:
        print(f"render_audio: fluidsynth failed ({e.returncode}): {(e.stderr or b'').decode(errors='replace')[:500]}",
              file=sys.stderr)
        return 1
    print(f"render_audio: {a.mid} -> {a.wav}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
