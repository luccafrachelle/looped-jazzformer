import sys, numpy as np
from symusic import Score, Track, Note, Pedal, ControlChange, Synthesizer
sf = sys.argv[1]
synth = Synthesizer(sf, 44100, 0)
def make(pedal_mode):
    s = Score(1000)  # tpq=1000 -> at 120bpm 1 tick = 0.5 ms
    t = Track(program=0, is_drum=False)
    t.notes.append(Note(0, 400, 60, 90))  # 0.2 s note
    if pedal_mode == "pedal_obj":
        t.pedals.append(Pedal(0, 4000))  # 2 s
    if pedal_mode == "cc64":
        t.controls.append(ControlChange(0, 64, 127)); t.controls.append(ControlChange(4000, 64, 0))
    s.tracks.append(t)
    return s
for mode in ("none", "pedal_obj", "cc64"):
    a = np.asarray(synth.render(make(mode), stereo=True))
    a = a.reshape(-1) if a.ndim > 1 and min(a.shape) == 1 else a
    a = a if a.ndim == 1 else a.mean(axis=0 if a.shape[0] < a.shape[1] else 1)
    sr = 44100
    def rms(t0, t1): seg = a[int(t0*sr):int(t1*sr)]; return float(np.sqrt(np.mean(seg**2))) if len(seg) else 0.0
    print(f"{mode:10s} len_s={len(a)/sr:.2f} rms[0-0.2s]={rms(0,0.2):.4f} rms[0.5-1.5s]={rms(0.5,1.5):.5f}")
