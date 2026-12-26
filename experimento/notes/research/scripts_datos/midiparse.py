"""Minimal pure-Python Standard MIDI File parser (read-only, no deps)."""
import struct, bisect

def _vlq(b, i):
    v = 0
    while True:
        c = b[i]; i += 1
        v = (v << 7) | (c & 0x7F)
        if not (c & 0x80):
            return v, i

def parse(data):
    if data[:4] != b'MThd':
        raise ValueError('not a MIDI file')
    hlen = int.from_bytes(data[4:8], 'big')
    fmt, ntrks, div = struct.unpack('>HHH', data[8:14])
    if div & 0x8000:
        raise ValueError('SMPTE division unsupported')
    pos = 8 + hlen
    tracks = []
    while len(tracks) < ntrks and pos + 8 <= len(data):
        cid = data[pos:pos+4]; clen = int.from_bytes(data[pos+4:pos+8], 'big')
        body = data[pos+8:pos+8+clen]; pos += 8 + clen
        if cid != b'MTrk':
            continue
        ev = []; i = 0; tick = 0; status = None
        n = len(body)
        while i < n:
            delta, i = _vlq(body, i); tick += delta
            if i >= n: break
            b0 = body[i]
            if b0 == 0xFF:
                mtype = body[i+1]; ln, j = _vlq(body, i+2)
                ev.append((tick, 'meta', mtype, bytes(body[j:j+ln]), None)); i = j + ln
                if mtype == 0x2F: break
            elif b0 in (0xF0, 0xF7):
                ln, j = _vlq(body, i+1); i = j + ln; status = None
            else:
                if b0 & 0x80:
                    status = b0; i += 1
                if status is None:
                    raise ValueError('running status without status byte')
                typ = status & 0xF0; ch = status & 0x0F
                if typ in (0xC0, 0xD0):
                    ev.append((tick, typ, ch, body[i], None)); i += 1
                else:
                    ev.append((tick, typ, ch, body[i], body[i+1])); i += 2
        tracks.append(ev)
    return fmt, ntrks, div, tracks

class TempoMap:
    def __init__(self, div, tempo_events):
        te = sorted(tempo_events)  # (tick, us_per_beat)
        if not te or te[0][0] != 0:
            te = [(0, 500000)] + te
        self.div = div; self.ticks = []; self.secs = []; self.tempi = []
        sec = 0.0; last_tick = 0; last_tempo = te[0][1]
        for t, us in te:
            sec += (t - last_tick) * last_tempo / 1e6 / div
            self.ticks.append(t); self.secs.append(sec); self.tempi.append(us)
            last_tick = t; last_tempo = us
    def sec(self, tick):
        k = bisect.bisect_right(self.ticks, tick) - 1
        return self.secs[k] + (tick - self.ticks[k]) * self.tempi[k] / 1e6 / self.div

def notes_and_info(data):
    fmt, ntrks, div, tracks = parse(data)
    tempos = []; timesigs = []; programs = set(); cc64 = []; other_cc = {}
    for tr in tracks:
        for e in tr:
            if e[1] == 'meta':
                if e[2] == 0x51 and len(e[3]) == 3:
                    tempos.append((e[0], int.from_bytes(e[3], 'big')))
                elif e[2] == 0x58 and len(e[3]) >= 2:
                    timesigs.append((e[0], e[3][0], 2 ** e[3][1]))
            elif e[1] == 0xC0:
                programs.add((e[2], e[3]))
            elif e[1] == 0xB0:
                if e[3] == 64: cc64.append((e[0], e[2], e[4]))
                else: other_cc[e[3]] = other_cc.get(e[3], 0) + 1
    tm = TempoMap(div, tempos)
    notes = []  # (onset_s, offset_s, pitch, vel, ch)
    for tr in tracks:
        open_ = {}
        for e in tr:
            t = e[1]
            if t == 0x90 and e[4] > 0:
                open_.setdefault((e[2], e[3]), []).append((e[0], e[4]))
            elif t == 0x80 or (t == 0x90 and e[4] == 0):
                st = open_.get((e[2], e[3]))
                if st:
                    on, vel = st.pop(0)
                    notes.append((tm.sec(on), tm.sec(e[0]), e[3], vel, e[2]))
        for (ch, p), lst in open_.items():  # unterminated notes
            for on, vel in lst:
                notes.append((tm.sec(on), tm.sec(on), p, vel, ch))
    notes.sort()
    pedal = [(tm.sec(t), ch, v) for (t, ch, v) in cc64]
    info = dict(fmt=fmt, ntrks=ntrks, div=div, tempos=tempos[:5], n_tempos=len(tempos),
                timesigs=timesigs[:3], programs=sorted(programs), n_cc64=len(cc64),
                other_cc=other_cc)
    return notes, pedal, info
