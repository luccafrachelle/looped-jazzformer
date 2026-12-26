import sys, collections
from ariautils.midi import MidiDict
from ariautils.tokenizer import AbsTokenizer, RelTokenizer

for path in sys.argv[1:]:
    md = MidiDict.from_midi(path)
    n_notes = len(md.note_msgs)
    print("FILE", path, "notes", n_notes, "pedal msgs", len(md.pedal_msgs), "ticks_per_beat", md.ticks_per_beat, "tempo msgs", md.tempo_msgs[:2])
    for cls in (AbsTokenizer, RelTokenizer):
        tok = cls()
        seq = tok.tokenize(md)
        types = collections.Counter()
        for t in seq:
            if isinstance(t, tuple):
                types[t[0] if t[0] in ("onset","dur","wait","prefix","drum") else "note(inst,pitch,vel)"] += 1
            else:
                types[t] += 1
        print(f"  {cls.__name__}: vocab_size={tok.vocab_size} seq_len={len(seq)} tokens/note={len(seq)/n_notes:.3f}")
        print("    token type counts:", dict(types))
        print("    first 16 tokens:", seq[:16])
        # roundtrip
        md2 = tok.detokenize(seq)
        print("    roundtrip notes:", len(md2.note_msgs))
