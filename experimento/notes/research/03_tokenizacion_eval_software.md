2026-12-10 — Fuente: agente de investigación (tokenización, evaluación, software)

# Research report: tokenization, evaluation and software (planning only, nothing implemented)

**Where the numbers come from.** "Measured" means I ran it myself. I used scratch venvs under `/tmp/claude-1002/-home-lfrachelle/21110223-f54f-40f3-b71a-e78b84d16a47/scratchpad/research_tok/` with miditok 3.1.1, symusic 0.6.0 and ariautils @7c81575. The data was the PiJAMA Kong-transcription MIDI (36 MB zip from Zenodo, CC-BY-NC, extracted in `pijama_dl/extracted`) plus two aria-utils test MIDIs. The scripts are in `/tmp/claude-1002/-home-lfrachelle/21110223-f54f-40f3-b71a-e78b84d16a47/scratchpad/research_tok/scripts/`. The recommended tokenizer is saved at `/tmp/claude-1002/-home-lfrachelle/21110223-f54f-40f3-b71a-e78b84d16a47/scratchpad/research_tok/tsd10ms_recommended.json`. Nothing was installed system-wide. Every other claim has a URL.

## 1. The late-2025 study and the Aria numbers

**The study is arXiv:2511.07268**, Lehmkuhl et al., "Generating Piano Music with Transformers: A Comparative Study of Scale, Data, and Metrics". It appeared at the NeurIPS 2025 AI-for-Music workshop; v2 is dated 4 Jan 2026. Paper: https://arxiv.org/abs/2511.07268. Code: https://github.com/kaanozaltan/piano-transformer.

- **Tokenization.** MidiTok REMI with 485 base tokens, extended by BPE to a 30K vocabulary. The repo config (`src/piano_transformer/tokenizer.py`) uses:
  - pitch range 21–109;
  - `beat_res={(0,1):12,(1,4):8,(4,12):4}`;
  - chords, rests, 32 tempo bins and time signatures switched on;
  - sustain-pedal tokens;
  - 32 velocity bins.
- **Models.** Mistral-style (RoPE, sliding window) at four sizes: 62M = 8 layers × 512, 155M = 12 × 768, 439M = 24 × 1024, 950M = 36 × 1280. Learning rate 1e-4, about 128 × 1024 tokens per step, 225 epochs on MAESTRO (`models/*/train.py`).
- **Context.** 1024 tokens, which the paper says is about 1–2 minutes of music.
- **Size vs. data (MAESTRO, 200 h; 62M / 155M / 439M / 950M):**

  | Metric | 62M | 155M | 439M | 950M |
  |---|---|---|---|---|
  | PPL | 53.7 | 21.3 | 4.8 | 2.8 |
  | FMD | 210.0 | 187.5 | 176.4 | 176.8 |
  | OA | 62.9% | 68.5% | 71.6% | 68.3% |
  | Mean Likert | 2.84 | 2.86 | 3.22 | 3.17 |

  Quality grows with size despite overfitting. The 950M model is no better than the 439M one, and PPL stops tracking the human ranking. The paper says the overfitting trade-off was "less pronounced" on Aria-MIDI.
- **Pretraining and fine-tuning (155M).** Three variants were compared: MAESTRO-only, Aria-pretrained with partial fine-tuning (first 8 blocks frozen), and Aria-pretrained with full fine-tuning.

  | Metric | MAESTRO-only | Partial FT | Full FT |
  |---|---|---|---|
  | Likert | 2.85 | 3.09 | 3.25 |
  | KLD | 0.38 | 0.34 | 0.30 |
  | OA | 68.5% | 70.9% | 72.4% |
  | FMD | 187.5 | 193.5 | 187.3 |

  Full fine-tuning is best. Genre tokens had only a minor effect.
- **Evaluation used.**
  - PPL.
  - FMD via the `frechet-music-distance` package with CLaMP 2 and the MLE estimator (`utils/metrics.py`).
  - mgeval KLD and OA.
  - Five raters on a Likert scale (pleasingness, authenticity, novelty).
  - A Turing-style test: 61.2% accuracy excluding "unsure" answers.
- **Inconsistencies.** The abstract says 80K files but the text says a 100K-file subset. The repo's 155M-Aria script loads 31,000 "classical" files, while the paper says the subset is multi-genre.

**Aria** (https://arxiv.org/abs/2506.23869, ISMIR 2025; config at https://github.com/EleutherAI/aria/blob/main/config/models/medium.json):
- Architecture: about 650M parameters; d_model 1536, 16 layers, 24 heads, FF×4, context 8192, vocab 17,727.
- Data and schedule: 820,944 files (60,473 h), 75 epochs, AdamW at 3e-4 with 1000 warmup steps and linear decay to 10%.
- Compute: 8×H100 for 9 days, 16 sequences per GPU (about 1.05M tokens per step).
- Augmentation: transpose ±5, tempo ±20%, velocity ±10.
- Generative fine-tuning: one epoch on cleaner data, with a `<D>` token inserted about 100 tokens before the end.
- Listening test: 46 musically trained participants, pairwise A/B, 15 s prompt followed by a 45 s continuation, 5 prompts × 8 continuations, two-sided binomial test. Results: 38-0-6 against AMT (p = 9.4e-7) and 15-9-17 against ground truth (p = 0.86).
- Total tokens seen is not reported. My estimate is about 6B tokens per epoch, so about 0.4T in total (UNVERIFIED; it is consistent with roughly 28% MFU).

**Aria-MIDI** (https://arxiv.org/abs/2504.15071; https://huggingface.co/datasets/loubb/aria-midi):
- 1,186,253 files, 100,629 h. Aria-AMT note F1 on MAESTRO: 97.63 (onset), 90.50 (with offset), 89.45 (with velocity).
- Subsets: Pruned (820,944 files, 5.4 GB tgz; the card recommends it for generative pretraining) and Deduped (371,053 files, 2.0 GB).
- License: CC-BY-NC-SA 4.0.
- Deduped is roughly 22–24k h (UNVERIFIED; I scaled from archive sizes).

## 2. Tokenization

**Data facts (measured).**
- **PiJAMA-Kong** (https://zenodo.org/records/8354955):
  - Size: 2,777 files, 220.9 h, 7.13M notes.
  - Density: 8.97 notes/s overall; per file, median 8.76, p90 13.6, p99 19.1.
  - Format: every file has one track, 384 ticks per quarter (tpq) and a single 120 BPM tempo. Onsets and velocities are continuous.
  - Pedal and chords: 1.13M CC64 messages; 49% of inter-onset intervals are under 30 ms, because chord notes are spread by 1–3 ms.
  - Durations are already largely pedal-extended (https://transactions.ismir.net/articles/10.5334/tismir.162). Folding the pedal anyway changes 18% of notes, by a median of +0.81 s.
- **Aria-AMT sample:** 500 tpq at 120 BPM (1 tick = 1 ms), all onsets and durations on a 10 ms grid, velocities in multiples of 5.

**Measured on 150 PiJAMA files** (onset round-trip error is mean / p95):

| Scheme | Vocab | Tok/note | Tok/hour | Onset err (ms) |
|---|---|---|---|---|
| Aria AbsTokenizer | 17,727 | 3.02 | 98k | 10 ms grid |
| Aria RelTokenizer | 17,733 | 2.69 | 87k | 10 ms grid |
| TSD, default `beat_res` | 324 | 3.56 | 115k | 15.7 / 30.0 |
| **TSD, `beat_res={(0,4):50,(4,12):10}`** | 747 | **3.73** | 121k | 3.0 / 4.8 |
| …plus Pedal/PedalOff tokens | 749 | 4.03 | 131k | same |
| REMI 48 positions/beat, no TimeSig | 668 | 3.78 | 123k | 2.6 / 5.2 |
| MIDILike, 10 ms | 618 | 4.36 | 142k | 3.0 / 4.8 |
| PerTok (30 microtiming bins) | 241 | 4.43 | 144k | 2.1 / 4.2 |
| Music Transformer encoding (my counter) | 388 | 4.09 | 133k | 10 ms grid |
| AMT arrival triplets (no velocity) | 27,512 | 3.00 | 97k | 10 ms grid |

CPWord and Octuple give 1.67 and 0.37 compound tokens per note on the Aria sample. They need multi-embedding heads, which leaves no separate positions per token type.

**MidiTok 3.1.1** (2026-11-25, https://pypi.org/project/miditok/):
- **Recent changes.** 3.1.0 (2026-09-30) added control-change and key-signature tokens and the BEAT tokenizer, and turned time signatures **on by default**. 3.1.1 caps symusic below 0.7 (https://github.com/Natooz/MidiTok/releases).
- **Config fields:** `beat_res`, `num_velocities`, `use_sustain_pedals` / `sustain_pedal_duration`, `use_chords` / `chord_maps`, `use_tempos`, `use_time_signatures`, `remove_duplicated_notes`, `encode_ids_split` (https://miditok.readthedocs.io/en/latest/configuration.html).
- **BPE/Unigram training:** `tok.train(vocab_size, model="BPE"|"Unigram"|"WordPiece", files_paths=…)`, built on Hugging Face tokenizers (https://miditok.readthedocs.io/en/latest/train.html).
  - Measured on TSD-10ms: a 2k vocab gives 2.64 tok/note (1.41×), 8k gives 2.12 (1.76×).
  - Training took about 8 s on 400 files.
- **Data utilities:** `split_files_for_training(files_paths, tokenizer, save_dir, max_seq_len, num_overlap_bars=1, …)` splits only at bars. There are also `DatasetMIDI`, `DatasetJSON` and `DataCollator` (https://miditok.readthedocs.io/en/latest/pytorch_data.html).
- **symusic speed (measured):** parsing 200 PiJAMA files took 0.02 s, against 2.54 s for mido and 3.87 s for pretty_midi.

**MidiTok pitfalls on beat-less performance MIDI** (measured unless a link is given):
1. **Time is counted in beats.** This works only because both corpora are fixed at 120 BPM (one beat = 500 ms). Any file with another tempo must be normalized first.
2. **The default `beat_res` is too coarse.** It is a 62.5 ms grid, giving 15.7 ms mean onset error.
3. **Default time signatures add tokens.** REMI gets one TimeSig token per bar (185 in a 6-minute file). REMI bars and positions, and PerTok's Bar and microtiming tokens, are measured against a fictitious grid of 2-second "bars".
4. **Octuple silently drops notes.** Its default `max_bar_embedding=60` kept only 885 of 2,366 notes.
5. **Structured drifts.** It showed 100 ms mean onset error.
6. **Simultaneous notes keep input order, not pitch order.** With Kong's 1–3 ms chord spread, within-chord order is noise, so sort after quantizing.
7. **32 velocity bins misfit Aria's velocity grid.** Aria-AMT velocities come in steps of 5, so only 25 of the 32 bins are ever used in pretraining. With `num_velocities=25` the mapping is 1:1.
8. **TimeShift and Duration cap at 6 s.** Longer gaps become chained TimeShift tokens and round-trip exactly; durations longer than 6 s are clipped (0.08% of PiJAMA notes).
9. **The split cache is not stable.** The cache file name uses Python's salted `hash()` (`miditok/utils/split.py`), so files are re-split on every run.

**Evidence on how to encode time.**
- Fradet et al. (https://arxiv.org/abs/2310.08497) found TimeShift + Duration best for autoregressive generation.
- AMT found absolute arrival time better than interarrival time: 80.4 vs 85.9 bits/s (https://arxiv.org/abs/2306.08620).
- Aria argues that absolute onsets avoid the drift that comes from summing time shifts.
- PerTok (https://arxiv.org/abs/2410.02060) targets quantized loops.
- BEAT (https://arxiv.org/abs/2604.19532) uses 4 steps per beat and no pedals, so it is unsuitable here.

**Aria tokenizer** (https://github.com/EleutherAI/aria-utils, `absolute.py` and `config.json`):
- Each note is three tokens: `[instrument, pitch, velocity]`, then `[onset in ms within the current 5 s segment]`, then `[duration in ms]`. Time steps are 10 ms.
- Onsets have 500 tokens (0–4,990 ms). Durations have 501 tokens (0–5,000 ms), so longer notes are clipped at 5 s.
- Velocity step is 10, giving 12 bins in use.
- A `<T>` token marks each 5 s segment.
- Sustain pedal is folded into durations (`include_pedal=false`).
- Vocab is 17,727. A piano-only version would be about 2.7k.
- Not on PyPI; its only dependency is mido.

**Music Transformer encoding** (https://arxiv.org/abs/1809.04281):
- Vocab of 388: 128 NOTE_ON, 128 NOTE_OFF, 100 TIME_SHIFT (10 ms up to 1 s) and 32 VELOCITY.
- Sustain (CC64 ≥ 64) extends a note until the pedal is released or the same pitch is struck again.

**AMT** (https://github.com/jthickstun/anticipation/blob/main/anticipation/config.py):
- Each note is a triplet: time (10,000 values covering 100 s), duration (1,000 values covering 10 s), and note (16,512 instrument × pitch values).
- There is no velocity.

**Recommendation:** TSD at 10 ms resolution (exact config below).

**Token budget for dense jazz piano:**
- PiJAMA average: 3.73 tok/note, about 33.6 tokens/s (121k/hour).
- Dense files: about 183k tokens/hour at p90 density and 256k at p99.
- Whole corpora: PiJAMA is about 26.7M tokens; Aria-MIDI Deduped is about 2–3B (UNVERIFIED).
- A 2048-token context is about 61 s on average, roughly one chorus.

## 3. Evaluation

**FMD** (https://arxiv.org/abs/2412.07948; package `frechet-music-distance` 1.0.0, repo idle since Feb 2025: https://github.com/jryban/frechet-music-distance):
- Embeddings: CLaMP 2 (default) or CLaMP 1. Estimators: MLE, bootstrap, OAS, shrinkage, Ledoit-Wolf. Also offers FMD-Inf (`min_n=500`) and per-song FMD.
- Performance MIDI is accepted. Files are read with mido into "MTF", which writes every message as text, including ticks-per-beat, delta ticks, velocity and CC64.
- No length truncation. Inputs are 512 patches of 64 characters; longer files are split into chunks and the embeddings are length-weighted and averaged (`clamp2_extractor.py`). Embeddings are 768-d.
- The checkpoint is 4.45 GB (https://huggingface.co/sander-wood/clamp2).
- Caveats:
  - CLaMP 2 saw only about 0.2M native MIDI files versus 1.3M converted from scores, and its authors acknowledge "limited performance MIDI data" in pretraining (https://arxiv.org/abs/2410.13267).
  - FMD is insensitive to velocity.
  - Small formatting differences shift FMD scores.
  - GPU cost is UNVERIFIED but likely minutes per 1k files; mido parsing takes about 13 ms per file (measured).

**CLaMP 3** (https://github.com/sanderwood/clamp3): reads MTF (up to 512 MIDI messages), ABC, and audio via MERT. Use the "c2" variant for symbolic input. Weights are 2.5 GB. It is not wired into the FMD package, so a custom extractor would be needed.

**mgeval** (https://github.com/RichardYang40148/mgeval; paper postprint: https://musicinformatics.gatech.edu/wp-content_nondefault/uploads/2018/11/postprint.pdf):
- Nine features: pitch count, pitch-class histogram, pitch-class transition matrix, range, average interval, note count, inter-onset interval in seconds, and note-length histogram and transition matrix (bar-relative).
- Procedure: intra-set and inter-set distances, smoothed with kernel density estimation, compared by overlapping area (OA) and KL divergence.
- It depends on Python-2-era python-midi. The piano-transformer repo vendors a Python 3 copy, which I did not run.

**MusPy** 0.5.0 (2022, unmaintained; https://muspy.readthedocs.io/en/latest/metrics.html): the entropy, scale-consistency and polyphony metrics need nothing extra. `groove_consistency` and `empty_measure_rate` need `measure_resolution` and a constant time signature.

**Jazz Transformer / MusDr** (https://arxiv.org/abs/2008.01307, https://github.com/slSeanWU/MusDr):

| Metric | What it measures | What it needs |
|---|---|---|
| H | Entropy of the 12-bin pitch-class histogram over 1 or 4 bars | Bars |
| GS | 1 − XOR/64 between per-bar onset-position vectors | Beats and downbeats |
| CPI | Percentage of unique chord trigrams | Chord labels |
| SI | Max of the fitness scape plot over 3–8 s, 8–15 s and ≥15 s | Audio → self-similarity matrix (MATLAB SM Toolbox, or a slow Python version) |

MusDr only accepts Jazz Transformer event sequences. Real-data (WJazzD) reference values: H1 1.94, H4 2.87, GS 0.86, CPI 40.4%, SI 0.36 / 0.36 / 0.35.

**HCDF** (Harte et al. 2006, doi:10.1145/1178723.1178727):
- Method: chroma → 6-D tonal centroid → Gaussian smoothing (σ = 8 frames) → distance between frames t−1 and t+1.
- On MIDI: build a pianoroll chroma and pass it to `librosa.feature.tonnetz(chroma=…)` (https://github.com/librosa/librosa/blob/main/librosa/feature/spectral.py).
- It gives a harmonic-rhythm measure with no labels and no beats.

**Tokenization-invariant likelihood.**
- Bits per second = total test log-loss divided by seconds of music (AMT appendix F); bits per note is analogous.
- Decompose by token type, as AMT does: ppl(time) 1.59, ppl(duration) 3.90, ppl(note) 2.40.
- Compare tokenizers only at equal quantization.
- Baseline: PiJAMA's Music Transformer reached −1.884 nats/token, which is about 11.1 bits/note or 100 bits/s using my count of 4.09 tok/note (UNVERIFIED conversion).

**Listening tests.**
- **Aria:** described in section 1.
- **AMT:** MTurk, pairs of 20 s clips, 3 raters per pair, 1,500 judgments, Wilcoxon signed-rank test.
- **Jazz Transformer:** 59 subjects, four one-minute pieces, 5-point Likert, one-tailed Z-tests.
- **Poltronieri et al. 2026** (https://arxiv.org/abs/2610.34247): 16 Gold-MSI-screened participants × 30 pairs = 960 judgments; same-prompt pairs; Bradley–Terry scores with uncertainty.
- **Lerch et al. survey** (https://arxiv.org/abs/2506.05104): there is no standard protocol; Turing tests conflate "indistinguishable" with "good"; MUSHRA needs fewer participants than MOS.

**Data leakage.** When versions of a test work appear in training, per-group NLL drops by up to 30.16% (https://arxiv.org/abs/2611.28765). Split by composition.

## 4. Chord and beat labels

**Chords without beats.** Template matching on MIDI chroma with HMM/Viterbi smoothing, scored with `mir_eval.chord`. Accuracy on jazz is UNVERIFIED. The learned symbolic models need beats:
- BACHI (https://arxiv.org/abs/2510.06528): full-chord accuracy 82.4% on POP909-CL and 68.1% on classical; input is 12 frames per beat.
- chorder (https://github.com/joshuachang2311/chorder): works per beat.

**MIDI beat tracking** (beat / downbeat F1, from https://arxiv.org/abs/2507.00466):

| Method | A-MAPS | ASAP | Leduc (jazz guitar) |
|---|---|---|---|
| PM2S | 83.9 / 68.9 | 83.0 / 14.1 | 41.1 / 28.9 |
| Murgul & Heizmann transformer (no code release stated) | 98.0 / 76.6 | 78.1 / 27.8 | 57.7 / 29.8 |
| Beat This! (audio-based, on ASAP) | – | 76.3 / 61.2 | – |

- PM2S is MIT-licensed and was tested on PyTorch 1.12 (https://github.com/cheriell/PM2S).
- Beat This! (`pip install beat-this`, version 1.1.0; https://github.com/CPJKU/beat_this) can run on audio rendered from the MIDI.
- madmom 0.16.1 is source-only, so it needs a C compiler.

Expect noisy beat and chord labels on jazz transcriptions; keep any metric that depends on them secondary.

## 5. Software

**PyTorch.**
- 2.15.0 (2026-10-28) is current. The default PyPI wheel is CUDA 13.2 (cuDNN 9.26.0.51); a cu134 build is also published.
- Architectures include Blackwell 12.0 (SASS only). It needs NVIDIA driver ≥ 580; this machine has 595.91.07. Python 3.11–3.15. It bundles Triton 3.9.0.
- 2.15 fixes compiled-dropout masks that were correlated in 2.13–2.14, and a mem-efficient-attention NaN at head dimension ≥ 256 on consumer Blackwell.
- 2.16 is tentatively due 22 Dec 2026.
- Sources: https://github.com/pytorch/pytorch/releases/tag/v2.15.0, https://github.com/pytorch/pytorch/blob/main/RELEASE.md, https://download.pytorch.org/whl/torch/.

**SDPA on sm_120 (measured with the existing `~/.venvs/main`, torch 2.11.0+cu128, cuDNN 9.19).** Setup: batch 8, 12 heads, T = 2048, head dim 64, bf16, causal, forward + backward.

| Backend | Time |
|---|---|
| Flash | 2.95 ms |
| cuDNN | 3.22 ms |
| Mem-efficient | 6.01 ms |
| Math | 67.6 ms |

All four are numerically correct, and also at head dim 128. Torch 2.15 is not tested here (UNVERIFIED).

**torch.compile.**
- Triton 3.9 builds `driver.c` once using `$CC`, gcc or clang, plus `Python.h`, unless `triton.knobs.build.impl` is set (https://github.com/triton-lang/triton/blob/release/3.9.x/python/triton/runtime/build.py).
- The earlier bench in `/home/lfrachelle/jazz-looped/notes/bench_results_2026-12-10.jsonl` shows compile working on 2.11: +11% for the GPT and +35% for the looped model.
- Re-check the compiler workaround after any upgrade.

**Library versions on PyPI (10 Dec 2026):**

| Package | Version |
|---|---|
| miditok | 3.1.1 |
| symusic | 0.6.0 (cp312 manylinux wheels) |
| tokenizers | 0.23.3 |
| mido | 1.3.3 |
| pretty_midi | 0.2.11.post0 |
| muspy | 0.5.0 |
| frechet-music-distance | 1.0.0 |
| beat-this | 1.1.0 |
| mir_eval | 0.8.2 |
| librosa | 1.0.1 |
| choix | 0.5.0 |
| pyloudnorm | 0.2.0 |
| transformers | 5.27.0 |
| ariautils | not on PyPI; use GitHub commit 7c815755c6 |

**Rendering to audio.**
- symusic's built-in synthesizer is not usable here (measured): in 0.6.0, `Synthesizer.render` raised a TypeError; 0.5.9 renders but ignores the sustain pedal.
- Use FluidSynth 2.6.3 from conda-forge, which installs without root via micromamba.
- SoundFont: Salamander Grand Piano SF2 V3+20200602, CC BY 3.0, 16 velocity layers, 296 MiB (https://freepats.zenvoid.org/Piano/SalamanderGrandPiano/SalamanderGrandPiano-SF2-V3+20200602.tar.xz).
- Command (flags from https://www.fluidsynth.org/wiki/UserManual/; the .sf2 file name inside the tarball is UNVERIFIED):
  ```
  fluidsynth -ni -R 0 -C 0 -g 0.5 -r 44100 -T wav -F out.wav Salamander.sf2 in.mid
  ```
- Pianoteq (what Aria used) is commercial. The trial silences 8 notes and stops after 20 minutes (https://www.modartt.com/try).

## Recommendations

**1. Tokenizer: MidiTok TSD, no BPE in the main runs.** BPE merges token types, which breaks the per-type analysis; keep it as an ablation.
```python
TokenizerConfig(pitch_range=(21,108), beat_res={(0,4):50,(4,12):10}, num_velocities=25,
  special_tokens=["PAD","BOS","EOS"], use_velocities=True, use_time_signatures=False,
  use_tempos=False, use_sustain_pedals=False, use_chords=False, use_rests=False,
  use_programs=False, use_pitchdrum_tokens=False, remove_duplicated_notes=True,
  encode_ids_split="no")
```
- **Vocab is 676:** 88 Pitch, 25 Velocity, 280 TimeShift, 280 Duration, 3 specials. Resolution is 10 ms up to 2 s and 50 ms from 2 to 6 s. Round-trip on the Aria sample is exact.
- **Token mix on PiJAMA:** TimeShift about 20%; Pitch, Velocity and Duration about 27% each.
- **Preprocessing:**
  1. Merge to one track.
  2. Convert to seconds.
  3. Fold CC64 into durations (Music Transformer rule).
  4. Quantize onsets to 10 ms.
  5. Sort by (onset, pitch).
  6. Write at 120 BPM.
- **Per-type analysis:** attribute each position's iteration count to the type of the token being *predicted*. The step after a Duration token, choosing TimeShift vs. Pitch, is the "chord continues vs. time advances" decision.
- **Optional ablation:** an Aria-style absolute onset with a separate velocity token, about 4 tok/note.

**2. Data pipeline.**
- Pre-tokenize into a uint16 memmap.
- Train on random 2048-token windows, or 4096 if long-range structure matters.
- Split PiJAMA by composition and deduplicate it against Aria-MIDI.

**3. Metric suite.**
- **Likelihood:** bits/note and bits/s, broken down by token type. Needs nothing extra.
- **FMD with CLaMP 2** (MLE and shrinkage estimators): at least 500 equal-length samples. Run reference and generated MIDI through the same tokenize-and-detokenize export, and use a separate venv.
- **Feature OA/KLD in seconds:** pitch-class histogram, intervals, IOI, durations, velocity, notes/s, polyphony. Use 2 s and 8 s pitch-class entropy windows, plus the HCDF change rate. None of these need labels.
- **GS and CPI:** secondary only, because they need beat tracking and chord estimation.
- **Listening test:** 20–40 musically trained raters (Gold-MSI); same-prompt pairs, 15 s prompt plus 30–45 s continuation; at least 5–8 prompts × 4–8 continuations. Render everything with FluidSynth + Salamander and loudness-normalize with pyloudnorm. Analyse with Bradley–Terry (choix) using bootstrap confidence intervals, and binomial tests with Holm correction.

**4. Versions to pin.**
- torch 2.15.0 (cu132) after a short re-benchmark; if that fails, the validated 2.11.0+cu128. Do not upgrade to 2.16 mid-project.
- miditok 3.1.1, symusic 0.6.0, tokenizers 0.23.3, mido 1.3.3.
- ariautils pinned to commit 7c815755c6.
- frechet-music-distance 1.0.0 in its own venv.

## Risks / unknowns

- **Contamination.** Aria-MIDI was crawled from the web and may contain the same recordings as PiJAMA, and PiJAMA itself repeats jazz standards across pianists.
- **Transcriber mismatch.** Aria-AMT outputs 10 ms timing and velocities in steps of 5; Kong output is continuous.
- **FMD reliability.** CLaMP 2 had little performance MIDI in pretraining, FMD ignores velocity and is sensitive to formatting, and compatibility with transformers 5.x is UNVERIFIED.
- **Beat and chord labels.** Their accuracy on jazz is unknown.
- **Software not checked locally.** torch 2.15, Triton 3.9 and the compile workaround on this machine are UNVERIFIED.
- **Estimates.** Aria-MIDI Deduped hours and token counts, Aria's total tokens, and the PiJAMA bits/note baseline are all my estimates.
- **Dense passages.** p99-density files reach about 71 tokens/s, so a 2048-token context covers only about 29 s of them.

## Aclaración pedal

**Pregunta.** Aria-AMT ya trae duraciones sostenidas, y PiJAMA-Kong trae además CC64 aparte. Si el corpus mezcla Aria (preentrenamiento) con Kong (fine-tune), ¿conviene plegar CC64 solo en Kong, no plegarlo en ninguno o usar tokens de pedal?

**Recomendación.** Plegar CC64 en **todos** los corpus con la misma función y después descartar CC64. La función es la regla de Music Transformer: la nota suena hasta que se suelta el pedal o hasta el siguiente ataque del mismo tono. No usar tokens de pedal en las corridas principales.
- En Aria el plegado casi no cambia nada: alarga el 1.4 % de las notas. En la práctica equivale a "plegar Kong", pero aplicado igual en todas partes.
- Confirma el paso 3 del preprocesamiento de la Recomendación 1 ("Fold CC64 into durations"), con dos precisiones: se aplica también a Aria-MIDI, y después de plegar se borra CC64.
- Coincido con el agente de datos en el diagnóstico: Aria ya trae duraciones sostenidas. No coincido en la conclusión práctica ("no re-extender"). Como volver a plegar Aria es casi idempotente, aplicar el mismo plegado a todo es seguro, y es la opción que más acerca Kong a Aria.

**Qué medí.** Script `scripts/pedal_compare.py` (nuevo; el comando está en Artefactos), con symusic 0.6.0. Los intervalos de pedal se reconstruyen desde CC64 crudo (valor ≥ 64 = abajo). Corpus medidos:
- 800 archivos Aria aleatorios y 600 Aria jazz. Son las muestras `aria_rows_random` y `aria_rows_jazz` del agente de datos, sacadas del espejo `darinchau/aria-midi-v1-pruned-ext`.
- Las 2,777 pistas de PiJAMA-Kong y las 2,777 de PiJAMA-Hawthorne.
- Para calibrar cómo se ven las duraciones crudas (la nota termina al soltar la tecla): 1 MIDI real de MAESTRO (asset de aria-utils) y 5 MIDI grabados en teclado de Doug McKenzie.

| Corpus | Notas | Offsets a ≤12 ms de una liberación de pedal (azar) | Duración mediana, nota atacada con pedal vs sin | Notas que el plegado alarga >10 ms / >50 ms / >0.5 s | Duración p50 · p99 · % >6 s: tal cual → plegada |
|---|---|---|---|---|---|
| Aria aleatorio (800) | 1,503,297 | 43.0 % (1.4 %) | 0.610 vs 0.190 s | 1.4 / 1.4 / 1.1 % | 0.480 · 5.00 s · 0.10 % → 0.480 · 5.79 s · 0.93 % |
| Aria jazz (600) | 1,158,446 | 41.9 % (1.6 %) | 0.580 vs 0.180 s | 0.9 / 0.9 / 0.7 % | 0.380 · 4.83 s · 0.01 % → 0.380 · 4.89 s · 0.52 % |
| PiJAMA-Kong (2,777) | 7,128,802 | 24.9 % (1.7 %); a ≤50 ms: 37.0 % (7.2 %) | 0.477 vs 0.156 s | 14.1 / 3.9 / 1.6 % | 0.264 · 3.51 s · 0.08 % → 0.277 · 4.03 s · 0.42 % |
| MAESTRO real (1) | 1,379 | 0.4 % (1.6 %) | 0.076 vs 0.071 s | 89.3 / 88.0 / 49.0 % | 0.075 · 2.25 s · 0 → 0.609 · 2.92 s · 0 |
| Teclado McKenzie (5) | 7,970 | 1.6 % (2.3 %) | 0.154 vs 0.194 s | 54.4 / 51.1 / 8.2 % | 0.192 · 1.38 s · 0 → 0.317 · 2.15 s · 0.19 % |

Cómo leer la tabla:
1. **Los dos transcriptores ya entregan duraciones sostenidas.** Aria también trae CC64 (en 792 de 800 archivos), igual que Kong (2,774 de 2,777).
   - En ambos, entre el 25 y el 43 % de los offsets caen sobre una liberación de pedal, contra 1.4–1.7 % por azar.
   - Las notas atacadas con el pedal abajo duran unas 3 veces más que las otras.
   - En las grabaciones reales de teclas (MAESTRO, McKenzie) pasa lo contrario: la alineación queda al nivel del azar o por debajo, y plegar alarga entre el 54 y el 89 % de las notas.
2. **Aria-AMT ya cumple la regla casi exactamente.**
   - El plegado alarga solo el 1.4 % (aleatorio) y el 0.9 % (jazz) de las notas.
   - El 28.8 % y el 17.3 % de los offsets caen más de 50 ms antes de una liberación, pero esas notas ya terminan en un nuevo ataque del mismo tono, que la regla respeta.
   - El único efecto visible está en la cola: las notas de más de 6 s pasan de 0.10 % a 0.93 %. Entre el 46 y el 54 % de las extensiones de más de 0.5 s vienen de pulsaciones de pedal de más de 10 s; ninguna viene de un pedal que queda abierto al final (`pedal_extra.py`). El tope de 6 s del token Duration en TSD las recorta.
3. **Kong cumple la regla de forma más laxa.** Quizá porque notas y pedal salen de modelos separados (inferencia mía, UNVERIFIED).
   - El plegado alarga el 14.1 % de las notas, pero casi tres cuartos de esos cambios son de 10 a 50 ms: solo el 3.9 % de las notas se alarga más de 50 ms y el 1.6 % más de 0.5 s.
   - Entre las notas alargadas, la extensión mediana es +0.01 s y el p90 +0.60 s.
   - Después de plegar, los offsets a ≤12 ms de una liberación suben del 24.9 % al 30.6 %.
4. **Brecha de dominio en el token Duration.** Divergencia de Jensen–Shannon en bits, calculada sobre las 280 casillas Duration del TSD recomendado (10 ms hasta 2 s, 50 ms hasta 6 s):

   | Comparación | Ninguno plegado | Solo Kong plegado | Ambos plegados | Ambos plegados, sin plegar pulsaciones >10 s |
   |---|---|---|---|---|
   | Kong vs Aria jazz | 0.0376 | 0.0326 | **0.0261** | 0.0274 |
   | Kong vs Aria aleatorio | 0.0604 | 0.0539 | **0.0476** | 0.0494 |
   | Referencia: Aria jazz vs Aria aleatorio | 0.0097 | — | 0.0095 | 0.0095 |

   - Plegar ambos baja la divergencia un 31 % frente a Aria jazz y un 21 % frente a Aria aleatorio, comparado con no plegar ninguno. Plegar solo Kong queda a mitad de camino.
   - La brecha que queda no depende del pedal y ninguna opción la cierra. Kong tiene duraciones más cortas (mediana 0.264 s frente a 0.380 s en Aria jazz) y detecta menos pedal (abajo el 52.6 % del tiempo frente al 61.2 %).
   - Variante opcional: no plegar dentro de pulsaciones de más de 10 s (`--max-press 10`). Deja las notas de más de 6 s en aproximadamente la mitad (Aria aleatorio 0.43 %, Aria jazz 0.25 %, Kong 0.24 %) y sube la divergencia muy poco (0.0274 y 0.0494).
5. **Tokens de pedal: no para las corridas principales.**
   - Cuestan +0.30 tok/nota en Kong (3.73 → 4.03) y +0.32–0.34 en Aria (3.81 → 4.13 y 3.82 → 4.16). Son secuencias un 8–9 % más largas para una información que las duraciones ya llevan.
   - Además, el pedal transcrito difiere entre transcriptores. Aria jazz: abajo el 61.2 % del tiempo, 38.7 pulsaciones/min, pulsación mediana de 0.64 s. Kong: 52.6 %, 43.0/min, 0.47 s. Sería un segundo canal de brecha de dominio.
   - Si se prueban como ablación, aplicarlos igual en ambos corpus y sin plegar.
6. **Es lo mismo que hace Aria.** El `AbsTokenizer` de aria-utils (config `"include_pedal": false`) pliega el pedal al tokenizar: `if pedal_start < _end_tick < pedal_end: _end_tick = pedal_end` (https://github.com/EleutherAI/aria-utils/blob/7c815755c6889a784b6a1b3343e9e8daa3e7d128/ariautils/tokenizer/absolute.py). O sea, el modelo Aria se preentrenó con "Aria-AMT + plegado".
   - Esa versión no corta la nota en un nuevo ataque del mismo tono. La regla MT completa, con ese corte, es `fold()` en `pedal_compare.py`, equivalente a `fold_pedal()` en `recommended_cfg.py`.
7. **Hawthorne.** No tiene CC64, así que plegar no le cambia nada.
   - Sus duraciones están en una rejilla de cuadros de unos 32 ms: el 64.9 % cae a ≤1 ms de un múltiplo de 32 ms, contra 6.3 % por azar y 6.0 % en Kong.
   - Por eso su divergencia frente a Aria es 0.44 bits. Mezclarlo con Aria sería mucho peor que usar Kong, lo que apoya la elección de Kong del agente de datos.

**Correcciones al informe.**
- En §2, la frase "Folding the pedal anyway changes 18% of notes, by a median of +0.81 s" salía de 60 archivos, contaba los offsets que caen más de 50 ms antes de una liberación y no cortaba en el nuevo ataque del mismo tono. Con la regla completa sobre los 2,777 archivos:
  - el 17.5 % de los offsets cae más de 50 ms antes de una liberación;
  - el plegado alarga el 14.1 % de las notas más de 10 ms, el 3.9 % más de 50 ms y el 1.6 % más de 0.5 s;
  - entre las notas alargadas, la extensión mediana es +0.01 s y el p90 +0.60 s.
- "Durations are already largely pedal-extended" se mantiene, ahora cuantificado.
- El paso 3 de la Recomendación 1 se mantiene, aplicado a todos los corpus.
- Para FMD y la prueba de escucha, las referencias reales (PiJAMA test) tienen que pasar por el mismo pipeline que las muestras generadas: plegar, borrar CC64 y cuantizar. Es lo que ya pide la Recomendación 3.

**Implementación.** Por archivo, en segundos, antes de los pasos 4–6:
1. Unir las pistas.
2. Reconstruir los intervalos de pedal desde CC64 (≥64 = abajo). Si una pulsación sigue abierta al final, cerrarla en el último offset.
3. Aplicar `fold()` de `pedal_compare.py`.
4. Borrar CC64 y los pedales.
5. Seguir con los pasos 4–6: cuantizar a 10 ms, ordenar por (onset, pitch) y escribir a 120 BPM.

**Límites.**
- Aria se midió con 1,400 archivos (104.7 h) del espejo, no con el corpus completo.
- La calibración con MAESTRO y McKenzie usa solo 6 archivos.
- La divergencia JS es un indicador de brecha de dominio. No medí el efecto sobre la pérdida ni sobre la calidad del modelo (UNVERIFIED).

## Artefactos

Rutas: `R=/tmp/claude-1002/-home-lfrachelle/21110223-f54f-40f3-b71a-e78b84d16a47/scratchpad` y `RT=$R/research_tok`. Es scratch y puede borrarse.

**Ya copiado.** El coordinador copió `$RT/scripts/*.py` → `notes/research/scripts_tok/` y `$RT/tsd10ms_recommended.json` → `notes/research/artefactos/`. Comprobé con `cmp` que las 10 copias y el JSON son byte-idénticos.

**Falta copiar.** Estos archivos son nuevos de esta aclaración y no los copié, porque solo debía escribir este archivo:
- `$RT/scripts/pedal_compare.py` y `$RT/scripts/pedal_extra.py`;
- sus salidas `$RT/pedal_compare_out.txt`, `$RT/pedal_compare_maxpress10_out.txt` y `$RT/pedal_extra_out.txt`.

**Cómo ejecutar.**
- Todos los comandos se ejecutan desde `$RT`. Para usar las copias, cambiar `scripts/` por `/home/lfrachelle/jazz-looped/notes/research/scripts_tok/` y dar las rutas de datos como argumentos.
- Ningún script toca `sys.path`. La excepción es `pedal_extra.py`, que lee `pedal_compare.py` de su propio directorio, así que hay que copiarlos juntos.
- Todos leen datos descargados (no confiables): ejecutar siempre con `python -I`, nunca desde dentro de los directorios de datos.

### Entornos
| venv | Creación (cwd `$RT`) | Versiones |
|---|---|---|
| `venv` | `python3 -m venv venv && ./venv/bin/pip install -q "miditok==3.1.1" mido "https://github.com/EleutherAI/aria-utils/archive/refs/heads/main.zip"`; luego `./venv/bin/pip install -q pypdf` y `./venv/bin/pip install -q pretty_midi` | Python 3.12.3; miditok 3.1.1, symusic 0.6.0, tokenizers 0.23.3, numpy 2.5.5, mido 1.3.3, pypdf 7.3.1, pretty_midi 0.2.11.post0; ariautils 0.0.1 = commit `7c815755c6889a784b6a1b3343e9e8daa3e7d128` (2026-09-30). Para fijarlo, instalar desde `https://github.com/EleutherAI/aria-utils/archive/7c815755c6889a784b6a1b3343e9e8daa3e7d128.zip` (URL comprobada: HTTP 200). |
| `venv2` | `python3 -m venv venv2 && ./venv2/bin/pip install -q "symusic==0.5.9" "numpy<2.3"`; después `./venv2/bin/pip install -q "symusic==0.6.0" "numpy<2.3"` | Hoy: symusic 0.6.0, numpy 2.2.6. El resultado con 0.5.9 requiere reinstalar esa versión. |
| `/home/lfrachelle/.venvs/main` | Del usuario, solo lectura | torch 2.11.0+cu128, triton 3.6.0, cuDNN 9.19 (91900) |

### Scripts (`$RT/scripts/`)
| Script | Qué mide | Comando exacto (cwd `$RT`) | venv |
|---|---|---|---|
| `aria_tok.py` | Aria AbsTokenizer/RelTokenizer: vocabulario, longitud, tok/nota, tipos de token, notas tras ida y vuelta. Abs 17,727 y 3.033/3.019 tok/nota; Rel 17,733 y 2.827/2.956 | `./venv/bin/python -I scripts/aria_tok.py midi_samples/transcription.mid midi_samples/maestro.mid` | venv |
| `miditok_tok.py` | 11 configs MidiTok (REMI default y hi-res; TSD default, 10 ms y 10 ms+pedal; MIDILike 10 ms; Structured; PerTok con y sin position; CPWord; Octuple): vocab, tok/nota, tok/s, notas decodificadas, error de onset media/p95, histograma de tipos | `./venv/bin/python -I scripts/miditok_tok.py midi_samples/transcription.mid midi_samples/maestro.mid` | venv |
| `pijama_stats.py` | PiJAMA-Kong completo: horas, notas, percentiles de notas/s, tpq, tempo, pistas, pedales y CC64, fracción de onsets en rejilla de 10 ms, velocidades únicas, percentiles de IOI y duración | `./venv/bin/python -I scripts/pijama_stats.py pijama_dl/extracted` | venv |
| `pijama_tok.py` | Tabla de §2: tok/nota, tok/s, tok/hora y error de onset en 150 archivos PiJAMA (semilla 0), para Aria Abs/Rel y 7 configs MidiTok | `./venv/bin/python -I scripts/pijama_tok.py pijama_dl/extracted 150` | venv |
| `pijama_bpe.py` | BPE 2k y 8k sobre TSD 10 ms con `encode_ids_split="bar"`: entrena con 400 archivos (semilla 1) y mide la compresión en 100. Da 2.64 tok/nota (1.41×) y 2.12 (1.76×), las cifras del informe | `./venv/bin/python -I scripts/pijama_bpe.py pijama_dl/extracted`. La variante `"no"` (2.59 tok/nota, 1.44×; 2.09, 1.78×) sale de la versión original del bucle, `for split in ("bar", "no"):` | venv |
| `recommended_cfg.py` | Config TSD 10 ms previa (pitch 21–109, 32 velocidades → vocab 684) + `fold_pedal()`, en 150 archivos (semilla 0): 3.73 tok/nota, 33.6 tok/s, 121.0k tok/hora, proporción por tipo, mediana de duración antes/después de plegar 0.415/0.432 s (primeras 200 notas por archivo) | `./venv/bin/python -I scripts/recommended_cfg.py pijama_dl/extracted` | venv |
| `mt_encoding.py` | Codificación Music Transformer (pedal plegado, 10 ms, TIME_SHIFT ≤1 s, 32 velocidades) en 150 archivos (semilla 0): 4.09 tok/nota, 36.9 tok/s. Convierte a bits/nota y bits/s el NLP del paper de PiJAMA | `./venv/bin/python -I scripts/mt_encoding.py pijama_dl/extracted` | venv |
| `sdpa_backends.py` | SDPA FLASH/EFFICIENT/CUDNN/MATH en la RTX 5090: tiempo fwd+bwd y error máximo frente a MATH en fp32 (B8, H12, T2048, hd 64 y 128, bf16, causal) | `/home/lfrachelle/.venvs/main/bin/python -I scripts/sdpa_backends.py` | `~/.venvs/main` |
| `synth_pedal_test.py` | Sintetizador de symusic: una nota de 0.2 s sin pedal, con objeto Pedal y con CC64; mide la longitud y el RMS en 0.5–1.5 s | `./venv2/bin/python -I scripts/synth_pedal_test.py sf_dl/MuseScore_General.sf3`. Con symusic 0.5.9 renderiza pero ignora el pedal; con 0.6.0 da `TypeError` en ambos venvs | venv2 |
| `pdftext.py` | Texto de PDFs con pypdf, para buscar en los papers | `./venv/bin/python -I scripts/pdftext.py pdfs/aria_2506.23869.pdf > aria_paper.txt && ./venv/bin/python -I scripts/pdftext.py pdfs/pianostudy_2511.07268.pdf > pianostudy.txt` | venv |
| `pedal_compare.py` (**nuevo**) | Aclaración pedal: alineación offset/liberación frente al azar, duración con y sin pedal, efecto del plegado MT (con `--max-press` opcional), percentiles de duración, tok/nota TSD con y sin tokens de pedal, divergencia JS del token Duration entre corpus | Ver el bloque de abajo (unos 18 s; lo re-ejecuté y `diff` contra `pedal_compare_out.txt` dio idéntico) | venv |
| `pedal_extra.py` (**nuevo**) | Qué parte de las extensiones grandes viene de pulsaciones de más de 10 s o de un pedal abierto al final, y rejilla de 32 ms en las duraciones | Ver el bloque de abajo | venv |

Comandos de los scripts nuevos (cwd `$RT`):
```bash
D=/tmp/claude-1002/-home-lfrachelle/21110223-f54f-40f3-b71a-e78b84d16a47/scratchpad/research_data
./venv/bin/python -I scripts/pedal_compare.py --tok 150 --ref aria_random,aria_jazz aria_random=$D/aria_rows_random aria_jazz=$D/aria_rows_jazz kong=pijama_dl/extracted hawthorne=$D/pijama_zenodo_hawthorne/midi_hawthorne.zip maestro_gt=midi_samples/maestro.mid keyboard=$D/bushgrafts_sample 2>&1 | grep -v -i "warn" | tee pedal_compare_out.txt
./venv/bin/python -I scripts/pedal_compare.py --max-press 10 --ref aria_random,aria_jazz aria_random=$D/aria_rows_random aria_jazz=$D/aria_rows_jazz kong=pijama_dl/extracted 2>&1 | grep -v -i "warn" | tee pedal_compare_maxpress10_out.txt
./venv/bin/python -I scripts/pedal_extra.py press $D/aria_rows_random $D/aria_rows_jazz pijama_dl/extracted 2>&1 | grep -v -i warn | tee pedal_extra_out.txt
./venv/bin/python -I scripts/pedal_extra.py grid $D/pijama_zenodo_hawthorne/midi_hawthorne.zip 100 2>&1 | grep -v -i warn | tee -a pedal_extra_out.txt
./venv/bin/python -I scripts/pedal_extra.py grid pijama_dl/extracted 100 2>&1 | grep -v -i warn | tee -a pedal_extra_out.txt
```

### Salidas (en `$RT`)
| Archivo | Contenido |
|---|---|
| `tsd10ms_recommended.json` | Tokenizer TSD recomendado (vocab 676), ya copiado a `notes/research/artefactos/`. Se carga con `miditok.TSD(params="tsd10ms_recommended.json")`. Lo generó el snippet del final de esta sección |
| `pedal_compare_out.txt` (nuevo) | Corrida principal de `pedal_compare.py`, 61 líneas: todas las cifras de la Aclaración pedal salvo las de `--max-press` y `pedal_extra.py` |
| `pedal_compare_maxpress10_out.txt` (nuevo) | Variante `--max-press 10` |
| `pedal_extra_out.txt` (nuevo) | Pulsaciones largas y rejilla de 32 ms |
| `delivered_report.md` | El informe tal como se entregó, extraído del transcript. Es idéntico al cuerpo de este archivo |
| `aria_paper.txt`, `pianostudy.txt`, `jazz_transformer.txt`, `musicxml_paper.txt`, `survey.txt` | Texto extraído de PDFs para buscar; no son resultados |

Las demás salidas solo se imprimieron en la terminal. Sus números están en el informe.

### Entradas (descargas en `$RT`, no copiadas por ser datos no confiables)
- `midi_samples/`: `mkdir -p midi_samples && for f in transcription.mid maestro.mid; do curl -sL https://raw.githubusercontent.com/EleutherAI/aria-utils/main/tests/assets/data/$f -o midi_samples/$f; done`
- `pijama_dl/`: `mkdir -p pijama_dl && cd pijama_dl && curl -sL "https://zenodo.org/api/records/8354955/files/midi_kong.zip/content" -o midi_kong.zip && python3 -I -c "import zipfile; zipfile.ZipFile('midi_kong.zip').extractall('extracted')"`. Pesa 36,435,319 B y trae 2,777 `.midi`.
- `sf_dl/`: `mkdir -p sf_dl && cd sf_dl && curl -sL https://ftp.osuosl.org/pub/musescore/soundfont/MuseScore_General/MuseScore_General.sf3 -o MuseScore_General.sf3`. Pesa 39,900,972 B y solo lo usa `synth_pedal_test.py`.
- `pdfs/`: `mkdir -p pdfs && curl -sL https://arxiv.org/pdf/2506.23869v1 -o pdfs/aria_2506.23869.pdf && curl -sL https://arxiv.org/pdf/2511.07268v2 -o pdfs/pianostudy_2511.07268.pdf`
- Código fuente bajado solo para leerlo, nunca ejecutado:
  - `ariautils_src/`, `aria_src/`, `amt_src/` y `pt_src/`: archivos sueltos con `curl -sL https://raw.githubusercontent.com/<repo>/main/<ruta>`, de EleutherAI/aria-utils, EleutherAI/aria, jthickstun/anticipation y kaanozaltan/piano-transformer;
  - `fmd_src/`: `../venv/bin/pip download --no-deps -q frechet-music-distance==1.0.0 -d .`, luego `python3 -I -m zipfile -e frechet_music_distance-1.0.0-py3-none-any.whl extracted/`.
- Metadatos:
  - `aria_meta/README.md` y `aria_meta/heavy.json`, de `https://huggingface.co/datasets/loubb/aria-midi/resolve/main/{README.md,heavy-preprocess.json}`;
  - `pypi_<paquete>.json`, con `curl -s https://pypi.org/pypi/<paquete>/json`;
  - `miditok_releases.json` y `pt_tree.json`, de la API de GitHub.
- Del agente de datos, solo lectura: `$R/research_data/aria_rows_random`, `aria_rows_jazz`, `pijama_zenodo_hawthorne/midi_hawthorne.zip` y `bushgrafts_sample/`. Cómo se obtuvieron está en `01_datos.md`.

### Cifras de snippets puntuales (`./venv/bin/python -I -c "..."`, no guardados como script)
Se pueden rehacer con las entradas de arriba:
- **Rejilla del ejemplo de Aria:** tpq 500; el 100 % de onsets y duraciones cae en múltiplos de 10 ticks; 18 velocidades únicas, todas múltiplos de 5. En `maestro.mid`, solo el 10 % de los onsets cae en esa rejilla.
- **Velocidad de parseo** (200 archivos PiJAMA, semilla 2): symusic 0.02 s, mido 2.54 s, pretty_midi 3.87 s.
- **Bins de velocidad de MidiTok sobre la rejilla de 5 de Aria:** con 32 bins se usan 25 de 32; con 25, 25 de 25; con 16, 16 de 16; con 12, 12 de 12.
- **Distribución de velocidades:**
  - PiJAMA (200 archivos, semilla 5): media 66.5, desvío 13.9, p5/p50/p95 = 42/67/88.
  - Ejemplo de Aria: media 62.2, desvío 13.6, p5/p50/p95 = 40/60/85.
- **Chequeo de pedal inicial** (60 archivos, semilla 3): dio 18.2 %, 51 % y +0.81 s. Lo reemplaza `pedal_compare.py`; ver Aclaración pedal.
- **Inspección de TSD:**
  - `encode` devuelve `list[TokSequence]` y el tpq decodificado es 50.
  - Aparecen 62 tokens PitchDrum si no se pone `use_pitchdrum_tokens=False`.
  - Un silencio de 12.37 s hace la ida y vuelta exacta con TimeShift encadenados.
  - 23 de 278 archivos (uno de cada 10 de PiJAMA-Kong) tienen un silencio de más de 6 s.
  - `decode()` parece modificar su entrada (causa UNVERIFIED).
  - Las notas simultáneas salen en el orden de entrada, no ordenadas por altura (Pitch_67, Pitch_60, Pitch_64).
- **Máquina:**
  - `nvidia-smi`: driver 595.91.07, compute capability 12.0, 24,463 MiB.
  - `which gcc cc clang fluidsynth` no encuentra nada, y tampoco hay `Python.h`; sí existe `libpython3.12.so`.
- **Config final y `tsd10ms_recommended.json`.** Este snippet, ejecutado desde `$RT`, imprime vocab 676, 3.83 tok/nota en el ejemplo de Aria, 2366/2366 notas decodificadas con error máximo de onset 0.0 ms, y guarda el JSON:
```bash
./venv/bin/python -I -c "
import collections, numpy as np
from symusic import Score
from miditok import TSD, TokenizerConfig
cfg = TokenizerConfig(pitch_range=(21,108), beat_res={(0,4):50,(4,12):10}, num_velocities=25,
    special_tokens=['PAD','BOS','EOS'], use_velocities=True, use_time_signatures=False, use_tempos=False,
    use_sustain_pedals=False, use_chords=False, use_rests=False, use_programs=False, use_pitchdrum_tokens=False,
    remove_duplicated_notes=True, encode_ids_split='no')
tok = TSD(cfg)
print('vocab', len(tok), dict(collections.Counter(t.split('_')[0] for t in tok.vocab)))
s = Score('midi_samples/transcription.mid')
seq = tok.encode(s)[0]; n = sum(len(t.notes) for t in s.tracks)
print('Aria-AMT sample: tok/note %.2f' % (len(seq.ids)/n))
dec = tok.decode([seq]).to('second'); orig = s.to('second')
a = np.sort([x.time for x in orig.tracks[0].notes]); b = np.sort([x.time for x in dec.tracks[0].notes])
print('notes orig/dec', len(a), len(b), 'max onset err ms', (np.abs(a[:len(b)]-b[:len(a)]).max()*1000).round(2))
tok.save('tsd10ms_recommended.json'); print(open('tsd10ms_recommended.json').read()[:600])
" 2>&1 | grep -v -i warn
```
