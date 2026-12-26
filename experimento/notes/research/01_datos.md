2026-12-10 — Fuente: agente de investigación (datos)

# Data research report: Aria-MIDI pretraining → PiJAMA jazz fine-tune

Tags: **[data]** = I computed it from the real files. **[src]** = stated by the cited primary source. **[EST]** = my extrapolation. **[UNVERIFIED]** = not checked.

All downloads were ≤50 MB each. Scripts are in `/tmp/claude-1002/-home-lfrachelle/21110223-f54f-40f3-b71a-e78b84d16a47/scratchpad/research_scripts/` (a pure-stdlib MIDI parser `midiparse.py`, plus `fp.py`, `fp2.py`, `cross_match.py`, `pijama_split.py`). Outputs are in `.../scratchpad/research_out/`. The scratch directory may be wiped, so copy anything you want to keep.

## 1. PiJAMA
- **Where to get it:** Zenodo record 8354955, https://zenodo.org/records/8354955 [src].
  - Version v1.0.0 (2023-09-15) is the only version [data: Zenodo API].
  - It is open access with no request step. License is CC BY-NC 4.0 on Zenodo; the repo's LICENSE file says CC BY-NC 3.0.
  - Files: `midi_hawthorne.zip` (23,989,380 B, md5 29b8ef85…) and `midi_kong.zip` (36,435,319 B, md5 9920ab88…). The verified API URL pattern is `https://zenodo.org/api/records/8354955/files/midi_kong.zip/content`.
  - Metadata is in https://github.com/almostimplemented/PiJAMA: `pijama.csv`, `pijama_30.csv`, `pijama_discogs.csv`. Audio is not distributed.
- **CSV columns** [data]: id, artist, album, title, recording_condition (studio/live), midi_filepath, mp3_filepath, youtube_url, duration_sec, performance_start_sec, performance_end_sec, split, acoust_id, mb_album/artist/track/recording_id, agreement, discogs_idx.
- **Counts** [data]:
  - 2,777 performances by 120 pianists, in 259 artist+album pairs (the paper says 244 albums).
  - 1,994 studio tracks (146.1 h) and 783 live tracks (77.5 h).
  - 223.6 h of audio; 219.4 h after trimming applause and speech.
  - Notes in the zips: 6,333,443 (Hawthorne) and 7,128,809 (Kong). The paper reports 6,247,181 and 7,108,460 [src: https://transactions.ismir.net/articles/10.5334/tismir.162].
- **Official split:** random 80/10/10 by track, giving 2,227/272/278 tracks (179.0/22.1/22.5 h).
  - It is **not album-disjoint**: 155 of the 157 test albums, and all 93 test pianists, also appear in train [data].
  - The paper's performer-ID CRNN scores 0.914 on the track split but 0.267 on an album split, so album effects are strong [src].
- **Transcription** [src]: Onsets & Frames (Hawthorne) is the primary version and Kong et al. 2021 is the second; neither was fine-tuned. `agreement` is the mean bidirectional onset-F1 between the two. Its mean is 0.893; 1,506 tracks (118.8 h) score ≥0.9.
- **Pedal** [data]: the Hawthorne MIDI has no CC64 at all. The Kong MIDI has CC64 in 2,774/2,777 files (1.13M events).
- **MIDI format** [data]:
  - Hawthorne: SMF format 1, 2 tracks, 220 ticks/beat, one tempo of 500,000 µs (120 BPM), 4/4, program 0. One tick is 2.27 ms; velocities run 15–89.
  - Kong: SMF format 1, 384 ticks/beat, 120 BPM.
  - The tempo and beats are placeholders, so work in seconds.
- **Known issues** [data]:
  - The MIDI covers the whole audio, including applause and speech. In 781 tracks the MIDI runs a median 13.4 s past `performance_end_sec`, and 83,753 notes fall outside [start, end]. Trim to that window.
  - Duplicates: 2 YouTube URLs are shared by two rows each (Beegie Adair "Can't We Be Friends" is in both train and val). There are also 2 shared AcoustIDs and 2 shared MusicBrainz recording IDs.
  - My fingerprinting finds 79 near-duplicate pairs. Examples: reissues such as Tete Montoliu "Walse for Nicolien" on two albums, and nearly identical performances such as the studio and live versions of Corea's Children's Songs.
  - Skew: Dick Hyman alone has 284 tracks (18.8 h), and 63 of the 120 pianists have only one album.

## 2. Aria-MIDI
- **Repo:** `loubb/aria-midi`, https://huggingface.co/datasets/loubb/aria-midi. It is not gated. License is CC BY-NC-SA 4.0, and access implies agreeing to `DISCLAIMER.md`. Only V1 exists; the data files have not changed since 2025-04-08 [data: HF API].

| File (HF API size) | Files | Hours | Extracted size |
|---|---|---|---|
| `aria-midi-v1-ext.tar.gz` 8.51 GB (full) | 1,186,253 | 100,629 [src] | ~20 GB [src] |
| `aria-midi-v1-pruned-ext.tar.gz` 5.41 GB | 820,944 | 60,473 [src: Aria paper https://arxiv.org/abs/2506.23869] | ~11 GB [EST] |
| `aria-midi-v1-deduped-ext.tar.gz` 2.01 GB | 371,053 | ~23k [EST: mean 225 s from a 1,887-file shard] | ~4 GB [EST] |
| `aria-midi-v1-unique-ext.tar.gz` 0.25 GB | 32,522 | ? | ~0.5 GB [EST] |

- **Subsets** [src: README]:
  - Pruned: at most 10 files per opus/piece-number for popular composers, plus the "light" filters. The authors recommend it for pretraining, and Aria was pretrained on it.
  - Deduped: at most 1 file per opus/piece-number, plus the "heavy" filters. Every file has an audio score ≥0.90 [data].
  - Filter settings are in `light-preprocess.json` and `heavy-preprocess.json` (for example length 30 s–2 h vs 80–800 s, max silence 20 vs 8 s). They are applied with https://github.com/EleutherAI/aria-utils.
- **Tarball layout** [data]: `tests.json` (the filter config), `LICENSE.txt`, `metadata.json`, then `data/<2-char>/<file_id>_<seg>.mid`. `metadata.json` comes before every MIDI file in all four tarballs, so a streaming reader can load it first.
  - `metadata.json` sizes: 106 MB (pruned), 54 MB (deduped), 168 MB (full).
  - Structure: `{file_id: {"metadata": {...}, "audio_scores": {seg: score}}}`.
- **Metadata fields:** these were extracted by Llama-3.1-70B from YouTube titles and descriptions [src: https://arxiv.org/abs/2504.15071]. Coverage in pruned [data]:
  - genre 75%, music_period 41%, composer 40% (19,021 surname strings), form 19%, difficulty 14%, opus 12%, piece_number 9%, key 8%.
  - performer 6.9%, and it only takes **100 distinct lowercase surnames** (for example "tatum", "jarrett").
  - There are **no titles, no YouTube IDs and no channel names**.
- **Jazz** [data, `genre=="jazz"`]:
  - Segments: full 35,282, pruned 34,705 (4.2%), deduped 18,839 (5.1%), unique 101.
  - Pruned also has 2,622 blues and 7,260 ragtime segments.
  - Pruned jazz is about 2,500 h [EST: mean 258 s over 600 sampled jazz files].
  - The paper puts genre-label accuracy at 94.2% where a label is present, but 26% of pruned files have no genre.
- **Transcription:** aria-amt, https://github.com/EleutherAI/aria-amt, a Whisper-style model with MAESTRO note F1 of 97.6% [src]. Its config uses a 10 ms step, velocity step 5, and pedal tokens. In the actual files [data]:
  - SMF format 0, 500 ticks/beat at 120 BPM (1 tick = 1 ms), velocities 5…120 in steps of 5.
  - CC64 with values 0/127 is present in about 99% of files.
  - Durations **already include sustain**: 42% of note-offs fall within 12 ms of a pedal release, and notes played with the pedal down last a median 0.64 s vs 0.19 s otherwise. Do not extend durations again from CC64.
  - Stuck notes longer than 10 s (up to 252 s) appear in about 1.8% of files, and about 5% of files contain zero-length notes.
- **Quality filter:** an audio score ≥0.9 is the authors' "clean" threshold. It keeps 658,099 of the 820,944 pruned files, about 48.5k h [EST].
- **Download commands** (CLI syntax as documented; not run here because `huggingface_hub` is not installed):
  - `hf download loubb/aria-midi aria-midi-v1-pruned-ext.tar.gz --repo-type dataset --local-dir DIR` (older CLI: `huggingface-cli download …` with the same arguments).
  - Python: `hf_hub_download("loubb/aria-midi", "aria-midi-v1-pruned-ext.tar.gz", repo_type="dataset", local_dir=DIR)`.
  - Small files only: `snapshot_download(..., allow_patterns=["*.json","*.md"])`.
  - Streaming with no tarball on disk (resolve URL verified): `curl -L https://huggingface.co/datasets/loubb/aria-midi/resolve/main/aria-midi-v1-pruned-ext.tar.gz | python tok.py`, using `tarfile` mode `r|gz`.

## 3. Other jazz sources
| Source | Size | Format, performance? | Annotations | License, URL |
|---|---|---|---|---|
| JTD v0.2 | 1,294 trio solo excerpts, 34 pianists, 44.4 h, 2.17M piano notes [data] | Transcribed performance MIDI from separated piano stems (Kong-style, CC64). Piano-only, trio context lost. | beats/downbeats, piano/bass/drum onsets, MBIDs | Annotations MIT; 24 MB zip at https://github.com/HuwCheston/Jazz-Trio-Database/releases (v02). Audio restricted on request: https://zenodo.org/records/13828030 |
| Doug McKenzie | ~457 `.mid` at https://bushgrafts.com/jazz/ plus ~337 in `Midi site/`, many variants [data] | Keyboard-recorded solo piano, unquantized: only 1–8% of onsets on a 16th grid in 5 sampled files; CC64 present | none | No license on site; a forum post says non-commercial only [UNVERIFIED] |
| Weimar Jazz DB | 456 solos, 200,809 notes, ~12.5 h, **only 6 piano solos** [data] | Monophonic solo lines, unquantized MIDI (1.35 MB) plus SQLite (42.5 MB) | beats, chords, form, bass pitch | ODbL; https://jazzomat.hfm-weimar.de/download/download.html |
| FiloBass | 48 bass lines, >50k notes | Aligned performance MIDI, **bass, not piano** | beats, chords, form | Non-commercial, by agreement [details UNVERIFIED]; https://aim-qmul.github.io/FiloBass |
| JAZZVAR | 502 4-bar Variation/Original pairs, 47 performances, 35 pianists | Variations are AMT segments; originals are quantized lead-sheet MIDI | paired melody/chords | 9.7 MB zip; Zenodo lists CC BY-NC-SA 2.0; https://zenodo.org/records/11264676. Possible PiJAMA overlap [UNVERIFIED] |
| iReal-style chord corpora | iRb 1,186 standards (Humdrum, via https://github.com/pmcharrison/hcorp); ChoCo iReal partition "2000+" leadsheets | Chord charts only, no notes | chords | ChoCo CC BY 4.0, https://github.com/smashub/choco. iReal source terms unclear |
| Lakh jazz | tagtraum CD2C "Jazz": 213 MSD tracks ↔ 686 LMD-matched MIDIs (CD1: 160 ↔ 455) [data] | Sequenced multi-instrument MIDI, not piano performance | none | CC BY 4.0, https://colinraffel.com/projects/lmd/ |

**2025–2026:** I found no new large jazz-piano MIDI corpus.
- PianoCoRe (https://arxiv.org/abs/2605.06627): 250k performances, 21.8k h, classical-skewed, CC BY-NC-SA 4.0.
- Gangqinpu (https://arxiv.org/abs/2610.34694): 18,786 score–performance pairs, 1,007 h, multi-genre; no jazz count or license stated.
- JSIR (https://arxiv.org/abs/2610.15356): 25.6 h of jazz-standard audio annotations, no MIDI.
- Cheston et al. 2025 (https://arxiv.org/abs/2504.05009) combine JTD and PiJAMA (20 pianists, 84 h); I saw no new data release in the part of the paper I read.

## 4. Leakage and overlap
- **Neither dataset deduplicates by recording.**
  - Aria deduplicates only by composition metadata (composer, opus, number), crawled YouTube from 50 seed videos via related videos, and never checked against PiJAMA [src].
  - PiJAMA's audio also comes from YouTube (via spotDL) and checks track identity with AcoustID/MusicBrainz, but does not remove reissues [src].
- **Overlap confirmed** [data]. I sampled Aria-pruned rows through the HF datasets-server copy `darinchau/aria-midi-v1-pruned-ext` (byte-identical to the official tar for 91 checked files) and matched them against all of PiJAMA:
  - 800 random pruned files: **0 matches**.
  - 600 random jazz-labelled files: **20 matches (3.3%)**, hitting 20 different PiJAMA tracks, **5 of them in the official test split**. The 12 strongest matches scored 0.54–0.82.
  - Files with performer "tatum": 65 of 201 match 48 different PiJAMA Art Tatum tracks. "peterson": 24 of 122 match. "jarrett": 22 of 370 match.
  - Extrapolated [EST]: about 700–1,800 pruned files are PiJAMA recordings, roughly 0.1–0.2% of pruned. That plausibly covers hundreds of PiJAMA tracks, perhaps around a third; the uncertainty is wide.
  - Metadata matching cannot find these: 9 of the top 12 matches have no performer label.
- **Recommended check:** transcription-robust note fingerprints, calibrated by treating PiJAMA's Hawthorne and Kong transcriptions of the same 2,777 recordings as true matches.
  1. Parse each file into (onset in seconds, pitch). Build a "skyline": group notes whose onsets fall within 50 ms and keep the top pitch of each group.
  2. Hash every run of 6 consecutive skyline pitches, skipping runs with fewer than 3 distinct pitches. Keep each hash's first onset time.
  3. Build an inverted index over the reference set (all PiJAMA tracks, both transcriptions). Drop hashes that occur in more than 20 reference files.
  4. For each query file, vote over (reference file, round(t_ref − t_query) in 1 s bins). The score is the best offset bin (±1 bin) divided by the smaller of the two hash counts.
  5. Flag a match at **score ≥ 0.08**.
  - Calibration: this catches 98.6% of same-recording pairs (median score 0.45). Only 0.8% of tracks have any unrelated match at or above 0.08, and most of those are the same pianist playing the same tune on two albums.
  - Backup without offset voting, which survives speed-changed uploads: 8-pitch hashes with plain overlap ≥ 0.10 gives 92.8% recall and 1.1% false positives.
  - Cost: about 2,777 files fingerprinted in 18 s on one core, so the whole pruned set should take roughly 10 minutes on 20 cores [EST].
  - Apply it against **all** of PiJAMA (and JTD or any other eval set) and drop the flagged files from pretraining. Use the same fingerprints to group near-duplicates inside PiJAMA before splitting.

## 5. Note density and token counts [data]
| Set | notes/s | notes/h | per-file median (p5–p95) | mean length |
|---|---|---|---|---|
| PiJAMA Hawthorne | 7.96 | 28.6k | 7.79 (3.6–13.3) | 287 s |
| PiJAMA Kong | 9.07 | 32.6k | 8.84 (4.2–15.5) | 283 s |
| Aria pruned, random 800 | 6.76 | 24.4k | 6.17 (2.7–14.4) | 278 s |
| Aria pruned, jazz 600 | 7.49 | 27.0k | 6.39 (3.2–15.7) | 258 s |
| Aria deduped shard | 6.70 | 24.1k | – | 225 s |
| JTD piano | 13.3 | 47.8k | 13.4 | 123 s |

- Measured tokens per note: 3.03 for an Aria-style scheme (one combined pitch/velocity token, onset, duration, plus a segment marker every 5 s); 3.7–3.8 for a TSD-style scheme (pitch, velocity, duration, plus time-shifts on a 10 ms grid, ≤1 s each); 4.05–4.3 for MIDI-like on/off/velocity/time-shift events. Keeping pedal tokens adds about 0.16 events per note.
- Totals:
  - PiJAMA: 19–31M tokens.
  - Aria pruned: about 1.47B notes, so 4.5–5.7B tokens [EST].
  - Aria deduped: 1.7–2.1B tokens [EST].
  - Aria pruned jazz: 0.20–0.26B tokens [EST].

## 6. Alternative pretraining sources
- **GiantMIDI-Piano:** 10,855 works, 1,237 h, 38.7M notes (curated subset 7,236 files / 875 h). About 193 MB via a disclaimer page linking to Google Drive. CC BY 4.0. https://github.com/bytedance/GiantMIDI-Piano
- **ATEPP v1.2:** 11,674 performances, about 1,000 h. About 212 MB via a disclaimer page. CC BY 4.0. Filter the 1,264 files tagged low quality. https://github.com/BetsyTang/ATEPP
- **MAESTRO v3.0.0:** 1,276 performances, 198.7 h, 7.04M notes, recorded on a Disklavier rather than transcribed. MIDI zip 56 MB. CC BY-NC-SA 4.0. https://magenta.tensorflow.org/datasets/maestro
- GiantMIDI and ATEPP are probably largely already inside Aria [UNVERIFIED]. MAESTRO is the only clean, non-transcribed source and works best as a classical validation set.

## Recommended data recipe
1. **Download once:** Aria **pruned** (5.41 GB), or stream it with curl. Do not extract the 820k small files. Tokenize straight from the tar stream into a flat `uint16` memmap (`tokens.bin`), an int64 `offsets` array, and a sidecar table (source, file_id, segment, genre, audio_score, seconds, PiJAMA match score).
   - Disk: 9–11.4 GB of tokens, peaking around 17 GB while the tarball is still present.
   - All later subsets are just masks over the offsets, with no re-tokenization.
   - Tokenizer: work in seconds, use a 10 ms grid, cap durations at about 5 s, and use Aria's native 5-step velocity bins or coarser. Either drop CC64 everywhere (Hawthorne has none, and durations are already sustained) or keep it consistently with Kong data.
2. **Pretraining pools:**
   - P-all: pruned with audio_score ≥ 0.9, minus every PiJAMA fingerprint match. About 650k files, 48k h, 3.5–4.5B tokens [EST].
   - P-nojazz: P-all minus genre jazz, blues or ragtime (44,587 files). Some jazz will remain among the 26% of files with no genre label.
   - Give GPT and the looped model the same token budget, around 1–2B tokens sampled without repetition. You will run out of compute before data; very roughly, 15 h per 2B tokens for a 100M model [EST, measure it].
   - Optional middle stage: Aria jazz minus PiJAMA matches, about 2.4k h.
3. **Fine-tune data:**
   - The PiJAMA album-disjoint train split: 2,235 tracks, 178.9 h, about 16–22M tokens, trimmed to [performance_start, performance_end].
   - Use one transcription throughout. I suggest Kong, which has pedal and is closer to aria-amt's output style; Hawthorne matches the paper's benchmark. Never put one transcription of a track in train and the other in test.
   - JTD (44 h, MIT) can be added only after a fingerprint check against PiJAMA test, or kept as a second evaluation domain.
4. **Held-out rule** (already run):
   - Album-disjoint. First merge albums linked by a shared YouTube URL, AcoustID, MusicBrainz recording ID, or a fingerprint score ≥ 0.08; that turns 259 albums into 246 groups.
   - Order groups by sha1(artist|album) and fill test, then val, to 10% of hours each. Skip groups over 2 h, and skip any group that would take a pianist's last album out of train.
   - Result: train 2,235 tracks / 178.9 h (120 pianists); val 273 / 22.3 h (24 albums); test 269 / 22.3 h (29 albums); 0 duplicate links cross the splits. Saved at `/tmp/claude-1002/-home-lfrachelle/21110223-f54f-40f3-b71a-e78b84d16a47/scratchpad/research_out/pijama_album_disjoint_split.csv`.
   - Optionally add a pianist-disjoint test from single-album pianists. Report the official split only for comparability with prior work.
   - Report NLL per note and per second as well as per token.

## Risks / open issues
- Aria's genre labels come from an LLM reading YouTube text and are noisy: "jazz" includes covers and arrangements, the performer list is only 100 surnames, and there are no titles or IDs. The no-jazz ablation will not be perfectly jazz-free.
- The overlap size is an extrapolation from 600 jazz files drawn only from the first half of the parquet (the server's filter index is partial). Run the fingerprint over the whole of pruned.
- Pitch-shifted uploads would get past absolute-pitch hashes. Add interval-based hashes if you care about that case.
- Each transcription model has its own style (velocity quantization, timing resolution, pedal handling), which is a domain gap. Normalize them all through one tokenizer.
- Applause notes in PiJAMA, stuck or zero-length notes in Aria, and the internal PiJAMA duplicates all need handling.
- Every dataset here is non-commercial. Aria's ShareAlike terms apply if you redistribute token shards. Doug McKenzie's terms are unclear.
- `metadata.json` in the full tarball lists 1,142,478 segment scores, against 1,186,253 files in the README. Deduped hours are estimated.
- `darinchau/aria-midi-v1-pruned-ext` is a third-party mirror with 11 fewer rows than the official set. Use the official tarball for training.

## Artefactos

Rutas: `R=/tmp/claude-1002/-home-lfrachelle/21110223-f54f-40f3-b71a-e78b84d16a47/scratchpad` (scratch, puede borrarse). El coordinador ya copió `$R/research_scripts/*.py` → `notes/research/scripts_datos/` (las 18 copias son byte-idénticas, comprobado con `cmp`) y `$R/research_out/pijama_album_disjoint_split.csv` → `notes/research/artefactos/` (idéntico). Yo copié además a `notes/research/artefactos/`: `c1.txt`…`c6.txt`, `cross_match.txt` y `pijama_internal_duplicate_edges.json` (byte-idénticos a `research_out/`).

Nota para re-ejecutar desde `scripts_datos/`: 12 scripts (`aria_sample_stats.py cross_match.py fp2.py fp_calibrate2.py fp_calibrate.py fp.py jtd_stats.py pedal_check.py pijama_split.py pijama_stats.py quant_check.py tok_est.py`) contienen `sys.path.insert(0, '$R/research_scripts')` (ruta literal) para importar `midiparse`/`fp`/`fp2`; como `python3 -I` ignora `PYTHONPATH`, hay que cambiar esa línea a la ruta de `scripts_datos/`. Todos leen datos descargados (no confiables): ejecutar siempre con `python3 -I`, pasando rutas como argumentos, nunca desde dentro de los directorios de datos. Solo usan la librería estándar (sin numpy/mido).

### `research_out/` (salidas)
| Archivo | Contenido | Comando exacto (cwd) |
|---|---|---|
| `c1.txt`–`c6.txt` | Calibración del fingerprint en PiJAMA Hawthorne vs Kong (2,777 pares misma-grabación): percentiles de score positivo, negativo más difícil por pista (excluyendo mismo-artista-mismo-título/misma URL/mismo AcoustID), tabla recall/falsos positivos por umbral, top de coincidencias entre grabaciones distintas. Configs: c1 = N=8 abs win 0.035 sin voto; c2 = N=8 abs 0.035 con voto; **c3 = N=6 abs 0.05 con voto (config recomendada, umbral 0.08)**; c4 = N=8 intervalos (invariante a transposición) 0.035 sin voto; c5 = N=6 abs 0.05 sin voto; c6 = N=10 abs 0.05 con voto. | cwd `$R/research_data`: `A="pijama_zenodo_hawthorne/midi_hawthorne.zip pijama_zenodo_kong/midi_kong.zip pijama_repo/pijama.csv"; S=../research_scripts/fp_calibrate2.py; mkdir -p ../research_out; (python3 -I $S $A 8 abs 0.035 0 > ../research_out/c1.txt 2>&1 & python3 -I $S $A 8 abs 0.035 1 > ../research_out/c2.txt 2>&1 & python3 -I $S $A 6 abs 0.05 1 > ../research_out/c3.txt 2>&1 & python3 -I $S $A 8 int 0.035 0 > ../research_out/c4.txt 2>&1 & python3 -I $S $A 6 abs 0.05 0 > ../research_out/c5.txt 2>&1 & python3 -I $S $A 10 abs 0.05 1 > ../research_out/c6.txt 2>&1 & wait)` |
| `cross_match.txt` | Muestras de Aria-pruned (performer tatum 201, peterson 122, jarrett 370; jazz aleatorio 600; aleatorio 800) contra todo PiJAMA (H y K): nº de coincidencias por config (N6vote ≥0.08, N8 ≥0.10, ambas), pistas PiJAMA distintas por split, top-12 coincidencias con metadatos Aria y PiJAMA. | cwd `$R/research_data`: `python3 -I ../research_scripts/cross_match.py pijama_zenodo_hawthorne/midi_hawthorne.zip pijama_zenodo_kong/midi_kong.zip pijama_repo/pijama.csv aria_rows_tatum aria_rows_peterson aria_rows_jarrett aria_rows_jazz aria_rows_random 2>&1 \| tee ../research_out/cross_match.txt` |
| `pijama_album_disjoint_split.csv` | 2,777 filas: `id, artist, album, title, official_split, album_disjoint_split` (train 2,235 / val 273 / test 269). | cwd `$R/research_data`: `python3 -I ../research_scripts/pijama_split.py pijama_zenodo_hawthorne/midi_hawthorne.zip pijama_zenodo_kong/midi_kong.zip pijama_repo/pijama.csv ../research_out` |
| `pijama_internal_duplicate_edges.json` | Lista de 79 aristas `[id_a, id_b, score_o_clave]`: fingerprint N6-vote ≥0.08 entre H de a y K de b (dirigidas; algunos pares aparecen en ambos sentidos), o `youtube_url`/`acoust_id`/`mb_recording_id` compartido. Base de la fusión de álbumes del split. | mismo comando que la fila anterior |

### `research_scripts/` (copiados a `notes/research/scripts_datos/`)
| Script | Qué hace | Comando exacto (cwd) |
|---|---|---|
| `midiparse.py` | Parser SMF solo-stdlib: `parse()`, `TempoMap`, `notes_and_info(data)` → notas (onset_s, offset_s, pitch, vel, ch), lista CC64 e info de cabecera (formato, tpq, tempos, programas). Librería. | (importado por los demás) |
| `pijama_meta.py` | Estadísticas de `pijama.csv`: conteos, splits, solapamiento álbum/pianista entre splits, horas, títulos repetidos, agreement. | cwd `$R/research_scripts`: `python3 -I pijama_meta.py $R/research_data/pijama_repo/pijama.csv` |
| `pijama_stats.py` | Estadísticas MIDI de un zip PiJAMA (formato, tpq, tempo, CC64, notas, notas/s, velocidades). | cwd `$R/research_scripts`: `python3 -I pijama_stats.py $R/research_data/pijama_zenodo_hawthorne/midi_hawthorne.zip; echo; python3 -I pijama_stats.py $R/research_data/pijama_zenodo_kong/midi_kong.zip` |
| `tarpeek.py` | Descomprime en memoria un prefijo truncado de un `.tar.gz`, lista miembros y opcionalmente vuelca los completos como `mNNNNNN.bin` + `index.json` (nunca usa rutas del archivo como rutas de disco). | cwd `$R/research_data`: `python3 -I ../research_scripts/tarpeek.py aria_tar_head_pruned/head_20MB.bin 12 aria_tar_head_pruned/members`; `for s in deduped unique ext; do echo "##### $s"; python3 -I ../research_scripts/tarpeek.py aria_tar_head_$s/head.bin 6 aria_tar_head_$s/members \| tail -12; done` |
| `aria_meta.py` | Analiza un `metadata.json` de Aria: file_ids, segmentos, cobertura de campos, géneros, deciles de audio_score, performers/compositores/formas en jazz. | cwd `$R/research_scripts`: `python3 -I aria_meta.py $R/research_data/aria_tar_head_pruned/members/m000003.bin`; cwd `$R/research_data`: `for s in deduped unique ext; do python3 -I ../research_scripts/aria_meta.py aria_tar_head_$s/members/m000003.bin; done` (salida filtrada con grep en la sesión) |
| `aria_sample_stats.py` | Densidad/formato de un directorio de MIDI con `index.json` (tpq, tempo, CC64, notas/s, duraciones, velocidades). | cwd `$R/research_scripts`: `python3 -I aria_sample_stats.py $R/research_data/aria_tar_head_pruned/members`; cwd `$R/research_data`: `python3 -I ../research_scripts/aria_sample_stats.py aria_rows_random`, `... aria_rows_jazz`, `... aria_tar_head_deduped/members`, `... aria_tar_head_unique/members` |
| `fetch_rows.py` | Descarga filas (MIDI en base64 + metadatos) del espejo `darinchau/aria-midi-v1-pruned-ext` vía datasets-server (`/rows` páginas aleatorias, semilla 12345; o `/filter`, semilla 54321) y guarda MIDI decodificado + `index.json`. | cwd `$R/research_data`: `python3 -I ../research_scripts/fetch_rows.py random aria_rows_random 8`; `python3 -I ../research_scripts/fetch_rows.py filter aria_rows_jazz "\"genre\"='jazz'" 6 17481`; `python3 -I ../research_scripts/fetch_rows.py filter aria_rows_tatum "\"performer\"='tatum'" 3 201 && python3 -I ../research_scripts/fetch_rows.py filter aria_rows_peterson "\"performer\"='peterson'" 2 122 && python3 -I ../research_scripts/fetch_rows.py filter aria_rows_jarrett "\"performer\"='jarrett'" 4 370` |
| `fp.py` | Fingerprint base: `onset_pitch()`, `skyline(win)`, `ngrams()` (conjuntos de n-gramas hasheados del skyline, IOI grueso opcional). Librería. | (importado) |
| `fp2.py` | `grams(op, n, mode abs\|int, win)`: n-gramas del skyline hasheados → primer onset (para voto por offset). Librería. | (importado) |
| `fp_calibrate.py` | Primera calibración (8-gramas, contención sin voto) H vs K + top coincidencias entre grabaciones; salida solo a terminal. | cwd `$R/research_data`: `python3 -I ../research_scripts/fp_calibrate.py pijama_zenodo_hawthorne/midi_hawthorne.zip pijama_zenodo_kong/midi_kong.zip pijama_repo/pijama.csv 8 0` |
| `fp_calibrate2.py` | Calibración parametrizada (N, abs/int, ventana, voto) con negativos "limpios" y tabla por umbral → `c1`–`c6.txt`. | ver fila `c1.txt`–`c6.txt` |
| `cross_match.py` | Índices PiJAMA (H+K) para N6vote y N8; puntúa cada MIDI de las muestras Aria → `cross_match.txt`. | ver fila `cross_match.txt` |
| `pijama_split.py` | Aristas de duplicados + union-find de álbumes + split álbum-disjunto determinista (orden sha1, 10%/10% de horas, grupos ≤2 h, cada pianista conserva ≥1 álbum en train) → CSV y JSON. | ver fila `pijama_album_disjoint_split.csv` |
| `jtd_stats.py` | Estadísticas del zip JTD v0.2 (pistas, pianistas, formato MIDI, notas, horas). | cwd `$R/research_scripts`: `python3 -I jtd_stats.py $R/research_data/jtd_annotations_zip/jazz-trio-database-v02.zip` |
| `quant_check.py` | Chequeo de cuantización por archivo (fracción de note-on en rejilla de semicorchea/fusa, tempos, velocidades, CC64). | cwd `$R/research_data`: `python3 -I ../research_scripts/quant_check.py bushgrafts_sample/*.bin` |
| `pedal_check.py` | Comprueba si los offsets coinciden con liberaciones de pedal (duraciones ya sostenidas) en 300 MIDI Aria y 300 PiJAMA-Kong. | cwd `$R/research_data`: `python3 -I ../research_scripts/pedal_check.py aria_rows_random pijama_zenodo_kong/midi_kong.zip` |
| `tok_est.py` | Tokens/nota para tres esquemas (tipo Aria, tipo TSD, tipo MIDI-like) + eventos de pedal/nota. | cwd `$R/research_data`: `python3 -I ../research_scripts/tok_est.py dir aria_rows_random`; luego `D=$R/research_data; S=$R/research_scripts/tok_est.py; python3 -I $S dir $D/aria_rows_jazz & python3 -I $S zip $D/pijama_zenodo_hawthorne/midi_hawthorne.zip & python3 -I $S zip $D/pijama_zenodo_kong/midi_kong.zip & python3 -I $S dir $D/aria_tar_head_deduped/members & wait` |
| `pdf_grep.py` | Grep tosco de texto en PDF (FlateDecode + Tj/TJ). Probado con el PDF de GiantMIDI, no produjo salida (sin uso; las horas de GiantMIDI vienen de ar5iv). | `python3 -I pdf_grep.py /home/lfrachelle/.claude/projects/-home-lfrachelle/21110223-f54f-40f3-b71a-e78b84d16a47/tool-results/webfetch-1796939003101-mypiro.pdf "hours"` |

### Entradas (en `$R/research_data/`, 646 MB, no copiadas: descargas no confiables)
- PiJAMA MIDI: `curl -sSL -m 300 "https://zenodo.org/api/records/8354955/files/midi_hawthorne.zip/content" -o pijama_zenodo_hawthorne/midi_hawthorne.zip && curl -sSL -m 300 "https://zenodo.org/api/records/8354955/files/midi_kong.zip/content" -o pijama_zenodo_kong/midi_kong.zip` (md5 comprobados).
- PiJAMA repo (cwd `pijama_repo/`): `curl -sSL -m 60 "https://raw.githubusercontent.com/almostimplemented/PiJAMA/main/$f" -o "$f"` para `README.md LICENSE .gitmodules pijama.csv pijama_30.csv pijama_discogs.csv requirements.txt` y `scripts/*.py`.
- Prefijos de tarballs Aria: `curl -sSL -m 300 -r 0-19999999 "https://huggingface.co/datasets/loubb/aria-midi/resolve/main/aria-midi-v1-pruned-ext.tar.gz" -o aria_tar_head_pruned/head_20MB.bin`; deduped `-r 0-14999999` → `aria_tar_head_deduped/head.bin`; unique `-r 0-9999999` → `aria_tar_head_unique/head.bin`; full (`aria-midi-v1-ext.tar.gz`) `-r 0-24999999` → `aria_tar_head_ext/head.bin`. Los `metadata.json` completos quedaron en `aria_tar_head_*/members/m000003.bin`.
- Filas Aria (espejo): directorios `aria_rows_random`, `aria_rows_jazz`, `aria_rows_tatum`, `aria_rows_peterson`, `aria_rows_jarrett` (vía `fetch_rows.py`); verificación de integridad con `hf_rows_verify/rows_741480.json`.
- JTD: `curl -sSL -m 300 "https://github.com/HuwCheston/Jazz-Trio-Database/releases/download/v02/jazz-trio-database-v02.zip" -o jtd_annotations_zip/jazz-trio-database-v02.zip`.
- WJD: `curl -sSL -m 300 "https://jazzomat.hfm-weimar.de/download/downloads/wjazzd.db" -o wjd_db/wjazzd.db` y `.../RELEASE2.0_mid_unquant.zip` → `wjd_midi/`.
- Doug McKenzie: 5 archivos de `https://bushgrafts.com/jazz/` (`ABeautifulFriendship.mid AFineRomance.mid AliceIn.MID AintMisbehavin.MID ASleepinBee.mid`) → `bushgrafts_sample/s1..s5.bin`; índices → `bushgrafts_index/`.
- Lakh/tagtraum: `curl -sSL -m 120 http://hog.ee.columbia.edu/craffel/lmd/match_scores.json -o lmd_match/match_scores.json`; `https://www.tagtraum.com/genres/msd_tagtraum_cd2c.cls.zip` → `tagtraum/cd2c.zip`; `.../msd_tagtraum_cd1.cls.zip` → `tagtraum/cd1.zip`.
- JSON de la API HF y del datasets-server (`hf_api/`, `hf_dsserver/`, `hf_filter/`), ficheros pequeños de Aria (`aria_small/`), READMEs de GitHub (`gh_aria/`, `gh_jtd/`, `gh_misc/`).

### Cifras obtenidas con snippets puntuales (`python3 -I -c "..."`, no guardados como script)
Duplicados internos de PiJAMA por `youtube_url`/`acoust_id`/`mb_recording_id`; tamaños de álbum, pianistas por nº de álbumes y horas por pianista; chequeo de aplausos (notas fuera de [start, end]); consultas SQLite a la WJD; conteos de jazz LMD×tagtraum; verificación byte a byte del espejo (91 de 100 filas de `rows_741480.json` idénticas a miembros del tar); recuentos de audio_score ≥0.9 y jazz+blues+ragtime en pruned; tamaño medio de MIDI por shard de subconjunto; chequeo de notas colgadas y de duración cero; llamadas `/statistics` y `/filter` del datasets-server. Todas son reproducibles a partir de las entradas de arriba con los helpers de `midiparse.py`.
