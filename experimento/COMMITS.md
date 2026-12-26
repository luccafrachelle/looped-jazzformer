# Identificadores de commits

Antes de publicar este repositorio se sacó del historial un documento con la conversación que dio origen al proyecto (`docs/00_conversacion_origen.md`). Nada más cambió: el resto del contenido, los autores y las fechas son los mismos. Pero git calcula cada identificador a partir de los anteriores, así que los de estos commits son nuevos.

El preregistro, `results/phase0_bench.json` y las notas de `notes/implementation/` conservan los identificadores originales, porque son registros de lo que se hizo y no se editan. Esta tabla da la equivalencia.

| Original | En este repositorio | Commit |
|---|---|---|
| `cce669e` | `f32916a` | docs: final plan v3 and critic rounds |
| `ba011d8` | `c0c1e76` | chore: scaffold, layered venv, zig CC, allocator config and env check |
| `67c0d0e` | `ed25820` | fix: assert CC failure on stderr and freeze only project-venv packages |
| `235cb15` | `599b43b` | feat: note arrays, sustain folding, cleaning, quantization, MIDI I/O |
| `5ba6066` | `255c75e` | feat: TSD-10ms tokenizer wrapper with robust decoder |
| `e4a6367` | `2becc0b` | feat: transcription-robust recording fingerprint (voted and no-vote) |
| `641a133` | `bc1ae86` | feat: album-disjoint PiJAMA split with duplicate grouping |
| `0b10cf8` | `7c1264e` | fix: persist recomputed split, deterministic album_key, reference-exact hours |
| `82ff9d3` | `a09b1e5` | feat: download manifest, jazz note/token stores with data-layer test guard |
| `a2a236b` | `925ffdf` | fix: guard reads project-root results, reject unknown splits, writer row-count check |
| `540332a` | `5d32dc7` | feat: streaming Aria corpus builder with leakage scoring and deduplicated held-out |
| `77d8888` | `935454c` | fix: unblock the Aria feeder on abort, worker timeout with --skip, heldout_leak split |
| `a8c813a` | `ad97397` | fix: keep the --skip deny-list across reruns, startup allowance for the worker timeout, narrow the stuck member |
| `43b9a9b` | `3179b58` | feat: deterministic pretraining stream, jazz windows with start/end windows, eval windows |
| `d6a8983` | `69a8b40` | fix: piece_ids must pass the split guard; real PAD check in eval collate test |
| `20f6ab6` | `379d48f` | test: piece_ids test uses its own split |
| `4306b8c` | `1d1da2c` | feat: GPT and looped LM (pre-norm, identity-e adapter, end-of-iteration norm, truncated BPTT), depth sampler |
| `d556c91` | `c6ac74a` | feat: parameter and FLOP accounting |
| `2f39058` | `b85af8e` | feat: piecewise and per-token NLL evaluation, n-gram floors |
| `bfd4171` | `eb074a2` | feat: training loop with WSD and branch protocol, exact resume, monitors, divergence and disk guards |
| `af1e327` | `b6c05d9` | fix: eager loader construction for exact resume RNG, DONE before cleanup, single ALERT_NORECUR, fsync checkpoints |
| `56770ab` | `da3a510` | feat: KV-cached sampling with r-sized caches, adaptive exit, prompt builder |
| `cebea11` | `8ea1a28` | fix: decode continuations across the prompt seam, cut at first EOS, core_norm-parametrized cache tests |
| `f65cd05` | `c11ade3` | feat: grid-free music metrics, HCDF and its downbeat validation, onset groups, chord degrees |
| `42502f0` | `129f513` | docs: preserve critic reference scripts (HCDF validation, held-out dup simulation) |
| `20d00a1` | `15831e5` | fix: mean OA over the 8.4 metrics only, reference T, single h5_mode write, robust null test, dropped bootstrap count |
| `13c1d52` | `f3e0057` | feat: exit-depth analysis, tau calibration, H5 regression with placebo and decision, adaptive-decoding check |
| `e36bb71` | `2630b15` | fix: pooled deciles for mixed-type H5 contrasts, strict recurrence flags, seed-0 decision, h5_mode sha256 check, H5_ANALYSIS_CHOICES and coverage in h5.json |
| `02dca00` | `01dfa79` | feat: album bootstrap, rho vs text band, diff-in-diff, H4 check, r*, preregistration, aggregation |
| `be09056` | `a1c783e` | fix: h5_mode ordering by commit ancestry, 3-seed requirement, H0 exempt from title/PRE-noise rules, P25 input checks, non-finite replicate counts, test guard in aggregate final |
| `2e387ed` | `18463c6` | fix: H4 requires all Lr seeds at every r, PRE-noise override on any FT claim, prereg refuses malformed inputs |
| `b770d8d` | `7fd9f66` | feat: config generation, run queue with restart rule, LR/FT selection, cleanup, phase-0 benchmark |
| `66ec7f7` | `8556c28` | fix: bench OOM retry outside except and Lr fit over every depth, queue alerts outside runs/ and check_env stop, select_ft without partial state, rounded derived LRs, stricter guard check |
| `3344e6b` | `59c06f6` | feat: audio rendering and pairwise listening test |
| `14f7b24` | `e7be148` | fix: scripts refuse a missing tokenizer file instead of building one |
| `2e19dd4` | `0bea924` | fix: build_aria refuses fingerprint references without JTD unless --no-jtd |
| `60a4b72` | `937ccd2` | fix: train.py refuses non-smoke runs before the h5_mode.json commit or with a dirty tree; record env.git_dirty |
| `e6f4736` | `b291ca6` | fix: jazz DataLoader workers start with forkserver; NoteStore pickles by path |
| `49640bd` | `fbc1160` | fix: make_configs checks P-all >= 1.1 D for pre and gives Lr micro 4 x accum 16 when it does not fit micro 8 |
| `95ed909` | `46ff6c1` | fix: download resumes past a complete .part (HTTP 416) and pins pijama.csv to HEAD; corpus build tolerates empty PiJAMA windows and rejects duplicate JTD names |
| `5acd010` | `12b7c47` | fix: evaluate refuses a DIVERGED/SPIKE run and names its restart |
| `a14d48d` | `1fbf12f` | docs: runbook with full Phase 1 commands, JTD reference rebuild, RAM check, smoke ngram eval and gen naming; music_metrics refuses a system named real |
| `78a5b6c` | `f772709` | style: wrap download.py --pijama-commit help |
| `3baf485` | `7216deb` | docs: keep the implementation ledger and preflight rulings (P1–P28, deferred minors, parked items) |
| `f66a4f8` | `7346531` | h5 mode: confirmatory (HCDF contrast +0.079 [0.061; 0.098], passes) |
| `595e81e` | `8e90824` | SCR-32: extend L4 and G20 from scratch to 32 epochs; it decides H3 (amendment before the prereg) |
| `84d8968` | `1146c2d` | results: frozen choices before prereg |
| `6a5b8ca` | `c6f3188` | prereg |
| `b77c4d3` | `f73b3a6` | results: single test evaluation (H0, H1, H4 hold; H3, H5 fail) |
| `daf3bf6` | `55460aa` | report: final write-up of the looped jazz experiment |
