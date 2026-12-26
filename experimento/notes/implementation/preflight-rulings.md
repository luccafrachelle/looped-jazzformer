# Pre-flight conflict scan: plan 2026-12-10-jazz-looped (v3)

Scope: plan `docs/superpowers/plans/2026-12-10-jazz-looped.md` against itself, with `PLAN.md` used only to settle conflicts. Read-only scan. Task 1 is already merged (ledger: 67c0d0e). Its findings are recorded for completeness and need no rework.

Checked against real tools: the MidiTok 3.1.1 vocabulary layout (Pitch 3–90, Velocity 91–115, Duration 116–395, TimeShift 396–675) matches T3 `test_vocab_layout`, and a 14 s gap encodes as TimeShift 600+600+200, matching `test_long_silence`. The canonical split CSV header is `id,artist,album,title,official_split,album_disjoint_split`. The reference `fold()` already implements "never shortens".

## 1. Cross-task interfaces

| Producer → Consumer | Produced | Consumed | Agree? |
|---|---|---|---|
| T1 → T2 | `tests/conftest.py` (created) | T2 adds `make_midi_bytes(notes, tpq, tempos, cc64=None)` there, but T2's file list omits it | ~ (P4) |
| T1 → T12 | `env_info() -> dict` | written into `config.yaml` | yes |
| T1 → T17 | `check_env.py` exits 0 or 1 | `run_queue`: `check_env && train`; a non-zero exit is retried once | yes |
| T2 → T3 | `QNOTE_DTYPE`, `to_score(q)` | `Tok.encode` goes through `to_score` | yes |
| T2 → T4 | `read_midi`, `NOTE_DTYPE` (ms) | `skyline/grams(n: NOTE)` | yes |
| T2 → T6 | `clean(n, window_s)` subtracts the first onset | JTD `downbeats.parquet` is in the original time base | **no** (P8) |
| T2 → T8 | `augment(n, semitones, alpha)` on NOTE ms; `quantize` | `JazzWindows` | yes |
| T3 → T6/T7 | `Tok.snap`, `Tok.encode` (no BOS/EOS) | `BOS + encode(snap(quantize(n))) + EOS` | yes |
| T3 → T13/T14/T15 | `Tok.decode(ids) -> (QNOTE, int)` | generate, music_metrics, covariates | yes |
| T3 (tests) → T3–T17 | `tok` fixture | location and source never specified; `load_tok()` defaults to the git-ignored `data/` | ~ (P5) |
| T4 → T5 | `RefIndex.query`, `grams` | `duplicate_edges(meta, fp_pairs)` with threshold 0.08 | yes |
| T4 → T6 | `ref_main.npz` and `ref_meta.parquet` (ref_id → source, piece_id) | `jtd_eval` = no match ≥ 0.08 with PiJAMA-**train** | ~ (P7): the id scheme must match `pijama_split.csv` |
| T4 → T7 | `RefIndex.load`, `FP_MAIN`, `FP_NOVOTE` (these include `vote`/`threshold` keys) | `process_member`; `finalize_heldout` builds a RefIndex from **decoded tokens (QNOTE ticks)** | **no** (P12, P6) |
| T5 → T6 | `pijama_split.csv`: `piece_id, artist, album_key, title_norm, split, has_title_in_train` | PiJAMA `pieces.parquet` carries the same columns plus `group = album_key` | yes |
| T6 → T7 | `TokenStore.append_writer(dir).add(ids, row)`, `.close()` | build_aria streaming | yes |
| T6/T7 → T8/T11/T15/T16 | `.ids(split) -> np.ndarray[int]`; Aria `pieces.parquet` has **no `piece_id`** | eval frames key on `piece_id`; T15 joins on `(piece_id, abs_index)` | ~ (P11) |
| T6 → T8 | `NoteStore.ids("train")` | `JazzWindows(store, tok, split)` has no way to restrict to `piece_ids` | **no** (P14) |
| T6 → T11/T13/T15 | guard inside `.ids()`; `check_test_access` uses a relative `results/` | evaluate, make_prompts, exit_analysis and adaptive_decode call `.ids()` before loading the model | yes |
| T6 → T14 | `downbeats.parquet(piece_id, t_s)` plus a beat span stored "somewhere" | `hcdf_downbeat_ratio(q, downbeats_s, span_s)`; `hcdf_contrast` also needs the pianist | **no** (P8) |
| T6 ↔ T16 | the guard compares sha256(`prereg.md`) with `prereg.sha256` | `prereg.py` writes `prereg.sha256` "con el commit de git"; no file format given | ~ (P10) |
| T7 → T16 | `heldout_score`, `split ∈ {train, heldout_dup, aria_val, aria_test}` | `robust(...)` on the Aria-test subset with score < 0.08 | yes |
| T8 → T11 | `eval_windows`, `collate_eval`, `fixed_subset(store, split, n_tokens, seed=0)` | `evaluate_pieces`, `train_subset` = 2M tokens | yes |
| T8 → T12 | `step_batches` yields `list[LongTensor]`; `jazz_step_batches` yields `list[(Long, Bool)]` | train loop (two batch shapes) | yes |
| T9 → T10 | `ModelConfig`, `build_model` | `param_counts`, FLOPs | yes |
| T9 → T12 | `LoopedLM.forward(ids, r)` (r required), `DepthSampler`, `.monitors()` | train, validation at r = 1/4/8 | yes |
| T9 → T12/T17 | `init_depth=20` by default; G8 needs l = 8 (Global Constraints) | nobody sets `init_depth=8` for G8, G8-s1 or smoke_gpt512 | **no** (P17) |
| T9 → T13 | `Block.forward(..., cache: KVCache \| None)` | `KVCache` is only created in T13 | ~ (P15) |
| T9 → T15 | `forward(readout="all")`; the first r − bptt_max iterations run under `no_grad` | `iterate_stats(r_max=16)` needs logits for all 16 iterations | ~ (P16) |
| T11 → T15 | `runs/X/eval/<split>_r<r>[_tokens].parquet` | "the `_tokens.parquet` of G20-FT s0": for a GPT, r is undefined | ~ (P21) |
| T11 → T16 | `<split>_r<r>.json` (from `summarize`) | `aggregate --phase val` reads `runs/ft_Lr_s0/eval/val_r*.json` | yes |
| T12 ↔ T17 | `RunConfig` fields | make_configs sets `on_diverge`, `init_from`, `branch_epochs`, `train_subset_tokens`, `piece_ids`, `core_norm`/`adapter_init` (in `model`) | ~ (P19: `branch_tol`, warmup per regime) |
| T12 ↔ T17 | `load_config`: the `ModelConfig` must equal the checkpoint's | the FT grid has dropout {0, 0.1} while PRE was saved with dropout 0 | **no** (P18) |
| T12 → T17 | exit codes 0, 3 (DIVERGED/SPIKE), 4 (DISKFULL) | run_queue branches on 3, 4 and other | yes |
| T12 → T16 | `val.csv` slow evals (r = 1, 8) | `aggregate --phase pre` → `recurrence_pre.json` "at the end of PRE" | ~ (P20) |
| T13 internal | `generate(..., exit_tau, max_batch=32)` | `alloc_caches(adaptive=True)` requires B = 1 | ~ (P22) |
| T13 → T15 | `LoopedLM.step(ids_t, caches, r, exit_tau, r_max)` | adaptive_decode | yes |
| T14 → T15 | `hcdf`, `onset_groups(tol_ticks=3)`, `estimate_chords`, `chord_degree` | covariates | yes |
| T14 → T16 | `h5_mode.json {mode, date, sha256}`; `hcdf_validation.json {..., passes}` | prereg reads the mode and its git history; `h5_decision(hcdf_valid=passes)` | yes |
| T15 → T16 | `h5_decision(fit, placebo, hcdf_valid, recurrence_ok, mode, min_coef)` | `test_interpretation_flags` calls it | yes |
| T16 internal | `h4_check(bits_by_r, notes, groups, rstar, ...)` | its text and test require a `recurrence_ok` input, which is not in the signature | ~ (P24) |
| T15 → T16 | `tau.json` | prereg, adaptive_decode; no schema given | ~ (P25) |
| T17 → T16/T17 | `recurrence_check.json`, `lr_choice.json`, `ft_choice.json`, `scr_choice.json` | make_configs (`core_norm`/`adapter_init`, LR, chosen config), `interpretation_flags` (`recurrence_ignored`), prereg, cleanup | ~ (P25): no schemas |
| T16 → T16 | `recurrence_pre.json` (per-arm `ignored`) | `interpretation_flags` "marks the arm" | ~ (P25) |
| T17 → T12/T16 | `<name>_lr2` replacement runs | `make_configs --phase ft` (`init_from=runs/pre_<arm>/final.pt`, LR × PRE LR), `test_runs.txt`, aggregate | **no** (P27) |
| T17 internal | `sweep_planb` configs | naming convention only covers `sweep_<arm>_lr<lr>`, so names collide with the original sweep | **no** (P26) |
| T17 → T14 | run names `smoke_gpt512`, `smoke_Lr_overfit` | `set_h5_mode` / prereg treat `smoke_*` as exempt | yes |
| T17 → T6/T11 | static test: no `model_free=True` in the model scripts | T14 `validate_hcdf` and T6 `validate_tokenizer` (no model) are allowed to pass it | yes |

## 2. Per-task internal consistency

| Task | Tests listed / stated count | Internal issues |
|---|---|---|
| T1 | 7 / 7 ✓ | `ensure_cc` "sets CC" vs `test_check_env_fails_without_cc` (P1, already ruled); caches written outside the project (P2) |
| T2 | 15 / 15 ✓ | `test_quantize_dedupe_sort` contradicts the dedupe rule (P3); conftest is modified without being listed, and the units of `fold_sustain` intervals are unstated (P4) |
| T3 | 8 / 8 ✓ | `tok` fixture and the `Tok` constructor are unspecified (P5) |
| T4 | 7 / 7 ✓ | Step 3 asks to mark an "integration test" `@data` that the test list does not contain (P6) |
| T5 | 5 / none stated | ok (`piece_id` ← canonical `id`) |
| T6 | 6 / none stated | `download.verify` is tested but missing from Interfaces; `validate_tokenizer` uses `.ids("all")` without `model_free=True`; JTD store paths are not stated (P9) |
| T7 | 4 / none stated | `finalize_heldout` "exits with 1" though it is a function (P12) |
| T8 | 9 / none stated | the BOS/EOS rule differs from spec §5.4, so `test_jazz_window_types` is ambiguous (P13) |
| T9 | 10 (1 gpu) / none stated | ok, apart from P15 and P16 |
| T10 | 3 / none stated | ok |
| T11 | 6 / none stated | GPT output file naming (P21) |
| T12 | 12 (1 gpu) / none stated | `branch_tol` is used but missing from the RunConfig field list; seed for SCR init (P19) |
| T13 | 9 / none stated | adaptive generation with B > 1 (P22) |
| T14 | 10 / none stated | ok |
| T15 | 9 / none stated | `test_wcb_size` uses `n_wcb=499`, but `fit_h5` has no such parameter (P23) |
| T16 | 13 / none stated | `h4_check` has no `recurrence_ok` (P24) |
| T17 | 9 / none stated | `test_make_configs_counts` needs input jsons but has no `tmp_path` (P28) |
| T18 | 3 / none stated | ok |

## 3. Global Constraints and defects a reviewer would flag

| Item | Status |
|---|---|
| "Nada se escribe fuera de la carpeta" | pip, inductor, triton, zig and HF caches write under `~` or `/tmp` (P2) |
| `pytest -m "not data"` without downloads | `load_tok()` defaults to `data/` (P5); otherwise fine |
| Output-projection init l = 8 in G8 | never set (P17) |
| Warmups 1000/150/100/200 per regime | no task assigns them (P19) |
| `seed` drives the init in SCR | T12 never says so (P19) |
| `on_diverge` halve_lr / drop | consistent across T12 and T17; the downstream naming of `_lr2` runs is missing (P27) |
| Vacuous tests | none found: every comment-only test states a checkable expectation (T1's vacuous "CC" assertion was already fixed in review) |
| Self-contradicting test | T2 `test_quantize_dedupe_sort` (P3) |

## Findings and proposed rulings

**P1 (T1, resolved).** The interface says `ensure_cc` sets `CC` whenever there is no gcc, which would overwrite the bogus `CC` that `test_check_env_fails_without_cc` sets up. Already ruled in the ledger: `ensure_cc` respects a preset `CC`. No action needed.

**P2 (T1 done, T6, T12).** Global Constraints forbid writing outside the project, but these write outside it: the pip cache (`~/.cache/pip`), `hf_hub_download`'s default cache (`~/.cache/huggingface`, **5.4 GB**), TorchInductor (`/tmp/torchinductor_*`), Triton (`~/.triton`) and zig (`~/.cache/zig`).
- Ruling, T6: call `hf_hub_download(..., local_dir="data/raw/aria")` (huggingface_hub ≥ 0.23 then keeps its metadata under `local_dir/.cache`). This is mandatory, because a 5.4 GB file outside the project also escapes the disk checks.
- Ruling, compiler caches: treat them as tool caches. Optionally, the T12 train entrypoint sets `TORCHINDUCTOR_CACHE_DIR`, `TRITON_CACHE_DIR` and `ZIG_GLOBAL_CACHE_DIR` under `<root>/.cache/` and adds `.cache/` to `.gitignore`.
- No T1 rework.
- Cost if wrong: one ignored 5.4 GB file in `~`, and the constraint is violated.

**P3 (T2).** `test_quantize_dedupe_sort` puts two C4 notes at 3 ms and 7 ms and expects one note. They round to ticks 0 and 1, so the (onset, pitch) keys differ and the spec (§5.3 step 4) keeps both.
- Ruling: use onsets 3 ms and 4 ms, which both round to tick 0, and expect one note, the longer. Add an assertion that 3 ms and 7 ms give two notes at ticks 0 and 1.
- Cost if wrong: an implementer bends `quantize` to pass the test and breaks the spec's dedupe.

**P4 (T2).**
- `tests/conftest.py` is modified (adding `make_midi_bytes`) without appearing in T2's file list. Ruling: allowed; record it as Modify.
- `pedal_intervals` returns seconds while `fold_sustain(n: NOTE ms, intervals)` works in ms. Ruling: `fold_sustain` takes intervals in seconds and converts them ×1000 internally; the result is rounded to integer ms, within the ±1 ms tolerance of the reference test.
- The reference `pedal_intervals(score_sec, t_end)` has a different signature from the plan's `(times_s, values, t_end)`. Copy the fixture verbatim and adapt the inputs in the test.
- Cost: low.

**P5 (T3, and every later task that uses `tok`).** The `tok` fixture and the `Tok` constructor are unspecified, and `load_tok()` defaults to `data/tokenizer/tsd10ms.json`. That file is git-ignored and only built in Phase 1, while T8–T17 are implemented during Phase 1.
- Ruling: `Tok.__init__(self, tsd: miditok.TSD)`; `load_tok(path)` returns `Tok(miditok.TSD(params=path))`; in `tests/conftest.py`, `@pytest.fixture(scope="session") def tok(): return Tok(build_tokenizer())`.
- No non-`data` test may read `data/`.
- Cost if wrong: `pytest -m "not data"` fails on a fresh clone.

**P6 (T4).**
- Step 3 asks to mark "the integration test" `@pytest.mark.data`, but the test list has none, and "PASS (7)" covers only the synthetic tests. Ruling: add `test_calibration_thresholds` (`@data`): run `calibrate_fingerprint` on the real zips and expect exit 0. That makes 7 non-data tests plus 1 data test.
- `FP_MAIN` and `FP_NOVOTE` carry `vote`/`threshold` keys that `grams()` does not accept. Ruling: never `**`-splat them into `grams`; pass `n_gram` and `win_ms` explicitly.
- Cost: low.

**P7 (T4/T5/T6).**
- `ref_meta.parquet` has a `piece_id` column, but T4 runs before T5. Ruling: for PiJAMA, `piece_id` = the canonical CSV `id`, which is the same id `make_splits` writes to `pijama_split.csv`. For JTD, use the JTD piece key used in `data/corpus/jtd/pieces.parquet`.
- `jtd_eval` must count only hits on refs with source ∈ {Hawthorne, Kong} and split == train. This excludes JTD's self-matches and PiJAMA val/test.
- Cost if wrong: every JTD piece self-matches, so the `jtd_eval` split comes out empty or wrong.

**P8 (T6 → T14, high).** `clean()` subtracts the first onset (an addition in T2 that spec §5.3 does not mention). The JTD downbeats (`beats.csv`) and the beat span are in the original time base, so stored notes and downbeats are misaligned by `t0`. The storage location of the "beat span per piece" is also not named.
- Ruling: `build_jazz_corpus` records `t0_s` per piece in `pieces.parquet` (PiJAMA and JTD). JTD's `downbeats.parquet(piece_id, t_s)` is written already shifted (`t_s − t0_s`). The span goes into the JTD `pieces.parquet` as `beat_start_s`, `beat_end_s` (shifted), with `group` = pianist.
- `validate_hcdf` quantizes the NoteStore notes (ms → QNOTE) before calling the `hcdf*` functions, which take QNOTE.
- Cost if wrong: HCDF validation runs on misaligned downbeats, the contrast collapses, and H5 becomes "no interpretable" with no visible error.

**P9 (T6).**
- `download.verify(path, expected, algo="md5")` is tested but missing from Interfaces. Ruling: add it, with md5 for Zenodo and sha256 for HF.
- `validate_tokenizer.py` must call `.ids("all", model_free=True)`; the plan text omits the flag, and Global Constraints require it.
- JTD stores live at `data/corpus/jtd/notes/` and `data/corpus/jtd/tokens/`, mirroring PiJAMA.
- Cost: low.

**P10 (T6 ↔ T16).** The file format of `prereg.sha256` is undefined (T16 adds "con el commit de git").
- Ruling: `prereg.sha256` uses `sha256sum` format, `<hex>  prereg.md\n`. The guard reads the first whitespace token. The git commit goes inside `prereg.md`, not in the sha file.
- T6's test should write the file in that format.
- Cost if wrong: after the prereg, the guard keeps refusing the test splits, or accepts any file.

**P11 (T6/T7/T11/T15/T16).** The meaning of `piece_id` is ambiguous. Aria's `pieces.parquet` has no `piece_id`; PiJAMA's `piece_id` is the canonical `id`; `.ids()` returns ints.
- Ruling: `.ids()` returns **row positions** in the store. Every downstream frame (`evaluate_pieces`, the per-token frame, `iterate_stats`, covariates) uses `piece_id` = row position. Source ids stay in `pieces.parquet` (PiJAMA `piece_id`, Aria `file_id`/`seg`).
- Invariant: the NoteStore and the TokenStore of the same source share row order, since both are written in one loop. T15 and T16 index `store.pieces.iloc[piece_id]` for `group` and `has_title_in_train`.
- Cost if wrong: misaligned joins in H5 and the memorization gap.

**P12 (T7).**
- `finalize_heldout` decodes tokens to QNOTE (10 ms ticks), but `grams`/`skyline` expect NOTE_DTYPE in ms. Ruling: a local helper in `aria.py` converts QNOTE to NOTE (onset_ms = onset·10, dur_ms = dur·10). Do not change T2's API.
- `process_member` must likewise fingerprint the cleaned ms notes, not QNOTE.
- `finalize_heldout` is a function: it writes `HELDOUT_SMALL` and returns `{"heldout_small": True, ...}`, and `build_aria.py` exits 1 on that. The test checks both.
- Cost: low.

**P13 (T8 vs spec §5.4).** Spec §5.4 step 5 says: "if k = 0, prepend BOS; if the window reached the end of the piece, append EOS", whatever the window type. The plan attaches BOS only to start windows and EOS only to end windows. Short pieces (n < 560 notes, where interior k ~ U{0..0}) therefore get BOS under the spec. As a result, `test_jazz_window_types`' "5 % ±1 begin with BOS" fails on stores with short pieces.
- Ruling: follow the spec (BOS iff k = 0, EOS iff the end of the piece is reached). `test_jazz_window_types` uses only pieces with n > 1,400 notes, so that interior windows never start at 0 or reach the end, or it counts by window type through a debug attribute.
- `test_jazz_bos_eos_pad` (short piece → BOS…EOS PAD) then holds for any window type, consistent with the spec.
- Cost if wrong: SCR rarely sees BOS/EOS for short pieces (a small bias), and the test is flaky.

**P14 (T8 → T12/T17).** `smoke_Lr_overfit` uses `RunConfig.piece_ids`, but `JazzWindows` has no way to restrict pieces.
- Ruling: add `piece_ids: Sequence[int] | None = None` to `JazzWindows` in T8. If it is set, use those rows instead of `store.ids(split)`; with `augment=False` the windows have no transposition or stretch.
- Cost: low, though without it T12 has to modify `data.py`.

**P15 (T9/T13).** `Block.forward(..., cache: KVCache | None = None)` names a class that only T13 creates.
- Ruling: T9 adds the parameter, typed as a forward-reference string, and raises `NotImplementedError` if it is not None. T13 defines `KVCache` in `model.py` and implements the cache path.
- Cost: none.

**P16 (T9/T15).** With `readout="all"` and r > `bptt_max`, the first r − 8 iterations run under `no_grad`, but `iterate_stats(r_max=16)` needs logits for every iteration.
- Ruling: `readout="all"` returns logits for all r iterations, including the no-grad ones. Extend `test_readout_all_matches_forward_each_r` to r = 10 with `bptt_max=8`.
- Cost if wrong: KL arrays come out short or wrong for i ≤ 8.

**P17 (T9/T12/T17).** Global Constraints set the output-projection init with l = 8 in G8 and l = 20 elsewhere. `ModelConfig.init_depth` defaults to 20, and nothing sets 8 for G8 or G8-s1.
- Ruling: `make_configs` sets `init_depth = n_layers` for GPT arms (G8 → 8, G20 → 20, smoke_gpt512 → 8) and 20 for looped arms. `test_make_configs_counts` asserts this.
- Cost if wrong: G8 starts with output projections 1.58× too small, which shifts the H0/ρ comparisons.

**P18 (T12/T17, high).** `load_config` requires the config's `ModelConfig` to equal the checkpoint's. Spec §7.4 has an FT dropout grid of {0, 0.1}, and PRE checkpoints are saved with dropout 0. Every FT config with dropout 0.1 (and every Lr config if any `r_*` field differs) would fail.
- Ruling: compare only the **architecture** fields: `arch, d, n_heads, d_ff, vocab, ctx, n_layers, prelude, core, coda, rope_theta, adapter_init, core_norm`. Exclude `dropout`, `r_mode`, `r_fixed`, `r_mean`, `r_sigma`, `r_cap`, `bptt_max` and `init_depth`.
- `test_init_from_arch_mismatch` (a `core_norm` mismatch) still raises. Add a case: a dropout difference → ok.
- Cost if wrong: half of Phase 5 refuses to start.

**P19 (T12/T17).**
- `branch_tol` is used in T12's branch protocol and test but is missing from the `RunConfig` field list. Ruling: add `branch_tol: float = 0.002`.
- Warmups per regime (smoke 150, sweep 150, pre 1000, ft 100, scr 200) and the SCR init seed (`seed`, not `model_seed`, Global Constraints) are not assigned. Ruling: `make_configs` sets `warmup_steps`; `train()` seeds the model init with `model_seed` when `regime ∈ {smoke, sweep, pre}` and with `seed` when `regime == "scr"` (FT loads the init from the checkpoint).
- Cost if wrong: wrong schedules, or SCR seeds that share the same init, which halves the meaning of SCR's noise estimate.

**P20 (T12 → T16).** `recurrence_pre.json` needs Aria-val bpn at r = 1 and r = 4 "at the end of PRE", but the last slow eval may land well before the last step.
- Ruling: `train()` always runs a final full (slow) validation after the last step in sweep and pre, logged in `val.csv` with `phase=final`. `aggregate --phase pre` and `select_lr` read that row.
- Cost: low, but otherwise the recurrence rule reads a stale point.

**P21 (T11 → T15/T16).** The eval file name is `<split>_r<r>`, and a GPT has no r.
- Ruling: GPT runs write `<split>.parquet`, `.json` and `_tokens.parquet` (no r suffix); looped runs write `<split>_r<r>…`. T15 reads `runs/ft_G20_s0/eval/test_tokens.parquet`. Glob `val_r*.json` only on Lr runs (as the plan already does).
- Cost: low, though it otherwise breaks the T15 join path.

**P22 (T13).** With `exit_tau` set, `generate(..., max_batch=32)` would call the adaptive path with B > 1, which `alloc_caches` forbids.
- Ruling: when `exit_tau is not None`, `generate` uses chunks of 1 and `alloc_caches(adaptive=True, r_max=r_max)`.
- Cost: low.

**P23 (T15).** `test_wcb_size` uses `n_wcb=499`, but `fit_h5` fixes 9,999 replications and has no such parameter.
- Ruling: `fit_h5(df, hcdf_col="hcdf", n_wcb=9999, seed=0)`.
- Cost: none.

**P24 (T16).** The text of `h4_check` and `test_interpretation_flags` require a `recurrence_ok` input that the signature lacks.
- Ruling: `h4_check(bits_by_r, notes, groups, rstar, recurrence_ok=True, n_boot=10_000, seed=0)`. With `False`, it returns `{"passes": None, "label": "no interpretable", ...}`.
- Cost: none.

**P25 (T15/T16/T17).** No json schemas are defined for the files that cross tasks. Rulings:

`recurrence_check.json`:
```
{"plan": "original"|"B"|"none",
 "passes": bool,
 "recurrence_ignored": bool,
 "core_norm": "pre"|"sandwich",
 "adapter_init": "identity_e"|"random",
 "arms": {"L4"|"Lr": {"lr", "bpn_r1", "bpn_r4", "rel_gap", "wh_we_ratio", "triggered"}}}
```
- `make_configs` reads `core_norm` and `adapter_init` directly. `plan: "B"` with `passes: false` means "run sweep_planb next"; `plan: "B"` with `passes: true` means "use plan B".

Other files:
- `lr_choice.json`: `{"G8": lr, "G20": lr, "L4": lr, "Lr": lr, "plan": ...}`.
- `ft_choice.json` / `scr_choice.json`: `{arm: {"run", "lr", "dropout", "branch_epoch", "val_bpn", "tokens_seen"}}`.
- `recurrence_pre.json`: `{arm: {"bpn_r1", "bpn_r4", "rel_gap", "ignored"}}`.
- `tau.json`: `{"tau_star", "target_mean", "mean_depth", "by_type": {...}, "huginn": {"5e-4": ..., "1e-3": ...}}`.

Cost if wrong: T16 and T17 implementers each invent a different schema, and the mismatch only surfaces in Phase 3.

**P26 (T17).** The `sweep_planb` runs have no naming rule. Under `sweep_<arm>_lr<lr>`, the plan-B L4/Lr runs at the same LR as an original sweep run (e.g. 1e-4 or 2e-4) collide with it, so run_queue would skip them as DONE.
- Ruling: name them `sweep_<arm>B_lr<lr>` (e.g. `sweep_L4B_lr1e-4`). `select_lr` reads plan-B runs for L4/Lr when `recurrence_check.plan == "B"`.
- Cost if wrong: plan B silently never runs.

**P27 (T17 → T12/T16).** A `halve_lr` restart creates `<name>_lr2`, but `make_configs --phase ft` hardcodes `init_from=runs/pre_<arm>/final.pt` and an LR × the PRE LR, and `test_runs.txt` and aggregate list the base names.
- Ruling: add a helper `resolve_run(name) -> Path` in `scripts/run_queue.py`, importable as `scripts._runs`: it returns `runs/<name>_lr2` when `runs/<name>` has DIVERGED/SPIKE and `<name>_lr2` has DONE. `make_configs`, `prereg` and `aggregate` use it. The FT LR base is the LR in the resolved PRE run's `config.yaml`.
- Cost if wrong: FT starts from a missing or diverged checkpoint (it fails loudly, or worse, silently uses the original LR).

**P28 (T17).** `test_make_configs_counts` has no `tmp_path`, but the `pre`, `ft`, `ft_seeds`, `scr` and `scr_seeds` phases read `results/phase0_bench.json`, `lr_choice.json`, `ft_choice.json`, `scr_choice.json` and `recurrence_check.json`.
- Ruling: give `make_configs` `--root`/`--results` arguments; the test writes fixture jsons (P25 schemas) into `tmp_path`.
- Cost: none.

Affecting Tasks 1–3: P1 (resolved), P2 (T1 part needs no action), P3, P4, P5.
