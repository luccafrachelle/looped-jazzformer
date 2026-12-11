# SDD ledger — plan: /home/lfrachelle/jazz-looped/docs/superpowers/plans/2026-12-10-jazz-looped.md

Spec: /home/lfrachelle/jazz-looped/PLAN.md
Branch: impl/jazzloop (main = cce669e, plan docs only)

Task 1: implementer done ba011d8 (DONE_WITH_CONCERNS: pytest --ignore-installed, ensure_cc respects preset CC, filterwarnings, gpu autoskip); review pending
Task 1: review — spec ❌ (1 Important: vacuous "CC" assertion in test_check_env_fails_without_cc)
Task 1: Ruling: ensure_cc respects a preset CC — needed so the missing-CC test can reach check_env on a gcc-less machine; brief's own test still passes — cost if wrong: none.
Task 1: Ruling: requirements.lock (plan-mandated pip freeze) captures the whole layered main venv + absolute paths — fix: freeze only .venv's own site-packages (--path, --exclude-editable) and add comment header lines with torch/triton/cuda from the main venv — cost if wrong: a less complete lock.
Task 1: minor (deferred): broad filterwarnings for torch DeprecationWarning (add comment naming it); ROOT=parents[2] assumes editable install; ensure_cc doesn't check tools/cc exists; possible CC env leak in test; gpu tests autoskip w/o CUDA.
Task 1: fix round 1/5 (3 addressed, 0 open; commits ba011d8..67c0d0e)
Task 1: complete (commits cce669e..67c0d0e, review clean)

## Preflight (table + findings in preflight.md)
Ruling: P1–P28 accepted as proposed in preflight.md (P2: compiler/HF caches go under <root>/.cache or data/raw, .cache/ gitignored) — spec is authority; proposals align with it — cost if wrong: localized rework.
Ruling map (carry into dispatches): T2:P3,P4 | T3:P5 | T4:P6,P7 | T5:P7 | T6:P2,P7,P8,P9,P10,P11 | T7:P11,P12 | T8:P13,P14 | T9:P15,P16,P17 | T11:P11,P21 | T12:P2,P18,P19,P20 | T13:P15,P22 | T14:P8 | T15:P11,P16,P21,P23,P25 | T16:P10,P11,P24,P25,P27 | T17:P17,P19,P25,P26,P27,P28

Task 2: implementer done 235cb15 (DONE_WITH_CONCERNS: two tests rebuilt as arrays due to symusic same-pitch note-off pairing; fixtures/__init__.py)
Task 2: minor (deferred): read_midi docstring re symusic same-pitch re-pairing; test_fold_never_shortens assert note[1]; augment dur can round to 0 (clean fixes)
Task 2: complete (commits 67c0d0e..235cb15, review clean)
Task 3: implementer done 5ba6066 (DONE: no isolated RED captured)
Task 3: minor (deferred): dead _dur_ids/_pitch_ids/_vel_ids; violation counting can multi-count one misplaced token (relevant if T13/T14 report violation rates — tell them); Velocity_65 test hack; snap lacks direct tests; encode does not check snapped input
Task 3: complete (commits 235cb15..5ba6066, review clean)
Task 4: implementer done e4a6367 (DONE_WITH_CONCERNS). CARRY TO T6: build_ref_index has optional --jtd-notes long-form parquet (piece_id,onset_ms,dur_ms,pitch,vel); ref_meta.parquet has source in {PiJAMA,JTD} + transcription in {hawthorne,kong,jtd}; jtd_eval filter must use both (P7). hash = deterministic uint64 mix (not Python hash).
Task 4: minor (deferred): no test pinning min-normalization and +-1 bin tolerance; unused name arg in calibrate run_config; files not closed; results/ relative to cwd; RefIndex.build assumes unique hashes per ref
Task 4: complete (commits 5ba6066..e4a6367, review clean)
Task 5: implementer done 641a133 (DONE_WITH_CONCERNS: album_key = merged group root label; has_title_in_train True for train rows; own read_pijama_csv)
Task 5: review — spec ❌ (Important: test_canonical_reproduced vacuous, compares canon to itself)
Task 5: Ruling: album_key must be deterministic (lexicographically smallest member artist|album of the merged group) and hours summed in seconds then /3600 (exact port) — album_key feeds T6 bootstrap groups; cost if wrong: none
Task 5: minor (deferred): no consistency check of album_key groups vs canonical split when recomputation differs; nested brackets in normalize_title
Task 5: fix round 1/5 (3 addressed, 0 open; commits 641a133..0b10cf8)
Task 5: complete (commits e4a6367..0b10cf8, review clean)
Task 6: implementer done 82ff9d3 (DONE_WITH_CONCERNS). RUNBOOK TODO: rerun build_ref_index.py --jtd-notes data/corpus/jtd/notes_long.parquet after build_jazz_corpus, before build_aria. HF_HOME pinned under data/raw/.hf_home. JTD zip field names unverified (fallbacks). Guard resolves results/ relative to cwd.
Task 6: review approved (no Critical/Important). Ruling: promote minors 1-3 to a fix round because later tasks build on them: guard anchored to project root (prereg integrity), unknown split name raises, Writer.close checks row count (T7 streaming relies on P11 alignment) — cost if wrong: one small extra round.
Task 6: minor (deferred): first_kept_onset_ms unused max_dur_ms + duplicated clean filters; exclusion counts not printed; all-excluded KeyError; JTD duplicate basenames; midi_filepath prefix assert; fetch .part 416/corrupt resume; HF_HOME env leak in tests; validate_tokenizer empty decode. Whole-branch review: grep downstream for direct pieces["split"] filtering.
Task 6: fix round 1/5 (3 addressed, 0 open; commits 82ff9d3..a2a236b)
Task 6: complete (commits 0b10cf8..a2a236b, review clean). CARRY: KNOWN_SPLITS={all,train,val,test,test_title_disjoint,jtd_eval,heldout,heldout_dup,aria_val,aria_test}; guard.RESULTS_DIR = project root results (monkeypatch in tests); Writer.close(pieces) checks row count.
Task 7: implementer done 540332a (DONE_WITH_CONCERNS: finalize_heldout tokenizer kwarg; spawn pools; bounded imap; segfault would hang Pool.imap; heldout files matching PiJAMA/JTD still land in aria_val/test)
Task 7: review — spec ❌, 3 Important: (1) abort paths deadlock (feeder.stop set after Pool exit); (2) worker segfault hangs imap, no timeout; (3) leaking heldout files land in aria_val/test
Task 7: Ruling: (3) follow spec §4.6 (held-out drawn from P-all, which excludes PiJAMA/JTD matches): leaking held-out files get split "heldout_leak" (added to corpus KNOWN_SPLITS), never in train/eval — brief contradicted spec — cost if wrong: ~5-10 files dropped.
Task 7: minor (deferred): dedup queries leaking train rows too (conservative); onset_errors_ms duplicated from validate_tokenizer; raw int token counts in corpus_stats.md
Task 7: fix round 1/5 (3 addressed, 1 new Important open — --skip out/stuck_members.txt deleted before read; commits 540332a..77d8888)
Task 7: Ruling: also fix timeout semantics (per-chunk; document, first chunk excludes startup or larger default) and narrow stuck list to oldest in-flight member — a false abort in the 40-min real run would waste time; cost if wrong: small.
Task 7: fix round 2/5 (3 addressed, 0 open; commits 77d8888..a8c813a)
Task 7: complete (commits a2a236b..a8c813a, review clean). CARRY: split "heldout_leak" exists; build_aria --timeout/--startup-timeout/--skip (runbook: rerun with --skip data/corpus/aria/stuck_members.txt on abort).
Task 8: implementer done 43b9a9b (DONE_WITH_CONCERNS: no strict RED; collate_eval(windows,pad,seq_len) -> (ids,score_from,score_mask); eval_windows -> (window,s); JazzWindows.sample(j)->(ids,mask,info); window_types test 10k samples ~100s => ~4ms/sample, possible FT/SCR CPU bottleneck)
Task 8: review — Needs fixes: Important piece_ids bypasses test guard; vacuous PAD assertion test_data.py:197 (treated Important per rubric)
Task 8: minor (deferred): DataLoader fork with torch threads (warning filtered) — T12 keep workers>0, consider multiprocessing_context; n_windows==0 div0 + mask length check; empty window after shift0 bare error; epoch wrap repeats order silently; no RED evidence
Task 8: fix round 1/5 (2 addressed, 0 open; commits 43b9a9b..20f6ab6)
Task 8: complete (commits a8c813a..20f6ab6, review clean). CARRY: collate_eval(windows,pad,seq_len)->(ids,score_from,score_mask); eval_windows->(window,s); jazz_step_batches workers=8 (keep >0 in T12).
Task 9: implementer done 4306b8c (DONE_WITH_CONCERNS: head fp32 no autocast; QK-norm/RoPE fp32; adapter out cast fp32; dropout on branch outputs only; Block(cfg,norm); LoopedLM.forward requires r)
Task 9: minor (deferred): CARRY T12: set torch.backends.cuda.matmul.allow_tf32=True / set_float32_matmul_precision("high") (fp32 head); fp32 QK-norm/RoPE memory in eager (bench must run compiled); dropout placement (branch outputs) -> note in prereg (T16); GPT ignores looped-only fields (make_configs must not set them on GPT); token_cos monitor every forward incl PAD; redundant KVCache quotes
Task 9: complete (commits 20f6ab6..4306b8c, review clean)
Task 10: implementer done d556c91 (DONE_WITH_CONCERNS: Lr(r) tolerance relaxed for r>12; vocab 676 used)
Task 10: minor (deferred): vacuous set assertion in test_pln_distribution + no cross-check pln vs DepthSampler; infer r=None uses r_fixed; pln_distribution 2M samples uncached
Task 10: complete (commits 4306b8c..d556c91, review clean)
Task 11: implementer done 2f39058 (DONE_WITH_CONCERNS). CARRY T12: checkpoint weights files {best,final}.pt = {'model': state_dict, 'model_cfg': asdict(ModelConfig)} loaded weights_only=True; evaluate defaults best.pt else final.pt. UnigramByType = P(type|prev type)*P(v|type) (check spec)
Task 11: minor (deferred): UnigramByType definition undocumented in floor json; evaluate.py silently builds tokenizer if file missing (should error — fix in final wave); --ngram refit per run needs ckpt; duplicate if k>=2; dead file_id fallback; summarize div0 on empty
Task 11: complete (commits d556c91..2f39058, review clean)
Task 12: implementer done bfd4171 (DONE_WITH_CONCERNS: extra RunConfig fields data_dir/tokenizer/data_workers; val_sets default by regime; branch eval stride seq_len//2; pre requires final_dtype fp32; smoke overfit must set val_sets: []; init loss ~17 nats (tied emb x sqrt(d) self-token logit))
Task 12: review — Needs fixes: Important resume RNG (lazy generator iter draws CPU RNG after restore)
Task 12: Ruling: include cheap robustness fixes in round 1: write DONE before unlinking last.pt; ALERT_NORECUR idempotent; fsync tmp before os.replace — run_queue (T17) relies on DONE/last.pt state; cost if wrong: none
Task 12: minor (deferred): fork-after-CUDA warning (consider forkserver ctx in jazz_step_batches); GpuPoller silent OSError; smoke val_sets default (T17 must set val_sets: [] for overfit); thin RED evidence; init loss ~17.5 nats is spec-mandated (tied emb + final norm), expect large warmup grad norms
Task 12: fix round 1/5 (4 addressed, 0 open; commits bfd4171..af1e327)
Task 12: minor (deferred): fresh start _new_iter(0) before _seed_all (loader base seed unseeded; swap lines); verify train() short-circuits on DONE
Task 12: complete (commits 2f39058..af1e327, review clean)
Task 13: implementer done 56770ab (DONE_WITH_CONCERNS: adaptive ~42 tok/s GPU one token at a time; .mid holds continuation only; loader moved to jazzloop.model.load_checkpoint; generate returns continuation only; chunk k seed+k)
Task 13: review approved. Ruling: promote minors 1-3 (boundary decode at prompt seam + prompt+continuation MIDI; EOS handling; sandwich cached test) — T14 metrics (validity, tonal consistency) and T18 clips build on them; cost if wrong: one small round
Task 13: minor (deferred): test_generated_decodes near-vacuous; ruff not run; fixed-depth tok/s unmeasured (record in Phase 6)
Task 13: fix round 1/5 (3 addressed, 0 open; commits 56770ab..cebea11)
Task 13: complete (commits af1e327..cebea11, review clean). CARRY T14: generate outputs p*_s*.mid (continuation), p*_s*_full.mid (prompt+cont), ids.npz raw, stats.json eos_pos/eos_count/n_tokens_decoded/violation_rate; Tok.decode_split(ids, seam).
Task 14: implementer done f65cd05 (DONE_WITH_CONCERNS: integer HCDF frames vs reference float floor; self-chosen metric defs; set_h5_mode rewritable before non-smoke runs)
Controller: copied critic scripts to notes/research/scripts_critic (commit above) — HCDF reference for prereg history
Task 14: review — Needs fixes: Important mean OA row includes n_notes and exploratory chord_tone_ratio
Task 14: Ruling: exact-integer HCDF frame floor KEPT (bug fix within definition; prereg must disclose: 10 ms quantized input, integer floor, 20 realizations/10k resamples vs 1/2k, min_notes after clean). Also fix in round: T matches reference; set_h5_mode refuses overwrite without --force; null test robust to RNG order; count bootstrap NaNs.
Task 14: minor (deferred): hcdf_peaks_per_s time base; gen dir named real collision; offset cross-check ids.npz vs prompts
Task 14: fix round 1/5 (5 addressed, 0 open; commits 42502f0..20d00a1)
Task 14: complete (commits cebea11..20d00a1, review clean). CARRY T16 prereg: HCDF implementation differences to disclose (10 ms quantized input via project clean/t0, exact-integer frame floor, 20 realizations / 10k resamples vs 1 / 2k, min_notes after clean); reference scripts at notes/research/scripts_critic/.
Task 15: implementer done 13c1d52 (DONE_WITH_CONCERNS). CARRY T16: swap exit_analysis script's local recurrence_ok (recurrence_pre Lr.ignored / recurrence_check plan==none) for stats.interpretation_flags. CARRY T17: exit_analysis finds seed runs by _s<k> suffix; swap to resolve_run (P27).
Task 15: review — Needs fixes: Important mixed-type secondary contrasts use within-type entropy deciles
Task 15: Ruling: also in round: recurrence_ok raises on missing/ambiguous inputs (until T16); decision uses seed 0 explicitly; verify h5_mode sha256 vs hcdf_validation.json; export H5_ANALYSIS_CHOICES constant (standardization scale, first_in_group, post_silence def, HCDF frame, polyphony def, row dropping + coverage, two-sided p_wcb, CR1 K) for T16 prereg to copy — preregistration must fix analyst choices.
Task 15: minor (deferred): chord estimate includes predicted note (exploratory, note in report); placebo fallback for short pieces; Webb weights if few test albums
Task 15: fix round 1/5 (5 addressed, 0 open; commits 13c1d52..e36bb71)
Task 15: minor (deferred): H5_ANALYSIS_CHOICES missing p95 interpolation + decile tie-break; placebo entry hardcodes 99
Task 15: complete (commits 20d00a1..e36bb71, review clean)
Ruling (T16/T17): resolve_run(name) lives in src/jazzloop/runs.py, created in T16 (prereg/aggregate need it); T17 run_queue/make_configs import it — P27 named scripts/_runs but the package is the right home; cost: none.
Task 16: implementer done 02dca00 (DONE_WITH_CONCERNS: test_rstar value corrected; robust uses subset point sign; title-disjoint from has_title_in_train; h5_mode timing via file mtimes; prereg hashes ~10GB ckpts)
Task 16: review — Approved w/ 2 Important (treated as fix loop): mtime-based h5 timing check; FT/SCR/H3 accept <3 seeds silently
Ruling: brief test_rstar example wrong by PLAN §8.1 rule; implementer corrected test value (2.494) — accepted.
Ruling: plan:"none" in recurrence_check.json means plan B also failed (T15/T16 reading); T17 writer must match.
Ruling (T17): Phase-0 bench and any non-training tooling must not create runs/<name> dirs other than runs/smoke_* (set_h5_mode/prereg treat them as non-smoke runs).
Task 16: in round also: rec_ok strict; prereg refuses missing chosen config/FT arm; H0 not subject to H1–H3 robustness rules, SCR rows descriptive; _percentile_ci reports dropped; aggregate final calls check_test_access; flag-application test.
Task 16: minor (deferred): weak assertions in test_stats.py:568 and h4 passes in (True,False)
PAUSED by user (2026-12-11) during Task 16 fix round 1: implementer stopped mid-round; uncommitted edits in scripts/prereg.py scripts/aggregate.py src/jazzloop/stats.py tests/test_stats.py. To resume: resume the T16 implementer with the round-1 message (8 items above), keep those edits, run full suite, commit; then scoped re-review (base 02dca00); then Task 17, final review.
Task 16: fix round 1 done be09056 (new implementer after pause; concern: H4 averages existing Lr-FT seeds without requiring 3)
Task 16: fix round 1/5 (7 addressed + 1 new Important open: H4 3-seed requirement)
Ruling: PRE-noise override applies to every claimed Δ incl. H0 (PLAN §8.2 bullet unrestricted; prereg text already unrestricted) — reverses my earlier H1–H3 limit for that rule only; title-disjoint stays H1–H3 — cost if wrong: one extra flag on H0.
Task 16: fix round 2/5 (3 addressed, 0 open; commits be09056..2e387ed)
Task 16: complete (commits e36bb71..2e387ed, review clean)
Task 16: minor (deferred): UnicodeDecodeError not caught in prereg read_text; memorization/bpn_table average available seeds (descriptive)
Task 17: implementer done b770d8d (DONE_WITH_CONCERNS: sweep_ext.json format chosen; D null refusal; crash-twice retry on restart; Lr r=8 22 GB peak at mb 8; bench ran 1 min on GPU, output in .cache deleted)
Task 17: review — Needs fixes: Important bench OOM retry inside except holds memory; fit verdict only r=12 (peak is r=8)
Task 17: Ruling: also in round: alert() never creates runs/<name> for unstarted runs (write under queues/); check_env failure stops queue; select_ft writes json after validating link targets; round derived LRs; AST guard catches positional/** model_free; bench prints expected duration — cheap, protects prereg run-dir rule — cost: small.
Task 17: minor (deferred): shared constants via sys.path insert (move to jazzloop later)
Task 17: fix round 1/5 (7 addressed, 0 open; commits b770d8d..66ec7f7)
Task 17: complete (commits 2e387ed..66ec7f7, review clean)
Task 17: minor (deferred): PLAN.md:574 + task-plan text still say runs/<run>/ALERT and check_env && train in --cmd; .gitignore queues/*.ALERT → queues/*.ALERT*; stray blank line test_orchestration ~156
Ruling: Task 18 (optional) implemented now without running rendering: no downloads (FluidSynth env + SoundFont need user approval); render_audio tests mock the fluidsynth subprocess; WAV I/O via scipy.io.wavfile (soundfile not installed; installing would be a download) — cost if wrong: swap I/O lib later.
Task 18: implementer done 3344e6b (DONE_WITH_CONCERNS: brief's test_pair_ci case contradicts its claim with 4 judgements/listener — test changed; sf2 default name assumed; controller ran full suite: 246 passed)
Task 18: review Approved. Ruling: brief test_pair_ci literal case wrong (listener-bootstrap narrower when listeners are under-dispersed); replacement test accepted.
Task 18: minor (deferred): prompt rotation ties prompts to pair-type parity (Latin square); A/B sides not exactly 2/2; no clip-length >=19 s check; analyze inner-merge drops answers silently; ValueError tracebacks (silent clip, too few pianists); bootstrap p liberal with few listeners (permutation test or note); design.csv answer key next to shippable files
Task 18: complete (commits 66ec7f7..3344e6b, review clean)
Final review: ready with fixes — I1 runbook/ref_index JTD enforcement, I2 h5_mode commit enforced at train start; M1–M8; triage fix-before-run: JTD dup basenames, tokenizer-missing error, download 416. Ruling: single fix wave covers I1,I2,M1–M8 + 3 triage items (all cheap, all protect GPU time or result integrity) — cost if wrong: one larger fix wave.
Final fix wave: done 3344e6b..78a5b6c (268 passed)
Final fix wave re-review: Approved. Parked minors: train.py start refusal exits 1 → run_queue retries+ALERT per config (dedicated exit code + stop would be cleaner); runbook should say commit before non-smoke queue; runbook r*=4 → pass results/gen/Lr_r4 to listening_test; max_df=20 with JTD refs may prune PiJAMA postings (note in report); aria._tok builds tokenizer when None (build_aria always passes path).
