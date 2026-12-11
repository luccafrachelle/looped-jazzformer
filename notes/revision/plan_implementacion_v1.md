# Jazz-Looped Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Implementar todo el pipeline (datos → tokenizador → GPT y looped → entrenamiento → evaluación → análisis) para correr en la RTX 5090 Laptop el experimento de `PLAN.md`, de forma que después sólo haya que ejecutar el runbook del final.

**Architecture:**
- Un paquete Python `jazzloop` (layout `src/`) con módulos chicos, uno por responsabilidad, y scripts de línea de comandos que los orquestan.
- Un YAML por corrida, y colas secuenciales que corren en tmux.
- Los tokens de preentrenamiento viven en un memmap `uint16`. El jazz se guarda como notas en ms, para aplicar los aumentos al vuelo.
- Nada lee PiJAMA-test antes del preregistro.

**Tech Stack:** Python 3.12.3; PyTorch 2.11.0+cu128 (heredado de `~/.venvs/main`); `torch.compile` regional con el wrapper zig; MidiTok 3.1.1 + symusic 0.6.0; numpy, pandas y pyarrow; statsmodels; choix; pytest.

**Spec:** [`PLAN.md`](../../../PLAN.md) explica el *por qué* de cada decisión: leerlo junto con este plan. Las referencias del tipo "§N" apuntan a ese documento. La investigación con fuentes está en `notes/research/`. Los scripts de referencia de los agentes están en `notes/research/scripts_datos/` y `notes/research/scripts_tok/`: son la implementación de referencia de los algoritmos de fingerprint y de split, y se portan (no se reinventan).

## Global Constraints

- El proyecto vive en `/home/lfrachelle/jazz-looped`. Nada se escribe ni se borra fuera de esa carpeta.
- **Antes de cada descarga se le pregunta al usuario**, nombrando archivo, fuente y tamaño:
  - PiJAMA (`midi_kong.zip` de 36 MB, `midi_hawthorne.zip` de 24 MB, `pijama.csv`);
  - JTD v02 (24 MB);
  - Aria pruned (5,41 GB);
  - y, sólo si hacen falta, micromamba + FluidSynth, el SoundFont Salamander (296 MiB) y CLaMP 2 (4,5 GB).
- Los datos descargados no son confiables:
  - se parsean con symusic dentro de procesos worker;
  - el tar de Aria nunca se extrae a disco;
  - los zips se leen en memoria;
  - nunca se ejecuta nada que venga de ellos.
- **Entorno:** Python 3.12.3. `.venv` hereda `~/.venvs/main` con `zz_main_venv.pth`. torch tiene que ser == 2.11.0+cu128; `scripts/check_env.py` lo verifica al empezar cada corrida.
- **Versiones fijadas:** `miditok==3.1.1`, `symusic==0.6.0`, `ziglang==0.17.1` y `choix==0.5.0`. El resto se congela en `requirements.lock`.
- **Vocabulario:** el de `data/tokenizer/tsd10ms.json` (676 tokens). PAD/BOS/EOS = 0/1/2. Ningún módulo hardcodea otros ids: los tipos de token salen de `Tok`.
- **Modelo:**
  - d = 768, 12 cabezas × 64, SwiGLU con oculta de 2048, RoPE θ = 10.000, contexto 2048, vocabulario 676;
  - embedding atado ×√d;
  - sandwich RMSNorm (eps 1e-6) + QK-norm;
  - sin bias.
- **Brazos:**
  - G8: 8 capas;
  - G20: 20 capas;
  - L4: 2 + [4]×4 + 2, r = 4;
  - Lr: 2 + [4]×r + 2, con r = 1 + Poisson(e^τ), τ ~ N(ln 3 − 0,125; 0,5) y tope 12. BPTT completo hasta r = 8; si r > 8, las primeras r − 8 vueltas van sin gradiente.
- **Inyección:** e = RMSNorm(prelude(x)), h₀ = e y h_i = Core(A([e ‖ h_{i−1}])), con A inicializado en [I ‖ 0].
- **Init:** matrices N(0, 2/(5d)). Proyecciones de salida N(0, 1/(5·d·l)), con l = 8 en G8 y l = 20 en G20, L4 y Lr.
- **Entrenamiento:**
  - AdamW con β = (0,9; 0,95) y eps 1e-8;
  - weight decay 0,1 sólo en matrices (no en el embedding);
  - clip 1,0;
  - bf16 autocast con pesos fp32;
  - batch global 64 × 2048 (micro 8 × acumulación 8).
- **Schedule WSD:**
  - PRE y barrido: warmup 1.000 (150 en el barrido) y decaimiento lineal a 0 en el último 20 %;
  - FT: warmup 100 y decaimiento lineal hasta 8 épocas;
  - SCR: warmup 200 y decaimiento lineal hasta 20 épocas.
- **Semillas:**
  - `data_seed = 1234`, la misma para todos los brazos de un régimen;
  - `model_seed = 0` en PRE;
  - en FT y SCR, `seed ∈ {0, 1, 2}` fija el orden de datos, los aumentos y el dropout, y en SCR también la init.
- **Evaluación:** ventanas de 2048 con paso 1024. bpn = bits / número de tokens Pitch puntuados.
- **PiJAMA-test** sólo se lee si `results/prereg.md` existe y su sha256 coincide con `results/prereg.sha256`.
- **Disco:** toda escritura grande (corpus, checkpoints) aborta si quedan < 10 GB libres.
- **Idioma:** identificadores, docstrings y mensajes de commit en inglés; informes (`results/*.md`) en español.
- Cada tarea termina con los tests en verde y un commit. Los tests que necesitan datos reales llevan `@pytest.mark.data` y los que necesitan GPU `@pytest.mark.gpu`; `pytest -q -m "not data"` tiene que pasar sin descargas.

## Review Focus

1. **Un miembro del tar de Aria que symusic no puede parsear** (MIDI corrupto o truncado). Se saltea y se anota en `skipped.csv`, y el stream sigue: una pieza rota no puede tirar abajo 40 minutos de construcción. → test en la Task 7.
2. **Una pieza que queda vacía o con < 2 notas después de limpiar** (por ejemplo, una ventana de interpretación mal anotada). Se excluye y se lista en `excluded.csv`; ningún dataset devuelve ventanas vacías. → tests en las Tasks 6 y 8.
3. **Una secuencia generada que rompe la gramática** (Pitch Pitch, empieza con Duration, termina a mitad de nota). `Tok.decode` no falla, descarta las notas incompletas y cuenta las violaciones. → test en la Task 3.
4. **Una corrida que se corta entre checkpoints** (corte de luz, OOM, cierre de tmux). `run_queue` la reanuda desde `ckpt/last.pt`, y las pérdidas siguientes coinciden con las de una corrida sin corte. → test en la Task 11.
5. **Pedir test antes del preregistro.** `evaluate` aborta con un mensaje claro y no escribe nada. → test en la Task 12.

---

## Estructura de archivos

```
pyproject.toml            paquete jazzloop (src layout), marcas de pytest (data, gpu)
requirements.lock         pip freeze de la Fase 0
.gitignore                .venv/ data/ runs/ results/audio/ tools/pyinclude/ tools/fluidsynth-env/
tools/cc, tools/pyinclude/  wrapper zig (copiado de ~/dlviz/gaussreg-dr/tools/)
configs/base.yaml         valores por defecto de RunConfig
configs/*.yaml            generados por make_configs.py (no se editan a mano)
queues/*.txt              listas de configs para run_queue.py
src/jazzloop/
  __init__.py             ensure_cc(), env_info()
  notes.py                dtypes de notas, limpieza, cuantización, aumentos
  midi_io.py              MIDI (bytes o ruta) → notas; notas → symusic.Score (tpq 50, 120 BPM)
  tokenizer.py            Tok: MidiTok TSD + decodificador propio robusto + tipos de token
  fingerprint.py          skyline, n-gramas hasheados, RefIndex con voto por offset
  splits.py               títulos normalizados, grupos de álbum (union-find), split por álbum
  corpus.py               NoteStore y TokenStore (memmap + parquet)
  aria.py                 lectura en streaming del tar, metadatos, worker por miembro
  data.py                 PretrainStream, JazzWindows, eval_windows, collate
  depth.py                DepthSampler (Poisson-lognormal de Huginn)
  model.py                Block, GPT, LoopedLM, KVCache, build_model, compile_regional
  flops.py                conteo de parámetros y FLOPs
  config.py               RunConfig + carga de YAML
  train_loop.py           train(): WSD, acumulación, checkpoints, reanudación, monitores
  evaluate.py             NLL por pieza y tipo, resúmenes, guardia de test
  ngram.py                pisos triviales: unigrama por tipo y Kneser–Ney de orden 4
  generate.py             muestreo con caché KV (r fijo y salida adaptativa)
  music_metrics.py        métricas por clip, croma, HCDF, acordes, OA y Wasserstein
  exit_analysis.py        estadísticas por iteración, profundidad de salida, covariables, OLS de H5
  stats.py                bootstrap pareado, ρ, regla de decisión, promedio entre semillas
scripts/
  setup_env.sh  check_env.py  bench.py
  download.py  build_tokenizer.py  calibrate_fingerprint.py  build_ref_index.py
  make_splits.py  build_jazz_corpus.py  build_aria.py  report_data.py
  train.py  evaluate.py  generate.py  music_metrics.py  exit_analysis.py  adaptive_decode.py
  make_configs.py  run_queue.py  select_lr.py  select_ft.py  prereg.py  aggregate.py
  render_audio.py  listening_test.py            (opcional, Task 18)
tests/  test_<módulo>.py, uno por módulo; fixtures sintéticas en tests/conftest.py
```

Por qué así: cada módulo tiene una sola responsabilidad y una interfaz chica, así que las tareas se pueden revisar por separado. Los scripts no tienen lógica propia: leen argumentos, llaman al paquete y escriben archivos.

---

### Task 1: Scaffold, venv y chequeo de entorno

**Files:**
- Create: `pyproject.toml`, `.gitignore`, `scripts/setup_env.sh`, `scripts/check_env.py`, `src/jazzloop/__init__.py`, `tests/test_env.py`, `tests/conftest.py`
- Copy: `~/dlviz/gaussreg-dr/tools/cc` → `tools/cc`, y `~/dlviz/gaussreg-dr/tools/pyinclude/` → `tools/pyinclude/`

**Interfaces:**
- Produces:
  - `jazzloop.ensure_cc() -> str | None`: si `shutil.which("gcc")` es None, fija `os.environ["CC"]` a la ruta absoluta de `tools/cc`. Devuelve el CC en uso. Se llama al importar el paquete.
  - `jazzloop.env_info() -> dict`: python, torch, cuda, triton, miditok, symusic, nombre y capacidad de la GPU, driver y `git rev-parse HEAD`. Cada corrida lo guarda en su `config.yaml`.
  - `scripts/check_env.py`: sale con 0 si torch == "2.11.0+cu128", la capacidad CUDA es (12, 0), miditok == "3.1.1" y symusic == "0.6.0"; si no, con 1.

- [ ] **Step 1: `git init`.** Crear `.gitignore` con `.venv/ data/ runs/ results/audio/ tools/pyinclude/ tools/fluidsynth-env/ __pycache__/ *.egg-info/`. Copiar `tools/`.
- [ ] **Step 2: Escribir `scripts/setup_env.sh`:**
  1. `/usr/bin/python3.12 -m venv .venv`.
  2. Crear `.venv/lib/python3.12/site-packages/zz_main_venv.pth` con la línea `/home/lfrachelle/.venvs/main/lib/python3.12/site-packages`.
  3. `.venv/bin/pip install miditok==3.1.1 symusic==0.6.0 ziglang==0.17.1 choix==0.5.0 statsmodels pyloudnorm pyyaml pytest tqdm`.
  4. Instalar `matplotlib` sólo si `import matplotlib` falla.
  5. `pip install -e .`.
  6. `pip freeze > requirements.lock`.
- [ ] **Step 3: Escribir los tests:**

```python
def test_torch_pinned(): assert torch.__version__ == "2.11.0+cu128"
@pytest.mark.gpu
def test_cuda_capability(): assert torch.cuda.get_device_capability() == (12, 0)
def test_pins(): assert version("miditok") == "3.1.1" and version("symusic") == "0.6.0"
def test_ensure_cc_without_gcc(monkeypatch):
    monkeypatch.setattr(shutil, "which", lambda name: None); monkeypatch.delenv("CC", raising=False)
    assert jazzloop.ensure_cc().endswith("tools/cc") and os.environ["CC"].endswith("tools/cc")
@pytest.mark.gpu
def test_compile_smoke():
    f = torch.compile(lambda x: F.gelu(x) * 2); x = torch.randn(256, device="cuda")
    assert torch.allclose(f(x), F.gelu(x) * 2, atol=1e-5)
```

- [ ] **Step 4:** `bash scripts/setup_env.sh && .venv/bin/pytest tests/test_env.py -q`. Esperado: FAIL, porque `jazzloop` todavía no tiene `ensure_cc`.
- [ ] **Step 5:** Implementar `__init__.py` y `check_env.py`. Esperado: PASS (5 tests). `python scripts/check_env.py` imprime el JSON de `env_info()` y sale con 0.
- [ ] **Step 6: Commit** `chore: scaffold, layered venv, zig CC and env check`.

### Task 2: Notas, limpieza y lectura de MIDI

**Files:**
- Create: `src/jazzloop/notes.py`, `src/jazzloop/midi_io.py`
- Test: `tests/test_notes.py`

**Interfaces:**
- Produces:
  - `NOTE_DTYPE = [("onset_ms","<i4"), ("dur_ms","<i4"), ("pitch","u1"), ("vel","u1")]`: notas limpias en ms.
  - `QNOTE_DTYPE = [("onset","<i4"), ("dur","<i4"), ("pitch","u1"), ("vel","u1")]`: ticks de 10 ms.
  - `midi_io.read_midi(src: str | bytes, fold_pedal: bool = True) -> np.ndarray[NOTE_DTYPE]`:
    - usa `symusic.Score` (o `Score.from_midi(bytes)`) y `.to("second")`;
    - fusiona las pistas que no son de percusión;
    - con `fold_pedal`, reconstruye los intervalos de CC64 de todas las pistas y aplica `fold_sustain`;
    - ignora el resto de los CC, los tempos y los compases;
    - ordena por (onset, altura).
  - `notes.pedal_intervals(times_s, values) -> np.ndarray[float64]` de forma (k, 2): valor ≥ 64 = abajo. Una pulsación abierta al final se cierra en el último offset (lo pasa quien llama).
  - `notes.fold_sustain(n, intervals) -> np.ndarray[NOTE_DTYPE]`: regla de Music Transformer. Si el offset cae con el pedal abajo, se extiende hasta que el pedal sube, pero nunca más allá del siguiente ataque de la misma altura. Es un puerto de `fold()` en `notes/research/scripts_tok/pedal_compare.py`.
  - `notes.clean(n, window_s: tuple[float, float] | None = None, max_dur_ms: int = 6000) -> np.ndarray[NOTE_DTYPE]`:
    1. Con ventana: se quedan las notas con onset en [start, end) y el offset se recorta en end.
    2. Se descartan las notas con dur ≤ 0 y las alturas fuera de [21, 108].
    3. Las duraciones se recortan a `max_dur_ms`.
    4. Se resta el primer onset, así que la pieza empieza en 0.
  - `notes.quantize(n) -> np.ndarray[QNOTE_DTYPE]`:
    - onset = round(ms/10) y dur = máx(1, round(ms/10));
    - se deduplica por (onset, altura), quedándose con la nota más larga;
    - se ordena por (onset, altura).
  - `notes.augment(n, semitones: int, alpha: float) -> np.ndarray[NOTE_DTYPE]`: transpone y descarta lo que sale de [21, 108]. Multiplica onset y dur por alpha y redondea al ms.
  - `midi_io.to_score(q: QNOTE) -> symusic.Score` (tpq 50, un tempo de 120 BPM, una pista, programa 0) y `midi_io.write_midi(q, path)`.

- [ ] **Step 1: Escribir los tests.** Usan `tests/conftest.py::make_midi_bytes(notes, tpq, tempos)`, que arma MIDIs sintéticos con symusic.

```python
def test_fold_extends_to_pedal_up(): # note 0–0.5 s, pedal 0.2–1.2 s -> dur 1200 ms
def test_fold_stops_at_same_pitch_reattack(): # C4 0–0.3 s and C4 0.8–1.0 s, pedal 0–2 s -> first ends at 800 ms, second at 2000 ms
def test_fold_no_pedal_unchanged(): # with no CC64 (Hawthorne) the notes are identical
def test_fold_open_pedal_closed_at_last_offset(): # pedal down at 1 s that never goes up -> closed at the last offset
def test_fold_matches_reference(): # 20 synthetic pieces: same result as fold() in notes/research/scripts_tok/pedal_compare.py (imported by path)
def test_read_midi_seconds(): # tpq 384, 120 BPM, two tracks -> onsets/durations in ms within ±1 (fold_pedal=False)
def test_read_midi_tempo_change(): # 60 BPM then 120 BPM at tick 384 -> second-note onset at 1000 ms
def test_clean_trim_window(): # window (10, 20) s: note at 9.9 s dropped, note 19.5–21 s clipped to 500 ms, first onset -> 0
def test_clean_drops_zero_len_and_out_of_range(): # dur 0 and pitch 20/109 removed
def test_clean_clips_long(): # dur 7000 -> 6000
def test_clean_empty_ok(): # every note outside the window -> len 0, no exception   (Review Focus 2)
def test_quantize_dedupe_sort(): # two C4 notes at 3 ms and 7 ms -> one note (the longer) at tick 0 or 1 per rounding; order (onset, pitch)
def test_augment(): # pitch 107 +3 dropped; alpha 1.1 scales onset 1000->1100, dur 500->550
def test_to_score_roundtrip(): # to_score(q) -> read_midi(dumped bytes) -> quantize == q
```

- [ ] **Step 2:** `pytest tests/test_notes.py -q`. Esperado: FAIL (ImportError).
- [ ] **Step 3:** Implementar `notes.py` y `midi_io.py` con las firmas de arriba. La cuantización y la limpieza van vectorizadas con numpy, sin loops por nota. El plegado puede hacer un loop por altura, que son ≤ 88 grupos.
- [ ] **Step 4:** `pytest tests/test_notes.py -q`. Esperado: PASS (14).
- [ ] **Step 5: Commit** `feat: note arrays, sustain folding, cleaning, quantization, MIDI I/O`.

### Task 3: Tokenizador (MidiTok TSD a 10 ms)

**Files:**
- Create: `src/jazzloop/tokenizer.py`, `scripts/build_tokenizer.py`
- Test: `tests/test_tokenizer.py`

**Interfaces:**
- Consumes: `QNOTE_DTYPE` y `midi_io.to_score` (Task 2).
- Produces:
  - `TSD_KWARGS: dict`: exactamente los argumentos de `TokenizerConfig` de PLAN §5.2, con `pitch_range=(21, 108)`, que en 3.1.1 es inclusivo.
  - `build_tokenizer() -> miditok.TSD` y `load_tok(path="data/tokenizer/tsd10ms.json") -> Tok`.
  - `class Tok`:
    - `.vocab_size == 676`; `.pad, .bos, .eos == 0, 1, 2`;
    - `.type_of: np.ndarray[int8]` de largo 676, con códigos `SPECIAL=0, TIME=1, PITCH=2, VEL=3, DUR=4` (constantes del módulo);
    - `.ticks_of: np.ndarray[int16]`: ticks de cada TimeShift/Duration, −1 si no aplica;
    - `.pitch_of` y `.vel_of`: `np.ndarray[int16]`;
    - `.encode(q) -> np.ndarray[uint16]`: sin BOS/EOS; pasa por `to_score` y `miditok.TSD.encode`;
    - `.snap(q) -> QNOTE`: velocidad al bin de MidiTok más cercano y duración a la grilla TSD (≤ 200 ticks exacta; > 200, al múltiplo de 5 más cercano; tope 600);
    - `.decode(ids) -> tuple[np.ndarray[QNOTE_DTYPE], int]`: devuelve las notas y el número de violaciones. **Decodificador propio** sobre las tablas de arriba: ignora PAD/BOS/EOS, y una nota incompleta o un token fuera de lugar suma una violación y se descarta.
  - El valor de un token de tiempo `"a.b.c"` vale a·50 + b·(50/c) ticks. Por ejemplo, `TimeShift_4.1.10` = 205.

- [ ] **Step 1: Escribir los tests:**

```python
def test_vocab_layout(tok): # 676; ids PAD/BOS/EOS 0/1/2; counts by type == {PITCH:88, VEL:25, TIME:280, DUR:280, SPECIAL:3}
def test_time_values(tok): # 'TimeShift_0.1.50'->1, 'TimeShift_4.0.10'->200, 'TimeShift_4.1.10'->205, max DUR ticks == 600
def test_roundtrip_exact_random(tok): # 200 seeded random pieces (chords, gaps up to 15 s, dur up to 600 ticks)
    # decode(encode(snap(q)))[0] == snap(q) after sorting by (onset, pitch); violations == 0
def test_decoder_matches_miditok(tok): # on 50 valid sequences, own decode == notes from miditok's tok.decode (after sorting)
def test_grammar_violations(tok): # [P,P,V,D] -> 1 violation, 1 note; starts with D -> 1; truncated [.., P, V] -> 1; never raises   (Review Focus 3)
def test_encode_order_invariant(tok): # shuffled input rows -> same ids
def test_saved_matches_research_artifact(tmp_path): # build+save; key fields equal notes/research/artefactos/tsd10ms_recommended.json['config']
```

- [ ] **Step 2:** `pytest tests/test_tokenizer.py -q`. Esperado: FAIL.
- [ ] **Step 3:** Implementar `tokenizer.py`. `scripts/build_tokenizer.py` guarda `data/tokenizer/tsd10ms.json` con `tokenizer.save(...)` y verifica que `len == 676`.
- [ ] **Step 4:** `pytest tests/test_tokenizer.py -q`. Esperado: PASS (7).
- [ ] **Step 5: Commit** `feat: TSD-10ms tokenizer wrapper with robust decoder`.

### Task 4: Fingerprint de grabaciones

**Files:**
- Create: `src/jazzloop/fingerprint.py`, `scripts/calibrate_fingerprint.py`, `scripts/build_ref_index.py`
- Test: `tests/test_fingerprint.py`
- Reference: `notes/research/scripts_datos/fp.py`, `fp2.py`, `cross_match.py` y `fp_calibrate2.py`, con la configuración "c3": N = 6, alturas absolutas, ventana de 0,05 s y voto por offset. Se porta la lógica tal cual, incluido el "mejor bin ±1".

**Interfaces:**
- Consumes: `read_midi` y `NOTE_DTYPE` (Task 2).
- Produces:
  - `skyline(n, win_ms=50) -> tuple[np.ndarray[float64], np.ndarray[int16]]`: tiempos en s y alturas.
  - `grams(n, n_gram=6, min_distinct=3, win_ms=50) -> tuple[np.ndarray[uint64], np.ndarray[float32]]`: hash y primer onset de cada hash.
  - `class RefIndex`:
    - `build(refs: Iterable[tuple[int, np.ndarray, np.ndarray]], max_df=20) -> RefIndex`;
    - `.query(hashes, t, bin_s=1.0, min_score=0.02) -> list[tuple[int, float]]`, ordenado de mayor a menor score;
    - `.save(path)` y `RefIndex.load(path)`, en npz: arrays ordenados por hash y búsqueda con `np.searchsorted`; nada de dicts de Python.
  - `MATCH_THRESHOLD = 0.08`.
  - `build_ref_index.py` escribe `data/fingerprint/ref_index.npz` + `ref_meta.parquet` (ref_id → fuente, piece_id, transcripción) con PiJAMA (Hawthorne + Kong) y JTD.

- [ ] **Step 1: Escribir los tests** (con piezas sintéticas de ~600 notas):

```python
def test_self_match_high(): # score >= 0.9
def test_time_offset_invariant(): # +37.3 s shift -> same score ±0.02
def test_jitter_robust(): # onset jitter U(-15,15) ms, other durations/velocities -> score >= 0.5
def test_unrelated_low(): # 20 random pieces as refs, unrelated query -> max score < 0.08
def test_max_df_filter(): # a hash present in 25 refs is not in the index
def test_transposed_not_detected(): # +2 semitones -> < 0.08 (documented limitation, §11)
```

- [ ] **Step 2:** FAIL → implementar → PASS (6).
- [ ] **Step 3:** `calibrate_fingerprint.py data/raw/pijama/midi_hawthorne.zip data/raw/pijama/midi_kong.zip data/raw/pijama/pijama.csv`:
  - imprime la tabla de recall y falsos positivos por umbral, en el formato de `notes/research/artefactos/c3.txt`;
  - escribe `results/fingerprint_calibration.txt`;
  - sale con 1 si recall(0,08) < 0,97 o FP(0,08) > 0,015;
  - marcar el test de integración `@pytest.mark.data`.
- [ ] **Step 4: Commit** `feat: transcription-robust recording fingerprint`.

### Task 5: Particiones de PiJAMA

**Files:**
- Create: `src/jazzloop/splits.py`, `scripts/make_splits.py`
- Test: `tests/test_splits.py`
- Reference: `notes/research/scripts_datos/pijama_split.py`. **El split canónico es** `notes/research/artefactos/pijama_album_disjoint_split.csv`.

**Interfaces:**
- Consumes: `RefIndex` y `grams` (Task 4).
- Produces:
  - `normalize_title(s) -> str`: NFKD → ascii; minúsculas; quitar lo que está entre paréntesis o corchetes; quitar todo lo no alfanumérico; colapsar espacios; quitar un "the " inicial.
  - `duplicate_edges(meta: pd.DataFrame, fp_pairs: list[tuple[int, int, float]]) -> list[tuple[int, int]]`: une por `youtube_url`, `acoust_id` o `mb_recording_id` compartidos, o por fingerprint ≥ 0,08.
  - `album_groups(meta, edges) -> pd.Series`: union-find sobre las claves `artist|album`.
  - `album_disjoint_split(meta, groups, frac=0.10, max_group_hours=2.0) -> pd.Series[str]`: es el puerto exacto del script de referencia.
  - `make_splits.py` escribe:
    - `data/splits/pijama_split.csv` (= el canónico);
    - `data/splits/test_title_disjoint.txt`;
    - `data/splits/MANIFEST.json` (sha256 de cada lista de ids);
    - `results/split_check.md`: si el recálculo difiere del canónico, se usa el canónico y se anotan las diferencias.

- [ ] **Step 1: Tests:**

```python
def test_union_find_groups(): # albums linked through a shared URL -> same group
def test_split_invariants(): # synthetic 30 albums / 10 pianists: no group spans splits; each pianist keeps >=1 album in train; deterministic
def test_normalize_title(): # "Body And Soul (Live)" == "body and soul" ; "The Man I Love" -> "man i love"
@pytest.mark.data
def test_canonical_reproduced(): # recomputed == CSV column album_disjoint_split (if it fails: inspect, not "fix" the CSV)
```

- [ ] **Step 2:** FAIL → implementar → PASS.
- [ ] **Step 3: Commit** `feat: album-disjoint PiJAMA split with duplicate grouping`.

### Task 6: Descargas y corpus de jazz (PiJAMA, JTD)

**Files:**
- Create: `scripts/download.py`, `src/jazzloop/corpus.py`, `scripts/build_jazz_corpus.py`
- Test: `tests/test_corpus.py`

**Interfaces:**
- Consumes: `read_midi`, `clean`, `quantize` (Task 2); `Tok` (Task 3); `RefIndex` (Task 4); `data/splits/pijama_split.csv` (Task 5).
- Produces:
  - `download.py --source pijama|jtd|aria`:
    - cada fuente va a `data/raw/<fuente>/`;
    - checksum contra el publicado (API de Zenodo; para Aria, el tamaño y el sha de la API de HF);
    - se anota en `data/raw/MANIFEST.json`;
    - Aria se baja con `huggingface_hub.hf_hub_download` (reanudable);
    - URLs exactas en `notes/research/01_datos.md` §1–3.
  - `NoteStore`:
    - `.write(dir, pieces: pd.DataFrame, notes: list[np.ndarray[NOTE_DTYPE]])` escribe `pieces.parquet`, `notes.npy` y `note_offsets.npy`;
    - `NoteStore(dir).get(i)`, `.pieces` e `.ids(split) -> np.ndarray[int]`.
  - `TokenStore`:
    - `.write(dir, ids: list[np.ndarray[uint16]], pieces)` escribe `tokens.bin`, `offsets.npy` y `pieces.parquet`;
    - `TokenStore(dir)` ofrece `.get(i)` (slice del memmap), `.lengths`, `.pieces` y `.n_tokens`;
    - `TokenStore.append_writer(dir) -> Writer`, con `.add(ids, row)` y `.close()`, para el streaming de la Task 7.
  - `build_jazz_corpus.py`:
    - PiJAMA: lee Kong desde el zip en memoria y recorta a [`performance_start_sec`, `performance_end_sec`]. El corpus queda en `data/corpus/pijama/notes/` y `data/corpus/pijama/tokens/`, con `BOS + encode(snap(quantize(n))) + EOS`.
    - JTD: ver la estructura del zip en `scripts_datos/jtd_stats.py`. Agrega la columna `jtd_eval` (True si no hay match ≥ 0,08 con ningún tema de PiJAMA-train).
    - Las piezas con < 2 notas se excluyen y van a `excluded.csv`.

- [ ] **Step 1: Tests** (con un zip sintético de 4 MIDIs + CSV):

```python
def test_note_store_roundtrip(tmp_path): # write -> get(i) equal
def test_token_store_roundtrip_and_offsets(tmp_path): # lengths sum == n_tokens; get(i) equal; dtype uint16
def test_build_pijama_trims_and_wraps(tmp_path): # notes outside the window gone; every token seq starts BOS ends EOS
def test_empty_piece_excluded(tmp_path): # one MIDI with all notes outside the window -> in excluded.csv, not in the store   (Review Focus 2)
def test_manifest_checksum(tmp_path): # download.verify(file, expected_md5) True/False on a local file (no network)
```

- [ ] **Step 2:** FAIL → implementar → PASS.
- [ ] **Step 3: Commit** `feat: download manifest and jazz note/token stores`.

### Task 7: Corpus de preentrenamiento (Aria en streaming) e informes de datos

**Files:**
- Create: `src/jazzloop/aria.py`, `scripts/build_aria.py`, `scripts/report_data.py`
- Test: `tests/test_aria.py`

**Interfaces:**
- Consumes: Tasks 2–4 y 6 (`TokenStore.append_writer`, `RefIndex.load`).
- Produces:
  - `iter_tar_members(path: str) -> Iterator[tuple[str, bytes]]`: `tarfile.open(path, "r|gz")`; sólo archivos regulares, sin escribir a disco.
  - `parse_member_name(name) -> tuple[str, int] | None`, con el patrón `data/<2c>/<file_id>_<seg>.mid`.
  - `load_metadata(raw: bytes) -> dict[tuple[str, int], dict]`, con las claves `audio_score`, `genre`, `performer` y `composer`.
  - `process_member(item) -> dict`: es el worker. Hace `read_midi` → `clean` → `quantize` → `snap` → `encode` → consulta al `RefIndex` (que se carga una vez por proceso, en el `initializer`). Devuelve `ids`, `n_notes`, `seconds`, `leak_score`, `leak_ref`, o `{"error": repr(e)}`.
  - `build_aria.py --tar data/raw/aria/aria-midi-v1-pruned-ext.tar.gz --workers 16`:
    1. El proceso principal lee el stream y filtra `audio_score ≥ 0.9` antes de despachar.
    2. `Pool.imap(process_member, chunksize=64)` mantiene el orden.
    3. Se escribe `data/corpus/aria/` con `tokens.bin`, `offsets.npy` y `pieces.parquet`. Las columnas de `pieces.parquet` son `file_id, seg, genre, performer, composer, audio_score, n_notes, n_tokens, seconds, leak_score, leak_ref, split, in_pool`.
    4. `split = "val"` si `int(sha1(file_id)[:8], 16) % 200 == 0`; si no, `"train"`.
    5. `in_pool = leak_score < 0.08`.
    6. Los errores van a `skipped.csv`.
    7. Cada 10k archivos se chequea el disco y se aborta si quedan < 10 GB.
  - `report_data.py` escribe `results/leakage.md` y `results/corpus_stats.md` (PLAN §10, Fase 1, paso 7).

- [ ] **Step 1: Tests** (con un `tar.gz` sintético: `metadata.json` primero + 6 MIDIs, de los cuales uno está corrupto, uno tiene score 0,5 y uno es copia de una referencia):

```python
def test_stream_build(tmp_path): # 2 workers
    # corrupt -> skipped.csv, build completes   (Review Focus 1)
    # score 0.5 -> absent; copy -> leak_score >= 0.08 and in_pool False
    # tokens of each piece == BOS + tok.encode(...) + EOS computed directly
def test_val_split_by_file_id(): # all segments of a file_id fall in the same split
def test_member_name_parsing(): # valid, nested, and non-matching names
```

- [ ] **Step 2:** FAIL → implementar → PASS.
- [ ] **Step 3: Commit** `feat: streaming Aria corpus builder with leakage scoring`.

### Task 8: Datasets y muestreo de ventanas

**Files:**
- Create: `src/jazzloop/data.py`
- Test: `tests/test_data.py`

**Interfaces:**
- Consumes: `TokenStore` y `NoteStore` (Task 6), `Tok` (Task 3) y `notes.augment`/`quantize` (Task 2).
- Produces:
  - `class PretrainStream(store: TokenStore, mask: np.ndarray[bool], seq_len=2048, seed=1234)`:
    - las piezas en `mask` se permutan con `default_rng(seed)` y se concatenan en un flujo virtual;
    - las ventanas son de `seq_len+1` con paso `seq_len`, y su orden se permuta con `default_rng(seed + 1)`;
    - `.n_windows`, y `.window(k) -> np.ndarray[int64]` de forma `(seq_len+1,)`, armada con `searchsorted` sobre la suma acumulada de largos.
  - `step_batches(stream, start_step: int, micro_bs=8, accum=8) -> Iterator[list[torch.LongTensor]]`: el paso s usa las ventanas [s·64, (s+1)·64). Así la reanudación es exacta.
  - `class JazzWindows(torch.utils.data.Dataset)(store: NoteStore, tok, split="train", seq_len=2048, augment=True, seed=0, piece_ids=None)`:
    - `__getitem__(k)` usa `default_rng([seed, k])` para elegir la pieza (∝ número de notas), el inicio k₀ ~ U{0..máx(0, n−560)}, las notas [k₀, k₀+800), la transposición U{−5..5} y α ~ LogU[0,9; 1,1];
    - devuelve `(ids int64 (seq_len+1,), loss_mask bool (seq_len,))`;
    - BOS sólo si k₀ = 0, EOS si se llega al final, y PAD con máscara falsa;
    - `__len__` es enorme: el muestreo es por índice, así que no hay épocas reales. Una "época" son n_tokens_train/seq_len ventanas.
  - `eval_windows(ids: np.ndarray, seq_len=2048, stride=1024) -> list[tuple[np.ndarray, int]]`: devuelve (ventana, índice desde el que se puntúa). La primera ventana puntúa todo y las siguientes los últimos `stride` objetivos.
  - `collate_eval(windows) -> tuple[LongTensor, LongTensor, BoolTensor]`: rellena con PAD hasta seq_len+1 para mantener la forma fija y que compile no recompile.

- [ ] **Step 1: Tests:**

```python
def test_pretrain_coverage(): # tiny store (50k tokens, seq_len 64): each position in [0, n_windows*64) is a target exactly once
def test_same_seed_same_batches_and_resume(): # step_batches(start_step=5) == batches 5.. from start_step=0
def test_different_seed_differs():
def test_jazz_window_deterministic_and_ranges(): # same k -> same sample; transposition within ±5; durations scale with alpha in [0.9,1.1]
def test_jazz_bos_eos_pad(): # short piece -> BOS ... EOS PAD..., mask False on PAD   (Review Focus 2: never all-PAD)
def test_eval_windows_score_each_token_once(): # lengths {10, 2049, 5000}: scored targets == positions 1..L-1 exactly once
```

- [ ] **Step 2:** FAIL → implementar → PASS.
- [ ] **Step 3: Commit** `feat: deterministic pretraining stream, jazz windows with augmentation, eval windows`.

### Task 9: Modelos y muestreo de profundidad

**Files:**
- Create: `src/jazzloop/model.py`, `src/jazzloop/depth.py`
- Test: `tests/test_model.py`

**Interfaces:**
- Produces:
  - `@dataclass ModelConfig`:
    - `arch: Literal["gpt","looped"]`; `d=768`; `n_heads=12`; `d_ff=2048`; `vocab=676`; `ctx=2048`;
    - `n_layers=8` (sólo GPT); `prelude=2`; `core=4`; `coda=2`;
    - `r_mode: Literal["fixed","pln"]="fixed"`; `r_fixed=4`; `r_mean=4.0`; `r_sigma=0.5`; `r_cap=12`; `bptt_max=8`;
    - `dropout=0.0`; `rope_theta=10000.0`; `init_depth=20`;
    - `norm: Literal["sandwich","pre"]="sandwich"` (`"pre"` sólo para el chequeo de la Fase 2);
    - `adapter_init: Literal["identity_e","random"]="identity_e"`.
  - `Block.forward(x, cos, sin, cache: KVCache | None = None) -> Tensor`:
    - sandwich: x̂ = n₂(x + Attn(n₁x)), x′ = n₄(x̂ + MLP(n₃x̂));
    - QK-norm es una RMSNorm de 64 sobre q y k, compartida entre cabezas;
    - atención con SDPA causal.
  - `GPT.forward(ids) -> logits`.
  - `LoopedLM.forward(ids, r: int, readout: Literal["last","all"]="last") -> Tensor | list[Tensor]`:
    - con r > bptt_max, las primeras r − bptt_max vueltas corren bajo `torch.no_grad()`;
    - `"all"` devuelve los logits de cada vuelta, leídos con Coda + n_f + Head;
    - `.monitors() -> dict` (de la última llamada): `state_norm[i]`, `token_cos` (coseno medio de h_r entre 256 pares de tokens), `wh_we_ratio` (= ‖W[:, d:]‖_F / ‖W[:, :d]‖_F).
  - `build_model(cfg) -> nn.Module` y `compile_regional(model) -> None` (llama a `.compile()` sobre cada `Block`; el bucle de r queda en Python).
  - `class DepthSampler(mean=4.0, sigma=0.5, cap=12, seed=0)`, con `.sample() -> int`, `.state_dict()` y `.load_state_dict()`. Hace τ ~ N(ln(mean−1) − σ²/2, σ) y r = mín(cap, 1 + Poisson(e^τ)).
- Init:
  - todas las `Linear` y el embedding: N(0, √(2/(5d)));
  - `attn.out` y `mlp.down`: N(0, √(1/(5·d·init_depth)));
  - normas en 1;
  - con `adapter_init == "identity_e"`: `A.weight[:, :d] = I` y `A.weight[:, d:] = 0`;
  - entrada = emb(ids)·√d; salida = n_f(x) @ embᵀ.

- [ ] **Step 1: Tests:**

```python
def test_param_counts(): # non-embedding: G8 56.6M ±0.1, G20 141.6M ±0.1, L4 57.8M ±0.1 (adapter 1.18M); embedding 676*768
def test_causal_gpt_and_looped(): # perturb token t -> logits[:, :t] unchanged (looped r=3)
def test_identity_init_ignores_state(): # fresh LoopedLM: logits(r=1) ≈ logits(r=5) (atol 1e-5, fp32)
def test_readout_all_last_equals_forward(): # all[-1] == forward(r)
def test_bptt_truncation(): # r=10, bptt_max=8: exactly 8 core passes recorded with grad enabled (forward hook counter)
def test_init_stds(): # std(W_q) ≈ sqrt(2/(5*768)) ±5%; std(out proj) ≈ sqrt(1/(5*768*20)) ±5%
def test_depth_sampler(): # 200k samples: mean 3.98±0.02, P(1) 0.103±0.005, max 12, same seed -> same sequence
@pytest.mark.gpu
def test_compile_matches_eager(): # bf16 autocast, compile_regional: logits allclose(atol=2e-2) vs eager, G20 and L4
```

- [ ] **Step 2:** FAIL → implementar → PASS.
- [ ] **Step 3: Commit** `feat: GPT and looped LM (sandwich norm, identity-e adapter, truncated BPTT), depth sampler`.

### Task 10: Contabilidad de parámetros y FLOPs

**Files:**
- Create: `src/jazzloop/flops.py`
- Test: `tests/test_flops.py`

**Interfaces:**
- Consumes: `ModelConfig` y `build_model` (Task 9).
- Produces:
  - `param_counts(model) -> dict`, con `total`, `non_embedding`, `adapter` y `unique_layers`.
  - `pln_distribution(mean, sigma, cap, n=2_000_000, seed=0) -> dict[int, float]`.
  - `train_flops_per_token(cfg, r_dist=None) -> float` y `infer_flops_per_token(cfg, r=None, ctx=2048) -> float`.
  - Fórmulas (iguales a `notes/calc/rsampler.py`):
    - capa, hacia adelante: 2·12d² + 2·T·d;
    - adaptador: 2·2d²;
    - cabeza: 2·d·V;
    - entrenamiento = fwd + 2 × (fwd de la parte con gradiente); las vueltas sin gradiente sólo cuentan su fwd.

- [ ] **Step 1: Tests**, con los valores de PLAN §6.2 (±0,01 GFLOP en entrenamiento y ±0,005 en inferencia):

```python
def test_train_flops_table(): # G8 0.42, G20 1.04, L4 1.07, Lr (pln) 1.05
def test_infer_flops_table(): # G8 0.14, G20 0.35, L4 0.36, Lr(r) == 0.069 + 0.072*r for r in 1..24
def test_param_counts_match_model(): # param_counts(build_model(cfg))['non_embedding'] equals the analytic count
```

- [ ] **Step 2:** FAIL → implementar → PASS.
- [ ] **Step 3: Commit** `feat: parameter and FLOP accounting`.

### Task 11: Configuración y loop de entrenamiento

**Files:**
- Create: `src/jazzloop/config.py`, `src/jazzloop/train_loop.py`, `scripts/train.py`, `configs/base.yaml`
- Test: `tests/test_train_loop.py`

**Interfaces:**
- Consumes: Tasks 8–10 y `env_info()` (Task 1).
- Produces:
  - `@dataclass RunConfig`:
    - identidad: `name`, `regime: Literal["smoke","sweep","pre","ft","scr"]`, `model: ModelConfig`;
    - optimización: `lr`, `warmup_steps`, `decay_frac=0.2`, `weight_decay=0.1`, `clip=1.0`, `betas=(0.9, 0.95)`;
    - duración: `total_tokens: int | None` (smoke, sweep, pre) y `max_epochs: float | None` (ft, scr);
    - batch: `micro_bs=8`, `accum=8`, `seq_len=2048`;
    - semillas y datos: `data_seed=1234`, `seed=0`, `train_set`, `val_sets`, `piece_ids: list[int] | None` (para el overfit);
    - inicialización: `init_from: str | None`;
    - evaluación: `eval_every_steps: int | None` y `eval_every_epoch_frac: float | None`, `patience: int | None`;
    - otros: `ckpt_every=1000` y `compile=True`.
  - `load_config(path) -> RunConfig`: mezcla con `configs/base.yaml` y valida. Por ejemplo, `ft` exige `init_from`.
  - `wsd_lr(step, total_steps, warmup, peak, decay_frac) -> float`: con `decay_frac=1.0`, es warmup seguido de decaimiento lineal.
  - `param_groups(model, wd) -> list[dict]`: con decay los parámetros con ndim ≥ 2, salvo el embedding.
  - `train(cfg, run_dir: Path) -> dict`. Escribe en `run_dir`:
    - `config.yaml` (resuelto + `env_info`);
    - `log.csv` (step, tokens, lr, loss, grad_norm, tok_s, r, mem_gb);
    - `val.csv`, `monitors.csv`;
    - `gpu.csv`: un hilo con `nvidia-smi --query-gpu=power.draw,clocks.sm,temperature.gpu,utilization.gpu --format=csv` cada 30 s;
    - `ckpt/last.pt`, `ckpt/decay_start.pt`, `ckpt/best.pt` (ft y scr), `final.pt` (sólo los pesos);
    - y una marca: `DONE` o `DIVERGED`.
  - **Reanudación:** si existe `ckpt/last.pt` se restauran el modelo, el optimizador, el paso, el estado del `DepthSampler` y los RNG de torch y numpy. Los datos se reanudan desde el paso (Task 8).
  - **Pasos por época** (ft y scr) = ⌈n_tokens(train)/(64·2048)⌉. Se evalúa cada ⌈¼ de época⌉ pasos, con early stopping de paciencia 4 sobre el bpn de PiJAMA-val.
  - **Lr:** un r por micro-batch, sacado del `DepthSampler(seed=data_seed+7)`. Cada 100 pasos se registran `monitors()` y `r`.
  - **NaN o Inf** en la pérdida → se escribe `DIVERGED` con el paso y se sale con código 3. Un pico de más de 2× la EMA de la pérdida queda en `log.csv`.
  - La validación usa `evaluate.evaluate_pieces` (Task 12) con ventanas **sin solapamiento** (stride = seq_len).

- [ ] **Step 1: Tests:**

```python
def test_wsd_lr(): # 0 at step 0, peak at warmup, peak on the plateau, linear in the last 20 %, 0 at the end
def test_param_groups(): # norms and embedding without decay; Linear weights with decay
def test_overfit_tiny(): # GPT d=64, 2 layers, a single repeated sequence: loss < 0.1 in 300 steps
@pytest.mark.gpu
def test_resume_equivalence(tmp_path): # tiny looped pln: 6 straight steps vs 3 + simulated kill + resume 3 -> losses allclose(rtol=1e-4) and same r sequence   (Review Focus 4)
def test_nan_marks_diverged(tmp_path): # inject NaN -> DIVERGED exists, exit code 3
def test_early_stopping(tmp_path): # synthetic val curve -> stops at the expected eval; best.pt from the best step
```

- [ ] **Step 2:** FAIL → implementar → PASS.
- [ ] **Step 3: Commit** `feat: training loop with WSD, exact resume, monitors, early stopping`.

### Task 12: Evaluación de NLL y pisos triviales

**Files:**
- Create: `src/jazzloop/evaluate.py`, `src/jazzloop/ngram.py`, `scripts/evaluate.py`
- Test: `tests/test_evaluate.py`

**Interfaces:**
- Consumes: `eval_windows` y `collate_eval` (Task 8), `Tok.type_of` (Task 3) y los modelos (Task 9).
- Produces:
  - `evaluate_pieces(model, store: TokenStore, piece_ids, tok, r=None, stride=1024, micro_bs=8) -> pd.DataFrame`. Una fila por pieza, con `piece_id, bits_total, bits_time, bits_pitch, bits_vel, bits_dur, bits_special, n_tokens, n_notes, seconds`, donde n_notes = número de objetivos Pitch puntuados.
  - `summarize(df) -> dict`: micro-promedios `bpn, bpn_time, bpn_pitch, bpn_vel, bpn_dur, nats_per_token, bits_per_second`.
  - `check_test_access(split: str) -> None`: si `split` empieza con `"test"` y el sha256 de `results/prereg.md` no coincide con `results/prereg.sha256`, lanza `PermissionError("PiJAMA-test bloqueado hasta el preregistro (results/prereg.md)")`.
  - `ngram.UnigramByType.fit(ids_iter)` y `ngram.KneserNey4.fit(ids_iter)`: KN interpolado, D = 0,75, órdenes 1–4, con conteos sobre n-gramas codificados en `int64` y `np.unique`. `.bits(ids) -> np.ndarray`.
  - `scripts/evaluate.py --run runs/X [--ckpt best|final] --split val|test|test_title_disjoint|jtd|aria_val --r 1,2,4 ...`:
    - escribe `runs/X/eval/<split>_r<r>.parquet` + `.json`;
    - `--ngram` evalúa los pisos;
    - antes de leer cualquier dato llama a `check_test_access`.

- [ ] **Step 1: Tests:**

```python
def test_uniform_model_bpn(): # mock model with constant logits -> bpn == log2(676) * n_tokens / n_notes
def test_type_decomposition_sums(): # bits_time+pitch+vel+dur+special == bits_total
def test_stride_scoring_integration(): # each token scored exactly once through evaluate_pieces
def test_test_guard(tmp_path, monkeypatch): # without prereg -> PermissionError and no file written; with matching sha -> passes   (Review Focus 5)
def test_kn_normalizes(): # 5 random contexts: sum_v p(v|ctx) == 1 ± 1e-6; KN < unigram bits on a repetitive toy corpus
```

- [ ] **Step 2:** FAIL → implementar → PASS.
- [ ] **Step 3: Commit** `feat: piecewise NLL evaluation, test-access guard, n-gram floors`.

### Task 13: Generación con caché KV y salida adaptativa

**Files:**
- Create: `src/jazzloop/generate.py`, `scripts/generate.py`
- Modify: `src/jazzloop/model.py` (agregar `KVCache` y los métodos `step`)
- Test: `tests/test_generate.py`

**Interfaces:**
- Consumes: Task 9 (modelos) y Task 3 (`Tok.decode`).
- Produces:
  - `KVCache(B, H, T_max, head_dim, dtype, device)`: K y V preasignados, con `.length`.
    - En el looped hay un `KVCache` por capa para el prelude y la coda, y uno por (iteración i ≤ r_max, capa del núcleo).
  - `GPT.step(ids_t: LongTensor[B, 1], caches) -> logits[B, V]`.
  - `LoopedLM.step(ids_t, caches, r: int | None, exit_tau: float | None, r_max=16) -> tuple[logits, LongTensor exit_depth]`:
    - con `exit_tau`, el token sale en la primera i ≥ 2 con KL(p_i ‖ p_{i−1}) < τ, o en r_max;
    - **deepest-available:** al salir en e se copian sus K/V de la iteración e a las cachés de las iteraciones e+1…r_max.
  - `sample_top_p(logits, p, temperature, generator) -> LongTensor`.
  - `generate(model, prompts: LongTensor[B, P], n_new, temperature=1.0, top_p=0.95, r=None, exit_tau=None, seed=0) -> tuple[LongTensor, dict]`. Las estadísticas: profundidad de salida media y tokens/s.
  - `make_prompts(store: TokenStore, piece_ids, tok, n=100, prompt_len=512, seed=0) -> tuple[LongTensor, pd.DataFrame]`:
    - offset aleatorio en un borde de nota (Pitch o TimeShift precedido por Duration), nunca en la posición 0;
    - guarda también la continuación real de 1.536 tokens;
    - se escribe en `data/prompts/test_prompts.npz`.
  - `scripts/generate.py --run runs/X --prompts ... --r 4 [--exit-tau T] --samples 2 --out results/gen/<sys>/`: escribe un `.mid` por muestra, `ids.npz` y `stats.json`. Corre sin compile y con todos los prompts en un batch.

- [ ] **Step 1: Tests** (en fp32 sobre modelos chicos):

```python
def test_cache_equals_full_gpt(): # logits step by step with cache == full forward at every position (atol 1e-4)
def test_cache_equals_full_looped_fixed_r(): # r=3, same
def test_adaptive_tau_zero_equals_rmax(): # exit_tau=0 -> all exits at r_max, logits == fixed r_max
def test_deepest_available_copy(): # token that exits at 2 -> caches 3..r_max hold its iteration-2 K/V
def test_top_p(): # p=0.5 on [0.4, 0.3, 0.2, 0.1] only samples ids {0, 1}
def test_generated_decodes(tok): # random untrained-model output -> tok.decode returns (notes, violations) without raising
```

- [ ] **Step 2:** FAIL → implementar → PASS.
- [ ] **Step 3: Commit** `feat: KV-cached sampling, per-iteration caches, adaptive exit`.

### Task 14: Métricas musicales y HCDF

**Files:**
- Create: `src/jazzloop/music_metrics.py`, `scripts/music_metrics.py`
- Test: `tests/test_music_metrics.py`

**Interfaces:**
- Consumes: `QNOTE_DTYPE` (Task 2), `Tok.decode` (Task 3) y la salida de `generate.py` (Task 13).
- Produces:
  - `chroma(q, frame_ms=50) -> np.ndarray[T, 12]`, ponderado por velocidad, contando cada nota mientras suena.
  - `hcdf(q, frame_ms=50, sigma_ms=200) -> np.ndarray[T]`:
    - croma suavizado con una gaussiana, normalizado L1, y llevado al centroide tonal 6-D de Harte et al. (2006): radios r1 = 1, r2 = 1 y r3 = 0,5 para quintas, terceras menores y terceras mayores;
    - HCDF(n) = ‖ζ(n+1) − ζ(n−1)‖.
  - `harmonic_change_peaks(h, pct=80) -> np.ndarray[int]`: máximos locales por encima del percentil `pct` de la pieza.
  - `estimate_chords(q, win_ms=1000) -> list[tuple[float, int, str]]`: plantillas maj, min, 7, m7, maj7, m7b5 y dim7 × 12 raíces, por coseno. `chord_tone_ratio(q, chords) -> float`.
  - `clip_metrics(q, prompt_q=None) -> dict`: las métricas de PLAN §8.4, con estas claves exactas: `notes_per_s, polyphony, pitch_mean, pitch_std, pitch_range, pc_entropy_2s, pc_entropy_8s, log_ioi, log_dur, vel_mean, vel_std, top_intervals, repetition_4gram, hcdf_peaks_per_s, tonal_consistency`. Las distribuciones van como arrays.
  - `overlap_area(x, y) -> float` (KDE gaussiana con ancho de Scott sobre una grilla común) y `wasserstein_norm(x, y_real) -> float` (= `scipy.stats.wasserstein_distance` / std(y_real)).
  - `scripts/music_metrics.py --gen results/gen/<sys>/ --real data/prompts/test_prompts.npz` escribe `results/metrics/<sys>.parquet` y una tabla de OA y Wasserstein.
  - FMD es opcional y queda fuera de los tests: `pip install frechet-music-distance==1.0.0`, sólo si el usuario aprueba bajar CLaMP 2 (4,5 GB).

- [ ] **Step 1: Tests:**

```python
def test_hcdf_detects_change(): # C major 0–2 s, F# major 2–4 s -> argmax HCDF within ±150 ms of 2.0 s
def test_hcdf_constant_flat(): # same chord for 4 s -> max HCDF in the interior < 0.05
def test_pc_entropy(): # a single pitch -> 0; 12 equiprobable pitch classes -> log2(12)
def test_repetition_rate(): # repeated motif > 0.8; random < 0.2
def test_overlap_area(): # OA(x, x) ≈ 1 (±0.01); disjoint < 0.05
def test_chord_estimate(): # C E G B -> (0, "maj7")
```

- [ ] **Step 2:** FAIL → implementar → PASS.
- [ ] **Step 3: Commit** `feat: grid-free music metrics, HCDF, chord templates, distribution distances`.

### Task 15: Análisis de profundidad de salida (H5)

**Files:**
- Create: `src/jazzloop/exit_analysis.py`, `scripts/exit_analysis.py`, `scripts/adaptive_decode.py`
- Test: `tests/test_exit_analysis.py`

**Interfaces:**
- Consumes: `LoopedLM.forward(readout="all")` (Task 9), `eval_windows` (Task 8), `hcdf` (Task 14), los parquet de evaluación por token de G20 (Task 12, con la opción `--per-token`) y `generate.LoopedLM.step` (Task 13).
- Produces:
  - `iterate_stats(model, store, piece_ids, r_max=16) -> dict[str, np.ndarray]`: por objetivo puntuado, `kl` [N, r_max−1] (KL(p_i ‖ p_{i−1}) en nats, i = 2…16), `nll` [N, r_max], `ent` [N, r_max], `target`, `pos`, `piece`, `abs_index`. El KL se calcula al vuelo, sin guardar logits.
  - `exit_depth(kl, tau) -> np.ndarray[int]`: mín i ≥ 2 con kl < τ, o r_max si nunca se cumple.
  - `calibrate_tau(kl_val, target_mean=4.0) -> float`: bisección en log τ.
  - `covariates(stats, store, notes_store, tok, g20_bits) -> pd.DataFrame`: una fila por token **predicho**; la posición t se atribuye a x_{t+1}. Columnas: `type, prev_type, entropy, surprise, g20_bits, log_freq, pos, density_2s, polyphony, register, hcdf, post_silence`. Con `prev_type` sale el análisis secundario de la decisión después de un Duration (TimeShift o Pitch).
  - `fit_h5(df) -> dict`: sobre los tokens Pitch, OLS de z(e) contra las covariables estandarizadas + `C(piece)`, con `cov_type="cluster"` agrupado por pieza (statsmodels). Devuelve `coef_hcdf, ci_lo, ci_hi, p, n` y los coeficientes secundarios.
  - `scripts/exit_analysis.py --run runs/ft_Lr_best --split val --calibrate`: escribe `results/tau.json`. Con `--split test` (después del preregistro), escribe `results/h5.json` y `results/exit_by_type.csv`.
  - `scripts/adaptive_decode.py`: 20 ventanas de test, batch 1, token por token con `exit_tau = τ*`. Reporta la correlación de e_t entre lockstep y adaptativo, bpn contra profundidad media (adaptativo contra r fijo con la misma media) y el tiempo de reloj → `results/adaptive.json`.

- [ ] **Step 1: Tests:**

```python
def test_exit_depth_basic(): # rows with known KL -> expected depths; never below tau -> r_max
def test_attribution_shift(): # the depth computed at position t lands on the row of token t+1
def test_calibrate_tau(): # higher tau -> lower mean depth; reaches target ±0.05 on synthetic data
def test_fit_h5_recovers(): # synthetic data with coef 0.3 -> CI contains 0.3 and excludes 0; with no effect -> CI contains 0
```

- [ ] **Step 2:** FAIL → implementar → PASS.
- [ ] **Step 3: Commit** `feat: exit-depth analysis, tau calibration, H5 regression, adaptive-decoding check`.

### Task 16: Estadística, preregistro y agregación

**Files:**
- Create: `src/jazzloop/stats.py`, `scripts/prereg.py`, `scripts/aggregate.py`
- Test: `tests/test_stats.py`

**Interfaces:**
- Consumes: los parquet por pieza de la Task 12 y los json de las Tasks 13–15.
- Produces:
  - `paired_bootstrap(bits_a, bits_b, notes, n_boot=10_000, seed=0) -> dict`: devuelve `delta, lo, hi`. Remuestrea piezas, y delta = Σbits_a/Σnotes − Σbits_b/Σnotes.
  - `rho_bootstrap(bits_g8, bits_g20, bits_l4, notes, n_boot=10_000, seed=0) -> dict`: devuelve `rho, lo, hi, gap_over_se`. Si bpn_G8 − bpn_G20 ≤ 2 SE, `rho = nan`.
  - `seed_average(dfs: list[pd.DataFrame]) -> pd.DataFrame`: bits por pieza promediados entre semillas.
  - `decide(boot: dict, per_seed_deltas: list[float]) -> Literal["A<B", "A>B", "no distinguible"]`: se afirma A<B (o A>B) sólo si el IC excluye 0 **y** el signo es el mismo en todas las semillas.
  - `robust(decision_full: str, decision_title_disjoint: str) -> str`: si los signos no coinciden, devuelve "no robusta al solapamiento de composiciones" (PLAN §8.2).
  - `memorization_gap(bits, notes, has_title_in_train: pd.Series, n_boot=10_000, seed=0) -> dict`: bpn(con título en train) − bpn(sin título en train) por brazo, con IC.
  - `prereg.py`:
    - junta los checkpoints elegidos en val (`results/ft_choice.json` y SCR), los sha256 de los configs, τ* (`results/tau.json`) y r* (el mejor r de Lr en val);
    - copia las hipótesis y criterios de PLAN §3 y §8.2 y el commit de git;
    - escribe `results/prereg.md` y `results/prereg.sha256`;
    - **se niega a correr si el árbol de git está sucio**.
  - `aggregate.py --phase pre|ft|final` escribe `results/tables/*.csv`, `results/figures/*.png` y `results/summary.md`. Contenido:
    - bpn por brazo y régimen, con su descomposición;
    - curvas de r;
    - ρ con IC;
    - profundidad de salida por tipo;
    - forest plot de H5;
    - tabla de OA;
    - contabilidad de §6.4.

- [ ] **Step 1: Tests:**

```python
def test_bootstrap_covers_true_delta(): # a = b + 0.1 bits/note -> lo < 0.1 < hi
def test_rho_nan_when_gap_small():
def test_decide(): # CI excludes 0 but one seed flips the sign -> "no distinguible"
def test_robust(): # "A<B" on the full test and "A>B" on title-disjoint -> "no robusta al solapamiento de composiciones"
def test_prereg_refuses_dirty_tree(tmp_path): # temp git repo with an uncommitted change -> exit 1
```

- [ ] **Step 2:** FAIL → implementar → PASS.
- [ ] **Step 3: Commit** `feat: paired bootstrap, rho, decision rule, preregistration, aggregation`.

### Task 17: Orquestación: configs, cola, selección y benchmark

**Files:**
- Create: `scripts/make_configs.py`, `scripts/run_queue.py`, `scripts/select_lr.py`, `scripts/select_ft.py`, `scripts/bench.py`
- Test: `tests/test_orchestration.py`

**Interfaces:**
- Consumes: `RunConfig` y `train` (Task 11) y `env_info` (Task 1).
- Produces:
  - `make_configs.py --phase smoke|sweep|pre|ft|ft_seeds|scr|scr_ext` escribe `configs/<phase>_<arm>[_...].yaml` y `queues/<phase>.txt`, en el orden G8, L4, G20, Lr.
    - `smoke`, en este orden:
      1. GPT d512×8 en PiJAMA-train, 150M tokens;
      2. G8 sandwich y G8 pre-norm, 100M tokens de Aria cada uno;
      3. Lr con overfit sobre una pieza (`piece_ids=[pieza fija]`, 300 pasos).
    - `sweep`: 12 configs con las grillas de PLAN §7.2, 200M tokens y warmup 150.
    - `pre`: 4 configs con D de `results/phase0_bench.json` y la LR de `results/lr_choice.json`.
    - `ft`: 16 configs (4 brazos × LR {0,1; 0,3}× la de PRE × dropout {0; 0,1}), semilla 0, con `init_from=runs/pre_<brazo>/final.pt`.
    - `ft_seeds`: 8 configs (el mejor de cada brazo según `results/ft_choice.json`, semillas 1 y 2).
    - `scr`: 4 configs con semilla 0.
    - `scr_ext`: sólo si `results/scr_rule.json` lo pide (PLAN §7.5).
  - `run_queue.py queues/<x>.txt`:
    - por cada línea: si `runs/<name>/DONE` o `DIVERGED` existen, la saltea;
    - si no, corre `python scripts/check_env.py && python scripts/train.py <cfg>` en un subproceso;
    - si sale con un código ≠ 0 y ≠ 3, reintenta una vez (reanuda);
    - anota todo en `queues/<x>.log`;
    - está pensado para correr en tmux, sin monitoreo activo.
  - `select_lr.py`: lee el último bpn de Aria-val de `runs/sweep_*` y escribe `results/lr_choice.json`. Si el mejor valor está en un borde, imprime el config extra y sale con código 2 (regla de borde, PLAN §7.2).
  - `select_ft.py [--scr-rule]`: elige el mejor config de FT de cada brazo por bpn en PiJAMA-val (`results/ft_choice.json`). Con `--scr-rule`, aplica la regla de PLAN §7.5 (`results/scr_rule.json`).
  - `bench.py --minutes 10`:
    - mide G20, L4 y Lr con r ∈ {1, 4, 8, 12}, compilados, con datos aleatorios del vocabulario;
    - registra tok/s, memoria pico, potencia y clock;
    - aplica la regla de D: el mayor D ∈ {1e9; 1,5e9; 2e9} con Σ horas de los 4 brazos ≤ 50;
    - escribe `results/phase0_bench.json`;
    - si Lr con r = 12 no entra en memoria, reporta el plan B (micro 4 × acumulación 16).

- [ ] **Step 1: Tests:**

```python
def test_make_configs_counts(): # sweep 12; pre 4 all with data_seed 1234; ft 16 with init_from; arm order G8, L4, G20, Lr
def test_select_lr_edge_rule(tmp_path): # best at the edge -> exit 2 with the next value; interior -> json
def test_run_queue_skips_and_continues(tmp_path): # dummy configs: DONE skipped, failure retried once, the next one still runs
def test_d_rule(): # measured throughput -> expected D
```

- [ ] **Step 2:** FAIL → implementar → PASS.
- [ ] **Step 3: Commit** `feat: config generation, sequential run queue, LR/FT selection, phase-0 benchmark`.

### Task 18 (opcional): Render de audio y prueba de escucha

**Files:**
- Create: `scripts/render_audio.py`, `scripts/listening_test.py`
- Test: `tests/test_listening.py`

**Interfaces:**
- `render_audio.py in.mid out.wav`:
  - corre `tools/fluidsynth-env/bin/fluidsynth -ni -R 0 -C 0 -g 0.5 -r 44100 -T wav -F out.wav <sf2> in.mid`;
  - normaliza a −23 LUFS con pyloudnorm.
- `listening_test.py build`:
  - elige 8 prompts de pianistas distintos (sembrado) y la muestra 0 de cada sistema (Real, G20, L4, Lr@r*);
  - corta los últimos 5 s del prompt + 20 s de continuación;
  - arma hojas balanceadas de 24 pares por oyente (cada tipo de par 4 veces, con prompts rotados);
  - escribe `results/listening/` con los WAV, `design.csv` y `index.html` (página local que exporta las respuestas a CSV).
- `listening_test.py analyze answers/*.csv`:
  - `choix.ilsr_pairwise(4, data, alpha=0.01)`, con bootstrap sobre oyentes;
  - test binomial por tipo de par con corrección de Holm;
  - escribe `results/listening.md`.

- [ ] **Step 1: Tests:**

```python
def test_design_balanced(): # per listener: each of the 6 pair types 4 times; each prompt >= 2 times
def test_bt_recovers_order(): # synthetic preferences A>B>C>D -> same order of strengths
```

- [ ] **Step 2:** FAIL → implementar → PASS.
- [ ] **Step 3: Commit** `feat: audio rendering and pairwise listening test`.

---

## Runbook (para correr una vez implementado)

Todo se corre desde `/home/lfrachelle/jazz-looped` con `.venv/bin/python`. Las colas largas van en tmux (`tmux new -s jazz '...'`) y no se monitorean: se revisan al terminar. Las horas son las de PLAN §10.

| Fase | Comandos | Duración | Listo cuando |
|---|---|---|---|
| 0 Entorno | `bash scripts/setup_env.sh`; `pytest -q -m "not data"`; `python scripts/bench.py --minutes 10` | ½ día + 0,5 h de GPU | `results/phase0_bench.json` con D; Lr con r = 12 entra en memoria |
| 1 Datos | **(preguntar antes de descargar)** `python scripts/download.py --source pijama`, `--source jtd`, `--source aria`; `python scripts/build_tokenizer.py`; `python scripts/calibrate_fingerprint.py …`; `python scripts/build_ref_index.py`; `python scripts/make_splits.py`; `python scripts/build_jazz_corpus.py`; `python scripts/build_aria.py --workers 16`; `python scripts/report_data.py`; `pytest -q -m data` | 1–1,5 días; Aria ~20–40 min de CPU | Criterios de salida de PLAN §10, Fase 1 |
| 2 Humo | `python scripts/make_configs.py --phase smoke`; `python scripts/run_queue.py queues/smoke.txt`; `python scripts/generate.py --run runs/smoke_gpt512 …` → el usuario escucha 5 MIDIs | ~1 h de GPU | Las muestras suenan a piano; G8 sandwich ≈ G8 pre-norm; el overfit de Lr baja la pérdida a ~0 |
| 3 Barrido | `make_configs --phase sweep`; en tmux, `run_queue queues/sweep.txt`; `python scripts/select_lr.py` | ≈ 14 h | `results/lr_choice.json`; ninguna LR elegida diverge |
| 4 PRE | `make_configs --phase pre`; en tmux, `run_queue queues/pre.txt`; `python scripts/aggregate.py --phase pre` | ≈ 46 h | H0 se cumple en Aria-val; monitores del looped sanos |
| 5 FT/SCR | `make_configs --phase ft` → cola → `select_ft.py` → `make_configs --phase ft_seeds` → cola → `make_configs --phase scr` → cola → `select_ft.py --scr-rule` → (`scr_ext` si corresponde) | 16 h + 7–30 h | `results/ft_choice.json` y `scr_rule.json` |
| 6 Evaluación | Barrido de r de Lr en val (`evaluate.py --split val --r 1,…,24`) → r*; `exit_analysis.py --split val --calibrate` → τ*; `make_prompts`; **`prereg.py` + commit**; `evaluate.py --split test`, `test_title_disjoint` y `jtd` para todos los brazos; `exit_analysis.py --split test`; `generate.py` (7 sistemas); `music_metrics.py`; `adaptive_decode.py`; `aggregate.py --phase final` | ≈ 6 h | `results/summary.md` completo |
| 7 Informe | Informe en `results/` y escucha opcional (Task 18) | 1 día | — |

**Mientras corre la Fase 1** (CPU) se pueden implementar las Tasks 8–17. Con los datos listos, la Fase 0 y la 2 se pueden correr en cualquier orden.
