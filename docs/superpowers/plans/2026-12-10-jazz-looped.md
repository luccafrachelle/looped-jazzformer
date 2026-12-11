# Jazz-Looped Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Ejecución:** elegida por el usuario: subagent-driven (un implementador nuevo por tarea, un revisor después de cada una y una revisión de toda la rama al final).

**Versión:** v3, final, después de tres rondas de crítica (resumen en PLAN §16; las versiones anteriores están en `notes/revision/`).

**Goal:** Implementar todo el pipeline (datos → tokenizador → GPT y looped → entrenamiento → evaluación → análisis) para correr en la RTX 5090 Laptop el experimento de `PLAN.md`, de forma que después sólo haya que ejecutar el runbook del final.

**Architecture:**
- Un paquete Python `jazzloop` (layout `src/`) con módulos chicos, uno por responsabilidad, y scripts de línea de comandos que los orquestan.
- Un YAML por corrida, y colas secuenciales que corren en tmux.
- Los tokens de preentrenamiento viven en un memmap `uint16`. El jazz se guarda como notas en ms, para aplicar los aumentos al vuelo.
- Ningún split de test se lee antes del preregistro: la guardia está en la capa de datos.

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
- **Entorno:** Python 3.12.3. `.venv` hereda `~/.venvs/main` con `zz_main_venv.pth`. torch tiene que ser == 2.11.0+cu128; `scripts/check_env.py` lo verifica al empezar cada corrida. `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` en todas las corridas.
- **Versiones fijadas:** `miditok==3.1.1`, `symusic==0.6.0`, `ziglang==0.17.1` y `choix==0.5.0`. El resto se congela en `requirements.lock`.
- **Vocabulario:** el de `data/tokenizer/tsd10ms.json` (676 tokens). PAD/BOS/EOS = 0/1/2. Ningún módulo hardcodea otros ids: los tipos de token salen de `Tok`.
- **Modelo:**
  - d = 768, 12 cabezas × 64, SwiGLU con oculta de 2048, RoPE θ = 10.000, contexto 2048, vocabulario 676;
  - embedding atado ×√d;
  - **pre-norm** RMSNorm (eps 1e-6) + QK-norm;
  - sin bias.
- **Brazos:**
  - G8: 8 capas;
  - G20: 20 capas;
  - L4: 2 + [4]×4 + 2, r = 4;
  - Lr: 2 + [4]×r + 2, con r = 1 + Poisson(e^τ), τ ~ N(ln 3 − 0,125; 0,5) y tope 12. BPTT completo hasta r = 8; si r > 8, las primeras r − 8 vueltas van sin gradiente.
- **Inyección:** e = n_e(prelude(x)), h₀ = e y h_i = n_h(Core(A([e ‖ h_{i−1}]))), con n_e y n_h RMSNorm propias y A inicializado en [I ‖ 0].
- **Init:** matrices N(0, 2/(5d)). Proyecciones de salida N(0, 1/(5·d·l)), con l = 8 en G8 y l = 20 en G20, L4 y Lr.
- **Entrenamiento:**
  - AdamW con β = (0,9; 0,95) y eps 1e-8;
  - weight decay 0,1 sólo en matrices (no en el embedding);
  - clip 1,0;
  - bf16 autocast con pesos fp32;
  - batch global 64 × 2048 (micro 8 × acumulación 8).
- **Schedules:**
  - PRE y barrido: WSD, warmup 1.000 (150 en el barrido) y decaimiento lineal a 0 en el último 20 %;
  - FT: warmup 100, LR constante y ramas en las épocas {1, 2, 4};
  - SCR: warmup 200, LR constante y ramas en las épocas {2, 4, 8, 16};
  - **rama** desde el paso b: decaimiento lineal a 0 en round(0,2·b) pasos y evaluación en PiJAMA-val al final. El tramo constante se corta en cuanto una rama da peor que la mejor anterior por más de 0,2 %; el elegido es el final de la mejor rama (PLAN §7.4).
- **Semillas:**
  - `data_seed = 1234`, la misma para todos los brazos de un régimen;
  - `model_seed = 0` en PRE, salvo G8-s1 (`model_seed = 1`);
  - en FT y SCR, `seed ∈ {0, 1, 2}` fija el orden de datos, los aumentos y el dropout, y en SCR también la init.
- **Lr se valida y se elige siempre a r = 4.**
- **Evaluación:** ventanas de 2048 con paso 1024. bpn = bits / número de tokens Pitch puntuados. Cada fila por pieza lleva `group` para el bootstrap: el álbum (artista|álbum) en PiJAMA, el `file_id` en Aria y el pianista en JTD.
- **Guardia de test:** `TEST_SPLITS = {"test", "test_title_disjoint", "aria_test", "jtd_eval"}`. `NoteStore.ids` y `TokenStore.ids` levantan `PermissionError` con esos splits si `results/prereg.md` no existe o su sha256 no coincide con `results/prereg.sha256`. `ids("all")` exige `model_free=True`, y ningún script que cargue un modelo lo pasa.
- **Disco:** toda escritura grande (corpus, checkpoints) aborta si quedan < 10 GB libres. Retención:
  - `last.pt` (completo, rotativo) se borra al terminar;
  - `decay_start.pt` (completo) sólo en PRE;
  - `final.pt` de PRE en fp32, sólo pesos, porque arranca el FT;
  - el resto de los `final.pt` y `best.pt`, en bf16, sólo pesos.
- **Divergencia** (fuera del warmup): NaN/Inf → `DIVERGED`. Un pico, con la pérdida > 2× su EMA (vida media de 100 pasos), cuya EMA no vuelve a ≤ 1,1× la previa en 500 pasos → `SPIKE`. Las dos salen con código 3. Lo que hace `run_queue` depende del campo `on_diverge` del config (PLAN §7.6): con `halve_lr` (PRE y semillas 1–2 de FT/SCR) reencola la corrida una vez con la mitad de la LR y escribe `ALERT`; con `drop` (barrido, grillas de FT/SCR, humo) la deja como punto fallido y sigue.
- **Idioma:** identificadores, docstrings y mensajes de commit en inglés; informes (`results/*.md`) en español.
- Cada tarea termina con los tests en verde y un commit. Los tests que necesitan datos reales llevan `@pytest.mark.data` y los que necesitan GPU `@pytest.mark.gpu`; `pytest -q -m "not data"` tiene que pasar sin descargas.

## Review Focus

1. **Un miembro del tar de Aria que symusic no puede parsear** (MIDI corrupto o truncado). Se saltea y se anota en `skipped.csv`, y el stream sigue: una pieza rota no puede tirar abajo 40 minutos de construcción. → test en la Task 7.
2. **Una pieza que queda vacía o con < 2 notas después de limpiar** (por ejemplo, una ventana de interpretación mal anotada). Se excluye y se lista en `excluded.csv`; ningún dataset devuelve ventanas vacías. → tests en las Tasks 6 y 8.
3. **Una secuencia generada que rompe la gramática** (Pitch Pitch, empieza con Duration, termina a mitad de nota). `Tok.decode` no falla, descarta las notas incompletas y cuenta las violaciones. → test en la Task 3.
4. **Una corrida que se corta en cualquier momento** (corte de luz, OOM, suspensión, cierre de tmux), incluso en medio de una rama de FT/SCR. `run_queue` la reanuda desde `ckpt/last.pt`, y las pérdidas siguientes coinciden con las de una corrida sin corte. → test en la Task 12.
5. **Pedir un split de test antes del preregistro, desde cualquier script** (evaluate, exit_analysis, generate, make_prompts, music_metrics). La capa de datos levanta `PermissionError` y no se escribe nada. → tests en las Tasks 6 y 11.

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
  __init__.py             ensure_cc(), ensure_alloc_conf(), env_info()
  guard.py                TEST_SPLITS, check_test_access()
  notes.py                dtypes de notas, plegado del pedal, limpieza, cuantización, aumentos
  midi_io.py              MIDI (bytes o ruta) → notas; notas → symusic.Score (tpq 50, 120 BPM)
  tokenizer.py            Tok: MidiTok TSD + decodificador propio robusto + tipos de token
  fingerprint.py          skyline, n-gramas hasheados, RefIndex (con y sin voto por offset)
  splits.py               títulos normalizados, grupos de álbum (union-find), split por álbum
  corpus.py               NoteStore y TokenStore (memmap + parquet), con la guardia en .ids()
  aria.py                 lectura en streaming del tar, worker por miembro, held-out deduplicado
  data.py                 PretrainStream, JazzWindows, step batches, eval_windows, collate, fixed_subset
  depth.py                DepthSampler (Poisson-lognormal de Huginn)
  model.py                Block, GPT, LoopedLM, KVCache, alloc_caches, build_model, compile_regional
  flops.py                conteo de parámetros y FLOPs
  evaluate.py             NLL por pieza, por tipo y por token, resúmenes
  ngram.py                pisos triviales: unigrama por tipo y Kneser–Ney de orden 4
  config.py               RunConfig + carga de YAML
  train_loop.py           train(): WSD y ramas, acumulación, checkpoints, reanudación, monitores, divergencia
  generate.py             muestreo con caché KV (r fijo y salida adaptativa)
  music_metrics.py        métricas por clip, croma, HCDF, grupos de onset, acordes, OA y Wasserstein
  exit_analysis.py        estadísticas por iteración, profundidad de salida, covariables, OLS y placebo de H5
  stats.py                bootstrap por grupos, ρ, diferencia en diferencias, H4, decisión, r*
scripts/
  setup_env.sh  check_env.py  bench.py
  download.py  build_tokenizer.py  calibrate_fingerprint.py  build_ref_index.py
  make_splits.py  build_jazz_corpus.py  validate_tokenizer.py  validate_hcdf.py  set_h5_mode.py
  build_aria.py  report_data.py  cleanup.py
  train.py  evaluate.py  make_prompts.py  generate.py  music_metrics.py  exit_analysis.py  adaptive_decode.py
  make_configs.py  run_queue.py  select_lr.py  select_ft.py  prereg.py  aggregate.py
  render_audio.py  listening_test.py            (opcional, Task 18)
tests/  test_<módulo>.py, uno por módulo; fixtures sintéticas en tests/conftest.py;
        tests/fixtures/pedal_fold_ref.py (copia de la función de referencia del pedal)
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
  - `jazzloop.ensure_alloc_conf() -> str`: si `PYTORCH_CUDA_ALLOC_CONF` no está definido, lo fija en `expandable_segments:True`. Devuelve el valor. Se llama al importar el paquete, antes de cualquier reserva en la GPU.
  - `jazzloop.env_info() -> dict`: python, torch, cuda, triton, miditok, symusic, nombre y capacidad de la GPU, driver, `PYTORCH_CUDA_ALLOC_CONF`, CC y `git rev-parse HEAD`. Cada corrida lo guarda en su `config.yaml`.
  - `scripts/check_env.py`: sale con 0 si torch == "2.11.0+cu128", la capacidad CUDA es (12, 0), miditok == "3.1.1", symusic == "0.6.0" y el CC resuelto existe y es ejecutable (gcc en el PATH o `tools/cc`); si no, con 1 y un mensaje que dice qué falló.

- [ ] **Step 1: `git init`.** Crear `.gitignore` con `.venv/ data/ runs/ results/audio/ tools/pyinclude/ tools/fluidsynth-env/ __pycache__/ *.egg-info/ queues/*.log queues/*.ALERT_DISK`. Copiar `tools/`.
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
def test_alloc_conf_default(monkeypatch):
    monkeypatch.delenv("PYTORCH_CUDA_ALLOC_CONF", raising=False)
    assert jazzloop.ensure_alloc_conf() == "expandable_segments:True"
def test_check_env_fails_without_cc(monkeypatch, tmp_path): # CC pointing to a missing file -> check_env exit code 1, message names CC
@pytest.mark.gpu
def test_compile_smoke():
    f = torch.compile(lambda x: F.gelu(x) * 2); x = torch.randn(256, device="cuda")
    assert torch.allclose(f(x), F.gelu(x) * 2, atol=1e-5)
```

- [ ] **Step 4:** `bash scripts/setup_env.sh && .venv/bin/pytest tests/test_env.py -q`. Esperado: FAIL, porque `jazzloop` todavía no tiene `ensure_cc`.
- [ ] **Step 5:** Implementar `__init__.py` y `check_env.py`. Esperado: PASS (7 tests). `python scripts/check_env.py` imprime el JSON de `env_info()` y sale con 0.
- [ ] **Step 6: Commit** `chore: scaffold, layered venv, zig CC, allocator config and env check`.

### Task 2: Notas, plegado del pedal y lectura de MIDI

**Files:**
- Create: `src/jazzloop/notes.py`, `src/jazzloop/midi_io.py`, `tests/fixtures/pedal_fold_ref.py`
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
  - `notes.pedal_intervals(times_s, values, t_end) -> np.ndarray[float64]` de forma (k, 2): valor ≥ 64 = abajo; sólo cuentan los intervalos de largo > 0; una pulsación abierta al final se cierra en `t_end` (el último offset).
  - `notes.fold_sustain(n, intervals) -> np.ndarray[NOTE_DTYPE]`: regla de Music Transformer. Un offset que cae con el pedal abajo se mueve a la subida del pedal, con tope en el siguiente ataque de la misma altura; **nunca acorta** una nota (si el offset original ya pasaba ese ataque, queda igual). Es un puerto de `fold()` de `notes/research/scripts_tok/pedal_compare.py`.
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

- [ ] **Step 1: Crear la fixture de referencia.** Copiar literalmente `pedal_intervals` (l. 25–34) y `fold` (l. 36–49) de `notes/research/scripts_tok/pedal_compare.py` a `tests/fixtures/pedal_fold_ref.py`, con `import numpy as np` y un comentario que diga de dónde salen. **No importar el script:** su CLI corre a nivel de módulo desde la línea 71 y falla al importarse.
- [ ] **Step 2: Escribir los tests.** Usan `tests/conftest.py::make_midi_bytes(notes, tpq, tempos, cc64=None)`, que arma MIDIs sintéticos con symusic.

```python
def test_fold_extends_to_pedal_up(): # note 0–0.5 s, pedal 0.2–1.2 s -> dur 1200 ms
def test_fold_stops_at_same_pitch_reattack(): # C4 0–0.3 s and C4 0.8–1.0 s, pedal 0–2 s -> first ends at 800 ms, second at 2000 ms
def test_fold_never_shortens(): # C4 0–1.0 s and C4 0.5–0.7 s, pedal 0.8–2 s -> first keeps 1000 ms (original offset beyond the re-attack)
def test_fold_no_pedal_unchanged(): # with no CC64 (Hawthorne) the notes are identical
def test_fold_open_pedal_closed_at_last_offset(): # pedal down at 1 s that never goes up -> closed at the last offset
def test_fold_matches_reference(): # 20 seeded synthetic pieces: offsets equal tests/fixtures/pedal_fold_ref.fold (±1 ms)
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

- [ ] **Step 3:** `pytest tests/test_notes.py -q`. Esperado: FAIL (ImportError).
- [ ] **Step 4:** Implementar `notes.py` y `midi_io.py` con las firmas de arriba. La cuantización y la limpieza van vectorizadas con numpy, sin loops por nota. El plegado sigue la versión vectorizada de la referencia (`searchsorted` sobre los intervalos y `lexsort` por altura).
- [ ] **Step 5:** `pytest tests/test_notes.py -q`. Esperado: PASS (15).
- [ ] **Step 6: Commit** `feat: note arrays, sustain folding, cleaning, quantization, MIDI I/O`.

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
def test_vocab_layout(tok): # 676; ids PAD/BOS/EOS 0/1/2; contiguous ranges Pitch 3–90, Velocity 91–115, Duration 116–395, TimeShift 396–675
def test_time_values(tok): # 'TimeShift_0.1.50'->1, 'TimeShift_4.0.10'->200, 'TimeShift_4.1.10'->205, max DUR ticks == 600
def test_long_silence(tok): # a 14 s gap encodes as TimeShifts summing to 1400 ticks (600+600+200)
def test_roundtrip_exact_random(tok): # 200 seeded random pieces (chords, gaps up to 15 s, dur up to 600 ticks)
    # decode(encode(snap(q)))[0] == snap(q) after sorting by (onset, pitch); violations == 0
def test_decoder_matches_miditok(tok): # on 50 valid sequences, own decode == notes from miditok's tok.decode (after sorting)
def test_grammar_violations(tok): # [P,P,V,D] -> 1 violation, 1 note; starts with D -> 1; truncated [.., P, V] -> 1; never raises   (Review Focus 3)
def test_encode_order_invariant(tok): # shuffled input rows -> same ids
def test_saved_matches_research_artifact(tmp_path): # build+save; key fields equal notes/research/artefactos/tsd10ms_recommended.json['config']
```

- [ ] **Step 2:** `pytest tests/test_tokenizer.py -q`. Esperado: FAIL.
- [ ] **Step 3:** Implementar `tokenizer.py`. `scripts/build_tokenizer.py` guarda `data/tokenizer/tsd10ms.json` con `tokenizer.save(...)` y verifica que `len == 676`.
- [ ] **Step 4:** `pytest tests/test_tokenizer.py -q`. Esperado: PASS (8).
- [ ] **Step 5: Commit** `feat: TSD-10ms tokenizer wrapper with robust decoder`.

### Task 4: Fingerprint de grabaciones

**Files:**
- Create: `src/jazzloop/fingerprint.py`, `scripts/calibrate_fingerprint.py`, `scripts/build_ref_index.py`
- Test: `tests/test_fingerprint.py`
- Reference: `notes/research/scripts_datos/fp.py`, `fp2.py`, `cross_match.py` y `fp_calibrate2.py`. Dos configuraciones de `notes/research/01_datos.md` (tabla de artefactos):
  - **principal, "c3":** N = 6, alturas absolutas, ventana de skyline de 0,05 s y voto por offset, con el "mejor bin ±1"; umbral 0,08;
  - **sin voto, "c1":** N = 8, alturas absolutas, ventana de 0,035 s y solapamiento simple (sin voto), que sobrevive a cambios de velocidad; umbral 0,10 (92,8 % de recall, 1,1 % de falsos positivos).

  Se porta la lógica tal cual.

**Interfaces:**
- Consumes: `read_midi` y `NOTE_DTYPE` (Task 2).
- Produces:
  - `skyline(n, win_ms=50) -> tuple[np.ndarray[float64], np.ndarray[int16]]`: tiempos en s y alturas.
  - `grams(n, n_gram=6, min_distinct=3, win_ms=50) -> tuple[np.ndarray[uint64], np.ndarray[float32]]`: hash y primer onset de cada hash.
  - `FP_MAIN = dict(n_gram=6, win_ms=50, vote=True, threshold=0.08)` y `FP_NOVOTE = dict(n_gram=8, win_ms=35, vote=False, threshold=0.10)`.
  - `class RefIndex`:
    - `build(refs: Iterable[tuple[int, np.ndarray, np.ndarray]], max_df=20) -> RefIndex`;
    - `.query(hashes, t, vote=True, bin_s=1.0, min_score=0.02) -> list[tuple[int, float]]`, ordenado de mayor a menor score. Con `vote=False`, score = |hashes compartidos| / mín(n_consulta, n_ref);
    - `.save(path)` y `RefIndex.load(path)`, en npz: arrays ordenados por hash y búsqueda con `np.searchsorted`; nada de dicts de Python.
  - `build_ref_index.py` escribe `data/fingerprint/ref_main.npz`, `ref_novote.npz` y `ref_meta.parquet` (ref_id → fuente, piece_id, transcripción), con PiJAMA (Hawthorne + Kong) y JTD.

- [ ] **Step 1: Escribir los tests** (con piezas sintéticas de ~600 notas):

```python
def test_self_match_high(): # score >= 0.9 (both configs)
def test_time_offset_invariant(): # +37.3 s shift -> same score ±0.02
def test_jitter_robust(): # onset jitter U(-15,15) ms, other durations/velocities -> main score >= 0.5
def test_unrelated_low(): # 20 random pieces as refs, unrelated query -> max score < 0.08 (main) and < 0.10 (novote)
def test_max_df_filter(): # a hash present in 25 refs is not in the index
def test_novote_survives_speed_change(): # time-stretch x1.06 -> novote score >= 0.10 (the voted score may drop: documented)
def test_transposed_not_detected(): # +2 semitones -> < threshold in both (documented limitation, §11)
```

- [ ] **Step 2:** FAIL → implementar → PASS (7).
- [ ] **Step 3:** `calibrate_fingerprint.py data/raw/pijama/midi_hawthorne.zip data/raw/pijama/midi_kong.zip data/raw/pijama/pijama.csv`:
  - imprime la tabla de recall y falsos positivos por umbral de las dos configuraciones, en el formato de `notes/research/artefactos/c3.txt` y `c1.txt`;
  - escribe `results/fingerprint_calibration.txt`;
  - sale con 1 si, en la principal, recall(0,08) < 0,97 o FP(0,08) > 0,015, o si, en la sin voto, recall(0,10) < 0,90 o FP(0,10) > 0,02;
  - marcar el test de integración `@pytest.mark.data`.
- [ ] **Step 4: Commit** `feat: transcription-robust recording fingerprint (voted and no-vote)`.

### Task 5: Particiones de PiJAMA

**Files:**
- Create: `src/jazzloop/splits.py`, `scripts/make_splits.py`
- Test: `tests/test_splits.py`
- Reference: `notes/research/scripts_datos/pijama_split.py`. **El split canónico es** `notes/research/artefactos/pijama_album_disjoint_split.csv`.

**Interfaces:**
- Consumes: `RefIndex` y `grams` (Task 4).
- Produces:
  - `normalize_title(s) -> str`: NFKD → ascii; minúsculas; quitar lo que está entre paréntesis o corchetes; quitar todo lo no alfanumérico; colapsar espacios; quitar un "the " inicial. Esta normalización es la definitiva: el número de temas de test con título en train (70–76 según la normalización, PLAN §4.3) sale de acá y se reporta.
  - `duplicate_edges(meta: pd.DataFrame, fp_pairs: list[tuple[int, int, float]]) -> list[tuple[int, int]]`: une por `youtube_url`, `acoust_id` o `mb_recording_id` compartidos, o por fingerprint ≥ 0,08.
  - `album_groups(meta, edges) -> pd.Series`: union-find sobre las claves `artist|album`.
  - `album_disjoint_split(meta, groups, frac=0.10, max_group_hours=2.0) -> pd.Series[str]`: es el puerto exacto del script de referencia.
  - `make_splits.py` escribe:
    - `data/splits/pijama_split.csv` (= el canónico), con las columnas `piece_id, artist, album_key, title_norm, split, has_title_in_train`;
    - `data/splits/MANIFEST.json` (sha256 de cada lista de ids);
    - `results/split_check.md`: si el recálculo difiere del canónico, se usa el canónico y se anotan las diferencias; también el conteo de títulos compartidos.

- [ ] **Step 1: Tests:**

```python
def test_union_find_groups(): # albums linked through a shared URL -> same group
def test_split_invariants(): # synthetic 30 albums / 10 pianists: no group spans splits; each pianist keeps >=1 album in train; deterministic
def test_normalize_title(): # "Body And Soul (Live)" == "body and soul" ; "The Man I Love" -> "man i love"
def test_has_title_in_train(): # test piece whose normalized title appears in train -> True; otherwise False
@pytest.mark.data
def test_canonical_reproduced(): # recomputed == CSV column album_disjoint_split (if it fails: inspect, not "fix" the CSV)
```

- [ ] **Step 2:** FAIL → implementar → PASS.
- [ ] **Step 3: Commit** `feat: album-disjoint PiJAMA split with duplicate grouping`.

### Task 6: Descargas, corpus de jazz y guardia de test

**Files:**
- Create: `scripts/download.py`, `src/jazzloop/guard.py`, `src/jazzloop/corpus.py`, `scripts/build_jazz_corpus.py`, `scripts/validate_tokenizer.py`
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
  - `guard.TEST_SPLITS = frozenset({"test", "test_title_disjoint", "aria_test", "jtd_eval"})` y `guard.check_test_access(split: str, results_dir="results") -> None`: con un split de `TEST_SPLITS`, si `results/prereg.md` no existe o su sha256 no coincide con `results/prereg.sha256`, lanza `PermissionError(f"{split} bloqueado hasta el preregistro (results/prereg.md)")`.
  - `NoteStore`:
    - `.write(dir, pieces: pd.DataFrame, notes: list[np.ndarray[NOTE_DTYPE]])` escribe `pieces.parquet`, `notes.npy` y `note_offsets.npy`;
    - `NoteStore(dir).get(i)` y `.pieces`;
    - `.ids(split, model_free=False) -> np.ndarray[int]`: llama primero a `check_test_access(split)`. `ids("all", model_free=True)` devuelve todo, test incluido; sin `model_free=True` levanta `PermissionError`. Sólo lo usan los scripts sin modelo: construcción del corpus, estadísticas y validación del tokenizador y de HCDF; `"test_title_disjoint"` = test sin título en train; `"jtd_eval"` = JTD sin match con PiJAMA-train.
  - `TokenStore`:
    - `.write(dir, ids: list[np.ndarray[uint16]], pieces)` escribe `tokens.bin`, `offsets.npy` y `pieces.parquet`;
    - `TokenStore(dir)` ofrece `.get(i)` (slice del memmap), `.lengths`, `.pieces`, `.n_tokens` e `.ids(split)` con la misma guardia;
    - `TokenStore.append_writer(dir) -> Writer`, con `.add(ids, row)` y `.close()`, para el streaming de la Task 7.
  - `build_jazz_corpus.py`:
    - PiJAMA: lee Kong desde el zip en memoria y recorta a [`performance_start_sec`, `performance_end_sec`]. El corpus queda en `data/corpus/pijama/notes/` y `data/corpus/pijama/tokens/`, con `BOS + encode(snap(quantize(n))) + EOS`. `pieces.parquet` lleva `piece_id, artist, album_key, title_norm, split, has_title_in_train, seconds, n_notes` y `group = album_key`.
    - JTD: ver la estructura del zip en `scripts_datos/jtd_stats.py`. Agrega la columna `jtd_eval` (True si no hay match ≥ 0,08 con ningún tema de PiJAMA-train) y guarda los downbeats **estimados** (filas de `beats.csv` con `metre_auto` = 1, que no están anotados a mano) en `data/corpus/jtd/downbeats.parquet` (`piece_id, t_s`), más el tramo con beats de cada pieza, para validar HCDF (Task 14). En JTD, `group` = pianista (de los metadatos de JTD; si faltan, el prefijo del directorio).
    - Las piezas con < 2 notas se excluyen y van a `excluded.csv`.
  - `validate_tokenizer.py` (PLAN §5.5), sobre todas las piezas de PiJAMA y JTD (`.ids("all")`):
    - ida y vuelta exacta: `decode(encode(snap(q)))` == `snap(q)`;
    - error de onset contra las notas originales en ms: media ≤ 3,5 ms y p95 ≤ 5,5 ms;
    - escribe `results/tokenizer_validation.md` (con las estadísticas por fuente de §5.5) y sale con 1 si algo falla.

- [ ] **Step 1: Tests** (con un zip sintético de 4 MIDIs + CSV):

```python
def test_note_store_roundtrip(tmp_path): # write -> get(i) equal
def test_token_store_roundtrip_and_offsets(tmp_path): # lengths sum == n_tokens; get(i) equal; dtype uint16
def test_build_pijama_trims_and_wraps(tmp_path): # notes outside the window gone; every token seq starts BOS ends EOS; group == album_key
def test_empty_piece_excluded(tmp_path): # one MIDI with all notes outside the window -> in excluded.csv, not in the store   (Review Focus 2)
def test_store_ids_guard(tmp_path, monkeypatch): # (Review Focus 5)
    # no prereg -> ids("test"), ids("test_title_disjoint"), ids("aria_test"), ids("jtd_eval") raise PermissionError
    # ids("train"), ids("val") work; ids("all") raises unless model_free=True; prereg.md + matching sha256 -> ids("test") works; tampered prereg.md -> raises
def test_manifest_checksum(tmp_path): # download.verify(file, expected_md5) True/False on a local file (no network)
```

- [ ] **Step 2:** FAIL → implementar → PASS.
- [ ] **Step 3: Commit** `feat: download manifest, jazz note/token stores with data-layer test guard`.

### Task 7: Corpus de preentrenamiento (Aria en streaming), held-out e informes de datos

**Files:**
- Create: `src/jazzloop/aria.py`, `scripts/build_aria.py`, `scripts/report_data.py`
- Test: `tests/test_aria.py`

**Interfaces:**
- Consumes: Tasks 2–4 y 6 (`TokenStore.append_writer`, `RefIndex.load`, `FP_MAIN`, `FP_NOVOTE`).
- Produces:
  - `iter_tar_members(path: str) -> Iterator[tuple[str, bytes]]`: `tarfile.open(path, "r|gz")`; sólo archivos regulares, sin escribir a disco.
  - `parse_member_name(name) -> tuple[str, int] | None`, con el patrón `data/<2c>/<file_id>_<seg>.mid`.
  - `load_metadata(raw: bytes) -> dict[tuple[str, int], dict]`, con las claves `audio_score`, `genre`, `performer` y `composer`.
  - `is_heldout(file_id, frac=0.005) -> bool`: `int(sha1(file_id)[:8], 16) % round(1/frac) == 0` (todos los segmentos de un archivo caen juntos; el held-out del 0,5 % queda contenido en el del 1 %).
  - `process_member(item) -> dict`: es el worker. Hace `read_midi` → `clean` → `quantize` → `snap` → `encode` → consulta a los dos `RefIndex` (que se cargan una vez por proceso, en el `initializer`). Devuelve `ids`, `n_notes`, `seconds`, `leak_main`, `leak_novote`, `leak_ref`, o `{"error": repr(e)}`. En una muestra determinista de ~1.000 archivos (`sha1(file_id)` % 650 == 1) agrega `rt_ok` y `onset_err_ms` (los chequeos de `validate_tokenizer`).
  - `finalize_heldout(store_dir, workers=16, val_tokens=2_000_000, dup_threshold=0.5, min_test_tokens=5_000_000) -> dict` (PLAN §4.6):
    1. decodifica los tokens de los held-out a notas y arma un `RefIndex` (config principal) con ellos;
    2. consulta todos los archivos de train (decodificados de sus tokens, en paralelo);
    3. cada held-out guarda su score máximo contra train en `heldout_score`; los que tienen ≥ `dup_threshold` (la misma grabación) pasan a `split = "heldout_dup"`. Los de 0,08–0,5, que suelen ser otras interpretaciones de la misma obra, se quedan;
    4. el resto, ordenado por sha1(file_id), se parte en `aria_val` (los primeros, hasta ≥ `val_tokens`) y `aria_test` (los demás);
    5. reescribe las columnas `split` y `heldout_score` de `pieces.parquet` y devuelve los conteos, la fracción descartada por género y el histograma de `heldout_score`;
    6. si `aria_test` queda con < `min_test_tokens`, escribe `data/corpus/aria/HELDOUT_SMALL` y sale con 1: hay que repetir `build_aria.py` con `--heldout-frac 0.01`.
  - `build_aria.py --tar data/raw/aria/aria-midi-v1-pruned-ext.tar.gz --workers 16 [--heldout-frac 0.005]`:
    1. El proceso principal lee el stream y filtra `audio_score ≥ 0.9` antes de despachar.
    2. `Pool.imap(process_member, chunksize=64)` mantiene el orden.
    3. Se escribe `data/corpus/aria/` con `tokens.bin`, `offsets.npy` y `pieces.parquet`. Las columnas de `pieces.parquet` son `file_id, seg, genre, performer, composer, audio_score, n_notes, n_tokens, seconds, leak_main, leak_novote, leak_ref, split, in_pool, group` (con `group = file_id`).
    4. `split` = `"heldout"` si `is_heldout`; si no, `"train"`. `in_pool = (split == "train") & (leak_main < 0.08) & (leak_novote < 0.10)`.
    5. Los errores van a `skipped.csv`.
    6. Cada 10k archivos se chequea el disco y se aborta si quedan < 10 GB.
    7. Al terminar el stream, llama a `finalize_heldout`, escribe `results/tokenizer_validation_aria.json` y deja la marca `data/corpus/aria/DONE`.
  - `report_data.py` escribe `results/leakage.md` y `results/corpus_stats.md` (PLAN §10, Fase 1, paso 7), incluida la banda 0,04–0,08 de las dos configuraciones y la deduplicación del held-out: histograma de `heldout_score`, fracción descartada por género, tamaño del subconjunto con score < 0,08 y un aviso si más del 2 % del held-out cae en [0,3; 0,5). Si salta, el umbral se mantiene en 0,5 (PLAN §4.6).

- [ ] **Step 1: Tests** (con un `tar.gz` sintético: `metadata.json` primero + 8 MIDIs, de los cuales uno está corrupto, uno tiene score 0,5, uno es copia de una referencia, uno es una copia estirada ×1,06 de otra referencia, y dos son la misma grabación con file_ids distintos, una en held-out y otra en train):

```python
def test_stream_build(tmp_path): # 2 workers
    # corrupt -> skipped.csv, build completes   (Review Focus 1)
    # score 0.5 -> absent; copy -> leak_main >= 0.08 and in_pool False
    # stretched copy -> leak_novote >= 0.10 and in_pool False (union of both indexes)
    # tokens of each piece == BOS + tok.encode(...) + EOS computed directly
def test_finalize_heldout(tmp_path): # exact duplicate of a train file -> "heldout_dup"; another performance of a train piece (score ~0.2) stays,
    # with heldout_score recorded; aria_val reaches val_tokens; val ∩ test = ∅; tiny aria_test -> HELDOUT_SMALL and exit 1
def test_heldout_by_file_id(): # all segments of a file_id fall in the same split
def test_member_name_parsing(): # valid, nested, and non-matching names
```

- [ ] **Step 2:** FAIL → implementar → PASS.
- [ ] **Step 3: Commit** `feat: streaming Aria corpus builder with leakage scoring and deduplicated held-out`.

### Task 8: Datasets y muestreo de ventanas

**Files:**
- Create: `src/jazzloop/data.py`
- Test: `tests/test_data.py`

**Interfaces:**
- Consumes: `TokenStore` y `NoteStore` (Task 6), `Tok` (Task 3) y `notes.augment`/`quantize` (Task 2).
- Produces:
  - `class PretrainStream(store: TokenStore, mask: np.ndarray[bool], seq_len=2048, seed=1234)`:
    - las piezas en `mask` (= `in_pool`) se permutan con `default_rng(seed)` y se concatenan en un flujo virtual;
    - las ventanas son de `seq_len+1` con paso `seq_len`, y su orden se permuta con `default_rng(seed + 1)`;
    - `.n_windows`, y `.window(k) -> np.ndarray[int64]` de forma `(seq_len+1,)`, armada con `searchsorted` sobre la suma acumulada de largos.
  - `step_batches(stream, start_step: int, micro_bs=8, accum=8) -> Iterator[list[torch.LongTensor]]`: el paso s usa las ventanas [s·64, (s+1)·64). Así la reanudación es exacta.
  - `class JazzWindows(torch.utils.data.Dataset)(store: NoteStore, tok, split="train", seq_len=2048, augment=True, seed=0, p_start=0.05, p_end=0.05)`:
    - `__getitem__(j)` usa `default_rng([seed, j])` para todo: la pieza (∝ número de notas), el tipo de ventana, el inicio, la transposición U{−5..5} y α ~ LogU[0,9; 1,1];
    - tipos de ventana (PLAN §5.4): **inicio** con probabilidad `p_start` (k₀ = 0, empieza con BOS); **final** con probabilidad `p_end` (notas [máx(0, n−800), n) + EOS; se conserva la **cola** de seq_len+1 tokens); **interior** en el resto (k₀ ~ U{0..máx(0, n−560)}, notas [k₀, k₀+800), se conserva la cabeza);
    - devuelve `(ids int64 (seq_len+1,), loss_mask bool (seq_len,))`; PAD con máscara falsa;
    - `__len__` es enorme: el muestreo es por índice, así que no hay épocas reales. Una "época" son ⌈n_tokens(train)/(64·seq_len)⌉ pasos.
  - `jazz_step_batches(ds: JazzWindows, start_step: int, micro_bs=8, accum=8, workers=8) -> Iterator[list[tuple[LongTensor, BoolTensor]]]`: el paso s usa los índices globales [s·64, (s+1)·64), con un `DataLoader` sobre un sampler que arranca en `start_step·64`. El resultado no depende de la cantidad de workers.
  - `eval_windows(ids: np.ndarray, seq_len=2048, stride=1024) -> list[tuple[np.ndarray, int]]`: devuelve (ventana, índice desde el que se puntúa). La primera ventana puntúa todo y las siguientes los últimos `stride` objetivos.
  - `collate_eval(windows) -> tuple[LongTensor, LongTensor, BoolTensor]`: rellena con PAD hasta seq_len+1 para mantener la forma fija y que compile no recompile.
  - `fixed_subset(store: TokenStore, split: str, n_tokens: int, seed=0) -> np.ndarray[int]`: piezas en orden permutado con la semilla hasta juntar ≥ n_tokens (el subconjunto de train para la brecha train–val de SCR).

- [ ] **Step 1: Tests:**

```python
def test_pretrain_coverage(): # tiny store (50k tokens, seq_len 64): each position in [0, n_windows*64) is a target exactly once
def test_same_seed_same_batches_and_resume(): # step_batches(start_step=5) == batches 5.. from start_step=0
def test_different_seed_differs():
def test_jazz_window_deterministic_and_ranges(): # same j -> same sample; transposition within ±5; durations scale with alpha in [0.9,1.1]
def test_jazz_window_types(): # 20k samples: start windows 5% ±1 begin with BOS; end windows 5% ±1 have EOS as last non-PAD token
def test_jazz_bos_eos_pad(): # short piece -> BOS ... EOS PAD..., mask False on PAD   (Review Focus 2: never all-PAD)
def test_jazz_step_batches_resume(): # start_step=3 equals steps 3.. of start_step=0, with workers=0 and workers=2
def test_eval_windows_score_each_token_once(): # lengths {10, 2049, 5000}: scored targets == positions 1..L-1 exactly once
def test_fixed_subset(): # deterministic; total tokens >= n_tokens; only pieces of the split
```

- [ ] **Step 2:** FAIL → implementar → PASS.
- [ ] **Step 3: Commit** `feat: deterministic pretraining stream, jazz windows with start/end windows, eval windows`.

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
    - `adapter_init: Literal["identity_e","random"]="identity_e"` y `core_norm: Literal["pre","sandwich"]="pre"`. El plan B de PLAN §11 usa los dos juntos: adaptador aleatorio y sandwich sólo en los bloques del núcleo.
  - `Block(norm: Literal["pre","sandwich"]).forward(x, cos, sin, cache: KVCache | None = None) -> Tensor`:
    - pre-norm: x̂ = x + Attn(n₁x), x′ = x̂ + MLP(n₂x̂);
    - sandwich (sólo núcleo, plan B): x̂ = n₂(x + Attn(n₁x)), x′ = n₄(x̂ + MLP(n₃x̂));
    - QK-norm es una RMSNorm de 64 sobre q y k, compartida entre cabezas;
    - atención con SDPA causal.
  - `GPT.forward(ids) -> logits`.
  - `LoopedLM.forward(ids, r: int, readout: Literal["last","all"]="last") -> Tensor | list[Tensor]`:
    - e = n_e(prelude(x)); h₀ = e; h_i = n_h(core(A([e ‖ h_{i−1}])));
    - con r > bptt_max, las primeras r − bptt_max vueltas corren bajo `torch.no_grad()`;
    - `"all"` devuelve los logits de cada vuelta i = 1…r, leídos con Coda + n_f + Head;
    - `.monitors() -> dict` (de la última llamada): `state_norm[i]` (norma media de core(·) antes de n_h), `token_cos` (coseno medio de h_r entre 256 pares de tokens), `wh_we_ratio` (= ‖W[:, d:]‖_F / ‖W[:, :d]‖_F).
  - `build_model(cfg) -> nn.Module` y `compile_regional(model) -> None` (llama a `.compile()` sobre cada `Block`; el bucle de r queda en Python).
  - `class DepthSampler(mean=4.0, sigma=0.5, cap=12, seed=0)`, con `.sample() -> int`, `.state_dict()` y `.load_state_dict()`. Hace τ ~ N(ln(mean−1) − σ²/2, σ) y r = mín(cap, 1 + Poisson(e^τ)).
- Init:
  - todas las `Linear` y el embedding: N(0, √(2/(5d)));
  - `attn.out` y `mlp.down`: N(0, √(1/(5·d·init_depth)));
  - normas en 1;
  - con `adapter_init == "identity_e"`: `A.weight[:, :d] = I` y `A.weight[:, d:] = 0`; con `"random"`, N(0, √(2/(5·2d))) en toda la matriz;
  - entrada = emb(ids)·√d; salida = n_f(x) @ embᵀ.

- [ ] **Step 1: Tests:**

```python
def test_param_counts(): # non-embedding: G8 56.6M ±0.1, G20 141.6M ±0.1, L4 57.8M ±0.1 (adapter 1.18M); embedding 676*768
def test_causal_gpt_and_looped(): # perturb token t -> logits[:, :t] unchanged (looped r=3)
def test_identity_init_ignores_state(): # fresh LoopedLM: logits(r=1) ≈ logits(r=5) (atol 1e-5, fp32)
def test_random_adapter_uses_state(): # adapter_init="random": logits(r=1) differ from logits(r=5)
def test_readout_all_matches_forward_each_r(): # r=5: all[i-1] == forward(r=i) for every i in 1..5 (atol 1e-5, fp32)
def test_bptt_truncation(): # r=10, bptt_max=8: exactly 8 core passes recorded with grad enabled (forward hook counter)
def test_init_stds(): # std(W_q) ≈ sqrt(2/(5*768)) ±5%; std(out proj) ≈ sqrt(1/(5*768*20)) ±5%
def test_core_sandwich_variant(): # core_norm="sandwich": core blocks have 4 norms, prelude/coda 2; forward runs; GPT unaffected
def test_depth_sampler(): # 200k samples: mean 3.98±0.02, P(1) 0.103±0.005, max 12, same seed -> same sequence
@pytest.mark.gpu
def test_compile_matches_eager(): # bf16 autocast, compile_regional: logits allclose(atol=2e-2) vs eager, G20 and L4
```

- [ ] **Step 2:** FAIL → implementar → PASS.
- [ ] **Step 3: Commit** `feat: GPT and looped LM (pre-norm, identity-e adapter, end-of-iteration norm, truncated BPTT), depth sampler`.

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

### Task 11: Evaluación de NLL y pisos triviales

**Files:**
- Create: `src/jazzloop/evaluate.py`, `src/jazzloop/ngram.py`, `scripts/evaluate.py`
- Test: `tests/test_evaluate.py`

**Interfaces:**
- Consumes: `eval_windows`, `collate_eval` y `fixed_subset` (Task 8), `Tok.type_of` (Task 3), los stores con su guardia (Task 6) y los modelos (Task 9).
- Produces:
  - `evaluate_pieces(model, store: TokenStore, piece_ids, tok, r=None, stride=1024, micro_bs=8, per_token=False) -> pd.DataFrame | tuple[pd.DataFrame, pd.DataFrame]`:
    - una fila por pieza, con `piece_id, group, bits_total, bits_time, bits_pitch, bits_vel, bits_dur, bits_special, n_tokens, n_notes, seconds`, donde n_notes = número de objetivos Pitch puntuados;
    - con `per_token=True`, además un frame por token puntuado con `piece_id, abs_index, target, bits`. `abs_index` es la posición del objetivo dentro de la secuencia de la pieza: con él se alinean G20 y Lr en la Task 15.
  - `summarize(df) -> dict`: micro-promedios `bpn, bpn_time, bpn_pitch, bpn_vel, bpn_dur, nats_per_token, bits_per_second`.
  - `ngram.UnigramByType.fit(ids_iter)` y `ngram.KneserNey4.fit(ids_iter)`: KN interpolado, D = 0,75, órdenes 1–4, con conteos sobre n-gramas codificados en `int64` y `np.unique`. `.bits(ids) -> np.ndarray`.
  - `scripts/evaluate.py --run runs/X [--ckpt best|final] --split val|train_subset|test|test_title_disjoint|jtd_eval|aria_val|aria_test --r 1,2,4 [--per-token] [--ngram]`:
    - obtiene los ids con `store.ids(split)` (la guardia de la Task 6) **antes** de cargar el modelo o crear directorios; si levanta `PermissionError`, sale con 1 sin escribir nada;
    - cada split sale de su store: `val`, `train_subset`, `test` y `test_title_disjoint` de PiJAMA; `jtd_eval` de JTD; `aria_val` y `aria_test` de Aria. `train_subset` = `fixed_subset(store, "train", 2_000_000)`;
    - escribe `runs/X/eval/<split>_r<r>.parquet` + `.json` (y `_tokens.parquet` con `--per-token`);
    - `--ngram` evalúa los pisos.

- [ ] **Step 1: Tests:**

```python
def test_uniform_model_bpn(): # mock model with constant logits -> bpn == log2(676) * n_tokens / n_notes
def test_type_decomposition_sums(): # bits_time+pitch+vel+dur+special == bits_total
def test_stride_scoring_integration(): # each token scored exactly once through evaluate_pieces
def test_per_token_alignment(): # per-token bits sum per piece == bits_total; abs_index unique per piece and covers 1..L-1
def test_evaluate_script_guard(tmp_path, monkeypatch): # --split test without prereg -> exit 1, runs/X/eval does not exist   (Review Focus 5)
def test_kn_normalizes(): # 5 random contexts: sum_v p(v|ctx) == 1 ± 1e-6; KN < unigram bits on a repetitive toy corpus
```

- [ ] **Step 2:** FAIL → implementar → PASS.
- [ ] **Step 3: Commit** `feat: piecewise and per-token NLL evaluation, n-gram floors`.

### Task 12: Configuración y loop de entrenamiento

**Files:**
- Create: `src/jazzloop/config.py`, `src/jazzloop/train_loop.py`, `scripts/train.py`, `configs/base.yaml`
- Test: `tests/test_train_loop.py`

**Interfaces:**
- Consumes: Tasks 8–10, `evaluate_pieces` (Task 11) y `env_info()` (Task 1).
- Produces:
  - `@dataclass RunConfig`:
    - identidad: `name`, `regime: Literal["smoke","sweep","pre","ft","scr"]`, `model: ModelConfig`;
    - optimización: `lr`, `warmup_steps`, `decay_frac=0.2`, `weight_decay=0.1`, `clip=1.0`, `betas=(0.9, 0.95)`;
    - duración: `total_tokens: int | None` (smoke, sweep, pre) o `branch_epochs: list[float] | None` (ft, scr) con `branch_frac=0.2`;
    - batch: `micro_bs=8`, `accum=8`, `seq_len=2048`;
    - semillas y datos: `data_seed=1234`, `model_seed=0`, `seed=0`, `train_set: Literal["aria","pijama"]` (`aria` → `PretrainStream` sobre `in_pool`; `pijama` → `JazzWindows`), `val_sets`, `piece_ids: list[int] | None` (para el overfit);
    - inicialización: `init_from: str | None`;
    - evaluación: `eval_every_steps=500` y `slow_eval_every=4` (sweep y pre), `train_subset_tokens: int | None` (2M en scr);
    - otros: `ckpt_every=1000`, `compile=True`, `keep_decay_start: bool` (True sólo en pre), `final_dtype: Literal["fp32","bf16"]` ("fp32" sólo en pre), `augment: bool` (True en ft y scr; sólo aplica a `pijama`), `on_diverge: Literal["halve_lr","drop"]` (lo fija `make_configs`).
  - `load_config(path) -> RunConfig`: mezcla con `configs/base.yaml` y valida. Por ejemplo, `ft` exige `init_from` y `branch_epochs`. Con `init_from`, el `ModelConfig` del config tiene que coincidir con el guardado en el checkpoint; si no, falla antes de entrenar.
  - `wsd_lr(step, total_steps, warmup, peak, decay_frac) -> float` y `branch_lr(step, b_step, branch_len, warmup, peak) -> float` (constante tras el warmup; dentro de una rama, lineal de peak a 0 entre b_step y b_step + branch_len).
  - `param_groups(model, wd) -> list[dict]`: con decay los parámetros con ndim ≥ 2, salvo el embedding.
  - `train(cfg, run_dir: Path) -> dict`. Escribe en `run_dir`:
    - `config.yaml` (resuelto + `env_info`);
    - `log.csv` (step, tokens, lr, loss, loss_ema, grad_norm, tok_s, r, mem_gb, phase);
    - `val.csv`, `monitors.csv` y, en ft y scr, `branches.csv` (b_epoch, b_step, branch_len, val_bpn, train_bpn, tokens_seen);
    - `gpu.csv`: un hilo con `nvidia-smi --query-gpu=power.draw,clocks.sm,temperature.gpu,utilization.gpu --format=csv` cada 30 s;
    - checkpoints: `ckpt/last.pt` (completo, rotativo, cada `ckpt_every` pasos y al final de cada rama), `ckpt/decay_start.pt` (completo; sólo si `keep_decay_start`), `ckpt/branch_base.pt` (completo; ft y scr, se sobrescribe en cada punto de rama), `final.pt` (smoke, sweep, pre) o `best.pt` (ft, scr) con sólo los pesos, en `final_dtype`. Todos guardan además el `ModelConfig`;
    - una marca: `DONE`, o `DIVERGED`/`SPIKE` con el paso y el motivo (código 3), o `DISKFULL` (código 4).
  - **Validación en sweep y pre:** cada `eval_every_steps`, bpn en Aria-val (Lr a r = 4); cada `slow_eval_every` evaluaciones, además L4 y Lr a r = 1 y 8 y PiJAMA-val zero-shot. Siempre con ventanas sin solapamiento (stride = seq_len). **Aviso de recurrencia** (pre, PLAN §7.6): si en L4 o Lr bpn(r=1) − bpn(r=4) < 1 % de bpn(r=4) en dos evaluaciones lentas seguidas después del 25 % de los tokens, escribe `ALERT_NORECUR` una vez y sigue.
  - **Protocolo de ramas** (ft y scr, PLAN §7.4): `steps_per_epoch = ⌈n_tokens(train)/(64·2048)⌉`; b_step = round(b·steps_per_epoch) y branch_len = round(0,2·b_step). En b_step: guardar `branch_base.pt`, correr la rama (mismos lotes b_step, b_step+1, … que vería el tramo constante), evaluar PiJAMA-val con paso 1024 (y `train_subset` en scr), guardar `best.pt` si mejora, restaurar `branch_base.pt` y seguir. Se corta en cuanto una rama da peor que la mejor anterior por más de `branch_tol` (campo de `RunConfig`, 0,002), o tras la última rama.
  - **Reanudación:** si existe `ckpt/last.pt` se restauran el modelo, el optimizador, el paso, la fase (constante o rama b y su paso interno), el mejor bpn de rama, el estado de la EMA de la pérdida, el `DepthSampler` y los RNG de torch y numpy. Los datos se reanudan desde el paso (Task 8).
  - **Lr:** un r por micro-batch, sacado del `DepthSampler(seed=data_seed + 7 + 1000·seed)`, así cada semilla de FT/SCR tiene su propia secuencia de r. Cada 100 pasos se registran `monitors()` y `r`.
  - **Divergencia** (fuera del warmup): NaN o Inf → `DIVERGED`. `loss > 2·loss_ema` (EMA con vida media de 100 pasos) abre un pico con `ema_pre`; si en 500 pasos la EMA no vuelve a ≤ 1,1·`ema_pre` → `SPIKE`. Las dos salen con código 3.
  - **Retención y disco:** antes de escribir cualquier checkpoint, si quedan < 10 GB libres, se escribe `DISKFULL` y se sale con código 4 sin tocar el `last.pt` existente. Al marcar `DONE` se borran `last.pt` y `branch_base.pt`.

- [ ] **Step 1: Tests:**

```python
def test_wsd_lr(): # 0 at step 0, peak at warmup, peak on the plateau, linear in the last 20 %, 0 at the end
def test_branch_lr(): # warmup then constant; inside a branch linear to 0 at b_step + branch_len
def test_param_groups(): # norms and embedding without decay; Linear weights with decay
def test_overfit_tiny(): # GPT d=64, 2 layers, a single repeated sequence: loss < 0.1 in 300 steps
def test_branch_stop_rule(tmp_path): # tiny scr run with mocked val bpn per branch [3.0, 2.9, 2.95, 2.8]
    # -> stops after the 3rd branch (2.95 > 2.9·1.002; epoch-16 branch never runs); best.pt == end of the epoch-4 branch; 3 rows
    # [3.0, 2.9, 2.904, 2.8] -> 2.904 is within 0.2 %: the epoch-16 branch runs and becomes best.pt; 4 rows
def test_norecur_alert(tmp_path): # tiny pre with mocked slow evals: r=1 within 0.5 % of r=4 twice after 25 % -> ALERT_NORECUR once, run continues
@pytest.mark.gpu
def test_resume_equivalence(tmp_path): # tiny looped pln, ft with branches: straight run vs kill at a constant-phase step and
    # vs kill in the middle of a branch, then resume -> losses allclose(rtol=1e-4), same r sequence, same branches.csv   (Review Focus 4)
def test_nan_marks_diverged(tmp_path): # inject NaN after warmup -> DIVERGED exists, exit code 3
def test_spike_rule(): # synthetic loss trace: spike that recovers in 300 steps -> no mark; spike that does not recover in 500 -> SPIKE
def test_retention(tmp_path): # tiny pre: after DONE no last.pt, decay_start.pt present, final.pt fp32 weights only;
    # tiny ft: no last.pt or branch_base.pt, best.pt bf16 weights only
def test_disk_guard(tmp_path, monkeypatch): # shutil.disk_usage reports 9 GB free -> DISKFULL, exit 4, previous last.pt untouched
def test_init_from_arch_mismatch(tmp_path): # ft config with core_norm="pre" and init_from a checkpoint saved with "sandwich" -> load_config raises
```

- [ ] **Step 2:** FAIL → implementar → PASS.
- [ ] **Step 3: Commit** `feat: training loop with WSD and branch protocol, exact resume, monitors, divergence and disk guards`.

### Task 13: Generación con caché KV y salida adaptativa

**Files:**
- Create: `src/jazzloop/generate.py`, `scripts/generate.py`, `scripts/make_prompts.py`
- Modify: `src/jazzloop/model.py` (agregar `KVCache`, `alloc_caches` y los métodos `step`)
- Test: `tests/test_generate.py`

**Interfaces:**
- Consumes: Task 9 (modelos), Task 3 (`Tok.decode`) y Task 6 (stores con guardia).
- Produces:
  - `KVCache(B, H, T_max, head_dim, dtype, device)`: K y V preasignados, con `.length` y `.write(pos, k, v)`.
  - `alloc_caches(model, B, T_max, r: int | None = None, adaptive=False, r_max=16) -> Caches`:
    - GPT: una caché por capa;
    - looped con r fijo: prelude, coda y **r** × núcleo;
    - looped adaptativo: exige B = 1 y reserva r_max × núcleo;
    - `Caches.nbytes()` informa la memoria reservada.
  - `GPT.step(ids_t: LongTensor[B, 1], caches) -> logits[B, V]`.
  - `LoopedLM.step(ids_t, caches, r: int | None, exit_tau: float | None, r_max=16) -> tuple[logits, LongTensor exit_depth]`:
    - con `exit_tau`, el token sale en la primera i ≥ 2 con KL(p_i ‖ p_{i−1}) < τ, o en r_max;
    - para medir el KL, cada iteración pasa por la coda; esa lectura de prueba **escribe en la posición t** de las cachés de la coda (sobrescribe), nunca agrega una posición. La coda queda con las K/V de la iteración de salida;
    - **deepest-available:** al salir en e se copian sus K/V de la iteración e a las cachés de las iteraciones e+1…r_max.
  - `sample_top_p(logits, p, temperature, generator) -> LongTensor`.
  - `generate(model, prompts: LongTensor[B, P], n_new, temperature=1.0, top_p=0.95, r=None, exit_tau=None, seed=0, max_batch=32) -> tuple[LongTensor, dict]`: procesa los prompts en lotes de ≤ `max_batch` y reserva las cachés con `alloc_caches(r=r)`. Las estadísticas: profundidad de salida media, tokens/s y memoria de caché.
  - `make_prompts.py --split test|val --n 100 --len 512 --cont 1536 --seed 0` → `data/prompts/<split>_prompts.npz`, más un CSV con pieza y offset:
    - offset aleatorio en un borde de nota (Pitch o TimeShift precedido por Duration), nunca en la posición 0;
    - guarda también la continuación real de 1.536 tokens;
    - los ids de pieza salen de `store.ids(split)`, así que `--split test` exige el preregistro.
  - `scripts/generate.py --run runs/X --prompts data/prompts/<split>_prompts.npz --r 4 [--exit-tau T] --samples 2 --out results/gen/<sys>/`: escribe un `.mid` por muestra, `ids.npz` y `stats.json`. Corre sin compile.

- [ ] **Step 1: Tests** (en fp32 sobre modelos chicos):

```python
def test_cache_equals_full_gpt(): # logits step by step with cache == full forward at every position (atol 1e-4)
def test_cache_equals_full_looped_fixed_r(): # r=3, same
def test_adaptive_tau_zero_equals_rmax_multistep(): # exit_tau=0, 8 generated steps -> every step exits at r_max and logits == fixed r_max forward
def test_coda_probe_overwrites(): # after each adaptive step at position t, every coda cache has length t+1
def test_deepest_available_copy(): # token that exits at 2 -> caches 3..r_max hold its iteration-2 K/V
def test_cache_alloc_scales_with_r(): # core cache bytes for r=2 are half those for r=4 and do not depend on r_max; adaptive with B>1 raises
def test_max_batch_chunks(): # 70 prompts, max_batch=32 -> 3 chunks; output identical to chunk-by-chunk calls with the same seeds
def test_top_p(): # p=0.5 on [0.4, 0.3, 0.2, 0.1] only samples ids {0, 1}
def test_generated_decodes(tok): # random untrained-model output -> tok.decode returns (notes, violations) without raising
```

- [ ] **Step 2:** FAIL → implementar → PASS.
- [ ] **Step 3: Commit** `feat: KV-cached sampling with r-sized caches, adaptive exit, prompt builder`.

### Task 14: Métricas musicales y HCDF

**Files:**
- Create: `src/jazzloop/music_metrics.py`, `scripts/music_metrics.py`, `scripts/validate_hcdf.py`, `scripts/set_h5_mode.py`
- Test: `tests/test_music_metrics.py`

**Interfaces:**
- Consumes: `QNOTE_DTYPE` (Task 2), `Tok.decode` (Task 3), `NoteStore` y `downbeats.parquet` de JTD (Task 6), y la salida de `generate.py` (Task 13).
- Produces:
  - `chroma(q, frame_ms=50) -> np.ndarray[T, 12]`, ponderado por velocidad, contando cada nota mientras suena.
  - `hcdf(q, frame_ms=50, sigma_ms=200) -> np.ndarray[T]`:
    - croma suavizado con una gaussiana, normalizado L1, y llevado al centroide tonal 6-D de Harte et al. (2006): radios r1 = 1, r2 = 1 y r3 = 0,5 para quintas, terceras menores y terceras mayores;
    - HCDF(n) = ‖ζ(n+1) − ζ(n−1)‖.
  - `harmonic_change_peaks(h, pct=80) -> np.ndarray[int]`: máximos locales por encima del percentil `pct` de la pieza.
  - `hcdf_downbeat_ratio(q, downbeats_s, span_s, tol_ms=150, pct=80, pitch_classes=None) -> dict`: dentro del tramo con beats, devuelve la tasa de picos por cuadro a ±tol de un downbeat, la tasa fuera de esas ventanas y sus conteos. Con `pitch_classes`, usa esas clases de altura en vez de las reales (mismos onsets, duraciones y velocidades).
  - `hcdf_contrast(pieces: list[tuple[QNOTE, np.ndarray, tuple[float, float], str]], n_shuffles=20, n_boot=10_000, seed=0) -> dict` (PLAN §8.3): cada pieza trae notas, downbeats, tramo y pianista. Calcula `ratio_real`, el cociente agrupado con las alturas reales; `ratio_shuffled`, la media de `n_shuffles` realizaciones con clases de altura uniformes al azar; y `contrast` = la diferencia, con IC 95 % por bootstrap sobre pianistas. `passes = lo > 0`.
  - `onset_groups(q, tol_ticks=3) -> np.ndarray[int]`: id de grupo por nota. Un grupo empieza en una nota cuyo onset está a más de `tol_ticks` (30 ms) del primer onset del grupo vigente.
  - `estimate_chords(q, win_ms=1000) -> list[tuple[float, int, str]]`: plantillas maj, min, 7, m7, maj7, m7b5 y dim7 × 12 raíces, por coseno. `chord_tone_ratio(q, chords) -> float` y `chord_degree(pitch, root, quality) -> Literal["root","third","fifth","seventh","other_chord","non_chord"]`.
  - `clip_metrics(q, prompt_q=None) -> dict`: las métricas de PLAN §8.4, con estas claves exactas: `notes_per_s, polyphony, pitch_mean, pitch_std, pitch_range, pc_entropy_2s, pc_entropy_8s, log_ioi, log_dur, vel_mean, vel_std, top_intervals, repetition_4gram, hcdf_peaks_per_s, tonal_consistency`. Las distribuciones van como arrays.
  - `overlap_area(x, y) -> float` (KDE gaussiana con ancho de Scott sobre una grilla común) y `wasserstein_norm(x, y_real) -> float` (= `scipy.stats.wasserstein_distance` / std(y_real)).
  - `scripts/validate_hcdf.py` (Fase 1, sin modelos; JTD con `.ids("all", model_free=True)`) → `results/hcdf_validation.json` con `ratio_real`, `ratio_shuffled`, `contrast`, `lo`, `hi`, `n_pieces`, `n_pianists`, `passes` y, como dato, `ratio_ge_1_2` (el criterio de la v2, que el crítico midió en 1,028). Referencia de la ronda 2: 1,028 contra 0,952, contraste +0,076 [0,054; 0,100].
  - `scripts/set_h5_mode.py --mode confirmatory|exploratory` (fin de la Fase 1; es la decisión del usuario de PLAN §16): se niega a correr si `runs/` ya tiene alguna corrida que no sea de humo (`smoke_*`) o si falta `results/hcdf_validation.json`. Escribe `results/h5_mode.json` con el modo, la fecha y el sha256 de `hcdf_validation.json`, que se commitea enseguida.
  - `scripts/music_metrics.py --gen results/gen/<sys>/ --real data/prompts/test_prompts.npz` escribe `results/metrics/<sys>.parquet` y una tabla de OA y Wasserstein.
  - FMD es opcional y queda fuera de los tests: `pip install frechet-music-distance==1.0.0`, sólo si el usuario aprueba bajar CLaMP 2 (4,5 GB).

- [ ] **Step 1: Tests:**

```python
def test_hcdf_detects_change(): # C major 0–2 s, F# major 2–4 s -> argmax HCDF within ±150 ms of 2.0 s
def test_hcdf_constant_flat(): # same chord for 4 s -> max HCDF in the interior < 0.05
def test_hcdf_downbeat_ratio(): # chord changes exactly on synthetic downbeats -> ratio > 2; changes at random times -> ratio in [0.7, 1.3]
def test_hcdf_contrast(): # 30 synthetic pieces in 6 'pianists', regular onsets, chord changes on downbeats -> contrast > 0 with lo > 0;
    # the same pieces with random pitch classes as the 'real' ones -> the CI contains 0
def test_set_h5_mode_guards(tmp_path): # runs/sweep_x -> exit 1; only runs/smoke_* -> ok; no hcdf_validation.json -> exit 1; otherwise writes mode + sha256
def test_onset_groups_tolerance(): # onsets [0, 1, 2, 3, 10] ticks -> groups [0, 0, 0, 0, 1]; [0, 4] -> [0, 1]
def test_pc_entropy(): # a single pitch -> 0; 12 equiprobable pitch classes -> log2(12)
def test_repetition_rate(): # repeated motif > 0.8; random < 0.2
def test_overlap_area(): # OA(x, x) ≈ 1 (±0.01); disjoint < 0.05
def test_chord_estimate_and_degree(): # C E G B -> (0, "maj7"); E over C maj7 -> "third"; B -> "seventh"; F# -> "non_chord"
```

- [ ] **Step 2:** FAIL → implementar → PASS.
- [ ] **Step 3: Commit** `feat: grid-free music metrics, HCDF and its downbeat validation, onset groups, chord degrees`.

### Task 15: Análisis de profundidad de salida (H5)

**Files:**
- Create: `src/jazzloop/exit_analysis.py`, `scripts/exit_analysis.py`, `scripts/adaptive_decode.py`
- Test: `tests/test_exit_analysis.py`

**Interfaces:**
- Consumes: `LoopedLM.forward(readout="all")` (Task 9), `eval_windows` (Task 8), `hcdf`, `onset_groups`, `estimate_chords` y `chord_degree` (Task 14), el `_tokens.parquet` de G20-FT semilla 0 (Task 11, `--per-token`), `LoopedLM.step` (Task 13) y los stores con guardia (Task 6).
- Produces:
  - `iterate_stats(model, store, piece_ids, r_max=16) -> dict[str, np.ndarray]`: por objetivo puntuado, `kl` [N, r_max−1] (KL(p_i ‖ p_{i−1}) en nats, i = 2…16), `kl_final` [N, r_max] (KL(p_16 ‖ p_i)), `nll` [N, r_max], `ent` [N, r_max], `target`, `pos`, `piece`, `abs_index`. Los KL se calculan al vuelo, sin guardar logits.
  - `exit_depth(kl, tau) -> np.ndarray[int]`: mín i ≥ 2 con kl < τ, o r_max si nunca se cumple. `convergence_depth(kl_final, tau) -> np.ndarray[int]` (c_t).
  - `calibrate_tau(kl_val, target_mean=4.0) -> float`: bisección en log τ.
  - `covariates(stats, store, notes_store, tok, g20_tokens: pd.DataFrame) -> pd.DataFrame`: una fila por token **predicho** (la posición t se atribuye a x_{t+1}), unida a G20 por (`piece_id`, `abs_index`). Columnas: `type, entropy, surprise, entropy_dec, surprise_dec, g20_bits, log_freq, pos, density_2s, polyphony, register, hcdf, post_silence, first_in_group, n_in_group, chord_done, chord_degree, piece, group`. Los grupos de onset usan `onset_groups(tol_ticks=3)`; `chord_done` = la próxima nota está a más de 30 ms.
  - `fit_h5(df, hcdf_col="hcdf") -> dict`: sobre los tokens Pitch, OLS de z(e) contra las covariables continuas estandarizadas + `first_in_group` + `n_in_group` + `C(entropy_dec)` + `C(surprise_dec)` + `C(piece)`, con errores agrupados por **álbum** (columna `group`; las FE por pieza se absorben restando medias). La inferencia sobre HCDF usa **wild cluster bootstrap-t** (Rademacher por álbum, 9.999 réplicas, con la nula impuesta): cada réplica recombina los scores por cluster, así que no hay que reajustar. Devuelve `coef_hcdf, p_wcb, ci_lo_cr1, ci_hi_cr1` (CR1 con t(G − 1), como referencia), `n, n_clusters` y los demás coeficientes.
  - `placebo_h5(df, notes_store, n=99, min_shift_s=5.0, seed=0) -> dict`: recalcula la columna HCDF con un desplazamiento circular por pieza, uniforme en [5 s, L − 5 s], y reajusta. Devuelve los coeficientes y `p_perm = (1 + #(coef_placebo ≥ coef_real)) / (n + 1)`.
  - `h5_decision(fit, placebo, hcdf_valid: bool, recurrence_ok: bool, mode: Literal["confirmatory","exploratory"], min_coef=0.05) -> dict`: `passes` y la lista de condiciones que fallan (PLAN §8.3: validación de HCDF por contraste; coeficiente ≥ 0,05 con `p_wcb` < 0,05; `p_perm` ≤ 0,05). Con `recurrence_ok = False` (Lr ignora la recurrencia según `stats.interpretation_flags`, PLAN §7.6), el resultado es "no interpretable". `mode` sale de `results/h5_mode.json` y sólo cambia la etiqueta.
  - `matched_gap(df) -> dict`: diferencia media de e (en vueltas) entre tokens Pitch en picos de HCDF y fuera de ellos, emparejados por `entropy_dec` × `first_in_group`.
  - `secondary_h5(df) -> dict`: post-silencio, tokens de tiempo, `chord_done`, nota del acorde o no, notas guía (`third`/`seventh` contra el resto de las notas del acorde) y el contraste con c_t.
  - `scripts/exit_analysis.py --run runs/ft_Lr_s0 --split val --calibrate`: escribe `results/tau.json`. Con `--split test --seeds 0,1,2` (después del preregistro) escribe `results/h5.json` (fit, placebo, decisión, tamaño emparejado y secundarios; la decisión usa la semilla 0 y las demás van como robustez) y `results/exit_by_type.csv`. Además de τ*, reporta la profundidad media y por tipo con los τ de Huginn (5e-4 y 1e-3) y con c_t.
  - `scripts/adaptive_decode.py`: 20 ventanas de test (vía `store.ids("test")`), batch 1, token por token con `exit_tau = τ*`. Reporta la correlación de e_t entre lockstep y adaptativo, bpn contra profundidad media (adaptativo contra r fijo con la misma media) y el tiempo de reloj → `results/adaptive.json`.

- [ ] **Step 1: Tests:**

```python
def test_exit_depth_basic(): # rows with known KL -> expected depths; never below tau -> r_max
def test_attribution_shift(): # the depth computed at position t lands on the row of token t+1
def test_calibrate_tau(): # higher tau -> lower mean depth; reaches target ±0.05 on synthetic data
def test_fit_h5_recovers(): # synthetic data, 29 album clusters: coef 0.3 -> CR1 CI contains 0.3 and p_wcb < 0.05; no effect -> p_wcb > 0.05
def test_wcb_size(): # 50 null datasets with album-correlated noise, n_wcb=499 -> rejection rate at 0.05 <= 0.12 (fixed seeds)
def test_h5_threshold(): # coef 0.03 with p_wcb < 0.05 -> passes False, failing condition "coef < 0.05"
def test_placebo_pvalue(): # e = 0.3*hcdf + noise -> p_perm <= 0.05; e independent of hcdf -> p_perm > 0.05 (fixed seed)
def test_hcdf_invalid_blocks(): # hcdf_valid False -> passes False regardless of the fit; recurrence_ok False -> "no interpretable"
def test_entropy_deciles(): # entropy_dec in 0..9, ~10% each
```

- [ ] **Step 2:** FAIL → implementar → PASS.
- [ ] **Step 3: Commit** `feat: exit-depth analysis, tau calibration, H5 regression with placebo and decision, adaptive-decoding check`.

### Task 16: Estadística, preregistro y agregación

**Files:**
- Create: `src/jazzloop/stats.py`, `scripts/prereg.py`, `scripts/aggregate.py`
- Test: `tests/test_stats.py`

**Interfaces:**
- Consumes: los parquet por pieza de la Task 11 y los json de las Tasks 13–15.
- Produces:
  - `group_bootstrap(stat_fn, frames: dict[str, pd.DataFrame], groups: np.ndarray, n_boot=10_000, seed=0) -> dict`: remuestrea los grupos (álbumes) con todas sus piezas y devuelve `est, lo, hi, se`. Con `groups=None`, remuestrea piezas (el IC secundario).
  - `paired_delta(bits_a, bits_b, notes, groups, ...) -> dict`: Δbpn = Σbits_a/Σnotes − Σbits_b/Σnotes, con IC por grupos.
  - `rho_bootstrap(bits_g8, bits_g20, bits_l4, notes, groups, ...) -> dict`: devuelve `rho, lo, hi, gap_over_se` y `vs_text` ∈ {"mayor que en texto", "menor que en texto", "como en texto", "indefinido"} contra la banda `RHO_TEXT = (0.36, 0.53)`. Si bpn_G8 − bpn_G20 ≤ 2 SE, `rho = nan` y `vs_text = "indefinido"`.
  - `did_bootstrap(bits_l4_scr, bits_g20_scr, bits_l4_ft, bits_g20_ft, notes, groups, ...) -> dict`: Δ_SCR − Δ_FT con Δ = bpn(L4) − bpn(G20), sobre bits por pieza ya promediados entre semillas (H3). `did_signs(delta_scr_by_seed, delta_ft_by_seed) -> bool`: True si Δ_SCR,s − Δ_FT,s′ < 0 en las 9 combinaciones (s, s′).
  - `h4_check(bits_by_r: dict[int, np.ndarray], notes, groups, rstar: int, ...) -> dict`, con los bits por pieza ya promediados entre las 3 semillas: r_mín = el r de menor bpn en {1, 2, 3, 4, 5, 6, 8, 12} ∪ {r*} (≤ 12; 16 y 24 nunca entran). `passes` = (bpn(4) < bpn(1) con IC) y (la cota superior de [bpn(r) − bpn(r_mín)]/bpn(r_mín) < 0,005 para todo r ∈ [6, 12]); más la tabla por r. Si Lr ignora la recurrencia (`recurrence_ok = False`), devuelve "no interpretable".
  - `rstar(bpn_by_r: dict[int, float], tol=0.002, r_cap=12) -> int`: el menor r ≤ `r_cap` con bpn ≤ (1 + tol)·mín.
  - `seed_average(dfs: list[pd.DataFrame]) -> pd.DataFrame`: bits por pieza promediados entre semillas.
  - `decide(boot: dict, per_seed_deltas: list[float] | None) -> Literal["A<B", "A>B", "no distinguible"]`: se afirma A<B (o A>B) sólo si el IC excluye 0 **y**, si hay semillas, el signo es el mismo en todas.
  - `robust(decision_full: str, decision_subset: str, label: str) -> str`: si los signos no coinciden, devuelve "no robusta " + label (PLAN §8.2). Se usa con el test de título disjunto ("al solapamiento de composiciones") y, en PRE, con el subconjunto de Aria-test con `heldout_score` < 0,08 ("a duplicados u obras compartidas").
  - `pre_noise_flag(delta_g8_seeds: float, claimed_delta: float) -> bool`: True si |Δ entre G8 y G8-s1| > |Δ afirmado|/2.
  - `interpretation_flags(recurrence_check: dict, recurrence_pre: dict) -> dict[str, dict]`: por brazo looped, `recurrence_ok` y la salvedad de H1/H2 ("el looped no usó la recurrencia") cuando `recurrence_ignored` es True o `recurrence_pre.json` marca al brazo (PLAN §7.6). La usan `h4_check`, `h5_decision` y la agregación final.
  - `memorization_gap(bits, notes, has_title_in_train: pd.Series, groups, n_boot=10_000, seed=0) -> dict`: bpn(con título en train) − bpn(sin título en train) por brazo, con IC.
  - `prereg.py`:
    - junta `results/lr_choice.json`, `recurrence_check.json`, `recurrence_pre.json`, `h5_mode.json`, `ft_choice.json`, `scr_choice.json`, `tau.json`, `rstar.json` y `hcdf_validation.json`, más los sha256 de los configs elegidos;
    - copia las hipótesis, criterios y umbrales de PLAN §3, §8.2 y §8.3 (ρ_texto, umbral de tamaño, placebo, validación de HCDF, regla de r*);
    - escribe la lista de corridas que van a test (PRE: 5; FT: 4 brazos × 3 semillas + G8-s1; SCR: las elegidas y sus semillas) en `results/test_runs.txt`;
    - lee `results/h5_mode.json` y se niega a correr si no está commiteado, si su historia en git tiene más de un commit o si ese commit es posterior a la primera corrida que no sea de humo (el `config.yaml` más viejo fuera de `runs/smoke_*`): la etiqueta de H5 se fija en la Fase 1, sin modelos (PLAN §16, crítica N10). Escribe la etiqueta junto con la historia de la validación de HCDF (PLAN §8.3);
    - copia las reglas de recurrencia de PLAN §7.6 y §11 y los resultados de `recurrence_check.json` y `recurrence_pre.json`; si se usó el plan B, declara que L4 − G20 y ρ incluyen la diferencia de normalización del núcleo;
    - escribe `results/prereg.md` y `results/prereg.sha256`, con el commit de git;
    - **se niega a correr si `git status --porcelain --untracked-files=all -- results configs src scripts` no está vacío**: lo elegido y el código tienen que estar commiteados (`data/`, `runs/` y los logs de `queues/` quedan fuera).
  - `aggregate.py --phase pre|val|final`:
    - `pre` escribe `results/pre_summary.md`: bpn final en Aria-val y PiJAMA-val zero-shot por brazo, L4 y Lr a r = 1 y 8, monitores del looped y la compuerta G20 < G8. Además escribe `results/recurrence_pre.json`: el criterio de PLAN §7.6 por brazo looped, con bpn a r = 1 y 4 en Aria-val al final de PRE e `ignored`;
    - `val` escribe `results/rstar.json` desde `runs/ft_Lr_s0/eval/val_r*.json`;
    - escribe `results/tables/*.csv`, `results/figures/*.png` y `results/summary.md`. Contenido: bpn por brazo y régimen, con su descomposición (en PRE, Aria-test completo y el subconjunto con `heldout_score` < 0,08); IC por álbum y por pieza; ρ con IC y su lectura contra texto; H3 (diferencia en diferencias); H4; curvas de r; profundidad de salida por tipo; forest plot de H5; tabla de OA; chequeo del ruido de PRE; diagnóstico de memorización; contabilidad de §6.4.

- [ ] **Step 1: Tests:**

```python
def test_bootstrap_covers_true_delta(): # a = b + 0.1 bits/note -> lo < 0.1 < hi
def test_album_bootstrap_wider(): # synthetic data with a shared album effect -> group CI wider than piece CI
def test_rho_nan_when_gap_small():
def test_rho_vs_text(): # rho CI [0.60, 0.80] -> "mayor que en texto"; [0.40, 0.50] -> "como en texto"; [0.10, 0.30] -> "menor que en texto"
def test_did(): # L4 beats G20 by 0.2 in SCR and loses by 0.1 in FT -> did ≈ -0.3 with CI excluding 0
def test_did_signs_nine(): # one SCR seed whose Δ exceeds one FT seed's Δ -> did_signs False even if the 3 same-index pairs are negative
def test_h4_check(): # flat curve after r=4 -> passes; +1% at r=8 -> fails; a lower bpn at r=16 does not change r_min
def test_rstar(): # {1: 3.0, 4: 2.50, 6: 2.495, 8: 2.49, 12: 2.492} -> 6 with tol 0.002
def test_decide(): # CI excludes 0 but one seed flips the sign -> "no distinguible"
def test_robust(): # "A<B" on the full test and "A>B" on title-disjoint -> "no robusta al solapamiento de composiciones"; same for Aria-test vs its < 0.08 subset
def test_interpretation_flags(): # recurrence_pre marks Lr -> h4_check and h5_decision 'no interpretable'; recurrence_ignored -> H1/H2 caveat on L4 and Lr
def test_prereg_refuses_dirty_tree(tmp_path): # temp git repo: uncommitted file in results/ -> exit 1; only an untracked queues/x.log -> runs
def test_prereg_h5_mode_rules(tmp_path): # h5_mode.json missing, committed after the oldest non-smoke runs/*/config.yaml, or changed in a 2nd commit -> exit 1
```

- [ ] **Step 2:** FAIL → implementar → PASS.
- [ ] **Step 3: Commit** `feat: album bootstrap, rho vs text band, diff-in-diff, H4 check, r*, preregistration, aggregation`.

### Task 17: Orquestación: configs, cola, selección, limpieza y benchmark

**Files:**
- Create: `scripts/make_configs.py`, `scripts/run_queue.py`, `scripts/select_lr.py`, `scripts/select_ft.py`, `scripts/cleanup.py`, `scripts/bench.py`
- Test: `tests/test_orchestration.py`

**Interfaces:**
- Consumes: `RunConfig` y `train` (Task 12), `evaluate_pieces` (Task 11) y `env_info` (Task 1).
- Produces:
  - `make_configs.py --phase <fase>` escribe `configs/<nombre>.yaml` y `queues/<fase>.txt`, en el orden G8, L4, G20, Lr. Nombres de corrida (= config y `runs/<nombre>/`): `smoke_gpt512`, `smoke_Lr_overfit`, `sweep_<brazo>_lr<lr>`, `pre_<brazo>` y `pre_G8s1`, `ft_<brazo>_lr<f>_do<p>` (grilla), `ft_<brazo>_s1` y `_s2`, `ft_G8s1`, `scr_<brazo>_lr<f>_do<p>`, `scr_<brazo>_s1` y `_s2`. `on_diverge` es `halve_lr` en `pre`, `ft_seeds` y `scr_seeds`, y `drop` en el resto. En toda fase posterior al barrido (`pre`, `ft`, `ft_seeds`, `scr`, `scr_seeds`), L4 y Lr toman `core_norm` y `adapter_init` de `results/recurrence_check.json` (configuración original o plan B). Fases:
    - `smoke`: GPT con d = 512, 8 cabezas, d_ff = 1376 y 8 capas, en PiJAMA-train con aumentos, 150M tokens, LR 1e-3 y warmup 150; y Lr con overfit sobre una pieza (`piece_ids=[pieza fija]`, 300 pasos, LR 5e-4, sin aumentos ni dropout);
    - `sweep`: 16 configs con las grillas de PLAN §7.2, 200M tokens y warmup 150;
    - `sweep_ext`: los configs que pidió `select_lr` (`results/sweep_ext.json`);
    - `sweep_planb`: el único plan B (PLAN §11), la receta de Huginn en el núcleo: L4 y Lr con `core_norm="sandwich"` y `adapter_init="random"` (h₀ = e), grilla {2,5e-5; 5e-5; 1e-4; 2e-4};
    - `pre`: 5 configs (4 brazos + G8-s1 con `model_seed=1`), con D de `results/phase0_bench.json` y la LR de `results/lr_choice.json`;
    - `ft`: 16 configs (4 brazos × LR {0,1; 0,3}× la de PRE × dropout {0; 0,1}), semilla 0, `branch_epochs=[1, 2, 4]`, `init_from=runs/pre_<brazo>/final.pt`;
    - `ft_seeds`: 9 configs (el elegido de cada brazo según `results/ft_choice.json`, semillas 1 y 2, más el FT de G8-s1 con semilla 0);
    - `scr`: 10 configs (G20 y L4 × LR {1×, 0,5×} × dropout {0,1; 0,3}, más G8 y Lr con LR de PRE y dropout 0,1), semilla 0, `branch_epochs=[2, 4, 8, 16]`, `train_subset_tokens=2_000_000`;
    - `scr_seeds`: 4 configs (G20 y L4 elegidos según `results/scr_choice.json`, semillas 1 y 2).
  - `run_queue.py queues/<x>.txt` (pensado para correr en tmux bajo `systemd-inhibit`, sin monitoreo activo):
    - por cada línea: si `runs/<name>/` tiene `DONE`, `DIVERGED` o `SPIKE`, la saltea;
    - si no, corre `python scripts/check_env.py && python scripts/train.py <cfg>` en un subproceso;
    - código 3 (`DIVERGED`/`SPIKE`): con `on_diverge: halve_lr`, escribe `runs/<name>/ALERT`, genera `configs/<name>_lr2.yaml` con la mitad de la LR, lo agrega al final de la cola (una sola vez por corrida) y sigue; con `drop`, sólo lo anota en el log y sigue (`select_lr` y `select_ft` cuentan esa corrida como bpn = ∞, así que la regla de borde se detiene sola cuando el vecino diverge);
    - código 4 (`DISKFULL`): escribe `queues/<x>.ALERT_DISK` y detiene la cola;
    - otro código ≠ 0: reintenta una vez (reanuda); si vuelve a fallar, `ALERT` y sigue;
    - anota todo en `queues/<x>.log`.
  - `select_lr.py`:
    - lee el último bpn de Aria-val de `runs/sweep_*` (Lr a r = 4) y elige la LR de cada brazo;
    - **regla de borde iterada:** si el mejor valor de un brazo está en un borde y ese brazo tiene < 2 extensiones, escribe `results/sweep_ext.json` y sale con código 2;
    - **chequeo de recurrencia** (PLAN §7.6), a la LR elegida: en L4 o Lr, bpn(r=1) − bpn(r=4) < 1 % de bpn(r=4). ‖W_h‖/‖W_e‖ se registra pero no decide (con AdamW crece aunque el gradiente sea ruido). Si se dispara y el plan B no se usó, escribe `plan: "B"` en `results/recurrence_check.json` y sale con código 5. Si se dispara con el plan B ya usado, escribe `plan: "none"` y `recurrence_ignored: true`, vuelve a la configuración original y elige su LR (sale con 0): H1/H2 se reportan con esa salvedad y H4/H5 como "no interpretables";
    - si no, escribe `results/lr_choice.json` y `recurrence_check.json` (con `passes: true`) y sale con 0.
  - `select_ft.py --regime ft|scr`: elige el mejor config de cada brazo por el bpn de su mejor rama en PiJAMA-val (Lr a r = 4) → `results/ft_choice.json` o `results/scr_choice.json`, con los tokens hasta el checkpoint elegido. Además crea el enlace simbólico `runs/<régimen>_<brazo>_s0` → la corrida elegida de la grilla; los pasos siguientes usan ese nombre (por ejemplo `runs/ft_Lr_s0`).
  - `cleanup.py --phase 1|3|5 [--dry-run]`: lista lo que borra, lo borra e imprime el espacio liberado y `df -h`:
    - `1`: el tarball de Aria, sólo si existen `data/corpus/aria/DONE` y `results/corpus_stats.md`;
    - `3`: los `final.pt` de `runs/sweep_*`, sólo si existe `results/lr_choice.json`;
    - `5`: los `best.pt` de los configs de grilla no elegidos de cada régimen cuyo json de elección (`ft_choice.json`, `scr_choice.json`) ya existe. Es idempotente: se corre después de cada selección.
  - `bench.py --minutes 10`:
    - mide G8, G20, L4 y Lr con r ∈ {1, 4, 8, 12}, compilados, con datos aleatorios del vocabulario, con `expandable_segments` y una pasada de validación en el mismo proceso;
    - registra tok/s, memoria pico, potencia y clock;
    - aplica la regla de D (PLAN §7.3): el mayor D ∈ {1e9; 1,5e9; 2e9} con Σ horas de los 4 brazos, **validación incluida** (la fórmula de `notes/calc/budget_v2.py`), ≤ 50;
    - escribe `results/phase0_bench.json`;
    - si Lr con r = 12 no entra en memoria, reporta el plan B (micro 4 × acumulación 16, o checkpointing por iteración).

- [ ] **Step 1: Tests:**

```python
def test_make_configs_counts(): # sweep 16; pre 5 (G8-s1 with model_seed 1); ft 16 with init_from; ft_seeds 9; scr 10; scr_seeds 4; arm order G8, L4, G20, Lr;
    # on_diverge halve_lr only in pre/ft_seeds/scr_seeds; names follow the convention
def test_make_configs_planb_propagates(tmp_path): # recurrence_check with plan B -> every L4/Lr config in pre, ft, ft_seeds, scr, scr_seeds
    # has core_norm sandwich and adapter_init random; G8/G20 unchanged
def test_select_lr_edge_rule_iterated(tmp_path): # best at the edge -> exit 2 with the next value; after 2 extensions -> picks the edge, exit 0
def test_select_lr_recurrence_check(tmp_path): # synthetic L4 val with r=1 within 0.5 % of r=4 -> exit 5, plan "B" (whatever the W_h ratio);
    # plan B already used and r=1 ≈ r=4 again -> exit 0, plan "none", recurrence_ignored true, original config chosen
def test_model_scripts_never_bypass_guard(): # static: evaluate, generate, make_prompts, exit_analysis, adaptive_decode, music_metrics never contain 'model_free=True'
def test_run_queue_alert_and_restart(tmp_path): # halve_lr config exiting 3 -> ALERT + *_lr2 appended once; drop config exiting 3 -> no ALERT, nothing appended;
    # the next config still runs; DONE skipped
def test_run_queue_stops_on_disk(tmp_path): # dummy train exiting 4 -> ALERT_DISK and no further runs
def test_cleanup_guards(tmp_path): # phase 1 without DONE refuses; --dry-run lists files and deletes nothing
def test_d_rule(): # measured throughput -> expected D, validation cost included
```

- [ ] **Step 2:** FAIL → implementar → PASS.
- [ ] **Step 3: Commit** `feat: config generation, run queue with restart rule, LR/FT selection, cleanup, phase-0 benchmark`.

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
  - por tipo de par, la proporción de preferencia con IC por bootstrap sobre oyentes y corrección de Holm sobre los 6 tipos;
  - escribe `results/listening.md`, con la potencia declarada de PLAN §8.5.

- [ ] **Step 1: Tests:**

```python
def test_design_balanced(): # per listener: each of the 6 pair types 4 times; each prompt >= 2 times
def test_bt_recovers_order(): # synthetic preferences A>B>C>D -> same order of strengths
def test_pair_ci_by_listener(): # one listener answering 100% A and others 50% -> CI wider than a pooled binomial CI
```

- [ ] **Step 2:** FAIL → implementar → PASS.
- [ ] **Step 3: Commit** `feat: audio rendering and pairwise listening test`.

---

## Runbook (para correr una vez implementado)

Todo se corre desde `/home/lfrachelle/jazz-looped` con `.venv/bin/python`. Las colas largas van en tmux y bajo `systemd-inhibit`, para que la laptop no se suspenda:

```bash
tmux new -s jazz 'systemd-inhibit --what=sleep:idle:handle-lid-switch --why=jazz-looped .venv/bin/python scripts/run_queue.py queues/<fase>.txt'
```

Si `systemd-inhibit` pide autenticación, dejar la tapa abierta y desactivar la suspensión en la configuración de energía. Las colas no se monitorean: alcanza con una mirada diaria opcional a `ls runs/*/ALERT* queues/*.ALERT_DISK; tail -3 queues/*.log` (incluye `ALERT_NORECUR`: si aparece, el usuario decide si corta la corrida, PLAN §7.6). Las horas son las de PLAN §10. Entre fases: `df -h ~`.

| Fase | Comandos | Duración | Listo cuando |
|---|---|---|---|
| 0 Entorno | `bash scripts/setup_env.sh`; `pytest -q -m "not data"`; `python scripts/bench.py --minutes 10` | ½ día + 0,5 h de GPU | `results/phase0_bench.json` con D; Lr con r = 12 entra en memoria |
| 1 Datos | **(preguntar antes de cada descarga)** `download.py --source pijama` (`pijama.csv` sale del HEAD de la rama por defecto de PiJAMA y su commit queda en `data/raw/MANIFEST.json`; para fijarlo: `--pijama-commit <sha>`), `--source jtd`, `--source aria`; `build_tokenizer.py`; `calibrate_fingerprint.py data/raw/pijama/midi_hawthorne.zip data/raw/pijama/midi_kong.zip data/raw/pijama/pijama.csv`; `build_ref_index.py data/raw/pijama/midi_hawthorne.zip data/raw/pijama/midi_kong.zip data/raw/pijama/pijama.csv` (sólo PiJAMA: `build_jazz_corpus.py` lo usa para `jtd_eval`); `make_splits.py data/raw/pijama/midi_hawthorne.zip data/raw/pijama/midi_kong.zip data/raw/pijama/pijama.csv`; `build_jazz_corpus.py`; **otra vez** `build_ref_index.py data/raw/pijama/midi_hawthorne.zip data/raw/pijama/midi_kong.zip data/raw/pijama/pijama.csv --jtd-notes data/corpus/jtd/notes_long.parquet` (suma las referencias de JTD; sin ellas `build_aria.py` se niega a correr, salvo `--no-jtd` explícito); `validate_tokenizer.py`; `validate_hcdf.py`; antes de Aria, `free -g`: cada worker (spawn) carga los dos RefIndex, ~5–10 GB en total con 16 workers; si no alcanza la RAM libre, bajar `--workers`; `build_aria.py --workers 16` (incluye la deduplicación y la partición del held-out; si sale por `HELDOUT_SMALL`, repetir con `--heldout-frac 0.01`); `report_data.py`; `pytest -q -m data`; `cleanup.py --phase 1`. **Etiqueta de H5** (decisión del usuario, PLAN §16, con `results/hcdf_validation.json` a la vista): `set_h5_mode.py --mode confirmatory` (o `exploratory`) y `git add results/h5_mode.json results/hcdf_validation.json && git commit -m "h5 mode"` | 1–1,5 días; Aria ~20–40 min de CPU | Criterios de salida de PLAN §10, Fase 1; tarball borrado; `h5_mode.json` commiteado antes de cualquier corrida que no sea de humo |
| 2 Humo | `make_configs.py --phase smoke`; `run_queue.py queues/smoke.txt`; `evaluate.py --run runs/smoke_gpt512 --split val --ngram` (bpn contra los pisos unigrama y KN-4); `make_prompts.py --split val --n 5`; `generate.py --run runs/smoke_gpt512 --prompts data/prompts/val_prompts.npz --samples 1 --out results/gen/smoke_gpt512` → el usuario escucha 5 MIDIs | ~1 h de GPU | Las muestras suenan a piano; el overfit de Lr baja la pérdida a ~0 |
| 3 Barrido | `make_configs.py --phase sweep`; cola `queues/sweep.txt`; `select_lr.py`. Si sale con **2**: `make_configs.py --phase sweep_ext`, cola `queues/sweep_ext.txt` y otra vez `select_lr.py` (hasta 2 veces por brazo). Si sale con **5**: `make_configs.py --phase sweep_planb`, cola `queues/sweep_planb.txt` y otra vez `select_lr.py`. Después, `cleanup.py --phase 3` | ≈ 19 h (+ extensiones) | `results/lr_choice.json` y `recurrence_check.json` con `passes: true` |
| 4 PRE | `make_configs.py --phase pre`; cola `queues/pre.txt`; `aggregate.py --phase pre` | ≈ 47 + 5,5 h | G20 < G8 en Aria-val; monitores sanos; `results/recurrence_pre.json` escrito; ningún `ALERT` ni `ALERT_NORECUR` sin resolver |
| 5 FT/SCR | `make_configs.py --phase ft` → cola → `select_ft.py --regime ft` → `cleanup.py --phase 5` → `make_configs.py --phase ft_seeds` → cola → `make_configs.py --phase scr` → cola → `select_ft.py --regime scr` → `cleanup.py --phase 5` → `make_configs.py --phase scr_seeds` → cola | ≈ 17 + 21 h | `results/ft_choice.json` y `scr_choice.json`; las semillas terminaron |
| 6 Evaluación | **En val:** `evaluate.py --run runs/ft_Lr_s0 --ckpt best --split val --r 1,2,3,4,5,6,7,8,9,10,11,12`; `aggregate.py --phase val` (→ r*); `exit_analysis.py --run runs/ft_Lr_s0 --split val --calibrate` (→ τ*). **Preregistro:** `git add results configs && git commit -m "results: frozen choices before prereg"`; `prereg.py` (lee la etiqueta de H5 de `results/h5_mode.json`); `git add results/prereg.* && git commit -m "prereg"`. **Recién ahí, test** (una sola vez): `make_prompts.py --split test`; `evaluate.py --split test` y `--split jtd_eval` para cada corrida de `results/test_runs.txt` (G20-FT s0 con `--per-token`); `evaluate.py --split aria_test` para los 5 PRE; barrido de r en test (las 3 semillas de Lr-FT con `--r 1,2,3,4,5,6,8,12,16,24`, más r* si no está; H4 se decide sobre los bits promediados entre semillas; L4-FT s0 con `--r 2,3,4,5,6,8`); `exit_analysis.py --split test --seeds 0,1,2`; `generate.py --run runs/ft_<brazo>_s0 --prompts data/prompts/test_prompts.npz --out results/gen/<sistema>` para G8, G20, L4, Lr@1, Lr@4 y Lr@r* (FT, semilla 0; Lr con `--r 1`, `--r 4`, `--r <r*>`; si r* = 4, Lr@r* no se repite). Nombres de `<sistema>`: `G8`, `G20`, `L4`, `Lr_r1`, `Lr_r4`, `Lr_rstar` (nunca `real`: `music_metrics.py` usa el nombre del directorio como sistema y `real` es la continuación real); `music_metrics.py --gen results/gen/<sistema> --real data/prompts/test_prompts.npz` para cada uno; `adaptive_decode.py`; `aggregate.py --phase final`. FMD (opcional) sólo después de `cleanup.py --phase 5`, con ≥ 14,5 GB libres y la descarga de CLaMP 2 aprobada | ≈ 8 h | `results/summary.md` completo |
| 7 Informe | Informe en `results/` y escucha opcional (Task 18) | 1 día | — |

**Mientras corre la Fase 1** (CPU) se pueden implementar las Tasks 8–17. La Fase 1 cierra con `validate_hcdf.py` y `set_h5_mode.py`, así que la Task 14 tiene que estar lista antes de ese cierre, y ninguna corrida que no sea de humo puede empezar antes del commit de `h5_mode.json`. Con los datos listos, la Fase 0 y la 2 se pueden correr en cualquier orden.
