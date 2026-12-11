# Plan: Looped Transformer para generar piano jazz (simbólico)

Proyecto propio. Este documento es el **spec**: el diseño completo, con cada decisión justificada y las reglas para decidir sobre la marcha. Todavía no hay código. El plan de tareas para implementarlo está en [`docs/superpowers/plans/2026-12-10-jazz-looped.md`](docs/superpowers/plans/2026-12-10-jazz-looped.md); una sesión nueva de Claude Code en esta máquina arranca por ahí y vuelve acá para el *por qué*.

- Pedido original: [`docs/00_conversacion_origen.md`](docs/00_conversacion_origen.md).
- Investigación de apoyo, con fuentes: [`notes/research/`](notes/research/).
- Medición de la GPU: [`notes/bench_results_2026-12-10.jsonl`](notes/bench_results_2026-12-10.jsonl) (script `notes/bench_gpu_2026-12-10.py`).
- Revisión crítica (crítico ↔ planificador): [`notes/revision/`](notes/revision/); resumen en §16.

Versión: **v1** (antes de la crítica). Datos y tokenización integrados de `notes/research/01_datos.md` y `03_tokenizacion_eval_software.md`.

---

## 0. Resumen

Un modelo autoregresivo que genera **piano jazz como MIDI de interpretación** (notas con onset y duración en una grilla de 10 ms, con el pedal ya incorporado en las duraciones, y velocidad; no partitura) y un experimento controlado que responde si un **looped transformer** —prelude → núcleo con pesos compartidos aplicado *r* veces → coda, re-inyectando la entrada en cada vuelta— aporta algo frente a un GPT normal.

Cuatro brazos al mismo ancho (d = 768):
- **G8**: GPT de 8 capas, con los mismos parámetros que el looped.
- **G20**: GPT de 20 capas, con los mismos FLOPs.
- **L4**: looped 2 + 4×4 + 2, con r = 4 fijo.
- **Lr**: el mismo looped entrenado con profundidad aleatoria, para poder elegir r en inferencia.

Se preentrena con ~2 mil millones de tokens de Aria-MIDI (piano general transcrito), se hace fine-tuning y se evalúa en PiJAMA (piano jazz transcrito), con partición por álbum y control de fuga entre datasets. Además, se entrenan los mismos brazos **desde cero sólo con jazz** para probar la idea de que, con pocos datos, compartir pesos regulariza.

La métrica principal son los **bits por nota** en PiJAMA-test. Además: barrido de r en inferencia, **dónde "piensa más" el modelo** (¿en los cambios armónicos?) con controles de entropía, métricas de generación y una prueba de escucha. Presupuesto medido: **≈ 4–4,5 días de GPU** de esta laptop, más ~3 días de implementación.

**Expectativa honesta** (literatura en texto, §3): a igual FLOPs el looped **pierde** algo de NLL (0,03–0,12 nats/token en estudios de 50–1000M parámetros). El resultado interesante, si aparece, está en (a) la comparación a igual parámetros, (b) el régimen de pocos datos, (c) el cómputo por token y (d) la profundidad elástica.

---

## 1. Qué se mantiene y qué cambia respecto de la conversación origen

| La conversación decía | Este plan | Por qué |
|---|---|---|
| 5090 de escritorio: 32 GB, 209 TFLOPS bf16, ~80 efectivos | **5090 Laptop: 24 GB. Medido: 72 TFLOPS en matmul bf16 y 42–56 efectivos entrenando** | Medido el 10/12 (§2). Los tiempos son ~1,6–1,9× los de la charla. nvidia-powerd está activo y la GPU trabaja a 110–137 W. |
| REMI + BPE de MidiTok, con tokens de acorde | **MidiTok TSD con grilla de 10 ms: sin BPE, sin acordes ni compases, y con el pedal plegado en las duraciones en vez de tokens de pedal** (§5) | Los MIDIs de PiJAMA y Aria son **transcripciones de audio**: no hay compases ni pulso reales (el tempo es ficticio), así que Bar/Position de REMI serían ruido. No hay acordes anotados. BPE mezcla tipos de token y rompe el análisis por tipo (H5). TSD está medido sobre estos datos: 3,73 tokens/nota y 3 ms de error de onset. |
| PiJAMA tal como viene, con su split oficial | **PiJAMA-Kong recortado a la interpretación, con split por álbum y sin duplicados cruzados** (§4.3) | El split oficial no separa álbumes (155 de 157 álbumes de test están en train) y el efecto álbum es fuerte. El MIDI incluye aplausos. Hay duplicados internos. |
| Preentrenar con Aria y "sacar la parte de jazz" | **Aria pruned con audio ≥ 0,9, quitando todo archivo que sea una grabación de PiJAMA o JTD** (fingerprint, §4.5) | **Hay fuga real.** El 3,3 % de una muestra de Aria-jazz son grabaciones de PiJAMA, algunas del test oficial; con "Tatum" es 1 de cada 3. Los metadatos no alcanzan para encontrarlas. |
| Fine-tuning con PiJAMA **y Weimar** | **Sólo piano: PiJAMA** para entrenar; Jazz Trio Database como test fuera de distribución | Weimar son solos monofónicos de vientos (sólo 6 de piano): otro dominio y otra representación. Queda como extensión (§14). |
| % de notas del acorde en tiempos fuertes | **Métricas sin grilla** (§8): bits por nota por tipo, HCDF, perfiles de clase de altura, IOI, densidad, polifonía y repetición. Acordes estimados con plantillas, sólo como métrica exploratoria | Sin pulso ni acordes anotados, esa métrica no se puede calcular de forma confiable. |
| GPT de 100M como baseline + looped de 8 capas únicas (~57M), r=4 → 20 efectivas | **El mismo espíritu**: G8 (57M), G20 (142M) y L4 (58M, 20 efectivas) a d=768, más Lr | Es el trío iso-parámetros / iso-FLOPs que pide la literatura; Lr agrega la profundidad elástica. |
| r aleatorio uniforme 1–8 y backprop truncado a 8 | **r = 1 + Poisson-lognormal (media 4, tope 12, como Huginn), con BPTT completo hasta r = 8** | Truncar empeora a igual cómputo (*Truncate or Not?*, ~600 corridas) y perjudica la extrapolación (Parcae). Con r ≤ 8 el BPTT completo entra en memoria (§6.5). |
| RMSNorm a la salida de cada vuelta | **Sandwich RMSNorm** en todos los bloques + QK-norm. La entrada se normaliza antes de inyectarla; h₀ = e, y el adaptador se inicializa como identidad sobre e | Es lo que estabilizó Huginn y Parcae, y la receta de Schwethelm et al., que usan nuestra misma geometría (2 + 16/r×r + 2). Con h₀ = e los barridos de r son deterministas. |
| Halting adaptativo | **Salida post-hoc por KL entre iteraciones**, sin compuerta entrenada, validada con decodificación adaptativa real (§8.3) | Alcanza para la pregunta y no agrega un componente entrenable que confunda la comparación. La compuerta de Ouro no ahorra cómputo en su código publicado. |
| "1–2 semanas" | ≈ 4–4,5 días de GPU + ~3 días de implementación | §10. |

---

## 2. La máquina (relevada y medida el 10/12/2026)

| Recurso | Valor | Consecuencia |
|---|---|---|
| GPU | **RTX 5090 Laptop** (GB203), 24 GB (24.463 MiB), sm_120; driver 595.91, CUDA 13.2 | 24 GB alcanzan con micro-batch 8 × 2048 en todos los brazos (§6.5). |
| Potencia | Límite 110 W (default 95, máx. 175). **nvidia-powerd activo** (en noviembre no lo estaba). Bajo carga: mediana 109 W, picos de 137 W; SM a 1.717 MHz de mediana (rango 1.320–2.130); 47–56 °C | Rinde bastante más que en el proyecto I-JEPA (~95 W, ~1.100 MHz). Igual se registran potencia y clock en cada corrida. |
| Matmul bf16 | **72 TFLOPS** (8192³); 69 TFLOPS con las formas del MLP a d=768 | Techo práctico. |
| PyTorch | `~/.venvs/main`: torch 2.11.0+cu128 (sm_120 en la lista de arquitecturas), triton 3.6.0 | Sirve tal cual. |
| Compilador C | **No hay gcc ni python3-dev.** `torch.compile` funciona con el wrapper zig de gaussreg-dr (`CC=tools/cc`: ziglang 0.17.1 + headers de Python 3.12) | Medido: compile da +10–35 %. Se copia el wrapper al proyecto (§13). |
| CPU / RAM | Core Ultra 9 275HX (24 hilos), 62 GB | Construcción del corpus con 16–20 procesos. |
| Disco | **43 GB libres** de 197 GB. `~/dlviz/ijepa-sphere/data` ocupa 34 GB | Ajustado: presupuesto en §4.7. Liberar espacio de otros proyectos lo decide el usuario. |
| Audio | fluidsynth y ffmpeg **no** instalados | Para la prueba de escucha hace falta render (§13). |
| Otros | tmux instalado; sin conda ni uv | Todo corre en tmux; la laptop, enchufada y ventilada. |

**Throughput medido.** Condiciones: bf16 autocast, SDPA causal, AdamW fusionado, T = 2048, vocabulario de 512 y MLP GELU 4d (mismos parámetros que SwiGLU 8d/3); 8 pasos de warmup y 25 medidos.

| Configuración (micro-batch) | Params | tok/s eager | tok/s compile | TFLOPS efectivos (eager / compile) | Memoria pico |
|---|---|---|---|---|---|
| GPT d512 × 8 (16) | 25,7M | 206.523 | — | 41,9 | 5,2 GB |
| GPT d512 × 20 (16) | 63,5M | 82.887 | — | 41,8 | 12,4 GB |
| GPT d768 × 12 (16) | 85,7M | 75.697 | 84.169 | 47,3 / 52,6 | 11,7 GB |
| **GPT d768 × 20 (8)** | 142,4M | 45.670 | **50.162** | 47,5 / 52,2 | 10,5 GB |
| **Looped d768 2+4×4+2, BPTT completo (8)** | 58,6M | 38.572 | **52.115** | 41,2 / 55,7 | 11,8 / 8,8 GB |
| Looped d768 r=8, backprop sólo por las últimas 4 (8) | 58,6M | 31.497 | — | 41,5 | 11,8 GB |

**Supuesto de planificación:** 43 TFLOPS sostenidos, un 15 % menos que el compile medido, para cubrir temperatura y corridas largas. Se recalcula en la Fase 0 con 10 minutos de entrenamiento real.

---

## 3. Preguntas, hipótesis y lectura de resultados

**Definiciones**
- **Brazos:** G8, G20, L4 y Lr (§6).
- **Regímenes:**
  - **PRE**: preentrenamiento en Aria.
  - **FT**: fine-tuning en PiJAMA desde PRE.
  - **SCR**: entrenamiento desde cero sólo con PiJAMA.
- **Métrica principal:** **bpn**, bits por nota en PiJAMA-test (§8.1).
- **Ratio de recuperación:** ρ = (bpn_G8 − bpn_L4) / (bpn_G8 − bpn_G20). Mide qué fracción de la ganancia de pasar de 8 a 20 capas *distintas* recupera el looped repitiendo 4 capas.

| | Pregunta | Comparación | Hipótesis (preregistrada) | Si sale al revés |
|---|---|---|---|---|
| H0 | Control | G20 vs G8 (PRE, FT) | bpn(G20) < bpn(G8) | Bug, datos insuficientes o LR mal elegida: **no seguir** hasta entenderlo (sin este gap, ρ no está definido). |
| H1 | ¿Iterar sirve a igual parámetros? | L4 vs G8 | bpn(L4) < bpn(G8) en PRE y en FT | Si L4 ≈ G8, la recurrencia no agrega capacidad útil en música. Antes de concluir eso, revisar los monitores de §7.6 (¿el modelo ignora la recurrencia?). |
| H2 | ¿Cuánto cuesta compartir pesos a igual cómputo? | L4 vs G20 | 0 < ρ < 1: el looped recupera parte, no todo. Se reporta ρ con IC | ρ ≥ 1: compartir no cuesta nada en música (fuerte a favor). ρ ≈ 0: el looped no aprovecha la profundidad. |
| H3 | ¿Con pocos datos, compartir pesos regulariza? | L4 vs G20 en SCR | ρ_SCR > ρ_FT. Idealmente bpn(L4) ≤ bpn(G20) en SCR, con menor brecha train–val | Si no, la ventaja paramétrica no se traduce en generalización con ~20M tokens de jazz (también es un resultado). |
| H4 | ¿Profundidad elástica? | Lr con r ∈ {1,2,3,4,5,6,8,12,16,24} | bpn(r) baja de r=1 a r=4 y se estabiliza: en r ∈ [6, 24] no sube más de 0,5 % sobre el mínimo. L4 evaluado fuera de r=4 empeora | Si empeora para r > 8, no extrapola: reportar el r óptimo. |
| H5 | ¿Dónde "piensa más"? | Lr, profundidad de salida por token | Al predecir la altura de las notas que caen en **cambios armónicos** (HCDF alto), la profundidad de salida es mayor, controlando entropía, sorpresa, pérdida de G20, tipo, frecuencia, posición y densidad | Si la entropía lo explica todo, "pensar más" es incertidumbre genérica, no estructura musical. |
| H6 (secundaria) | ¿Se nota al generar? | G20, L4, Lr@4 y Lr@r* vs reales | A igual FLOPs, las diferencias en métricas de generación no superan el ruido entre semillas de FT de G20 | Exploratoria: si el looped genera peor (por ejemplo, más repeticiones), se reporta. |

**Lectura de magnitudes.** En texto, a 50–1000M parámetros, el looped queda 0,03–0,12 nats/token detrás del iso-FLOP:
- Schwethelm et al. (2604.21106).
- Kolokolov (2611.29704): ~0,10 nats en una RTX 5080, con 46–110M parámetros y 2B tokens.

En cambio, queda claramente adelante del iso-parámetros. Con ~3,7 tokens por nota, 0,1 nats/token ≈ 0,5 bits/nota; eso calibra qué diferencias son "grandes".

**Qué es nuevo.** No hay LMs looped modernos (prelude/núcleo/coda, profundidad aleatoria) aplicados a música. Lo más cercano es **LSTUT** (2020): un Universal Transformer de 4 pasos en MAESTRO, con NLL comparable al vanilla usando la mitad de los parámetros (p = 0,61), sin barrido de profundidad ni análisis por token. También existe una conversión looped del Anticipatory Music Transformer sin entrenar (DangerLabs). Detalle en `notes/research/02_looped_transformers.md`.

---

## 4. Datos

El detalle, las fuentes y los scripts de verificación están en `notes/research/01_datos.md` y `notes/research/scripts_datos/`. Los números marcados [data] los midió el agente sobre los archivos reales.

### 4.1 Fuentes y rol de cada una

| Fuente | Qué es | Tamaño | Licencia | Rol |
|---|---|---|---|---|
| **Aria-MIDI v1 *pruned*** (`loubb/aria-midi`, archivo `aria-midi-v1-pruned-ext.tar.gz`, 5,41 GB) | Piano solo de YouTube transcrito con aria-amt; metadatos de género y compositor extraídos con un LLM | 820.944 archivos, 60.473 h | CC BY-NC-SA 4.0 (no gated) | **PRE**. Es el subconjunto que recomiendan los autores y con el que se entrenó Aria. |
| **PiJAMA v1.0.0, transcripción Kong** (Zenodo 8354955, `midi_kong.zip`, 36 MB) + `pijama.csv` del repo GitHub `almostimplemented/PiJAMA` | Piano jazz solo de 120 pianistas, transcrito de audio | 2.777 interpretaciones, 219 h útiles, 7,13M notas | CC BY-NC 4.0 | **FT, SCR y test principal**. |
| **Jazz Trio Database v0.2** (GitHub `HuwCheston/Jazz-Trio-Database`, release v02, 24 MB) | Solos de piano en trío, separados de la mezcla y transcritos, con beats | 1.294 extractos, 34 pianistas, 44,4 h, 13,3 notas/s | MIT (anotaciones) | **Test secundario fuera de distribución**: sólo NLL, nunca se entrena con él. |

Descartadas como fuente principal:
- Weimar Jazz DB: solos monofónicos de vientos, sólo 6 de piano.
- Doug McKenzie: licencia poco clara.
- FiloBass: es bajo, no piano.
- JAZZVAR: fragmentos de 4 compases.
- Lakh jazz: MIDI secuenciado multi-instrumento.
- GiantMIDI y ATEPP: probablemente ya están dentro de Aria.
- MAESTRO: no es jazz.

### 4.2 PiJAMA: lo que hay que saber

- **Dos transcripciones del mismo audio:** Hawthorne (Onsets & Frames, sin CC64) y Kong (con CC64). **Se usa Kong en todo**, por dos razones medidas:
  - Las duraciones de Hawthorne caen en una grilla de cuadros de ~32 ms: el 64,9 % está a ≤ 1 ms de un múltiplo de 32 ms, contra 6 % en Kong. Su divergencia de duraciones contra Aria es de 0,44 bits; la de Kong, de 0,026–0,048.
  - Kong tiene tiempos continuos y CC64, como aria-amt.

  Hawthorne sólo se usa como referencia del fingerprint. Nunca se mezclan transcripciones del mismo tema entre particiones.
- **Aplausos y habla:** el MIDI cubre todo el audio, así que se **recorta a [`performance_start_sec`, `performance_end_sec`]** de `pijama.csv`. En 781 temas el MIDI sigue una mediana de 13,4 s después del final y 83.753 notas caen fuera de la ventana.
- **Tempo ficticio:** 120 BPM y 384 ticks/negra. Se trabaja en segundos.
- **Duplicados internos:** 2 URLs de YouTube, 2 AcoustID y 2 MBID repetidos, más 79 pares casi duplicados por fingerprint (reediciones y versiones casi iguales).
- **Sesgo:** Dick Hyman tiene 284 temas (18,8 h), y 63 de los 120 pianistas tienen un solo álbum.

### 4.3 Particiones de PiJAMA: por álbum y sin duplicados cruzados

El split oficial (80/10/10 por tema) **no** separa álbumes: 155 de los 157 álbumes de test también están en train. Y el efecto álbum es fuerte: la identificación de pianista da 0,914 con el split por tema y 0,267 con uno por álbum.

Se usa el **split por álbum** que construyó el agente de datos (`notes/research/artefactos/pijama_album_disjoint_split.csv`, columna `album_disjoint_split`):
1. Se agrupan los álbumes conectados por URL de YouTube, AcoustID, MBID de grabación o fingerprint ≥ 0,08: 259 álbumes → 246 grupos.
2. Los grupos se ordenan por sha1(artista|álbum) y se llenan test y después val hasta el 10 % de las horas cada uno. Se saltean los grupos de más de 2 h y cualquiera que dejaría a un pianista sin álbumes en train.
3. Resultado (sin enlaces de duplicado que crucen particiones):

| Partición | Temas | Horas | Pianistas | Álbumes |
|---|---|---|---|---|
| train | 2.235 | 178,9 | 120 | 206 |
| val | 273 | 22,3 | 20 | 24 |
| test | 269 | 22,3 | 25 | 29 |

(Los álbumes se cuentan como pares artista+álbum: 206 + 24 + 29 = 259.)

En la Fase 1 el split se **recalcula** con el código del proyecto (mismo algoritmo, mismos umbrales) y se verifica que coincida con el CSV, que queda como referencia.

**Composición (no grabación).** El 28 % de los temas de test (76 de 269) comparte título normalizado con alguno de train: son estándares como "Body and Soul". No es fuga de grabaciones, pero favorece a los modelos que memorizan más, y G20 tiene 2,5× parámetros. Por eso H1–H3 también se reportan sobre el **subconjunto de test con título disjunto** (193 temas), como análisis secundario preregistrado.

**No se reporta el split oficial:** nuestro train contiene temas de su test. El número publicado de PiJAMA (Music Transformer, ≈ −1,88 nats/token, ≈ 11 bits/nota según una conversión sin verificar) sirve sólo de orientación: es otra tokenización, otra transcripción y otro split.

### 4.4 Aria-MIDI: lo que hay que saber

- **Streaming:** el tarball trae `metadata.json` antes que cualquier MIDI. Se puede leer en streaming (`tarfile` en modo `r|gz`) sin descomprimir los 820k archivos.
- **Metadatos:** estructura `{file_id: {"metadata": {...}, "audio_scores": {seg: score}}}`.
  - Género presente en el 75 % de los archivos. Jazz: 34.705 segmentos, ~2.500 h; además 2.622 de blues y 7.260 de ragtime.
  - Intérprete sólo en el 6,9 % (100 apellidos).
  - **No hay títulos ni ids de YouTube.**
- **Transcripción aria-amt:**
  - 1 tick = 1 ms; onsets y duraciones en una grilla de 10 ms; velocidades de 5 a 120 en pasos de 5.
  - CC64 en ~99 % de los archivos, pero **las duraciones ya incluyen el sustain**: el 42 % de los note-off cae a ≤ 12 ms de una subida de pedal. Por eso plegar el pedal otra vez (§5.3) alarga sólo el 1,4 % de las notas.
  - Notas colgadas > 10 s en ~1,8 % de los archivos; notas de duración 0 en ~5 %.
- **Calidad:** el umbral "limpio" de los autores es `audio_score` ≥ 0,9. Deja 658.099 archivos (~48,5k h).

### 4.5 Control de fuga entre datasets (obligatorio)

**El solapamiento está confirmado:**
- En una muestra de 600 archivos de Aria etiquetados como jazz, 20 (3,3 %) son grabaciones de PiJAMA; 5 de ellas están en el test oficial.
- Entre los archivos con intérprete "tatum", 65 de 201.
- Extrapolado: ~700–1.800 archivos de Aria son grabaciones de PiJAMA.
- Los metadatos no alcanzan para encontrarlas: 9 de los 12 matches más fuertes no tienen intérprete.

**Fingerprint robusto a la transcripción.** Está calibrado usando las dos transcripciones de PiJAMA como pares verdaderos.
1. Notas → (onset en s, altura). "Skyline": agrupar los onsets a ≤ 50 ms y quedarse con la nota más aguda de cada grupo.
2. Hashear cada racha de 6 alturas consecutivas del skyline, salteando las rachas con < 3 alturas distintas, y guardar el tiempo del primer onset.
3. Armar un índice invertido sobre la referencia: todo PiJAMA (ambas transcripciones) + JTD. Descartar los hashes que aparecen en > 20 archivos de referencia.
4. Para cada archivo consultado, votar por (archivo de referencia, round(t_ref − t_consulta) en bins de 1 s). Score = votos del mejor bin (±1) / mín(número de hashes de los dos archivos).
5. **Hay match si score ≥ 0,08.** Calibración:
   - recall del 98,6 % en pares de la misma grabación (score mediano 0,45);
   - sólo el 0,8 % de los temas tiene algún match no relacionado ≥ 0,08, casi siempre el mismo pianista tocando el mismo tema en otro disco.

**Aplicación:**
- Se corre sobre **todo Aria-pruned contra todo PiJAMA y JTD**, y se excluye de PRE cualquier archivo con match. No sólo los que tocan val/test: así el FT ve material nuevo.
- Costo estimado: ~10 min con 20 procesos.
- Se reporta cuántos archivos y horas se sacaron.
- Con el mismo índice se agrupan los duplicados internos de PiJAMA (§4.3) y se chequea JTD contra PiJAMA.

### 4.6 Limpieza y pool final

**Por archivo o segmento:**
- **Aria:** `audio_score` ≥ 0,9. El filtro "light" de los autores (30 s–2 h) ya viene aplicado en pruned.
- **PiJAMA:** recorte a la ventana de interpretación.
- **Todas las fuentes:**
  - el pedal se pliega en las duraciones y después se descarta el CC64 (§5.3);
  - se descartan las notas de duración 0 y las alturas fuera de [21, 108];
  - las duraciones > 6 s se recortan a 6 s (es el tope del tokenizador y corrige las notas colgadas);
  - las notas idénticas (misma altura en el mismo cuadro de 10 ms) se deduplican.

**Pool de PRE ("P-all"):** Aria-pruned con score ≥ 0,9 y sin matches de PiJAMA/JTD. Son ~650k archivos, ~48k h y **~3,5–4,5 mil millones de tokens** (estimado). Alcanza para D = 2B **sin repetir**: se muestrea sin reemplazo.

El jazz de Aria (~4 % de los tokens) queda adentro. Sacarlo no dejaría un corpus "sin jazz" limpio: la etiqueta de género es ruidosa y el 26 % de los archivos no la tiene.

**Aria-val:** el 0,5 % de los archivos del pool (por hash del file_id), que no entra en PRE. Son 2M tokens fijos para la validación periódica.

### 4.7 Almacenamiento y disco

- **PRE:** el tarball se lee en streaming y se tokeniza directo a:
  - un memmap plano `uint16` (`tokens.bin`);
  - `offsets.npy` (int64);
  - `pieces.parquet`: fuente, file_id, segmento, género, audio_score, segundos, número de notas y score de fuga.

  Los subconjuntos son máscaras sobre `offsets`, sin re-tokenizar.
- **PiJAMA y JTD:** se guardan como **notas** (no tokens), para aplicar aumentos y tokenizar al vuelo en FT/SCR (§5.4). También se guarda una versión tokenizada sin aumentos para la evaluación.

| Ítem | Tamaño |
|---|---|
| Tarball de Aria pruned (se borra tras verificar el memmap si el disco libre baja de 15 GB) | 5,4 GB |
| Tokens de PRE (sólo archivos con audio_score ≥ 0,9; los de fuga quedan, marcados en `pieces.parquet`) | 8–9,5 GB |
| PiJAMA + JTD (MIDI, notas y tokens) | < 0,3 GB |
| Checkpoints (`last`, inicio del decaimiento y final por corrida; al terminar, sólo los pesos) | ~10 GB |
| Venv del proyecto (hereda torch, §13) | ~1 GB |
| SoundFont + fluidsynth (escucha) | ~0,4 GB |
| CLaMP 2 para FMD (opcional) | 4,5 GB |
| **Total** | **~25–30 GB de 43 libres** |

**Regla de disco:** avisar si el espacio libre baja de 10 GB. No borrar nada fuera de `~/jazz-looped` sin preguntar.

---

## 5. Representación: MidiTok TSD en una grilla de 10 ms

El detalle y las mediciones están en `notes/research/03_tokenizacion_eval_software.md` y `notes/research/scripts_tok/`. La configuración exacta, serializada por MidiTok, está en `notes/research/artefactos/tsd10ms_recommended.json`.

### 5.1 Por qué TSD de MidiTok

- **Las tres fuentes son MIDI de interpretación transcrito de audio.** El tempo es un 120 BPM ficticio y no hay compases. Los tokens Bar/Position de REMI dependen de esa grilla falsa, así que serían ruido. **TSD** (TimeShift, Pitch, Velocity, Duration) sólo usa tiempos relativos, que es lo que estos datos tienen de verdad.
- **Frente a MIDI-like** (NoteOn/NoteOff): TSD es más compacto (3,7 contra 4,1–4,3 tokens por nota, medido) y cada nota queda como un grupo contiguo Pitch → Velocity → Duration. Eso permite descomponer la pérdida por tipo de token (§8.1) y atribuir la profundidad de salida a la altura de cada nota (H5).
- **MidiTok y no un tokenizador propio:** es una librería mantenida y testeada, usada en la literatura de LMs de música. Serializa la configuración en un JSON y trae el decodificador. Un tokenizador propio habría que validarlo desde cero y no aporta nada que acá haga falta.
- **Sin BPE:** el vocabulario ya es chico (676) y BPE fusiona tipos distintos de token, lo que rompe la descomposición por tipo y el análisis de H5. Con 2048 tokens se cubren ~61 s de PiJAMA: alcanza para un chorus.
- **Pedal plegado, sin tokens de pedal** (medido en `03_…md`, "Aclaración pedal"):
  - aria-amt y Kong ya devuelven duraciones **en gran parte sostenidas**: entre el 25 y el 43 % de los note-off caen sobre una subida de pedal, contra 1,5 % por azar.
  - Igual se pliega el CC64 **en todas las fuentes con la misma regla** (la de Music Transformer, §5.3) y después se descarta.
    - En Aria es casi idempotente: alarga el 1,4 % de las notas.
    - En Kong alarga el 14,1 %, casi siempre en 10–50 ms.
    - Plegar las dos fuentes baja la divergencia de duraciones entre Kong y Aria-jazz de 0,0376 a 0,0261 bits (plegar sólo Kong da 0,0326). Achica la brecha de dominio entre PRE y FT.
    - Es también lo que hace el tokenizador de Aria (`include_pedal: false`).
  - Los tokens de pedal costarían +0,30–0,34 tokens por nota (secuencias un 8–9 % más largas) por información que las duraciones ya llevan, y el pedal transcrito difiere entre transcriptores. Quedan como ablación posible.
- **Sin acordes, tempos ni compases:** no hay acordes anotados, el detector de acordes de MidiTok es heurístico y rompería la estructura nota a nota, y tempo y compás son ficticios.

**Medido sobre PiJAMA-Kong:**
- 3,73 tokens por nota (~121k tokens por hora), así que 2048 tokens son ~61 s.
- Mezcla de tokens: ~20 % TimeShift y ~27 % de cada uno de Pitch, Velocity y Duration.
- Error de onset en la ida y vuelta: 3,0 ms de media, 4,8 ms en el p95.

### 5.2 Configuración exacta (MidiTok 3.1.1, symusic 0.6.x)

```python
TokenizerConfig(
    pitch_range=(21, 108),               # 88 teclas; en 3.1.1 ambos extremos son inclusivos (verificado: (21, 109) da 89 alturas)
    beat_res={(0, 4): 50, (4, 12): 10},  # con 120 BPM: 10 ms hasta 2 s y 50 ms de 2 a 6 s
    num_velocities=25,
    special_tokens=["PAD", "BOS", "EOS"],
    use_velocities=True,
    use_time_signatures=False,           # en 3.1.x viene activado por defecto: hay que apagarlo
    use_tempos=False, use_sustain_pedals=False, use_chords=False,
    use_rests=False, use_programs=False, use_pitchdrum_tokens=False,
    remove_duplicated_notes=True,
    encode_ids_split="no",
)
```

- **Vocabulario: 676 tokens** = 3 especiales + 88 Pitch + 25 Velocity + 280 TimeShift + 280 Duration. Verificado con miditok 3.1.1 y symusic 0.6.0: PAD/BOS/EOS = 0/1/2.
  - Las velocidades quedan en bins de ~5 (5, 10, …, 121, 127): coinciden casi uno a uno con los pasos de 5 de aria-amt.
  - Las 280 duraciones y desplazamientos son 200 valores de 10 ms (10 ms a 2 s) más 80 de 50 ms (2,05 a 6 s).
  - Un silencio de más de 6 s se codifica como varios TimeShift seguidos (lo hace MidiTok).
  - Las duraciones mayores a 6 s se recortan antes (§4.6).
- **El tokenizador se guarda una vez** en `data/tokenizer/tsd10ms.json` y todo el proyecto lo carga de ahí. Un test verifica que el vocabulario tenga 676 tokens y que los ids de `PAD`, `BOS` y `EOS` sean 0, 1 y 2.

**Gotchas de MidiTok/symusic (medidos):**
- En 3.1.x `use_time_signatures` está activado por defecto.
- El orden dentro de un acorde de 10 ms lo fija el orden de las notas: siempre se ordena por (onset, altura).
- El "split" de MidiTok por ids cambia entre versiones: no se usa (`encode_ids_split="no"`).
- symusic tiene que ser < 0.7, por compatibilidad con miditok 3.1.1.

### 5.3 De MIDI a tokens (idéntico para todas las fuentes)

1. Leer con symusic y pasar a **segundos**. Fusionar todas las pistas que no son de percusión en una lista de notas (onset_s, dur_s, pitch, vel). Se ignoran tempos y compases.
2. **Plegar el pedal** (regla de Music Transformer; es la función `fold()` de `notes/research/scripts_tok/pedal_compare.py`):
   - Se reconstruyen los intervalos de pedal desde el CC64 de todas las pistas (valor ≥ 64 = abajo). Si una pulsación sigue abierta al final, se cierra en el último offset.
   - Si una nota termina con el pedal abajo, se extiende hasta que el pedal sube, salvo que la misma altura se vuelva a atacar antes: entonces termina en ese ataque.
   - Después se descarta el CC64.
   - Hawthorne no tiene CC64, así que no cambia.
3. Limpiar según §4.6:
   - recortar PiJAMA a su ventana de interpretación;
   - descartar las notas de duración ≤ 0 y las alturas fuera de [21, 108];
   - recortar las duraciones a 6 s.
4. Pasar a una grilla de 10 ms:
   - tick de onset = round(onset/0,01);
   - duración = máx(1, round(dur/0,01)) ticks;
   - deduplicar por (tick de onset, altura);
   - ordenar por (tick de onset, altura).
5. Escribir un `symusic.Score` con **tpq = 50 y un único tempo de 120 BPM**: 1 tick = 10 ms, y el remuestreo de MidiTok queda en la identidad. Una sola pista, programa 0.
6. `tokenizer.encode(score)` → ids. Las piezas completas llevan `BOS` al comienzo y `EOS` al final.

**Formato en disco:**
- PRE: los ids de cada pieza van al memmap `uint16` de §4.7.
- PiJAMA y JTD: se guardan además las **notas limpias en ms** (después del paso 3 y antes del 4), porque los aumentos actúan ahí (§5.4).

**Decodificación:** `tokenizer.decode` → `Score` → MIDI, a 120 BPM y tpq 50, para escuchar o calcular métricas. La validez gramatical la chequea una función propia, `grammar_violations(ids)`, con la gramática `[TimeShift*] Pitch Velocity Duration`. Al decodificar, una nota incompleta se descarta y se cuenta (§8.4).

### 5.4 Aumentos (sólo en FT y SCR)

PRE ve cada nota una sola vez, así que no los necesita. En FT y SCR se aplican al vuelo sobre las notas en ms, en los workers del DataLoader, una vez por ventana muestreada:
- **Transposición:** s ~ U{−5, …, +5} semitonos; las notas que salen de [21, 108] se descartan. Es lo que usó Aria.
- **Estiramiento temporal:** α ~ LogUniforme[0,9; 1,1] sobre onsets y duraciones. Es menos que el ±20 % de Aria: el jazz depende del tempo (swing), y ±10 % mantiene tempos plausibles.
- **Velocidad:** sin aumento. Las velocidades transcritas ya son ruidosas y el test usa las de Kong.

**Muestreo de ventanas en FT/SCR:**
1. Se elige una pieza con probabilidad proporcional a su número de notas.
2. Se elige una nota inicial k ~ U{0, …, máx(0, n − 560)}.
3. Se toman las notas [k, k + 800) y se desplazan para que la primera quede en t = 0.
4. Se aumentan y se tokenizan.
5. Si k = 0 se antepone `BOS`, y si se llegó al final de la pieza se agrega `EOS`.
6. Se corta a 2049 tokens (entrada + objetivo). Si falta, se rellena con `PAD`, que no entra en la pérdida.

El costo es de ~5 ms de CPU por ventana: con 8 workers sobra.

### 5.5 Validación del tokenizador (tests, Fase 1)

- **Ida y vuelta exacta:** en 1.000 piezas por fuente, `decode(encode(notas_q))` tiene que devolver exactamente `notas_q`: onset en ticks, altura, bin de velocidad y bin de duración, donde `notas_q` son las notas ya cuantizadas a la grilla de TSD.
- **Error contra las notas originales:** onset con media ≤ 3,5 ms y p95 ≤ 5,5 ms, como en la medición del agente.
- **Gramática:** toda codificación real tiene 0 violaciones.
- **Estadísticas por fuente:**
  - tokens por nota;
  - notas por segundo;
  - fracción de notas sin TimeShift (acordes);
  - distribución de duraciones y velocidades.

  Sirven para ver la diferencia entre transcriptores (§11).

---

## 6. Modelos

### 6.1 Bloque común (idéntico en todos los brazos)

- **Normalización "sandwich"** (Huginn): x̂ = n₂(x + Attn(n₁x)); x′ = n₄(x̂ + MLP(n₃x̂)). RMSNorm con peso aprendible, eps = 1e-6.
- **Atención:** 12 cabezas × 64, RoPE (θ = 10.000), **QK-norm** (RMSNorm por cabeza sobre q y k), SDPA causal (flash), sin bias. Dropout 0 en PRE.
- **MLP:** SwiGLU con capa oculta de 2048 (= 8d/3); 3 matrices sin bias.
- **Embedding** atado a la cabeza de salida y escalado por √d (Huginn); RMSNorm final antes de la cabeza.
- **Inicialización** (Huginn): matrices N(0, 2/(5d)); proyecciones de salida de atención y MLP N(0, 1/(5·d·l)), con l = profundidad efectiva del brazo (G8: 8; G20, L4 y Lr: 20).
- **Parámetros por capa** (d = 768): atención 4d² = 2,36M; SwiGLU 3·d·2048 = 4,72M; total 7,08M.

**Por qué el mismo bloque para todos:** así la única variable entre brazos es la estructura de profundidad y el compartir pesos. El sandwich norm y el QK-norm son necesarios para el looped (Huginn: el pre-norm solo hizo que el modelo ignorara la recurrencia) y no perjudican a un GPT (Gemma usa pre+post norm). Igual se chequea en la Fase 2 que G8 sandwich ≈ G8 pre-norm en una corrida corta.

### 6.2 Los brazos

| Brazo | Estructura | Prof. única | Prof. recurrente efectiva | Prof. nominal total | Params almacenados (sin emb.) | GFLOP/token entrenamiento | GFLOP/token inferencia (ctx 2048) |
|---|---|---|---|---|---|---|---|
| **G8** | 8 capas | 8 | — | 8 | 56,6M | 0,42 | 0,14 |
| **G20** | 20 capas | 20 | — | 20 | 141,6M | 1,04 | 0,35 |
| **L4** | 2 + [4]×4 + 2 | 8 | 16 | 20 | 57,8M (56,6 + 1,18 del adaptador) | 1,07 | 0,36 |
| **Lr** | 2 + [4]×r + 2, r ~ PLN(media 4), r ≤ 12 | 8 | 4r (media 16) | 4 + 4r (media 20) | 57,8M | 1,05 (promedio) | 0,069 + 0,072·r |

FLOPs de entrenamiento = 6N + 6·L·T·d (atención causal) + cabeza. En Lr, las iteraciones sin gradiente cuentan 2N. Los FLOPs de inferencia son el promedio por token en una ventana de 2048 (la atención causal cuenta 2·T·d por capa). El cálculo de planificación está en `notes/calc/rsampler.py` y se reproduce con tests en `src/jazzloop/flops.py`. G20, L4 y Lr cuestan casi lo mismo por token (iso-FLOPs). G8 es 2,5× más barato y tiene los mismos parámetros que L4/Lr (iso-parámetros).

### 6.3 Detalles del looped (L4 y Lr)

- **Entrada inyectada:** e = n_e(Prelude(x)), con n_e una RMSNorm propia. Parcae normaliza sólo lo que se inyecta y con eso evitó picos de pérdida.
- **Estado y adaptador** (Schwethelm et al. 2604.21106, apéndice C.1, ec. 5, la misma geometría 2 + 16/r × r + 2 que acá):
  - h₀ = e y h_i = Core(A([e ‖ h_{i−1}])), con A: Linear(2d → d) sin bias.
  - **A se inicializa como [I ‖ 0]**: la identidad multiplica a e y el bloque del estado arranca en cero, "para que u(0) ≈ e".
  - El último bloque del núcleo termina con la norma n₄ del sandwich, que normaliza el estado en cada vuelta (Schwethelm aplica una RMSNorm al final de cada iteración).
  - Con h₀ = e no hay ruido en el estado inicial y los barridos de r son deterministas. Huginn usa h₀ aleatorio; 2610.23036 reporta que eso da resultados "mixtos o negativos".
- **Riesgo de esta inicialización:** al arrancar, el modelo ignora el estado: cada vuelta recibe e y da lo mismo para cualquier r. El gradiente sobre el bloque del estado no es cero, así que aprende a usarlo, y a Schwethelm le funcionó. Igual se vigila con dos monitores (§7.6): ‖W_h‖/‖W_e‖ y bpn(r=1) contra bpn(r=4). Si a los 200M tokens del barrido el modelo sigue ignorando la recurrencia, se cambia a la inicialización aleatoria de Huginn (§11).
- **Salida:** logits = Head(n_f(Coda(h_r))).
- **Lectura intermedia** (sólo para evaluación y análisis): logits_i = Head(n_f(Coda(h_i))) para i = 1…r. Tiene sentido en Lr porque la coda aprende a leer estados de cualquier profundidad.
- **Pérdida:** sólo en la última iteración (Huginn, Parcae, Kolokolov). Las pérdidas de salida temprana quedan como extensión (§14).
- **Muestreo de r (Lr):** τ ~ N(ln 3 − σ²/2, σ) con σ = 0,5; r = 1 + Poisson(e^τ), recortado a 12. Simulado: media 3,98; P(r=1) = 0,10; P(r>8) = 0,05; P(r) = 0,10 / 0,19 / 0,20 / 0,17 / 0,12 / 0,08 / 0,05 / 0,03 / 0,02 / 0,01 / 0,01 / 0,01 para r = 1…12.
  - Se toma un r por micro-batch, muestreado fuera del código compilado con un RNG propio sembrado.
  - El sampler de Huginn deja la mayoría de los r cerca de la media y una cola que expone al modelo a desenrollados largos.
- **Backprop:** completo si r ≤ 8. Si r > 8, las primeras r − 8 iteraciones corren en `torch.no_grad()`.
- **L4:** r = 4 fijo, BPTT completo.
- **Compilación:** `torch.compile` por bloque (compilación regional); el bucle sobre r queda en Python. Así no hay una recompilación por cada valor de r (Dynamo especializa los enteros y, pasado el límite de 8 recompilaciones, cae a eager).
- **Plan B ante divergencia:** si L4/Lr divergen aun con LR baja, se usa la inyección restringida de Parcae (h ← Āh + B̄e, con Ā = exp(Δ⊙A) diagonal y radio espectral < 1), igual en L4 y Lr, y se documenta.
- **Caché KV en generación:** cada iteración i del núcleo tiene su propia caché por capa, así que el núcleo tiene r_max × 4 cachés. Con r fijo, cada token llena las cachés de todas sus iteraciones. Con salida adaptativa, un token que sale en e_t < r_max deja vacías las cachés de las iteraciones más profundas. Los tokens siguientes atienden entonces, en la iteración i, a la caché más profunda disponible ≤ i de cada posición previa: es la política "deepest available" de Huginn (§8.3).

### 6.4 Contabilidad (se reporta siempre, por brazo)

Lo pide la revisión de looped transformers (2611.35712): "lo que no se reporta no debe suponerse igualado".
- Parámetros almacenados, con y sin embeddings y adaptador.
- Parámetros efectivos por token (únicos + r·núcleo).
- Tokens de entrenamiento.
- FLOPs de entrenamiento.
- FLOPs de inferencia por token al r evaluado.
- tok/s, memoria pico y horas de GPU reales.

### 6.5 Memoria

Se usa micro-batch 8 × 2048 en todos los brazos.
- L4 compilado: 8,8 GB medidos.
- Lr con r = 8–12: tiene ~36 capas con gradiente, unos ~15–16 GB estimados compilado. Se verifica en la Fase 0.

Si no entra, dos salidas:
- micro-batch 4 con acumulación 16 (el batch global no cambia);
- activation checkpointing por iteración, guardando sólo h_i (~25 MB por iteración).

---

## 7. Entrenamiento

### 7.1 Común a todo

- **Optimizador:** AdamW con β = (0,9; 0,95), ε = 1e-8, weight decay 0,1 sólo en matrices (no en normas ni en el embedding), clip de norma global 1,0, versión fusionada.
- **Precisión:** bf16 autocast; pesos y estados en fp32; pérdida en fp32.
- **Batch global:** 64 secuencias × 2048 = 131.072 tokens (micro-batch 8 × acumulación 8).
- **Schedule WSD:** warmup lineal de 1.000 pasos, meseta constante y decaimiento lineal a 0 en el último 20 % de los pasos.
  - WSD en vez de coseno porque el checkpoint de inicio del decaimiento permite extender o acortar el presupuesto sin reentrenar si la Fase 0 cambia las cuentas.
- **Orden de datos idéntico entre brazos:** el mismo sampler y la misma semilla dan los mismos lotes en el mismo orden (variables aleatorias comunes). Esto reduce el ruido de las comparaciones.
- **Semilla del modelo:** 0.
- **Checkpoints:** cada 1.000 pasos (rotativo: `last` y el de inicio del decaimiento) y al final. La reanudación es exacta: RNGs, posición del sampler y optimizador.
- **Validación cada 500 pasos:**
  - bpn en Aria-val (2M tokens fijos);
  - bpn en PiJAMA-val (zero-shot, sólo para seguir la transferencia);
  - en Lr, a r ∈ {1, 4, 8}.
  - Durante el entrenamiento se usan ventanas de 2048 **sin solapamiento**, que son baratas. La evaluación con paso 1024 de §8.1 queda para la selección final y el test.
- **Muestreo en PRE:**
  1. Las piezas de P-all se permutan con una semilla fija y se concatenan en un flujo virtual, con `BOS…EOS` por pieza.
  2. El flujo se corta en ventanas consecutivas de 2049 tokens con paso 2048, así que cada token es objetivo una sola vez.
  3. Las ventanas se barajan con una semilla fija y se toman las primeras D/2048.
  4. Las ventanas pueden cruzar el límite entre piezas, como es estándar en LMs.

  El flujo no se materializa: con la suma acumulada de largos en el orden permutado y `searchsorted`, cada ventana se arma con 1–3 slices del memmap.

### 7.2 Barrido de LR (Fase 3)

- **Presupuesto:** 200M tokens (1.526 pasos) con el mismo batch; warmup de 150 pasos y decaimiento en el último 20 %.
- **Grillas** (factor ×2):

  | Brazo | LRs |
  |---|---|
  | G8 | {6e-4, 1,2e-3, 2,4e-3} |
  | G20 | {3e-4, 6e-4, 1,2e-3} |
  | L4 y Lr | {1e-4, 2e-4, 4e-4} |

  Los looped empiezan más abajo por dos antecedentes:
  - Parcae: su baseline estilo Huginn de 100M sólo convergió a 2e-4 y divergió con ≥ 4e-4.
  - Ouro: los modelos recurrentes "necesitan LR más chicas".
- **Elección:** por bpn en Aria-val al final de la corrida. Si el mejor valor está en un borde, se agrega el siguiente valor una vez.
- El procedimiento es el mismo para todos los brazos: la LR es un hiperparámetro por brazo, no una ventaja de uno.

### 7.3 Preentrenamiento (PRE, Fase 4)

- D tokens con la LR elegida para cada brazo.
- **Regla para D:** el mayor D ∈ {1B, 1,5B, 2B} tal que los 4 brazos entren en ≤ 50 h según el throughput medido en la Fase 0. Con lo medido: **D = 2B (≈ 46 h)**.
- **Orden de corrida:** G8 (es corta y valida el pipeline largo), L4, G20 y Lr.

### 7.4 Fine-tuning en jazz (FT, Fase 5)

- **Punto de partida:** el checkpoint final de PRE de cada brazo.
- **Datos:** sólo PiJAMA-train, con los aumentos de §5.4 (~21M tokens por época; 160 pasos de 131k tokens). El jazz de Aria ya está en PRE. Sumarlo al FT mezclaría dos dominios en el régimen que se compara con SCR.
- **Grilla por brazo** (semilla 0):
  - LR pico ∈ {0,1; 0,3} × la LR de PRE del brazo;
  - dropout ∈ {0; 0,1}.
- **Schedule:** warmup de 100 pasos y decaimiento lineal a 0 en E_max = 8 épocas; batch 64 × 2048.
- **Early stopping:** evaluación en PiJAMA-val cada ¼ de época, paciencia de 4 evaluaciones; se guarda el mejor checkpoint.
- **Semillas:** elegido el mejor config de cada brazo en val, se agregan las semillas 1 y 2 (la semilla fija el orden de datos, los aumentos y el dropout).
- **Lr** mantiene el muestreo de r durante el FT (si no, pierde la elasticidad). **L4** sigue con r = 4.

### 7.5 Desde cero sólo con jazz (SCR, Fase 5)

- Los mismos brazos con inicialización aleatoria, entrenados en PiJAMA-train con aumentos.
- LR pico = la de PRE del brazo; dropout 0,1.
- Schedule: warmup de 200 pasos y decaimiento lineal a 0 en 20 épocas (~3.200 pasos).
- Early stopping: paciencia de 4 evaluaciones de ¼ de época; se guarda el mejor checkpoint.
- **Regla de ampliación:**
  1. Primero, semilla 0 para los 4 brazos.
  2. Si L4 le gana a G20, o si |bpn(L4) − bpn(G20)| < 2 × (desvío entre semillas de FT de G20), se agregan las semillas 1 y 2 y la variante con dropout 0,3 para G8, G20 y L4. H3 necesita esas semillas para poder afirmarse.
  3. Si G20 gana con claridad en la semilla 0, H3 se reporta como "no" con una sola semilla y se aclara.

### 7.6 Monitores (en todas las corridas)

- **Siempre:** pérdida, bpn de val, LR, norma del gradiente, tok/s, y potencia, clock y temperatura (nvidia-smi cada 30 s, a un log).
- **Looped:**
  - ‖h_i‖ medio por iteración.
  - Similitud coseno media entre los estados de distintos tokens. Si tiende a 1 hay colapso (Bad Run 1 de Huginn).
  - bpn de val a r = 1, r̄ y 2r̄. Si dan igual, el modelo ignora la recurrencia (Bad Run 2 de Huginn).
  - ‖W_h‖_F / ‖W_e‖_F del adaptador: cuánto pesa el estado frente a la entrada. Arranca en 0 (§6.3) y tiene que crecer.
- **Alertas:** si aparece un NaN/Inf, se para la corrida y se marca `diverged`. Un pico de pérdida mayor a 2× la media móvil se registra en el log.

---

## 8. Evaluación

### 8.1 NLL (métrica principal)

- **Preparación:** cada pieza de val o test se tokeniza entera, sin aumentos, con BOS y EOS.
- **Ventanas:** de 2048 tokens con paso 1024. En la primera ventana se puntúan todos los tokens; en las siguientes, sólo los últimos 1024. Así cada token tiene ≥ 1024 tokens de contexto, salvo al comienzo de la pieza.
- **bpn** = Σ NLL (en bits) / número de notas.
  - Se descompone en bpn_tiempo + bpn_altura + bpn_velocidad + bpn_duración (+ BOS/EOS).
  - También se reportan **nats/token**, para comparar con la literatura, y **bits por segundo** de música, que no dependen de la densidad de notas.
- **Agregado:** Σ sobre piezas / Σ notas (micro-promedio). Los valores por pieza se guardan en parquet para el bootstrap.
- **Conjuntos evaluados:**
  - **PiJAMA-test**, el principal: 269 temas.
  - **PiJAMA-test con título disjunto** (193 temas), secundario y preregistrado (§4.3).
  - **JTD**, fuera de distribución: solos de piano de trío, separados de la mezcla y más densos (13,3 notas/s). Sólo se evalúan los extractos sin match de fingerprint con PiJAMA-train. Mide si el orden entre brazos se mantiene en otro dominio de jazz.
  - **Aria-val**, sólo en PRE.
- **Profundidades evaluadas:**
  - Lr: r ∈ {1, 2, 3, 4, 5, 6, 8, 12, 16, 24};
  - L4: r ∈ {2, 3, 4, 5, 6, 8}, como contraste;
  - G8 y G20 no tienen r.
- **Pisos triviales** para chequear la cordura: unigrama por tipo de token y 4-grama con suavizado (Kneser–Ney) entrenados en PiJAMA-train.

### 8.2 Estadística y preregistro

- **Comparaciones pareadas por pieza:** bootstrap de piezas (10.000 remuestreos, semilla fija) para Δbpn y para ρ. ρ sólo se reporta si bpn_G8 − bpn_G20 > 2 errores estándar.
- **FT y SCR con 3 semillas:** media ± desvío entre semillas, y bootstrap sobre el promedio de semillas por pieza.
- **Criterio para afirmar "A < B":** el IC 95 % de Δ excluye 0 **y** el signo coincide en las 3 semillas. Si no, se dice "no distinguible".
- **Solapamiento de composiciones:** cuando versiones de una obra de test aparecen en train, el NLL de ese grupo baja hasta un 30 % (2611.28765, según el informe de tokenización).
  - Regla preregistrada: una afirmación sobre H1–H3 vale sólo si el signo de Δ es el mismo en el test completo (principal) y en el test con título disjunto (robustez). Si no, se reporta como "no robusta al solapamiento de composiciones".
  - **Diagnóstico de memorización por brazo:** bpn(temas de test con título en train) − bpn(temas sin título en train), con IC por bootstrap. Si G20 gana más que L4 con los títulos conocidos, parte de su ventaja es memorización. El diagnóstico es descriptivo, porque los dos grupos de temas no son comparables en todo lo demás.
- **PRE con una sola semilla:** es una limitación declarada. El ruido de semilla se estima con FT y SCR, y la segunda semilla de PRE es la extensión prioritaria n.º 2 (§14).
- **Preregistro antes de tocar PiJAMA-test:** `results/prereg.md` con:
  - configs congelados (checkpoints elegidos en val);
  - hipótesis y criterios;
  - el τ de salida (§8.3);
  - el commit del código.

  Su sha256 se anota en el informe; es el mismo protocolo que en ijepa-sphere y gaussreg-dr. Test se corre una sola vez.

### 8.3 Profundidad por token (H5)

**Pasada con teacher forcing.** Lr (después del FT) recorre PiJAMA-test iterando hasta r_max = 16 y leyendo los logits en cada iteración (§6.3). Por token se guardan, para i = 1…16: KL(p_i ‖ p_{i−1}) (desde i = 2), NLL_i y entropía H_i.

**Profundidad de salida.** e_t(τ) = mín{i ≥ 2 : KL(p_i ‖ p_{i−1}) < τ}, o 16 si nunca se cumple.
- El τ principal se fija en PiJAMA-val de modo que la media de e_t sea ≈ 4 (la profundidad media de entrenamiento).
- También se reportan τ = 5e-4 y τ = 1e-3, los valores de Huginn (paper y código).
- Los umbrales no se transfieren desde texto, porque dependen del tamaño del vocabulario y de la escala de entropía.

**Atribución.** La posición t calcula p(x_{t+1}), así que e_t se atribuye al token **predicho** x_{t+1}, no al de entrada.

**Covariables del token predicho:**
- tipo (tiempo, altura, velocidad o duración);
- entropía y sorpresa a r_max;
- **pérdida de G20 en ese token** (¿es difícil para un modelo normal?);
- log-frecuencia del token en train;
- posición en la ventana;
- densidad local (notas/s en ±1 s);
- polifonía y registro;
- **HCDF** en el onset de la nota (§8.4);
- **post-silencio**: el IOI previo es ≥ el percentil 95 de la pieza.

**Modelo primario (preregistrado).** Sobre los tokens de **altura**: OLS de e_t estandarizado contra las covariables estandarizadas, con efectos fijos por pieza y errores agrupados por pieza. **H5 se cumple** si el coeficiente de HCDF es > 0 y su IC 95 % excluye 0.

**Análisis secundarios:**
- post-silencio;
- tokens de tiempo;
- **la decisión que sigue a un token Duration**: TimeShift (avanza el tiempo) o Pitch (sigue el acorde). ¿Se piensa más al decidir si el acorde terminó?
- nota del acorde vs fuera del acorde, con acordes estimados (exploratorio);
- contraste con la profundidad de convergencia c_t = mín{i : KL(p_16 ‖ p_i) < ε}.

**Validación con decodificación adaptativa real.** En 20 ventanas de test, los tokens se procesan de a uno con caché KV:
- cada token sale en su propio e_t;
- los siguientes atienden a la KV más profunda disponible (política de Huginn).

Se reportan:
- la correlación entre e_t en lockstep y en adaptativo;
- la curva bpn vs profundidad media, comparando salida adaptativa contra profundidad fija con la misma profundidad media;
- tiempo de reloj con parada real.

### 8.4 Generación y métricas musicales

**Generación.**
- **Prompts:** 100 de PiJAMA-test. Cada prompt son 512 tokens (~15 s) desde un offset aleatorio sembrado, en un borde de nota y no al comienzo de la pieza.
- **Continuación:** 1.536 tokens (~40 s), 2 muestras por prompt, con temperatura 1,0 y top-p 0,95 iguales para todos los sistemas.
- **Sistemas:** G8, G20, L4, Lr@1, Lr@4, Lr@r* (el mejor r en val) y la continuación real.

**Validez.** Porcentaje de tokens fuera de gramática (el decodificador los saltea y los cuenta).

**Métricas por clip** (sobre la continuación):
- notas/s y polifonía media;
- altura media, desvío y rango;
- entropía de clase de altura en ventanas de 2 s y de 8 s (las ventanas de 1 y 4 compases de MusDr, pero en segundos);
- histogramas de log-IOI y de log-duración;
- velocidad media y desvío;
- intervalos de la voz superior;
- tasa de repetición (4-gramas de intervalos repetidos);
- tasa de cambios armónicos (picos de HCDF por segundo);
- **consistencia tonal con el prompt**: coseno entre los perfiles de clase de altura del prompt y de la continuación.

**Comparación de distribuciones (generado vs real).**
- **Área de solapamiento (OA)** de las KDE por métrica, estilo mgeval, y su promedio.
- Distancia de Wasserstein normalizada por el desvío real.

**HCDF en MIDI** (Harte, Sandler y Gasser 2006):
1. Croma ponderado por velocidad en cuadros de 50 ms.
2. Suavizado gaussiano con σ = 200 ms.
3. Centroide tonal 6-D.
4. HCDF(n) = ‖ζ(n+1) − ζ(n−1)‖; los picos por encima del percentil 80 de la pieza son cambios armónicos.

**Acordes estimados** (exploratorio):
- Plantillas maj, min, 7, m7, maj7, m7b5 y dim7 × 12 raíces, comparadas por coseno con el croma de ventanas de 1 s.
- Se reporta el % de notas que pertenecen al acorde estimado, real vs generado.

**Lo que no se usa como métrica principal.** Lehmkuhl et al. (2511.07268) encuentran que la perplejidad deja de seguir los juicios humanos entre modelos buenos. Por eso H6 es secundaria y la escucha es la validación final. mgeval y MusDr no se usan tal cual: son de la era Python 2 y necesitan compases y acordes. Acá se reimplementan sólo las métricas sin grilla de arriba.

**FMD** (opcional; sólo si sobran 4,5 GB de disco y el usuario aprueba la descarga): `frechet-music-distance` 1.0.0 con CLaMP 2, en un venv aparte, porque la compatibilidad con transformers 5.x no está verificada.
- Es débil en MIDI de interpretación e ignora la velocidad, así que se reporta sólo como complemento.
- Necesita ≥ 500 muestras por sistema: se generan 5 por prompt sólo para esto.
- Los reales pasan por el mismo pipeline: pedal plegado, CC64 descartado y cuantización.

### 8.5 Prueba de escucha (opcional, recomendada)

- **Material:**
  - 8 prompts de PiJAMA-test, de pianistas distintos, × 4 sistemas: Real, G20, L4 y Lr@r*.
  - Se usa la **muestra 0** de cada prompt (preregistrado: nada de elegir a mano).
  - Cada fragmento son los últimos 5 s del prompt + 20 s de continuación.
- **Render:** FluidSynth con el SoundFont Salamander Grand Piano (§13), con la sonoridad normalizada a −23 LUFS con pyloudnorm.
- **Diseño: comparaciones de a pares con el mismo prompt.** Por par, la pregunta es "¿cuál preferís como continuación musical?". En los pares con Real se agrega "¿cuál te parece tocado por una persona?".
  - Con 4 sistemas hay 6 tipos de par. Cada oyente escucha 24 pares (cada tipo 4 veces, rotando prompts, en orden aleatorio y ciego), ~20 min.
  - 10–20 oyentes.
  - Lo arma un script: WAV + CSV con el orden + una página HTML local que exporta las respuestas a CSV.
- **Análisis:**
  - Fuerzas de Bradley–Terry con `choix` (`ilsr_pairwise` con una regularización chica), con IC por bootstrap sobre oyentes.
  - Para cada tipo de par, un test binomial con corrección de Holm.
  - Sólo se afirman los efectos que sobreviven la corrección; el resto es descriptivo.
- Comparar de a pares exige menos a oyentes no expertos que una escala 1–5 y es el formato habitual en las evaluaciones recientes de generación musical: Aria usa 15 s de prompt + 45 s y un test binomial, y Poltronieri et al. 2026 usan pares con el mismo prompt y Bradley–Terry.
- Acá los fragmentos son más cortos (5 + 20 s) para que la sesión entre en ~20 min con voluntarios. A cambio se pierde algo de la estructura a largo plazo, y se declara.

---

## 9. Comparabilidad: cómo se garantiza

1. Mismo tokenizador y mismos datos, con **los mismos lotes en el mismo orden** dentro de cada régimen.
2. Mismo bloque, mismo ancho y la misma inicialización (escalada por la profundidad efectiva); mismo optimizador y misma forma de schedule. La LR de cada brazo se elige con el mismo procedimiento.
3. Mismo D de tokens en PRE (iso-tokens). Los FLOPs de entrenamiento son casi iguales entre G20, L4 y Lr (1,04 / 1,07 / 1,05 GFLOP/token); G8 es 2,5× más barato (iso-parámetros).
4. Mismo código de evaluación, mismas ventanas, mismos prompts y mismo muestreo.
5. Siempre se reportan los números de contabilidad de §6.4 y las horas de GPU reales.
6. Nada del test se mira antes del preregistro.
7. Cualquier cambio de configuración se aplica a todos los brazos y se vuelve a correr.

---

## 10. Fases, tiempos y criterios de avance

> Todos los tiempos de GPU salen del throughput medido el 10/12 (§2) con un 15 % de margen. Se corrigen en la Fase 0.

### Fase 0 — Entorno y medición (≈ ½ día, < 1 h de GPU)

1. Crear el repo y el venv (§13), copiar el wrapper zig y verificar `torch.compile` con un bloque. Congelar las versiones en `requirements.lock`.
2. Benchmark de 10 minutos con el modelo real (SwiGLU, QK-norm, sandwich), compilado por bloque:
   - brazos G20 y L4, más Lr con r ∈ {1, 4, 8, 12};
   - medir tok/s sostenido, memoria pico (Lr con r = 12 tiene que entrar en 24 GB con micro-batch 8), potencia y clock.
3. Recalcular la tabla de tiempos y fijar D con la regla de §7.3.

**Criterio de salida:** el compile por bloque funciona, Lr con r = 12 entra en memoria y la tabla de tiempos es real.

### Fase 1 — Datos y tokenizador (≈ 1–1,5 días, CPU + descarga)

1. **Descargas** (`scripts/download.py`). Cada fuente va a su propio directorio en `data/raw/`; las sumas de verificación se contrastan con las publicadas (API de Zenodo, `hf`) y se anotan en `data/raw/MANIFEST.json`.
   - PiJAMA: `midi_kong.zip` y `midi_hawthorne.zip` (este último sólo como referencia del fingerprint y para calibrarlo). Además `pijama.csv` del repo de GitHub, fijado a un commit.
   - JTD v02 (24 MB).
   - Aria pruned (5,41 GB) con `hf download`, que es reanudable. Tarda entre 15 y 60 min según la conexión.
2. **Tokenizador:** crear y guardar `data/tokenizer/tsd10ms.json` y pasar los tests de §5.5.
3. **Corpus de PiJAMA y JTD:**
   - notas limpias en ms, por pieza, en parquet;
   - una versión tokenizada sin aumentos, para evaluar;
   - estadísticas por fuente.
4. **Particiones:**
   - recalcular el split por álbum (§4.3) y verificar que coincida con el CSV de referencia;
   - generar la lista de test con título disjunto;
   - escribir manifiestos con sha256.
5. **Fingerprint:**
   - índice sobre PiJAMA (Hawthorne + Kong) y JTD;
   - reproducir la calibración del agente: recall ≥ 97 % entre Hawthorne y Kong del mismo tema con score ≥ 0,08, y ≤ 1,5 % de temas con algún match no relacionado.
6. **Pasada única sobre Aria**, en streaming y con 16 procesos (~20–40 min):
   - leer `metadata.json`;
   - para cada MIDI con audio_score ≥ 0,9: limpiar, calcular el score de fuga contra el índice y tokenizar;
   - escribir el memmap y `pieces.parquet` (§4.7);
   - elegir Aria-val por hash.
7. **Informes:**
   - `results/leakage.md`: archivos y horas marcados, histograma de scores, los 20 mejores matches con sus metadatos, JTD contra PiJAMA y duplicados internos;
   - `results/corpus_stats.md`: tokens/nota, notas/s, % de acordes, distribuciones y total de tokens de P-all.

**Criterio de salida:**
- los tests del tokenizador pasan, con ida y vuelta exacta en 1.000 piezas por fuente;
- el split recalculado es idéntico al CSV;
- la calibración del fingerprint se reprodujo;
- los archivos con fuga están fuera de P-all y contados;
- P-all tiene ≥ D + Aria-val + 10 % (≥ 2,3B tokens para D = 2B).

### Fase 2 — Modelo, entrenamiento y evaluación de punta a punta (≈ 1–1,5 días, ~2 h de GPU)

1. Implementar y testear:
   - modelos: causalidad, r, BPTT y conteo de parámetros contra §6.2;
   - loop de entrenamiento;
   - evaluación;
   - generación con caché KV;
   - métricas.
2. **Prueba rápida**, como proponía la conversación: un GPT chico (d = 512, 8 capas) sólo en PiJAMA-train, ~150M tokens (~15 min).
   - La pérdida tiene que bajar y el bpn de val tiene que quedar muy por debajo de los pisos triviales.
   - Generar 5 MIDIs para que el usuario **los escuche**.
3. Chequear que G8 sandwich ≈ G8 pre-norm (100M tokens cada una, ~20 min).
4. Overfitear una pieza con Lr (pérdida → ~0) para validar el camino looped.

**Criterio de salida:**
- todos los tests pasan;
- las muestras suenan a piano, aunque sea malo;
- un checkpoint reanudado reproduce las mismas pérdidas.

### Fase 3 — Barrido de LR (≈ 14 h de GPU)

12 corridas (§7.2).

**Criterio de salida:** hay una LR elegida por brazo y ninguna de las elegidas muestra picos ni divergencia.

### Fase 4 — Preentrenamiento (≈ 46 h de GPU con D = 2B)

G8 → L4 → G20 → Lr, en una cola de tmux.

**Criterio de salida:** H0 se cumple en Aria-val (G20 < G8) y los monitores del looped están sanos.

### Fase 5 — FT y SCR (≈ 16 h + 7–30 h de GPU)

- FT: 4 brazos × 4 configs (semilla 0) + 2 semillas del mejor config de cada brazo.
- SCR: según la regla de §7.5.

### Fase 6 — Preregistro y evaluación final (≈ 6 h de GPU)

`prereg.md` → test (bpn, barrido de r, H5, generación, métricas) → agregación y figuras → prueba de escucha (si se hace).

### Fase 7 — Informe (≈ 1 día)

### Tabla de tiempos (planificada; se rellena con lo real)

| Bloque | Corridas | h de GPU c/u | h de GPU totales |
|---|---|---|---|
| Fase 0: benchmark | — | — | 0,5 |
| Fase 2: prueba rápida, chequeo de norma y overfit | 4 | 0,1–0,3 | 1 |
| Fase 3: barrido de LR (200M tokens) | 12 | 0,5–1,4 | ≈ 14 |
| Fase 4: PRE (2B tokens) | 4 | 5,4 / 13,8 / 13,4 / 13,6 | ≈ 46 |
| Fase 5: FT (≤ 8 épocas, early stopping) | 16 + 8 | ≤ 1 | ≈ 16 |
| Fase 5: SCR, semilla 0 | 4 | ≤ 2 | ≈ 7 |
| Fase 5: SCR ampliado (si la regla lo pide) | 12 | ≤ 2 | ≤ 22 |
| Fase 6: evaluación | — | — | ≈ 6 |
| **Total** | | | **≈ 91 h (≤ 113 h con SCR ampliado)** |

Si el tiempo apremia, la opción rápida es D = 1B (PRE ≈ 23 h) y SCR sólo con la semilla 0: ≈ 60 h.

---

## 11. Riesgos y qué hacer

| Riesgo | Señal | Acción |
|---|---|---|
| Fuga entre Aria y PiJAMA/JTD | Score de fingerprint ≥ 0,08 (§4.5) | Sacar esos archivos de PRE y reportar cuántos eran y cuántas horas. |
| Uploads de Aria con velocidad o tono cambiados que el fingerprint no detecta | Matches sospechosos con score entre 0,04 y 0,08; pianistas de PiJAMA sobrerrepresentados en Aria | Correr además la variante de 8-gramas sin voto, robusta a cambios de velocidad (92,8 % de recall), y, si hace falta, hashes de intervalos, robustos a transposición. Sacar la unión. |
| Etiquetas de género de Aria ruidosas | — | El diseño principal no depende de ellas: sólo se usan para describir el corpus. |
| Estilo distinto entre transcriptores (aria-amt vs Kong) | Distribuciones de velocidad, duración y tokens/nota distintas por fuente (§5.5) | El FT adapta. Se reportan las distribuciones y se miran los bpn por tipo: si la brecha está sólo en velocidad o duración, se aclara. |
| Composiciones compartidas entre train y test (estándares) | 28 % de test comparte título con train | Análisis secundario sobre el test con título disjunto (§4.3). |
| Licencias no comerciales (CC BY-NC; Aria además ShareAlike) | — | Uso de investigación. No se redistribuyen tokens ni checkpoints entrenados con Aria sin revisar la licencia; las muestras de audio del informe son fragmentos cortos. |
| El looped diverge o colapsa | NaN; coseno entre tokens → 1; ‖h_i‖ crece con i | Bajar la LR a la mitad. Si persiste, usar la inyección restringida de Parcae (§6.3) en L4 y Lr y documentarlo. |
| El looped ignora la recurrencia | bpn(r=1) ≈ bpn(r=4) en el barrido de LR; ‖W_h‖/‖W_e‖ sigue cerca de 0 | Es el Bad Run 2 de Huginn y puede venir de la inicialización [I ‖ 0] (§6.3). Pasar a la inicialización aleatoria de Huginn para A, igual en L4 y Lr, y repetir el barrido de esos brazos. |
| G20 no supera a G8 (falla H0) | bpn iguales | Revisar LR, D y posibles bugs de profundidad. No seguir hasta resolverlo. |
| `torch.compile` falla o recompila mucho | Tiempos erráticos, warnings de recompilación | Compilar por bloque. Si falla igual, correr en eager (+25–35 % de tiempo) y recalcular D. |
| Falta memoria con Lr a r alto | OOM | Micro-batch 4 (mismo batch global) o checkpointing por iteración. |
| Throttling térmico | tok/s cae más de 15 % | Registrarlo y comparar horas sólo entre corridas en condiciones similares; laptop enchufada y ventilada. |
| Disco lleno | Menos de 10 GB libres | Parar y avisar. No borrar nada fuera de esta carpeta. |
| Generación degenerada | Repeticiones, silencios, notas colgadas | Reportarlo como métrica; no ajustar el muestreo por brazo. |
| El tokenizador pierde información | Falla la ida y vuelta | Corregirlo antes de construir el corpus. |
| La descarga de Aria falla o es lenta | `hf download` cortado | Es reanudable. Como alternativa, streaming con `curl -L` al URL `resolve/main`, directo al tokenizador. |
| Cambia el venv base (`~/.venvs/main`) | Otra versión de torch en el log de la corrida | Cada corrida registra las versiones y `scripts/check_env.py` aborta si torch ≠ 2.11.0+cu128 (§13). |

---

## 12. Estructura de carpetas

```
~/jazz-looped/
  PLAN.md                        este documento (spec)
  docs/00_conversacion_origen.md el pedido
  docs/superpowers/plans/        plan de tareas para implementar
  notes/research/                informes de investigación con fuentes
  notes/revision/                crítica y respuestas
  notes/bench_*                  medición de la GPU del 10/12
  tools/cc, tools/pyinclude/     wrapper zig para torch.compile (pyinclude en .gitignore)
  src/jazzloop/                  paquete: midi_io, tokenizer, corpus, splits, fingerprint,
                                 dataset, model, flops, train, evaluate, generate,
                                 music_metrics, exit_analysis, stats
  scripts/                       descarga, construcción del corpus, particiones, fuga,
                                 cola de corridas, agregación, render de audio
  configs/                       un YAML por corrida (sweep_*, pre_*, ft_*, scr_*)
  queues/                        listas de corridas para run_queue
  data/raw/                      descargas (fuera de git), un directorio por fuente + MANIFEST.json
  data/tokenizer/tsd10ms.json    configuración de MidiTok (única fuente de verdad del vocabulario)
  data/corpus/aria/              tokens.bin (uint16) + offsets.npy + pieces.parquet
  data/corpus/pijama|jtd/        notas limpias en ms (parquet) + tokens sin aumentos
  data/splits/                   ids por partición + manifiestos con sha256
  runs/<corrida>/                config resuelta, logs CSV, checkpoints, eval.json
  results/                       tablas, figuras, prereg.md, muestras MIDI/audio
  tests/
```

---

## 13. Entorno de software

**Python y venv.** Python 3.12.3 del sistema; el venv del proyecto en `.venv` se crea con `python3 -m venv .venv`.

**torch se hereda de `~/.venvs/main`:**
- Un archivo `.venv/lib/python3.12/site-packages/zz_main_venv.pth` con la línea `/home/lfrachelle/.venvs/main/lib/python3.12/site-packages`.
- Los paquetes instalados en `.venv` van antes en `sys.path` y tienen prioridad sobre los de main.
- Se heredan: torch 2.11.0+cu128, triton 3.6.0, numpy 2.5.3, pandas 3.0.6, pyarrow 26, scipy 1.18.1 y huggingface_hub 2.2.0 (que trae `hf download`).
- Ahorra ~8 GB de disco (el venv completo de gaussreg-dr ocupa 7,9 GB), y el disco es el recurso escaso (§4.7).
- **Por qué no torch 2.15** (la última, cu132): la 2.11 ya está validada en esta GPU con compile y el wrapper zig. Ningún feature nuevo hace falta, y actualizar costaría disco y otra validación.

**Paquetes nuevos en `.venv`:**
- Fijados: `miditok==3.1.1`, `symusic==0.6.0` (miditok 3.1.1 necesita < 0.7), `ziglang==0.17.1` y `choix==0.5.0`.
- Sin fijar, se congelan en `requirements.lock` en la Fase 0: `statsmodels`, `pyloudnorm`, `pyyaml`, `pytest`, `tqdm` y `matplotlib` (si no está en main).
- El proyecto se instala editable (`pip install -e .`).

**`scripts/check_env.py`** (se corre al inicio de cada corrida, y la corrida aborta si falla):
- torch == 2.11.0+cu128, CUDA disponible y capacidad (12, 0);
- miditok y symusic en las versiones fijadas;
- `CC` resuelto.

Las versiones quedan en el `config.yaml` de cada corrida.

**Wrapper zig:** `tools/cc` y `tools/pyinclude/` se copian de gaussreg-dr. `tools/cc` llama a `../.venv/bin/python -m ziglang cc`. `src/jazzloop/__init__.py` fija `CC` si no hay gcc en el PATH.

**Atención:** SDPA en sm_120 con torch 2.11 elige flash por defecto: 2,95 ms, contra 3,22 de cuDNN, 6,01 de mem-efficient y 67,6 de math. Los cuatro backends dan resultados correctos (medido por el agente).

**Render de audio** (sólo para escuchar; Fases 2 y 6):
- FluidSynth 2.6.3 sin root con micromamba: `micromamba create -p tools/fluidsynth-env -c conda-forge fluidsynth=2.6.3`.
- SoundFont Salamander Grand Piano (CC BY 3.0, 296 MiB).
- Comando: `fluidsynth -ni -R 0 -C 0 -g 0.5 -r 44100 -T wav -F out.wav Salamander.sf2 in.mid`, con reverb y chorus apagados.
- El sintetizador de symusic 0.6.0 está roto, así que no se usa.
- **Las descargas de micromamba y del SoundFont se le piden al usuario** cuando haga falta escuchar. Hasta entonces, los MIDIs se abren con cualquier reproductor.

---

## 14. Fuera de alcance y extensiones (por prioridad, si sobra tiempo)

1. **G8×2,5:** G8 entrenado con 2,5·D tokens. Iguala parámetros y FLOPs a la vez (diseño de Parcae) y responde "a igual GPU y parámetros, ¿conviene iterar o ver más datos?". ≈ 13,5 h.
2. **Segunda semilla de PRE** para L4 y G20 (≈ 27 h).
3. **Pérdida de salida temprana** en Lr (w = 0,05 en i = 1 o 2; RRT, tabla 13).
4. **Sharing relajado:** LoRA por iteración (Relaxed Recursive Transformers).
5. **Réplica a d = 512:** ¿ρ se mantiene con la escala? (~12 h con D = 1B).
6. **Compuerta de salida aprendida** post-hoc (etapa II de Ouro).
7. **Condicionamiento por acordes** (lead sheet → piano), con iReal o WJazzD.
8. **Recurrencia entre segmentos** (Transformer-XL / DSMR) para la forma AABA y los chorus.
9. **Muon** como optimizador.

---

## 15. Referencias principales

Looped transformers: Huginn (Geiping et al. 2025, arXiv 2502.05171); Ouro/LoopLM (2510.25741); Mixture-of-Recursions (2507.10524); Relaxed Recursive Transformers (2410.20672); Saunshi et al. 2025 (2502.17416); Iso-Depth Scaling Laws (Schwethelm et al. 2604.21106); Parcae (2604.12946); Loop-Count Schedules (Kolokolov 2611.29704); *Truncate or Not?* (2610.26030); *Towards Looped Models Done Right I* (2610.23036); *How to Loop Your Transformer* (2610.40325); DeepLoop (2607.13491); survey de Le et al. (2611.35712); diagnósticos de profundidad adaptativa (Popescu et al. 2607.20519); LSTUT (de Berardinis et al. 2020, zenodo 4285350). Detalle y números en `notes/research/02_looped_transformers.md`.

**Datos:**
- PiJAMA: Edwards, Dixon y Benetos 2023, TISMIR, doi 10.5334/tismir.162; Zenodo 8354955.
- Aria-MIDI: Bradshaw y Colton 2025, arXiv 2504.15071; el modelo Aria es arXiv 2506.23869.
- Jazz Trio Database: Cheston et al., GitHub `HuwCheston/Jazz-Trio-Database` (v0.2).
- Transcriptores:
  - Kong et al. 2021, *High-resolution piano transcription with pedals by regressing onset and offset times*;
  - Hawthorne et al. 2018, *Onsets and Frames*;
  - aria-amt (EleutherAI).

Detalle en `notes/research/01_datos.md`.

**Tokenización y evaluación:**
- MidiTok: Fradet et al. 2021; symusic.
- Music Transformer: Huang et al. 2018 (aumentos).
- Lehmkuhl et al. 2025 (arXiv 2511.07268): preentrenar en Aria + FT completo; la PPL no sigue a los juicios humanos.
- HCDF: Harte, Sandler y Gasser 2006.
- mgeval: Yang y Lerch 2020.
- Frechet Music Distance: Retkowski et al. 2025.
- Bradley–Terry: `choix`.

Detalle en `notes/research/03_tokenizacion_eval_software.md`.

---

## 16. Registro de decisiones y revisión crítica

⟨se completa después de la revisión⟩
