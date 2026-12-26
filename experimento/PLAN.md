# Plan: Looped Transformer para generar piano jazz (simbólico)

Proyecto propio. Este documento es el **spec**: el diseño completo, con cada decisión justificada y las reglas para decidir sobre la marcha. Todavía no hay código. El plan de tareas para implementarlo está en [`docs/superpowers/plans/2026-12-10-jazz-looped.md`](docs/superpowers/plans/2026-12-10-jazz-looped.md); una sesión nueva de Claude Code en esta máquina arranca por ahí y vuelve acá para el *por qué*.

- Pedido original: [`docs/00_conversacion_origen.md`](docs/00_conversacion_origen.md).
- Investigación de apoyo, con fuentes: [`notes/research/`](notes/research/).
- Medición de la GPU: [`notes/bench_results_2026-12-10.jsonl`](notes/bench_results_2026-12-10.jsonl) (script `notes/bench_gpu_2026-12-10.py`).
- Revisión crítica (crítico ↔ planificador): [`notes/revision/`](notes/revision/); resumen en §16.

Versión: **v3, final**, después de tres rondas de crítica (de `notes/revision/01_critica_r1.md` a `06_respuesta_r3.md`; resumen de cambios en §16). Datos y tokenización integrados de `notes/research/01_datos.md` y `03_tokenizacion_eval_software.md`.

---

## 0. Resumen

Un modelo autoregresivo que genera **piano jazz solo como MIDI de interpretación** (notas con onset y duración en una grilla de 10 ms, con el pedal ya incorporado en las duraciones, y velocidad; no partitura) y un experimento controlado que responde si un **looped transformer** —prelude → núcleo con pesos compartidos aplicado *r* veces → coda, re-inyectando la entrada en cada vuelta— aporta algo frente a un GPT normal.

Cuatro brazos al mismo ancho (d = 768):
- **G8**: GPT de 8 capas, con los mismos parámetros que el looped.
- **G20**: GPT de 20 capas, con los mismos FLOPs.
- **L4**: looped 2 + 4×4 + 2, con r = 4 fijo.
- **Lr**: el mismo looped entrenado con profundidad aleatoria, para poder elegir r en inferencia.

Se preentrena con ~2 mil millones de tokens de Aria-MIDI (piano general transcrito), se hace fine-tuning y se evalúa en PiJAMA (piano jazz transcrito), con partición por álbum y control de fuga entre datasets. Además, se entrenan los mismos brazos **desde cero sólo con jazz** para probar la idea de que, con pocos datos, compartir pesos regulariza.

La métrica principal son los **bits por nota** en PiJAMA-test. Además: barrido de r en inferencia, **dónde "piensa más" el modelo** (¿donde hay movimiento tonal?) con controles de entropía, métricas de generación y una prueba de escucha. Presupuesto: **≈ 5 días de GPU** de esta laptop (≈ 120 h; ≈ 4 días con la opción rápida de §10), más ~3 días de implementación.

**Expectativa honesta** (literatura en texto, §3): a igual FLOPs el looped **pierde** algo de NLL (0,03–0,12 nats/token en estudios de 50–1000M parámetros). El resultado interesante, si aparece, está en (a) la comparación a igual parámetros, (b) el régimen de pocos datos, (c) el cómputo por token y (d) la profundidad elástica.

---

## 1. Qué se mantiene y qué cambia respecto de la conversación origen

| La conversación decía | Este plan | Por qué |
|---|---|---|
| ¿Piano solo, una línea sobre acordes o un combo? (la pregunta quedó sin contestar) | **Piano solo** | Es lo que hay en los datos: PiJAMA y Aria son piano solo. A confirmar con el usuario. |
| 5090 de escritorio: 32 GB, 209 TFLOPS bf16, ~80 efectivos | **5090 Laptop: 24 GB. Medido: 72 TFLOPS en matmul bf16 y 42–56 efectivos entrenando** | Medido el 10/12 (§2). Los tiempos son ~1,6–1,9× los de la charla. nvidia-powerd está activo y la GPU trabaja a 110–137 W. |
| REMI + BPE de MidiTok, con tokens de acorde | **MidiTok TSD con grilla de 10 ms: sin BPE, sin acordes ni compases, y con el pedal plegado en las duraciones en vez de tokens de pedal** (§5) | Los MIDIs de PiJAMA y Aria son **transcripciones de audio**: no hay compases ni pulso reales (el tempo es ficticio), así que Bar/Position de REMI serían ruido. No hay acordes anotados. BPE mezcla tipos de token y rompe el análisis por tipo (H5). TSD está medido sobre estos datos: 3,73 tokens/nota y 3 ms de error de onset. |
| PiJAMA tal como viene, con su split oficial | **PiJAMA-Kong recortado a la interpretación, con split por álbum y sin duplicados cruzados** (§4.3) | El split oficial no separa álbumes (155 de 157 álbumes de test están en train) y el efecto álbum es fuerte. El MIDI incluye aplausos. Hay duplicados internos. |
| Preentrenar con Aria y "sacar la parte de jazz" | **Aria pruned con audio ≥ 0,9, quitando todo archivo que sea una grabación de PiJAMA o JTD** (fingerprint, §4.5) | **Hay fuga real.** El 3,3 % de una muestra de Aria-jazz son grabaciones de PiJAMA, algunas del test oficial; con "Tatum" es 1 de cada 3. Los metadatos no alcanzan para encontrarlas. |
| Fine-tuning con PiJAMA **y Weimar** | **Sólo piano: PiJAMA** para entrenar; Jazz Trio Database como test fuera de distribución | Weimar son solos monofónicos de vientos (sólo 6 de piano): otro dominio y otra representación. Queda como extensión (§14). |
| % de notas del acorde en tiempos fuertes | **Métricas sin grilla** (§8): bits por nota por tipo, HCDF, perfiles de clase de altura, IOI, densidad, polifonía y repetición. Acordes estimados con plantillas, sólo como métrica exploratoria | Sin pulso ni acordes anotados, esa métrica no se puede calcular de forma confiable. |
| Las notas guía (3.ª y 7.ª) como "resultado publicable" | **Análisis exploratorio** con acordes estimados (§8.3) | Sin acordes anotados, la 3.ª y la 7.ª sólo se pueden definir respecto de un acorde estimado por plantillas. |
| GPT de 100M como baseline + looped de 8 capas únicas (~57M), r=4 → 20 efectivas | **El mismo espíritu**: G8 (57M), G20 (142M) y L4 (58M, 20 efectivas) a d=768, más Lr | Es el trío iso-parámetros / iso-FLOPs que pide la literatura; Lr agrega la profundidad elástica. |
| r aleatorio uniforme 1–8 y backprop truncado a 8 | **r = 1 + Poisson-lognormal (media 4, tope 12, como Huginn), con BPTT completo hasta r = 8** | Truncar el backprop empeora a igual cómputo (*Truncate or Not?*, ~600 corridas), y en Parcae (App. I) subir la profundidad del backprop mejora en forma monótona. Con r ≤ 8 el BPTT completo entra en memoria (medido: 19 GB, §6.5). |
| RMSNorm a la salida de cada vuelta | **Igual.** Todos los brazos usan pre-norm + QK-norm. El looped agrega la RMSNorm de la entrada inyectada, h₀ = e, el adaptador inicializado como identidad sobre e y una RMSNorm del estado al final de cada vuelta (§6.1, §6.3) | Es la receta de Schwethelm et al. (App. C.1), que usan nuestra misma geometría (2 + 16/r×r + 2); la norma de la entrada inyectada viene de Parcae. v1 usaba el sandwich de Huginn en todos los brazos, pero ese bloque normaliza el stream residual y podía perjudicar a G20, el denominador de ρ (crítica C13). Con h₀ = e los barridos de r son deterministas. |
| Halting adaptativo | **Salida post-hoc por KL entre iteraciones**, sin compuerta entrenada, validada con decodificación adaptativa real (§8.3) | Alcanza para la pregunta y no agrega un componente entrenable que confunda la comparación. La compuerta de Ouro no ahorra cómputo en su código publicado. |
| "1–2 semanas" | ≈ 5 días de GPU (≈ 120 h; 4 días con la opción rápida) + ~3 días de implementación | §10. |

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
| Disco | **42 GB libres** de 197 GB (10/12). `~/dlviz/ijepa-sphere/data` ocupa 34 GB | Ajustado: presupuesto en §4.7. Liberar espacio de otros proyectos lo decide el usuario. |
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

**Bloque real** (medido por el crítico; detalle en `notes/revision/01_critica_r1.md`): sandwich con 4 RMSNorm, QK-norm, RoPE, SwiGLU 2048, vocabulario 676 y embedding atado; compilación regional, micro-batch 8 × 2048, 6–8 pasos con la GPU fría. El bloque de v2 (pre-norm, §6.1) tiene menos normas y debería rendir un poco más.

| Configuración | tok/s | TFLOPS efectivos | Memoria pico |
|---|---|---|---|
| G8, compilado | 109.930 | 46,0 | 5,1 GB |
| G20, compilado | 45.041 | 46,9 | 12,5 GB |
| L4, compilado | 46.258 | 49,4 | 11,0 GB |
| Lr r = 8 / r = 12, compilado | 25.476 / 22.395 | 49,1 / 49,6 | 19,0 GB |
| G20 / L4, **eager** | 28.356 / 24.120 | 29,5 / 25,8 | 19,3 / 21,5 GB |
| Lr r = 12, eager | OOM | — | — |

- Con el bloque real, el supuesto de 43 TFLOPS deja un margen del 7–15 %.
- **Sin compilar**, G20 tarda un 59 % más y L4 un 92 % más, y Lr a r = 12 no entra en memoria. Por eso el plan B si falla la compilación no es "eager", sino checkpointing por iteración + micro-batch 4 + D = 1B (§11).
- La compilación regional anduvo incluso sin `CC`, porque el stub de Triton ya estaba en caché. Igual se usa el wrapper zig (§13).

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
| H1 | ¿Iterar sirve a igual parámetros? | L4 vs G8 | bpn(L4) < bpn(G8) en PRE y en FT | Si L4 ≈ G8, la recurrencia no agrega capacidad útil en música. Si al final de PRE se dispara el criterio de recurrencia (§7.6), se reporta como "el looped no usó la recurrencia", no como "iterar no sirve en música". |
| H2 | ¿Cuánto cuesta compartir pesos a igual cómputo, comparado con texto? | L4 vs G20 | Se reporta ρ con IC y se lee contra la **referencia preregistrada ρ_texto ≈ 0,43 [0,36; 0,53]** (abajo): IC por encima de 0,53 → el looped rinde más en música que en texto; por debajo de 0,36 → rinde menos; superpuesto con la banda → como en texto | ρ ≥ 1: compartir no cuesta nada en música. ρ ≈ 0: el looped no aprovecha la profundidad. |
| H3 | ¿Con pocos datos, compartir pesos regulariza? | L4 vs G20, SCR contra FT | Diferencia en diferencias: con Δ_reg = bpn(L4) − bpn(G20) en cada régimen, **Δ_SCR < Δ_FT** (§8.2). Existe aunque G20 pierda contra G8 en SCR. Descriptivo: brecha train–val y ρ_SCR | Si no, la ventaja paramétrica no se traduce en generalización con ~21M tokens de jazz (también es un resultado). |
| H4 | ¿Profundidad elástica? | Lr-FT (3 semillas, bits promediados) con r ∈ {1, 2, 3, 4, 5, 6, 8, 12} (16 y 24, descriptivos) | bpn(r=4) < bpn(r=1), y para todo r ∈ [6, 12] la cota superior del IC de [bpn(r) − bpn_mín]/bpn_mín queda < 0,5 %, con bpn_mín el mínimo sobre r ≤ 12. L4 evaluado fuera de r = 4 empeora (descriptivo) | Si empeora para r > 8, no extrapola: se reporta el r óptimo. |
| H5 | ¿Dónde "piensa más"? | Lr-FT (semilla 0), profundidad de salida por token | Al predecir la altura de las notas que caen en **movimiento tonal** (HCDF alto), la profundidad de salida es mayor, con los controles de §8.3. Exige tres cosas: que HCDF reproduzca en JTD su validación por contraste; un coeficiente estandarizado ≥ 0,05 con p < 0,05 por wild cluster bootstrap por álbum; y que supere a los placebos con HCDF desplazado (p ≤ 0,05). Lo que habla de acordes (fin de acorde, nota del acorde, notas guía) es exploratorio. **Pendiente de decisión del usuario:** confirmatoria así (recomendado) o entera exploratoria (§16) | Si la entropía lo explica todo, "pensar más" es incertidumbre genérica, no estructura musical. Si HCDF no reproduce la validación, H5 es "no interpretable". |
| H6 (descriptiva) | ¿Se nota al generar? | G20, L4, Lr@4 y Lr@r* vs reales | Sin hipótesis direccional: métricas de generación con IC | Si el looped genera peor (por ejemplo, más repeticiones), se reporta. |

**Referencia de texto para H2.** La ley de Schwethelm et al. es L = E + A(N_once + r^φ·N_rec)^−α, con φ = 0,459 [0,41; 0,53]. Con ella, L4 equivale a N_eff = 4 + 4^φ·4 ≈ 11,6 capas distintas, y ρ = (8^−α − 11,6^−α)/(8^−α − 20^−α) da 0,40–0,46 con el φ central y 0,36–0,53 recorriendo el IC de φ y α ∈ [0,1; 0,5] (cálculo del crítico, verificado). Es una referencia aproximada: la ley se ajustó en texto y con otro optimizador (MuonH).

**Dónde se mide cada afirmación:**
- PRE (H0, H1 y ρ en PRE): **Aria-test** (§4.6), después del preregistro. Aria-val sólo elige la LR y hace de compuerta en la Fase 4.
- FT y SCR (H0–H4): **PiJAMA-test**, con la robustez del test con título disjunto (§8.2).
- H5: PiJAMA-test, con τ calibrado en PiJAMA-val.
- Fuera de distribución: JTD, descriptivo.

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

**Composición (no grabación).** Entre el 26 y el 28 % de los temas de test (70–76 de 269, según cómo se normalicen los títulos; el código de particiones fija la normalización) comparte título con alguno de train: son estándares como "Body and Soul". No es fuga de grabaciones, pero favorece a los modelos que memorizan más, y G20 tiene 2,5× parámetros. Por eso H1–H3 también se reportan sobre el **subconjunto de test con título disjunto** (~195 temas), como análisis secundario preregistrado.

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

**Held-out de Aria:** el 0,5 % de los archivos del pool, elegidos por hash del file_id, que no entra en PRE: ~3k archivos y ~20M tokens.
1. **Deduplicación contra train.** Aria deduplica sólo por metadatos de composición y pruned admite hasta 10 archivos por obra, así que la misma grabación puede estar subida dos veces. Se arma un índice de fingerprint (§4.5) con los archivos held-out y se consulta todo el pool de train (~5 min con 16 procesos). Cada held-out guarda su score máximo contra train (`heldout_score`).
   - Con score ≥ **0,5** se toma como la misma grabación y se descarta (`heldout_dup`; no vuelve a train). El crítico lo midió con 300 MIDIs de Aria contra copias perturbadas (ronda 3): la misma grabación con ruido leve de transcripción da mediana 0,69 (95 % ≥ 0,5), y otra interpretación con las mismas notas y rubato, 0,19–0,24 (1–3 % ≥ 0,5). Pero con ruido moderado o con ±2–4 % de velocidad, parte de los duplicados queda por debajo de 0,5, así que el tramo [0,3; 0,5) mezcla las dos cosas. Cuánto difieren dos subidas transcritas con aria-amt no está medido.
   - **No** se descarta con 0,08. Ese umbral también marca otras interpretaciones de la misma obra (0,16–0,29 en la calibración), y Aria-test pasaría a ser "obras sin hermanas en train", una población distinta de P-all (crítica N4).
   - Se reportan el histograma de `heldout_score` y la fracción descartada por género. Si más del 2 % del held-out cae en [0,3; 0,5) (el crítico estima ≈ 2,7 %), `leakage.md` lo anota y el umbral **se mantiene** en 0,5: la mezcla la cubre la regla de robustez con el subconjunto < 0,08 (§8.2).
2. **Aria-val:** los primeros archivos por hash hasta juntar 2M tokens. Sirve para la validación periódica y para elegir la LR.
3. **Aria-test:** el resto (~15M tokens). Mide las afirmaciones de PRE y sólo se usa después del preregistro (§8.2). Evaluarlo entero cuesta minutos. El subconjunto con `heldout_score` < 0,08, sin obra hermana ni duplicado probable en train, es la robustez de PRE (§8.2) y se reporta con su tamaño. Si Aria-test queda con < 5M tokens, el held-out sube al 1 %.

### 4.7 Almacenamiento y disco

- **PRE:** el tarball se lee en streaming y se tokeniza directo a:
  - un memmap plano `uint16` (`tokens.bin`);
  - `offsets.npy` (int64);
  - `pieces.parquet`: fuente, file_id, segmento, género, audio_score, segundos, número de notas y score de fuga.

  Los subconjuntos son máscaras sobre `offsets`, sin re-tokenizar.
- **PiJAMA y JTD:** se guardan como **notas** (no tokens), para aplicar aumentos y tokenizar al vuelo en FT/SCR (§5.4). También se guarda una versión tokenizada sin aumentos para la evaluación.

| Ítem | Tamaño |
|---|---|
| Tarball de Aria pruned: se borra al pasar los criterios de salida de la Fase 1 (si hay que reconstruir, se vuelve a bajar) | 5,4 GB, sólo durante la Fase 1 |
| Tokens de PRE (sólo archivos con audio_score ≥ 0,9; los de fuga quedan, marcados en `pieces.parquet`) | 8–9,5 GB |
| PiJAMA + JTD (MIDI, notas y tokens) | < 0,3 GB |
| Venv del proyecto (hereda torch, §13) | ~1 GB |
| Checkpoints, con la retención de abajo | ≤ 10 GB permanentes + ≤ 5 GB transitorios |
| SoundFont + fluidsynth (escucha) | ~0,4 GB |
| CLaMP 2 para FMD (opcional) | 4,5 GB |
| **Pico** | **≈ 25 GB en la Fase 5, de 42 libres (≈ 16 GB en la Fase 1)** |

**Tamaño de un checkpoint:** completo (pesos fp32 + Adam), 0,69–0,70 GB para G8, L4 y Lr y 1,70 GB para G20; sólo pesos, 0,23 y 0,57 GB en fp32 y 0,12 y 0,28 GB en bf16.

**Retención** (la aplica `train()` y la completa `scripts/cleanup.py`):
- `last.pt` (completo, rotativo) se borra al marcar la corrida DONE.
- `final.pt` de PRE se guarda en fp32, sólo pesos, porque arranca el FT. El resto de los `final.pt` y `best.pt` (barrido, FT y SCR), en bf16, sólo pesos.
- `decay_start.pt` completo, sólo en PRE: permite extender D sin reentrenar.
- En FT y SCR, el estado completo del tramo constante se sobrescribe en cada punto de rama y se borra al terminar. De las ramas queda sólo la mejor, en bf16.
- Los checkpoints del barrido se borran después de `select_lr`; los de los configs de FT y SCR no elegidos, después de `select_ft`.

**Regla de disco:** toda escritura grande (corpus, checkpoints) aborta si quedan < 10 GB libres. `df -h` y `cleanup.py` van en el runbook entre fases. No se borra nada fuera de `~/jazz-looped` sin preguntar.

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
2. Se elige el tipo de ventana:
   - **inicio** (5 %): k = 0;
   - **final** (5 %): la ventana termina en `EOS` (paso 6);
   - **interior** (90 %): k ~ U{0, …, máx(0, n − 560)}.

   Sin las dos primeras, P(k = 0) ≈ 0,05 %: el modelo de SCR casi nunca vería qué sigue a `BOS` ni aprendería a predecir `EOS`, que la evaluación sí puntúa (crítica C19).
3. Se toman las notas [k, k + 800) (en la ventana final, [máx(0, n − 800), n)) y se desplazan para que la primera quede en t = 0.
4. Se aumentan y se tokenizan.
5. Si k = 0 se antepone `BOS`, y si se llegó al final de la pieza se agrega `EOS`.
6. Se corta a 2049 tokens (entrada + objetivo). En la ventana final se conserva la **cola**, que puede empezar a mitad de una nota, como pasa en PRE; en las otras, la cabeza. Si falta, se rellena con `PAD`, que no entra en la pérdida.
7. **Determinismo:** la muestra i del paso s usa un RNG sembrado con (semilla de la corrida, s·64 + i). Así la reanudación de FT y SCR es exacta, igual que en PRE, y todos los brazos ven las mismas ventanas con los mismos aumentos.

El costo es de ~5 ms de CPU por ventana: con 8 workers sobra.

### 5.5 Validación del tokenizador (tests, Fase 1)

- **Ida y vuelta exacta:** en todas las piezas de PiJAMA y JTD y en 1.000 de Aria (`scripts/validate_tokenizer.py`), `decode(encode(notas_q))` tiene que devolver exactamente `notas_q`: onset en ticks, altura, bin de velocidad y bin de duración, donde `notas_q` son las notas ya cuantizadas a la grilla de TSD.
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

- **Pre-norm:** x̂ = x + Attn(n₁x); x′ = x̂ + MLP(n₂x̂). RMSNorm con peso aprendible, eps = 1e-6.
- **Atención:** 12 cabezas × 64, RoPE (θ = 10.000), **QK-norm** (RMSNorm por cabeza sobre q y k), SDPA causal (flash), sin bias. Dropout 0 en PRE.
- **MLP:** SwiGLU con capa oculta de 2048 (= 8d/3); 3 matrices sin bias.
- **Embedding** atado a la cabeza de salida y escalado por √d (Huginn); RMSNorm final antes de la cabeza.
- **Inicialización** (Huginn): matrices N(0, 2/(5d)); proyecciones de salida de atención y MLP N(0, 1/(5·d·l)), con l = profundidad efectiva del brazo (G8: 8; G20, L4 y Lr: 20).
- **Parámetros por capa** (d = 768): atención 4d² = 2,36M; SwiGLU 3·d·2048 = 4,72M; total 7,08M.

**Por qué este bloque, y el mismo para todos:** así la única variable entre brazos es la estructura de profundidad y el compartir pesos. El looped agrega sólo su maquinaria de recurrencia (§6.3).
- Pre-norm + QK-norm es la receta estándar y fuerte para un GPT. Los baselines tienen que ser fuertes: un G20 debilitado achica el denominador de ρ y favorece al looped en H2.
- v1 usaba el sandwich de Huginn en todos los brazos. Ese bloque normaliza el propio stream residual después de cada subcapa, al estilo post-LN, y eso pesa más cuanto más profunda es la red (Xiong et al. 2020): si perjudicaba a alguien, era a G20 (crítica C13). Además, en Parcae (tabla 2) la línea de base estilo Huginn, con pre y post norm, sólo convergió con una de cinco LR.
- Para el looped, la receta de Schwethelm et al. (App. C.1) es justamente pre-norm dentro de los bloques más una RMSNorm al final de cada iteración, en nuestra misma geometría.
- El riesgo es el Bad Run 2 de Huginn: con pre-norm, su modelo ignoró la recurrencia. Lo cubren el criterio con umbral de §7.6 y dos planes B preregistrados (§11).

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
  - h₀ = e y h_i = n_h(Core(A([e ‖ h_{i−1}]))), con A: Linear(2d → d) sin bias y n_h una RMSNorm propia.
  - **A se inicializa como [I ‖ 0]**: la identidad multiplica a e y el bloque del estado arranca en cero, "para que u(0) ≈ e".
  - n_h es la RMSNorm "al final de cada iteración" de Schwethelm: el adaptador siempre recibe dos entradas normalizadas, e y h_{i−1}.
  - Con h₀ = e no hay ruido en el estado inicial y los barridos de r son deterministas. Huginn usa h₀ aleatorio; 2610.23036 reporta que eso da resultados "mixtos o negativos", y en Schwethelm (App. C.2) arrancar con ruido es 0,011 nats peor.
- **Riesgo de esta inicialización:** al arrancar, el modelo ignora el estado: cada vuelta recibe e y da lo mismo para cualquier r. El gradiente sobre el bloque del estado no es cero, así que aprende a usarlo, y a Schwethelm le funcionó. Igual se vigila con un criterio preregistrado (§7.6): si al final del barrido el looped ignora la recurrencia, se pasa a la receta de Huginn en el núcleo, con sandwich, adaptador con inicialización aleatoria y LR más baja (§11). Una salvedad: la receta de Schwethelm se probó con MuonH, y acá se usa AdamW.
- **Salida:** logits = Head(n_f(Coda(h_r))).
- **Lectura intermedia** (sólo para evaluación y análisis): logits_i = Head(n_f(Coda(h_i))) para i = 1…r. Tiene sentido en Lr porque la coda aprende a leer estados de cualquier profundidad.
- **Pérdida:** sólo en la última iteración (Huginn, Parcae, Kolokolov). Las pérdidas de salida temprana quedan como extensión (§14).
- **Muestreo de r (Lr):** τ ~ N(ln 3 − σ²/2, σ) con σ = 0,5; r = 1 + Poisson(e^τ), recortado a 12. Simulado: media 3,98; P(r=1) = 0,10; P(r>8) = 0,05; P(r) = 0,10 / 0,19 / 0,20 / 0,17 / 0,12 / 0,08 / 0,05 / 0,03 / 0,02 / 0,01 / 0,01 / 0,01 para r = 1…12.
  - Se toma un r por micro-batch, muestreado fuera del código compilado con un RNG propio sembrado.
  - El sampler de Huginn deja la mayoría de los r cerca de la media y una cola que expone al modelo a desenrollados largos.
- **Backprop:** completo si r ≤ 8. Si r > 8, las primeras r − 8 iteraciones corren en `torch.no_grad()`.
- **L4:** r = 4 fijo, BPTT completo.
- **Compilación:** `torch.compile` por bloque (compilación regional); el bucle sobre r queda en Python. Así no hay una recompilación por cada valor de r (Dynamo especializa los enteros y, pasado el límite de 8 recompilaciones, cae a eager).
- **Plan B ante divergencia:** primero corre la regla simétrica de §7.6 (reiniciar con la mitad de la LR). Si L4 o Lr divergen aun con la LR más baja de su grilla, se usa la inyección restringida de Parcae (h ← Āh + B̄e, con Ā = exp(Δ⊙A) diagonal y radio espectral < 1), igual en L4 y Lr, y se documenta.
- **Caché KV en generación:** cada iteración i del núcleo tiene su propia caché por capa. Con r fijo se reservan sólo r × 4 cachés, y cada token llena las de todas sus iteraciones. Con salida adaptativa (batch 1) se reservan r_max × 4: un token que sale en e_t < r_max deja vacías las cachés de las iteraciones más profundas, y los tokens siguientes atienden, en la iteración i, a la caché más profunda disponible ≤ i de cada posición previa. Es la política "deepest available" de Huginn (§8.3). En modo adaptativo, la lectura de prueba por la coda **sobrescribe** la posición t de su caché en cada iteración. **Tamaño:** K + V en bf16 ocupan 6 MiB por capa y por secuencia de 2048, o sea 120 MB por secuencia para G20 o para el looped a r = 4. Por eso la generación va en lotes de ≤ 32 secuencias (§8.4).

### 6.4 Contabilidad (se reporta siempre, por brazo)

Lo pide la revisión de looped transformers (2611.35712): "lo que no se reporta no debe suponerse igualado".
- Parámetros almacenados, con y sin embeddings y adaptador.
- Parámetros efectivos por token (únicos + r·núcleo).
- Tokens de entrenamiento.
- FLOPs de entrenamiento.
- FLOPs de inferencia por token al r evaluado.
- tok/s, memoria pico y horas de GPU reales.

### 6.5 Memoria

Se usa micro-batch 8 × 2048 en todos los brazos. Medido con el bloque real (§2): G8 5,1 GB, L4 11,0 GB, G20 12,5 GB y **Lr con r = 8–12, 19,0 GB**, a ~5 GB del límite. La Fase 0 vuelve a medir con `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` y con la validación en el mismo proceso, que es como corre de verdad.

Si no entra, dos salidas:
- micro-batch 4 con acumulación 16 (el batch global no cambia);
- activation checkpointing por iteración, guardando sólo h_i (~25 MB por iteración).

---

## 7. Entrenamiento

### 7.1 Común a todo

- **Optimizador:** AdamW con β = (0,9; 0,95), ε = 1e-8, weight decay 0,1 sólo en matrices (no en normas ni en el embedding), clip de norma global 1,0, versión fusionada.
- **Precisión:** bf16 autocast; pesos y estados en fp32; pérdida en fp32.
- **Batch global:** 64 secuencias × 2048 = 131.072 tokens (micro-batch 8 × acumulación 8).
- **Orden de datos idéntico entre brazos** en PRE, FT y SCR: el mismo sampler y la misma semilla dan los mismos lotes en el mismo orden (variables aleatorias comunes). Esto reduce el ruido de las comparaciones.
- **Semilla del modelo:** 0, salvo en las réplicas (G8-s1 en §7.3 y las semillas 1–2 de FT y SCR).
- **Checkpoints:** cada 1.000 pasos, un `last.pt` completo y rotativo. La reanudación es exacta: RNGs, posición del sampler y optimizador. La retención está en §4.7.
- **Lr se valida y se elige siempre a r = 4**, la media de entrenamiento: LR, rama y config de FT y SCR (crítica C12).
- **Validación durante el entrenamiento:** ventanas de 2048 **sin solapamiento**, que son baratas. La evaluación con paso 1024 de §8.1 queda para el final de cada rama (§7.4) y para el test.

**PRE y barrido:**
- **Schedule WSD:** warmup lineal de 1.000 pasos (150 en el barrido), meseta constante y decaimiento lineal a 0 en el último 20 % de los pasos. WSD en vez de coseno porque el checkpoint de inicio del decaimiento permite extender o acortar el presupuesto sin reentrenar si la Fase 0 cambia las cuentas.
- **Validación cada 500 pasos:**
  - bpn en Aria-val (2M tokens fijos, §4.6); Lr a r = 4;
  - cada 4 evaluaciones, además: L4 y Lr a r = 1 y r = 8 (monitor de §7.6), y bpn en PiJAMA-val zero-shot, sólo para seguir la transferencia.

  Cuesta ≈ 2 % del tiempo de entrenamiento (≈ 2,5 % en Lr) y está incluido en la tabla de §10.
- **Muestreo en PRE:**
  1. Las piezas de P-all se permutan con una semilla fija y se concatenan en un flujo virtual, con `BOS…EOS` por pieza.
  2. El flujo se corta en ventanas consecutivas de 2049 tokens con paso 2048, así que cada token es objetivo una sola vez.
  3. Las ventanas se barajan con una semilla fija y se toman las primeras D/2048.
  4. Las ventanas pueden cruzar el límite entre piezas, como es estándar en LMs.

  El flujo no se materializa: con la suma acumulada de largos en el orden permutado y `searchsorted`, cada ventana se arma con 1–3 slices del memmap.

### 7.2 Barrido de LR (Fase 3)

- **Presupuesto:** 200M tokens (1.526 pasos) con el mismo batch.
- **Grillas de 4 puntos que se solapan** (factor ×2):

  | Brazo | LRs |
  |---|---|
  | G8 | {4e-4, 8e-4, 1,6e-3, 3,2e-3} |
  | G20 | {2e-4, 4e-4, 8e-4, 1,6e-3} |
  | L4 y Lr | {1e-4, 2e-4, 4e-4, 8e-4} |

  Los looped empiezan más abajo por dos antecedentes:
  - Parcae: su baseline estilo Huginn sólo convergió con 2e-4.
  - Ouro: los modelos recurrentes "necesitan LR más chicas".

  Pero la evidencia es mixta: con MuonH, Schwethelm et al. (App. E) encuentran que looped y no-looped comparten el óptimo. Por eso las grillas se solapan en {4e-4, 8e-4}: si el óptimo del looped está ahí, no queda penalizado por construcción.
- **Elección:** por bpn en Aria-val al final de la corrida (Lr a r = 4).
- **Regla de borde iterada:** si el mejor valor está en un borde, se agrega el valor siguiente en esa dirección, hasta 2 veces o hasta que el vecino diverja. `select_lr.py` sale con código 2 y escribe el config que falta (runbook).
- El procedimiento es el mismo para todos los brazos: la LR es un hiperparámetro por brazo, no una ventaja de uno.
- **Chequeo de recurrencia** al final del barrido, a la LR elegida, con el criterio de §7.6. Si falla, se aplica el plan B de §11 y se repite el barrido de L4 y Lr.
- Después de elegir, los checkpoints del barrido se borran (§4.7).

### 7.3 Preentrenamiento (PRE, Fase 4)

- D tokens con la LR elegida para cada brazo.
- **Regla para D:** el mayor D ∈ {1B, 1,5B, 2B} tal que los 4 brazos, **validación incluida**, entren en ≤ 50 h según el throughput medido en la Fase 0. Con lo medido: **D = 2B (≈ 47 h)**.
- **Orden de corrida:** G8 (es corta y valida el pipeline largo), L4, G20, Lr y G8-s1.
- **G8-s1** (≈ 5,5 h): G8 con semilla de modelo 1, mismos datos y misma LR. Con su FT (§7.4) da un chequeo de cordura del ruido de PRE, que las semillas de FT no miden (§8.2). Se usa G8 porque es el brazo más barato.

### 7.4 Fine-tuning en jazz (FT, Fase 5)

**Protocolo de ramas (también en SCR).** v1 usaba early stopping sobre un decaimiento lineal largo. Eso mezcla "mejor época" con "cuánto se recoció cada brazo": el brazo que sobreajusta antes se detiene con la LR todavía alta (en FT, con el 81 % del pico si para en la época 2, contra el 54 % si para en la 4), y esa diferencia se suma a la de arquitectura (crítica C1). Buena parte de la ganancia llega en el enfriamiento (Hägele et al. 2024, arXiv 2405.18392, §3). v2 elige entre puntos finales **todos recocidos**:
1. Warmup lineal y después LR constante.
2. En cada **punto de rama** b se guarda el estado completo y se corre una **rama** que decae linealmente a 0 en 0,2·b pasos.
3. Al final de la rama se evalúa en PiJAMA-val (paso 1024, §8.1). Si es la mejor hasta ahí, se guarda en bf16. Después se restaura el estado de b y sigue el tramo constante.
4. **Parada:** el tramo constante se corta en cuanto una rama da peor que la mejor anterior por **más de 0,2 %**, la misma tolerancia que r* (§8.1). Así, una diferencia de ruido entre dos ramas cercanas al óptimo no corta antes de tiempo. Se reporta la dispersión, entre semillas, de la rama elegida.
5. El checkpoint elegido es el final de la mejor rama. Se reportan los tokens vistos hasta él.

**FT:**
- **Punto de partida:** el checkpoint final de PRE de cada brazo.
- **Datos:** sólo PiJAMA-train, con los aumentos y el muestreo de §5.4 (~21M tokens por época; 160 pasos de 131k tokens). El jazz de Aria ya está en PRE. Sumarlo al FT mezclaría dos dominios en el régimen que se compara con SCR.
- **Schedule:** warmup de 100 pasos y ramas en las épocas {1, 2, 4}. Cubren horizontes de 1,2, 2,4 y 4,8 épocas; como mucho son 5,4 épocas por config.
- **Grilla por brazo** (semilla 0): LR pico ∈ {0,1; 0,3} × la LR de PRE del brazo, por dropout ∈ {0; 0,1}. El eje de dropout se mantiene porque un G20 poco regularizado achicaría el denominador de ρ y favorecería al looped.
- **Semillas:** elegido el mejor config de cada brazo en val, se corren las semillas 1 y 2 con el mismo protocolo, cada una con su propia elección de rama. La semilla fija el orden de datos, los aumentos y el dropout.
- **G8-s1:** se afina con el config elegido para G8 y la semilla de FT 0.
- **Lr** mantiene el muestreo de r durante el FT (si no, pierde la elasticidad). **L4** sigue con r = 4.

### 7.5 Desde cero sólo con jazz (SCR, Fase 5)

- Los mismos brazos con inicialización aleatoria, entrenados en PiJAMA-train con los aumentos de §5.4.
- **Schedule:** warmup de 200 pasos y ramas en las épocas {2, 4, 8, 16} (§7.4): horizontes de 2,4 a 19,2 épocas.
- **G20 y L4**, los brazos de H3: grilla LR ∈ {1×; 0,5×} la LR de PRE del brazo, por dropout ∈ {0,1; 0,3}, con semilla 0.
  - La LR de PRE se eligió para 2B tokens sin repetir datos. Con ~21M tokens y hasta 20 épocas, el óptimo puede moverse distinto en cada brazo.
  - El dropout entra porque H3 es justamente sobre sobreajuste: G20 tiene que poder regularizarse con lo que mejor le sirva.
- **Semillas 1 y 2 de G20 y L4, siempre**, con el config elegido. Su desvío es la vara del ruido de SCR, que es mayor que el de FT porque cambia la inicialización.
- **G8 y Lr:** un solo config (LR de PRE, dropout 0,1), semilla 0. Son descriptivos (ρ_SCR y Lr en SCR).
- **Brecha train–val:** al final de cada rama, bpn sobre un subconjunto fijo de 2M tokens de PiJAMA-train, sin aumentos ni dropout.

**Enmienda del 2026-12-22: SCR-32.** Se decidió después de ver PiJAMA-val y antes del preregistro y de cualquier evaluación en test.
- **Motivo:** en los 4 brazos, la rama elegida de SCR fue la última (época 16), así que el horizonte quedó corto. L4 seguía mejorando más rápido: de la época 8 a la 16 bajó de 13,37 a 12,60 en val (semilla 0), contra 12,86 a 12,47 de G20. H3 comparaba así un brazo poco entrenado con otro casi terminado.
- **Qué se corre:** `scr32_L4_s{0,1,2}` y `scr32_G20_s{0,1,2}`, desde cero, con el config ya elegido en `scr_choice.json` y ramas en las épocas {2, 4, 8, 16, 32}. La regla de parada y la elección de rama no cambian.
- **Qué decide:** H3 se decide con SCR-32. El mismo criterio con las corridas de 16 épocas se reporta siempre al lado. Si las dos lecturas difieren, se reporta que H3 depende del horizonte de entrenamiento.
- **Lo que se sabía al decidir:** en val, a 16 épocas, Δ_SCR − Δ_FT ≈ −0,007, con signos mezclados en las 9 combinaciones: H3 no se cumpliría. La extensión puede favorecer a L4, y así se declara.
- **Límites:** LR y dropout se eligieron a 16 épocas y no se vuelven a elegir. El dropout de G20 (0,3) quedó en el borde de su grilla. FT no se extiende. G8 y Lr no se extienden, así que ρ_SCR sigue siendo a 16 épocas.
- **No hay más extensiones:** si a 32 épocas la mejor rama vuelve a ser la última, se reporta como no saturado.

### 7.6 Monitores, divergencia y recurrencia (en todas las corridas)

- **Siempre:** pérdida, bpn de val, LR, norma del gradiente, tok/s, y potencia, clock y temperatura (nvidia-smi cada 30 s, a un log).
- **Looped:**
  - ‖h_i‖ medio por iteración, antes de n_h.
  - Similitud coseno media entre los estados de distintos tokens. Si tiende a 1 hay colapso (Bad Run 1 de Huginn).
  - bpn de val a r = 1, 4 y 8 (§7.1). Si dan igual, el modelo ignora la recurrencia (Bad Run 2 de Huginn).
  - ‖W_h‖_F / ‖W_e‖_F del adaptador, **sólo descriptivo**. Arranca en 0 (§6.3), pero con AdamW crece ≈ 1.000·lr aunque el gradiente sobre W_h sea ruido puro: con lr = 2e-4 llega a ≈ 0,2 al final del barrido sin que el modelo use el estado (crítica N1, simulado y verificado a mano). No sirve como criterio.
- **Criterio de "ignora la recurrencia"** (preregistrado): bpn(r=1) − bpn(r=4) < 1 % de bpn(r=4), en L4 o en Lr. Es el diagnóstico de Huginn para su Bad Run 2, que tenía la misma perplejidad a r = 1 y a r = 32. Se aplica en tres momentos:
  - **al final del barrido**, a la LR elegida: si se dispara, se aplica el plan B de §11;
  - **durante PRE**, como aviso pasivo: si se cumple en dos evaluaciones lentas seguidas después del 25 % de los tokens, la corrida escribe `ALERT_NORECUR` y sigue. El usuario lo ve en la mirada diaria y decide si la corta;
  - **al final de PRE**, sobre Aria-val, como regla de interpretación (`aggregate.py --phase pre` lo escribe en `results/recurrence_pre.json`; el preregistro y la agregación final lo aplican solos): si se dispara, H1 y H2 se reportan como "el looped no usó la recurrencia", no como "iterar no sirve en música", y H4 y H5 pasan a "no interpretables" para ese brazo.
- **Regla de divergencia, simétrica para los 4 brazos:**
  - **Disparadores** (fuera del warmup): NaN o Inf en la pérdida (`DIVERGED`), o un pico, con la pérdida por encima de 2× su EMA (vida media de 100 pasos), tras el cual la EMA no vuelve a ≤ 1,1× su valor previo al pico en 500 pasos (`SPIKE`). Las dos cortan la corrida con código 3.
  - **Acción en PRE:** reiniciar desde cero con la mitad de la LR (el valor inferior siguiente de la grilla) y reportarlo.
  - **En el barrido**, una LR que diverge es un punto fallido de la grilla. **En FT y SCR**, un config que diverge queda fuera de la selección; si diverge una semilla 1–2, se reinicia con la mitad de la LR.
  - `run_queue` encola el reinicio sola, escribe `runs/<corrida>/ALERT` y sigue con la cola. No hay monitoreo activo: alcanza con una mirada diaria opcional a `queues/*.log`.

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
  - **PiJAMA-test con título disjunto** (~195 temas), secundario y preregistrado (§4.3).
  - **JTD**, fuera de distribución: solos de piano de trío, separados de la mezcla y más densos (13,3 notas/s). Sólo se evalúan los extractos sin match de fingerprint con PiJAMA-train. Mide si el orden entre brazos se mantiene en otro dominio de jazz.
  - **Aria-test** (~15M tokens, §4.6), sólo para los modelos PRE: ahí se miden H0 y H1 en PRE. Aria-val sólo sirve para elegir.
- **Profundidades evaluadas:**
  - Lr: r ∈ {1, 2, 3, 4, 5, 6, 8, 12, 16, 24}. 16 y 24 están fuera de lo entrenado (tope 12) y son descriptivos;
  - L4: r ∈ {2, 3, 4, 5, 6, 8}, como contraste;
  - G8 y G20 no tienen r.
- **r\*** (preregistrado): el menor r ≤ 12 cuyo bpn en PiJAMA-val (Lr-FT, semilla 0) queda a ≤ 0,2 % del mínimo sobre r ∈ {1, …, 12}. Así no sale 16 o 24 por ruido, y la generación con Lr@r* no se encarece.
- **Pisos triviales** para chequear la cordura: unigrama por tipo de token y 4-grama con suavizado (Kneser–Ney) entrenados en PiJAMA-train.

### 8.2 Estadística y preregistro

- **IC principal: bootstrap por álbum.** Las 269 piezas de test salen de 29 pares pianista–álbum, y las de un mismo álbum comparten pianista, piano, toma y transcripción: remuestrearlas como independientes achica el IC. Se remuestrean los 29 álbumes con sus piezas (10.000 remuestreos, semilla fija) para Δbpn, ρ y los contrastes de H3 y H4. El bootstrap por pieza se reporta como secundario. En Aria-test se remuestrean archivos, y en JTD, pianistas (29).
- **Qué ruido controla cada réplica** (se escribe en el preregistro):
  - las 3 semillas de FT sólo controlan el ruido de FT, porque comparten el checkpoint de PRE;
  - las 3 semillas de SCR (G20 y L4) controlan el ruido de inicialización y de datos en SCR;
  - el ruido de PRE se acota con G8-s1 (§7.3): si la diferencia en bpn entre G8 y G8-s1 después del FT supera la mitad de un Δ afirmado, ese Δ se marca "no robusto al ruido de PRE". Con n = 2 es un chequeo de cordura, no una estimación.
- **Criterio para afirmar "A < B":**
  - en FT y SCR: el IC 95 % por álbum de Δ, sobre los bits por pieza promediados entre semillas, excluye 0, **y** el signo coincide en las 3 semillas;
  - en PRE: el IC 95 % de Δ en Aria-test excluye 0, **y** el signo coincide en el subconjunto de Aria-test con `heldout_score` < 0,08 (§4.6). Si no, se reporta como "no robusta a duplicados u obras compartidas".

  Si no, se dice "no distinguible".
- **ρ (H2):** se reporta sólo si bpn_G8 − bpn_G20 > 2 errores estándar, con IC por álbum, y se lee contra la banda de texto 0,36–0,53 (§3). ρ_SCR es descriptivo.
- **H3:** con Δ_reg = bpn(L4) − bpn(G20) por pieza, promediado entre las 3 semillas de cada régimen, H3 se cumple si el IC 95 % por álbum de Δ_SCR − Δ_FT queda por debajo de 0 y el signo de Δ_SCR,s − Δ_FT,s′ es negativo en las 9 combinaciones (s, s′). Emparejar la semilla s de SCR con la s de FT sería arbitrario, porque nada las vincula (crítica N6). Desde la enmienda de §7.5, Δ_SCR es el de SCR-32; el de 16 épocas se reporta al lado.
- **H4:** bootstrap por álbum de [bpn(r) − bpn(r_mín)]/bpn(r_mín) en Lr-FT, sobre los bits por pieza promediados entre las 3 semillas; cada curva por semilla se reporta. r_mín es el r de menor bpn en {1, 2, 3, 4, 5, 6, 8, 12} ∪ {r*}, siempre ≤ 12: 16 y 24 no lo mueven. Se cumple si bpn(r=4) < bpn(r=1) con IC, y si para todo r ∈ [6, 12] la cota superior del IC queda < 0,5 %.
- **H6** es descriptiva: métricas con IC por bootstrap de prompts, sin test.
- **Solapamiento de composiciones:** cuando versiones de una obra de test aparecen en train, el NLL de ese grupo baja hasta un 30 % (2611.28765, según el informe de tokenización).
  - Regla preregistrada: una afirmación sobre H1–H3 vale sólo si el signo de Δ es el mismo en el test completo (principal) y en el test con título disjunto (robustez). Si no, se reporta como "no robusta al solapamiento de composiciones".
  - **Diagnóstico de memorización por brazo:** bpn(temas de test con título en train) − bpn(temas sin título en train), con IC por bootstrap. Si G20 gana más que L4 con los títulos conocidos, parte de su ventaja es memorización. El diagnóstico es descriptivo, porque los dos grupos de temas no son comparables en todo lo demás.
- **Preregistro antes de tocar cualquier test** (PiJAMA-test, Aria-test, JTD y los prompts de test): `results/prereg.md` con
  - los configs y checkpoints elegidos en val;
  - las hipótesis, criterios y umbrales de este documento, incluidos ρ_texto, el umbral de tamaño y el placebo de H5, la validación de HCDF y la regla de r*;
  - la historia de la validación de HCDF: el criterio original (≥ 1,2) falló en JTD con 1,028, y el contraste se fijó conociendo +0,076 [0,054; 0,100] (§8.3);
  - `results/h5_mode.json` (confirmatoria o exploratoria), fijado y commiteado al terminar la Fase 1, antes de entrenar (§16, crítica N10);
  - las reglas de recurrencia de §7.6 y §11, con `recurrence_check.json` (barrido) y `recurrence_pre.json` (final de PRE);
  - si se usó el plan B de §11, que L4 − G20 y ρ incluyen la diferencia de normalización del núcleo;
  - τ* y r* (§8.1, §8.3);
  - la lista de corridas que se evalúan en test (§10, Fase 6);
  - el commit del código, con `results/` y `configs/` ya commiteados.

  Su sha256 se anota en el informe; es el mismo protocolo que en ijepa-sphere y gaussreg-dr. Test se corre una sola vez. **La guardia está en la capa de datos:** pedir los ids de un split de test sin el preregistro levanta un error, use el script que use.

### 8.3 Profundidad por token (H5)

**Modelo.** Lr-FT con semilla 0. Las semillas 1 y 2 repiten el análisis como robustez: se reporta si el signo y el umbral se mantienen.

**Pasada con teacher forcing.** Lr recorre PiJAMA-val y PiJAMA-test iterando hasta r_max = 16 y leyendo los logits en cada iteración (§6.3). Por token se guardan, para i = 1…16: KL(p_i ‖ p_{i−1}) (desde i = 2), NLL_i y entropía H_i.

**Profundidad de salida.** e_t(τ) = mín{i ≥ 2 : KL(p_i ‖ p_{i−1}) < τ}, o 16 si nunca se cumple.
- El τ principal, τ*, se fija en PiJAMA-val de modo que la media de e_t sea ≈ 4 (la profundidad media de entrenamiento).
- También se reportan τ = 5e-4 y τ = 1e-3, los valores de Huginn (paper y código), y la profundidad de convergencia c_t = mín{i : KL(p_16 ‖ p_i) < τ*}.
- Los umbrales no se transfieren desde texto, porque dependen del tamaño del vocabulario y de la escala de entropía.

**Atribución.** La posición t calcula p(x_{t+1}), así que e_t se atribuye al token **predicho** x_{t+1}, no al de entrada.

**Grupos de onset con tolerancia.** En la grilla de 10 ms, el jitter de la transcripción parte los acordes: la brecha entre onsets distintos consecutivos es exactamente de 10 ms en el 21–27 % de los casos y de ≤ 30 ms en el 30–39 % (medido por el crítico en Kong y en Aria). Por eso los grupos de onset del análisis usan **tolerancia de 30 ms**: entran las notas cuyo onset está a ≤ 30 ms del primero del grupo.

**Covariables del token predicho:**
- tipo (tiempo, altura, velocidad o duración);
- **entropía y sorpresa a r_max, como efectos fijos por decil**, porque la salida por KL depende de la entropía de forma no lineal;
- **pérdida de G20 en ese token** (¿es difícil para un modelo normal?);
- log-frecuencia del token en train;
- posición en la ventana;
- densidad local (notas/s en ±1 s);
- polifonía y registro;
- **`first_in_group`** (la nota es la primera, o sea la más grave, de su grupo de onset) y **`n_in_group`**. Como las notas se ordenan por altura, la primera de un grupo en un cambio armónico suele ser el bajo, que es la decisión difícil; dado el bajo, las demás notas del acorde son casi deterministas;
- **HCDF** en el onset de la nota (§8.4);
- **post-silencio**: el IOI previo es ≥ el percentil 95 de la pieza.

**Validación previa de HCDF** (condición preregistrada). HCDF no está validado en piano jazz transcrito. La v2 pedía que, en JTD, la tasa de picos de HCDF a ±150 ms de un downbeat fuera ≥ 1,2× la tasa fuera de esas ventanas. El crítico la midió en las 1.294 piezas, sin modelos (ronda 2, N2):
- da **1,028**, y ninguna variante llega a 1,2: con ventana de anticipación da 1,12, y ni un detector puramente rítmico (densidad de onsets) pasa de 1,14;
- los downbeats de JTD no están anotados a mano: son **estimados automáticamente** (`metre_auto`);
- en un trío las raíces las toca el bajo, que no está en el MIDI, y los pianistas anticipan los cambios.

Pero HCDF sí **responde a las alturas**, de forma alineada con el compás: con las alturas reales, el cociente supera al de clases de altura al azar con el mismo ritmo por **+0,076, IC 95 % [0,054; 0,100]** (bootstrap sobre 29 pianistas). Leído así, HCDF mide **movimiento tonal** y es un detector débil de cambios de acorde en este material. Por eso H5 habla de movimiento tonal, y lo que habla de acordes es exploratorio.

**Criterio nuevo** (opción (a′), pendiente de la decisión del usuario, §16). `validate_hcdf.py` repite la medición con el código del proyecto en la Fase 1:
- calcula el cociente con las alturas reales, menos la media de 20 realizaciones con clases de altura al azar (mismos onsets, duraciones y velocidades);
- calcula el IC 95 % por bootstrap sobre pianistas (10.000 remuestreos);
- pasa si la cota inferior es > 0.

Si no lo reproduce, H5 es "no interpretable". El preregistro declara que este criterio se fijó conociendo el número; la medición no usa modelos, así que no toca ninguna comparación entre brazos. Con la opción (b), H5 entera pasa a exploratoria y nada más cambia.

**Modelo primario (preregistrado).** Sobre los tokens de **altura** de PiJAMA-test: OLS de e_t estandarizado contra las covariables (las continuas, estandarizadas), con efectos fijos por pieza y errores agrupados por **álbum** (29 clusters: las piezas de un álbum comparten pianista, piano y transcripción, como en §8.2). **H5 se cumple** si se dan las tres condiciones:
1. HCDF reprodujo su validación en JTD.
2. El coeficiente estandarizado de HCDF es ≥ 0,05 y su p por **wild cluster bootstrap** por álbum es < 0,05 (Rademacher, 9.999 réplicas, con la nula impuesta; con 29 clusters, el error estándar agrupado clásico puede rechazar de más). El IC CR1 con t(28) se reporta como referencia. Con ~728k tokens de altura, cualquier residuo de confusión daría un efecto significativo; el umbral separa un efecto musical de ese residuo.
3. **Placebo por permutación:** el mismo modelo con HCDF desplazado circularmente dentro de cada pieza (99 desplazamientos aleatorios entre 5 s y L − 5 s, semilla fija). El coeficiente real tiene que superar a los placebos con p = (1 + #placebos ≥ real)/100 ≤ 0,05. El desplazamiento circular conserva la autocorrelación y el ritmo armónico de cada pieza, así que un efecto que venga sólo del suavizado aparece también en los placebos.

**Tamaño interpretable** (descriptivo): diferencia media de e_t, en vueltas, entre tokens de altura en picos de HCDF y fuera de ellos, emparejados por decil de entropía × `first_in_group`.

**Análisis secundarios:**
- post-silencio;
- tokens de tiempo;
- **¿terminó el acorde?** (exploratorio): la decisión que sigue a un token Duration (TimeShift o Pitch), con "acorde terminado" = la próxima nota está a más de 30 ms;
- nota del acorde vs fuera del acorde, con acordes estimados (exploratorio);
- **notas guía** (exploratorio, de la conversación origen): ¿e_t es mayor cuando la altura predicha es la 3.ª o la 7.ª del acorde estimado que cuando es otra nota del acorde?
- contraste con c_t.

**Validación con decodificación adaptativa real.** En 20 ventanas de test, los tokens se procesan de a uno con caché KV:
- cada token sale en su propio e_t;
- los siguientes atienden a la KV más profunda disponible (política de Huginn).

Se reportan:
- la correlación entre e_t en lockstep y en adaptativo;
- la curva bpn vs profundidad media, comparando salida adaptativa contra profundidad fija con la misma profundidad media;
- tiempo de reloj con parada real.

### 8.4 Generación y métricas musicales

**Generación.**
- **Prompts:** 100 de PiJAMA-test, creados **después** del preregistro con `scripts/make_prompts.py`. Cada prompt son 512 tokens (~15 s) desde un offset aleatorio sembrado, en un borde de nota y no al comienzo de la pieza. Las muestras de la Fase 2 usan prompts de val.
- **Continuación:** 1.536 tokens (~40 s), 2 muestras por prompt, con temperatura 1,0 y top-p 0,95 iguales para todos los sistemas. Se genera en lotes de ≤ 32 secuencias, con cachés reservadas sólo hasta el r usado (§6.3).
- **Sistemas:** G8, G20, L4, Lr@1, Lr@4, Lr@r* (§8.1) y la continuación real. Todos son los FT con semilla 0.

**Validez.** Porcentaje de tokens fuera de gramática (el decodificador los saltea y los cuenta).

**Métricas por clip** (sobre la continuación):
- notas/s y polifonía media;
- altura media, desvío y rango;
- entropía de clase de altura en ventanas de 2 s y de 8 s (las ventanas de 1 y 4 compases de MusDr, pero en segundos);
- histogramas de log-IOI y de log-duración;
- velocidad media y desvío;
- intervalos de la voz superior;
- tasa de repetición (4-gramas de intervalos repetidos);
- tasa de movimiento tonal (picos de HCDF por segundo);
- **consistencia tonal con el prompt**: coseno entre los perfiles de clase de altura del prompt y de la continuación.

**Comparación de distribuciones (generado vs real).**
- **Área de solapamiento (OA)** de las KDE por métrica, estilo mgeval, y su promedio.
- Distancia de Wasserstein normalizada por el desvío real.

**HCDF en MIDI** (Harte, Sandler y Gasser 2006):
1. Croma ponderado por velocidad en cuadros de 50 ms.
2. Suavizado gaussiano con σ = 200 ms.
3. Centroide tonal 6-D.
4. HCDF(n) = ‖ζ(n+1) − ζ(n−1)‖; los picos por encima del percentil 80 de la pieza marcan movimiento tonal (no necesariamente cambios de acorde, §8.3).

**Acordes estimados** (exploratorio):
- Plantillas maj, min, 7, m7, maj7, m7b5 y dim7 × 12 raíces, comparadas por coseno con el croma de ventanas de 1 s.
- Se reporta el % de notas que pertenecen al acorde estimado, real vs generado.

**Lo que no se usa como métrica principal.** Lehmkuhl et al. (2511.07268) encuentran que la perplejidad deja de seguir los juicios humanos entre modelos buenos. Por eso H6 es secundaria y la escucha es la validación final. mgeval y MusDr no se usan tal cual: son de la era Python 2 y necesitan compases y acordes. Acá se reimplementan sólo las métricas sin grilla de arriba.

**FMD** (opcional; sólo después de `cleanup.py --phase 5`, si quedan ≥ 14,5 GB libres, que son los 4,5 GB del modelo más el umbral de 10 GB, y si el usuario aprueba la descarga): `frechet-music-distance` 1.0.0 con CLaMP 2, en un venv aparte, porque la compatibilidad con transformers 5.x no está verificada.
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
  - Para cada tipo de par, la proporción de preferencia con IC por bootstrap sobre oyentes (los juicios de un mismo oyente no son independientes) y corrección de Holm sobre los 6 tipos.
  - Sólo se afirman los efectos que sobreviven la corrección; el resto es descriptivo.
  - **Potencia, declarada de antemano:** con 10–20 oyentes × 4 juicios por tipo de par (40–80 juicios), sólo se detectan preferencias de ≥ 70–77 % en el primer paso de Holm y de ≥ 66–72 % en el último. Es difícil que G20 contra L4 a igual FLOPs llegue a eso: la escucha valida que los modelos suenen razonables y detecta diferencias grandes, no las finas.
- Comparar de a pares exige menos a oyentes no expertos que una escala 1–5 y es el formato habitual en las evaluaciones recientes de generación musical: Aria usa 15 s de prompt + 45 s y un test binomial, y Poltronieri et al. 2026 usan pares con el mismo prompt y Bradley–Terry.
- Acá los fragmentos son más cortos (5 + 20 s) para que la sesión entre en ~20 min con voluntarios. A cambio se pierde algo de la estructura a largo plazo, y se declara.

---

## 9. Comparabilidad: cómo se garantiza

1. Mismo tokenizador y mismos datos, con **los mismos lotes en el mismo orden** dentro de cada régimen.
2. Mismo bloque (pre-norm + QK-norm), mismo ancho y la misma inicialización (escalada por la profundidad efectiva); mismo optimizador y misma forma de schedule. La LR, la rama y el config de cada brazo se eligen con el mismo procedimiento, y todos los puntos elegibles están recocidos (§7.4).
3. Mismo D de tokens en PRE (iso-tokens). Los FLOPs de entrenamiento son casi iguales entre G20, L4 y Lr (1,04 / 1,07 / 1,05 GFLOP/token); G8 es 2,5× más barato (iso-parámetros). En FT y SCR, los tokens hasta el checkpoint elegido pueden diferir entre brazos, porque cada uno elige su rama: se reportan.
4. Mismo código de evaluación, mismas ventanas, mismos prompts y mismo muestreo.
5. Siempre se reportan los números de contabilidad de §6.4 y las horas de GPU reales.
6. Nada del test se mira antes del preregistro.
7. Cualquier cambio de configuración se aplica a todos los brazos y se vuelve a correr.

---

## 10. Fases, tiempos y criterios de avance

> Los tiempos de GPU salen de `notes/calc/budget_v2.py`: GFLOP/token de §6.2, 43 TFLOPS sostenidos entrenando (el bloque real midió 46–50, §2) y 35 en evaluación, con la validación incluida. Se corrigen en la Fase 0.

### Fase 0 — Entorno y medición (≈ ½ día, < 1 h de GPU)

1. Crear el repo y el venv (§13), copiar el wrapper zig y verificar `torch.compile` con un bloque. Congelar las versiones en `requirements.lock`.
2. Benchmark de 10 minutos con el modelo real (pre-norm, QK-norm, SwiGLU, adaptador y n_h), compilado por bloque, con `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` y la validación en el mismo proceso:
   - brazos G8, G20 y L4, más Lr con r ∈ {1, 4, 8, 12};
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
   - `scripts/validate_tokenizer.py`: ida y vuelta exacta y error de onset (§5.5) sobre las piezas reales;
   - `scripts/validate_hcdf.py`: validación de HCDF por contraste, con los downbeats estimados de JTD (§8.3), sin modelos;
   - estadísticas por fuente.
4. **Particiones:**
   - recalcular el split por álbum (§4.3) y verificar que coincida con el CSV de referencia;
   - generar la lista de test con título disjunto;
   - escribir manifiestos con sha256.
5. **Fingerprint:**
   - índice sobre PiJAMA (Hawthorne + Kong) y JTD;
   - reproducir la calibración del agente: recall ≥ 97 % entre Hawthorne y Kong del mismo tema con score ≥ 0,08, y ≤ 1,5 % de temas con algún match no relacionado;
   - calibrar también la variante de 8-gramas sin voto (§11).
6. **Pasada única sobre Aria**, en streaming y con 16 procesos (~20–40 min):
   - leer `metadata.json`;
   - para cada MIDI con audio_score ≥ 0,9: limpiar, calcular los dos scores de fuga (6-gramas con voto y 8-gramas sin voto) contra el índice y tokenizar;
   - escribir el memmap y `pieces.parquet` (§4.7);
   - elegir el held-out por hash, deduplicarlo contra train y partirlo en Aria-val y Aria-test (§4.6).
7. **Informes:**
   - `results/leakage.md`: archivos y horas marcados, histograma de scores, la banda 0,04–0,08 de las dos variantes, los 20 mejores matches con sus metadatos, JTD contra PiJAMA, duplicados internos y la deduplicación del held-out;
   - `results/corpus_stats.md`: tokens/nota, notas/s, % de acordes, distribuciones y total de tokens de P-all.
8. **Limpieza:** pasados los criterios de salida, borrar el tarball de Aria con `scripts/cleanup.py --phase 1` (5,4 GB).
9. **Etiqueta de H5** (decisión del usuario, §16): con `results/hcdf_validation.json` a la vista, `scripts/set_h5_mode.py --mode confirmatory|exploratory` escribe `results/h5_mode.json`, que se commitea enseguida. El script se niega a correr si en `runs/` ya hay alguna corrida que no sea de humo (`smoke_*`). Las de humo no dicen nada sobre la profundidad de salida del looped.

**Criterio de salida:**
- los tests del tokenizador pasan, con ida y vuelta exacta en todas las piezas de PiJAMA y JTD y en 1.000 de Aria;
- el error de onset contra las notas originales tiene media ≤ 3,5 ms y p95 ≤ 5,5 ms;
- el split recalculado es idéntico al CSV;
- la calibración del fingerprint se reprodujo;
- los archivos con fuga están fuera de P-all y contados;
- P-all tiene ≥ D + held-out + 10 % (≥ 2,3B tokens para D = 2B);
- `results/h5_mode.json` está commiteado.

### Fase 2 — Modelo, entrenamiento y evaluación de punta a punta (≈ 1–1,5 días, ~1 h de GPU)

1. Implementar y testear:
   - modelos: causalidad, r, BPTT, lecturas intermedias y conteo de parámetros contra §6.2;
   - evaluación;
   - loop de entrenamiento, con reanudación exacta, protocolo de ramas, retención y regla de divergencia;
   - generación con caché KV;
   - métricas.
2. **Prueba rápida**, como proponía la conversación: un GPT chico (d = 512, 8 capas) sólo en PiJAMA-train, ~150M tokens (~15 min).
   - La pérdida tiene que bajar y el bpn de val tiene que quedar muy por debajo de los pisos triviales.
   - Generar 5 MIDIs **con prompts de val** para que el usuario **los escuche**.
3. Overfitear una pieza con Lr (pérdida → ~0) para validar el camino looped.

**Criterio de salida:**
- todos los tests pasan;
- las muestras suenan a piano, aunque sea malo;
- un checkpoint reanudado reproduce las mismas pérdidas.

### Fase 3 — Barrido de LR (≈ 19 h de GPU)

16 corridas (§7.2), más las extensiones de borde si hacen falta (0,6–1,4 h cada una).

**Criterio de salida:** hay una LR elegida por brazo, ninguna de las elegidas muestra picos ni divergencia, y el chequeo de recurrencia (§7.6) pasó o ya se aplicó su plan B. Después, `cleanup.py --phase 3`.

### Fase 4 — Preentrenamiento (≈ 47 h + 5,5 h de GPU con D = 2B)

G8 → L4 → G20 → Lr → G8-s1, en una cola de tmux bajo `systemd-inhibit` (§11).

**Criterio de salida:** G20 < G8 en Aria-val (compuerta de H0; la afirmación se mide en Aria-test después del preregistro) y los monitores del looped están sanos.

### Fase 5 — FT y SCR (≈ 17 h + ≈ 21 h de GPU)

- **FT:** 4 brazos × 4 configs, semilla 0 → `select_ft` → semillas 1–2 del config elegido y FT de G8-s1 (§7.4).
- **SCR:** G20 y L4 × 4 configs, más G8 y Lr con 1 config, semilla 0 → `select_ft --regime scr` → semillas 1–2 de G20 y L4 (§7.5).
- `cleanup.py --phase 5` después de cada selección.

### Fase 6 — Preregistro y evaluación final (≈ 8 h de GPU)

1. Calibrar τ* y r* en val, commitear `results/` y `configs/`, y escribir `prereg.md` (§8.2).
2. Recién entonces, crear los prompts de test y evaluar en test, una sola vez:
   - PiJAMA-test y JTD: FT (4 brazos × 3 semillas, más G8-s1) y SCR (todas las corridas elegidas);
   - Aria-test: los 5 modelos PRE;
   - barrido de r (Lr y L4), H5, generación y métricas.
3. Agregación y figuras → prueba de escucha (si se hace).

### Fase 7 — Informe (≈ 1 día)

### Tabla de tiempos (planificada; se rellena con lo real)

| Bloque | Corridas | h de GPU c/u | h de GPU totales |
|---|---|---|---|
| Fase 0: benchmark; Fase 2: prueba rápida y overfit | — | — | ≈ 2 |
| Fase 3: barrido de LR (200M tokens) | 16 | 0,6 / 1,4 / 1,4 / 1,4 | ≈ 19 |
| Fase 4: PRE (2B tokens, con validación) | 4 + G8-s1 | 5,5 / 13,7 / 14,2 / 13,9 | ≈ 47 + 5,5 |
| Fase 5: FT (ramas en las épocas 1, 2 y 4) | 16 + 8 + 1 | 0,3–0,8 | ≈ 17 |
| Fase 5: SCR (ramas en las épocas 2, 4, 8 y 16; típico: corta tras la de 8) | 8 + 4 + 2 | 0,6–1,6 (peor caso: 3,3) | ≈ 21 (peor caso: 43) |
| Fase 6: evaluación, H5 y generación | — | — | ≈ 8 |
| **Total** | | | **≈ 120 h, 5 días (peor caso: ≈ 142 h)** |

Los tiempos por brazo son G8 / G20 / L4 / Lr.

**Contingencias** (no entran en el total; crítica N5):
- el peor caso de 142 h no incluye extensiones de borde, plan B ni reinicios;
- con 2 extensiones de borde por brazo (≤ 9,6 h) y el plan B de §11 (un barrido de L4 y Lr, ≈ 11,4 h), llega a **≈ 163 h**;
- cada reinicio de PRE de G20, L4 o Lr suma ≈ 14 h;
- con la tolerancia de 0,2 % de la regla de parada (§7.4), SCR corre más ramas, así que el caso típico se acerca al peor.

**Opción rápida** (≈ 95 h, 4 días): D = 1,5B, y FT y SCR sin el eje de dropout. A cambio, los modelos quedan algo peores y se pierde la defensa contra un G20 poco regularizado.

---

## 11. Riesgos y qué hacer

| Riesgo | Señal | Acción |
|---|---|---|
| Fuga entre Aria y PiJAMA/JTD | Score de fingerprint ≥ 0,08 (§4.5) | Sacar esos archivos de PRE y reportar cuántos eran y cuántas horas. |
| Uploads de Aria con velocidad o tono cambiados que el fingerprint no detecta | Matches con score entre 0,04 y 0,08; pianistas de PiJAMA sobrerrepresentados en Aria | La variante de 8-gramas sin voto (robusta a cambios de velocidad, 92,8 % de recall) corre siempre en la Fase 1, y se excluye la unión de las dos. Si la banda 0,04–0,08 tiene muchos casos dudosos, se agregan hashes de intervalos, robustos a transposición. |
| Casi-duplicados entre Aria-train y el held-out de Aria | Match ≥ 0,5 entre held-out y train (la misma grabación) | Se descartan del held-out antes de partir val y test. Entre 0,08 y 0,5 hay sobre todo otras interpretaciones de la misma obra, mezcladas con algunos duplicados con ruido: se quedan, y H0/H1 en PRE exigen el mismo signo en el subconjunto < 0,08 (§4.6, §8.2). |
| Etiquetas de género de Aria ruidosas | — | El diseño principal no depende de ellas: sólo se usan para describir el corpus. |
| Estilo distinto entre transcriptores (aria-amt vs Kong) | Distribuciones de velocidad, duración y tokens/nota distintas por fuente (§5.5) | El FT adapta. Se reportan las distribuciones y se miran los bpn por tipo: si la brecha está sólo en velocidad o duración, se aclara. |
| Composiciones compartidas entre train y test (estándares) | 26–28 % de test comparte título con train | Análisis secundario sobre el test con título disjunto y regla de robustez (§8.2). |
| Licencias no comerciales (CC BY-NC; Aria además ShareAlike) | — | Uso de investigación. No se redistribuyen tokens ni checkpoints entrenados con Aria sin revisar la licencia; las muestras de audio del informe son fragmentos cortos. |
| Un brazo diverge o no se recupera de un pico | `DIVERGED` o `SPIKE` (§7.6) | Regla simétrica: reiniciar desde cero con la mitad de la LR y reportarlo; `run_queue` lo encola solo y deja `ALERT`. Si un looped diverge aun con la LR más baja de su grilla, inyección restringida de Parcae (§6.3) en L4 y Lr. |
| El looped colapsa | Coseno entre tokens → 1; ‖h_i‖ crece con i | Igual que la fila anterior. |
| El looped ignora la recurrencia | El criterio de §7.6, al final del barrido | **Un solo plan B, la receta de Huginn en el núcleo**, igual en L4 y Lr: sandwich en los bloques del núcleo, adaptador A con inicialización aleatoria y h₀ = e. Se repite su barrido con la grilla {2,5e-5; 5e-5; 1e-4; 2e-4} y la regla de borde (≈ 11,4 h). Un adaptador aleatorio solo, con pre-norm, sería la configuración del Bad Run 2, así que no se prueba aparte. **Si el plan B también falla:** se vuelve a la configuración original, sin confound con GPT; H1/H2 se reportan como "el looped no usó la recurrencia" y H4/H5 como "no interpretables". **Si se usa:** vale para todas las fases siguientes (PRE, FT, SCR y semillas), y el preregistro declara que L4 − G20 y ρ incluyen la diferencia de normalización del núcleo. Durante PRE y al final rige §7.6. |
| G20 no supera a G8 (falla H0) | bpn iguales en Aria-val | Revisar LR, D y posibles bugs de profundidad. No seguir hasta resolverlo. |
| `torch.compile` falla o recompila mucho | Tiempos erráticos, warnings de recompilación | Compilar por bloque. Si falla igual: checkpointing por iteración + micro-batch 4 + D = 1B. Correr en eager no alcanza: cuesta un 59–92 % más de tiempo y Lr a r = 12 no entra en memoria (§2). |
| Falta memoria con Lr a r alto | OOM (Lr ocupa 19 GB de 24) | `expandable_segments`; si no alcanza, micro-batch 4 (mismo batch global) o checkpointing por iteración. |
| Throttling térmico | tok/s cae más de 15 % | Registrarlo y comparar horas sólo entre corridas en condiciones similares; laptop enchufada y ventilada. |
| La laptop se suspende en medio de una cola | La cola se corta; huecos en el log de nvidia-smi | `run_queue` corre bajo `systemd-inhibit --what=sleep:idle:handle-lid-switch`. Si pide autenticación, dejar la tapa abierta y desactivar la suspensión en la configuración de energía. La reanudación es exacta. |
| Disco lleno | < 10 GB libres | Las escrituras grandes abortan; `cleanup.py` libera lo que permite la retención (§4.7). No borrar nada fuera de esta carpeta. |
| HCDF no mide cambios de acorde en este material | Ya pasó: 1,028 contra el ≥ 1,2 de la v2 (§8.3) | H5 pasa a hablar de movimiento tonal, con validación por contraste, y lo de acordes queda exploratorio. Si el contraste no se reproduce en la Fase 1, H5 es "no interpretable" y el análisis de profundidad queda descriptivo. |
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
  src/jazzloop/                  paquete: notes, midi_io, tokenizer, fingerprint, splits, guard,
                                 corpus, aria, data, depth, model, flops, evaluate, ngram,
                                 config, train_loop, generate, music_metrics, exit_analysis, stats
  scripts/                       descarga, construcción del corpus, validación del tokenizador,
                                 particiones, fuga, validación de HCDF, etiqueta de H5, cola de
                                 corridas, limpieza, prompts, preregistro, agregación, render de audio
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

**Memoria:** todas las corridas usan `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`. Lo fija `src/jazzloop/__init__.py` si no está definido, antes de la primera reserva en la GPU.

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

1. **Segunda semilla de PRE para G20 y L4** (≈ 28 h): mide el ruido de PRE en los brazos de H2, en vez de acotarlo con G8 (§8.2).
2. **G8 con todo P-all** (~4B tokens ≈ 2·D, sin repetir; ≈ 11 h): iguala parámetros y ~80 % de los FLOPs de L4, y responde "a igual GPU y parámetros, ¿conviene iterar o ver más datos?". La versión de Parcae (2,5·D = 5B tokens) necesitaría repetir datos, porque P-all tiene 3,5–4,5B.
3. **Pérdida de salida temprana** en Lr (w = 0,05 en i = 1 o 2; RRT, tabla 13): haría más confiables las lecturas intermedias de H5.
4. **φ en música:** ajustar la ley de Schwethelm con Lr evaluado a varios r, más G8 y G20, y compararla con φ_texto = 0,459.
5. **Sharing relajado:** LoRA por iteración (Relaxed Recursive Transformers).
6. **Réplica a d = 512:** ¿ρ se mantiene con la escala? (~12 h con D = 1B).
7. **Compuerta de salida aprendida** post-hoc (etapa II de Ouro).
8. **Condicionamiento por acordes** (lead sheet → piano), con iReal o WJazzD.
9. **Recurrencia entre segmentos** (Transformer-XL / DSMR) para la forma AABA y los chorus.
10. **Muon** como optimizador.

---

## 15. Referencias principales

Looped transformers: Huginn (Geiping et al. 2025, arXiv 2502.05171); Ouro/LoopLM (2510.25741); Mixture-of-Recursions (2507.10524); Relaxed Recursive Transformers (2410.20672); Saunshi et al. 2025 (2502.17416); Iso-Depth Scaling Laws (Schwethelm et al. 2604.21106); Parcae (2604.12946); Loop-Count Schedules (Kolokolov 2611.29704); *Truncate or Not?* (2610.26030); *Towards Looped Models Done Right I* (2610.23036); *How to Loop Your Transformer* (2610.40325); DeepLoop (2607.13491); survey de Le et al. (2611.35712); diagnósticos de profundidad adaptativa (Popescu et al. 2607.20519); LSTUT (de Berardinis et al. 2020, zenodo 4285350). Detalle y números en `notes/research/02_looped_transformers.md`.

**Entrenamiento y normalización:** Hägele et al. 2024 (arXiv 2405.18392), WSD y enfriamiento; Xiong et al. 2020 (arXiv 2002.04745), pre-LN contra post-LN.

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

### Proceso

1. **v1** (10/12): spec y plan de implementación, con tres informes de investigación (datos, looped, tokenización y evaluación) y el bench de la GPU. Copias en `notes/revision/PLAN_v1.md` y `notes/revision/plan_implementacion_v1.md`.
2. **Crítica, ronda 1** (`notes/revision/01_critica_r1.md`): un agente independiente revisó todo, rehizo las cuentas, verificó las citas contra los papers y midió en la GPU el bloque real. Encontró 24 problemas: 5 bloqueantes, 8 importantes y 11 menores.
3. **Respuesta** (`notes/revision/02_respuesta_r1.md`): se aceptaron los 24, varios con cambios; en C13 se acepta el diagnóstico con otra solución. Este documento es la v2.
4. **Crítica, ronda 2** (`notes/revision/03_critica_r2.md`): el crítico verificó la v2 (de C1–C24, 21 resueltos y 3 parciales) y encontró 9 problemas nuevos, 2 importantes y 7 menores. Veredicto: converge. Midió que el criterio de recurrencia no podía dispararse con AdamW (N1) y que la validación de HCDF fallaba en JTD (N2).
5. **Respuesta** (`notes/revision/04_respuesta_r2.md`): se aceptaron los 9. En N4 se acepta el diagnóstico con otro arreglo, y N2 queda como decisión del usuario, con una opción recomendada. Este documento es la v3; la v2 está en `notes/revision/PLAN_v2.md`.
6. **Crítica, ronda 3** (`notes/revision/05_critica_r3.md`): confirmó el cierre de N1–N9, con N3 incompleto en la implementación, y encontró N10: la etiqueta de H5 se elegía cuando ya había datos que la anticipaban. Veredicto: converge.
7. **Cierre** (`notes/revision/06_respuesta_r3.md`): se aplicaron N10, lo que faltaba de N3 y la regla de robustez de N4. Esta es la versión final para implementar.

### Cambios de v1 a v2

| # | Problema (crítica) | Decisión v2 | Dónde |
|---|---|---|---|
| C1 | El early stopping sobre un decaimiento largo mezcla "mejor época" con "cuánto se recoció" | Protocolo de ramas WSD: todos los candidatos están recocidos | §7.4, §7.5 |
| C2 | ρ_SCR puede no existir; la vara del ruido era la de FT; la LR de SCR no se elegía | H3 como diferencia en diferencias; semillas 1–2 de SCR siempre; grilla LR × dropout en SCR | §3, §7.5, §8.2 |
| C3 | H5 sobrepotenciado y con confusiones | Umbral de tamaño, entropía por deciles, grupos de onset de 30 ms, placebo por permutación y validación de HCDF en JTD | §3, §8.3 |
| C4 | El barrido llenaba el disco | Retención (bf16, borrar `last.pt` y el barrido), tarball fuera tras la Fase 1, abortar con < 10 GB | §4.7 |
| C5 | La caché KV de la generación no entraba | Lotes de ≤ 32; cachés sólo hasta el r usado | §6.3, §8.4 |
| C6 | IC por pieza demasiado optimista; el ruido de PRE no se medía | Bootstrap por álbum; G8 con semilla 1 | §7.3, §8.2 |
| C7 | H2 casi irrefutable | ρ_texto ≈ 0,43 [0,36; 0,53] preregistrado como referencia | §3 |
| C8 | Grillas de LR sin solapamiento | Grillas de 4 puntos solapadas y regla de borde iterada | §7.2 |
| C9 | Regla de divergencia asimétrica y sin quien la ejecute | Regla simétrica; `run_queue` reencola y deja `ALERT` | §7.6, §11 |
| C10 | Validación sin presupuestar; Aria-val 10× más grande | Aria-val de 2M tokens; r = 1 y 8 cada 4 evaluaciones; costo en la tabla | §4.6, §7.1, §10 |
| C11 | Throughput de un bloque simplificado; plan B eager subestimado | Números del bloque real; plan B = checkpointing + micro-batch 4 + D = 1B | §2, §6.5, §11 |
| C12 | No estaba definido a qué r se elige en Lr | Todo a r = 4; regla de r*; H5 con la semilla 0 | §7.1, §8.1, §8.3 |
| C13 | El sandwich podía debilitar a G20 | Pre-norm + QK-norm en todos; el looped agrega n_e, [I ‖ 0] y n_h (Schwethelm) | §6.1, §6.3 |
| C14 | Aria-val hacía de test; casi-duplicados | Held-out deduplicado y partido en Aria-val y Aria-test | §4.6 |
| C15, C16 | Interfaces, orden de tareas y partes del spec sin tarea | Corregidos en el plan de implementación v2 | plan |
| C17 | Decisiones sin umbral | Criterio preregistrado de "ignora la recurrencia" | §7.6 |
| C18 | H4 y H6 sin estadística; escucha con poca potencia | H4 con bootstrap; H6 descriptiva; potencia declarada; IC por oyente | §3, §8.2, §8.5 |
| C19 | FT y SCR casi nunca veían BOS ni EOS | Ventanas de inicio y de final (5 % cada una) | §5.4 |
| C20 | Guardia de test incompleta | Guardia en la capa de datos; prompts después del preregistro | §8.2, §8.4 |
| C21 | Runbook incompleto | Código 2 de `select_lr`, commit antes del preregistro, lista de test, `systemd-inhibit` | §10, plan |
| C22 | Se perdieron las notas guía y la pregunta de la formación | Notas guía como exploratorio; piano solo explícito | §1, §8.3 |
| C23 | Citas imprecisas | Corregidas | §1, §6.1 |
| C24 | G8×2,5 necesitaba repetir datos | Extensión redefinida: G8 con todo P-all | §14 |

### Cambios de v2 a v3 (rondas 2 y 3)

| # | Problema (crítica) | Decisión v3 | Dónde |
|---|---|---|---|
| N1 | ‖W_h‖/‖W_e‖ crece con AdamW aunque el gradiente sea ruido: el criterio de recurrencia no podía dispararse | Criterio sólo con bpn(r=1) contra bpn(r=4); el cociente queda descriptivo | §7.6 |
| N2 | La validación de HCDF falla en JTD (1,028 contra ≥ 1,2) | H5 sobre movimiento tonal, con validación por contraste contra alturas al azar; lo de acordes, exploratorio. Pendiente de decisión del usuario | §3, §8.3, §11, §16 |
| N3 | Huecos en la cadena de planes B | Un solo plan B (receta de Huginn en el núcleo, LR más baja); qué hacer si falla; aviso durante PRE y regla al final de PRE; confound declarado | §6.3, §7.6, §11 |
| N4 | Deduplicar con 0,08 descarta obras, no sólo grabaciones | Dos niveles: ≥ 0,5 se descarta; < 0,08 como subconjunto de robustez; histograma y fracción por género | §4.6, §11 |
| N5 | El peor caso no incluía contingencias | ≈ 163 h con extensiones y plan B; CLaMP 2 después de la limpieza | §8.4, §10 |
| N6 | H3 emparejaba semillas de FT y SCR por número | Signo en las 9 combinaciones | §8.2 |
| N7 | H5 y JTD agrupaban por pieza | H5 por álbum, con wild cluster bootstrap; JTD por pianista | §8.2, §8.3 |
| N8 | `ids("all")` salteaba la guardia | Exige `model_free=True`, con un test estático | plan |
| N9 | H4 difería entre PLAN y runbook; r_mín sin definir | Bits promediados entre semillas; r_mín sobre r ≤ 12 | §3, §8.2 |
| — | La paciencia de una rama podía cortar SCR por ruido | Tolerancia de 0,2 % en la regla de parada (FT y SCR) | §7.4 |
| N3′ | (r3) El plan B no llegaba a FT ni a SCR, y nada aplicaba la regla del final de PRE | La arquitectura del plan B se propaga a todas las fases; `recurrence_pre.json`; las etiquetas se aplican solas | §7.6, §11, plan |
| N4′ | (r3) El 0,5 no salía de c3.txt (pares entre transcriptores) | Medido en Aria contra copias perturbadas; se mantiene 0,5, y H0/H1 en PRE exigen el mismo signo en el subconjunto < 0,08 | §4.6, §8.2, §11 |
| N10 | (r3) La etiqueta de H5 se elegía con los modelos ya entrenados | Se fija y se commitea al terminar la Fase 1 (`h5_mode.json`); `prereg.py` la lee | §8.2, §10, §16 |

### Decisiones abiertas para el usuario

1. **Pregunta principal y H5.** Por defecto, H2/H3 (eficiencia) y H5 ("dónde piensa") son confirmatorias a la par: los controles de H5 corren en CPU y no compiten por GPU. Después de la ronda 2 hay que elegir cómo queda H5, **al terminar la Fase 1, antes de entrenar cualquier modelo**. Elegirlo en la Fase 6, con los modelos y val a la vista, dejaría abierto justo el camino que el preregistro tiene que cerrar (crítica N10):
   - **(a′), recomendada:** confirmatoria sobre movimiento tonal (HCDF), con validación por contraste (§8.3), y lo de acordes exploratorio;
   - **(b):** H5 entera exploratoria.

   La implementación es la misma. `scripts/set_h5_mode.py` escribe `results/h5_mode.json`, que se commitea en la Fase 1, y `prereg.py` lo lee.
2. **Varianza de PRE.** Por defecto, G8 con semilla 1 (≈ 6 h) como chequeo de cordura. La alternativa completa, una segunda semilla de G20 y L4 (≈ 28 h), es la extensión 1.
3. **Techo de GPU.** Por defecto, ≈ 120 h (5 días). La opción rápida baja a ≈ 95 h (§10). Con contingencias (extensiones de borde y plan B) puede llegar a ≈ 163 h.
4. **Formación.** El plan asume piano solo (§1).
