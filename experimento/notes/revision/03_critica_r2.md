# 2026-12-10 — Crítica ronda 2

Revisé:
- `PLAN.md` v2, con el diff contra `PLAN_v1.md`;
- el plan de implementación v2 ya corregido (S1–S11), que incluye las tareas y el runbook;
- `02_respuesta_r1.md`;
- `notes/calc/budget_v2.py`.

Las correcciones S1–S5 y S8–S11, y la alineación de §4.7, están en el texto actual. Las doy por resueltas y no las vuelvo a listar.

Corrí estos chequeos. El scratchpad puede borrarse, así que copio los números acá.
- `/tmp/claude-1002/-home-lfrachelle/21110223-f54f-40f3-b71a-e78b84d16a47/scratchpad/critic/r2/adam_ratio.py` (numpy): cuánto crece ‖W_h‖/‖W_e‖ con AdamW cuando el gradiente sobre W_h es puro ruido (N1).
- Validación de HCDF de PLAN §8.3 sobre el zip de JTD v02 que ya estaba en el scratchpad, sin descargas; venv de `research_tok`, `python -I` (N2):
  - `/tmp/claude-1002/-home-lfrachelle/21110223-f54f-40f3-b71a-e78b84d16a47/scratchpad/critic/r2/hcdf_jtd.py`;
  - `/tmp/claude-1002/-home-lfrachelle/21110223-f54f-40f3-b71a-e78b84d16a47/scratchpad/critic/r2/hcdf_jtd_pedal.py`;
  - `/tmp/claude-1002/-home-lfrachelle/21110223-f54f-40f3-b71a-e78b84d16a47/scratchpad/critic/r2/hcdf_jtd_variants.py`;
  - `/tmp/claude-1002/-home-lfrachelle/21110223-f54f-40f3-b71a-e78b84d16a47/scratchpad/critic/r2/hcdf_jtd_paired.py`;
  - `/tmp/claude-1002/-home-lfrachelle/21110223-f54f-40f3-b71a-e78b84d16a47/scratchpad/critic/r2/hcdf_jtd_checks.py`.
- `/tmp/claude-1002/-home-lfrachelle/21110223-f54f-40f3-b71a-e78b84d16a47/scratchpad/critic/r2/aria_comp.py`: composición de P-all según el `metadata.json` de Aria (N4).
- `budget_v2.py`, tal cual: reproduce 120,3 h y 142,0 h.

Las severidades son las de r1:
- **bloqueante:** invalida una conclusión o hace fallar el runbook;
- **importante:** cambia resultados o costo;
- **menor:** el resto.

## Resumen

- **C1–C24:** 21 resueltos y 3 parciales (C3, C13 y C17). No queda ninguno sin resolver.
- **Problemas nuevos:** 2 importantes (N1 y N2) y 7 menores (N3–N9). No hay bloqueantes.
- **Veredicto:** converge. Antes de implementar hacen falta dos cambios chicos:
  - N1: borrar una condición del criterio de recurrencia;
  - N2: decidir cómo se valida HCDF, o pasar H5 a exploratoria.

## 1. Estado de C1–C24

| C | Estado | Comentario |
|---|---|---|
| C1 | Resuelto | Ramas de WSD recocidas al 100 % en FT y SCR, con parada sobre puntos finales recocidos (§7.4, Task 12). La regla de parada está en §3, punto 2. |
| C2 | Resuelto | Diferencia en diferencias con IC por álbum, semillas 1–2 de SCR siempre y grilla LR × dropout en G20 y L4. Queda un detalle (N6). |
| C3 | Parcial | El umbral de tamaño, los deciles, los grupos de 30 ms y el placebo circular están bien. La validación de HCDF, tal como está, falla en JTD (N2). |
| C4 | Resuelto | Retención por tipo de checkpoint y aborto unificado con < 10 GB libres. El pico declarado coincide con mi recuento (N5). |
| C5 | Resuelto | `max_batch` 32, cachés del tamaño del r usado y test de memoria (Task 13). |
| C6 | Resuelto | Bootstrap por álbum como IC principal. G8-s1 declarado como chequeo de cordura con n = 2. El mismo argumento falta en H5 y JTD (N7). |
| C7 | Resuelto | ρ_texto 0,36–0,53 preregistrado, con las tres lecturas posibles (§3). |
| C8 | Resuelto | Grillas de 4 puntos que se solapan en {4e-4, 8e-4} y regla de borde iterada (§7.2; `select_lr` sale con 2). |
| C9 | Resuelto | Regla simétrica. Con S1 (`on_diverge`), `run_queue` hace lo que dice §7.6, y las Global Constraints (l. 70) coinciden. |
| C10 | Resuelto | La validación está presupuestada y Aria-val tiene 2M tokens. La deduplicación nueva trae N4. |
| C11 | Resuelto | §2 y §6.5 usan las mediciones con el bloque real. El plan B si falla compile usa checkpointing, micro-batch 4 y D = 1B. |
| C12 | Resuelto | Toda selección de Lr se hace a r = 4 y hay regla de r*. Con S2, las grillas de r de val y de test quedan fijas y coinciden con §8.1. |
| C13 | Parcial | Pre-norm + QK-norm en todos los brazos saca el confound. Pero la red de seguridad contra el Bad Run 2 no funciona (N1) y la cadena de planes B tiene huecos (N3). |
| C14 | Resuelto | Aria-test separado, deduplicado y usado sólo después del preregistro. Aria-val es sólo una compuerta (ver N4). |
| C15 | Resuelto | Incluye todo lo pedido: Tasks 11 y 12 invertidas, `--per-token` con `abs_index`, la fixture de `fold` copiada, `check_env` con CC, reanudación por índice s·64 + i y tests de readout y de la sonda. |
| C16 | Resuelto | Cada parte del spec tiene tarea: 8-gramas sin voto (Tasks 4 y 7), `validate_tokenizer`, c_t y τ, monitores de L4, borrado del tarball, H3 y H4. |
| C17 | Parcial | Hay umbral preregistrado, pero el criterio que propuse en r1 no puede dispararse con AdamW (N1). |
| C18 | Resuelto | H4 tiene bootstrap y umbrales, H6 es descriptiva, la potencia está declarada y la Task 18 hace bootstrap por oyente. El PLAN y el runbook difieren en las semillas de H4 (N9). |
| C19 | Resuelto | El 5 % de las ventanas empieza en BOS y otro 5 % termina en EOS, con RNG determinista (§5.4, Task 8). |
| C20 | Resuelto | La guardia está en `NoteStore.ids()` y `TokenStore.ids()`, y los prompts de test se crean después del preregistro. Queda el resquicio de `"all"` (N8). |
| C21 | Resuelto | El runbook tiene códigos de salida, commit antes del preregistro, `test_runs.txt` y `systemd-inhibit`. S3, S4, S10 y S11 cierran lo que faltaba. |
| C22 | Resuelto | Las notas guía pasan a análisis exploratorio. El piano solo queda explícito y como decisión abierta 4. |
| C23 | Resuelto | Filas de §1 corregidas (BPTT y bloque). |
| C24 | Resuelto | "G8 con todo P-all (~4B)" equivale al 80 % de los FLOPs de L4: 4B / (20/8 × 2B) = 0,8, como dice el PLAN. |

## 2. Problemas nuevos

### N1 (importante). El criterio de "ignora la recurrencia" no se puede disparar con AdamW, y el error es mío (r1, C17)

PLAN §7.6 (l. 563–565) y la Task 17 (l. 859) exigen que se cumplan a la vez dos condiciones:
- bpn(r=1) − bpn(r=4) < 1 %;
- ‖W_h‖_F/‖W_e‖_F < 0,1.

Lo propuse yo en r1 (l. 321), y la segunda condición está mal pensada. Con Adam, el tamaño de cada paso no depende del tamaño del gradiente, así que W_h se aleja de 0 aunque su gradiente sea puro ruido.

**Simulación** (`adam_ratio.py`):
- AdamW con β = (0,9; 0,95), ε = 1e-8 y weight decay 0,1 (PLAN l. 473);
- el schedule del barrido: 1.526 pasos, warmup de 150 y decaimiento lineal en el último 20 % (l. 483);
- W_e = I y W_h = 0 al inicio (§6.3);
- el gradiente sobre W_h es ruido gaussiano de media 0, que es el caso en que el modelo ignora el estado.

| LR pico | ‖W_h‖/‖W_e‖ al final, sólo ruido | Con una señal constante de 0,1σ por coordenada |
|---|---|---|
| 1e-4 | 0,095 | 0,36 |
| 2e-4 | 0,19 | 0,72 |
| 4e-4 | 0,37 | 1,39 |

Con gradientes de escala 1e-4 y 1e-6, el resultado cambia menos de 1 %. La cuenta analítica da lo mismo:
- cada coordenada hace un paseo aleatorio con paso ≈ 0,23·lr y tiempo de correlación (1+β₁)/(1−β₁) = 19 pasos;
- eso da un desplazamiento ≈ 0,23·lr·√(19 · 1.526) ≈ 39·lr;
- con d = 768, el cociente es ≈ 768 · 39·lr / √768 ≈ 1.090·lr, o sea 0,11 a 1e-4.

**Consecuencia.** En la grilla del looped, {1e-4, 2e-4, 4e-4, 8e-4}, la segunda condición sólo puede cumplirse a 1e-4, y apenas. Si la LR elegida es ≥ 2e-4, el criterio no se dispara aunque el modelo ignore el estado, y la cadena de planes B nunca corre. C13 dejó justamente ese riesgo a cargo de este criterio. Huginn diagnosticó su Bad Run 2 sólo con la pérdida: la misma perplejidad a r = 1 y a r = 32 (`notes/research/02_looped_transformers.md`, l. 134).

**Arreglo.**
- El criterio queda sólo con la condición de bpn.
- ‖W_h‖/‖W_e‖ sigue como monitor descriptivo.
- Cambian PLAN §7.6, la Task 17 (l. 859) y su test (l. 879), que hoy usa "ratio 0.05".

### N2 (importante). La validación de HCDF falla en JTD tal como está especificada, y H5 quedaría "no interpretable" antes de entrenar nada

PLAN §8.3 (l. 653) y la Task 14 (l. 719 y 724) piden que la tasa de picos de HCDF a ±150 ms de un downbeat sea ≥ 1,2× la tasa fuera de esas ventanas.

**Cómo la medí.** La implementé según la definición de HCDF de §8.4 (l. 703–707):
- croma ponderado por velocidad en cuadros de 50 ms;
- suavizado con σ = 200 ms;
- centroide tonal de Harte;
- HCDF(n) = ‖ζ(n+1) − ζ(n−1)‖;
- picos = máximos locales por encima del percentil 80 de la pieza.

La corrí sobre las 1.294 piezas de JTD v02, sólo dentro del tramo con beats. El MIDI y los beats están en el mismo eje de tiempo: entre las 363k entradas `piano` de `beats.csv` y el onset MIDI más cercano, la mediana de |Δt| es 11,6 ms y el 77 % queda a ≤ 30 ms.

| Variante | Cociente agrupado |
|---|---|
| Spec, con el pedal plegado como en `NoteStore` | **1,028** (mediana por pieza 1,023; el 30 % de las piezas llega a 1,2) |
| Spec, sin plegar el pedal | 1,025 |
| "Pico" = todo cuadro por encima del percentil 80 | 1,047 |
| Ventana con anticipación, [−300, +150] ms | 1,11–1,12 |
| σ = 500 ms / σ = 1.000 ms | 1,056 / 1,004 |
| Sólo notas por debajo de C4 (MIDI 60) | 0,96 |
| Downbeats y tiempo 3 | 0,96 |
| Control: el mismo ritmo, con clases de altura al azar | 0,952 |
| Control: densidad de onsets suavizada, sin alturas | 1,138 |

**Lectura.** Ninguna variante llega a 1,2. Ni siquiera llega un detector puramente rítmico, así que con esta métrica el umbral es inalcanzable en este material. Veo dos razones plausibles (opinión):
- en un trío, las raíces las toca el bajo, que no está en el MIDI, y los pianistas anticipan los cambios;
- los downbeats de JTD no están anotados a mano. `beats.csv` sólo trae `metre_auto` (el encabezado es el mismo en las 1.294 piezas), así que habrá errores de compás.

Aun así, HCDF lleva información armónica alineada con el compás. Con las alturas reales, el cociente supera al de alturas al azar con el mismo ritmo: 1,028 contra 0,952. La diferencia es 0,076, con IC 95 % [0,054; 0,100]. Sale de un bootstrap sobre los 29 pianistas (2.000 remuestreos; el pianista sale del prefijo del directorio).

**Consecuencia.** Con el criterio actual, `validate_hcdf.py` da `passes: false` en la Fase 1. Entonces H5 queda "no interpretable" (l. 114 y 891) sin haber entrenado nada, y según la decisión abierta 1 (l. 1052) es una hipótesis confirmatoria.

**Opciones**, a decidir antes del preregistro:
- **(a) Validación por contraste** (mi propuesta). HCDF pasa si su cociente con las alturas reales supera al de alturas al azar, con los mismos onsets, duraciones y velocidades y promediando varias realizaciones del azar, y si el IC 95 % por pianista excluye 0. Eso mide lo que H5 necesita: que HCDF responda a las alturas y no sólo al ritmo. `density_2s` ya está entre las covariables de H5. Cambian §3, §8.3 y §11 del PLAN, y en la Task 14 `hcdf_downbeat_ratio`, que agrega la variante al azar y el bootstrap, y el test de la l. 733.
- **(b) Pasar H5 a exploratoria.**

Medí esto en JTD sin modelos, igual que lo haría `validate_hcdf.py`, así que no contamina ningún test. Pero el preregistro tiene que decir que el criterio se fijó conociendo este número. En los dos casos, "downbeats anotados" (l. 653) debería decir "estimados automáticamente (`metre_auto`)".

### N3 (menor). La cobertura del Bad Run 2 tiene tres huecos más

1. **Sólo se mira al final del barrido**, a los 200M tokens. En PRE (2B tokens, 47 h) se registra bpn a r = 1, 4 y 8 (§7.1), pero ninguna regla actúa sobre eso: la fila de H1 (l. 110) sólo dice "revisar los monitores". Propuesta: preregistrar el mismo criterio al final de PRE como regla de interpretación. Si se dispara, H1 y H2 se reportan como "el looped no usó la recurrencia", no como "la recurrencia no sirve en música". No cuesta nada.
2. **El plan B 1 se parece mucho a la configuración que falló en Huginn.** El Bad Run 2 fue pre-norm + adaptador aprendido (02, l. 134), y B1 es pre-norm + adaptador con inicialización aleatoria. El arreglo documentado es el de B2: sandwich + LR 4e-5.
   - Propuesta (opinión): si el criterio se dispara, ir directo a B1 + B2 en un solo barrido, con la grilla corrida hacia abajo, {2,5e-5; 5e-5; 1e-4; 2e-4}, porque 4e-5 queda por debajo del piso actual de 1e-4. En el caso malo ahorra ≈ 11 h.
   - Hay que aclarar si B2 se suma a B1: PLAN l. 884 dice "si sigue", y la Task 17 (l. 843) dice "o".
   - Hay que definir qué pasa si B2 también falla.
3. **B2 reintroduce una diferencia de arquitectura** entre el looped y GPT, que es justo lo que C13 quería sacar. Si se usa, el preregistro tiene que decir que L4 − G20 incluye esa diferencia de normalización. Hoy §11 sólo dice "se reporta qué se usó".

Contexto (opinión): la receta de Schwethelm (App. C.1) se probó con MuonH (PLAN l. 512), y acá se usa AdamW (l. 473). La evidencia de que pre-norm + [I‖0] + n_h aprende a usar el estado con AdamW es indirecta. Por eso N1 importa.

### N4 (menor). La deduplicación del held-out de Aria va a descartar composiciones, no sólo grabaciones

`finalize_heldout` (Task 7, l. 412–415) marca como `heldout_dup` todo archivo held-out con un match ≥ 0,08 contra algún archivo de train. El fingerprint principal compara la melodía (skyline) en alturas absolutas. En la calibración ya detecta **otra grabación del mismo tema** por encima del umbral: los "clean negatives" más altos de `notes/research/artefactos/c3.txt` (l. 12–18) son tomas distintas del mismo tema, por el mismo pianista, con el título escrito distinto.

| Pianista | Tema | Score |
|---|---|---|
| Ibrahim | "Capetown District Six" / "District 6" | 0,291 |
| Jordan | "They/The Way You Look Tonight" | 0,247 |
| Corea | Scarlatti, sonata / improvisación | 0,212 |
| Bryant | "When I Look Into/in Your Eyes" | 0,194 |
| Hyman | "Ocean Langour/Languor" | 0,159 |

En Aria eso pesa mucho. Según `metadata.json` (`aria_comp.py`):
- P-all tiene 575.980 archivos con algún segmento ≥ 0,9;
- 61.781 de ellos (10,7 %) comparten (compositor, opus, número) con otro archivo;
- es una cota inferior: sólo el 13,4 % de los archivos trae esos campos, y entre esos el 80 % tiene un hermano;
- el 36,5 % es clásico y el 30 % pop o soundtrack, donde abundan los covers.

**Consecuencias:**
- Aria-test pasa a ser "composiciones sin hermanas en Aria-train", una población distinta de P-all y más rara.
- Los tamaños, 2M + ~15M tokens, no están verificados. Un descarte del 20–50 % es plausible (opinión).

**Arreglo:**
- `finalize_heldout` reporta la fracción descartada, por género;
- §4.6 y el preregistro declaran la población;
- si Aria-test queda chico (por ejemplo, < 5M tokens), el held-out sube al 1 %.

### N5 (menor). Las cuentas de presupuesto y disco están bien, pero el "peor caso" no es el peor caso

**Presupuesto.** `budget_v2.py` reproduce 120,3 h y 142,0 h, y no encontré errores aritméticos. Pero las 142 h dejan afuera:
- las extensiones de borde, hasta 2 por brazo: ≤ 9,6 h = 2 × (0,56 + 1,38 + 1,42 + 1,42);
- cada barrido de plan B: ≈ 11,4 h = 4 × (1,42 + 1,42);
- los reinicios por divergencia: rehacer el PRE de G20, L4 o Lr cuesta 13,7–14,1 h.

Con las extensiones y B1 + B2 se llega a ≈ 174 h, sin contar reinicios. Conviene escribir "142 h sin extensiones, planes B ni reinicios".

**Validación de L4.** `h_val_pre`, en `budget_v2.py` (l. 22–27), agrega r = 1 y 8 sólo para Lr, pero §7.1 también monitorea L4 a r = 1 y 8. Son ≈ 6 min: despreciable.

**Disco.**
- Mi recuento da ≈ 9,5 GB de checkpoints permanentes y un pico de ≈ 26 GB. Es consistente con "≤ 10" y "≈ 25".
- Las cotas de la tabla de §4.7 suman 26,2 GB sin CLaMP 2 y 30,7 GB con él. Con CLaMP 2 quedarían 11,3 GB libres, a 1,3 GB del umbral de aborto.
- "Si sobran 4,5 GB" (l. 715) debería decir "por encima de los 10 GB del umbral", y conviene bajar CLaMP 2 después de `cleanup.py --phase 5`.

### N6 (menor). H3 empareja las semillas de SCR y FT por número

PLAN l. 611 exige que Δ_SCR,s − Δ_FT,s sea negativo "en los 3 pares de semillas (s = 0, 1, 2)". Pero nada empareja la semilla s de FT con la s de SCR: FT parte de un checkpoint común, y en SCR la semilla además cambia la inicialización. El emparejamiento es arbitrario, y con otro el veredicto podría cambiar.

**Arreglo.** Exigir el signo en las 9 combinaciones (s, s′), o que cada Δ_SCR,s quede por debajo de la media de Δ_FT y viceversa. Es un renglón en `did_bootstrap` o `decide` (Task 16).

### N7 (menor). H5 y JTD agrupan por pieza, contra el argumento de C6

`fit_h5` agrupa los errores por pieza (Task 15, l. 757), y en JTD el `group` del bootstrap también es la pieza (Global Constraints, l. 63). El argumento de C6 vale igual en los dos casos: las piezas de un mismo álbum o pianista comparten pianista, instrumento y transcripción. JTD tiene 1.294 extractos de 29 pianistas.

**Arreglo:**
- H5, agrupado por álbum: son 29 clusters en test, y con tan pocos es más seguro un wild cluster bootstrap (opinión);
- JTD, agrupado por pianista.

El placebo no cambia, porque desplaza dentro de cada pieza.

### N8 (menor). `ids("all")` saltea la guardia

`.ids("all")` devuelve todas las piezas, test incluido, sin chequear nada (Task 6, l. 368). Sólo `evaluate.py` lo excluye, por sus `choices`. Cualquier otro script que cargue un modelo (`generate`, `make_prompts`, `exit_analysis`, `music_metrics`) puede pedirlo.

**Arreglo.** Exigir un argumento explícito, `ids("all", model_free=True)`, y un test que verifique que ningún script que carga checkpoints llama a `ids("all"`.

### N9 (menor). H4: el PLAN y el runbook dicen cosas distintas

- PLAN §8.2 (l. 612) decide H4 con Lr-FT semilla 0 y usa las semillas 1–2 como robustez. El runbook (S2, l. 941) la decide sobre los bits promediados entre semillas. Hay que alinear uno de los dos; promediar es más estable (opinión).
- No está dicho sobre qué valores de r se toma r_mín. Si entran 16 o 24, que son descriptivos, pueden mover el umbral para r ∈ [6, 12]. Conviene fijar r_mín sobre r ≤ 12.

## 3. Respuestas a los siete puntos

1. **C13 y el Bad Run 2.** No queda bien cubierto, por tres motivos:
   - el criterio no se puede disparar (N1);
   - B1 repite en lo esencial la configuración que falló en Huginn (N3);
   - no hay regla al final de PRE (N3).

   Con esos arreglos la cadena es razonable: criterio sólo con bpn, un solo barrido de B1 + B2 con LR más baja y el confound declarado.
2. **C1 y la regla de parada.** En FT no la veo demasiado agresiva (opinión razonada):
   - todas las ramas se evalúan sobre el mismo PiJAMA-val, así que buena parte del ruido de muestreo de sus 2,7M tokens se cancela en la comparación;
   - queda el ruido de la trayectoria, y el recocido lo reduce;
   - como los horizontes se duplican, sólo puede haber un error de signo cuando dos ramas están cerca del óptimo, y ahí elegir cualquiera de las dos cuesta del orden del ruido.

   En SCR hay cuatro puntos, hasta la época 16, y la paciencia de 1 puede cortar en la época 4 por ruido. Hay dos seguros baratos: parar sólo si la rama es peor por más de 0,2 % (la misma tolerancia que r*), o usar paciencia 2 sólo en SCR. Las semillas 1–2 miden el ruido a posteriori, así que conviene reportar la dispersión de la rama elegida. No bloquea.
3. **C2.** Bien. La grilla de SCR para G20 y L4 cubre lo que importa para H3. Para G8 y Lr alcanza un solo config, porque son descriptivos. La diferencia en diferencias con IC por álbum es la prueba correcta. Sólo queda N6.
4. **C3.** El placebo circular con 99 desplazamientos es correcto: conserva la autocorrelación, y p tiene una resolución de 0,01. Los efectos fijos por decil también están bien. El problema es la validación de HCDF (N2). El agrupamiento es un detalle menor (N7).
5. **C10 y C14.** El mecanismo es correcto. Su efecto secundario es que deduplica por composición (N4), así que hay que declararlo y reportar cuánto descarta.
6. **C20.** Bien: la guardia está en la capa de datos y `jtd_eval` está en TEST_SPLITS. Que `validate_hcdf.py` use JTD antes del preregistro es correcto, porque no usa modelos. Queda el resquicio de `"all"` (N8).
7. **C4.** Es consistente:
   - el pico es de ≈ 26 GB en mi recuento, contra ≈ 25 declarados;
   - los checkpoints permanentes suman ≈ 9,5 GB, contra ≤ 10;
   - en el pico quedan ≈ 6 GB de margen sobre el umbral de aborto.

   CLaMP 2 tiene que bajarse después de la limpieza de la Fase 5 (N5).

## 4. Veredicto

**Converge.** No quedan bloqueantes, y casi todo lo de r1 está bien resuelto. Antes de implementar hacen falta sólo dos cambios:

1. **N1:** "ignora la recurrencia" pasa a ser sólo bpn(r=1) − bpn(r=4) < 1 % de bpn(r=4), sin la condición sobre las normas. Cambian PLAN §7.6, la Task 17 (l. 859) y el test de la l. 879.
2. **N2:** decidir cómo se valida HCDF. Es una decisión del usuario, porque cambia la decisión abierta 1. Cambian §3, §8.3 y §11 del PLAN y la Task 14. Hay dos opciones:
   - (a) el contraste con alturas al azar, con IC por pianista (medido: +0,076 [0,054; 0,100]);
   - (b) pasar H5 a exploratoria.

Los menores (N3–N9) se pueden resolver durante la implementación. N3.1, N6 y N9 sí tienen que estar resueltos antes del preregistro.
