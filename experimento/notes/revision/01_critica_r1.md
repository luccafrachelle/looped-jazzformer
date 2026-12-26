# 2026-12-10 — Crítica ronda 1

Revisé `PLAN.md` (v1), el plan de implementación (18 tareas y runbook), la conversación origen, los tres informes de `notes/research/`, el bench y `notes/calc/`. Rehice las cuentas y corrí estos chequeos chicos. Los scripts están en `/tmp/claude-1002/-home-lfrachelle/21110223-f54f-40f3-b71a-e78b84d16a47/scratchpad/critic/scripts/`; el scratchpad puede borrarse, así que copio acá los números que importan.

- `realblock_bench.py` (venv `~/.venvs/main`, GPU): el bloque del spec, con sandwich (4 RMSNorm), QK-norm, RoPE, SwiGLU 2048, vocabulario 676 y embedding atado ×√d. Compilación **regional** (`Block.compile()`), micro-batch 8 × 2048, AdamW fusionado, bf16. Se miden 6–8 pasos con la GPU fría (43 °C). Es mi implementación, no la final: los números son un orden de magnitud.

  | Configuración | tok/s | TFLOPS efectivos* | Memoria pico |
  |---|---|---|---|
  | G8, compilado | 109.930 | 46,0 | 5,1 GB |
  | G20, compilado | 45.041 | 46,9 | 12,5 GB |
  | L4 (r = 4), compilado | 46.258 | 49,4 | 11,0 GB |
  | Lr r = 1 / r = 2, compilado | 109.878 / 72.332 | 46,7 / 46,3 | 5,1 / 7,1 GB |
  | Lr r = 8 (BPTT completo), compilado | 25.476 | 49,1 | 19,0 GB |
  | Lr r = 12 (BPTT de las 8 últimas), compilado | 22.395 | 49,6 | 19,0 GB |
  | G20, eager | 28.356 | 29,5 | 19,3 GB |
  | L4, eager | 24.120 | 25,8 | 21,5 GB |
  | Lr r = 12, eager | OOM (23,4 GB) | — | — |

  \*Con los GFLOP/token de PLAN §6.2 y `notes/calc/rsampler.py`: r = 8 → 1,93 y r = 12 → 2,21.
- `calc_critic.py`: caché KV, checkpoints y disco, tamaño de Aria-val, costo de la validación y conteos de test.
- `rho_pred.py`: el ρ que predice la ley de Schwethelm et al.
- `tokcheck.py`, `ts_jitter.py`, `enc_speed.py` (venv de `research_tok`, con `-I`): layout del vocabulario TSD, brechas entre onsets en la grilla de 10 ms (300 piezas de Kong, 300 de Aria aleatorio y 300 de Aria jazz) y costo de `encode`.
- Lecturas para verificar citas:
  - Schwethelm et al., arXiv 2604.21106 (HTML): §3.1, §4.1, App. C.1, C.2 y E.
  - Parcae, arXiv 2604.12946 (HTML): §3 (Tabla 2), App. H, I y Q.

Severidad: **bloqueante** = invalida una conclusión o hace fallar el runbook tal como está escrito; **importante** = cambia resultados o costo; **menor** = el resto.

---

## Bloqueantes

### C1. FT y SCR: el early stopping sobre un decaimiento lineal largo mezcla "mejor época" con "cuánto se recoció cada brazo"

- **Dónde:** PLAN §7.4 (l. 479–480), §7.5 (l. 488–489); Task 11 (`wsd_lr` con `decay_frac = 1.0` + early stopping).
- **Problema:**
  - El LR baja linealmente hasta 0 recién en la época 8 (FT) o 20 (SCR), pero se usa el mejor checkpoint en val, con paciencia de 1 época.
  - El brazo que sobreajusta antes se detiene con el LR todavía alto y sin recocer. El que sobreajusta después llega más recocido.
  - Esa diferencia se suma a la de arquitectura y empuja en la dirección de las hipótesis. G20 (142M parámetros sobre ~21M tokens por época, l. 475) es el candidato natural a sobreajustar primero, así que el sesgo favorece a L4 en H3 y en el ρ de FT.
  - Con early stopping, SCR además deja de ser iso-tokens.
- **Evidencia:**
  - LR relativo al pico en FT: 1 − (s − 100)/1.180, con 160 pasos por época (l. 475), warmup de 100 y 8 épocas = 1.280 pasos (l. 479).
    - Si G20 toca fondo en la época 2 (paso 320), se evalúa con el 81 % del pico.
    - Si L4 lo hace en la época 4 (paso 640), con el 54 %.
  - En SCR (warmup de 200, 3.200 pasos, l. 488): época 4 → 85 %; época 8 → 64 %.
  - Buena parte de la ganancia final llega en el enfriamiento: "The cooldown phase initiates a sharp decrease in loss … to match cosine" (Hägele et al. 2024, arXiv 2405.18392, §3.1, Fig. 3). Según su §3.2 (Takeaway 3), un enfriamiento de menos del 20 % de los pasos alcanza la pérdida final de coseno. El plan usa ese mismo WSD en PRE (§7.1, l. 431).
  - **Opinión:** en este dominio la magnitud no está medida, y puede ser del orden de las diferencias esperadas entre brazos. El barrido de la Fase 3 la mide gratis: bpn de Aria-val al empezar y al terminar el 20 % final.
- **Propuesta:** un horizonte con decaimiento completo, elegido en val con el mismo procedimiento en todos los brazos.
  - **(a) WSD con ramas** (para SCR):
    - LR constante después del warmup.
    - Desde las épocas {2, 4, 8, 16}, una rama que decae linealmente a 0 en el 20 % de los pasos transcurridos.
    - Se elige la mejor rama en val.
    - Costo: +≈ 30 % de SCR.
  - **(b) Para FT,** cambiar el eje de dropout de la grilla por E_max ∈ {1, 3} épocas con decaimiento a 0 y sin early stopping.
    - Son 2 LR × 2 E_max = 8 épocas por brazo, contra hasta 32 hoy.
  - Reportar los tokens hasta el checkpoint elegido de cada brazo.

### C2. H3 depende de un ρ que en SCR probablemente no exista, y la regla de ampliación mide el ruido con la vara equivocada

- **Dónde:** §3 H3 (l. 95); §7.5, regla de ampliación (l. 490–494); §8.2 (l. 530); Task 16 (`rho_bootstrap`); Task 17 (`select_ft.py --scr-rule`).
- **Problema:**
  1. ρ_SCR = (bpn_G8 − bpn_L4)/(bpn_G8 − bpn_G20) exige que G20 le gane a G8 por más de 2 EE.
     - En SCR, G20 tiene ≈ 6,7 parámetros por token de una época de PiJAMA-train (142M / ~21M, l. 475), y la idea de fondo de H3 es justamente que sobreajusta.
     - Si G20 ≥ G8, ρ = nan y H3 queda sin respuesta en el caso más favorable al looped.
     - `stats.py` no tiene ninguna función que compare ρ_SCR con ρ_FT.
  2. La regla compara |bpn(L4) − bpn(G20)| con 2 × el desvío entre semillas **de FT** de G20.
     - Esas semillas parten del mismo checkpoint de PRE y sólo cambian el orden de datos, los aumentos y el dropout.
     - Su desvío es mucho menor que el de SCR, donde cambia la inicialización (opinión fundada en el diseño).
     - Con un umbral tan chico, "G20 gana con claridad" se declara con demasiada facilidad, y H3 se reporta "no" con una sola semilla (l. 494).
  3. En SCR, la LR pico es "la de PRE del brazo", con dropout fijo de 0,1 (l. 487), sin elegir nada en val.
     - Esa LR se eligió para 2B tokens de Aria, sin repetir datos.
     - **Opinión:** con ~21M tokens × 20 épocas, el óptimo puede moverse de forma distinta por brazo, y H3 compara justamente brazos en SCR.
- **Evidencia:** las cuentas de arriba y la estructura de §7.4–7.5 (l. 486–494).
- **Propuesta:**
  - Redefinir H3 como diferencia en diferencias. Con Δ_reg = bpn(L4) − bpn(G20) en cada régimen, H3 es Δ_SCR < Δ_FT, con IC por bootstrap sobre las semillas de cada régimen. El contraste existe aunque G20 pierda contra G8.
  - Dejar ρ_SCR como descriptivo cuando exista.
  - Correr siempre las semillas 1 y 2 de SCR para G20 y L4. Son 4 corridas de ≈ 2,8 h a 20 épocas (419M tokens × 1,04–1,07 GFLOP/token a 43 TFLOPS), o sea ≈ 11 h, menos con early stopping; ya entran en el "SCR ampliado" de l. 760. Usar su desvío como vara.
  - Definir la brecha train–val sobre un subconjunto fijo de train, sin aumentos ni dropout.
  - En SCR, probar al menos {1×, 0,5×} la LR de PRE para G20 y L4, y elegir en val. Son 2 corridas más, ≈ +6 h; con las ramas de C1 se puede elegir en las primeras épocas.

### C3. H5: con unos 728k tokens de altura, "coef(HCDF) > 0 con IC que excluye 0" va a cumplirse con cualquier confusión residual

- **Dónde:** §8.3 (covariables, l. 556–565; modelo primario, l. 567; análisis secundarios, l. 569–574); Task 15 (`covariates`, l. 680; `fit_h5`).
- **Problema:**
  1. **Potencia.** PiJAMA-test tiene ≈ 22,3 h (01_datos l. 152) × 9,07 notas/s (01_datos l. 116) ≈ 728k tokens Pitch. Aun agrupando por 269 piezas, un coeficiente estandarizado de 0,01–0,02 puede salir significativo. El criterio no separa un efecto musical de un residuo.
  2. **Entropía.** La salida por KL depende de la entropía de forma no lineal, y el control es lineal.
  3. **Falta la posición dentro del grupo de onset.**
     - Como las notas se ordenan por altura, el primer Pitch tras un TimeShift es la nota más grave, que en un cambio armónico suele ser el bajo. Es la decisión difícil.
     - Dado el bajo, las demás notas del acorde son casi deterministas.
     - Sobre tokens Pitch, `prev_type` ∈ {TimeShift, Duration} es exactamente "primera nota del grupo de onset" en la grilla de 10 ms, por la gramática `[TimeShift*] Pitch Velocity Duration` (§5.3, l. 323). La variable ya existe en `covariates` (Task 15, l. 680), pero no entra en el modelo primario.
  4. **Jitter.** Los "grupos de onset" de 10 ms se parten por jitter. La brecha entre onsets distintos consecutivos es de exactamente 10 ms en el 21,5 % de los casos en Kong, el 23,9 % en Aria aleatorio y el 27,0 % en Aria jazz; ≤ 30 ms en el 29,9 %, 34,0 % y 38,6 % (`ts_jitter.py`, con el pipeline de §5.3 y `fold()`).
     - Por eso el análisis secundario "TimeShift o Pitch después de Duration" (l. 572) mide sobre todo ese jitter, no "si el acorde terminó".
     - De paso: notas por grupo, 1,39 en Kong contra 1,20 en Aria.
  5. **HCDF sin validar.** HCDF no se validó en piano jazz transcrito.
- **Propuesta** (todo preregistrable y barato en CPU):
  - Un umbral de tamaño de efecto además del IC: coeficiente estandarizado ≥ 0,05, o ≥ 0,25 vueltas de diferencia entre tokens de HCDF alto y bajo, emparejados por decil de entropía.
  - Controlar la entropía y la sorpresa con efectos fijos por decil (o splines) en lugar de un término lineal.
  - Agregar `first_in_onset_group` y `n_notes_in_group`, con grupos definidos con tolerancia de 30 ms. Redefinir con la misma tolerancia el análisis de "acorde terminado".
  - **Placebo:** el mismo modelo con HCDF desplazado ±2 s dentro de la pieza. Si su coeficiente se parece al real, el efecto sale del suavizado y la autocorrelación.
  - **Validar HCDF con JTD,** que trae downbeats anotados: la tasa de picos de HCDF tiene que subir alrededor de los downbeats.
  - Fijar qué semilla de Lr-FT se usa: la 0, con las semillas 1–2 como robustez.

### C4. Disco: tal como está especificada la Task 11, el barrido de LR solo ya llena el disco

- **Dónde:** §4.7 (l. 231–240); Task 11 (l. 542); regla "aborta si quedan < 10 GB" (Global Constraints, l. 61). Esa regla tampoco coincide con PLAN l. 240, que sólo dice "avisar".
- **Problema:**
  - La Task 11 deja en cada corrida `last.pt` y `decay_start.pt` completos (pesos + Adam) además de `final.pt`, y ninguna tarea los borra.
  - PLAN dice "al terminar, sólo los pesos", pero ni así entra.
  - Ninguna tarea implementa el borrado del tarball de Aria. Además, la regla lo borra "tras verificar el memmap" sólo si el disco baja de 15 GB, y en ese momento todavía sobra espacio.
- **Evidencia** (`calc_critic.py`):
  - Tamaño de un checkpoint completo: 0,69–0,70 GB para G8, L4 y Lr; 1,70 GB para G20. Sólo los pesos en fp32: 0,23 y 0,57 GB.
  - Espacio libre al empezar la Fase 2 ≈ 42 − (5,4 del tarball + ~9 de tokens de PRE + 0,3 de PiJAMA/JTD + ~1 del venv) ≈ 26 GB. Tomo los 42 GB libres del encargo; §4.7 dice 43. Contando el umbral de 10 GB, quedan **≈ 16 GB utilizables**.
  - Barrido (12 corridas) con los archivos de la Task 11: **26,5 GB**. Aborta durante el barrido de G20.
  - Aun con la retención de PLAN (sólo pesos fp32) el total es 21,8 GB > 16:
    - barrido: 3,8 GB;
    - PRE: 5,1 GB (final + `decay_start` completo para poder extender D);
    - FT: 7,6 GB;
    - SCR: hasta 5,4 GB.
- **Propuesta:**
  - En `train()`, al marcar DONE, borrar `last.pt`.
  - Guardar `final.pt` y `best.pt` en bf16.
  - Borrar los checkpoints del barrido después de `select_lr`.
  - Conservar `decay_start.pt` completo sólo en PRE.
  - Borrar el tarball apenas se verifica el memmap (5,4 GB).
  - Con todo eso, el total queda en ≈ 10,9 GB.
  - Agregar al runbook `df -h` y la limpieza entre fases.

### C5. La generación especificada se queda sin memoria por la caché KV

- **Dónde:** §8.4 (100 prompts × 2 muestras, l. 588–589; 5 por prompt para FMD, que es opcional, l. 623); Task 13 (l. 607 y 618):
  - `KVCache` preasignado a T_max, con una caché por par (iteración ≤ r_max = 16, capa del núcleo);
  - `generate.py` "con todos los prompts en un batch".
- **Evidencia:** K + V en bf16 ocupan 2 × 2048 × 768 × 2 B = 6 MiB por capa y por secuencia.
  - G20, o L4/Lr con r = 4: 120 MB por secuencia → **B = 200: 23,4 GB**.
  - Looped con cachés hasta r_max = 16 (68 capas): 408 MB por secuencia → **B = 100: 39,8 GB**; para FMD (B = 500): 199 GB.
  - Lr@r* con r* = 8: B = 100 → 21,1 GB.
  - Los "0,2 GB por secuencia" de `02_looped` (sección A, punto 13: r = 8) son correctos; el problema es el tamaño del batch.
- **Propuesta:**
  - Darle a `generate()` un `max_batch` (por ejemplo 32).
  - Reservar cachés sólo hasta el r que se usa. r_max hace falta únicamente en el modo adaptativo, que ya corre con batch 1.
  - Agregar un test que verifique que la memoria reservada crece con r y no con r_max.
  - Acotar r* (C12).

---

## Importantes

### C6. La inferencia sobreestima la precisión: el bootstrap es por piezas y las semillas de FT no miden la varianza que importa

- **Dónde:** §8.2 (l. 530–537); Task 16 (`paired_bootstrap`, `decide`).
- **Problema:**
  1. Las 269 piezas de test salen de 29 pares pianista–álbum (28 títulos de álbum) y 25 pianistas. Las de un mismo álbum comparten pianista, piano, toma y transcripción, así que remuestrearlas como independientes achica el IC. La concentración es alta:
     - En test, los 3 pianistas con más temas suman el 26 %: Teddy Wilson 26, Dick Hyman 24 y Fred Hersch 21.
     - En val, Art Tatum solo es el 17 % (47 temas). Son los vols. 1, 3 y 5 de *The Art Tatum Solo Masterpieces*; el vol. 6 está en test y los vols. 2, 4 y 7 en train.
  2. Las 3 semillas de FT comparten el checkpoint de PRE, así que "mismo signo en las 3 semillas" casi no agrega exigencia. La varianza que importa para comparar arquitecturas, la de PRE, no se mide. El plan dice "El ruido de semilla se estima con FT y SCR" (l. 536), pero las semillas de FT no tocan el preentrenamiento, y las de SCR sólo se corren si lo pide la regla de §7.5.
- **Evidencia:** conteo sobre `notes/research/artefactos/pijama_album_disjoint_split.csv`.
  - Mi normalización de títulos encuentra 70 temas de test con título en train (el plan dice 76), 10 de ellos del mismo pianista.
- **Propuesta:**
  - IC principal con **bootstrap por álbum** (remuestrear los 29 álbumes con sus piezas); el de piezas, como secundario.
  - Escribir en el preregistro que las semillas de FT sólo controlan el ruido de FT.
  - Para acotar el ruido de PRE hay dos opciones baratas:
    - repetir con semilla 1 la LR elegida de cada brazo en el barrido (≈ 4,6 h);
    - o una segunda semilla de PRE de G8 a D completo (≈ 5,4 h).
  - **Opinión:** con efectos de ≈ 0,5 bits/nota (iso-FLOPs), H0–H2 van a sobrevivir; el riesgo está en ρ y en H3.

### C7. H2 casi no se puede refutar: "0 < ρ < 1" vale en todos los escenarios plausibles

- **Dónde:** §3 H2 (l. 94).
- **Problema:**
  - La expectativa del propio plan (pierde a igual FLOPs y gana a igual parámetros) ya implica 0 < ρ < 1.
  - Lo interesante es si la música se aparta de lo que pasa en texto.
- **Evidencia:**
  - Con L = E + A(N_once + r^φ·N_rec)^−α y φ = 0,459 [0,41; 0,53] (Schwethelm, verificado en el informe 02), N_eff(L4) = 4 + 4^φ·4 = 11,6 capas.
  - Eso da un **ρ predicho de 0,41–0,46**, y de 0,36–0,53 para α ∈ [0,1; 0,5] (`rho_pred.py`).
  - Kolokolov: el looped recupera "24–35 %" de la ganancia de duplicar la profundidad (02, sección C, Q4).
- **Propuesta:**
  - Preregistrar ρ_texto ≈ 0,43 [0,36; 0,53] como referencia, con esta lectura:
    - IC de ρ por encima de 0,53 → el looped rinde más en música que en texto;
    - por debajo de 0,36 → rinde menos;
    - adentro → como en texto.
  - Opcional: estimar φ_música con Lr a varios r.

### C8. Las grillas de LR no se solapan, y la regla de borde agrega un solo valor

- **Dónde:** §7.2 (l. 452–465); Task 17 (`select_lr.py`).
- **Problema:**
  - Grillas actuales: looped {1e-4, 2e-4, 4e-4}; G20 {3e-4, 6e-4, 1,2e-3}.
  - Si el óptimo del looped es 8e-4 o más, la regla "agregar el siguiente valor una vez" lo deja en 8e-4 como máximo, y queda penalizado por construcción.
- **Evidencia:** es mixta.
  - **Parcae, Tabla 2 (§3):** el RDM estilo Huginn, con pre y post norm, sólo converge con 2e-4 de {2e-4…1e-3}. Parcae, que normaliza la entrada inyectada como nuestra n_e, converge con las cinco.
  - **Schwethelm, App. E:** con MuonH, looped y no-looped "convergen a un óptimo compartido", y la LR transfiere entre anchos y horizontes (regret ≤ 0,005 nats).
  - Nuestro looped es un híbrido de esas recetas: n_e (Parcae), [I‖0] (Schwethelm), QK-norm y sandwich (Huginn).
- **Propuesta:**
  - Grillas de 4 puntos que se solapen:
    - looped: {1e-4, 2e-4, 4e-4, 8e-4};
    - G20: {2e-4, 4e-4, 8e-4, 1,6e-3};
    - G8: {4e-4, 8e-4, 1,6e-3, 3,2e-3}.
  - Regla de borde iterada, hasta 2 extensiones o hasta que el vecino diverja.
  - Costo: ≈ +4,6 h.

### C9. La regla de divergencia cubre sólo al looped, no dice desde dónde se retoma, y la cola no la aplica

- **Dónde:** §7.6 (l. 503); §11, fila "El looped diverge o colapsa" (l. 776); Task 11 (código de salida 3); Task 17 (`run_queue`, l. 760–764: saltea DIVERGED y sigue); runbook ("no se monitorean", l. 820).
- **Problema:**
  - La única regla es la de l. 776: "Bajar la LR a la mitad. Si persiste, usar la inyección restringida de Parcae", y vale sólo para el looped. Le falta decir:
    - si se reanuda desde `last.pt` o se reinicia desde cero;
    - qué pasa si diverge un GPT;
    - qué hacer con un pico sin NaN que no se recupera, que hoy sólo queda en `log.csv` (l. 503).
  - Nada la ejecuta: `run_queue` saltea las corridas con `DIVERGED` y sigue. Si L4 diverge en la hora 3 de una cola de 46 h, recién se descubre al final, y la reparación queda fuera de esas 46 h.
  - Bajar la LR sólo en el looped rompe la simetría de "cada brazo con su mejor LR del barrido".
  - La LR se eligió con 200M tokens, y en los looped la inestabilidad aparece tarde: Parcae agregó la norma de la entrada por picos tardíos a 1,3B (02, sección A, punto 2).
- **Propuesta:** una regla preregistrada y simétrica.
  - **Disparadores:** DIVERGED, o una pérdida que no vuelve a la media móvil en 500 pasos después de un pico.
  - **Acción:** reiniciar desde cero con el siguiente valor inferior de la grilla de ese brazo, y reportarlo.
  - **En `run_queue`:** que encole la corrida automáticamente y escriba una marca `ALERT`.
  - **En el runbook:** una mirada diaria a `runs/*/log.csv`.

### C10. La validación no está presupuestada, y Aria-val es diez veces más grande de lo que dice el plan

- **Dónde:** §4.6 (l. 217: "2M tokens fijos"); §7.1 (l. 436–440); tabla de tiempos de §10; Task 7 (l. 381: `% 200 == 0`); Task 11.
- **Evidencia** (`calc_critic.py`, forward a 45 TFLOPS):
  - El 0,5 % de los archivos del pool son **18–22M tokens**, no 2M, y ninguna tarea toma un subconjunto de 2M.
  - **PRE** (validación cada 500 pasos): con Aria-val completo, el sobrecosto es del 12–14 % para G8, G20 y L4 y del **45 % para Lr**, porque Lr se evalúa a r ∈ {1, 4, 8}. Con 2M tokens baja al 2–3 % y al 8 %.
  - **FT/SCR** (PiJAMA-val, 2,7M tokens, cada ¼ de época): 16–19 % para G8, G20 y L4 y **59 % para Lr**.
  - Nada de esto está en las ≈ 91 h.
- **Propuesta:**
  - Aria-val = un subconjunto fijo de 2M tokens para monitorear y elegir LR. El resto queda como Aria-test (C14).
  - Early stopping de Lr sólo a r = 4; r = 1 y r = 8, cada 4 evaluaciones.
  - Sumar ≈ 6–10 h a la tabla.
  - Que la regla de D de `bench.py` incluya el costo de validación.

### C11. El throughput y la memoria salen de un bloque simplificado, y el plan B "eager" está subestimado a la mitad

- **Dónde:** §2 (tabla, l. 64–75); §6.5 (l. 416); §11 (l. 779: "eager (+25–35 % de tiempo)").
- **Evidencia:** mi bench (tabla del principio).
  - **Compilado:**
    - G20 rinde 45,0k tok/s y L4 46,3k: un 10 % y un 11 % menos que el bench del plan, que usó GELU, 2 normas y compilación del grafo entero.
    - Lr a r = 8–12 ocupa **19,0 GB**, no los 15–16 estimados.
    - Con 46–49,6 TFLOPS medidos, el supuesto de 43 deja un margen de ≈ 7–15 %, no del 15 %.
    - La Fase 0 ya prevé medir con el bloque real (l. 665). Eso corrige el throughput, pero no el plan B eager ni la memoria de Lr.
  - **En eager:**
    - G20 cae a 28,4k (**−37 %**, o sea +59 % de tiempo) y L4 a 24,1k (**−48 %**, +92 %), con 21,5 GB.
    - Lr a r = 12 no entra en memoria.
- **Propuesta:**
  - Si compile falla, el plan B es checkpointing por iteración + micro-batch 4 + D = 1B, no "eager +25–35 %".
  - En la Fase 0, medir con `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` y con la validación en el mismo proceso: Lr queda a ~5 GB del límite.
  - La regla de D absorbe el resto.
  - **A favor:** en esta máquina, la compilación regional anda sin `CC` porque el stub de Triton ya está en caché (`~/.triton/cache/…/cuda_utils…so`), y r no provoca recompilaciones.

### C12. Para Lr no está definido a qué r se elige casi nada

- **Dónde:** §7.2 (elección de LR); §7.4 (early stopping y config de FT); §8.2 (r*); §8.3; Tasks 11, 15 y 17.
- **Problema:**
  - La LR, el early stopping y el config de FT de Lr se eligen "por bpn", sin decir a qué r.
  - r* = "el mejor r en val" sobre {1…24}: por ruido puede salir 16 o 24, que están fuera de lo entrenado (tope 12), y eso encarece la generación (C5).
  - No se dice qué semilla de Lr-FT alimenta r*, τ* y H5.
- **Propuesta:**
  - Todas las selecciones de Lr, a r = 4 (la media de entrenamiento).
  - r* = el menor r ≤ 12 cuyo bpn en val queda a ≤ 0,2 % del mínimo (umbral: opinión).
  - r*, τ* y H5 sobre la semilla 0, con las semillas 1 y 2 como robustez.

### C13. El bloque sandwich se valida en el brazo equivocado, y la justificación por Gemma no aplica

- **Dónde:** §6.1 (l. 368); Fase 2, paso 3 (l. 717).
- **Problema:**
  - El sandwich de Huginn normaliza **el propio stream residual** después de cada subcapa, x̂ = n₂(x + Attn(n₁x)), al estilo post-LN.
  - Gemma 2 normaliza la *salida de la subcapa* antes de sumarla, x + n_post(Attn(n_pre x)): su residual no se normaliza.
  - **Opinión,** fundada en lo que se sabe de post-LN (Xiong et al. 2020, arXiv 2002.04745): normalizar el residual pesa más cuanto más profunda es la red. Si perjudica a algún brazo, es a G20, no a G8.
  - El chequeo de la Fase 2 no detectaría un G20 debilitado: es sobre G8, con 100M tokens, sin LR definida y sin regla de decisión.
  - Un G20 debilitado achica el denominador de ρ y favorece al looped en H2.
- **Evidencia:**
  - Las fórmulas de §6.1.
  - Schwethelm, App. C.1: pre-norm dentro de los bloques + una RMSNorm "al final de cada iteración". No es sandwich, aunque l. 44 lo presenta como "la receta de Schwethelm" (C23).
- **Propuesta:**
  - Hacer el chequeo con G20 dentro del barrido: G20 pre-norm a su mejor LR, ≈ +1,3 h.
  - Preregistrar la regla: si G20 pre-norm gana por más de 0,5 % de bpn en Aria-val, los GPT usan pre-norm + QK-norm (cada familia con su mejor bloque) y se reportan las dos variantes.
  - Corregir las citas de §1 y §6.1.

---

## Menores

### C14. Aria-val hace de validación y de "test" de PRE, y puede tener casi-duplicados de Aria-train

- **Dónde:** §7.2, §10 Fase 4 (l. 735: "H0 se cumple en Aria-val"); §3 H1 "en PRE".
- **Problema:**
  - La misma partición elige la LR y decide H0 y H1 en PRE.
  - Pruned admite hasta 10 archivos por obra (01_datos §2, l. 47), y la misma grabación puede estar subida más de una vez, porque Aria deduplica sólo por metadatos de composición (01_datos §4, l. 93). Eso favorece a los modelos que memorizan.
  - No se dice si las afirmaciones de PRE se miden en Aria-val o en PiJAMA-test zero-shot.
- **Propuesta:**
  - Separar un Aria-test: el resto de los ~20M tokens de C10.
  - Deduplicarlo contra Aria-train con el mismo fingerprint: índice de ~3k archivos y consulta del pool, ~10 min de CPU.
  - Fijar en el preregistro dónde se mide cada afirmación de PRE.

### C15. Interfaces y orden del plan de implementación

- **Task 15** consume `--per-token` de la Task 12, que no lo define. Además hay que alinear las ventanas de G20 y de Lr por `abs_index`.
- **Task 11** usa `evaluate.evaluate_pieces`, que es de la Task 12 y viene después. Hay que invertir el orden.
- **Task 2**, `test_fold_matches_reference`: importa por ruta `pedal_compare.py`, que ejecuta su CLI al importarse.
  - Lo verifiqué: `ValueError` en la línea 85 del script.
  - Hay que extraer `fold()` con `ast` o copiarla como fixture.
- **Task 1**, `check_env.py`: no verifica que `CC` esté resuelto, aunque §13 lo pide.
- **FT/SCR:** falta la correspondencia paso → índices de `JazzWindows` para reanudar en forma exacta. Sólo PRE tiene `step_batches`.
- **Task 9**, `test_readout_all_last_equals_forward`: sólo compara la última lectura, y H5 depende de que `all[i−1] == forward(r=i)` para todo i.
- **Task 13:** en el modo adaptativo, cada iteración pasa por la coda para medir el KL. Si esas lecturas de prueba agregan K/V a la caché de la coda en vez de sobrescribir la posición, la caché se corrompe, pero el error recién se ve en los tokens siguientes. Los tests de salida adaptativa (`test_adaptive_tau_zero_equals_rmax`, l. 625) tienen que generar varios pasos, no uno.

### C16. Partes del spec que ninguna tarea implementa

- La variante de fingerprint de 8-gramas sin voto y el informe de la banda 0,04–0,08 (§11, fila 2).
- Los criterios de §5.5 y de la salida de la Fase 1:
  - error de onset contra las notas originales (media ≤ 3,5 ms, p95 ≤ 5,5 ms);
  - ida y vuelta en 1.000 piezas reales por fuente.
- En §8.3: c_t y los τ de Huginn (5e-4 y 1e-3).
- bpn a r = 1 y r = 8 como monitor de L4 (§7.6).
- El borrado del tarball (§4.7).
- Los procedimientos estadísticos de H3 (C2) y de H4 (C18).

### C17. Las decisiones de la Fase 2 y del monitor de recurrencia no tienen umbral

- **Dónde:** "G8 sandwich ≈ G8 pre-norm" (l. 717; ver C13); "si a los 200M tokens sigue ignorando la recurrencia" (§6.3, l. 389).
- **Propuesta:** fijar el criterio de antemano. Por ejemplo, si al final del barrido bpn(r=1) − bpn(r=4) < 1 % y ‖W_h‖/‖W_e‖ < 0,1, se cambia la inicialización en L4 y Lr.

### C18. H4 y H6 no tienen procedimiento estadístico; la prueba de escucha tiene poca potencia

- **H4:** "no sube más de 0,5 %" no tiene IC. Proponer un bootstrap de piezas sobre bpn(r) − mín.
- **H6:** es una hipótesis nula. Hay dos salidas:
  - formularla como equivalencia, con margen preregistrado (TOST);
  - o declararla descriptiva.
- **Escucha:**
  - Con 10–20 oyentes × 4 juicios por tipo de par hay 40–80 juicios por tipo.
  - Test binomial exacto de dos colas con potencia del 80 % (cuenta propia, scipy):
    - en el primer paso de Holm (α = 0,05/6), sólo se detectan preferencias de ≥ 70 % (n = 80) a ≥ 77 % (n = 40);
    - en el último paso (α = 0,05), de ≥ 66–72 %.
  - **Opinión:** G20 contra L4, a igual FLOPs, no va a llegar a eso. Conviene decirlo de antemano.
  - Las fuerzas de Bradley–Terry ya llevan IC por bootstrap sobre oyentes (l. 638). En cambio, el test binomial por tipo de par (l. 639) junta los juicios de todos los oyentes como si fueran independientes, y no lo son. Usar el mismo bootstrap por oyente también para cada par.

### C19. Las ventanas de FT y SCR casi nunca ven BOS ni EOS, y la evaluación los usa

- **Dónde:** §5.4 (l. 334); Task 8 (`JazzWindows`, l. 416).
- **Evidencia:**
  - P(k₀ = 0) ≈ 1/(n − 559) ≈ 0,05 % por ventana (n medio = 2.567 notas).
  - EOS entra sólo si las últimas 560 notas caben en 2049 tokens (≤ 3,66 tokens/nota).
  - En SCR, el modelo nunca aprende qué sigue a BOS ni a predecir EOS, pero la evaluación puntúa ambos.
  - El efecto es chico (≈ 1 token por pieza de ~9.600), pero sesga SCR frente a FT, que ya lo aprendió en PRE.
  - Las notas de los extremos de cada pieza quedan submuestreadas.
- **Propuesta:**
  - k₀ = 0 con probabilidad del 5 %, y permitir k₀ hasta n − 1, rellenando con PAD.
  - O sacar del bpn a BOS/EOS y a los primeros 64 tokens de cada pieza, en todos los brazos.

### C20. La guardia de test está incompleta

- **Problema:**
  - En la Fase 6 del runbook, `make_prompts` lee PiJAMA-test antes de `prereg.py`.
  - `exit_analysis.py --split test`, `generate.py`, `music_metrics.py --real` y `adaptive_decode.py` no pasan por `check_test_access`.
  - No se dice de dónde salen los prompts de los 5 MIDIs de la Fase 2 (PLAN l. 716; runbook, l. 826). El único generador de prompts, `make_prompts` (Task 13), escribe prompts de test (`data/prompts/test_prompts.npz`).
- **Propuesta:**
  - Poner la guardia en la capa de datos: `NoteStore`/`TokenStore` con `.ids("test")`.
  - Crear los prompts después del preregistro.
  - Sacar las muestras de la Fase 2 de val.

### C21. El runbook no alcanza para correr sin pensar

- `select_lr.py` sale con código 2 cuando aplica la regla de borde, y el runbook no dice qué hacer: generar el config, correrlo y volver a elegir.
- `prereg.py` "se niega a correr si el árbol de git está sucio" (Task 16, l. 716), y `results/*.json` no está ignorado (el `.gitignore` de la Task 1, l. 132, sólo excluye `results/audio/`) ni se commitea en ningún paso. Falta un `git add results && git commit` antes de `prereg.py`.
- "`evaluate.py --split test` para todos los brazos": no dice si incluye PRE, FT (3 semillas) y SCR.
- `make_prompts` no es un script.
- No hay chequeo de disco ni limpieza entre fases (C4).
- **Riesgo no listado:** que la laptop se suspenda (tapa, perfil de energía) en medio de una cola de 46 h. Envolver `run_queue` en `systemd-inhibit --what=sleep:idle`.

### C22. Cosas de la conversación origen que se perdieron sin decirlo

- **Notas guía:** el análisis de 3.ª y 7.ª desapareció (origen, Respuesta 2, l. 98: notas guía 3ª/7ª "es un resultado publicable"). Se puede hacer como exploratorio con los acordes estimados de §8.4: ¿la altura predicha es 3.ª o 7.ª del acorde estimado?
- **Formación:** la pregunta final de la Respuesta 1 (l. 54: "¿piano solo, una línea de improvisación sobre acordes o un combo multipista?") no quedó contestada.
  - El usuario respondió "me refiero a la a" (l. 58). La Respuesta 2 lo leyó como el sentido (a) de "loop transformer" (Respuesta 1, punto 4), y el cómputo se contestó en el Mensaje 3 (l. 103).
  - El plan asume piano solo, cosa razonable por los datos. Escribirlo en §1 y confirmarlo con el usuario.

### C23. Citas imprecisas en §1

- **l. 43, "Truncar… perjudica la extrapolación (Parcae)".**
  - Parcae App. H dice que el sampler anterior perjudica la extrapolación al "truncar y comprimir" la distribución de recurrencias. Habla del muestreo de r, no del BPTT.
  - Parcae mismo trunca el BPTT (μ_bwd = ⌈μ_rec/2⌉, App. I).
  - Su App. I encuentra que subir μ_bwd mejora en forma monótona. Eso apoya el BPTT completo, pero por otra razón.
- **l. 44, el sandwich como "lo que estabilizó Huginn y Parcae, y la receta de Schwethelm".**
  - Schwethelm usa pre-norm + una RMSNorm al final de cada iteración (App. C.1), no sandwich (C13).
  - Parcae atribuye su estabilidad a la inyección restringida y a la norma de la entrada. Su línea de base con pre+post norm (RDM, estilo Huginn) es la que sólo converge con 2e-4 (Tabla 2, §3).
  - Lo que sí es de Schwethelm, y lo verifiqué, es [I‖0] con h₀ = e (App. C.1). Según C.2, arrancar con ruido es 0,011 nats peor.

### C24. La extensión G8×2,5 necesita más datos de los que hay

- **Dónde:** §14.1.
- **Problema:** con D = 2B, G8×2,5 necesita 5B tokens, más que P-all (3,5–4,5B). Repetiría datos (≈ 1,1–1,4 épocas), lo que cambia la comparación.
- **Propuesta:** decirlo, o definir la extensión con D = 1,5B.

---

## Lo que está bien y no hace falta tocar

- **Datos:**
  - El split por álbum, agrupando duplicados.
  - El control de fuga con un fingerprint calibrado contra las dos transcripciones de PiJAMA. Con umbral 0,08 pierde el 1,4 % de los positivos y tiene un 0,79 % de negativos limpios por encima (`c3.txt`). Se aplica contra todo PiJAMA + JTD.
  - Usar Kong y no Hawthorne, y recortar los aplausos.
- **TSD de 10 ms sin BPE.** Verifiqué:
  - vocabulario de 676 tokens con layout contiguo: PAD/BOS/EOS 0–2, Pitch 3–90, Velocity 91–115, Duration 116–395, TimeShift 396–675;
  - `TimeShift_4.1.10` = 205 ticks;
  - un silencio de 14 s se codifica como 600 + 600 + 200 ticks;
  - las duraciones > 2 s se redondean a 50 ms (203 → 205).
  - También está bien plegar el pedal igual en todas las fuentes.
- **Contabilidad:**
  - Rehice 0,42 / 1,04 / 1,07 / 1,05 GFLOP/token y 0,069 + 0,072·r.
  - Parámetros: 56,6 / 141,6 / 57,8M sin embedding (+0,52M de embedding).
- **Muestreo de r:** reproduje media 3,98, P(r = 1) = 0,103 y P(r > 8) = 0,049.
- **[I‖0] con h₀ = e:** es la receta de Schwethelm, verificada.
- **Compilación regional:** funciona en esta máquina, a 46–50 TFLOPS con el bloque real, y Lr a r = 12 entra (19 GB). Con la validación acotada (C10), las ≈ 46 h de PRE son realistas.
- **CPU de la pasada de Aria:** `encode` tarda ≈ 10 ms por archivo, así que 658k archivos son ≈ 7 min con 16 procesos. La estimación de 20–40 min alcanza.
- **Protocolo:**
  - orden de datos común entre brazos;
  - reanudación exacta;
  - preregistro con sha256;
  - test con título disjunto;
  - evaluación con paso 1024;
  - bpn + bits/s + nats/token;
  - pisos de n-gramas.
- **"Deepest available":** copiar las K/V de la salida a las cachés más profundas implementa bien la política de Huginn.

---

## Tres preguntas para decidir antes de implementar

1. **¿Cuál es la pregunta principal: eficiencia (H2/H3) o "dónde piensa" (H5)?** De eso depende en qué se gastan las horas de GPU que sobren.
   - Si es eficiencia: ruido de PRE, G8×2,5 y semillas de SCR.
   - Si es H5: los controles y la validación de C3, y quizás una pérdida de salida temprana chica (w = 0,05) en Lr para que las lecturas intermedias sean confiables.
2. **¿Cuánta varianza de entrenamiento querés medir?** Hoy hay una sola semilla de PRE, y las semillas de FT no miden esa varianza (C6). Opciones:
   - (a) declarar la limitación y nada más;
   - (b) ≈ 5 h: segunda semilla en el barrido, o G8 completo;
   - (c) ≈ 27 h: segunda semilla de PRE de G20 y L4.

   Además, ¿SCR con 2 semillas fijas de G20 y L4 (C2)?
3. **¿Cuál es el techo de GPU?** Los arreglos de C1, C2, C8, C10 y C13 llevan el total de ≈ 91 h a ≈ 115–125 h:
   - ramas de SCR, +2 h; en FT, menos épocas compensan;
   - semillas de SCR, +11 h;
   - grillas de 4 puntos, +4,6 h;
   - validación, +6–10 h (es un costo que ya existe, sólo que no estaba contado);
   - G20 pre-norm, +1,3 h.

   La alternativa es bajar D a 1,5B (PRE pasa de ≈ 46 a ≈ 35 h) para quedar cerca de 100 h, a costa de modelos algo peores.
