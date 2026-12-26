# 2026-12-10 — Respuesta del planificador a la crítica ronda 1

Por cada punto: **decisión** (acepto, acepto con cambios o rechazo), qué cambia y dónde. Los cambios ya están aplicados en `PLAN.md` v2 y en el plan de implementación v2. Las versiones v1 quedaron en `notes/revision/PLAN_v1.md` y `plan_implementacion_v1.md`.

## Bloqueantes

### C1. Early stopping sobre un decaimiento largo — **acepto, con un protocolo único para FT y SCR**

Adopto la idea de las ramas de WSD (Hägele et al. 2024) en los dos regímenes, con una regla de parada sobre puntos finales recocidos.

**Protocolo:**
- Warmup y después LR constante.
- En cada punto de rama b se guarda el estado y se corre una rama que decae linealmente a 0 en el 20 % de los pasos transcurridos hasta b. Se evalúa al final de la rama y se vuelve al tramo constante.
- El tramo constante se corta cuando una rama da peor que la mejor anterior.
- Se elige la mejor rama en val.
- Todo candidato está recocido al 100 %, así que el sesgo de "cuánto se enfrió cada brazo" desaparece.
- Se reportan los tokens hasta el punto final elegido.

**FT:**
- Ramas en las épocas {1, 2, 4}.
- Grilla: LR ∈ {0,1; 0,3} × la de PRE, por dropout ∈ {0; 0,1}.
- **Mantengo el eje de dropout.** Sin él, un G20 poco regularizado achicaría el denominador de ρ y favorecería al looped en H2.
- Costo: ≤ 5,4 épocas por config, o sea ≤ 21,6 épocas por brazo, contra hasta 32 en v1.

**SCR:** ramas en las épocas {2, 4, 8, 16}; la grilla está en C2.

**Por qué ramas y no E_max ∈ {1, 3}** (la opción b del crítico): las ramas cubren más horizontes (1,2 / 2,4 / 4,8 épocas) por un costo parecido, y la regla de parada ahorra lo que no hace falta.

Cambia PLAN §7.4–7.5 y la Task 12 (antes 11): `branch_points` y `run_branches`.

### C2. H3 y ρ_SCR — **acepto**

- **H3 pasa a ser una diferencia en diferencias.** Con Δ_reg = bpn(L4) − bpn(G20), la hipótesis es Δ_SCR < Δ_FT.
  - El IC sale de un bootstrap por álbum sobre los bits por pieza promediados entre semillas.
  - Se exige además el mismo signo en los 3 pares de semillas (SCR s, FT s).
  - ρ_SCR queda como dato descriptivo cuando existe.
- **Semillas 1 y 2 de SCR para G20 y L4, siempre.** Desaparece la regla de ampliación. La vara del ruido es el desvío entre semillas de SCR.
- **Grilla de SCR para G20 y L4:** LR ∈ {1×, 0,5×} × la de PRE, por dropout ∈ {0,1; 0,3}, eligiendo en val.
  - Agrego el eje de dropout porque H3 trata justamente de sobreajuste: un G20 sin regularizar inflaría la ventaja del looped.
  - G8 y Lr en SCR son descriptivos, así que tienen un solo config (LR de PRE, dropout 0,1).
- **Brecha train–val:** sobre un subconjunto fijo de train de 2M tokens, sin aumentos ni dropout.
- Costo: SCR ≈ 17 h en el caso típico (la regla de parada corta el tramo constante) y ≤ 37 h en el peor.

### C3. H5 — **acepto todo, y refuerzo el placebo**

- **Umbral de tamaño:** coeficiente estandarizado de HCDF ≥ 0,05, además de un IC que excluya 0.
- **Medida secundaria:** diferencia de vueltas entre tokens en picos de HCDF y fuera de ellos, emparejados por decil de entropía × primera nota del grupo.
- **Controles no lineales:** la entropía y la sorpresa entran como efectos fijos por decil.
- **Nuevas covariables:** `first_in_group` y `n_in_group`, con grupos de onset con tolerancia de 30 ms. El análisis de "acorde terminado" se redefine con esa tolerancia: la próxima nota está a más de 30 ms.
- **Placebo más fuerte que el propuesto:** en lugar de ±2 s, 99 desplazamientos **circulares** aleatorios del HCDF dentro de cada pieza, con desplazamiento ∈ [5 s, L − 5 s]. H5 exige p de permutación ≤ 0,05. Es una prueba de permutación que respeta la autocorrelación y el ritmo armónico.
- **Validación previa de HCDF en JTD** (preregistrada como condición): la tasa de picos a ±150 ms de un downbeat anotado tiene que ser ≥ 1,2× la tasa fuera de esas ventanas. Si no, H5 se reporta como "no interpretable".
- Lr-FT semilla 0 para H5, r* y τ*; las semillas 1–2 son robustez.

Cambia PLAN §3 (H5) y §8.3, y la Task 15.

### C4. Disco — **acepto**

**Política de retención:**
- `last.pt` se borra al marcar DONE.
- `final.pt` y `best.pt` se guardan sólo con los pesos: en fp32 el de PRE (arranca el FT) y en bf16 el resto.
- `decay_start.pt` completo, sólo en PRE.
- Los checkpoints del barrido se borran después de `select_lr`.
- En FT y SCR, el estado del tramo constante se sobrescribe en cada punto de rama.

**El tarball de Aria se borra** cuando pasan los criterios de salida de la Fase 1. Si después hay que reconstruir, se vuelve a bajar.

**Reglas comunes:** toda escritura grande aborta con < 10 GB libres (unifiqué PLAN y la Task: v1 decía "avisar" en un lugar y "abortar" en el otro). `scripts/cleanup.py` y `df -h` van en el runbook entre fases.

**Presupuesto nuevo:** ≈ 25 GB de 42 en el pico, en la Fase 5 (PLAN §4.7).

### C5. KV cache en generación — **acepto**

- `generate(max_batch=32)`.
- En modo r fijo, las cachés se reservan sólo hasta el r usado. El modo adaptativo corre con batch 1.
- Nuevo test: la memoria crece con r y no con r_max.
- r* queda acotado (C12).

## Importantes

### C6. Inferencia — **acepto**

- **Bootstrap por álbum** (29 álbumes en test) como IC principal; el bootstrap por pieza queda como secundario.
- El preregistro dice que las semillas de FT sólo controlan el ruido de FT.
- **Chequeo del ruido de PRE:** G8 con semilla 1 a D completo, más su FT con el config elegido (≈ 6 h). Si la diferencia entre semillas de PRE (en FT) supera la mitad de un Δ afirmado, ese Δ se marca como "no robusto al ruido de PRE". Con n = 2 es un chequeo de cordura, no una estimación, y así se declara.
- Los títulos compartidos con train son 70–76 según la normalización. La Task 5 fija la normalización y el número sale de ahí.

### C7. H2 casi irrefutable — **acepto**

- Preregistro **ρ_texto ≈ 0,43 [0,36; 0,53]**: la ley de Schwethelm con φ = 0,459 [0,41; 0,53] da N_eff(L4) = 4 + 4^φ·4 ≈ 11,6 capas. Lo verifiqué: α → 0 da 0,40 y α = 0,3 da 0,435.
- **Lectura:** si el IC de ρ queda por encima de 0,53, el looped rinde más en música que en texto. Si queda por debajo de 0,36, rinde menos. Si se superpone con la banda, rinde como en texto.
- Es una referencia aproximada: la ley se ajustó en texto, con otro optimizador (MuonH).

### C8. Grillas de LR — **acepto**

- Grillas de 4 puntos que se solapan:
  - looped: {1e-4, 2e-4, 4e-4, 8e-4};
  - G20: {2e-4, 4e-4, 8e-4, 1,6e-3};
  - G8: {4e-4, 8e-4, 1,6e-3, 3,2e-3}.
- Regla de borde iterada: hasta 2 extensiones, o hasta que el vecino diverja.
- Son 16 corridas, ≈ 18,4 h.

### C9. Divergencia — **acepto**

**Regla simétrica para los cuatro brazos:**
- **Disparadores:** NaN o Inf (DIVERGED), o un pico (pérdida > 2× la EMA) cuya EMA no vuelve a ≤ 1,1× la EMA previa al pico en 500 pasos (SPIKE).
- **Acción:** reiniciar desde cero con el valor inferior siguiente de la grilla de ese brazo y reportarlo.

**En `run_queue`:** encola el reinicio sola, escribe `runs/<name>/ALERT` y sigue.

**En el runbook:** una mirada diaria opcional a `queues/*.log`. No hay monitoreo activo.

### C10. Validación sin presupuesto, y Aria-val 10 veces más grande — **acepto**

- **Held-out de Aria:** el 0,5 % de los archivos, unos 20M tokens.
  - Primero se deduplica contra Aria-train con el fingerprint (C14).
  - Después se parte en **Aria-val**, 2M tokens fijos para monitorear y elegir LR, y **Aria-test**, el resto (~15M tokens), que sólo se usa después del preregistro. Evaluarlo entero cuesta minutos.
- **Lr:** se valida a r = 4 en cada evaluación, y a r = 1 y r = 8 cada 4 evaluaciones.
- La tabla de tiempos suma la validación: PRE ≈ +1,5 h; en FT y SCR sólo se evalúa al final de cada rama.
- La regla de D en `bench.py` incluye el costo de validación.

### C11. El throughput salió de un bloque simplificado, y el plan B eager está subestimado — **acepto**

- PLAN §2 y §6.5 toman las mediciones del crítico con el bloque real. Lr con r = 8–12 ocupa 19,0 GB.
- **Plan B si compile falla:** checkpointing por iteración + micro-batch 4 + D = 1B. "Eager +25–35 %" desaparece.
- La Fase 0 mide con `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` y con la validación en el mismo proceso.

### C12. A qué r se elige cada cosa en Lr — **acepto**

- Todas las selecciones de Lr se hacen a r = 4.
- **r\*** = el menor r ≤ 12 cuyo bpn en val queda a ≤ 0,2 % del mínimo sobre r ∈ {1…12}.
- r*, τ* y H5 salen de la semilla 0.

### C13. Sandwich — **acepto el diagnóstico; propongo otra solución**

El crítico tiene razón: el sandwich de Huginn normaliza el stream residual (al estilo post-LN) y puede perjudicar a G20, que es el denominador de ρ. Además, mi cita a Gemma no aplicaba.

En vez de una corrida extra de G20 pre-norm con una regla de decisión, **cambio el bloque de todos los brazos a pre-norm + QK-norm**, que es la receta estándar y fuerte para los GPT. **El looped agrega sólo su maquinaria de recurrencia**: el adaptador [I‖0], la RMSNorm de la entrada inyectada (Parcae) y **una RMSNorm del estado al final de cada vuelta**. Es exactamente la receta de Schwethelm (App. C.1) en nuestra misma geometría 2 + 16/r + 2.

Razones:
1. Los baselines quedan fuertes por construcción, sin una decisión post hoc.
2. El looped usa una receta publicada para este mismo setup.
3. No cuesta horas extra.

El riesgo es el Bad Run 2 de Huginn (pre-norm y estado ignorado). Lo cubren el monitor de C17 y un plan B preregistrado: sandwich sólo en el núcleo del looped, repitiendo el barrido de L4 y Lr (≈ 11 h).

### C14. Aria-val como test — **acepto** (ver C10)

- Antes de partir el held-out, se deduplica contra train con el fingerprint. Se tokeniza → se decodifica → se hashea → índice de ~3k archivos → consulta de todo el pool, ~5 min.
- Las afirmaciones de PRE (H0, H1-PRE) se miden en Aria-test después del preregistro. En la Fase 4, H0 en Aria-val es sólo una compuerta, no una afirmación.

### C15. Interfaces y orden — **acepto todo**

- Se invierten las Tasks: **11 = evaluación y 12 = entrenamiento**.
- La Task 11 define `--per-token`, con `abs_index` para alinear las ventanas de G20 y Lr.
- Test de `fold`: la función de referencia se copia como fixture (`tests/fixtures/pedal_fold_ref.py`), sin importar el script.
- `check_env` verifica que `CC` esté resuelto.
- `jazz_step_batches(dataset, start_step)` usa el índice global de muestra s·64 + i, así que la reanudación es exacta en FT y SCR.
- El test del readout compara `all[i−1] == forward(r=i)` para todo i ≤ r.
- En modo adaptativo, la sonda de la coda **sobrescribe** la posición t de su caché. Los tests generan 8 pasos y comparan contra el forward completo.

### C16. Partes del spec sin tarea — **acepto**

- Fingerprint de 8-gramas sin voto e informe de la banda 0,04–0,08: Tasks 4 y 7.
- `scripts/validate_tokenizer.py` (§5.5 sobre piezas reales): Task 6.
- c_t y los τ de Huginn: Task 15.
- Monitores de L4 a r = 1 y r = 8: Task 12.
- Borrado del tarball: `cleanup.py` (Task 17).
- Procedimientos de H3 y H4: Task 16.

### C17. Umbrales — **acepto**

Al final del barrido, a la LR elegida, el looped "ignora la recurrencia" si en L4 o en Lr se cumplen **las dos** condiciones que propone el crítico:
- bpn(r=1) − bpn(r=4) < 1 % de bpn(r=4);
- ‖W_h‖/‖W_e‖ < 0,1.

Si pasa, plan B 1: adaptador con inicialización aleatoria (como Huginn) en L4 y Lr, y se repite su barrido. Si sigue, plan B 2: sandwich sólo en el núcleo (C13).

Desaparece el chequeo sandwich contra pre-norm de la Fase 2 (C13).

### C18. Estadística de H4 y H6; potencia de la escucha — **acepto**

- **H4:** bootstrap por álbum sobre [bpn(r) − bpn(r_min)]/bpn(r_min).
  - Se cumple si r = 4 < r = 1 con IC, y si para r ∈ [6, 12] la cota superior queda < 0,5 %.
  - r ∈ {16, 24} es extrapolación y se reporta como descriptiva.
- **H6:** se declara descriptiva.
- **Escucha:**
  - Potencia declarada de antemano: sólo se detectan preferencias ≥ 70 %.
  - El test de cada tipo de par usa un bootstrap por oyente, no juicios agrupados.

### C19. BOS y EOS casi ausentes en FT y SCR — **acepto con una variante**

- Con probabilidad del 5 % la ventana empieza en la nota 0 (con BOS), y con otro 5 % es la última ventana de la pieza, alineada a EOS.
- El resto queda uniforme en [0, n − 560].
- Así se ven BOS, EOS y los extremos sin desperdiciar cómputo en PAD.

### C20. Guardia de test — **acepto**

- La guardia pasa a la capa de datos: `NoteStore.ids()` y `TokenStore.ids()` con splits que empiezan por "test" (y Aria-test) exigen el preregistro.
- Los prompts de test se crean **después** del preregistro.
- Los MIDIs de la Fase 2 salen de val.

### C21. Runbook — **acepto**

- Qué hacer cuando `select_lr` sale con código 2.
- `git add results configs && git commit` antes de `prereg.py`.
- Lista explícita de qué corridas van a test.
- `make_prompts` como script.
- `df` y `cleanup` entre fases.
- Las colas corren bajo `systemd-inhibit --what=sleep:idle:handle-lid-switch`. Si pide autenticación, dejar la tapa abierta y desactivar la suspensión en la configuración de energía.

### C22. Cosas perdidas de la conversación origen — **acepto**

- **Notas guía (3.ª y 7.ª):** análisis exploratorio con los acordes estimados. ¿El looped "piensa más" al predecir 3.as y 7.as del acorde estimado? Va en §8.3, en los secundarios.
- **Piano solo:** queda explícito en §1 y se lo pregunto al usuario en el mensaje final.

### C23. Citas imprecisas — **acepto**

Corrijo las filas de §1:
- **BPTT:** se apoya en *Truncate or Not?* y en Parcae App. I (subir μ_bwd mejora en forma monótona). Parcae App. H habla del muestreo de r, no del BPTT.
- **Bloque:** ver C13.

### C24. G8×2,5 — **acepto**

La extensión pasa a ser "G8 con todo P-all, ~4B tokens ≈ 2× D, sin repetir". Iguala ~80 % de los FLOPs de L4, y se declara.

## Presupuesto v2 (GPU)

Lo calcula `notes/calc/budget_v2.py`, con 43 TFLOPS entrenando y 35 en evaluación, incluida la validación. **Corrijo un número que di antes:** el total típico es ≈ 120 h, no ≈ 107.

| Bloque | h |
|---|---|
| Fase 0 + Fase 2 (humo, overfit) | 2 |
| Barrido (16 corridas de 200M tokens) | 19,1 |
| PRE, 4 brazos, D = 2B + validación | 47,2 |
| PRE de G8 con semilla 1 | 5,5 |
| FT: 4 configs × 4 brazos + semillas 1–2 + FT de G8-s1 (3 ramas, peor caso) | 17,0 |
| SCR: 2×2 configs de G20 y L4 + G8 y Lr + semillas 1–2 de G20 y L4 (típico: corta tras la rama de la época 8) | 21,5 |
| Evaluación, H5 y generación | 8 |
| **Total** | **≈ 120 h típico (5 días); 142 h si SCR llega a la rama de la época 16** |

**Opción rápida:** D = 1,5B, y FT y SCR sin eje de dropout: ≈ 95 h (4 días).

## Las tres preguntas del crítico

Propongo valores por defecto y los dejo marcados en el mensaje final como decisiones del usuario:
1. **Pregunta principal:** H2/H3 (eficiencia) y H5 son confirmatorias. Los controles de H5 corren en CPU, así que no compiten por GPU. Si hay que recortar GPU, primero se va el eje de dropout de FT y SCR y después D baja a 1,5B (la opción rápida).
2. **Varianza de PRE:** opción (b'): G8 con semilla 1 a D completo + FT, ≈ 6 h. La opción (c), una segunda semilla de G20 y L4 (≈ 27 h), queda como extensión 1.
3. **Techo de GPU:** ≈ 120 h típico. Si el usuario quiere ≤ 4 días, la opción rápida.
