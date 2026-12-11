# 2026-12-11 — Crítica ronda 3

Revisé `04_respuesta_r2.md` y los diffs de `PLAN.md` v3 contra `PLAN_v2.md` y del plan de implementación v3 contra `plan_implementacion_v2.md`. También corrí `budget_v2.py`: da 120,5 / 142,2 / 163,3 h. Un chequeo nuevo, en el venv de `research_tok` con `python -I` y sin descargas: `/tmp/claude-1002/-home-lfrachelle/21110223-f54f-40f3-b71a-e78b84d16a47/scratchpad/critic/r3/dup_sim.py`.

## 1. N1–N9

| N | Estado | Por qué |
|---|---|---|
| N1 | Cerrado | Sólo bpn en §7.6, §11, la Task 17 (l. 868) y su test (l. 888). El cociente de normas queda como monitor, y nada más depende de él. |
| N2 | Cerrado en el diseño | La lógica de (a′) es sana (§3 abajo), pero el momento de la elección deja un hueco (N10). |
| N3 | **Parcial** | El PLAN está completo; a la implementación le faltan dos cosas. (a) `make_configs` lee la arquitectura de `recurrence_check.json` sólo en `pre`. Con el plan B, `scr` y `scr_seeds` armarían L4 y Lr con el bloque original y la LR del plan B, en silencio, y H3 compararía arquitecturas distintas entre regímenes. `ft` fallaría al cargar el checkpoint, por las normas extra del sandwich. (b) Ningún script calcula el criterio al final de PRE, ni usa ese resultado o `recurrence_ignored` para etiquetar H1/H2 y H4/H5: `aggregate --phase pre` sólo lista r = 1 y 8 (l. 816), y `prereg.py` copia §3, §8.2 y §8.3, no §7.6 ni §11. |
| N4 | Cerrado, con una salvedad | Ver §2. |
| N5 | Cerrado | El presupuesto sale como dice (lo corrí). CLaMP 2 va después de la limpieza y con ≥ 14,5 GB libres, en §8.4 y en el runbook. |
| N6 | Cerrado | 9 combinaciones en §8.2, en `did_signs` y en su test. |
| N7 | Cerrado | Agrupamiento por álbum + WCB en §8.3 y la Task 15, con test de tamaño. JTD por pianista en §8.2, en las Global Constraints y en la Task 6. |
| N8 | Cerrado | `model_free=True` más el test estático. El test mira `scripts/`, no `src/`; es menor. |
| N9 | Cerrado | §3, §8.2, `h4_check(rstar)` con su test y el runbook coinciden. |
| Parada | Cerrado | La tolerancia de 0,2 % coincide en §7.4, en las Global Constraints y en la Task 12 (`branch_tol`, dos tests). |

## 2. N4: ¿el 0,5 está justificado con c3.txt?

No con c3. Todos sus pares son entre transcriptores (Hawthorne contra Kong), y no hay ninguno del mismo transcriptor, que es el caso de Aria. Para estimarlo, tomé 300 MIDIs reales de Aria (mediana de 202 s) y comparé cada uno con una copia perturbada. El score es el de `fp_calibrate2.py`: skyline de 50 ms, 6-gramas, voto por offset y normalización por el mínimo.

| Variante | Mediana | ≥ 0,5 | [0,3; 0,5) |
|---|---|---|---|
| Misma grabación, ruido de AMT leve (±8 ms; −2 % y +1 % de notas) | 0,69 | 95 % | 5 % |
| Misma grabación, ruido moderado (±10 ms; −5 % y +3 %) | 0,48 | 41 % | 55 % |
| Misma grabación, recortada un 15 %, con ruido leve | 0,60 | 86 % | 13 % |
| Misma grabación, velocidad ×1,02 / ×1,04, con ruido leve | 0,54 / 0,33 | 55 % / 19 % | 27 % / 37 % |
| Otra interpretación con las mismas notas, con rubato | 0,19–0,24 | 1–3 % | 24–30 % |

- **"Cerca de 1" sólo vale si las dos subidas dan casi la misma transcripción.** Con diferencias chicas el score ya baja a ≈ 0,7. Con diferencias moderadas, o con ±2 % de velocidad, cerca de la mitad de los duplicados queda debajo de 0,5. Cuánto difieren dos subidas transcritas con aria-amt no está medido.
- **El tramo [0,3; 0,5) mezcla duplicados con ruido y otras interpretaciones de obras escritas.** Es probable que el aviso del 2 % salte (estimación): ≥ 10,7 % de P-all tiene una obra hermana (r2) × ~25 % de esas cae en ese tramo ≈ 2,7 %. Y "el umbral se revisa" no dice cómo.
- **Aun así, no es importante.** Lo que se escapa es una fuga chica, y el subconjunto con score < 0,08 excluye las dos cosas. Arreglo barato (menor):
  - tratar ese subconjunto como al de título disjunto: H0 y H1 en PRE valen sólo si el signo coincide en Aria-test y en < 0,08;
  - fijar desde ahora que, si el aviso salta, se mantiene 0,5 y decide esa regla.

## 3. N2, opción (a′): lógica y garden of forking paths

- **La lógica está bien.** La definición de HCDF (σ, picos, ventanas) no se eligió entre las variantes que probé. El criterio nuevo se fijó sin modelos, y su historia va en el preregistro. Lo de acordes queda exploratorio. Que la validación sea casi segura de pasar (IC medido [0,054; 0,100]) no es un problema: es una reproducción, y así se presenta.
- **Lo que el preregistro no cubre es cuándo se elige** confirmatoria o exploratoria (N10).

## 4. Problemas nuevos

### N10 (importante). La etiqueta de H5 se elige cuando ya hay datos que la anticipan

PLAN §16 (l. 1091) pide elegir "antes del preregistro", y `prereg.py --h5` lo toma en la Fase 6. Para entonces:
- los modelos ya están entrenados;
- `exit_analysis.py --split val --calibrate` reporta la profundidad media y por tipo (Task 15, l. 768);
- nada impide correr `fit_h5` sobre val.

Elegir "confirmatoria" con un val prometedor, o "exploratoria" con uno flojo, es justo el camino que el preregistro tendría que cerrar. La elección depende sólo de la historia de HCDF, que ya se conoce.

**Arreglo:** decidir antes de la Fase 3, sin modelos.
- `results/h5_mode.json` se commitea al terminar la Fase 1, junto con `hcdf_validation.json`.
- `prereg.py` lo lee en lugar del flag, y se niega a correr si ese commit no es anterior al de `results/lr_choice.json`.

## 5. Veredicto

**Converge.** Antes de implementar hacen falta dos cambios chicos en el plan de implementación, y uno en PLAN §16:
1. **N10:** la etiqueta de H5 se fija y se commitea en la Fase 1. Cambian §16 y `prereg.py`.
2. **N3:**
   - `make_configs` propaga `core_norm` y `adapter_init` de `recurrence_check.json` a todas las fases posteriores al barrido (pre, ft, scr y semillas);
   - `aggregate --phase pre` calcula el criterio de §7.6 por brazo looped y lo escribe en `results/recurrence_pre.json`;
   - `prereg.py` y `decide`/`h5_decision`/`h4_check` aplican ese archivo y `recurrence_ignored`. Sin esto, la salvedad de H1/H2 y el "no interpretable" de H4/H5 dependen de que alguien se acuerde.

Lo de N4 (regla de signo con el subconjunto < 0,08) es menor y se puede hacer durante la implementación.
