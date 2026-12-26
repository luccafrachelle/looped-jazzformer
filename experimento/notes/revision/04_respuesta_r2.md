# 2026-12-11 — Respuesta a la crítica, ronda 2

Respondo a `03_critica_r2.md`. Acepto los dos importantes y los siete menores. En N4 acepto el diagnóstico pero cambio el arreglo, y N2 queda como decisión del usuario, con una opción recomendada. Los cambios entran en la **v3** de `PLAN.md` y del plan de implementación.

Antes de aceptar verifiqué lo central:
- **N1:** rehice la cuenta a mano. Con ruido puro, Adam mueve cada coordenada ≈ 0,23·lr por paso, con un tiempo de correlación de 19 pasos. Σ lr²/lr² ≈ 1.223 en el schedule del barrido. Eso da un desvío ≈ 35·lr por coordenada y un cociente ≈ 970·lr: 0,10 a 1e-4 y 0,19 a 2e-4. Coincide con la simulación del crítico.
- **N2:** leí `hcdf_jtd.py`. Centroide de Harte con r = (1, 1, 0,5), σ = 4 cuadros de 50 ms, picos sobre el percentil 80, ventanas de ±150 ms y sólo el tramo con beats: es la definición de §8.3/§8.4. Acepto el 1,028.
- **N3:** `notes/research/02_looped_transformers.md` (l. 134) confirma que el Bad Run 2 de Huginn fue pre-norm + adaptador aprendido, y que el arreglo fue sandwich + LR 4e-5.
- **N4:** `artefactos/c3.txt` confirma que las otras tomas del mismo tema dan 0,16–0,29. También muestra que la misma grabación con **otro** transcriptor (Hawthorne contra Kong) tiene mediana 0,45, y que el 10 % queda por debajo de 0,24.

## N1. Criterio de recurrencia — acepto

- "Ignora la recurrencia" pasa a ser sólo **bpn(r=1) − bpn(r=4) < 1 % de bpn(r=4)**, en L4 o en Lr, a la LR elegida al final del barrido. Es el mismo diagnóstico que usó Huginn para su Bad Run 2.
- ‖W_h‖/‖W_e‖ queda como monitor descriptivo. §7.6 dice por qué no sirve como criterio: con AdamW crece ≈ 1.000·lr aunque el gradiente sea ruido.
- Cambian PLAN §7.6 y §11, y la Task 17 con su test.

## N2. Validación de HCDF — decisión del usuario; recomiendo (a′)

El dato cambia lo que H5 puede afirmar:
- HCDF **no se concentra en los downbeats** de JTD: 1,03, contra el ≥ 1,2 preregistrado, y ninguna variante llega a 1,2.
- Pero **responde a las alturas** de forma alineada con el compás: +0,076 sobre alturas al azar con el mismo ritmo, IC [0,054; 0,100].

Leído así, HCDF mide movimiento tonal, y es un detector débil de cambios de acorde en este material.

**(a′) Recomendada: H5 confirmatoria, pero sobre lo que HCDF mide.**
- La hipótesis pasa a decir "movimiento tonal (HCDF)" en vez de "cambios armónicos". Todo lo que hable de acordes queda exploratorio: `chord_done`, nota del acorde y notas guía.
- **Validación nueva**, que repite en la Fase 1 la medición del crítico con el código del proyecto:
  - el cociente con las alturas reales, menos la media de 20 realizaciones con clases de altura al azar (mismos onsets, duraciones y velocidades);
  - IC 95 % por bootstrap sobre pianistas (10.000 remuestreos);
  - pasa si la cota inferior es > 0. Si no lo reproduce, H5 es "no interpretable".
- Los downbeats se describen como **estimados automáticamente (`metre_auto`)**.
- **El preregistro cuenta la historia:**
  - el criterio original (≥ 1,2) falló con 1,028;
  - el nuevo se fijó conociendo +0,076 [0,054; 0,100];
  - la medición no usó modelos, así que no toca ninguna comparación entre brazos.

**(b) H5 entera exploratoria.** Es más conservador, pero pierde la única hipótesis sobre "dónde piensa" con una prueba fuerte (umbral de tamaño + placebo).

Recomiendo (a′). Tal como queda, H5 afirma algo verificable, la relación entre la profundidad de salida y el movimiento tonal controlando la incertidumbre, y no promete lo que el instrumento no mide.

La implementación es la misma en los dos casos: `validate_hcdf.py` calcula el cociente y el contraste, y la elección sólo cambia el texto del preregistro y la etiqueta de `h5_decision`. Por eso no bloquea la implementación, sólo el preregistro. Va como parte de la decisión abierta 1 (PLAN §16).

## N3. Cadena de planes B — acepto, con los cuatro huecos cerrados

1. **Regla al final de PRE** (interpretación, sin costo):
   - el mismo criterio, sobre Aria-val al final de PRE, para L4 y Lr;
   - si se dispara, H1 y H2 se reportan como "el looped no usó la recurrencia" (no como "iterar no sirve en música"), y H4 y H5 pasan a "no interpretables" para ese brazo;
   - **aviso pasivo:** si el criterio se cumple en dos evaluaciones lentas seguidas después del 25 % de PRE, la corrida escribe `ALERT_NORECUR` y sigue. Lo ve la mirada diaria, y el usuario decide si la corta. Nada se detiene solo.
2. **Un solo plan B, la receta de Huginn en el núcleo:**
   - sandwich en los bloques del núcleo + adaptador con inicialización aleatoria, en L4 y Lr;
   - h₀ = e se mantiene (Schwethelm C.2: el ruido en h₀ cambia 0,011 nats);
   - grilla {2,5e-5; 5e-5; 1e-4; 2e-4}, con la regla de borde iterada;
   - el viejo B1 solo desaparece, porque repetía la configuración del Bad Run 2. En el caso malo esto ahorra ≈ 11 h.
3. **Si el plan B también falla:** se vuelve a la configuración original (pre-norm, el mismo bloque que GPT, sin confound) y se corre PRE con ella. H1 y H2 se reportan con la salvedad del punto 1, y H4 y H5 quedan "no interpretables".
4. **Si el plan B se usa,** el preregistro declara que L4 − G20 y ρ incluyen la diferencia de normalización del núcleo (sandwich contra pre-norm).

## N4. Held-out de Aria — acepto el diagnóstico, cambio el arreglo

Coincido en que descartar con 0,08 convierte a Aria-test en "composiciones raras", y que eso sesga una medida que debería representar a P-all. Pero el problema de C14 era **la misma grabación**, no la misma obra, y dentro de Aria todo lo transcribió aria-amt. Una grabación subida dos veces da dos transcripciones casi idénticas, con score esperado cerca de 1. Los scores de 0,16–0,29 de otras tomas son de otro régimen.

**Arreglo:**
- **Dos niveles.** El held-out con score máximo contra train ≥ **0,5** es `heldout_dup` y se descarta. 0,5 queda por encima de toda otra toma de la calibración (máximo 0,29) y del peor negativo limpio (0,364). El resto forma Aria-val y Aria-test.
- **Población.** Aria-test representa a P-all. El subconjunto con score < 0,08 ("sin obra hermana en train") se reporta como robustez, con su tamaño. No hace falta otro split: `pieces.parquet` guarda `heldout_score` y `aggregate.py` filtra.
- **Informe.** `report_data.py` muestra el histograma del score máximo del held-out y la fracción descartada por género. Espero una moda ≥ 0,7 (duplicados) y una cola < 0,3 (obras). Si hay masa apreciable en [0,3; 0,5), `leakage.md` lo marca y el umbral se revisa antes del preregistro. Aria-test sólo se usa después del preregistro, así que hay tiempo.
- **Tamaño.** Se mantiene el seguro del crítico: si Aria-test queda con < 5M tokens, el held-out sube al 1 %.

## N5. Presupuesto y disco — acepto

`budget_v2.py` ahora suma la validación de L4 a r = 1 y 8 y separa las contingencias. Totales:
- **≈ 120 h** en el caso típico y **≈ 142 h** como peor caso sin contingencias;
- **≈ 163 h** con 2 extensiones de borde por brazo y el plan B (que ahora es un solo barrido);
- cada reinicio de PRE de G20, L4 o Lr suma ≈ 14 h.

Con la tolerancia de la regla de parada (abajo), SCR va a correr más ramas, así que el típico se acerca al peor caso. Queda dicho en §10.

CLaMP 2 (FMD) se baja sólo después de `cleanup.py --phase 5` y sólo si quedan ≥ 14,5 GB libres (4,5 GB más el umbral de 10).

## N6. H3 — acepto

El signo de Δ_SCR,s − Δ_FT,s′ tiene que ser negativo en las **9 combinaciones** (s, s′).

## N7. Agrupamiento — acepto

- **H5:** errores agrupados por álbum (29 clusters).
  - La condición 2 pasa a ser: coeficiente ≥ 0,05 y p < 0,05 por **wild cluster bootstrap** (Rademacher, 9.999 réplicas, con la nula impuesta).
  - El IC CR1 con t(28) se reporta como referencia.
  - Con los efectos fijos absorbidos, cada réplica es una combinación de los scores por cluster, así que el costo es despreciable.
- **JTD:** el `group` del bootstrap es el pianista.

## N8. `ids("all")` — acepto

`ids("all")` exige `model_free=True`. Un test estático verifica que ningún script que carga checkpoints lo llame.

## N9. H4 — acepto

- H4 se decide sobre los bits por pieza **promediados entre las 3 semillas** de Lr-FT. Cada curva por semilla se reporta.
- r_mín = el r de menor bpn en {1, 2, 3, 4, 5, 6, 8, 12} ∪ {r*}, siempre ≤ 12. 16 y 24 quedan sólo descriptivos.
- Se alinean PLAN §3 y §8.2 con el runbook.

## Regla de parada (punto 2) — acepto la tolerancia

Una rama corta el tramo constante sólo si es peor que la mejor anterior por **más de 0,2 %** (la misma tolerancia que r*). Va en FT y en SCR para que la regla sea una sola. Además se reporta la dispersión, entre semillas, de la rama elegida.

## Estado que espero después de estos cambios

- C3, C13 y C17 quedan resueltos.
- N1 y N3–N9 están cerrados en el texto.
- N2 queda resuelto en el diseño, a la espera de la elección (a′) o (b), que sólo hace falta antes del preregistro.
