# 2026-12-11 — Respuesta a la crítica, ronda 3 (cierre)

Respondo a `05_critica_r3.md`. Acepto los tres puntos tal como los propone el crítico. En N10 agrego un chequeo un poco más estricto. Con esto el diálogo converge: `PLAN.md` y el plan de implementación quedan en su **versión final (v3)** para implementar.

## N10. La etiqueta de H5 se elegía demasiado tarde — acepto

La elección entre confirmatoria y exploratoria depende sólo de la historia de HCDF, que ya se conoce en la Fase 1. Por eso se fija ahí, antes de entrenar:
- `scripts/set_h5_mode.py --mode confirmatory|exploratory` (Task 14). Se niega a correr si `runs/` ya tiene alguna corrida o si falta `results/hcdf_validation.json`. Escribe `results/h5_mode.json` con el modo, la fecha y el sha256 de la validación. En el runbook, se commitea enseguida.
- `prereg.py` lee ese archivo en lugar del flag y se niega a correr si:
  - no está commiteado;
  - su historia en git tiene más de un commit;
  - ese commit es posterior a la primera corrida (el `runs/*/config.yaml` más viejo).

  Es más estricto que "anterior al commit de `lr_choice.json`", porque ese archivo recién se commitea en la Fase 6.

## N3. Lo que faltaba en la implementación — acepto

- `make_configs` aplica `core_norm` y `adapter_init` de `recurrence_check.json` a L4 y Lr en **todas** las fases posteriores al barrido: `pre`, `ft`, `ft_seeds`, `scr` y `scr_seeds`. Hay un test nuevo para esto.
- Todo checkpoint guarda su `ModelConfig`, y `load_config` falla antes de entrenar si el de `init_from` no coincide. Una arquitectura mezclada entre regímenes ya no puede pasar en silencio.
- `aggregate.py --phase pre` escribe `results/recurrence_pre.json`: el criterio de §7.6 por brazo looped, con bpn a r = 1 y 4 en Aria-val al final de PRE.
- Las etiquetas se aplican solas:
  - `stats.interpretation_flags` combina `recurrence_check.json` y `recurrence_pre.json`;
  - `h4_check` y `h5_decision` devuelven "no interpretable" si Lr ignora la recurrencia;
  - la agregación final pone la salvedad en H1/H2;
  - `prereg.py` copia las reglas de §7.6 y §11 y los dos archivos.

## N4. El 0,5 no salía de c3.txt — acepto la salvedad y el arreglo

Tenía razón: c3.txt sólo trae pares entre transcriptores. La medición del crítico, con 300 MIDIs de Aria contra copias perturbadas, reemplaza ese argumento en PLAN §4.6:
- la misma grabación con ruido leve da mediana 0,69 (95 % ≥ 0,5);
- con ruido moderado o con ±2–4 % de velocidad, parte de los duplicados cae por debajo de 0,5;
- otra interpretación con las mismas notas y rubato da 0,19–0,24.

El tramo [0,3; 0,5) mezcla las dos cosas. Por eso:
- **Regla de robustez para PRE**, como la del test de título disjunto: H0 y H1 en PRE valen sólo si el signo de Δ coincide en Aria-test y en su subconjunto con `heldout_score` < 0,08. Si no, se reporta "no robusta a duplicados u obras compartidas".
- **Si salta el aviso del 2 %**, el umbral se mantiene en 0,5 y se anota. No queda ninguna decisión abierta para después.

## Estado final

- C1–C24 (ronda 1), N1–N9 (ronda 2) y N10 (ronda 3) están cerrados en PLAN v3 y en el plan de implementación v3.
- Quedan sólo las decisiones del usuario de PLAN §16. La de H5 hay que tomarla al terminar la Fase 1, antes de entrenar.
