# Experimento

- **Informe final:** [`results/informe.md`](results/informe.md). Tablas completas en [`results/summary.md`](results/summary.md).
- **Preregistro:** [`results/prereg.md`](results/prereg.md), con su sha256 en `results/prereg.sha256`.
- **Diseño:** [`PLAN.md`](PLAN.md). Los comandos de cada fase están en `docs/superpowers/plans/`.

```
src/jazzloop/   modelo, datos, entrenamiento, evaluación y análisis
scripts/        un programa por etapa (descarga, corpus, train, evaluate, generate, aggregate…)
configs/        una configuración por corrida
queues/         colas de corridas y scripts que las encadenan
tests/          pruebas
notes/          investigación previa y revisión crítica del plan
```

No se versionan `data/` (corpus, tokenizador y fragmentos), `runs/` (pesos) ni las continuaciones finales de `results/gen/`. Se regeneran con los programas de `scripts/`, a partir de los datos originales.

Las colas y `scripts/setup_env.sh` tienen rutas absolutas de la máquina donde se corrió: hay que cambiarlas para usarlas en otra.

El test se evaluó una sola vez. La capa de datos sólo abre esas particiones si el preregistro coincide con su sha256.
