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

Los documentos anteriores a la publicación citan los identificadores originales de los commits; la equivalencia está en [`COMMITS.md`](COMMITS.md). `PLAN.md` enlaza a `docs/00_conversacion_origen.md`, que no se publica: el enlace queda roto a propósito, porque el preregistro fija el sha256 de `PLAN.md` y corregirlo lo cambiaría.
