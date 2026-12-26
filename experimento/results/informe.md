# Un transformer looped para piano jazz: informe final

25 de diciembre de 2026 · código en la rama `impl/jazzloop` · preregistro en [prereg.md](prereg.md) (commit `c6f3188`)

## Resumen

Un transformer *looped* repite varias veces el mismo bloque de capas en lugar de tener más capas distintas. Probamos si eso sirve para generar piano jazz en MIDI, comparándolo con modelos comunes de igual cantidad de parámetros y de igual cómputo.

- **Repetir capas sirve.** Con casi los mismos parámetros que un modelo de 8 capas, el looped predice mejor: 0,18 bits por nota menos tras el preentrenamiento y 0,16 menos tras el ajuste a jazz.
- **No alcanza al modelo grande.** Recupera el 50 % de la ventaja del de 20 capas en el preentrenamiento y el 61 % en jazz. Ahorra parámetros (usa el 41 %), no cómputo.
- **No encontramos que compartir capas ayude más con pocos datos** (H3) ni que el modelo dedique claramente más vueltas al movimiento armónico (H5). Las dos hipótesis preregistradas fallaron.
- **La profundidad es elástica si se entrena para eso.** El modelo entrenado con profundidad aleatoria mejora hasta unas 4–6 vueltas y después queda estable hasta 24.

## Qué se comparó

| Modelo | Estructura | Parámetros | GFLOP por token (inferencia) |
|---|---|---|---|
| G8 | 8 capas distintas | 57,2 M | 0,14 |
| G20 | 20 capas distintas | 142,1 M | 0,35 |
| L4 | 2 capas + núcleo de 4 repetido 4 veces + 2 capas | 58,3 M | 0,36 |
| Lr | como L4, con cantidad de vueltas aleatoria al entrenar | 58,3 M | 0,36 con 4 vueltas |

G8 es la comparación a igual cantidad de parámetros, y G20, a igual cómputo.

**Datos.** El preentrenamiento usa 2.000 millones de tokens de Aria-MIDI (piano de todos los géneros). El jazz sale de PiJAMA: 173 h de entrenamiento, 22 h de validación y 22 h de test (269 piezas), separadas por álbum. Jazz Trio Database (JTD) queda como prueba fuera de distribución. Las grabaciones repetidas entre conjuntos se detectaron y excluyeron.

**Regímenes.** Preentrenamiento (PRE), ajuste a jazz desde PRE (FT) y entrenamiento desde cero sólo con jazz (SCR).

**Medida.** Bits por nota (bpn): cuánto le cuesta al modelo predecir cada nota real, contando tiempo, altura, intensidad y duración. Menos es mejor. Los intervalos son del 95 %, por bootstrap sobre álbumes (en Aria, sobre archivos).

**Protocolo.** Todo se eligió en validación. Las hipótesis, los umbrales y las corridas quedaron congelados antes de abrir test, que se evaluó una sola vez.

## Resultados

| Hipótesis | Resultado en test | Veredicto |
|---|---|---|
| H0: G20 le gana a G8 | PRE −0,366 [−0,374; −0,357]; FT −0,260 [−0,272; −0,247] | Se cumple |
| H1: L4 le gana a G8 | PRE −0,183 [−0,187; −0,179]; FT −0,158 [−0,167; −0,149] | Se cumple |
| H2: fracción recuperada, ρ | PRE 0,50 [0,49; 0,52]; FT 0,61 [0,59; 0,63] | PRE, como en texto; FT, mayor |
| H3: compartir ayuda más con pocos datos | +0,005 [−0,008; +0,019] | No se cumple |
| H4: profundidad elástica en Lr | 4 vueltas contra 1: −0,333 [−0,354; −0,312]; plano de 6 a 12 | Se cumple |
| H5: más vueltas en movimiento armónico | coeficiente 0,026 [0,020; 0,033]; mínimo exigido 0,05 | No se cumple |

### El looped recupera entre la mitad y tres quintos de la ventaja (H0–H2)

![Diferencia de G20 y L4 con G8](figures/recuperacion.png)

En PiJAMA-test, tras el ajuste, los promedios son G8 12,166, Lr 12,047, L4 12,009 y G20 11,907. El orden es el mismo en las 3 semillas y en los temas cuyo título no aparece en entrenamiento.

La referencia de texto para ρ es 0,36–0,53. Es aproximada: sale de una ley ajustada en otro dominio y con otro optimizador. Que ρ sea mayor en FT se debe leer con esa reserva.

### Compartir capas no mostró una ventaja especial con pocos datos (H3)

H3 pedía que la desventaja de L4 frente a G20 fuera menor desde cero que tras preentrenar. Quedó igual: 0,107 contra 0,102.

Antes del preregistro extendimos el entrenamiento desde cero de 16 a 32 épocas, porque la mejor época había sido siempre la última. La decisión se tomó después de ver validación, y así está declarado. No cambió nada: en las 6 corridas la mejor rama volvió a ser la de la época 16. La lectura original, a 16 épocas, tampoco cumple: −0,012 [−0,025; +0,003].

### La profundidad es elástica sólo si se entrena para eso (H4)

![Curva de vueltas](figures/r_curves.png)

| Vueltas | 1 | 2 | 3 | 4 | 6 | 8 | 12 | 24 |
|---|---|---|---|---|---|---|---|---|
| Lr (bpn) | 12,380 | 12,134 | 12,066 | 12,047 | 12,037 | 12,035 | 12,034 | 12,034 |

L4, entrenado siempre con 4 vueltas, sólo funciona bien con 4: pasa de 12,01 a 13,12 con 3 y a 12,53 con 5. Lr paga 0,04 bits a cambio de poder variar.

### El modelo no "piensa" claramente más en el movimiento armónico (H5)

El coeficiente es positivo en las 3 semillas (0,026; 0,028; 0,027) y supera a los placebos (p = 0,01). Pero está en la mitad del tamaño mínimo que habíamos fijado, así que la hipótesis confirmatoria falla.

Además, el signo depende de cómo se controle la incertidumbre. En bruto, las notas con movimiento armónico usan 0,15 vueltas más; al compararlas con notas de igual entropía, usan 0,03 menos. No conviene leerlo como evidencia de razonamiento armónico.

Lo que más pesa es otra cosa: la primera nota de un grupo simultáneo usa más vueltas (+0,136) y la que viene después de un silencio, menos (−0,194). Esto es descriptivo.

### La salida temprana no conviene

Se probó en 20 fragmentos, dejando que cada token use las vueltas que necesita. Con 3,26 vueltas en promedio da 12,151 bpn, contra 12,131 de una profundidad fija equivalente. También fue más lenta: 182 tokens por segundo contra 280 con 3 vueltas fijas. La implementación no estaba optimizada para velocidad.

### Las métricas de generación no separan a los modelos

Cada sistema continuó 100 fragmentos reales, 2 veces cada uno. El solapamiento medio con la música real, en 15 métricas, es:

| G20 | G8 | L4 | Lr, 1 vuelta | Lr, 4 vueltas |
|---|---|---|---|---|
| 0,855 | 0,854 | 0,843 | 0,843 | 0,839 |

Son diferencias chicas y sin intervalo calculado, y G8 empata con G20 aunque predice peor. No muestran una ventaja audible de ningún modelo. Hay menos de 0,04 % de tokens inválidos en todos.

## Exploratorio (no preregistrado)

**Fuera de distribución, el orden cambia según el régimen.** En los tríos de JTD, L4 desde cero le gana a G20 en las 3 semillas (−0,054, −0,095, −0,053 a 16 épocas). Con preentrenamiento pasa al revés (+0,059, +0,061, +0,055). Podría indicar que compartir capas ayuda a generalizar sin preentrenamiento, pero se vio después de abrir test: hace falta un experimento propio.

**L4 tolera mejor el sobreentrenamiento.** En validación, entre las épocas 16 y 32, L4 empeora 0,22 bits y G20, 0,72. Los dos usan distinto dropout y learning rate, y L4 tiene menos parámetros, así que no se puede atribuir sólo a compartir capas.

## Limitaciones

1. **Un solo preentrenamiento de L4 y de G20.** Las 3 semillas comparten ese punto de partida, y los intervalos no incluyen esa variación. En G8, donde hay dos, la diferencia es de 0,010 bits tras el ajuste: chica frente a los efectos, pero no la mide en los otros modelos.
2. **Learning rate en el borde de la grilla.** En jazz ganó el valor más alto probado, tanto en FT como en SCR. Con valores mayores los números podrían moverse. En FT, además, la mejor época fue la última (la 4), así que el ajuste podría no estar saturado.
3. **SCR es desparejo.** G8 y Lr tienen una sola semilla, así que ρ desde cero (0,54) es sólo descriptivo.
4. **Pocos álbumes en test.** Los intervalos de PiJAMA se apoyan en 28 grupos pianista–álbum (el plan contaba 29).
5. **Transcripciones automáticas.** Los datos salen de audio transcripto, con sus errores, y el pedal está incorporado en las duraciones.
6. **Un solo tamaño y un solo dominio.** No sabemos si ρ se mantiene con modelos más grandes.
7. **Sin prueba de escucha.** Las métricas automáticas no reemplazan el juicio de personas.

## Qué haría después

1. Una segunda semilla de preentrenamiento para L4 y G20 (unas 25 h de GPU): ataca la limitación principal.
2. Un experimento preregistrado sobre generalización fuera de distribución sin preentrenamiento, a partir de lo visto en JTD.
3. La prueba de escucha, que ya tiene el script armado.

## Dónde está cada cosa

- Tablas completas: [summary.md](summary.md) y `tables/`. Costos por corrida: `tables/accounting.csv`.
- H3, H4, H5 y salida temprana: `h3.json`, `h3_scr16.json`, `h4.json`, `h5.json`, `adaptive.json`.
- sha256 del preregistro: `8823051fb4eadd0f81143a260d23c77aeb71ae2f648eda0c9fe7f142520354b5`.
- Muestras: `gen/` (fuera de git; se regeneran con `scripts/generate.py`). El audio para escuchar usa un sintetizador simple, no un piano real.
- Los datos y Aria tienen licencias no comerciales: no redistribuir tokens ni checkpoints sin revisarlas.
