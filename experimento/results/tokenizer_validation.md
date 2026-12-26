# Validación del tokenizador (PLAN §5.5)

Criterios: ida y vuelta exacta, 0 violaciones de gramática, tokens del store = BOS + encode + EOS, error de onset media ≤ 3.5 ms y p95 ≤ 5.5 ms.

| fuente | piezas | notas | ida y vuelta fallidas | store distinto | violaciones | error onset media (ms) | error onset p95 (ms) | resultado |
|---|---|---|---|---|---|---|---|---|
| pijama | 2777 | 7110334 | 0 | 0 | 0 | 2.37 | 5.00 | OK |
| jtd | 1294 | 2174831 | 0 | 0 | 0 | 2.38 | 5.00 | OK |

## Estadísticas por fuente

| fuente | tokens por nota | notas por segundo | fracción de notas sin TimeShift (acordes) | duración ms p5/p25/p50/p75/p95 | velocidad p5/p25/p50/p75/p95 |
|---|---|---|---|---|---|
| pijama | 3.720 | 9.13 | 0.281 | 50 / 110 / 280 / 640 / 1860 | 40 / 55 / 66 / 76 / 86 |
| jtd | 3.776 | 13.29 | 0.224 | 10 / 70 / 130 / 280 / 700 | 45 / 60 / 71 / 81 / 91 |
