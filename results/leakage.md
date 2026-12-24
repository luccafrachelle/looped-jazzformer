# Fuga entre datasets (PLAN §4.5–4.6)

## Aria contra PiJAMA y JTD

Segmentos de Aria con audio_score ≥ 0,9: 586.996 (514.037 archivos, 45156,0 h).

| criterio | segmentos | archivos | horas |
|---|---|---|---|
| 6-gramas con voto ≥ 0,08 | 2.066 | 2.023 | 140,7 |
| 8-gramas sin voto ≥ 0,10 | 2.014 | 1.955 | 185,6 |
| unión (excluida de P-all) | 2.510 | 2.445 | 203,7 |
| sólo 8-gramas sin voto | 444 | 431 | 63,0 |

### Banda dudosa 0,04–0,08

| configuración | segmentos en la banda | de ellos, fuera de P-all por la otra configuración |
|---|---|---|
| 6-gramas con voto | 6.369 | 348 |
| 8-gramas sin voto | 3.437 | 198 |

### Histograma de scores de fuga (6-gramas con voto)

| score | segmentos |
|---|---|
| [0,00; 0,02) | 534.461 |
| [0,02; 0,04) | 44.100 |
| [0,04; 0,08) | 6.369 |
| [0,08; 0,10) | 480 |
| [0,10; 0,20) | 701 |
| [0,20; 0,30) | 174 |
| [0,30; 0,40) | 139 |
| [0,40; 0,50) | 159 |
| [0,50; 0,60) | 196 |
| [0,60; 0,70) | 132 |
| [0,70; 0,80) | 65 |
| [0,80; 0,90) | 15 |
| [0,90; ∞) | 5 |

### Histograma de scores de fuga (8-gramas sin voto)

| score | segmentos |
|---|---|
| [0,00; 0,02) | 564.289 |
| [0,02; 0,04) | 16.890 |
| [0,04; 0,08) | 3.437 |
| [0,08; 0,10) | 366 |
| [0,10; 0,20) | 800 |
| [0,20; 0,30) | 458 |
| [0,30; 0,40) | 345 |
| [0,40; 0,50) | 186 |
| [0,50; 0,60) | 96 |
| [0,60; 0,70) | 65 |
| [0,70; 0,80) | 42 |
| [0,80; 0,90) | 18 |
| [0,90; ∞) | 4 |

### Segmentos marcados por género

| género | marcados | total | fracción |
|---|---|---|---|
| jazz | 938 | 24.032 | 3,90 % |
| classical | 777 | 224.718 | 0,35 % |
| <sin género> | 351 | 146.538 | 0,24 % |
| ragtime | 316 | 5.268 | 6,00 % |
| soundtrack | 36 | 73.247 | 0,05 % |
| pop | 34 | 88.962 | 0,04 % |
| blues | 24 | 1.648 | 1,46 % |
| folk | 22 | 7.285 | 0,30 % |
| rock | 8 | 7.894 | 0,10 % |
| ambient | 4 | 7.197 | 0,06 % |

### Los 20 mejores matches

| file_id | seg | género | intérprete | compositor | score voto | score sin voto | referencia |
|---|---|---|---|---|---|---|---|
| 569173 | 0 | jazz | nan | corea | 0,948 | 0,734 | PiJAMA 2016 (kong) |
| 301767 | 0 | nan | nan | corea | 0,933 | 0,902 | PiJAMA 2406 (kong) |
| 184618 | 0 | jazz | nan | mehldau | 0,917 | 0,882 | PiJAMA 1736 (hawthorne) |
| 133595 | 0 | jazz | nan | corea | 0,917 | 0,850 | PiJAMA 2558 (kong) |
| 346180 | 0 | jazz | nan | corea | 0,902 | 0,928 | PiJAMA 2292 (hawthorne) |
| 803720 | 0 | jazz | nan | nan | 0,880 | 0,815 | PiJAMA 1206 (kong) |
| 367420 | 0 | jazz | nan | corea | 0,867 | 0,661 | PiJAMA 2663 (kong) |
| 287251 | 0 | classical | nan | scriabin | 0,852 | 0,760 | PiJAMA 2144 (kong) |
| 189518 | 0 | jazz | nan | nan | 0,850 | 0,801 | PiJAMA 1492 (kong) |
| 341282 | 0 | jazz | nan | mehldau | 0,850 | 0,746 | PiJAMA 1676 (hawthorne) |
| 478190 | 0 | jazz | nan | nan | 0,848 | 0,749 | PiJAMA 260 (kong) |
| 625358 | 0 | jazz | nan | porter | 0,842 | 0,667 | PiJAMA 657 (kong) |
| 905784 | 0 | jazz | nan | hiromi | 0,837 | 0,832 | PiJAMA 1206 (kong) |
| 605760 | 0 | jazz | nan | nan | 0,836 | 0,828 | PiJAMA 190 (kong) |
| 643054 | 0 | jazz | nan | porter | 0,830 | 0,692 | PiJAMA 2294 (hawthorne) |
| 167732 | 0 | jazz | nan | nan | 0,820 | 0,770 | PiJAMA 1206 (kong) |
| 734662 | 0 | jazz | nan | nan | 0,815 | 0,733 | PiJAMA 31 (hawthorne) |
| 312673 | 0 | pop | nan | wonder | 0,808 | 0,743 | PiJAMA 1994 (kong) |
| 541687 | 0 | jazz | nan | corea | 0,808 | 0,830 | PiJAMA 2577 (hawthorne) |
| 490944 | 0 | nan | nan | mancini | 0,807 | 0,714 | PiJAMA 79 (kong) |

## JTD contra PiJAMA y duplicados internos de PiJAMA

JTD: 1.294 piezas; 1 con match ≥ 0,08 contra PiJAMA-train (fuera de jtd_eval); 1 en la banda 0,04–0,08.

Duplicados internos de PiJAMA: ver `split_check.md` (agrupados por fingerprint antes del split por álbum).

## Deduplicación del held-out de Aria (PLAN §4.6)

Held-out: 2.946 segmentos (2.583 archivos). `heldout_score` = score máximo (6-gramas con voto) contra Aria-train; con ≥ 0,5 es la misma grabación y pasa a `heldout_dup`.

| split | segmentos | archivos | tokens |
|---|---|---|---|
| heldout_dup | 695 | 626 | 5.586.673 |
| aria_val | 274 | 251 | 2.000.550 |
| aria_test | 1.977 | 1.754 | 13.903.529 |

### Histograma de heldout_score

| score | segmentos |
|---|---|
| [0,00; 0,02) | 62 |
| [0,02; 0,04) | 363 |
| [0,04; 0,08) | 648 |
| [0,08; 0,10) | 175 |
| [0,10; 0,20) | 363 |
| [0,20; 0,30) | 250 |
| [0,30; 0,40) | 214 |
| [0,40; 0,50) | 176 |
| [0,50; 0,60) | 114 |
| [0,60; 0,70) | 125 |
| [0,70; 0,80) | 144 |
| [0,80; 0,90) | 150 |
| [0,90; ∞) | 162 |

### Fracción descartada por género

| género | descartados | held-out | fracción |
|---|---|---|---|
| <sin género> | 171 | 768 | 22,27 % |
| ambient | 3 | 27 | 11,11 % |
| atonal | 0 | 1 | 0,00 % |
| blues | 3 | 9 | 33,33 % |
| classical | 340 | 1.028 | 33,07 % |
| folk | 6 | 43 | 13,95 % |
| jazz | 21 | 143 | 14,69 % |
| pop | 65 | 465 | 13,98 % |
| ragtime | 4 | 27 | 14,81 % |
| rock | 0 | 44 | 0,00 % |
| soundtrack | 82 | 391 | 20,97 % |

heldout_leak (held-out con fuga, fuera de val/test): 12 segmentos (12 archivos, 113.636 tokens); el held-out sale de P-all, así que estos archivos no entran en ningún split.

Subconjunto de Aria-test con heldout_score < 0,08 (robustez de PRE, §8.2): 945 de 1.977 segmentos, 5.046.087 de 13.903.529 tokens.

Fracción del held-out en [0,3; 0,5): 13,24 %.

**AVISO:** más del 2,00 % del held-out cae en [0,3; 0,5), tramo que mezcla duplicados con ruido y otras interpretaciones. El umbral se mantiene en 0,5: la mezcla la cubre la regla de robustez con el subconjunto < 0,08 (§8.2).
