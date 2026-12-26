# Estadísticas del corpus de Aria (PLAN §4.6–4.7)

| conjunto | segmentos | archivos | horas | notas | tokens | tokens/nota | notas/s |
|---|---|---|---|---|---|---|---|
| P-all (in_pool) | 581.540 | 509.350 | 44728,0 | 1.117.971.251 | 4271975876 | 3,821 | 6,94 |
| train | 584.038 | 511.442 | 44930,7 | 1.124.226.384 | 4295848967 | 3,821 | 6,95 |
| heldout_leak | 12 | 12 | 1,1 | 29.609 | 113636 | 3,838 | 7,75 |
| heldout_dup | 695 | 626 | 61,6 | 1.459.821 | 5586673 | 3,827 | 6,58 |
| aria_val | 274 | 251 | 19,4 | 524.197 | 2000550 | 3,816 | 7,50 |
| aria_test | 1.977 | 1.754 | 143,2 | 3.644.068 | 13903529 | 3,815 | 7,07 |
| todo | 586.996 | 514.037 | 45156,0 | 1.129.884.079 | 4317453355 | 3,821 | 6,95 |

Total de tokens de P-all: **4271975876** (BOS y EOS incluidos).

Fracción de notas de P-all sin TimeShift previo (acordes en la grilla de 10 ms): 18,14 %.

## Distribuciones por segmento de P-all (p5 / p25 / p50 / p75 / p95)

| magnitud | valores |
|---|---|
| segundos | 65,0 / 128,2 / 199,3 / 279,8 / 690,1 |
| notas | 308 / 714 / 1215 / 2083 / 5744 |
| tokens | 1196 / 2752 / 4652 / 7913 / 22022 |
| notas/s | 2,9 / 4,5 / 6,2 / 8,8 / 13,9 |
| audio_score | 0,916 / 0,953 / 0,975 / 0,987 / 0,997 |

## Géneros de P-all (por tokens)

| género | tokens | fracción |
|---|---|---|
| classical | 1894649260 | 44,35 % |
| <sin género> | 990788408 | 23,19 % |
| pop | 561412917 | 13,14 % |
| soundtrack | 434240177 | 10,16 % |
| jazz | 176174023 | 4,12 % |
| rock | 62763372 | 1,47 % |
| ambient | 56216468 | 1,32 % |
| ragtime | 44327190 | 1,04 % |
| folk | 39107773 | 0,92 % |
| blues | 11021842 | 0,26 % |
| atonal | 1274446 | 0,03 % |
