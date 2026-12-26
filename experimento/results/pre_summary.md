# Resumen de PRE (Aria-val al final de PRE)

| Brazo | Corrida | Aria-val | PiJAMA-val (zero-shot) | Aria-val r=1 | Aria-val r=8 | ‖h‖ | cos entre tokens | ‖W_h‖/‖W_e‖ | Marcas |
|---|---|---|---|---|---|---|---|---|---|
| G8 | pre_G8 | 8.9490 | 13.3796 | — | — | — | — | — | DONE |
| L4 | pre_L4 | 8.7769 | 13.2534 | 13.7730 | 9.4488 | 130.6 123.9 132.2 149.4 | 0.2033 | 0.9751 | DONE |
| G20 | pre_G20 | 8.5980 | 13.1761 | — | — | — | — | — | DONE |
| Lr | pre_Lr | 8.8360 | 13.3078 | 9.2842 | 8.8270 | 156.7 151.2 149.6 | 0.0621 | 0.8679 | DONE |
| G8s1 | pre_G8s1 | 8.9465 | 13.3583 | — | — | — | — | — | DONE |

**Compuerta de H0 (G20 < G8 en Aria-val):** cumple (G20 8.5980 vs G8 8.9490). La afirmación se mide en Aria-test después del preregistro.

## Criterio de recurrencia al final de PRE (PLAN §7.6)

bpn(r=1) − bpn(r=4) < 1 % de bpn(r=4) en Aria-val → el brazo ignora la recurrencia: H1/H2 con la salvedad "el looped no usó la recurrencia" y H4/H5 "no interpretables".

| Brazo | bpn_r1 | bpn_r4 | rel_gap | ignored |
|---|---|---|---|---|
| L4 | 13.7730 | 8.7769 | 0.5692 | False |
| Lr | 9.2842 | 8.8360 | 0.0507 | False |
