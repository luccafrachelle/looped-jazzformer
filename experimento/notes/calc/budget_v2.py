# Presupuesto de GPU del plan v2 (aritmetica de planificacion, no es codigo del proyecto).
# GFLOP/token de PLAN §6.2 (verificados por el critico, ronda 1). Supuesto: 43 TFLOPS
# sostenidos entrenando y 35 TFLOPS en forward puro (evaluacion), por prudencia.
TRAIN = {"G8": 0.42, "G20": 1.04, "L4": 1.07, "Lr": 1.05}           # GFLOP/token, fwd+bwd
def infer(arm, r=4):                                                # GFLOP/token, ctx 2048 promedio
    if arm in ("L4", "Lr"):                                         # L4 y Lr comparten arquitectura
        return 0.36 if (arm == "L4" and r == 4) else 0.069 + 0.072 * r
    return {"G8": 0.14, "G20": 0.35}[arm]
TF_TRAIN, TF_EVAL = 43e12, 35e12
BATCH = 64 * 2048
EPOCH = 160 * BATCH                    # PiJAMA-train con aumentos, ~21M tokens
ARIA_VAL, PIJ_VAL, PIJ_TEST = 2e6, 2.7e6, 2.7e6
TRAIN_SUB = 2e6                        # subconjunto fijo de train para la brecha train-val (SCR)

def h_train(arm, tokens):
    return tokens * TRAIN[arm] * 1e9 / TF_TRAIN / 3600

def h_eval_nonoverlap(arm, tokens, r=4):        # ventanas de 2048 sin solapamiento
    return tokens * infer(arm, r) * 1e9 / TF_EVAL / 3600

def h_eval_stride(arm, tokens, r=4):            # paso 1024: cada token puntuado cuesta 2 forwards
    return 2 * h_eval_nonoverlap(arm, tokens, r)

def h_val_pre(arm, steps):
    """Validacion cada 500 pasos: Aria-val siempre; PiJAMA-val y (L4, Lr) r=1,8 cada 4 evaluaciones."""
    n = steps // 500 + 1
    n4 = n // 4 + 1
    h = n * h_eval_nonoverlap(arm, ARIA_VAL) + n4 * h_eval_nonoverlap(arm, PIJ_VAL)
    if arm in ("L4", "Lr"):
        h += n4 * (h_eval_nonoverlap(arm, ARIA_VAL, 1) + h_eval_nonoverlap(arm, ARIA_VAL, 8))
    return h

def run_pre(arm, tokens):
    steps = int(tokens // BATCH)
    return h_train(arm, tokens) + h_val_pre(arm, steps)

def run_branches(arm, branch_epochs, n_done, scr=False):
    """Protocolo de ramas: tramo constante hasta la ultima rama corrida + ramas (20 % de lo transcurrido).
    n_done = cuantas ramas se corren antes de que la regla de parada corte."""
    pts = branch_epochs[:n_done]
    steps = pts[-1] * 160 + sum(0.2 * p * 160 for p in pts)
    h = h_train(arm, steps * BATCH)
    per_eval = h_eval_stride(arm, PIJ_VAL) + (h_eval_nonoverlap(arm, TRAIN_SUB) if scr else 0)
    return h + n_done * per_eval

ARMS = ["G8", "G20", "L4", "Lr"]
rows = []
rows.append(("Fase 0 (bench) + Fase 2 (humo, overfit)", 2.0))

sweep = sum(run_pre(a, 200e6) for a in ARMS) * 4
rows.append(("Fase 3: barrido, 4 brazos x 4 LR (200M tokens)", sweep))

pre = sum(run_pre(a, 2e9) for a in ARMS)
rows.append(("Fase 4: PRE, 4 brazos, D = 2B (+ validacion)", pre))
rows.append(("Fase 4: PRE de G8 semilla 1 (chequeo de ruido de PRE)", run_pre("G8", 2e9)))

FT_B = [1, 2, 4]
for label, n_done in [("tipico", 3), ("peor", 3)]:
    pass
ft_cfg = sum(run_branches(a, FT_B, 3) for a in ARMS)               # un config, peor caso (3 ramas)
ft = ft_cfg * 4 + ft_cfg * 2 + run_branches("G8", FT_B, 3)        # 4 configs s0 + semillas 1-2 + FT de G8-s1
rows.append(("Fase 5: FT (4 configs + semillas 1-2 + FT de G8-s1), 3 ramas", ft))

SCR_B = [2, 4, 8, 16]
def scr_total(n_done):
    g = sum(run_branches(a, SCR_B, n_done, scr=True) for a in ["G20", "L4"])
    return g * 4 + g * 2 + sum(run_branches(a, SCR_B, n_done, scr=True) for a in ["G8", "Lr"])
scr_typ, scr_worst = scr_total(3), scr_total(4)
rows.append(("Fase 5: SCR, tipico (corta tras la rama de la epoca 8)", scr_typ))

# Evaluacion final: aproximacion gruesa (test, Aria-test, JTD, barrido de r, H5, generacion)
rows.append(("Fase 6: evaluacion, H5 y generacion (estimado)", 8.0))

tot = sum(h for _, h in rows)
w = max(len(k) for k, _ in rows)
for k, h in rows:
    print(f"{k:{w}s} {h:6.1f} h")
print(f"{'TOTAL tipico':{w}s} {tot:6.1f} h  ({tot / 24:.1f} dias)")
worst = tot - scr_typ + scr_worst
print(f"{'TOTAL peor caso (SCR hasta la rama de la epoca 16)':{w}s} {worst:6.1f} h")
# Contingencias (critica r2, N5): no entran en el total
ext = 2 * sum(run_pre(a, 200e6) for a in ARMS)                     # hasta 2 extensiones de borde por brazo
planb = 4 * (run_pre("L4", 200e6) + run_pre("Lr", 200e6))         # un barrido de plan B (L4 y Lr, 4 LR)
print(f"{'  + extensiones de borde (2 por brazo)':{w}s} {ext:6.1f} h")
print(f"{'  + plan B de recurrencia (un barrido de L4 y Lr)':{w}s} {planb:6.1f} h")
print(f"{'TOTAL peor caso con contingencias':{w}s} {worst + ext + planb:6.1f} h")
print(f"{'  (cada reinicio de PRE de G20 / L4 / Lr suma)':{w}s} {run_pre('G20', 2e9):6.1f} / {run_pre('L4', 2e9):.1f} / {run_pre('Lr', 2e9):.1f} h")
print()
print("Detalle por corrida:")
for a in ARMS:
    print(f"  {a:4s} barrido {run_pre(a, 200e6):5.2f} h | PRE {run_pre(a, 2e9):5.1f} h "
          f"(val {h_val_pre(a, int(2e9 // BATCH)):4.2f} h) | FT/config {run_branches(a, FT_B, 3):4.2f} h | "
          f"SCR/config tipico {run_branches(a, SCR_B, 3, True):4.2f} h, peor {run_branches(a, SCR_B, 4, True):4.2f} h")
print()
# Opcion rapida: D = 1,5B, SCR sin eje de dropout (2 configs en vez de 4), FT sin eje de dropout
pre15 = sum(run_pre(a, 1.5e9) for a in ARMS) + run_pre("G8", 1.5e9)
g = sum(run_branches(a, SCR_B, 3, scr=True) for a in ["G20", "L4"])
scr_fast = g * 2 + g * 2 + sum(run_branches(a, SCR_B, 3, scr=True) for a in ["G8", "Lr"])
ft_fast = ft_cfg * 2 + ft_cfg * 2 + run_branches("G8", FT_B, 3)
fast = 2.0 + sweep + pre15 + ft_fast + scr_fast + 8.0
print(f"Opcion rapida (D = 1,5B; FT y SCR sin eje de dropout): {fast:.1f} h ({fast / 24:.1f} dias)")
