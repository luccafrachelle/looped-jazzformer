"""Arma widgets/datos.html (window.JAZZ) con los números de experimento/results/ y las notas de audio/notas.json.

Uso: python scripts/datos_widgets.py    (sólo biblioteca estándar; ningún número se escribe a mano)
"""
import csv
import json
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
RES = RAIZ / "experimento" / "results"


def filas(nombre):
    with open(RES / nombre, newline="") as f:
        return list(csv.DictReader(f))


r4 = lambda x: round(float(x), 4)
bpn = {(f["regime"], f["arm"], f["split"], f["seed"]): float(f["bpn"]) for f in filas("tables/bpn.csv")}
D = {}
D["rec"] = [{"id": reg, "rho": r4(f["rho"]), "lo": r4(f["lo"]), "hi": r4(f["hi"]),
             "bpn": {a: r4(bpn[reg, a, split, "avg"]) for a in ("G8", "L4", "G20")}}
            for reg, split in (("pre", "aria_test"), ("ft", "test"), ("scr", "test"))
            for f in filas("tables/rho.csv") if (f["regime"], f["split"]) == (reg, split)]
curvas = filas("tables/r_curves.csv")
D["Lr"] = [[int(f["r"]), r4(f["bpn"])] for f in curvas if f["arm"] == "Lr" and f["seed"] == "avg"]
D["L4"] = [[int(f["r"]), r4(f["bpn"])] for f in curvas if f["arm"] == "L4" and f["seed"] == "0"]
costo = {f["arm"]: f for f in filas("tables/accounting.csv") if f["regime"] == "pre"}
D["costo"] = {a: {"params": round(int(costo[a]["params_total"]) / 1e6, 1),
                  "gflop": round(float(costo[a]["infer_flops_per_token"]) / 1e9, 2)} for a in ("G8", "L4", "G20")}
h5 = json.loads((RES / "h5.json").read_text())
tipo = filas("exit_by_type.csv")
D["h5"] = {
    "vueltas": {t: r4(sum(v) / len(v)) for t in ("pitch", "time", "dur", "vel")
                for v in [[float(f["e_tau_star"]) for f in tipo if f["type"] == t]]},
    "coef": [r4(h5["fit"]["coef_hcdf"])] + [r4(h5["robustness"][s]["coef_hcdf"]) for s in ("1", "2")],
    "ic": [r4(h5["fit"]["ci_lo_cr1"]), r4(h5["fit"]["ci_hi_cr1"])], "umbral": 0.05,
    "bruto": r4(h5["matched_gap"]["raw_gap"]), "igual": r4(h5["matched_gap"]["gap"])}
D["notas"] = json.loads((RAIZ / "audio" / "notas.json").read_text())
(RAIZ / "widgets" / "datos.html").write_text(
    "<script>/* Generado por scripts/datos_widgets.py: no editar a mano. */\nwindow.JAZZ = "
    + json.dumps(D, separators=(",", ":")) + ";</script>\n")
print(json.dumps({k: v for k, v in D.items() if k != "notas"}, indent=None))
