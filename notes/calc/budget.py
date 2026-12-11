# Planning arithmetic: params, train FLOPs/token, hours per arm (not project code)
T, V = 2048, 400
def lay(d): return 12*d*d                      # attn 4d^2 + SwiGLU(h=8d/3) 8d^2
def attn_f(d): return 2*T*d                    # causal attention fwd FLOPs/token/layer
def arms(d):
    inj = 2*d*d
    out = {}
    # (unique non-emb params, fwd FLOPs/token, bwd FLOPs/token)
    for name, L in [("G-U (8 capas)", 8), ("G-E (20 capas)", 20)]:
        f = 2*L*lay(d) + L*attn_f(d) + 2*d*V
        out[name] = (L*lay(d), f, 2*f)
    # looped P2 + C4*r + K2 ; full BPTT r=4
    def loop_cost(r, k):
        pk = 4*(2*lay(d) + attn_f(d))                    # prelude+coda fwd
        it = 4*(2*lay(d) + attn_f(d)) + 2*inj            # one core iteration fwd
        f = pk + r*it + 2*d*V
        b = 2*(pk + min(r, k)*it + 2*d*V)
        return f, b
    f, b = loop_cost(4, 4); out["L4 (r=4, BPTT completo)"] = (8*lay(d)+inj, f, b)
    # random depth r ~ U{1..8}, k=4
    fs = bs = 0
    for r in range(1, 9):
        f, b = loop_cost(r, 4); fs += f/8; bs += b/8
    out["Lr (r~U{1..8}, k=4)"] = (8*lay(d)+inj, fs, bs)
    return out
for d, eff in [(768, 43e12), (512, 38e12)]:
    print(f"\n== d={d}  (TFLOPS sostenidos supuestos: {eff/1e12:.0f}) ==")
    print(f"{'brazo':28s} {'params(M)':>9s} {'GFLOP/tok':>9s} {'ktok/s':>7s} {'h@1B':>6s} {'h@1.5B':>6s} {'h@2B':>6s}")
    for k, (p, f, b) in arms(d).items():
        fl = f + b; tps = eff/fl
        print(f"{k:28s} {p/1e6:9.1f} {fl/1e9:9.3f} {tps/1e3:7.1f} {1e9/tps/3600:6.1f} {1.5e9/tps/3600:6.1f} {2e9/tps/3600:6.1f}")
