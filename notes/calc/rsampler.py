import numpy as np
rng = np.random.default_rng(0)
def sample(n, mean_r=4, sigma=0.5, rmax=12):
    lam_mean = mean_r - 1
    tau = rng.normal(np.log(lam_mean) - sigma**2/2, sigma, n)
    r = rng.poisson(np.exp(tau)) + 1
    return np.minimum(r, rmax)
r = sample(2_000_000)
vals, cnt = np.unique(r, return_counts=True)
print("E[r]=%.3f  P(r=1)=%.3f  P(r>8)=%.4f" % (r.mean(), (r==1).mean(), (r>8).mean()))
print(" ".join(f"{v}:{c/len(r):.3f}" for v, c in zip(vals, cnt)))
d, T, V = 768, 2048, 400
lay = 12*d*d; att = 2*T*d; inj = 2*d*d
pk = 4*(2*lay + att); it = 4*(2*lay + att) + 2*inj
def cost(r, k=8):
    f = pk + r*it + 2*d*V
    return f + 2*(pk + min(r, k)*it + 2*d*V)
c = np.array([cost(int(x)) for x in vals]); p = cnt/len(r)
print("Lr train GFLOP/token = %.3f ; L4 = %.3f" % ((c*p).sum()/1e9, cost(4)/1e9))
print("max-r step memory proxy: layers with grad at r=8 -> %d" % (4 + 8*4))
for eff in (43e12,):
    tps = eff/((c*p).sum())
    print("Lr ktok/s=%.1f  h@1B=%.1f h@1.5B=%.1f h@2B=%.1f" % (tps/1e3, 1e9/tps/3600, 1.5e9/tps/3600, 2e9/tps/3600))
