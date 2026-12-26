"""Lower bound of ||W_h||_F / ||W_e||_F after the LR sweep when the gradient on W_h is pure zero-mean noise.
AdamW(0.9, 0.95, eps 1e-8, wd 0.1 decoupled), WSD: warmup 150, plateau, linear decay over the last 20 % of 1526 steps.
W_e starts at I and gets the same kind of noise gradient. 768x768 simulated on a 256x768 slice (norms rescaled)."""
import numpy as np
def lr_at(s, peak, total=1526, warm=150, frac=0.2):
    if s < warm: return peak * (s + 1) / warm
    d0 = int(total * (1 - frac))
    return peak if s < d0 else peak * max(0.0, (total - s) / (total - d0))
def run(peak, grad_scale, signal=0.0, seed=0, rows=256, d=768, total=1526):
    rng = np.random.default_rng(seed)
    Wh = np.zeros((rows, d), np.float32); We = np.eye(d, dtype=np.float32)[:rows]
    m_h = np.zeros_like(Wh); v_h = np.zeros_like(Wh); m_e = np.zeros_like(We); v_e = np.zeros_like(We)
    sig_dir = rng.standard_normal(Wh.shape).astype(np.float32)  # fixed "useful" direction for the signal case
    for s in range(total):
        lr = lr_at(s, peak, total)
        for W, m, v, extra in ((Wh, m_h, v_h, signal * sig_dir), (We, m_e, v_e, 0.0)):
            g = grad_scale * (rng.standard_normal(W.shape).astype(np.float32) + extra)
            m *= 0.9; m += 0.1 * g; v *= 0.95; v += 0.05 * g * g
            mh = m / (1 - 0.9 ** (s + 1)); vh = v / (1 - 0.95 ** (s + 1))
            W -= lr * (mh / (np.sqrt(vh) + 1e-8) + 0.1 * W)
    return np.linalg.norm(Wh) / np.linalg.norm(We)
for peak in (1e-4, 2e-4, 4e-4):
    for gs in (1e-4, 1e-6):
        print(f"peak {peak:.0e} grad_scale {gs:.0e}: noise only ratio = {run(peak, gs):.3f}; with weak signal (0.1) = {run(peak, gs, signal=0.1):.3f}")
