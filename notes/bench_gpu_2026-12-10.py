# Throwaway hardware benchmark for PLANNING ONLY (not project code).
# Measures bf16 matmul TFLOPS and GPT / looped-transformer training throughput
# on this GPU so the plan's time estimates use real numbers.
import argparse, json, time
import torch, torch.nn as nn, torch.nn.functional as F

p = argparse.ArgumentParser()
p.add_argument("--compile", action="store_true")
p.add_argument("--only", default="")
p.add_argument("--out", default="bench_results.jsonl")
p.add_argument("--steps", type=int, default=25)
p.add_argument("--warmup", type=int, default=8)
args = p.parse_args()
torch.backends.cuda.matmul.allow_tf32 = True
dev = "cuda"
V, T = 512, 2048


def log(rec):
    print(json.dumps(rec), flush=True)
    with open(args.out, "a") as f:
        f.write(json.dumps(rec) + "\n")


def bench_matmul(M, K, N, secs=6.0):
    a = torch.randn(M, K, device=dev, dtype=torch.bfloat16)
    b = torch.randn(K, N, device=dev, dtype=torch.bfloat16)
    for _ in range(5):
        a @ b
    torch.cuda.synchronize()
    n, t0 = 0, time.perf_counter()
    while time.perf_counter() - t0 < secs:
        for _ in range(10):
            a @ b
        torch.cuda.synchronize()
        n += 10
    dt = time.perf_counter() - t0
    log({"kind": "matmul", "M": M, "K": K, "N": N, "tflops": round(2 * M * K * N * n / dt / 1e12, 1)})


class Block(nn.Module):
    def __init__(self, d, nh):
        super().__init__()
        self.n1, self.n2 = nn.RMSNorm(d), nn.RMSNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.o = nn.Linear(d, d, bias=False)
        self.fc = nn.Linear(d, 4 * d, bias=False)
        self.proj = nn.Linear(4 * d, d, bias=False)
        self.nh = nh

    def forward(self, x):
        B, T_, D = x.shape
        q, k, v = self.qkv(self.n1(x)).view(B, T_, 3, self.nh, D // self.nh).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.o(a.transpose(1, 2).reshape(B, T_, D))
        return x + self.proj(F.gelu(self.fc(self.n2(x)), approximate="tanh"))


class GPT(nn.Module):
    def __init__(self, d, L, nh):
        super().__init__()
        self.emb = nn.Embedding(V, d)
        self.blocks = nn.ModuleList(Block(d, nh) for _ in range(L))
        self.norm, self.head = nn.RMSNorm(d), nn.Linear(d, V, bias=False)
        self.L_eff = L

    def forward(self, x):
        h = self.emb(x)
        for b in self.blocks:
            h = b(h)
        return self.head(self.norm(h))


class Looped(nn.Module):
    def __init__(self, d, P, C, K, nh, r, kbptt):
        super().__init__()
        self.emb = nn.Embedding(V, d)
        self.pre = nn.ModuleList(Block(d, nh) for _ in range(P))
        self.core = nn.ModuleList(Block(d, nh) for _ in range(C))
        self.coda = nn.ModuleList(Block(d, nh) for _ in range(K))
        self.inject = nn.Linear(2 * d, d, bias=False)
        self.snorm = nn.RMSNorm(d)
        self.norm, self.head = nn.RMSNorm(d), nn.Linear(d, V, bias=False)
        self.r, self.k = r, kbptt
        self.L_eff = P + r * C + K

    def step(self, h, e):
        h = self.inject(torch.cat([h, e], -1))
        for b in self.core:
            h = b(h)
        return self.snorm(h)

    def forward(self, x):
        e = self.emb(x)
        for b in self.pre:
            e = b(e)
        h = torch.randn_like(e) * 0.02
        n_free = max(0, self.r - self.k)
        if n_free:
            with torch.no_grad():
                for _ in range(n_free):
                    h = self.step(h, e)
        for _ in range(self.r - n_free):
            h = self.step(h, e)
        for b in self.coda:
            h = b(h)
        return self.head(self.norm(h))


def n_params(m):
    return sum(p.numel() for p in m.parameters())


def bench_model(name, model, B, d, flops_tok):
    model = model.to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, fused=True)
    fwd = torch.compile(model) if args.compile else model
    x = torch.randint(0, V, (B, T + 1), device=dev)
    torch.cuda.reset_peak_memory_stats()

    def one():
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = fwd(x[:, :-1])
            loss = F.cross_entropy(logits.float().view(-1, V), x[:, 1:].reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)

    t_c = time.perf_counter()
    for _ in range(args.warmup):
        one()
    torch.cuda.synchronize()
    t_w = time.perf_counter() - t_c
    t0 = time.perf_counter()
    for _ in range(args.steps):
        one()
    torch.cuda.synchronize()
    dt = (time.perf_counter() - t0) / args.steps
    tok_s = B * T / dt
    log({"kind": "train", "name": name, "compile": args.compile, "B": B, "T": T, "d": d,
         "params_M": round(n_params(model) / 1e6, 1), "L_eff": model.L_eff,
         "step_s": round(dt, 3), "tok_per_s": round(tok_s), "eff_tflops": round(flops_tok * tok_s / 1e12, 1),
         "peak_mem_GB": round(torch.cuda.max_memory_allocated() / 2**30, 1), "warmup_s": round(t_w, 1)})
    del model, opt, fwd
    torch.cuda.empty_cache()


def flops_per_token(nonemb_params_eff, L_eff, d):
    # 6N (fwd+bwd) + causal attention 6*L*T*d + head 6*d*V
    return 6 * nonemb_params_eff + 6 * L_eff * T * d + 6 * d * V


def layer_params(d):
    return 12 * d * d


CONFIGS = {
    # name: (builder, B, d, flops/token)
    "gpt_d512_L8": (lambda: GPT(512, 8, 8), 16, 512, flops_per_token(8 * layer_params(512), 8, 512)),
    "gpt_d512_L20": (lambda: GPT(512, 20, 8), 16, 512, flops_per_token(20 * layer_params(512), 20, 512)),
    "gpt_d768_L12": (lambda: GPT(768, 12, 12), 16, 768, flops_per_token(12 * layer_params(768), 12, 768)),
    "gpt_d768_L20": (lambda: GPT(768, 20, 12), 8, 768, flops_per_token(20 * layer_params(768), 20, 768)),
    # looped: prelude 2, core 4 x r, coda 2 -> L_eff = 4 + 4r
    "loop_d768_r4_full": (lambda: Looped(768, 2, 4, 2, 12, r=4, kbptt=4), 8, 768,
                          flops_per_token((4 + 16) * layer_params(768) + 4 * 2 * 768 * 768, 20, 768)),
    # r=8 with truncated backprop through last 4 iterations: fwd 36 layers, bwd 20 layers.
    # FLOPs/token counted as 2N_fwd(36 layers) + 4N_bwd(20 layers) (+attention similarly).
    "loop_d768_r8_k4": (lambda: Looped(768, 2, 4, 2, 12, r=8, kbptt=4), 8, 768,
                        2 * (36 * layer_params(768)) + 4 * (20 * layer_params(768))
                        + 2 * 36 * T * 768 + 4 * 20 * T * 768 + 6 * 768 * V),
}

if __name__ == "__main__":
    log({"kind": "env", "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0)})
    if not args.only:
        bench_matmul(8192, 8192, 8192)
        bench_matmul(16384, 768, 3072)
        bench_matmul(16384, 3072, 768)
    names = args.only.split(",") if args.only else list(CONFIGS)
    for n in names:
        b, B, d, fl = CONFIGS[n]
        try:
            bench_model(n, b(), B, d, fl)
        except Exception as ex:  # noqa: BLE001
            log({"kind": "error", "name": n, "compile": args.compile, "err": repr(ex)[:400]})
            torch.cuda.empty_cache()
