import torch, torch.nn.functional as F, time
from torch.nn.attention import sdpa_kernel, SDPBackend
print("torch", torch.__version__, "cuda", torch.version.cuda, "cudnn", torch.backends.cudnn.version(), "cap", torch.cuda.get_device_capability(), "arch_list", torch.cuda.get_arch_list())
B, H, T = 8, 12, 2048
for hd in (64, 128):
    q, k, v = (torch.randn(B, H, T, hd, device="cuda", dtype=torch.bfloat16, requires_grad=True) for _ in range(3))
    for be in (SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.CUDNN_ATTENTION, SDPBackend.MATH):
        try:
            with sdpa_kernel([be]):
                for _ in range(3):
                    o = F.scaled_dot_product_attention(q, k, v, is_causal=True); o.sum().backward()
                torch.cuda.synchronize(); t0 = time.perf_counter()
                for _ in range(10):
                    o = F.scaled_dot_product_attention(q, k, v, is_causal=True); o.sum().backward()
                torch.cuda.synchronize(); dt = (time.perf_counter() - t0) / 10
            with sdpa_kernel([SDPBackend.MATH]):
                ref = F.scaled_dot_product_attention(q.float(), k.float(), v.float(), is_causal=True)
            err = (o.float() - ref).abs().max().item()
            print(f"hd={hd} {be.name:20s} OK  fwd+bwd {dt*1000:7.2f} ms  max_abs_err_vs_fp32_math={err:.4f}")
        except Exception as e:
            print(f"hd={hd} {be.name:20s} FAIL {type(e).__name__}: {str(e)[:150]}")
