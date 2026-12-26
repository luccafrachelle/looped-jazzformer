2026-12-10 — Fuente: agente de investigación (literatura looped transformers)

**Looped and depth-recurrent transformers: evidence for the jazz-MIDI experiment (as of 10 Dec 2026)**

I read every number below in its primary source during this session: arXiv abstract, HTML or extracted PDF text, or a Hugging Face model card or code file. Three tags mark the exceptions:
- **[mem]**: from memory; I did not re-check the ID.
- **UNVERIFIED**: I could not confirm it in the source.
- **derived**: my own arithmetic.

## (A) Recommended recipe for our setting

**Experimental arms.** All arms use the same width, data and token budget, and each gets its own learning-rate sweep.
- **LOOP:** prelude 2 / core 4 / coda 2 layers, with a training-mean recurrence r̄ of about 4. That is 8 unique layers and 20 layer applications at r̄.
- **GPT-P (iso-parameter):** 8 layers.
- **GPT-F (iso-FLOP, equivalently iso-depth):** 20 layers.
- **Optional:** GPT-P trained on about 2.5× the tokens, which matches parameters and FLOPs at once (Parcae's design). In a small music corpus this means more epochs.
- **Sizes (derived):** with SwiGLU at 8/3·d, one layer is about 12d² parameters. At d=512, LOOP and GPT-P are about 25M and GPT-F about 63M. At d=768 they are about 57M and about 142M. Run sweeps at d=512 and the final runs at d=768.

**Architecture**

1. **Use prelude/core/coda rather than looping the whole stack.**
   - Precedents: Huginn uses (2,4,2) [2502.05171]. Parcae-140M uses 2/2/2 at d=768 [2604.12946].
   - Schwethelm et al. use 2/(16/r)/2 [2604.21106].
   - 2610.23036 (abstract) finds this "sandwich" layout "consistently improves context extraction and reasoning".
   - Mixture-of-Recursions found Middle-Cycle (first and last layers unshared) best of four sharing schemes [2507.10524].
   - Counterpoint: 2610.40325 finds looping the full model best at fixed parameters, and looping a middle block best under a fixed training-FLOP budget.

2. **Injection: s_i = Core(Linear₂d→d([s_{i−1}; e])), with e = RMSNorm(prelude(x)).**
   - Huginn: addition "works equally well for smaller models", while concatenation "works best at scale".
   - Retrofitted recurrence: the additive variant had higher training loss but similar evaluation accuracy [2511.07384].
   - Initialise the adapter as [I‖0] (Schwethelm).
   - Parcae added a LayerNorm on the prelude output to fix late-training loss spikes at 1.3B.
   - Fallback if training diverges: Parcae's constrained injection, h←Āh+B̄e+R(h,e) with Ā=exp(Δ⊙A) and A=−exp(log_A) diagonal, which keeps the spectral radius ρ(Ā)<1. Parcae's diverged runs had learned ρ≥1.

3. **Normalisation: sandwich RMSNorm in the core blocks.**
   - Huginn's form is x̂=n2(x+Attn(n1x)), then x′=n4(x̂+MLP(n3x̂)). Huginn says this is required to train the recurrence at scale.
   - Ouro's HF code puts norms before and after each sublayer and adds a final norm after every loop.
   - Add QK-norm and RoPE, as Parcae, Schwethelm et al. and Kolokolov [2611.29704] all do.

4. **Initial state s₀ = 0.** This makes r-sweeps deterministic. 2610.23036 reports that random initialisation gives "mixed or negative" returns. Huginn's s₀ ~ TN(0, σ²=2/5) is worth keeping as an ablation for path-independence analyses.

5. **Initialisation: scale residual-branch outputs by the unrolled depth.**
   - Huginn: σ_out² = 1/(5·d·l) with l = l_P + r̄·l_R + l_C; other matrices σ² = 2/(5d); embeddings multiplied by √d.
   - DeepLoop, for post-LN models [2607.13491]: α=(2N)^½ and β=(8N)^−½, where N is the unrolled depth.

**Training**

6. **Depth sampling.**
   - Use Huginn's Poisson–lognormal: τ~N(log r̄−σ²/2, σ), r=Poisson(e^τ)+1, σ=½. Set r̄ to 4–6 and cap r at about 3r̄.
   - Sample per micro-batch outside the compiled code (Huginn, Kolokolov), or per sequence with masking (Parcae: "reduces loss spikes", 1.8% overhead).
   - Consider a floor of r=2 if you do not need exits at r=1. Kolokolov (46–110M parameters, 2B tokens): including R=1 drove the per-pass gates down to about 0.1–0.5. Sampling R from {2,3,4} gave the best loss (2.909 vs 2.951 nats for the parameter-matched plain model) and lost only 0.038 nats at twice the trained depth.

7. **Backpropagation: full BPTT for r≤8**, with activation checkpointing on each core iteration. Truncate to the last k=8 iterations (Huginn) only for heavy-tail draws.
   - 2610.26030 (about 600 runs): full BPTT through fewer loops beats truncation at matched compute.
   - Schwethelm: truncation (r_bwd=⌈r/2⌉) lowers φ from 0.46 to 0.38.
   - Parcae: truncating the sampler hurt extrapolation.

8. **Loss: cross-entropy on the final iterate only** (Huginn, Parcae, Kolokolov).
   - Exit ablation: add w·CE at iteration 1 or 2 with w in {0.05, 0.1}.
   - Relaxed Recursive Transformers (RRT), Table 13: at w=0.05 the first-exit average is 46.0 with a final of 52.6, against 51.7 before exit training. Roughly equal weights (weighted CE) cost 1.2 points on the final exit. Full table in Q3.

9. **Optimiser.**
   - AdamW (0.9, 0.95), weight decay 0.1 on matrices, gradient clip 1.0 (Huginn, Ouro, Parcae and Kolokolov all clip at 1), 1–2k warmup steps, cosine or WSD decay to 10%.
   - Sweep 3 learning rates per arm on about 150M tokens. Start the plain GPT around 6e-4 (Kolokolov used 6e-4 for gated loops at this scale).
   - Start Huginn-style loops lower. Parcae's 100M Huginn-style baseline converged only at 2e-4 out of {2e-4…1e-3}, and Ouro says recurrent models "need smaller learning rates".
   - Muon was more stable than AdamW in retrofitted recurrence (AdamW spiked, then went NaN).

10. **Monitoring.**
    - Track the state norm ‖s_i‖ across iterations.
    - Track mean cosine similarity between token states. Huginn's Bad Run 1 collapsed with token correlation going to 1.
    - Track validation NLL at r=1, r̄ and 2r̄. In Huginn's Bad Run 2 these were identical, meaning the model ignored the recurrence.

**Accounting and inference**

11. **FLOPs.**
    - Training cost is about (6·N_grad + 2·N_nograd)·D, plus attention, plus the adapter. Effective parameter counts include every core application (Parcae App. D; 2511.07384).
    - Attention (PaLM: 12·L_eff·d·T per token [mem, 2204.02311]) relative to 6N is about T/(6d) (derived). At d=512 and T=2048 that is 0.67, or about half if you count only the causal half. It grows with r, so it must be included.
    - Report stored parameters (with and without embeddings and adapter), tokens, training FLOPs, inference FLOPs, tokens/s and peak memory separately. The November 2026 survey: "Unreported quantities should not be assumed to be matched" [2611.35712].

12. **Inference.**
    - Sweep r ∈ {1,2,3,4,6,8,12,16,24}. Expect a plateau near r̄: Parcae fits L(T)=L∞+Z·e^{−zT} and says "gains plateau near μ_rec", where μ_rec is its training-mean recurrence (r̄ in our notation).
    - Exit when KL(p_i‖p_{i−1}) < τ. Huginn's paper uses 5e-4; its HF code defaults to 1e-3. Also test entropy change, top-1 stability and logit margin.
    - Pick τ on validation data, compare against fixed depth at equal mean depth, and measure wall-clock with real stopping.

13. **KV cache for sampling.**
    - Per-iteration caches are cheap at this scale: about 0.2 GB per sequence at d=768, 4 core layers, r=8, T=2048, bf16 (derived).
    - With per-token exits, attend to the deepest KV available for earlier tokens (Huginn; works zero-shot).
    - Do not reuse first-iteration KV unless you trained that way. Ouro with a first-step-only cache dropped GSM8K from 78.9 to 18.7.

14. **torch.compile.**
    - Compile the core block, not the r-loop (regional compilation: pytorch.org/tutorials/recipes/regional_compilation.html; or `torch.compiler.nested_compile_region`).
    - Dynamo treats Python ints as constants "guarded on their exact value". After `cache_size_limit` recompiles (default 8) it "skipped (run eagerly)" (docs.pytorch.org recompilation page).
    - Huginn's HF code wraps the loop and the sampler in `@torch._dynamo.disable(recursive=False)`.
    - If you compile the whole model, bucket r into at most 8 values.

## (B) Evidence table

| Paper | Year/venue | arXiv | Key numbers |
|---|---|---|---|
| Huginn (Geiping et al.) | 2025 | 2502.05171 | 3.5B, (2,4,2), r̄=32, 800B tokens. ARC-E 34.9→69.9 and GSM8K-CoT 0→34.8 going from r=1 to r=32 |
| Ouro/LoopLM (ByteDance Seed) | 2025, v6 Oct 2026 | 2510.25741 | 1.4B/2.6B, T=4, 7.7T tokens. 1.4B≈Qwen3-4B (MATH500 82.4 vs 59.6) |
| Mixture-of-Recursions (Bae et al.) | NeurIPS 2025 | 2507.10524 | At 16.5e18 FLOPs: MoR-2 (167M) NLL 2.7511 vs vanilla (315M) 2.7824. Trails vanilla at 135M |
| Relaxed Recursive Transformers | ICLR 2025 | 2410.20672 | Recursive Gemma 1B 51.7% vs 38.2% for a same-size reduced model. Early-exit coefficient table (Q3) |
| LoopFormer | ICLR 2026 | 2602.11451 | 3⊗8: 44.81 acc / 10.28 ppl vs plain looped 42.88/10.91 and non-looped 24-layer 45.27/9.49 |
| LoopFold (Song et al.) | Oct 2026 | 2610.35556 | Depth 9 in 5 sequential stages; "reduce decoding latency by 46%" |
| Parallel Loop Transformer | 2025 | 2510.24824 | Cross-loop parallelism plus gated SWA over a shared first-loop KV cache. Abstract gives no numbers |
| Encode–Think–Decode | ICLR 2026 | 2510.07358 | OLMo-2-1B: +28.4% relative on GSM8K, +36% on MATH |
| Retrofitted recurrence (McLeish et al.) | 2025 | 2511.07384 | TinyLlama (4,8,4): GSM8K 26.5→51.2 from r=1 to r=32 |
| Saunshi et al. | 2025 (ICLR [mem]) | 2502.17416 | 12⊗2 vs 24 layers: ppl 7.90 vs 7.40; math 34.3 vs 29.3; closed-book QA 9.3 vs 11.2 |
| Iso-Depth Scaling Laws (Schwethelm et al.) | 2026 | 2604.21106 | φ=0.459 [0.41, 0.53]; 61/41/31% parameters; 0.03–0.12 nats behind |
| Parcae | 2026 | 2604.12946 | Against a Huginn-style baseline at 100M: ppl 14.23→13.59 |
| Loop-Count Schedules (Kolokolov) | Nov 2026 | 2611.29704 | RTX 5080, 46–110M, 2B tokens; plain model wins at iso-compute by about 0.10 nats |
| Truncate or Not? | Oct 2026 | 2610.26030 | Best looped setting (2 fully trained loops) beats the compute-optimal plain model with 27% fewer parameters and 8% more compute |
| Towards Looped Models Done Right I | Oct 2026 | 2610.23036 | Huginn-style beats Ouro-style on all 10 benchmarks (730M, 336B tokens) |
| How to Loop Your Transformer | Oct 2026 | 2610.40325 | Up to 1B parameters, 155B tokens, 32 loops; loop-specific LoRA helps |
| DeepLoop | Jul 2026 | 2607.13491 | α=(2N)^½, β=(8N)^−½ |
| Hyperloop | 2026 | 2604.21254 | About 50% fewer parameters than depth-matched baselines |
| Chen et al. (growth and recursion) | Sep 2026 | 2609.19107 | With repeated data, looping regularises |
| Looped Transformers survey (Le et al.) | Nov 2026 | 2611.35712 | 39 pages; guidelines in Q3 |
| Adaptive-depth diagnostics (Popescu et al.) | 2026 | 2607.20519 | Post-hoc readouts vs Ouro's gate; 1.2–1.6× latency gain |
| LSTUT (de Berardinis et al.) | CSMC/MuMe 2020 | zenodo.org/records/4285350 | Universal-Transformer recurrence (4 steps) on MAESTRO |
| Looped flow-matching TTS | Sep 2026 | 2609.29768 | 47.1% fewer parameters |

## (C) Answers

**Q1. Huginn [2502.05171; HF tomg-group-umd/huginn-0125 code]**
- **Sizes:** (2,4,2) layers, h=5280, 55 heads of 96, MLP 17920, vocabulary 65,536, context 4096. About 1.5B in prelude and coda, 1.5B in the core and 0.5B in tied embeddings. At r=32 the effective depth is 132 layers.
- **Injection:** concatenate the state and e, then apply an adapter A: ℝ^{2h}→ℝ^h.
- **Normalisation:** sandwich norm, as in A3.
- **Initial state:** at scale, s₀ is truncated normal with σ²=2/5. In code this is std √(2/(5d)) times the embedding scale √d, cut at ±3σ.
- **Depth sampling:** τ~N(log r̄−½σ², σ), r~Poisson(e^τ)+1, σ=½, giving a mean of r̄+1=33. The motivation is that most draws fall below r̄ but a heavy tail exposes the model to long unrolls. One depth per micro-batch, synchronised across workers.
- **Truncated backprop (k=8):** memory and backward cost stay constant regardless of r. "At small scale, this works as well as sampling k uniformly." The prelude still gets gradients every step through the injection.
- **Optimisation:** Adam with decoupled weight regularisation, β=(0.9, 0.95), update clipping, ε removed, gradient clip 1. Linear warmup over 4096 steps, then a constant LR with no cooldown. About 16M tokens per step for about 47k steps; peak LR 4e-5. torch.compile with max-autotune and no CUDA graphs; checkpointing at every recurrent step.
- **Failures and fixes:** Bad Run 1 (parameter-free norms, additive adapter, LR 4e-4) collapsed, with token correlation going to 1. Bad Run 2 (pre-norm, learned adapter) had the same perplexity at r=1 and r=32, meaning it ignored the state. The fix was sandwich norm plus LR 4e-5. Noise injection did not help. Step-dependent cores "interact badly with path independence … cannot extrapolate".
- **KV cache:** iteration i reads and writes slot i mod k. A budget of 4 showed no loss on MT-Bench. With early exit, tokens attend to the deepest available KV. Both work zero-shot.
- **Exit:** stop when the KL between successive outputs falls below 5e-4. MT-Bench 5.56 vs 5.66–5.69; the paper says these differences are not statistically significant.
- **Per-token patterns:**
  - High-school math exits earliest; moral scenarios take about 3.5 more steps.
  - Warm-starting from the previous token's state saves about 1–2 steps.
  - Identical tokens converge at context-dependent rates, and some fall into orbits or "sliders".
  - HellaSwag saturates at about 8 iterations; harder tasks keep improving.

**Q2. Ouro / LoopLM [2510.25741; HF ByteDance/Ouro-1.4B card and `modeling_ouro.py`]**
- **Recurrence:** the whole 24-layer stack is looped, with no prelude or coda; d=2048; T=4. Stage 1a used 8 steps, which caused "loss spikes and gradient oscillations", so they cut to 4. The 2.6B model is upcycled to 48 layers.
- **Training:** LR 3e-4, AdamW with weight decay 0.1, gradient clip 1.0.
- **Gate:** λ_t=σ(Linear(h_t)), and p(exit at t)=λ_t∏_{j<t}(1−λ_j).
  - Stage I: expected loss minus β·entropy, with β going from 0.1 to 0.05. This is an ELBO with a uniform prior. A uniform prior beat a geometric one at 776M.
  - Stage II: freeze the LM and train the gate with BCE toward σ(50·(I−0.005)), where I is the detached improvement in per-token loss.
  - Inference: exit at the first step where the cumulative exit probability reaches q.
- **Parameter-efficiency claims:** 1.4B≈Qwen3-4B and 2.6B≈Qwen3-8B; the abstract says "up to 12B". Each token runs through 4× the layers, so this is parameter efficiency, not FLOP efficiency (derived).
- **Knowledge vs manipulation:** capacity is about 2 bits per parameter whether looped or not. Knowledge manipulation improves: on the Mano task the 2⊗6 model scores 98.1/96.3/78.0 against 93.6/94.4/34.8 for the 12×1 model.
- **What "early exit" actually saves in the released code:** nothing.
  - `OuroModel.forward` runs every step for every token, `for current_ut in range(total_ut_steps)`, with no break.
  - The threshold only chooses which step's hidden state goes to `lm_head`.
  - The cache allocates total_ut_steps × num_layers slots.
  - The model card says vLLM "will always execute the full number of total_ut_steps". Survey 2611.35712 makes the same point.
- **KV cache at decode time:** keeping only the last step's cache gives GSM8K 78.85 vs 78.92 and MATH500 80.40 vs 82.40, with 4× less memory. Prefill needs all step caches.

**Q3. Other architectures and the November 2026 survey**
- **Mixture-of-Recursions [2507.10524]:**
  - Expert-choice routers beat token-choice.
  - KV options: recursion-wise caching uses about (Nr+1)/(2Nr) of the memory; recursive sharing uses about 1/Nr.
  - Up to 2.06× throughput.
  - Deeper recursion goes to less predictable tokens (for example, second sub-word pieces need fewer steps).
- **Relaxed Recursive Transformers [2410.20672]:**
  - Per-loop LoRA initialised from a truncated SVD of residuals. Rank-512 relaxed Gemma reaches 58.4 vs 58.6 for full Gemma.
  - The early-exit ablation is App. Table 13: recursive Gemma 1B with 2 loops, 15B tokens of post-training, no distillation, static exit.

    | First-exit loss weight | First-exit avg few-shot | Final-exit avg few-shot |
    |---|---|---|
    | 0.01 | 42.1 | 52.4 |
    | 0.05 | 46.0 | 52.6 |
    | 0.1 | 47.1 | 52.5 |
    | 0.3 | 48.5 | 52.2 |
    | weighted CE (i/Σi) | 49.8 | 50.5 |

    The final exit scored 51.7 before early-exit training.
  - **Correction to the premise:** weight 0.30 did not hurt the final exit in absolute terms. It is 0.4 points below the 0.05 run and 0.5 points above the pre-training value, from a single run. The survey cautions that such differences are "small relative to potential run-to-run variation".
- **LoopFormer [2602.11451]:**
  - Each loop is conditioned on time t and step size Δt through a zero-initialised AdaLN-style modulator.
  - Loss is L_long + 0.1·L_short + 0.1·consistency.
  - It costs about 1.5× the training FLOPs and supports any M≤L loops.
- **LoopFold [2610.35556]:** the 46% claim is in the abstract.
  - The D=9 schedule 1+5+5+5+5 is 5 sequential stages instead of 9 (21 backbone evaluations).
  - The HTML I read lacks the 9-loop latency value. Its Table 3 pairs LoopFold at 121.68 ms/token with a 5-loop vanilla model at 122.88.
  - 1−5/9 ≈ 44% (derived), so the claim is plausible but the exact figure is UNVERIFIED. The authors also claim +2.20 Avg-8.
  - Costs: more FLOPs and more KV memory (7× a full-backbone cache for the 1+2+2+2 schedule without sharing).
- **Parallel Loop Transformer [2510.24824]:** 2610.40325 finds that the original formulation "did not consistently keep" looping's gains, and proposes a fix (normalise the current-token embedding separately).
- **Encode–Think–Decode [2510.07358]:** loops reasoning-relevant layers, trained during mid-training.
- **Retrofitted recurrence [2511.07384]:** ramps the mean recurrence up over training (linear or 1−√ schedules are more FLOP-efficient) and truncates backprop at k=8.
- **Other notable 2026 work:** Parcae, Iso-Depth (Schwethelm et al.), Hyperloop (hyper-connections after each loop raise φ to 0.65), DeepLoop, Truncate-or-Not, Done-Right-I, How-to-Loop, Loop-Count Schedules, T-LoopFormer [2609.15160].
- **The November 2026 survey:** "Looped Transformers: Architecture, Training, and Inference", Minh Le, Truong Giang Doan, Bao-Ngoc Dao, … Dimitris N. Metaxas, Jieyang Chen, Yingyan Celine Lin, Linh Ngo Van (14 authors). arXiv 2611.35712; v1 26 Nov 2026, v2 30 Nov 2026; 39 pages.
  - **Depth reporting:** distinguish unique core depth L, effective recurrent depth R·L, and nominal depth D=L_in+R·L+L_out. Characterise each core separately.
  - **Parameter accounting:** state whether embeddings, boundary modules and iteration-specific parameters are included.
  - **Boundary modules:** the survey calls prelude and coda "optional" and describes Huginn as keeping input and output layers outside the loop. It does not prescribe them.
  - **Input re-injection:** described for Huginn. The survey gives no additive-vs-concatenation guidance.
  - **Strict vs relaxed sharing:** "Compare strict and relaxed sharing under the same adaptation budget". Relaxed sharing needs a rule for which parameters to use at unseen iterations.
  - **Normalisation:** cites DeepLoop's α and β.
  - **Intermediate losses:** "Appropriate loss weighting can improve early predictions without compromising final prediction quality". The right weighting depends on how often each exit is used.
  - **Stopping rules:** report threshold, evaluation frequency, maximum depth and overhead. Select thresholds on validation data and evaluate on held-out data. "Neither confidence nor stability guarantees prediction correctness."
  - **Deployment example:** Huginn at 16 iterations meets a 64% HellaSwag target. Going to 32 adds 0.54 points at about half the throughput.

**Q4. Scaling and when looping wins**
- **Source of 61/41/31%:** Schwethelm, Rückert and Kaissis [2604.21106 v3].
  - Setup: effective depth fixed at 20 layers (prelude 2, recurrent 16/r layers looped r times, coda 2), same width, equal per-token FLOPs up to an injection overhead of r/120.
  - Their text says the r=2/4/8 models have "∼61%, ∼41%, ∼31%" of the parameters of a same-width non-looped model. These are stored parameter counts, not capacity.
  - Fitted law: L = E + A(N_once + r^φ·N_rec)^−α + B·D^−β, with φ=0.459. Each extra recurrence is worth about half a unique block.
  - Effective-parameter ratios come out at 0.75/0.58/0.47× (derived; not stated in the paper text).
  - At the compute-optimal frontier the looped models are 0.03–0.06, 0.05–0.08 and 0.09–0.12 nats behind for r=2, 4, 8. "A 410M r=4 model performs on par with a 580M non-looped model" but costs as much to train as a 1B one.
- **At equal parameters, looping wins:**
  - Kolokolov: about 24–35% of the gain from doubling real depth.
  - Saunshi: better reasoning primitives (51.2 vs 47.5).
- **At equal FLOPs with fewer parameters, looping loses on perplexity and memorisation:**
  - Schwethelm: 0.03–0.12 nats.
  - Kolokolov: about 0.10 nats.
  - Saunshi: 7.90 vs 7.40 perplexity; closed-book QA 9.3 vs 11.2.
  - MoR trails vanilla at 135M; Ouro's gap grows with the number of steps.
- **At equal FLOPs, looping can win on reasoning:** Saunshi math 34.3 vs 29.3; Ouro's Mano results.
- **At equal parameters and equal FLOPs (the looped model sees fewer tokens):**
  - Parcae reports +1.2–2.0 points on the Core benchmark.
  - 2610.26030: 2 fully trained loops beat the compute-optimal plain model with 27% fewer parameters.
- **Low-data and regularisation evidence:**
  - 2609.19107 (abstract only): with multi-epoch data, looping regularises, and adding loops becomes compute-optimal as scale grows.
  - Ouro: looped models reach 100% generalisation on multi-hop QA from fewer unique facts.
  - Saunshi's looping-inspired cosine regulariser (λ=10) raises math from 29.3 to 36.4 at equal perplexity.

**Q5. Music and other domains**
- **Music:** I found no modern looped LM (prelude/core/coda, random depth, test-time depth scaling) applied to symbolic or audio music generation. That covers web searches of arXiv and two community lists, one of which has 333 papers and no music entries. So the premise "no published looped-transformer music generation work" holds, with two qualifications:
  - **LSTUT (2020, CSMC/MuMe):** "all universal transformer layers perform 4 depth-recurrence steps" with weight sharing, trained on MAESTRO. Evaluated on likelihood only: "the UT achieving comparable results to the vanilla transformer with only half of the parameters", p=0.61 (not significant). The authors say generation still needs work.
  - **DangerLabs/music-large-800k-looped (Hugging Face):** an untrained conversion of the Anticipatory Music Transformer into a 9/18/9 looped layout. Its card says "No continued training has been run yet." Plain looping grew hidden-state norms 3.82× over 8 passes; gating kept them bounded.
- **Speech:**
  - Looped flow-matching TTS [2609.29768]: the SEQUENCE layout uses 47.1% fewer parameters with competitive WER and speaker similarity. Placing shared blocks in the middle was the most robust choice.
  - LARM [2606.04678]: LibriSpeech WER improves with more inference loops.
- **Time series:** Test-Time Forecasting [2610.19552].
- **ALBERT-style sharing for generation:**
  - Takase & Kiyono [2104.06022]: sequence and cycle assignments for machine translation, ASR and LM.
  - MoEUT [2405.16039, NeurIPS 2024]: slightly beats parameter-matched dense models.
  - MobileLLM-LS: +0.7 points at the same parameter count, 16.0 vs 15.6 ms latency (figures via the survey; arXiv 2402.14905 [mem]).

**Q6. Post-hoc adaptive compute**
- **Training-free criteria:**
  - KL between successive iterates.
  - Huginn's code also implements entropy-difference (1e-3), relative latent change (0.03), cosine (1e-3), min-p KL (1e-5) and argmax stability for 5 steps.
  - Confidence readouts. Popescu et al. [2607.20519] found the best post-hoc readout beat Ouro's trained gate on accuracy in 8 of 16 model–benchmark pairs and used fewer loops in 9 of 16. Thresholds were chosen on validation data. Hidden-state displacement is "not a safe default".
  - CALM-style calibrated confidence [2207.07061].
- **Learned halting:** ACT [1603.08983] is sensitive to its time penalty. PonderNet [2107.05407] uses a geometric prior. Ouro's Stage II can be applied post hoc: freeze the LM and fit a linear gate on detached per-token loss improvements.
- **How per-token analyses are done:**
  - Huginn: qualitative.
  - MoR: depth tracks predictability.
  - Think-at-Hard [2511.08577]: most tokens are already correct after the first pass; an oracle that skips iterations gains up to 7.3%.
  - Kolokolov: per-token movement is heavy-tailed, with no token-type controls.
- **Gap:** none of these controls for token frequency or predictive entropy.

**Q7. PyTorch practicalities.** Beyond A14:
- Truncation is just running the first n−k iterations under `torch.no_grad()`.
- For per-sequence depth, run the batch to its maximum r and mask state updates. This keeps shapes static.
- Use non-reentrant checkpointing per iteration. Only s_i needs to be stored, about 25 MB at B=8, T=2048, d=768 in bf16 (derived).
- Verify gradients against an eager fp32 run on a toy model. Huginn's appendix notes gradients were only correct in compiled mode because of mixed precision interacting with truncation.
- `mark_dynamic` does not remove the per-r recompiles, because `range(r)` needs a concrete value. This is my reasoning, not stated in the docs.
- No paper reports a learning-rate multiplier specific to shared weights. Stability comes from lower LR, Muon, Parcae's injection, or DeepLoop's scaling.

## (D) Open risks and unknowns for music

1. **You will probably lose on NLL at iso-FLOP.** Every small-scale study above has looped models behind by 0.03–0.12 nats. The interesting result has to come from iso-parameter comparisons, musical or structural metrics, or the data-constrained regime.
2. **Epochs.** 1–3B training tokens from a jazz corpus likely means many passes. Repetition favours looping as a regulariser (2609.19107), and Muennighoff et al. [2305.16264, mem] show diminishing returns beyond about 4 epochs. Compare best-validation checkpoints and tune dropout and weight decay per arm.
3. **Attention-dominated FLOPs** at small d and long context. Matching on 6N alone biases the iso-FLOP comparison by up to about two thirds.
4. **Instability at around 100M.** Parcae's Huginn-style baseline diverged at LR ≥4e-4.
5. **Confounds in "thinking longer".**
   - KL-convergence speed scales with entropy, and improvised timing, velocity and pitch tokens are high-entropy by nature. Chord changes are also rarer events.
   - Control for entropy and surprisal at the maximum r, the plain baseline's per-token loss, log frequency, token type, beat and bar position, and sequence position.
   - Attribute computation to the token that predicts the event, not the event token itself.
   - Teacher-forced post-hoc exits are not the same as real adaptive decoding, because earlier tokens' deep KV would be missing. Validate on a subset with true adaptive decoding.
6. **Extrapolation.** Gains plateau near the training depth (Parcae, Ouro). Whether r>r̄ improves generated music, and how temperature interacts with depth, is unknown.
7. **Thresholds don't transfer.** Exit thresholds from text models depend on vocabulary size and entropy scale; calibrate per dataset.
8. **Throughput.** Kolokolov's RTX 5080 reached about 87k tok/s on 6-layer-equivalent d=768 models at context 1024. For 20 layer applications at context 2048, expect roughly 20–30k tok/s, so about 10–14 hours per 1B tokens. This is my extrapolation, and the laptop GPU's thermal throttling will add noise to timings.

Scratch extracts, including RRT Table 13, are in /tmp/claude-1002/-home-lfrachelle/21110223-f54f-40f3-b71a-e78b84d16a47/scratchpad/research_loop/rrt_pdf/rrt.txt and /tmp/claude-1002/-home-lfrachelle/21110223-f54f-40f3-b71a-e78b84d16a47/scratchpad/research_loop/lstut_pdf/lstut.txt.
