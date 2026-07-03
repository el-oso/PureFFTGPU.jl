# Arc-1 PoC results (Phase A Task 3) — VERDICT: hatch CLOSED, Phase B is KA-only

Measured 2026-07-02 on the dev eGPU (RTX 3050 6 GB, see `HARDWARE.md`), **locked clocks**: graphics
locked 1155 MHz, verified constant through the whole run (sampler: every reading 1155 MHz, power
13–27 W, far under the 70 W cap). Stack: CUDA.jl/CUDACore 6.2.0 (runtime 13.3 artifacts, driver
580.159.03), KernelAbstractions 0.9.42, cuFFT 12.3.0, Julia 1.12.6.

Config: n = 1024 (= 4⁵), ComplexF32, batched in-place C2C, nbatch = 4096, one workgroup (256 threads)
per transform, 5 radix-4 Stockham stages, split-plane shared-memory ping-pong, precomputed twiddles.
Twins share `r4_stage!` arithmetic and are **bit-identical**; golden vs CPU PureFFT ≤ 2.7e-7
(cuFFT itself: 3.2e-7 on the same metric). 400 reps, medians + central-68% spread.

| kernel | median | spread (rel-σ) |
|---|---|---|
| KA | 468 992 ns | ±512 ns (0.1%) |
| native | 463 872 ns | ±512 ns (0.1%) |
| cuFFT | 447 488 ns | ±1536 ns (0.3%) |

- **KA/native (time) = 1.011** — decision rule was ≤ 1.07 → **escape hatch stays closed**; the arc-1
  kernel set is built KA-only (spec §2). The <7%-overhead literature number reproduced on our
  hardware as ~1%.
- **cuFFT/KA = 0.954** — the first untuned kernel is already within ~5% of cuFFT and far above the
  arc-1 ships-at gate (cuFFT/ours ≥ 0.8) *at this size/shape on this card*.

## Caveats (honest scope of the verdict)

- This config is **bandwidth-dominated**: ≥64 MB of global traffic per apply / 469 µs ≈ 137 GB/s
  derived throughput vs ~168 GB/s card peak (~82%). All three implementations bunch together partly
  because the memory system, not kernel arithmetic, is the limiter. The KA-vs-native verdict is
  therefore strongest exactly where arc-1 lives (batched pow2 = bandwidth-bound); a compute-bound
  re-check (e.g. multi-pass in-shared iterations) is cheap insurance IF Phase B ever hits an
  unexplained KA-attributed gap — don't do it preemptively.
- Early Stockham stages have known shared-memory bank conflicts (small-Ns strided writes; no
  TurboFFT swizzle yet) — both twins share the naïvety, so the *comparison* is fair even though the
  absolute number has headroom.
- eGPU numbers are directional; gate numbers come from the remote card (spec §4). Memory clock is not
  locked (`-lgc` only) — it upclocked to 6801 MHz under load consistently; spreads of 0.1% say the
  run was deterministic in practice.

## Phase-B implication

Proceed per plan Task 4: write the Phase-B plan (KA-only kernel set n ≤ 4096 incl. radix-2/8 mixed
stages, swizzled stores, `KAPlan{T}` family + AbstractFFTs wiring, four-step large-n, bench pipeline,
remote-card parity push). The n=1024 Stockham structure in `stockham_ka.jl` is the proven template.

## Phase-B spot (B1, generalized kernel set — eGPU, locked 1155 MHz, directional)

All (n, T) golden-green on BOTH backends (KA CPU backend included — CI story works; it also caught
the KA CPU rule that locals don't survive @synchronize: regions recompute index scalars, butterfly
registers cross their barrier in @private). Two-barrier in-place 2-plane form costs ~0.2% vs the
PoC's 4-plane ping-pong at n=1024 (470.0 vs 469.0 µs).

| point | cuFFT/KA |
|---|---|
| F32 256×16384 | 0.991 |
| F32 1024×4096 | 0.952 |
| F32 4096×1024 | 0.804 (was 0.567 at 1024 thr; → 0.755 at 512 thr × 2 bf; → 0.804 at 256 thr × 4 bf — single-resident-block barrier stall was the gap) |
| F64 256/1024/2048 | 0.830 / 0.864 / 0.851 (reported, not gated) |

Known headroom for B6 if the remote card lands under 0.8 anywhere: early-stage shared bank-conflict
swizzle (TurboFFT), not yet applied.

## B3 large-n (2-pass strided-FFT redesign — eGPU, locked 1155 MHz, directional)

Transpose-based four-step (reference, kept): 6 sweeps → capped 0.31–0.37× F32. Redesign (user-
approved): ONE strided row-FFT kernel (W-row padded shared tiles, fused twiddle, mode :T/:TW/:R
stores) used twice — 2 sweeps, no transposes, no copy. Golden ≤3.4e-7 / 8e-16 on BOTH backends,
n = 4096…2^22, forward+inverse.

W-sweep (per-L tile width, locked clock; baked into _SFFT_BEST_W): F32 64→32, 128→16, 256→8,
512→8, 1024→4, 2048→2; F64 64→32 … 2048→1. Strided-pass bandwidth: ~102 GB/s at L ≤ 256 falling
to 75 GB/s at L = 2048 (W shrinks under the 48 KB shared cap → narrower coalescing).

End-to-end vs cuFFT (best-W): **F64 0.96–1.17× — at/above parity everywhere.** F32: 2^13 0.50,
2^16 0.79, 2^20 0.66, 2^22 0.56 — below the 0.8 gate on the DEV card. Identified levers for the
B6 gate-card push: (1) 2^13–2^14 single-kernel with per-plane shared exchange (one 32 KB plane →
halves traffic; cuFFT does 8192 in one pass at ~145 GB/s); (2) L ≥ 1024 strided-pass bandwidth
(bank/store audit; possibly 3-pass with all L ≤ 256 for 2^20+); (3) legitimate escape-hatch case:
CUDA opt-in shared (99 KB) doubles W at large L — KernelAbstractions cannot express opt-in.

## Ada campaign (galen RTX 4070, locked 1920 MHz) — hypothesis log

Context: batched mid-size working sets are L2-resident on Ada (36 MB L2); cuFFT streams ~874 GB/s
(above DRAM peak), our kernels 440–650. Barriers ruled out (4-plane/half-barriers: +1.7%).
- H1 16-byte paired global I/O: REJECTED — regressed every size (256: 0.752→0.667, 1024:
  0.652→0.610, 4096: 0.568→0.521). Reverted.
- H2 raw ILP (128 thr × 2 bf at 1024): REJECTED — 0.652→0.594. Reverted.
- H3 fused radix-16 (2 stages/exchange, −33% shared traffic, golden-green both backends):
  REJECTED — 256: 0.752→0.627, 1024: 0.652→0.600 (only 4096 +0.02). Cause identified: the fused
  shape (n/16 threads/transform, 4-transform packing) halves occupancy under the shared-capacity
  ceiling. CRUCIAL elimination: baseline small-n already runs 100% occupancy at only ~65-75% of
  cuFFT → traffic/barriers/ILP/occupancy ALL ruled out for n ≤ 2048. Remaining structural delta
  vs cuFFT-class kernels: warp-shuffle exchanges (zero shared) — NOT expressible in KA (no
  subgroup shuffle API) → escape-hatch candidate, needs skeleton-probe evidence + user sign-off.
- ATTRIBUTION PROBE (attrib_probe.jl, native skeletons, 32 MB L2-resident, locked 1920): copy
  886 GB/s (= the ceiling; cuFFT 874 IS pure streaming) · +conflict-free shared/barriers 830
  (structure costs 6%) · +math 720 (= 0.82× — a conflict-free KA kernel would GATE-PASS) ·
  shuffle+math 874 (parity; shfl not expressible in KA). ⇒ The real kernel's 570 GB/s deficit is
  EARLY-STAGE SHARED BANK CONFLICTS (Ns < 32 strided scatters), intrinsic to KA's toolbox — the
  permutation must cross lanes, and only warp shuffles do that without shared memory.
  HATCH RECOMMENDATION (needs user sign-off): native hybrid — shuffle the Ns<32 stages, keep KA
  shared exchanges for Ns≥32 (those are warp-contiguous, conflict-free). Evidence above.
- H5 shuffle-FFT prototype (shuffle_fft.jl, HATCH work): n=1024 as 32×32 — CORRECT (golden 1.9e-7;
  lane-FFT and composition CPU-model-verified; the one real bug was a factor-2 twiddle denominator)
  but SLOW on Ada: 0.428 (390 GB/s), 40 regs, 0 spills. Cause (arithmetic, not guessed): the 32×32
  form needs 10 radix-2 shuffle stages/element ≈ 0.11 ms of the 0.172 ms — shuffle-issue-bound.
  NEXT (morning, fresh context): 3-level 4×32×8 — FFT-4 in registers (free), ONE 5-stage lane FFT,
  FFT-8 via one shared transpose ⇒ 5 shuffles/element + ≤2 shared RTs; skeleton ceiling 874 stands.
  NOTE: galen was UNLOCKED for the 0.428 measurement (user borrowed the card; both sides boosting,
  directional only). Re-lock before gate numbers: sudo nvidia-smi -pm 1 && sudo nvidia-smi -lgc 1920,1920
- SHFL-IN-KA PROVEN (2026-07-03 ~04:15): CUDA.shfl_xor_sync works directly INSIDE a KA @kernel on
  CUDABackend (lane-swap verified on device) — the hatch can live as ~10 lines inside the existing
  KA kernel behind a Val backend marker; no parallel native kernel family needed. Endgame = KA
  upstream PR (user knows the maintainer; see memory ka-subgroup-upstream).
- NEXT KERNEL (model VERIFIED 1.70e-15, CPU): n=1024 = 8(p,regs) × 4(w,warps) × 32(l,lanes),
  pos = l + 32w + 128p, 128 threads × 8 values:
    FFT8 over p (registers) → ω32^{w·ka} → FFT4 over w (ONE shared re-slot: thread (l,w2) takes
    ka-pair {2w2, 2w2+1}, slots = [w 0..3 × 2 ka]; DFT-4 in regs, kw natural) →
    ω1024^{l·(ka+8kw)} → FFT32 over l (5 DIF shuffle stages, kl = brev) → y[ka + 8kw + 32kl]
    (final ordering RT, coalesced, T3-style).
  Cost: 5 shuffle-stages/element (was 10) + 2 shared RTs (was 3). Skeleton ceiling 874 GB/s.

## 2026-07-03 (day): the shuffle-family build — 256..4096 TRANSFORMED, 8192 shape disproven

All numbers: galen RTX 4070 LOCKED 1920 MHz, batched 32 MB working sets (the L2-resident gate
regime), median of 150-300 in-place reps vs cuFFT plan_fft!. Files: model_8x4x32.jl (the CPU
contracts — every kernel modeled and verified ≤3e-15 BOTH directions before transcription),
shuffle_family.jl (the kernels). Every kernel passed golden (≤3.3e-7 fwd + inverse-roundtrip)
on BOTH cards on the FIRST transcription — the model-first method is now 6-for-6.

| n    | KA baseline | shuffle family | GB/s | design |
|------|------------|----------------|------|--------|
| 256  | 0.724      | 0.959-0.986    | 851-873 | W=1: warp-private XOR-swizzled shared, NO block barriers |
| 512  | 0.664      | 0.915-0.927    | 799  | W=2: ka-quad, DFT2, exchange-2 row stride 34 |
| 1024 | 0.660      | 0.915          | 799  | W=4: the 8×4×32 NEXT-KERNEL design (first landed 0.842) |
| 2048 | 0.544      | 0.852          | 745  | W=8: single ka=w2, DFT8 across 8 warps |
| 4096 | 0.547      | 0.773-0.809    | 676-697 | EPT16 16×8×32: FFT16 in regs, 2 exchanges, 32KB XOR-swizzled |
| 8192 | 0.507      | 0.481 ✗        | 415  | EPT16 16×16×32, 64KB dynamic shared — DISPROVEN (below) |

What was learned (measured, in order):
- The 8×4×32 chain landed 0.842 first try (735 GB/s) — above the conflict-free-shared+math
  skeleton (720), confirming the attribution probe's prediction.
- ONE ComplexF32 shared plane beats two Float32 planes by ~5% EVERYWHERE (8-byte shared ops,
  half the instruction count): 2048 went 0.79→0.85, the whole family gained. Standing rule.
- Host launch overhead is real at these speeds: the wrapper's dynamic `s.fwd ? Val(true) :
  Val(false)` dispatch cost ~2% at n=4096; ShuffleFFTW is now parametric in FWD (type-stable).
- 4096 v1 (8×4×4×32, 3 exchanges, 512T, 100%-occupancy-by-design): 0.614. maxregs=42 didn't
  move blocks (shared-carveout-capped) and wouldn't have mattered — the chain is issue-bound.
- cuFFT's own shape (CUDA.@profile): vector_fft single kernel, EPT<16> at 4096/16384, EPT<32>
  at 8192 — deep in-thread ILP at LOW occupancy, not high occupancy. Copying that (4096 =
  16×8×32 EPT16, 2 exchanges): 0.773-0.809 — sits ON the 0.8 line (1024-ns timer quantum flips
  the ratio; needs the formal gate bench to adjudicate).
- 8192 EPT16 with 64 KB opt-in dynamic shared = 1 block/SM: 0.481 — WORSE than the existing
  register kernel (0.507). With a single resident block, every 16-warp sync_threads drains the
  SM. Disproven shape; do not retry 1-block/SM barrier-heavy kernels.
- cuFFT regime probe: 874 GB/s (= streaming ceiling) holds through n=8192; 16384 drops to 601,
  32768 to 222. So 8192 still needs a single-kernel answer (candidates: EPT32 = 32p×8w×32l with
  ~128 regs, or split-exchange 32KB variant that fits 2 blocks/SM to hide barriers); 16384's
  target is soft (0.8×601 = 481 effective).
- Julia 1.12.6 host-JIT segfault (LLVM LazyCallGraph) when `@cuda launch=false` for the 8192
  kernel expands inside a constructor — hoist into a @noinline helper (_compile8192).

NEXT: (1) 8192 single-kernel v2 (EPT32 or split-exchange); (2) wire the WINNING sizes
(256..4096) into the ext for CUDA arrays — native kernels per the spec's escape-hatch clause,
KA stockham stays the portable fallback — then the formal gate bench (run_gpu.jl) re-run;
(3) large-n two-pass: swap its contiguous pass to shuffle kernels (2^18-2^22 currently
0.70-0.76 need +5-15%); (4) 16384 via two-pass vs single-kernel decision after (1);
(5) singles (multi-block decomposition) unchanged.

### Reference anchor (user pointer, 2026-07-03): TurboFFT + VkFFT source-level designs
TurboFFT (arxiv 2405.02520; beats cuFFT 40-200% at N=2^14 FP32) tier table: ONE kernel for
2^3..2^13 (thread-level radix 8/16/32 — EPT32 at the top, confirming the cuFFT-profile
conclusion), TWO kernels for 2^14..2^22, three for 2^23+. Twiddles: thread-level = constants,
warp-level = iterative complex mults, block-level FP32 = sincos function calls (NOT tables;
FP64 = global tables). Bank conflicts: swizzling over padding (+20% small-N) — we independently
converged on both (XOR swizzle, ComplexF32 8-byte plane). VkFFT: padding (skip a bank per
8/16 threads).
⇒ 8192 v2 = EPT32 single kernel (32p×8w×32l, 256T, 2 exchanges, 64KB opt-in — TurboFFT ships
this shape); 16384 = TWO passes with the shuffle family as stages (do NOT chase single-kernel);
consider sincos-computed twiddles if table gathers show up in profiles.

- NEXT KERNEL — 8192 v2 EPT32 (model VERIFIED 3.03e-15 both directions, model_8192v2):
  n = 8192 = 32(p, regs) × 8(w, warps) × 32(l, lanes); 256 threads × 32 values;
  pos = l + 32w + 256p; k = ka + 32kw + 256kl. Chain: FFT32 over p (regs; fft32 = 2×_fft16 +
  ω32^k combine, needs the device _fft32 codelet) → ω256^{w·ka} [w*32+ka table] → ex1 (rows
  32w+ka, 256 rows, xor = l ⊻ ka — row&31 = ka exactly on BOTH exchanges) → thread (l,w2)
  takes ka ∈ {4w2+d, d=0..3} × 8 w → DFT8 over w per d (4×_fft8; slot 8d+kw) →
  ω8192^{l·(ka+32kw)} [mid_twiddles(F32,32), same table as the failed EPT16] → FFT32 over l
  (4×_lanefft32x8) → ex2 (row j = ka+32kw, xor = kl ⊻ (4w2+d)) → final read row = t ITSELF:
  addr = t·32 + (p ⊻ l), store data[base + t + 256p]. Shared 64 KB dynamic opt-in (1 block/SM,
  8 warps, 3 syncs — the EPT32 ILP is what must hide them, per TurboFFT's top tier + cuFFT's
  own EPT<32> shape at 8192). Watch: registers (64 F32 live minimum; 1 block → up to 255
  available, spills = the risk; PTX .local must be 0) and the host-JIT segfault workaround
  (@noinline compile helper, see _compile8192).

## 2026-07-03 (evening): 8192 CLOSED at 0.835 — the v2→v4 chain (all galen LOCKED 1920)

The v2 EPT32 transcription landed golden first try (7-for-7) but at **0.42** — then a measured
chain of redesigns found three independent structural costs. Every step model-first or
surgery-measured; timings = median of 150 in-place reps, 32 MB batched.

| step | change | result |
|------|--------|--------|
| v2   | the recorded EPT32 contract (64 KB complex plane, lane-shuffle FFT32) | 0.42 → 0.62 after maxregs=128 (default 90 regs spills 32 B, −46%!) |
| surgery | nosync/nolane/nofft32/notw on v2: lane FFT32 = 320 shfl/thread = **31.7 µs** of 125; syncs 13.3; everything else ≤8 | — |
| v3   | r/i-split exchanges on 32 KB F32 plane → 2 blocks/SM (kept shuffles) | 0.52 ✗ occupancy did NOT pay for +4 syncs +128 shared instr while shfl-bound |
| profile | cuFFT vector_fft<8192, EPT<32>>: 256T × **80 regs × 33792 B plane** (padded F32, r/i split), local 0 — register FFTs, NO shuffles | — |
| v4a/b | model_8192v4 (3.0e-15): natural-order ex2 (col l⊻ka, no brev5) → thread reads its OWN row → register _fft32 → stores coalesce free (still 2 exchanges) | v4a (complex plane) 0.75; **v4b (r/i split) 0.784**, local 0 |
| v4c  | cuFFT-style padded rows instead of XOR swizzle | 0.775 — padding is perf-NEUTRAL, dropped |
| surgery | notw2 on v4b: the fused 64 KB mid table now costs **10.2 µs** (L1 thrash beside the 66 KB shared carveout at 2 blocks/SM; was only 2 µs at 1 block) | — |
| v4f  | mid twiddle FACTORED ω8192^{l·j} = ω8192^{l·ka}(8 KB) · ω256^{l·kw}(the 2 KB wt table re-read coalesced): 22 loads not 64, +28 cmuls | **0.844 isolated / 0.835 in-family** ✓ |

v4f promoted as shuffle8192!: 32 KB STATIC shared (no opt-in, no _compile8192 helper — deleted),
maxregs=128 at launch, mid table truncated to its 1024 read entries. Standing-rule updates:
- "ONE ComplexF32 plane" holds only while the plane doesn't halve blocks/SM: at the 64 KB scale
  the r/i-split F32 plane wins IF the kernel is not shuffle-bound (v3 vs v4b).
- ALWAYS set maxregs explicitly on big-EPT kernels: ptxas's occupancy-targeted default reg count
  spilled and cost 46% at 1 block/SM.
- Watch table-vs-carveout L1 capacity: factor twiddle tables so the hot set fits beside shared.
- Padding vs XOR swizzle: measured equivalent (0.775 vs 0.784, within noise) — keep swizzle.
- 8192 lessons imply 4096 (0.78, EPT16 + lane shuffles + 32 KB fused table + 32 KB shared) should
  be rebuilt the same way: 4096 = 32(p) × 4(w) × 32(l), 128T blocks, register FFT32s, r/i-split
  16 KB plane (4 blocks/SM), factored ω4096^{l·j} = ω4096^{l·ka} · ω128^{l·kw} — NEXT.

### 4096 rebuilt on the v4 design (same evening): 0.79 → 0.987

model_4096v3 (2.2e-15): 4096 = 32(p) × 4(w) × 32(l), 128-thread blocks, register FFT32 both ends,
DFT4 over w, r/i-split 16 KB F32 plane → **4 blocks/SM** (4-warp barriers), factored
ω4096^{l·j} = ω4096^{l·ka} · ω128^{l·kw}. Golden first try (8-for-8), 128 regs, local 0.
**0.987 vs cuFFT (862 GB/s = the streaming ceiling).** wka16_twiddles deleted (4096 now uses
wka32_twiddles(F32, 4); mid table truncated to 1024 entries for both big sizes).

Family on galen after both rebuilds (batched, locked 1920):
256 0.974 · 512 0.927 · 1024 0.915 · 2048 0.852 · **4096 0.987** · **8192 0.843** — all ≥0.84 raw.
NEXT: mirror 4096/8192 into ext/PureFFTCUDAExt + add 8192 to the seam → formal gate re-run;
then 16384 two-pass.

### Async apply (spec §3.2 amended, user-approved 2026-07-03)

The per-apply device synchronize (5.2 µs flat, measured: seam 96.3 = launch-only 91.1 + sync 5.2,
wrappers +0) was the ENTIRE 8192 formal residual vs its raw kernel. Removed from KAPlan /
KATwoPassPlan / CuShufflePlan applies — stream-ordered async, the CUDA.jl/cuFFT convention.
Formal gate after (galen 1920, saved gpu.json): F32 batched 256 0.975 / 512 0.935 / 1024 0.914 /
2048 0.862 / 4096 0.990 / **8192 0.834** — the full wired table PASSES. Singles jumped 0.42-0.67 →
0.72-0.88 (2048/4096/16384 pass; 256-1024/8192 remain under). Remaining F32 gaps: 16384 batched
0.359 (two-pass next), 2^18+ band 0.75→0.56, sub-0.8 singles.
KNOWN pre-existing bug (unrelated, stash-A/B'd): KA CPU-backend two-pass BoundsError
(MVector{2064} @ 2065) in strided_fft's @private emulation — 4 test items error; fix before B7.

## 2026-07-03 (night): 16384 single-kernel 0.36 → 0.89 + the pad32 two-pass corruption fix

**Correctness first:** commit 132cb04 (pad32) defaulted `PV = Val(true)` in the r4/r2 helpers and
silently flipped the untouched strided_fft caller onto the pad32 remap → EVERY two-pass result
since was garbage (pre-fix GPU golden 1.5e0, measured). Caught only by the KA-CPU test items
(Pkg.test forces check-bounds; the GPU gate bench only times). Fix: explicit Val(false) at the 4
strided sites; the PV default REMOVED (defaults that flip semantics of untouched callers are how
this happened). Re-goldened on GPU F32+F64 at 8192/65536/2^20. Also: KA test items now load
GPUArraysCore (worker-isolation latent bug).

**16384:** two-pass is arithmetically capped at 0.77 on Ada (cuFFT does 16384 in ONE kernel at
573 GB/s effective — profiled: 1024T, EPT<16>, 56 regs, 66 KB padded r/i F32 plane; the full
plane FITS the 99 KB opt-in, TurboFFT's two-kernel tier does NOT transfer to this card).
model_16384 (4.3e-15): the v4 design scaled — 32(p)×16(w)×32(l), 512T × EPT32, DFT16 over w,
r/i-split 64 KB dynamic plane (opt-in + @noinline _compile16384), factored ω16384^{l·ka}·ω512^{l·kw}.
Golden first try (9-for-9). **0.893 isolated / 0.886 in-family / 0.89 formal** (was 0.36).

Family raw (galen): 256 0.986 / 512 0.926 / 1024 0.914 / 2048 0.852 / 4096 0.962 / 8192 0.835 /
16384 0.886. FORMAL F32 batched: 0.97/0.93/0.92/0.86/0.99/0.83/0.89/0.98(32k)/0.96(64k)/0.86(2^17)
— PASSES 256..2^17. Remaining: 2^18..2^22 batched 0.77→0.56 (two-pass strided kernels need the
shuffle-family treatment), singles 0.47-0.79 (except 2048 0.87, 16384 0.97).

## 2026-07-03 (late night): the 2^18+ band — :TW2 factored twiddles + two disproofs

- **64 KB strided tiles DISPROVEN** (native port, bit-exact golden): W=32/L=256 213 vs 296 at
  32 KB; W=16/L=512 201 vs 293; W=8/L=1024 187 vs 251; W=4/L=2048 163 vs 197. The 1-block/SM
  occupancy loss beats the coalescing gain in this barrier-heavy staged-Stockham kernel —
  cuFFT's 64 KB regular_fft_factor tolerates it only because their EPT16 register structure has
  few barriers. (The native port itself is proven and kept as scaffolding: native_strided.jl.)
- **Twiddle streaming measured**: the :TW pass streams the n-entry fused table = 20-25% of pass-1
  time (:T vs :TW: 360/294, 311/255, 261/217 at L = 512/1024/2048). Fix shipped: mode **:TW2**
  with ω_n^{j1·k2} = ω_n^{j1·a}·ω_{n/32}^{j1·b} (fourstep_twiddles2; tables 32·n1 + n/32 entries,
  L2-resident). :TW2 lands within 3% of the :T ceiling (349/302/252). Tests 14/14.
- Formal band after :TW2: 2^17 0.85 ✓ / 2^18 0.763 / 2^19 0.748 / 2^20 0.725 / 2^21 0.665 /
  2^22 0.604 (from 0.77/0.75/0.71/0.61/0.56). Still below gate 2^18+.
- **Remaining design (next block): register-strided kernels** for L ∈ {512, 1024, 2048} — the
  v4 treatment of the strided pass: tile rows' values live in REGISTERS (EPT32), the 32 KB F32
  plane serves only r/i-split gather + ONE mid exchange, L = 32×M with register FFT32 + FFT_M
  (M = 16/32/64; _fft64 codelet = 2×_fft32 + ω64 combine, new). Both store modes (:TW2-fused,
  :R). Per-pass targets: ≥307 (2^20), ≥293 (2^21), ≥289 (2^22); plain-tile ceilings measured
  377-433 (L ≤ 1024) say the register variant plausibly reaches ~350-450. CUDA-only (needs
  maxregs) → route F32 2^18..2^22 via the _gpu_native_plan seam like the family kernels.

### Register-strided kernel PoC PROVEN (2026-07-04 early): L=1024 :T at 361 GB/s (KA: 312)

port/gpu_poc/regstrided.jl: the v4 treatment of the strided pass — tile 8 rows × 1024, 256T,
row values in REGISTERS (per row 1024 = 32(p)×32(l): register FFT32 → ω1024^{λ·ka} → ONE
r/i-split exchange → own-line register FFT32), the 32 KB plane only for gather + exchange.
Row model 1.1e-15; device golden 2.5e-7 vs the KA kernel; 2 blocks/SM, 48 B local (tunable).
**361 GB/s vs incumbent 312 (+16%)** — with :TW2-fused/:R variants this gates 2^18..2^20
(needed ~345 avg). REMAINING to finish the band: store modes (:TW2 in-reg before store — tables
already exist; :R needs one extra plane reorder), L=512 variant (16 rows, per-row 32×16 with
2×_fft16 second level), L=2048 variant (4 rows, 3-level row 2048 = 32×8×8), then a native
CuTwoPassPlan in the CUDA ext routed via the _gpu_native_plan seam for F32 2^18..2^22 (F64 KA
path already ≥0.93 everywhere, stays).

## 2026-07-04: register-strided family + CuLargePlan SHIPPED — batched F32 gates 256..2^20

regstrided2.jl → ext/PureFFTCUDAExt/rs_kernels.jl: generated rsfft{256,512,1024,2048}! (modes
:T/:TW2/:R/:RW2), native 32×32 transpose (plateaus ~425 GB/s on Ada — swizzle/64-wide disproven),
CuLargePlan routed via the seam for F32 2^18..2^22. Routes: 2^18 = 512² and 2^19 = 512×1024 and
2^20 = 1024² two-pass (:TW2 → :R); 2^21 = 8192×256 and 2^22 = 8192×512 three-sweep (:RW2 →
family → transpose). In-context the kernels over-deliver vs isolated benches (2^20 est 402-407,
measured 387). Method note: the 2048-row kernel golden-FAILED on first transcription because I
skipped the CPU model — the bug was the classic factor-2 twiddle denominator (ω32 vs ω64);
model-first exists for a reason.

FORMAL (galen 1920, saved gpu.json): F32 batched 256:0.95 512:0.94 1024:0.93 2048:0.86 4096:0.99
8192:0.84 16384:0.89 2^15:0.97 2^16:0.96 2^17:0.85 **2^18:0.93 2^19:0.89 2^20:0.82** — PASSES
everywhere except 2^21:0.76 / 2^22:0.75 (user-approved arc-1 documented miss; robust close =
fused-transpose family kernel, parity-endgame arc). F64 batched 0.82-1.14 all-pass. Singles:
2048/4096/16384/2^22 pass (0.81-0.95); rest 0.43-0.78 (multi-block decomposition = the known
remaining design, documented).
