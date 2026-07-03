# PureFFTGPU.jl

GPU backend for [PureFFT.jl](https://github.com/el-oso/PureFFT.jl) — a pure-Julia GPU FFT built on
KernelAbstractions kernels compiled to native GPU code (**not** a cuFFT wrap), with
vendor-native escape-hatch kernels as weak-dependency extensions.

## Usage

The interface is exactly PureFFT's — loading this package extends `PureFFT.plan_pfft` and the
AbstractFFTs entry points for `AbstractGPUArray`, so the array type routes CPU vs GPU:

```julia
using PureFFT, PureFFTGPU, CUDA

x = CUDA.rand(ComplexF32, 4096, 1024)        # (n, nbatch)
p = PureFFT.plan_pfft(x, 1; inplace = true)  # the forcing entry (CUDA.jl's cuFFT wrapper
p * x                                        #  claims plan_fft on CuArray, see docs)
```

Applies are stream-ordered async (the CUDA.jl convention); host reads synchronize implicitly.

## Scope and performance (arc 1)

1-D pow2 complex-to-complex, single + batched, Float32 and Float64. Measured on a locked-clock
RTX 4070 (median vs cuFFT, batched ≈32 MiB working sets, higher is better; gate = 0.80):

| n | 256 | 512 | 1024 | 2048 | 4096 | 8192 | 16384 | 2^15 | 2^16 | 2^17 | 2^18 | 2^19 | 2^20 | 2^21 | 2^22 |
|---|-----|-----|------|------|------|------|-------|------|------|------|------|------|------|------|------|
| F32 | 0.95 | 0.94 | 0.93 | 0.86 | 0.99 | 0.84 | 0.89 | 0.97 | 0.96 | 0.85 | 0.93 | 0.89 | 0.82 | 0.76 | 0.75 |
| F64 | 0.83 | 0.82 | 0.88 | 0.84 | 0.84 | 0.95 | 1.03 | 0.97 | 0.89 | 0.93 | 0.99 | 1.08 | 1.14 | 1.12 | 1.04 |

F32 2^21/2^22 (0.75–0.76) are the documented arc-1 misses (the parity-endgame arc addresses
them with a fused-transpose kernel). Single-transform (nbatch = 1) performance is mixed
(0.43–0.95) — multi-block decomposition of one transform is future work.

## Layout

- `src/` — the portable KernelAbstractions layer: single-kernel Stockham (small n), the
  2-pass strided-FFT large-n path, plan types + the AbstractFFTs seam. Runs on any KA backend;
  the test suite runs on the KA **CPU** backend (no GPU needed in CI).
- `ext/PureFFTGPUCUDAExt/` — CUDA.jl-native kernels KA cannot express (warp shuffles,
  register-count control, >48 KiB shared-memory opt-in): the warp-shuffle/register-FFT32
  single-kernel family (n = 256..16384) and the register-strided large-n plans (2^18..2^22),
  consulted first through the `_gpu_native_plan` seam. AMDGPU/Metal/oneAPI extensions are the
  intended future additions — one package, per-vendor weak deps.
- `bench/run_gpu.jl` — the reproducible gate benchmark (runner → `bench/results/gpu.json` →
  `bench/plot_gpu.jl`; plots regenerate from the saved JSON, never by re-running).
- `poc/` — the measured design log (`RESULTS.md`), CPU contract models (`model_8x4x32.jl` —
  every kernel is modeled and verified ≤4e-15 before transcription), and the PoC harnesses.

## Design notes

The kernel designs are evidence-driven; the full campaign log with every measurement and
disproof lives in `poc/RESULTS.md`. Highlights: register-FFT32 EPT32 kernels with r/i-split
shared planes and factored twiddle tables (the L1/L2-resident-table rule), warp-shuffle lane
FFTs at small n, and the register-strided two-pass/three-sweep large-n routes.
