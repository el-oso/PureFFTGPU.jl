# Dev eGPU facts (arc-1 PoC card — directional numbers only; the remote card is the gate card)

Recorded 2026-07-02 (Task 1, Phase A plan).

| Field | Value |
|---|---|
| Model | NVIDIA GeForce RTX 3050 6 GB (eGPU, Thunderbolt 3) |
| Architecture / CC | Ampere GA107, sm_86 (CC 8.6) |
| SMs | 18 |
| Shared mem / block | 49152 B default, **101376 B opt-in** (`shmem/SM` 102400 B) |
| Max threads / block | 1024 (warp 32; 65536 regs/block) |
| Listed graphics clock | 1492 MHz (max supported 2130 MHz; power cap **70 W** — the binding constraint) |
| Memory | 6 GB GDDR6, 96-bit bus @ 7001 MHz → ~168 GB/s peak |
| PCIe link | x4 via Thunderbolt 3 (gen1 at idle, upclocks under load) — H2D/D2H only; irrelevant in-kernel |
| Driver / CUDA | 580.159.03 / CUDA 13.0 (CUDA.jl runtime artifact 13.3.0) |
| Julia stack | CUDA.jl (CUDACore 6.2.0), KernelAbstractions 0.9.42, GPUCompiler 1.22.7, Julia 1.12.6 |
| cuFFT baseline | 12.3.0 (CUDA.jl bundled artifact) |

## Clock lock (the GPU analogue of `bench/cpufreq_lock.sh lock`)

```bash
sudo nvidia-smi -pm 1
sudo nvidia-smi -lgc 1155,1155     # lock BELOW boost so 70 W can hold it under load
nvidia-smi --query-gpu=clocks.gr,power.draw --format=csv -l 1   # verify it HOLDS under load
sudo nvidia-smi -rgc               # restore
```

Lock clock chosen well under the boost ceiling: a 70 W card in an enclosure will power-throttle a
max-clock lock, and a *drifting* "locked" clock is exactly the CPU-side pin-vs-lock trap. Verify the
hold during the first real kernel run and record the verified value here.

- Verified hold: **1155 MHz held constant** through the full PoC run 2026-07-02 (sampler every 2 s:
  all readings 1155 MHz, 13–27 W of the 70 W cap). Memory clock is not lockable via `-lgc`; it sat
  at 6801 MHz under load consistently (run rel-σ 0.1%).

## Bench pipeline (Task B5)

Reproducible runner→JSON→plotter, mirroring `bench/run_mt.jl`/`bench/plot_mt.jl`:

```bash
# lock first (above), then:
julia --project=bench bench/run_gpu.jl [--expect-clock=1155]   # -> bench/results/gpu.json
julia --project=bench bench/plot_gpu.jl                        # -> bench/results/gpu_ratio.png
```

`run_gpu.jl` refuses to write JSON unless `clocks.gr` reads `--expect-clock` (default 1155) both
before and after a ~2s GPU warm load — a "locked" clock that drifts under load is exactly the
CPU-side `cpufreq_lock.sh` pin-vs-lock trap, ported to the GPU. `plot_gpu.jl` reads only the JSON —
never re-runs.

## Remote gate card (galen) — B6

RTX 4070 (Ada, sm_89): 46 SMs, 48/99 KB shared (default/opt-in, 100 KB/SM), 12 GB GDDR6X 192-bit
@ 10501 MHz ≈ 504 GB/s, 200 W. Driver 580.159.03. Lock: `sudo nvidia-smi -pm 1 && sudo nvidia-smi
-lgc 1920,1920` (base clock; held constant through the W-sweep + full bench 2026-07-02, idle-load
16→31 W). W-sweep winners = same table as the eGPU (only (128,F32) flipped, margin 0.09% = noise)
— the _SFFT_BEST_W table is card-portable so far. Gate dataset: bench/results/gpu_remote.json.
