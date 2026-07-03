# Arc-1 PoC measurement (Phase A plan, Task 3): KA vs native vs cuFFT, n=1024 × nbatch=4096,
# ComplexF32, in-place batched C2C. Run on LOCKED clocks (HARDWARE.md):
#   sudo nvidia-smi -pm 1 && sudo nvidia-smi -lgc 1155,1155
#   julia --project=port/gpu_poc port/gpu_poc/run_poc.jl
#   sudo nvidia-smi -rgc
using CUDA, KernelAbstractions, AbstractFFTs, Printf
include(joinpath(@__DIR__, "poc_common.jl"))
include(joinpath(@__DIR__, "stockham_ka.jl"))
include(joinpath(@__DIR__, "stockham_native.jl"))

const N, NBATCH = 1024, 4096

println("clock state (pre): ", clock_state())

ka  = StockhamKA(CUDABackend())
nat = StockhamNative()
xd  = CuArray(randn(ComplexF32, N, NBATCH))
pcufft = plan_fft!(similar(xd), 1)

# correctness gate before timing anything
eka, enat = golden_check(ka, N, 64), golden_check(nat, N, 64)
println("golden: KA $eka  native $enat")
@assert eka ≤ 1e-6 && enat ≤ 1e-6

runs = [
    "KA"     => () -> (ka.kern(xd, ka.wre, ka.wim; ndrange = 256 * NBATCH); nothing),
    "native" => () -> (CUDA.@cuda threads = 256 blocks = NBATCH stockham1024_native_kernel!(xd, nat.wre, nat.wim); nothing),
    "cuFFT"  => () -> (pcufft * xd; nothing),
]
res = Dict{String, Tuple{Float64, Float64}}()
for (name, f!) in runs
    m, s = time_median_ns(f!; reps = 400)
    res[name] = (m, s)
    @printf("%-7s median %9.1f ns   spread ±%7.1f ns  (rel-σ %.1f%%)\n", name, m, s, 100s / m)
end
println("clock state (post): ", clock_state())
@printf("\nKA/native (time) = %.3f   (hatch rule: ≤ 1.07 → KA-only)\n", res["KA"][1] / res["native"][1])
@printf("cuFFT/KA   = %.3f   (arc gate context: ≥ 0.8 needed eventually)\n", res["cuFFT"][1] / res["KA"][1])
@printf("cuFFT/nat  = %.3f\n", res["cuFFT"][1] / res["native"][1])
