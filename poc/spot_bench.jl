# B1 Step-3 spot-bench (directional, eGPU, locked clocks): generalized kernel vs cuFFT.
#   julia --project=port/gpu_poc port/gpu_poc/spot_bench.jl
using CUDA, KernelAbstractions, AbstractFFTs, Printf
const KA = KernelAbstractions
include(joinpath(@__DIR__, "..", "..", "ext", "PureFFTKAExt", "stockham.jl"))
include(joinpath(@__DIR__, "poc_common.jl"))

println("clock state: ", clock_state())
for (T, ns) in (Float32 => (256, 1024, 4096), Float64 => (256, 1024, 2048))
    for n in ns
        nbatch = max(1, 4 * 2^20 ÷ n)              # ~32/64 MB working set per point
        wre, wim = stockham_twiddles(T, n)
        k! = stockham_kernel(CUDABackend(), T, n)
        xd = CuArray(randn(Complex{T}, n, nbatch))
        dwre, dwim = CuArray(wre), CuArray(wim)
        pc = plan_fft!(similar(xd), 1)
        m_ka, _ = time_median_ns(() -> k!(xd, dwre, dwim); reps = 200)
        m_cf, _ = time_median_ns(() -> (pc * xd; nothing); reps = 200)
        @printf("%-8s n=%5d ×%6d   KA %10.1f ns   cuFFT %10.1f ns   cuFFT/KA %.3f\n",
                T, n, nbatch, m_ka, m_cf, m_cf / m_ka)
    end
end
println("clock state: ", clock_state())