# Per-(L, T) tile-width sweep for the strided-FFT kernel (RESULTS.md §W-sweep protocol). Run on
# each card, locked clocks; winners go into _SFFT_BEST_W (strided_fft.jl).
#   julia --project=port/gpu_poc port/gpu_poc/w_sweep.jl
using CUDA, KernelAbstractions, Printf
const KA = KernelAbstractions
include(joinpath(@__DIR__, "..", "..", "ext", "PureFFTKAExt", "stockham.jl"))
include(joinpath(@__DIR__, "..", "..", "ext", "PureFFTKAExt", "fourstep.jl"))
include(joinpath(@__DIR__, "..", "..", "ext", "PureFFTKAExt", "strided_fft.jl"))
include(joinpath(@__DIR__, "poc_common.jl"))

println("clock: ", clock_state())
for T in (Float32, Float64), L in (64, 128, 256, 512, 1024, 2048)
    R = max(L, 2^22 ÷ L ÷ (T === Float64 ? 2 : 1))
    nb = max(1, 2^24 ÷ (R * L) ÷ (T === Float64 ? 2 : 1))
    src = CuArray(randn(Complex{T}, R, L, nb)); dst = CuArray(zeros(Complex{T}, L, R, nb))
    w2 = stockham_twiddles(T, L); tw = fourstep_twiddles(T, R, L)
    dw = (CuArray(w2[1]), CuArray(w2[2])); dt = (CuArray(tw[1]), CuArray(tw[2]))
    best = (Inf, 0)
    for W in _sfft_w_candidates(L, T)
        p! = strided_fft_kernel(CUDABackend(), T, L; W)
        m, _ = time_median_ns(() -> p!(dst, src, dw[1], dw[2], dt[1], dt[2], dt[1], dt[2], Val(:TW)); reps = 60)
        gbs = 2 * length(src) * sizeof(Complex{T}) / m
        @printf("%-8s L=%5d W=%3d  %10.1f ns  %.0f GB/s\n", T, L, W, m, gbs)
        m < best[1] && (best = (m, W))
    end
    println("  BEST (", L, ", ", T, ") => ", best[2])
end
println("clock: ", clock_state())
