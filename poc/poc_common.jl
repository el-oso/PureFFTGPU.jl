# Golden + timing helpers for the arc-1 PoC (Phase A plan, Task 2). Golden = CPU PureFFT (spec §5).
using CUDA, AbstractFFTs, PureFFT, Statistics

# Batched layout: column-major (n, nbatch) — each column one transform (matches cuFFT batched C2C).
# `gpu_fft!` : in-place unnormalized forward FFT down dim 1 of a CuMatrix{ComplexF32}.
function golden_check(gpu_fft!, n::Int, nbatch::Int)
    x = randn(ComplexF32, n, nbatch)
    ref = similar(x)
    p = PureFFT.autoplan(ComplexF64, n)
    for b in 1:nbatch
        col = ComplexF64.(view(x, :, b))
        PureFFT.apply_unnormalized!(p, col)
        ref[:, b] = ComplexF32.(col)
    end
    xd = CuArray(x)
    gpu_fft!(xd)
    got = Array(xd)
    # Column-norm-relative error (∞-norm): elementwise-relative would blow up on near-zero bins.
    worst = 0.0f0
    for b in 1:nbatch
        e = maximum(abs.(view(got, :, b) .- view(ref, :, b))) / maximum(abs.(view(ref, :, b)))
        worst = max(worst, e)
    end
    worst
end

# Device timing: median + central-68% spread (ns) over in-place reps; warmup compile included.
function time_median_ns(f!; reps::Int = 200)
    f!(); CUDA.synchronize()
    ts = Vector{Float64}(undef, reps)
    for i in 1:reps
        ts[i] = 1e9 * CUDA.@elapsed blocking = true f!()
    end
    sort!(ts)
    m = ts[cld(reps, 2)]
    spread = (ts[max(1, round(Int, 0.84reps))] - ts[max(1, round(Int, 0.16reps))]) / 2
    (m, spread)
end

clock_state() = read(`nvidia-smi --query-gpu=clocks.gr,clocks.mem,power.draw,temperature.gpu --format=csv,noheader`, String)
