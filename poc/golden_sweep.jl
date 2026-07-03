# B1 golden sweep: every stamped (n, T) Stockham kernel vs CPU PureFFT, on BOTH the CUDA backend
# and the KA CPU backend (the GPU-less CI path). Also: batch-order invariance + inverse round-trip.
#   julia --project=port/gpu_poc port/gpu_poc/golden_sweep.jl
using CUDA, KernelAbstractions, Printf
const KA = KernelAbstractions
include(joinpath(@__DIR__, "..", "..", "ext", "PureFFTKAExt", "stockham.jl"))
using PureFFT

tol(::Type{Float32}) = 1.0f-6
tol(::Type{Float64}) = 1.0e-12

# device-generic golden: forward vs CPU PureFFT, column-norm-relative ∞ error
function sweep_golden(to_dev, ::Type{T}, n, nbatch, backend) where {T}
    x = randn(Complex{T}, n, nbatch)
    ref = similar(x)
    p = PureFFT.autoplan(ComplexF64, n)
    for bcol in 1:nbatch
        col = ComplexF64.(view(x, :, bcol))
        PureFFT.apply_unnormalized!(p, col)
        ref[:, bcol] = Complex{T}.(col)
    end
    wre, wim = stockham_twiddles(T, n)
    k! = stockham_kernel(backend, T, n)
    xd = to_dev(x)
    k!(xd, to_dev(wre), to_dev(wim)); KA.synchronize(backend)
    got = Array(xd)
    worst = zero(T)
    for bcol in 1:nbatch
        e = maximum(abs.(view(got, :, bcol) .- view(ref, :, bcol))) / maximum(abs.(view(ref, :, bcol)))
        worst = max(worst, e)
    end
    worst
end

function sweep_roundtrip(to_dev, ::Type{T}, n, nbatch, backend) where {T}
    x = randn(Complex{T}, n, nbatch)
    wf = stockham_twiddles(T, n); wi = stockham_twiddles(T, n; inverse = true)
    f! = stockham_kernel(backend, T, n)
    b! = stockham_kernel(backend, T, n; inverse = true)
    xd = to_dev(copy(x))
    f!(xd, to_dev(wf[1]), to_dev(wf[2]))
    b!(xd, to_dev(wi[1]), to_dev(wi[2])); KA.synchronize(backend)
    maximum(abs.(Array(xd) ./ n .- x)) / maximum(abs.(x))
end

# batch-order invariance: permuted columns give identical per-column bits
function sweep_batchinv(to_dev, ::Type{T}, n, nbatch, backend) where {T}
    x = randn(Complex{T}, n, nbatch)
    perm = reverse(1:nbatch)
    w = stockham_twiddles(T, n)
    k! = stockham_kernel(backend, T, n)
    a = to_dev(copy(x));          k!(a, to_dev(w[1]), to_dev(w[2]))
    b = to_dev(x[:, perm]);       k!(b, to_dev(w[1]), to_dev(w[2])); KA.synchronize(backend)
    Array(a) == Array(b)[:, invperm(perm)]
end

function run_sweep(label, backend, to_dev)
    println("== $label")
    fails = 0
    for T in (Float32, Float64), n in (8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192)
        supported_single_kernel(T, n) || continue
        nbatch = max(4, 2048 ÷ n) * 3 + 1          # deliberately NOT a multiple of the block packing
        g  = sweep_golden(to_dev, T, n, nbatch, backend)
        rt = sweep_roundtrip(to_dev, T, n, nbatch, backend)
        bi = sweep_batchinv(to_dev, T, n, nbatch, backend)
        ok = g ≤ tol(T) && rt ≤ tol(T) && bi
        ok || (fails += 1)
        @printf("%-8s n=%5d  golden %.2e  roundtrip %.2e  batchinv %s  %s\n",
                T, n, g, rt, bi, ok ? "✓" : "✗ FAIL")
    end
    fails
end

f = 0
f += run_sweep("KA CPU backend", KA.CPU(), identity)
if CUDA.functional()
    f += run_sweep("CUDA backend", CUDABackend(), CuArray)
else
    println("SKIP CUDA: no functional device")
end
f == 0 ? println("\nGOLDEN SWEEP: all green") : error("GOLDEN SWEEP: $f failure(s)")
