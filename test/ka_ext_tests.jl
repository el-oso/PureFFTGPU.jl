# PureFFTKAExt tests (GPU arc 1, Task B2). Run entirely on the KernelAbstractions CPU backend
# (`KernelAbstractions.CPU()`) with plain `Array`s — no GPU needed, so this runs in ordinary CI.
#
# IMPORTANT limitation (by design, see ext/PureFFTKAExt/plan.jl): `AbstractFFTs.plan_fft(::Array)`
# dispatches to PureFFT's own CPU path, NOT this extension (the entry points are gated on
# `GPUArraysCore.AbstractGPUArray` to avoid shadowing the CPU path — plain `Array` isn't one). So
# these tests reach the extension either via `KAPlan` directly, or via the internal
# `_pure_ka_plan_fft` builder (ungated — everything downstream of the entry-point gate dispatches
# on the PLAN's type, not `x`'s, so it's directly testable with plain `Array`s).
#
# Each `@testitem` auto-imports `PureFFT` and `Test` (see test/purefft_tests.jl); other packages are
# `using`-ed per item.

@testitem "KA ext: extension loads on the KA CPU backend" begin
    using PureFFT, KernelAbstractions, GPUArraysCore
    KAExt = PureFFTGPU
    @test !isnothing(KAExt)
    @test KAExt.supported_single_kernel(Float32, 16)
    @test KAExt.supported_single_kernel(Float64, 2048)
    @test !KAExt.supported_single_kernel(Float32, 100)     # non-pow2
    @test !KAExt.supported_single_kernel(Float64, 4096)    # F64 caps at 2048
end

@testitem "KA ext: forward matches CPU autoplan golden" begin
    using PureFFT, KernelAbstractions, GPUArraysCore
    KAExt = PureFFTGPU
    backend = KernelAbstractions.CPU()
    tol(::Type{Float32}) = 1.0f-6
    tol(::Type{Float64}) = 1.0e-12

    # column-norm-relative ∞ error vs CPU PureFFT (same metric as port/gpu_poc/golden_sweep.jl)
    function golden_err(::Type{T}, n, nbatch) where {T}
        x = randn(Complex{T}, n, nbatch)
        ref = similar(x)
        p = PureFFT.autoplan(ComplexF64, n)
        for b in 1:nbatch
            col = ComplexF64.(view(x, :, b))
            PureFFT.apply_unnormalized!(p, col)
            ref[:, b] = Complex{T}.(col)
        end
        kp = KAExt.KAPlan(backend, T, n)
        y = copy(x)
        PureFFT.apply_unnormalized!(kp, y)
        worst = zero(T)
        for b in 1:nbatch
            e = maximum(abs.(view(y, :, b) .- view(ref, :, b))) / maximum(abs.(view(ref, :, b)))
            worst = max(worst, e)
        end
        worst
    end

    # 16: even log2, b=64 packing, nbatch=7 NOT a multiple of it.
    # 512, 2048: odd log2 (brief's example size). 1024: even log2, larger.
    for (T, n, nbatch) in ((Float32, 16, 7), (Float32, 512, 7), (Float32, 1024, 7),
                           (Float64, 512, 7), (Float64, 1024, 7), (Float64, 2048, 7))
        @test golden_err(T, n, nbatch) <= tol(T)
    end
end

@testitem "KA ext: inverse round-trip bfft(fft(x)) ≈ n·x" begin
    using PureFFT, KernelAbstractions, GPUArraysCore
    KAExt = PureFFTGPU
    backend = KernelAbstractions.CPU()
    tol(::Type{Float32}) = 1.0f-6
    tol(::Type{Float64}) = 1.0e-12

    for (T, n, nbatch) in ((Float32, 16, 7), (Float32, 4096, 3), (Float64, 512, 5), (Float64, 2048, 5))
        x = randn(Complex{T}, n, nbatch)
        fwd = KAExt.KAPlan(backend, T, n; inverse = false)
        bwd = KAExt.KAPlan(backend, T, n; inverse = true)
        y = copy(x)
        PureFFT.apply_unnormalized!(fwd, y)
        PureFFT.apply_unnormalized!(bwd, y)
        target = n .* x
        err = maximum(abs.(y .- target)) / maximum(abs.(target))
        @test err <= tol(T)
    end
end

@testitem "KA ext: plan_inv / ScaledPlan normalization (ifft(fft(x)) ≈ x)" begin
    using PureFFT, KernelAbstractions, GPUArraysCore, AbstractFFTs
    KAExt = PureFFTGPU
    tol(::Type{Float32}) = 1.0f-6
    tol(::Type{Float64}) = 1.0e-12

    for (T, n) in ((Float32, 512), (Float64, 1024))
        x = randn(Complex{T}, n)
        fwdwrap = KAExt._pure_ka_plan_fft(x, 1; inplace = false, inverse = false)
        y = fwdwrap * copy(x)

        sp = AbstractFFTs.plan_inv(fwdwrap)
        @test sp isa AbstractFFTs.ScaledPlan
        @test sp.scale ≈ 1 / n
        @test sp.p.inner.inverse                            # inverse of a forward plan is bfft

        z = sp * y                                           # (1/n) * bfft(fft(x))
        err = maximum(abs.(z .- x)) / maximum(abs.(x))
        @test err <= tol(T)
    end
end

@testitem "KA ext: vector input path matches matrix (nbatch=1) path" begin
    using PureFFT, KernelAbstractions, GPUArraysCore
    KAExt = PureFFTGPU
    backend = KernelAbstractions.CPU()

    for (T, n) in ((Float32, 16), (Float64, 512))
        x = randn(Complex{T}, n)
        p = KAExt.KAPlan(backend, T, n)
        @test isnothing(PureFFT.alloc_scratch(p))

        yv = copy(x)
        PureFFT.apply_unnormalized!(p, yv)                  # 2-arg -> 3-arg -> (n,1) reshape

        ym = reshape(copy(x), n, 1)
        PureFFT.apply_unnormalized!(p, ym, nothing)          # 3-arg matrix core directly

        @test yv == vec(ym)
    end
end

@testitem "KA ext: ArgumentError on non-pow2 n" begin
    using PureFFT, KernelAbstractions, GPUArraysCore
    KAExt = PureFFTGPU
    backend = KernelAbstractions.CPU()
    @test_throws "power-of-two 1-D C2C only (got n=100)" KAExt.KAPlan(backend, Float32, 100)
    @test_throws "non-pow2/N-D/real are CPU-only for now" KAExt.KAPlan(backend, Float32, 100)
end

@testitem "KA ext: ArgumentError on unsupported dims (region ≠ 1)" begin
    using PureFFT, KernelAbstractions, GPUArraysCore
    KAExt = PureFFTGPU
    x = randn(ComplexF32, 16, 4)
    @test_throws "power-of-two 1-D C2C only (got n=16)" KAExt._pure_ka_plan_fft(x, 2)
end

@testitem "KA ext: ArgumentError on N-D input (ndims > 2)" begin
    using PureFFT, KernelAbstractions, GPUArraysCore
    KAExt = PureFFTGPU
    x = randn(ComplexF32, 16, 4, 2)
    @test_throws "power-of-two 1-D C2C only (got ndims=3)" KAExt._pure_ka_plan_fft(x, 1)
    @test_throws "non-pow2/N-D/real are CPU-only for now" KAExt._pure_ka_plan_fft(x, 1)
end

# ---- Task B3: two-pass strided-FFT large-n path (n=8192, outside KAPlan's single-kernel range) --

@testitem "KA ext: two-pass forward matches CPU autoplan golden" begin
    using PureFFT, KernelAbstractions, GPUArraysCore
    KAExt = PureFFTGPU
    backend = KernelAbstractions.CPU()
    tol(::Type{Float32}) = 1.0f-6
    tol(::Type{Float64}) = 1.0e-12

    # column-norm-relative ∞ error vs CPU PureFFT (same metric as the single-kernel golden test).
    function golden_err(::Type{T}, n, nbatch) where {T}
        x = randn(Complex{T}, n, nbatch)
        ref = similar(x)
        p = PureFFT.autoplan(ComplexF64, n)
        for b in 1:nbatch
            col = ComplexF64.(view(x, :, b))
            PureFFT.apply_unnormalized!(p, col)
            ref[:, b] = Complex{T}.(col)
        end
        kp = KAExt.KATwoPassPlan(backend, T, n, nbatch)
        y = copy(x)
        PureFFT.apply_unnormalized!(kp, y)
        worst = zero(T)
        for b in 1:nbatch
            e = maximum(abs.(view(y, :, b) .- view(ref, :, b))) / maximum(abs.(view(ref, :, b)))
            worst = max(worst, e)
        end
        worst
    end

    @test golden_err(Float32, 8192, 3) <= tol(Float32)
    @test golden_err(Float64, 8192, 3) <= tol(Float64)
end

@testitem "KA ext: two-pass inverse round-trip bfft(fft(x)) ≈ n·x" begin
    using PureFFT, KernelAbstractions, GPUArraysCore
    KAExt = PureFFTGPU
    backend = KernelAbstractions.CPU()
    tol(::Type{Float32}) = 1.0f-6
    tol(::Type{Float64}) = 1.0e-12

    for (T, nbatch) in ((Float32, 3), (Float64, 3))
        n = 8192
        x = randn(Complex{T}, n, nbatch)
        fwd = KAExt.KATwoPassPlan(backend, T, n, nbatch; inverse = false)
        bwd = KAExt.KATwoPassPlan(backend, T, n, nbatch; inverse = true)
        y = copy(x)
        PureFFT.apply_unnormalized!(fwd, y)
        PureFFT.apply_unnormalized!(bwd, y)
        target = n .* x
        err = maximum(abs.(y .- target)) / maximum(abs.(target))
        @test err <= tol(T)
    end
end

@testitem "KA ext: two-pass plan_inv / ScaledPlan normalization (large n)" begin
    using PureFFT, KernelAbstractions, GPUArraysCore, AbstractFFTs
    KAExt = PureFFTGPU
    tol(::Type{Float32}) = 1.0f-6
    tol(::Type{Float64}) = 1.0e-12

    # per-T sizes that ROUTE two-pass: 8192 F32 has its own single kernel (register-resident).
    for (T, n) in ((Float32, 16384), (Float64, 8192))
        x = randn(Complex{T}, n, 3)
        fwdwrap = KAExt._pure_ka_plan_fft(x, 1; inplace = false, inverse = false)
        @test fwdwrap.inner isa KAExt.KATwoPassPlan
        y = fwdwrap * copy(x)

        sp = AbstractFFTs.plan_inv(fwdwrap)
        @test sp isa AbstractFFTs.ScaledPlan
        @test sp.scale ≈ 1 / n
        @test sp.p.inner.inverse                             # inverse of a forward plan is bfft

        z = sp * y                                            # (1/n) * bfft(fft(x))
        err = maximum(abs.(z .- x)) / maximum(abs.(x))
        @test err <= tol(T)
    end
end

@testitem "KA ext: two-pass routing — single-kernel vs two-pass vs unsupported" begin
    using PureFFT, KernelAbstractions, GPUArraysCore
    KAExt = PureFFTGPU

    x32_4096 = randn(ComplexF32, 4096)
    p32_4096 = KAExt._pure_ka_plan_fft(x32_4096, 1)
    @test p32_4096.inner isa KAExt.KAPlan                     # n=4096 F32 in single-kernel range

    x64_4096 = randn(ComplexF64, 4096, 2)
    p64_4096 = KAExt._pure_ka_plan_fft(x64_4096, 1)
    @test p64_4096.inner isa KAExt.KATwoPassPlan               # n=4096 F64 exceeds single-kernel (cap 2048)

    x32_8192 = randn(ComplexF32, 8192)
    p32_8192 = KAExt._pure_ka_plan_fft(x32_8192, 1)
    @test p32_8192.inner isa KAExt.KAPlan                     # 8192 F32: register-resident single kernel

    x32_16384 = randn(ComplexF32, 16384)                      # vector (not matrix) input, two-pass
    p32_16384 = KAExt._pure_ka_plan_fft(x32_16384, 1)
    @test p32_16384.inner isa KAExt.KATwoPassPlan
    @test p32_16384.inner.nbatch == 1
    y = p32_8192 * copy(x32_8192)
    @test length(y) == 8192

    # n=2^24: pow2, but split n1=4096 > 2048 — outside the two-pass range too. Must throw at PLAN
    # time (no apply — 2^24 elements is too slow on the CPU backend). undef, no fill: allocation-only.
    xbig = Array{ComplexF32}(undef, 2^24)
    @test_throws ArgumentError KAExt._pure_ka_plan_fft(xbig, 1)
    @test_throws "pow2 ≤ 2^22 via the two-pass path" KAExt._pure_ka_plan_fft(xbig, 1)
end

@testitem "KA ext: two-pass DimensionMismatch on nbatch mismatch" begin
    using PureFFT, KernelAbstractions, GPUArraysCore
    KAExt = PureFFTGPU
    backend = KernelAbstractions.CPU()

    p = KAExt.KATwoPassPlan(backend, Float32, 8192, 2)
    x3 = randn(ComplexF32, 8192, 3)                            # plan built for nbatch=2
    @test_throws DimensionMismatch PureFFT.apply_unnormalized!(p, x3)
end

# ---- Task B4: real GPU-device path via `CUDA.jl` + the actual `AbstractGPUArray` dispatch seam.
# Everything above runs on `KernelAbstractions.CPU()` with plain `Array`s, which never crosses the
# `GPUArraysCore.AbstractGPUArray` entry-point gate in ext/PureFFTKAExt/plan.jl. This item is the
# only one that does. Skips loudly (not silently) when no functional CUDA device is present.

@testitem "KA ext: CUDA device end-to-end (skips without GPU)" begin
    using PureFFT, CUDA, AbstractFFTs

    if !CUDA.functional()
        @info "SKIP: no functional CUDA device — GPU-device tests not run"
        @test true
    else
        tol(::Type{Float32}) = 1.0f-6

        # column-norm-relative ∞ error vs CPU PureFFT (same metric/pattern as the CPU-backend
        # golden testitems above), comparing a device result already pulled back to the host
        # against a CPU `autoplan` reference built from the host copy of the input.
        function golden_err(y::AbstractMatrix{Complex{T}}, xhost::AbstractMatrix{Complex{T}}) where {T}
            n, nbatch = size(xhost)
            p = PureFFT.autoplan(ComplexF64, n)
            worst = zero(T)
            for b in 1:nbatch
                col = ComplexF64.(view(xhost, :, b))
                PureFFT.apply_unnormalized!(p, col)
                ref = Complex{T}.(col)
                e = maximum(abs.(view(y, :, b) .- ref)) / maximum(abs.(ref))
                worst = max(worst, e)
            end
            worst
        end

        # DISPATCH REALITY (B5 finding): CUDA.jl's bundled cuFFT wrapper claims
        # plan_fft(::DenseCuArray) with a MORE SPECIFIC method than the extension's
        # AbstractGPUArray gate, so `plan_fft(x::CuArray)` returns a cuFFT plan, not ours.
        # PureFFT-GPU on CuArrays is reached via the forcing entry `PureFFT.plan_pfft`
        # (the GPU twin of the CPU FFTW.jl-coexistence rule in src/abstractfft.jl).
        KAExtD = PureFFTGPU
        @test !(plan_fft(CuArray(randn(ComplexF32, 64)), 1) isa KAExtD.KAPlanWrapper)

        # n=1024: single-kernel path through the PureFFT forcing entry.
        xhost = randn(ComplexF32, 1024, 4)
        x = CuArray(xhost)
        p = PureFFT.plan_pfft(x, 1)
        @test p isa KAExtD.KAPlanWrapper
        y = p * x
        @test golden_err(Array(y), xhost) <= tol(Float32)

        # n=8192: outside the single-kernel range, routes through the two-pass plan. Vector
        # (not matrix) CuArray input, same as the brief's routing case.
        xhost8192 = reshape(randn(ComplexF32, 8192), 8192, 1)
        x8192 = CuArray(vec(xhost8192))
        p8192 = PureFFT.plan_pfft(x8192, 1)
        y8192 = p8192 * x8192
        @test golden_err(reshape(Array(y8192), 8192, 1), xhost8192) <= tol(Float32)

        # ifft(fft(x)) round-trip through AbstractFFTs.plan_inv, entirely on-device.
        @test inv(p) * (p * x) ≈ x rtol = 1.0f-5
    end
end
