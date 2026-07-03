# KAPlan: single-kernel Stockham GPU plan (Task B2, spec §3.2). Wraps the Task B1 kernel set into a
# `PureFFT.AbstractFFTPlan` and, in turn, into the `AbstractFFTs.Plan` seam — mirroring
# `src/abstractfft.jl` (PureFFTPlanWrapper). Only the `AbstractFFTs.plan_fft`/`plan_fft!`/`plan_bfft`/
# `plan_bfft!` ENTRY POINTS are gated on `GPUArraysCore.AbstractGPUArray` (a routing decision: plain
# `Array` is not an `AbstractGPUArray`, so `plan_fft(::Array)` keeps dispatching to the CPU path —
# including under the KA CPU test backend). Everything downstream of that gate (`KAPlan` itself,
# `apply_unnormalized!`, `KAPlanWrapper`'s `*`/`mul!`/`plan_inv`) dispatches on the PLAN's type, which
# already disambiguates from the CPU path — so it stays generic over `x`, letting the CPU-backend test
# suite drive the whole seam directly with plain `Array`s (no GPU, no GPU-array stand-in needed).

const _GPU_ARG_ERR_N(n) = ArgumentError(
    "PureFFT GPU arc 1 supports power-of-two 1-D C2C only (got n=$n); supported ranges: " *
    "single-kernel pow2 8-4096 F32 / 8-2048 F64, or pow2 ≤ 2^22 via the two-pass path; " *
    "non-pow2/N-D/real are CPU-only for now"
)

const _GPU_ARG_ERR_NDIMS(nd) = ArgumentError(
    "PureFFT GPU arc 1 supports power-of-two 1-D C2C only (got ndims=$nd); non-pow2/N-D/real are CPU-only for now"
)

struct KAPlan{T, B, F, W} <: PureFFT.AbstractFFTPlan{T}
    n::Int
    inverse::Bool
    wre::W
    wim::W
    launch!::F
    backend::B
end

# AbstractFFTPlan contract (see src/contracts.jl); `alloc_scratch` is inherited from the generic
# `alloc_scratch(::AbstractFFTPlan) = nothing` in src/threads.jl — the single-kernel path needs no
# per-call workspace.
PureFFT.plan_length(p::KAPlan)::Int = p.n
PureFFT.plan_inverse(p::KAPlan)::Bool = p.inverse

function KAPlan(backend, ::Type{T}, n::Int; inverse::Bool = false) where {T}
    supported_single_kernel(T, n) || throw(_GPU_ARG_ERR_N(n))
    wre_h, wim_h = stockham_twiddles(T, n; inverse)
    wre = copyto!(KernelAbstractions.allocate(backend, T, length(wre_h)), wre_h)
    wim = copyto!(KernelAbstractions.allocate(backend, T, length(wim_h)), wim_h)
    launch! = stockham_kernel(backend, T, n; inverse)
    KAPlan{T, typeof(backend), typeof(launch!), typeof(wre)}(n, inverse, wre, wim, launch!, backend)
end

# 3-arg core: launch the single kernel, stream-ordered async (spec §3.2 as amended 2026-07-03 —
# no device synchronize; host reads sync implicitly, the CUDA.jl/cuFFT convention). Matrix is the
# native shape (n, nbatch); a vector input is applied as an (n, 1) reshape (shares backing memory).
function PureFFT.apply_unnormalized!(p::KAPlan{T}, x::AbstractMatrix{Complex{T}}, ::Nothing) where {T}
    p.launch!(x, p.wre, p.wim)
    return x
end

function PureFFT.apply_unnormalized!(p::KAPlan{T}, x::AbstractVector{Complex{T}}, ::Nothing) where {T}
    PureFFT.apply_unnormalized!(p, reshape(x, p.n, 1), nothing)
    return x
end

PureFFT.apply_unnormalized!(p::KAPlan, x::AbstractArray) = PureFFT.apply_unnormalized!(p, x, nothing)

# ---- KATwoPassPlan: 2-pass strided-FFT large-n path (Task B3) ---------------------------------
# n = n1·n2 (both ≤ 2048, n ≥ 4096 — outside KAPlan's single-kernel range). Wraps strided_fft.jl's
# TwoPassKit/twopass_apply! the same way KAPlan wraps stockham.jl. Unlike KAPlan, nbatch is fixed at
# construction (the scratch is sized for it) — mirrors the CPU FourStepPlan/FourStepCodeletPlan
# `default_scratch` field pattern (src/blocked.jl, src/fourstep_codelet.jl); `alloc_scratch` mints a
# fresh device buffer per src/blocked.jl:139's pattern, for concurrent applies.
struct KATwoPassPlan{T, B, K, S} <: PureFFT.AbstractFFTPlan{T}
    n::Int
    nbatch::Int
    inverse::Bool
    kit::K
    backend::B
    default_scratch::S
end

PureFFT.plan_length(p::KATwoPassPlan)::Int = p.n
PureFFT.plan_inverse(p::KATwoPassPlan)::Bool = p.inverse

# Two-pass-supported range (spec, independent of T): pow2 n ≥ 4096 with both split halves ≤ 2048
# (i.e. n ≤ 2^22). TwoPassKit itself checks the (L, T) kernel table exists, but the table covers
# every pow2 L in [64, 2048] for both F32/F64, so this arithmetic predicate is exact.
function _ka_twopass_supported(n::Int)
    (ispow2(n) && n >= 4096) || return false
    n1 = 1 << (trailing_zeros(n) >> 1)
    n1 <= 2048 && (n ÷ n1) <= 2048
end

function KATwoPassPlan(backend, ::Type{T}, n::Int, nbatch::Int; inverse::Bool = false) where {T}
    kit = TwoPassKit(backend, T, n, nbatch; inverse)
    default_scratch = KernelAbstractions.allocate(backend, Complex{T}, n * nbatch)
    KATwoPassPlan{T, typeof(backend), typeof(kit), typeof(default_scratch)}(
        n, nbatch, inverse, kit, backend, default_scratch)
end

PureFFT.alloc_scratch(p::KATwoPassPlan{T}) where {T} =
    KernelAbstractions.allocate(p.backend, Complex{T}, p.n * p.nbatch)

_ka_twopass_nbatch(x::AbstractVector) = 1
_ka_twopass_nbatch(x::AbstractMatrix) = size(x, 2)

# 3-arg core: validate nbatch (the kit's reshape assumes it), apply — stream-ordered async (spec
# §3.2 as amended 2026-07-03; the multi-pass launches are ordered on the stream, no host sync).
# 2-arg forwards with the plan's own scratch. Vector and (n, nbatch) matrix `x` both work —
# twopass_apply! reshapes internally, so `x`/`scratch` pass through as-is.
function PureFFT.apply_unnormalized!(p::KATwoPassPlan{T}, x::AbstractArray{Complex{T}}, scratch) where {T}
    nb = _ka_twopass_nbatch(x)
    nb == p.nbatch || throw(DimensionMismatch(
        "KATwoPassPlan nbatch=$(p.nbatch) ≠ input trailing size $nb"))
    twopass_apply!(p.kit, x, scratch)
    return x
end

PureFFT.apply_unnormalized!(p::KATwoPassPlan, x::AbstractArray) =
    PureFFT.apply_unnormalized!(p, x, p.default_scratch)

# Disambiguates against the generic `apply_unnormalized!(::AbstractFFTPlan, ::AbstractVector,
# ::Nothing)` fallback in src/threads.jl (real ambiguity, caught by detect_ambiguities in review).
# `nothing` scratch means "use the plan's own", same as the 2-arg form.
PureFFT.apply_unnormalized!(p::KATwoPassPlan{T}, x::AbstractVector{Complex{T}}, ::Nothing) where {T} =
    PureFFT.apply_unnormalized!(p, x, p.default_scratch)

# ---- AbstractFFTs.jl seam (mirrors src/abstractfft.jl) ---------------------------------------
"""
    KAPlanWrapper{T,P} <: AbstractFFTs.Plan{T}

GPU analogue of `PureFFT.PureFFTPlanWrapper`: adapts a `KAPlan` to the AbstractFFTs `Plan{T}`
interface for `T <: Complex` device arrays (1-D vectors or (n, nbatch) batched-column matrices).
"""
mutable struct KAPlanWrapper{T, P} <: AbstractFFTs.Plan{T}
    inner::P
    n::Int
    region::Any
    inplace::Bool
    pinv::AbstractFFTs.Plan{T}
    KAPlanWrapper{T, P}(inner, n, region, inplace) where {T, P} = new{T, P}(inner, n, region, inplace)
end

_ka_region(r::Integer) = (Int(r),)
_ka_region(r) = r

# Ungated (works on any `x` KernelAbstractions.get_backend accepts, including plain `Array` under
# the CPU backend) — the GPU-vs-CPU ROUTING decision lives at the `AbstractFFTs.plan_fft` entry
# points below, not here, so this validation logic is directly testable without a real GPU array.
function _pure_ka_plan_fft(x::AbstractArray{Complex{T}}, region;
        inplace::Bool = false, inverse::Bool = false) where {T}
    ndims(x) <= 2 || throw(_GPU_ARG_ERR_NDIMS(ndims(x)))
    reg = _ka_region(region)
    n = size(x, 1)
    all(==(1), reg) || throw(_GPU_ARG_ERR_N(n))
    backend = KernelAbstractions.get_backend(x)
    nbatch = ndims(x) == 2 ? size(x, 2) : 1
    native = _gpu_native_plan(backend, T, n, nbatch, inverse)
    inner = if !isnothing(native)                # escape-hatch kernels (PureFFTCUDAExt) win
        native
    elseif supported_single_kernel(T, n)
        KAPlan(backend, T, n; inverse)
    elseif _ka_twopass_supported(n)
        KATwoPassPlan(backend, T, n, nbatch; inverse)
    else
        throw(_GPU_ARG_ERR_N(n))
    end
    return KAPlanWrapper{Complex{T}, typeof(inner)}(inner, n, reg, inplace)
end

# AbstractFFTs entry points (forward + unnormalized backward; in-place and out-of-place). Only
# `AbstractGPUArray` dispatches here — `plan_ifft` is derived generically by AbstractFFTs as a
# `ScaledPlan` over `plan_bfft`.
AbstractFFTs.plan_fft(x::GPUArraysCore.AbstractGPUArray{<:Complex}, region; kws...) =
    _pure_ka_plan_fft(x, region; inplace = false, inverse = false, kws...)
AbstractFFTs.plan_fft!(x::GPUArraysCore.AbstractGPUArray{<:Complex}, region; kws...) =
    _pure_ka_plan_fft(x, region; inplace = true, inverse = false, kws...)
AbstractFFTs.plan_bfft(x::GPUArraysCore.AbstractGPUArray{<:Complex}, region; kws...) =
    _pure_ka_plan_fft(x, region; inplace = false, inverse = true, kws...)
AbstractFFTs.plan_bfft!(x::GPUArraysCore.AbstractGPUArray{<:Complex}, region; kws...) =
    _pure_ka_plan_fft(x, region; inplace = true, inverse = true, kws...)

# The FORCING entry (mirrors the CPU array method `plan_pfft(x::AbstractVector)`): vendor GPU
# packages may claim `plan_fft` for their own array types with a MORE SPECIFIC method (CUDA.jl's
# bundled cuFFT wrapper does, on DenseCuArray), in which case the generic AbstractGPUArray methods
# above never fire. `plan_pfft` is PureFFT's own function, so this always builds the PureFFT-GPU
# plan — the GPU twin of src/abstractfft.jl's "force the PureFFT path even when FFTW.jl is loaded".
PureFFT.plan_pfft(x::GPUArraysCore.AbstractGPUArray{<:Complex}, region = 1;
                  inplace::Bool = false, inverse::Bool = false) =
    _pure_ka_plan_fft(x, region; inplace, inverse)

Base.size(p::KAPlanWrapper) = (p.n,)
AbstractFFTs.fftdims(p::KAPlanWrapper) = p.region

# Dispatches on the plan type (KAPlanWrapper), not on `x`, so — like src/abstractfft.jl's
# PureFFTPlanWrapper — these are generic over `x`; no AbstractGPUArray gate needed (or wanted: it
# would block CPU-backend testing with plain Arrays, and there's no dispatch ambiguity to avoid
# since `p`'s static type already disambiguates from the CPU wrapper).
function Base.:*(p::KAPlanWrapper, x::AbstractArray)
    size(x, 1) == p.n || throw(DimensionMismatch("plan length $(p.n) ≠ input dim-1 size $(size(x, 1))"))
    y = p.inplace ? x : copy(x)
    PureFFT.apply_unnormalized!(p.inner, y)
    return y
end

function LinearAlgebra.mul!(y::AbstractArray, p::KAPlanWrapper, x::AbstractArray)
    size(x, 1) == p.n || throw(DimensionMismatch("plan length $(p.n) ≠ input dim-1 size $(size(x, 1))"))
    copyto!(y, x)
    PureFFT.apply_unnormalized!(p.inner, y)
    return y
end

# Inverse: AbstractFFTs wraps in a ScaledPlan, so we return the opposite-direction (unnormalized)
# plan scaled by 1/N. inv(forward)=ifft=(1/N)·bfft; inv(bfft)=(1/N)·fft. Dispatches on the inner
# plan's type so it stays generic over which GPU plan family built `p` (KAPlan vs KATwoPassPlan)
# without duplicating the wrapper itself.
_ka_rebuild_inverse(inner::KAPlan, ::Type{RT}, n) where {RT} =
    KAPlan(inner.backend, RT, n; inverse = !inner.inverse)
_ka_rebuild_inverse(inner::KATwoPassPlan, ::Type{RT}, n) where {RT} =
    KATwoPassPlan(inner.backend, RT, n, inner.nbatch; inverse = !inner.inverse)
# Native (escape-hatch) plans rebuild through the parent-package seam — this ext never names
# the other extension's types.
_ka_rebuild_inverse(inner, ::Type{RT}, n) where {RT} = _gpu_native_rebuild(inner)

function AbstractFFTs.plan_inv(p::KAPlanWrapper{T}) where {T}
    invinner = _ka_rebuild_inverse(p.inner, real(T), p.n)
    invwrap = KAPlanWrapper{T, typeof(invinner)}(invinner, p.n, p.region, p.inplace)
    return AbstractFFTs.ScaledPlan(invwrap, AbstractFFTs.normalization(real(T), (p.n,), p.region))
end
