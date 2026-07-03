# PureFFTCUDAExt: the spec-sanctioned escape-hatch extension (design §6: "escape-hatch native
# kernels go in a separate CUDA.jl-keyed extension"). Provides the native FFT kernel family
# (F32, n = 256..16384: warp-shuffle lane FFTs at 256..2048, register-FFT32 EPT32 above)
# that the portable KA kernels cannot express — KernelAbstractions has no subgroup/warp-shuffle
# API and no register-count control (the measured gap: shared-exchange KA kernels plateau at
# 0.54-0.72× cuFFT on Ada; this family reaches 0.84-0.99×; see port/gpu_poc/RESULTS.md
# and the planned KA upstream PR). Hooks into PureFFTKAExt's plan routing via the parent-package
# seam `PureFFT._gpu_native_plan` — loading order between the two extensions doesn't matter.
module PureFFTGPUCUDAExt

using CUDA
import PureFFT
import PureFFTGPU

include("shuffle_kernels.jl")
include("rs_kernels.jl")

# ---- plan glue -----------------------------------------------------------------------------------
# CuShufflePlan implements the AbstractFFTPlan contract (src/contracts.jl); no per-call scratch
# (alloc_scratch inherits the generic `nothing`). PureFFTKAExt's KAPlanWrapper wraps it like any
# other inner GPU plan.
struct CuShufflePlan{K} <: PureFFT.AbstractFFTPlan{Float32}
    n::Int
    inverse::Bool
    k::K
end
CuShufflePlan(n::Int; inverse::Bool = false) = (k = ShuffleFFTW(n; inverse);
    CuShufflePlan{typeof(k)}(n, inverse, k))

PureFFT.plan_length(p::CuShufflePlan)::Int = p.n
PureFFT.plan_inverse(p::CuShufflePlan)::Bool = p.inverse

# Vector and matrix methods kept separate: a single AbstractVecOrMat method would be ambiguous
# against src/threads.jl's generic (::AbstractFFTPlan, ::AbstractVector, ::Nothing) fallback
# (the same real ambiguity detect_ambiguities caught for KATwoPassPlan in B5 review).
function _cushuffle_apply!(p::CuShufflePlan, x)
    length(x) % p.n == 0 ||
        throw(DimensionMismatch("input length not a multiple of plan length $(p.n)"))
    p.k(vec(x))                                  # stream-ordered async (spec §3.2 as amended)
    return x
end
PureFFT.apply_unnormalized!(p::CuShufflePlan, x::AbstractVector{ComplexF32}, ::Nothing) =
    _cushuffle_apply!(p, x)
PureFFT.apply_unnormalized!(p::CuShufflePlan, x::AbstractMatrix{ComplexF32}, ::Nothing) =
    _cushuffle_apply!(p, x)
PureFFT.apply_unnormalized!(p::CuShufflePlan, x::AbstractArray) =
    PureFFT.apply_unnormalized!(p, x, nothing)

# The routing seam: PureFFTKAExt consults this before its own kernel selection. F32-only (the
# shuffle kernels are ComplexF32; F64 already ships at 0.80-1.19× via the KA path).
PureFFTGPU._gpu_native_plan(::CUDA.CUDABackend, ::Type{Float32}, n::Int, nbatch::Int, inverse::Bool) =
    n in (256, 512, 1024, 2048, 4096, 8192, 16384) ? CuShufflePlan(n; inverse) :
    (1 << 18) <= n <= (1 << 22) ? CuLargePlan(n, nbatch; inverse) : nothing

# Inverse rebuild for AbstractFFTs.plan_inv (PureFFTKAExt's _ka_rebuild_inverse forwards here).
PureFFTGPU._gpu_native_rebuild(p::CuShufflePlan) = CuShufflePlan(p.n; inverse = !p.inverse)
PureFFTGPU._gpu_native_rebuild(p::CuLargePlan) = CuLargePlan(p.n, p.nbatch; inverse = !p.inverse)

end # module
