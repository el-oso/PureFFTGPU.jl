# PureFFTGPU: the GPU backend companion package for PureFFT (pure-Julia GPU FFT — KernelAbstractions
# portable kernels + vendor-native escape hatches as weakdep extensions; NOT a cuFFT wrap).
# Loading this package alongside a vendor GPU stack (e.g. `using PureFFT, PureFFTGPU, CUDA`)
# extends PureFFT's own `plan_pfft` and the AbstractFFTs entry points for `AbstractGPUArray`,
# so the interface is EXACTLY PureFFT's — the array type routes CPU vs GPU.
#
# src layout (the former in-repo PureFFTKAExt, split out at GPU arc 1 B7):
#   stockham.jl    — the portable KA kernel set (single-kernel n ≤ 4096-class)
#   fourstep.jl    — transpose-based four-step (reference; provides fourstep_twiddles/2 + transpose)
#   strided_fft.jl — 2-pass strided-FFT large-n path (TwoPassKit)
#   plan.jl        — KAPlan/KATwoPassPlan + the AbstractFFTs seam for AbstractGPUArray
# ext/PureFFTGPUCUDAExt — CUDA.jl-keyed native kernels (warp-shuffle + register-FFT32 families,
#   register-strided large-n) that KA cannot express; consulted first via _gpu_native_plan.
module PureFFTGPU

using PureFFT, KernelAbstractions, GPUArraysCore, AbstractFFTs, LinearAlgebra

# Native-kernel seam: the vendor extensions override these for their backend. Consulted before
# the portable KA kernel selection in plan.jl (loading order between extensions is irrelevant).
_gpu_native_plan(backend, ::Type, n::Int, nbatch::Int, inverse::Bool) = nothing
_gpu_native_rebuild(plan) =
    error("no native GPU rebuild for $(typeof(plan)) — vendor extension not loaded?")

include("stockham.jl")
include("fourstep.jl")
include("strided_fft.jl")
include("plan.jl")

end
