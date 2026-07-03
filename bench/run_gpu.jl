# GPU bench RUNNER (Task B5) — PureFFT-GPU vs cuFFT, through the PUBLIC surface a user actually
# gets: `plan_fft(x::CuArray, 1); p * x` disambiguated per-backend (see below), NOT internal kernel
# objects (poc_common.jl/run_poc.jl measured that; this measures the shipped plan seam).
#
# Measures ONCE and saves every sample to bench/results/gpu.json; bench/plot_gpu.jl reads that JSON
# (never re-runs — re-running is noisy). Mirrors bench/run_mt.jl's runner->JSON->plotter split.
#
#   julia --project=bench bench/run_gpu.jl [--expect-clock=1155]
#
# DISAMBIGUATION NOTE: `AbstractFFTs.plan_fft(x::CuArray, 1)` does NOT reach PureFFT — CUDA.jl
# defines `plan_fft(X::DenseCuArray{T,N}, region)` for `T<:cufftComplexes`, and that signature is
# strictly more specific than PureFFT's `AbstractGPUArray{<:Complex}` gate (ext/PureFFTKAExt/plan.jl),
# so ordinary dispatch always picks cuFFT once CUDA.jl is loaded (verified live on this card: `typeof(
# plan_fft(CuArray(...), 1))` is `cuFFT.CuFFTPlan`, not `PureFFTKAExt.KAPlanWrapper`). So: PureFFT-GPU
# is reached here via the extension directly (`KAExt._pure_ka_plan_fft`, the same ungated builder
# `AbstractFFTs.plan_fft` calls downstream of its gate — see test/ka_ext_tests.jl); cuFFT is reached
# via `CUDA.CUFFT.plan_fft!` by name. Both are unnormalized forward in-place C2C down dim 1 — apples
# to apples with PureFFT's `apply_unnormalized!` convention.
#
# CLOCK GUARD (hard requirement): refuses to write JSON unless `clocks.gr` reads the expected value
# BEFORE and AFTER a ~2s GPU warm load (a "locked" clock can still drift under load — see
# port/gpu_poc/HARDWARE.md and the amd-pstate cpufreq-pin lesson this mirrors on the GPU side).
#
# Timing: device-synchronized in-place repeated applies (CUDA.@elapsed blocking=true), warmup call
# excluded, ALL rep times (ns) stored — no copy-subtract between reps (FP throughput is identical as
# data drifts toward Inf/NaN; see CLAUDE.md benchmark methodology, same rule ported from the CPU side).
#
# bench env needs: CUDA, AbstractFFTs, PureFFT, JSON, Statistics/Dates (stdlib).

using CUDA, AbstractFFTs, PureFFT, JSON, Dates, Statistics

const EXPECT_CLOCK = let
    i = findfirst(a -> startswith(a, "--expect-clock="), ARGS)
    isnothing(i) ? 1155 : parse(Int, split(ARGS[i], "=")[2])
end

const LOCK_CMD = """
    sudo nvidia-smi -pm 1
    sudo nvidia-smi -lgc $(EXPECT_CLOCK),$(EXPECT_CLOCK)
    nvidia-smi --query-gpu=clocks.gr,power.draw --format=csv -l 1   # verify it HOLDS under load
(see port/gpu_poc/HARDWARE.md)"""

gr_clock() = parse(Int, strip(read(`nvidia-smi --query-gpu=clocks.gr --format=csv,noheader,nounits`, String)))

# ~2s GPU load so a "locked" clock that actually drifts under load (the CPU-side pin-vs-lock trap,
# ported to the GPU) gets caught, not just an idle-clock false positive.
function warm_load!(; seconds::Float64 = 2.0)
    xd = CUDA.rand(ComplexF32, 2048, 2048)
    t0 = time()
    while time() - t0 < seconds
        CUDA.@sync xd .= xd .* 1.0001f0 .+ 0.0f0
    end
    CUDA.unsafe_free!(xd)
    nothing
end

function clock_guard()
    c_pre = gr_clock()
    warm_load!()
    c_post = gr_clock()
    if c_pre != EXPECT_CLOCK || c_post != EXPECT_CLOCK
        error("""
        GPU clock guard FAILED: pre-load=$(c_pre) MHz, post-load=$(c_post) MHz, expected $(EXPECT_CLOCK) MHz constant.
        Lock it first:
        $(LOCK_CMD)
        Refusing to write bench/results/gpu.json from an unlocked/drifting-clock run.
        """)
    end
    println("clock guard OK: $(c_pre) -> $(c_post) MHz (locked, held under a 2s load)")
    c_post
end

clock = clock_guard()

const KAExt = Base.get_extension(PureFFT, :PureFFTKAExt)
isnothing(KAExt) && error(
    "PureFFTKAExt did not load — CUDA.jl should transitively load its KernelAbstractions/" *
    "GPUArraysCore trigger deps; check `using CUDA` ran before this point.",
)

purefft_plan(x) = PureFFT.plan_pfft(x, 1; inplace = true)   # the public forcing entry (cuFFT claims plan_fft on CuArray)
cufft_plan(x) = CUDA.CUFFT.plan_fft!(x, 1)

# nbatch for the "batched" series: total working set >= ~32 MiB (spec: nbatch = max(2, 2^25 ÷ n ÷
# sizeof(Complex{T}))) — floors at 2 for the largest n so "batched" always differs from "single".
batched_nbatch(::Type{T}, n::Int) where {T} = max(2, (2^25) ÷ n ÷ sizeof(Complex{T}))

reps_for(n::Int) = n >= 2^20 ? 25 : 100

# Device timing: median + central-68% spread stored as raw samples (ns); plotter recomputes stats.
function time_ns(f!; reps::Int)
    f!(); CUDA.synchronize()                          # warmup (compile + first launch)
    ts = Vector{Float64}(undef, reps)
    for i in 1:reps
        ts[i] = 1e9 * CUDA.@elapsed blocking = true f!()
    end
    ts
end

label(::Type{ComplexF32}) = "F32"
label(::Type{ComplexF64}) = "F64"

records = Any[]

const GPU_NAME = strip(read(`nvidia-smi --query-gpu=name --format=csv,noheader`, String))
const GPU_DRIVER = strip(read(`nvidia-smi --query-gpu=driver_version --format=csv,noheader`, String))

println("GPU sweep  |  $GPU_NAME  |  $clock MHz\n")

for T in (ComplexF32, ComplexF64), n in (2 .^ (8:22))
    RT = real(T)
    for (series, nbatch) in (("single", 1), ("batched", batched_nbatch(RT, n)))
        rec = Dict{String, Any}(
            "T" => label(T), "n" => n, "series" => series, "nbatch" => nbatch,
        )
        try
            x = CuArray(randn(T, n, nbatch))
            pfp = purefft_plan(x)
            cfp = cufft_plan(x)
            f_pure() = (pfp * x; nothing)
            f_cuf() = (cfp * x; nothing)
            reps = reps_for(n)
            pure_ns = time_ns(f_pure; reps)
            cuf_ns = time_ns(f_cuf; reps)
            rec["purefft_ns"] = pure_ns
            rec["cufft_ns"] = cuf_ns
            rec["single_kernel"] = KAExt.supported_single_kernel(RT, n)
            CUDA.unsafe_free!(x)
            println("  $(label(T)) n=$n $series (nbatch=$nbatch): " *
                    "purefft=$(round(median(pure_ns)/1e3, digits=2))us  " *
                    "cufft=$(round(median(cuf_ns)/1e3, digits=2))us  " *
                    "ratio(cufft/purefft)=$(round(median(cuf_ns)/median(pure_ns), digits=3))")
        catch e
            e isa ArgumentError || rethrow()
            rec["skipped"] = true
            rec["reason"] = sprint(showerror, e)
            println("  $(label(T)) n=$n $series: SKIPPED ($(rec["reason"]))")
        end
        push!(records, rec)
        CUDA.reclaim()
    end
end

mkpath(joinpath(@__DIR__, "results"))
out = joinpath(@__DIR__, "results", "gpu.json")
open(out, "w") do io
    JSON.print(io, Dict(
        "meta" => Dict(
            "gpu" => GPU_NAME,
            "driver" => GPU_DRIVER,
            "clock_mhz" => clock,
            "date" => string(Dates.now()),
            "julia" => string(VERSION),
            "cuda_jl" => string(pkgversion(CUDA)),
            "purefft_jl" => string(pkgversion(PureFFT)),
        ),
        "records" => records,
    ))
end
println("\nSaved datapoints -> $out  ($(length(records)) records)")
println("Now regenerate plots from it:  julia --project=bench bench/plot_gpu.jl")
