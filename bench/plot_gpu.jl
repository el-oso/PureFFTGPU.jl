# GPU speedup PLOT — regenerated from SAVED data (Task B5).
#
# Reads bench/results/gpu.json (written by bench/run_gpu.jl) and saves
#   bench/results/gpu_ratio.png
# ratio = median(cuFFT) / median(PureFFT-GPU) vs log2(n), one line per (T, series) combo (4 total:
# F32/F64 x single/batched). >1 means PureFFT-GPU is FASTER than cuFFT. Ribbon = central-68% spread
# propagated from both samples (same construction as bench/plot_mt.jl). Does NOT re-run the
# benchmarks — capture fresh data with bench/run_gpu.jl first.
#
#   julia --project=bench bench/plot_gpu.jl
#
# bench env needs: Plots, JSON.

using Plots, Statistics
import JSON

const RESULTS = joinpath(@__DIR__, "results", "gpu.json")
isfile(RESULTS) || error("no saved datapoints at $RESULTS — run `bench/run_gpu.jl` first.")
const DATA = JSON.parsefile(RESULTS)
const META = DATA["meta"]
const RECORDS = DATA["records"]

relspread(t) = (quantile(t, 0.84) - quantile(t, 0.16)) / 2 / median(t)
rerr(r, s1, sk) = r * sqrt(s1^2 + sk^2)

# (T, series) -> [(log2(n), ratio, err), ...]
series_points = Dict{Tuple{String, String}, Vector{NTuple{3, Float64}}}()
for r in RECORDS
    get(r, "skipped", false) && continue
    T = r["T"]; series = r["series"]; l2n = log2(Float64(r["n"]))
    pure = Float64.(r["purefft_ns"]); cuf = Float64.(r["cufft_ns"])
    mp = median(pure); mc = median(cuf)
    ratio = mc / mp
    err = rerr(ratio, relspread(pure), relspread(cuf))
    push!(get!(series_points, (T, series), NTuple{3, Float64}[]), (l2n, ratio, err))
end

p = plot(;
    xlabel = "log2(n)",
    ylabel = "ratio  (median cuFFT / median PureFFT-GPU, >1 = PureFFT faster)",
    title = "PureFFT-GPU vs cuFFT\n($(get(META, "gpu", "?")), $(get(META, "clock_mhz", "?")) MHz locked)",
    xticks = 8:22, legend = :topright, size = (900, 550), dpi = 150, margin = 5Plots.mm,
)
hline!(p, [0.8]; label = "arc-1 gate (0.8x)", color = :orange, linewidth = 2, linestyle = :dash)
hline!(p, [0.96]; label = "endgame (0.96x)", color = :green, linewidth = 2, linestyle = :dash)
hline!(p, [1.0]; label = "parity (1.0x)", color = :gray, linewidth = 1, linestyle = :dot)

style = Dict(
    ("F32", "single") => (:solid, :circle),
    ("F32", "batched") => (:solid, :square),
    ("F64", "single") => (:dash, :circle),
    ("F64", "batched") => (:dash, :square),
)

for key in sort!(collect(keys(series_points)))
    pts = sort!(series_points[key], by = first)
    ns = [pt[1] for pt in pts]
    ratios = [pt[2] for pt in pts]
    errs = [pt[3] for pt in pts]
    ls, mk = style[key]
    T, series = key
    plot!(p, ns, ratios; ribbon = errs, fillalpha = 0.15, label = "$T $series",
        linewidth = 2, linestyle = ls, marker = mk, markersize = 4)
end

outdir = joinpath(@__DIR__, "results")
mkpath(outdir)
out = joinpath(outdir, "gpu_ratio.png")
savefig(p, out)
println("Saved: $out")

# Gate check: F32 median cuFFT/PureFFT-GPU >= 0.8 at every gated size (pow2 sweep, single + batched).
# F64 is implemented + reported, NOT gated (spec §1).
function gate_check(series_points)
    ok = true
    for (key, pts) in sort!(collect(series_points), by = first)
        T, series = key
        T == "F32" || continue
        for (l2n, ratio, _) in sort!(pts, by = first)
            flag = ratio >= 0.8 ? "OK" : "FAIL"
            flag == "FAIL" && (ok = false)
            println("  F32 $series  n=$(2^Int(l2n))  ratio=$(round(ratio, digits = 3))  $flag")
        end
    end
    return ok
end

println("\nGate check (F32 cuFFT/PureFFT-GPU >= 0.8x at every size, single + batched):")
gate_ok = gate_check(series_points)
println(gate_ok ? "\nGate: PASS" : "\nGate: FAIL — see above")
