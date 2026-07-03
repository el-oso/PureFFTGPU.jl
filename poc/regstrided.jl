# Register-strided row-FFT PoC (the v4 treatment of the two-pass strided kernel), L = 1024:
# tile = W=8 rows × 1024, 256 threads (one warp per row), values live in REGISTERS (EPT32);
# the 32 KB F32 plane serves only the r/i-split gather and ONE mid exchange. Per row:
# 1024 = 32(p) × 32(l): thread λ holds x[λ + 32p] → register FFT32 → ω1024^{λ·ka} (1024-entry
# table) → exchange (row-region slot ka·32 + (λ⊻ka)) → own-line read → register FFT32 →
# X[λ' + 32kl] stored coalesced (mode :T; k-contiguous 256 B chunks straight from registers).
# Golden vs the KA strided kernel's :T output. Model check inline (one row vs DFT).
using CUDA, KernelAbstractions, Printf, LinearAlgebra
const KA = KernelAbstractions
include(joinpath(@__DIR__, "..", "..", "ext", "PureFFTKAExt", "stockham.jl"))
include(joinpath(@__DIR__, "..", "..", "ext", "PureFFTKAExt", "fourstep.jl"))
include(joinpath(@__DIR__, "..", "..", "ext", "PureFFTKAExt", "strided_fft.jl"))
include(joinpath(@__DIR__, "poc_common.jl"))
# family helpers: _fft32/_fft16/_fft8/_fft4/_cmul/_twq
fam = split(read(joinpath(@__DIR__, "shuffle_family.jl"), String), "# ---- host wrapper")[1]
include_string(Main, fam)
mdl = split(read(joinpath(@__DIR__, "model_8x4x32.jl"), String), "let
")[1]
include_string(Main, mdl)

# ---- CPU model: one 1024 row through the 32(p)×32(l) two-register-FFT structure --------------
function model_row1024(x::Vector{ComplexF64}, s)
    fftref = [sum(x[q + 1] * cispi(2s * q * k / 1024) for q in 0:1023) for k in 0:1023]
    regs = [ComplexF64[x[λ + 32p + 1] for p in 0:31] for λ in 0:31]
    sh = Dict{Int, ComplexF64}()
    for λ in 0:31
        r = fft32(regs[λ + 1], s)
        for ka in 0:31
            a = ka * 32 + xor(λ, ka)
            @assert !haskey(sh, a)
            sh[a] = r[ka + 1] * cispi(2s * λ * ka / 1024)
        end
    end
    y = Vector{ComplexF64}(undef, 1024)
    for λ2 in 0:31
        vals = ComplexF64[sh[λ2 * 32 + xor(l, λ2)] for l in 0:31]
        r = fft32(vals, s)
        for kl in 0:31
            y[λ2 + 32kl + 1] = r[kl + 1]
        end
    end
    norm(y - fftref) / norm(fftref)
end
for s in (-1, 1)
    e = model_row1024(randn(ComplexF64, 1024), s)
    @printf("row1024 model s=%+d  %.2e %s\n", s, e, e <= 1e-13 ? "ok" : "FAIL")
end

# ---- device kernel: L=1024, W=8, mode :T ------------------------------------------------------
# gather: cooperative W-chunk loads (real→plane, imag held in loader regs, el-mapped), 4 syncs;
# exchange r/i-split, 4 syncs; direct coalesced stores from registers.
xn = ["x$(c)" for c in vcat('1':'9', 'A':'W')]
io = IOBuffer()
println(io, "function rsfft1024!(dst, src, lwre, lwim, fwd::Val{FWD}) where {FWD}")
println(io, "    t = threadIdx().x - Int32(1)")
println(io, "    λ = t % Int32(32)")
println(io, "    row = t ÷ Int32(32)")
println(io, "    gt = blockIdx().x - Int32(1)")
println(io, "    sh = CuStaticSharedArray(Float32, 8192)")
println(io, "    R = Int32(size(src, 1))")
println(io, "    rowtiles = R ÷ Int32(8)")
println(io, "    bat = gt ÷ rowtiles")
println(io, "    r0 = (gt % rowtiles) * Int32(8)")
println(io, "    @inbounds begin")
println(io, "        # gather: 32 W-chunk loads/thread; real → plane (el slot w·1024+i), imag held")
for e in 0:31
    println(io, "        c$(e + 1) = src[(r0 + (t + Int32($(256e))) % Int32(8)) + R * ((t + Int32($(256e))) ÷ Int32(8)) + R * Int32(1024) * bat + 1]")
end
for e in 0:31
    println(io, "        sh[((t + Int32($(256e))) % Int32(8)) * Int32(1024) + (t + Int32($(256e))) ÷ Int32(8) + 1] = real(c$(e + 1))")
end
println(io, "        sync_threads()")
println(io, "        rb = row * Int32(1024)")
for p in 0:31
    println(io, "        $(xn[p + 1])r = sh[rb + λ + Int32($(32p)) + 1]")
end
println(io, "        sync_threads()")
for e in 0:31
    println(io, "        sh[((t + Int32($(256e))) % Int32(8)) * Int32(1024) + (t + Int32($(256e))) ÷ Int32(8) + 1] = imag(c$(e + 1))")
end
println(io, "        sync_threads()")
for p in 0:31
    println(io, "        $(xn[p + 1])i = sh[rb + λ + Int32($(32p)) + 1]")
end
# register FFT32 over p (complex args)
for p in 0:31
    println(io, "        $(xn[p + 1]) = complex($(xn[p + 1])r, $(xn[p + 1])i)")
end
BK = ["a", "b", "c", "d"]
for (i, grp) in enumerate(Iterators.partition(0:31, 8))
    println(io, "        " * join(["$(BK[k ÷ 8 + 1])r$(k % 8 + 1), $(BK[k ÷ 8 + 1])i$(k % 8 + 1)" for k in grp], ", ") * (i == 4 ? " =" : ","))
end
println(io, "            _fft32(" * join(xn[1:16], ", ") * ",")
println(io, "                   " * join(xn[17:32], ", ") * ", fwd)")
println(io, "        # ω1024^{λ·ka} [ka·32 + λ] + exchange write (row-region ka·32 + (λ⊻ka))")
println(io, "        m0 = λ + 1")
for ka in 1:31
    bk = BK[ka ÷ 8 + 1]; sl = ka % 8 + 1
    println(io, "        $(bk)r$(sl), $(bk)i$(sl) = _cmul($(bk)r$(sl), $(bk)i$(sl), lwre[m0 + Int32($(32ka))], lwim[m0 + Int32($(32ka))])")
end
println(io, "        sync_threads()")
w2(v) = join([begin
    bk = BK[ka ÷ 8 + 1]; sl = ka % 8 + 1
    col = ka == 0 ? "λ" : "(λ ⊻ Int32($ka))"
    off = ka == 0 ? "" : " + Int32($(32ka))"
    "        sh[rb$(off) + $col + 1] = $(bk)$(v)$(sl)"
end for ka in 0:31], "\n")
println(io, w2("r"))
println(io, "        sync_threads()")
println(io, "        s0 = rb + λ * Int32(32)")
for l in 0:31
    col = l == 0 ? "λ" : "(λ ⊻ Int32($l))"
    println(io, "        gr$(l + 1) = sh[s0 - λ * Int32(32) + λ * Int32(32) + $(l == 0 ? "λ" : "(λ ⊻ Int32($l))") + 1]")
end
println(io, "        sync_threads()")
println(io, w2("i"))
println(io, "        sync_threads()")
for l in 0:31
    println(io, "        $(xn[l + 1]) = complex(gr$(l + 1), sh[s0 + $(l == 0 ? "λ" : "(λ ⊻ Int32($l))") + 1])")
end
for (i, grp) in enumerate(Iterators.partition(0:31, 8))
    println(io, "        " * join(["$(BK[k ÷ 8 + 1])r$(k % 8 + 1), $(BK[k ÷ 8 + 1])i$(k % 8 + 1)" for k in grp], ", ") * (i == 4 ? " =" : ","))
end
println(io, "            _fft32(" * join(xn[1:16], ", ") * ",")
println(io, "                   " * join(xn[17:32], ", ") * ", fwd)")
println(io, "        # mode :T store: dst[k + 1024·(r0+row)], k = λ + 32kl — coalesced from regs")
println(io, "        db = Int32(1024) * (r0 + row) + Int32(1024) * R * bat + λ")
for kl in 0:31
    bk = BK[kl ÷ 8 + 1]; sl = kl % 8 + 1
    off = kl == 0 ? "" : " + Int32($(32kl))"
    println(io, "        dst[db$(off) + 1] = complex($(bk)r$(sl), $(bk)i$(sl))")
end
println(io, "    end")
println(io, "    nothing")
ksrc = String(take!(io))
ksrc = replace(ksrc, "sh[s0 - λ * Int32(32) + λ * Int32(32) + " => "sh[s0 + ")
ksrc *= "\nend\n"
include_string(Main, ksrc)

# λ-twiddle table ω1024^{λ·ka} [ka·32 + λ]
function lam_twiddles(L; inverse = false)
    s = inverse ? 2.0 : -2.0
    wre = Vector{Float32}(undef, 32 * 32); wim = Vector{Float32}(undef, 32 * 32)
    for ka in 0:31, λ in 0:31
        w = cispi(s * λ * ka / L)
        wre[ka * 32 + λ + 1] = real(w); wim[ka * 32 + λ + 1] = imag(w)
    end
    (CuArray(wre), CuArray(wim))
end

L = 1024
T = Float32
R = max(L, 2^22 ÷ L); nb = max(1, 2^24 ÷ (R * L))
src = CuArray(randn(Complex{T}, R, L, nb)); dst = CuArray(zeros(Complex{T}, L, R, nb))
ref = CuArray(zeros(Complex{T}, L, R, nb))
w2t = stockham_twiddles(T, L); twf = fourstep_twiddles(T, R, L)
dw = (CuArray(w2t[1]), CuArray(w2t[2])); dt = (CuArray(twf[1]), CuArray(twf[2]))
pka! = strided_fft_kernel(CUDABackend(), T, L)
pka!(ref, src, dw[1], dw[2], dt[1], dt[2], dt[1], dt[2], Val(:T)); CUDA.synchronize()
lw = lam_twiddles(L)
k = @cuda launch = false maxregs = 128 rsfft1024!(dst, src, lw[1], lw[2], Val(true))
@printf("regs=%d local=%d blk/SM=%d\n", CUDA.registers(k), CUDA.memory(k).local,
        CUDA.active_blocks(k.fun, 256))
k(dst, src, lw[1], lw[2], Val(true); threads = 256, blocks = (R ÷ 8) * nb)
CUDA.synchronize()
err = maximum(abs.(Array(dst) .- Array(ref))) / maximum(abs.(Array(ref)))
bytes = 2 * length(src) * sizeof(Complex{T})
g = () -> (k(dst, src, lw[1], lw[2], Val(true); threads = 256, blocks = (R ÷ 8) * nb); nothing)
m, _ = time_median_ns(g; reps = 60)
mka, _ = time_median_ns(() -> pka!(ref, src, dw[1], dw[2], dt[1], dt[2], dt[1], dt[2], Val(:T)); reps = 60)
@printf("L=1024 regstrided :T  golden %.1e %s  %8.0f ns (%3.0f GB/s)  [KA :T %3.0f GB/s]\n",
        err, err <= 1.0f-5 ? "ok" : "FAIL", m, bytes / m, bytes / mka)
