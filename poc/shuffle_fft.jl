# HATCH PROTOTYPE (user-approved 2026-07-03): native shuffle-based FFT, n = 1024 = 32×32.
# Evidence: attribution probe (RESULTS.md) — shared-scatter bank conflicts cost ~1.45×; shuffle
# skeleton = the streaming ceiling (874 GB/s = cuFFT). Structure:
#   load (coalesced, thread t = l + 32w holds column c = w + 8p, p = 0..3, register slots)
#   FFT-32 over lanes l          — 5 radix-2 DIF shuffle stages, bit-reversed output order
#   twiddle ω1024^{kl·c}         — four-step twiddle (kl = bit-reversed lane index)
#   shared transpose (l,c)→(c,kl) — the ONE shared round-trip, warp-contiguous, conflict-free
#   FFT-32 over c                — 5 more shuffle stages, bit-reversed output order
#   store (coalesced; both bit-reversals + the four-step transpose are folded into index math)
# Output check: y[k] for k = kc + 32·kl vs CPU PureFFT golden decides all ordering conventions.
using CUDA, Printf

# lane-FFT twiddle table: stage m ∈ (16,8,4,2,1), DIF: pair (i, i+m) in a 2m-block gets
# ω_{2m}^{i mod m} on the difference. Per (stage, lane) → flat [5×32] table, ± via inverse flag.
function lanefft_twiddles(::Type{T}; inverse::Bool = false) where {T}
    s = inverse ? 2.0 : -2.0
    wre = Vector{T}(undef, 5 * 32); wim = Vector{T}(undef, 5 * 32)
    for (si, m) in enumerate((16, 8, 4, 2, 1)), l in 0:31
        e = (l % m) / (2m)                     # exponent of ω_{2m}^{l mod m} as a fraction of 2π
        w = cispi(s * e)
        wre[(si - 1) * 32 + l + 1] = T(real(w))
        wim[(si - 1) * 32 + l + 1] = T(imag(w))
    end
    (wre, wim)
end

# four-step twiddle ω1024^{j·c} (j = natural lane-FFT output index, c = column), plus flat layout
function midtwiddles(::Type{T}; inverse::Bool = false) where {T}
    s = inverse ? 2.0 : -2.0
    wre = Vector{T}(undef, 1024); wim = Vector{T}(undef, 1024)
    for j in 0:31, c in 0:31
        w = cispi(s * j * c / 1024)            # ω1024^{j·c} (cispi is e^{iπx}: x = ±2jc/1024)
        wre[j * 32 + c + 1] = T(real(w))
        wim[j * 32 + c + 1] = T(imag(w))
    end
    (wre, wim)
end

const _BITREV5 = UInt8[reverse(digits(l, base = 2, pad = 5)) |> d -> sum(d[i] << (i - 1) for i in 1:5) for l in 0:31]

@inline function _lstage(r1, i1, r2, i2, r3, i3, r4, i4, l::Int32, lwre, lwim, si::Int32, m::Int32)
    @inbounds begin
        wr = lwre[si * 32 + l + 1]; wi = lwim[si * 32 + l + 1]
        hi = (l & m) != Int32(0)
        o1 = shfl_xor_sync(0xffffffff, r1, m); p1 = shfl_xor_sync(0xffffffff, i1, m)
        o2 = shfl_xor_sync(0xffffffff, r2, m); p2 = shfl_xor_sync(0xffffffff, i2, m)
        o3 = shfl_xor_sync(0xffffffff, r3, m); p3 = shfl_xor_sync(0xffffffff, i3, m)
        o4 = shfl_xor_sync(0xffffffff, r4, m); p4 = shfl_xor_sync(0xffffffff, i4, m)
        a1 = hi ? (o1 - r1) : (r1 + o1); b1 = hi ? (p1 - i1) : (i1 + p1)
        a2 = hi ? (o2 - r2) : (r2 + o2); b2 = hi ? (p2 - i2) : (i2 + p2)
        a3 = hi ? (o3 - r3) : (r3 + o3); b3 = hi ? (p3 - i3) : (i3 + p3)
        a4 = hi ? (o4 - r4) : (r4 + o4); b4 = hi ? (p4 - i4) : (i4 + p4)
        r1 = hi ? muladd(a1, wr, -(b1 * wi)) : a1; i1 = hi ? muladd(a1, wi, b1 * wr) : b1
        r2 = hi ? muladd(a2, wr, -(b2 * wi)) : a2; i2 = hi ? muladd(a2, wi, b2 * wr) : b2
        r3 = hi ? muladd(a3, wr, -(b3 * wi)) : a3; i3 = hi ? muladd(a3, wi, b3 * wr) : b3
        r4 = hi ? muladd(a4, wr, -(b4 * wi)) : a4; i4 = hi ? muladd(a4, wi, b4 * wr) : b4
        (r1, i1, r2, i2, r3, i3, r4, i4)
    end
end

@inline function _lanefft32(r1, i1, r2, i2, r3, i3, r4, i4, l::Int32, lwre, lwim)
    r1, i1, r2, i2, r3, i3, r4, i4 = _lstage(r1, i1, r2, i2, r3, i3, r4, i4, l, lwre, lwim, Int32(0), Int32(16))
    r1, i1, r2, i2, r3, i3, r4, i4 = _lstage(r1, i1, r2, i2, r3, i3, r4, i4, l, lwre, lwim, Int32(1), Int32(8))
    r1, i1, r2, i2, r3, i3, r4, i4 = _lstage(r1, i1, r2, i2, r3, i3, r4, i4, l, lwre, lwim, Int32(2), Int32(4))
    r1, i1, r2, i2, r3, i3, r4, i4 = _lstage(r1, i1, r2, i2, r3, i3, r4, i4, l, lwre, lwim, Int32(3), Int32(2))
    r1, i1, r2, i2, r3, i3, r4, i4 = _lstage(r1, i1, r2, i2, r3, i3, r4, i4, l, lwre, lwim, Int32(4), Int32(1))
    (r1, i1, r2, i2, r3, i3, r4, i4)
end

function shuffle_fft1024!(data, lwre, lwim, mwre, mwim, brev)
    # corrected composition (CPU-model-verified): FFT over c (slow) → ω^{l·ka} → FFT over l;
    # y[ka + 32·kb]. Three conflict-free shared transposes; every gather is sh[(w+8p)·33 + l].
    t = threadIdx().x
    blk = blockIdx().x
    l = (t - Int32(1)) % Int32(32)
    w = (t - Int32(1)) ÷ Int32(32)
    base = (blk - Int32(1)) * Int32(1024)
    sre = CuStaticSharedArray(Float32, 1056)
    sim = CuStaticSharedArray(Float32, 1056)
    @inbounds begin
        c1 = w; c2 = w + Int32(8); c3 = w + Int32(16); c4 = w + Int32(24)
        d1 = data[base + l + Int32(32) * c1 + 1]; d2 = data[base + l + Int32(32) * c2 + 1]
        d3 = data[base + l + Int32(32) * c3 + 1]; d4 = data[base + l + Int32(32) * c4 + 1]
        # T1: (row l, col c) → lanes carry c
        sre[l * Int32(33) + c1 + 1] = real(d1); sim[l * Int32(33) + c1 + 1] = imag(d1)
        sre[l * Int32(33) + c2 + 1] = real(d2); sim[l * Int32(33) + c2 + 1] = imag(d2)
        sre[l * Int32(33) + c3 + 1] = real(d3); sim[l * Int32(33) + c3 + 1] = imag(d3)
        sre[l * Int32(33) + c4 + 1] = real(d4); sim[l * Int32(33) + c4 + 1] = imag(d4)
        sync_threads()
        r1 = sre[c1 * Int32(33) + l + 1]; i1 = sim[c1 * Int32(33) + l + 1]
        r2 = sre[c2 * Int32(33) + l + 1]; i2 = sim[c2 * Int32(33) + l + 1]
        r3 = sre[c3 * Int32(33) + l + 1]; i3 = sim[c3 * Int32(33) + l + 1]
        r4 = sre[c4 * Int32(33) + l + 1]; i4 = sim[c4 * Int32(33) + l + 1]
        # FFT#1 over c (lanes); lane holds ka = brev(l); slots are rows l@ = w + 8p
        r1, i1, r2, i2, r3, i3, r4, i4 = _lanefft32(r1, i1, r2, i2, r3, i3, r4, i4, l, lwre, lwim)
        ka = Int32(brev[l + 1])
        # twiddle ω^{l@·ka} + T2: lanes will carry l
        w1r = mwre[ka * 32 + c1 + 1]; w1i = mwim[ka * 32 + c1 + 1]
        w2r = mwre[ka * 32 + c2 + 1]; w2i = mwim[ka * 32 + c2 + 1]
        w3r = mwre[ka * 32 + c3 + 1]; w3i = mwim[ka * 32 + c3 + 1]
        w4r = mwre[ka * 32 + c4 + 1]; w4i = mwim[ka * 32 + c4 + 1]
        sync_threads()
        sre[ka * Int32(33) + c1 + 1] = muladd(r1, w1r, -(i1 * w1i)); sim[ka * Int32(33) + c1 + 1] = muladd(r1, w1i, i1 * w1r)
        sre[ka * Int32(33) + c2 + 1] = muladd(r2, w2r, -(i2 * w2i)); sim[ka * Int32(33) + c2 + 1] = muladd(r2, w2i, i2 * w2r)
        sre[ka * Int32(33) + c3 + 1] = muladd(r3, w3r, -(i3 * w3i)); sim[ka * Int32(33) + c3 + 1] = muladd(r3, w3i, i3 * w3r)
        sre[ka * Int32(33) + c4 + 1] = muladd(r4, w4r, -(i4 * w4i)); sim[ka * Int32(33) + c4 + 1] = muladd(r4, w4i, i4 * w4r)
        sync_threads()
        r1 = sre[c1 * Int32(33) + l + 1]; i1 = sim[c1 * Int32(33) + l + 1]
        r2 = sre[c2 * Int32(33) + l + 1]; i2 = sim[c2 * Int32(33) + l + 1]
        r3 = sre[c3 * Int32(33) + l + 1]; i3 = sim[c3 * Int32(33) + l + 1]
        r4 = sre[c4 * Int32(33) + l + 1]; i4 = sim[c4 * Int32(33) + l + 1]
        # FFT#2 over l (lanes); lane holds kb = brev(l); slots are ka@ = w + 8p
        r1, i1, r2, i2, r3, i3, r4, i4 = _lanefft32(r1, i1, r2, i2, r3, i3, r4, i4, l, lwre, lwim)
        kb = Int32(brev[l + 1])
        sync_threads()
        # T3: y[ka + 32·kb] → coalesced store
        sre[kb * Int32(33) + c1 + 1] = r1; sim[kb * Int32(33) + c1 + 1] = i1
        sre[kb * Int32(33) + c2 + 1] = r2; sim[kb * Int32(33) + c2 + 1] = i2
        sre[kb * Int32(33) + c3 + 1] = r3; sim[kb * Int32(33) + c3 + 1] = i3
        sre[kb * Int32(33) + c4 + 1] = r4; sim[kb * Int32(33) + c4 + 1] = i4
        sync_threads()
        data[base + l + Int32(32) * c1 + 1] = complex(sre[c1 * Int32(33) + l + 1], sim[c1 * Int32(33) + l + 1])
        data[base + l + Int32(32) * c2 + 1] = complex(sre[c2 * Int32(33) + l + 1], sim[c2 * Int32(33) + l + 1])
        data[base + l + Int32(32) * c3 + 1] = complex(sre[c3 * Int32(33) + l + 1], sim[c3 * Int32(33) + l + 1])
        data[base + l + Int32(32) * c4 + 1] = complex(sre[c4 * Int32(33) + l + 1], sim[c4 * Int32(33) + l + 1])
    end
    nothing
end

struct ShuffleFFT1024{V, B}
    lwre::V; lwim::V; mwre::V; mwim::V
    brev::B
end
function ShuffleFFT1024(; inverse::Bool = false)
    lw = lanefft_twiddles(Float32; inverse)
    mw = midtwiddles(Float32; inverse)
    ShuffleFFT1024(CuArray(lw[1]), CuArray(lw[2]), CuArray(mw[1]), CuArray(mw[2]), CuArray(_BITREV5))
end
function (s::ShuffleFFT1024)(data)
    nb = length(data) ÷ 1024
    @cuda threads = 256 blocks = nb shuffle_fft1024!(data, s.lwre, s.lwim, s.mwre, s.mwim, s.brev)
    nothing
end

# ---- golden + bench ---------------------------------------------------------------------------
let
    include(joinpath(@__DIR__, "poc_common.jl"))
    k = ShuffleFFT1024()
    err = golden_check(x -> (k(vec(x)); CUDA.synchronize(); x), 1024, 64)
    @printf("shuffle_fft1024 golden rel-err: %.3e %s\n", err, err <= 1.0f-6 ? "✓" : "✗ FAIL")
    if err <= 1.0f-6
        using AbstractFFTs
        nb = 4096
        xd = CUDA.rand(ComplexF32, 1024, nb)
        pc = plan_fft!(similar(xd), 1)
        m, _ = time_median_ns(() -> k(vec(xd)); reps = 150)
        mc, _ = time_median_ns(() -> (pc * xd; nothing); reps = 150)
        bytes = 2 * 1024 * nb * 8
        @printf("shuffle %.0f ns (%.0f GB/s)  cuFFT %.0f ns  ratio %.3f\n", m, bytes / m, mc, mc / m)
        println("clock: ", clock_state())
    end
end
