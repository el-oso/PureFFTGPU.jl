# 8×4×32 shuffle kernel (RESULTS.md "NEXT KERNEL"; CPU contract model_8x4x32.jl, 1.1e-15 both
# directions). n = 1024, 128 threads × 8 values, pos = l + 32w + 128p:
#   coalesced load (p in registers) → FFT8 over p → ω32^{w·ka} → shared re-slot 1 →
#   DFT4 over w → ω1024^{l·(ka+8kw)} → FFT32 over l (5 DIF shuffle stages) → shared re-slot 2 →
#   coalesced store y[ka + 8kw + 32kl].
# Cost: 5 shuffle-stages/element + 2 shared RTs (prototype shuffle_fft.jl: 10 + 3).
using CUDA, Printf

# ---- twiddle tables (direction baked in) --------------------------------------------------------
# lane-FFT stage twiddles, [5 stages × 32 lanes]: stage m ∈ (16,8,4,2,1), ω_{2m}^{l mod m}
function lanefft_twiddles(::Type{T}; inverse::Bool = false) where {T}
    s = inverse ? 2.0 : -2.0
    wre = Vector{T}(undef, 5 * 32); wim = Vector{T}(undef, 5 * 32)
    for (si, m) in enumerate((16, 8, 4, 2, 1)), l in 0:31
        w = cispi(s * (l % m) / (2m))
        wre[(si - 1) * 32 + l + 1] = T(real(w)); wim[(si - 1) * 32 + l + 1] = T(imag(w))
    end
    (wre, wim)
end

# ω32^{w·ka}, [w*8 + ka] — warp-uniform reads (broadcast)
function w32ka_twiddles(::Type{T}; inverse::Bool = false) where {T}
    s = inverse ? 2.0 : -2.0
    wre = Vector{T}(undef, 32); wim = Vector{T}(undef, 32)
    for w in 0:3, ka in 0:7
        wv = cispi(s * w * ka / 32)
        wre[w * 8 + ka + 1] = T(real(wv)); wim[w * 8 + ka + 1] = T(imag(wv))
    end
    (wre, wim)
end

# ω1024^{l·j}, j = ka + 8kw ∈ 0..31, layout [j*32 + l] — coalesced across lanes at fixed j
function mid_twiddles(::Type{T}; inverse::Bool = false) where {T}
    s = inverse ? 2.0 : -2.0
    wre = Vector{T}(undef, 1024); wim = Vector{T}(undef, 1024)
    for j in 0:31, l in 0:31
        w = cispi(s * l * j / 1024)
        wre[j * 32 + l + 1] = T(real(w)); wim[j * 32 + l + 1] = T(imag(w))
    end
    (wre, wim)
end

@inline _brev5(l::Int32) = ((l & Int32(1)) << 4) | ((l & Int32(2)) << 2) | (l & Int32(4)) |
                           ((l & Int32(8)) >> 2) | ((l & Int32(16)) >> 4)

@inline _cmul(xr, xi, wr, wi) = (muladd(xr, wr, -(xi * wi)), muladd(xr, wi, xi * wr))

# radix-4 butterfly, natural in/out (model fft4): returns (y0r,y0i, y1r,y1i, y2r,y2i, y3r,y3i)
@inline function _fft4(ar, ai, br, bi, cr, ci, dr, di, ::Val{FWD}) where {FWD}
    e0r = ar + cr; e0i = ai + ci; e1r = ar - cr; e1i = ai - ci
    o0r = br + dr; o0i = bi + di; o1r = br - dr; o1i = bi - di
    y1r = FWD ? (e1r + o1i) : (e1r - o1i); y1i = FWD ? (e1i - o1r) : (e1i + o1r)
    y3r = FWD ? (e1r - o1i) : (e1r + o1i); y3i = FWD ? (e1i + o1r) : (e1i - o1r)
    (e0r + o0r, e0i + o0i, y1r, y1i, e0r - o0r, e0i - o0i, y3r, y3i)
end

# radix-8 butterfly, natural in/out (model fft8): two _fft4 over even/odd + ω8 combine
@inline function _fft8(v1r, v1i, v2r, v2i, v3r, v3i, v4r, v4i,
                       v5r, v5i, v6r, v6i, v7r, v7i, v8r, v8i, fwd::Val{FWD}) where {FWD}
    e0r, e0i, e1r, e1i, e2r, e2i, e3r, e3i = _fft4(v1r, v1i, v3r, v3i, v5r, v5i, v7r, v7i, fwd)
    o0r, o0i, o1r, o1i, o2r, o2i, o3r, o3i = _fft4(v2r, v2i, v4r, v4i, v6r, v6i, v8r, v8i, fwd)
    c = 0.70710678118654752f0
    t1r = FWD ? c * (o1r + o1i) : c * (o1r - o1i)
    t1i = FWD ? c * (o1i - o1r) : c * (o1i + o1r)
    t2r = FWD ? o2i : -o2i
    t2i = FWD ? -o2r : o2r
    t3r = FWD ? c * (o3i - o3r) : -(c * (o3r + o3i))
    t3i = FWD ? -(c * (o3r + o3i)) : c * (o3r - o3i)
    (e0r + o0r, e0i + o0i, e1r + t1r, e1i + t1i, e2r + t2r, e2i + t2i, e3r + t3r, e3i + t3i,
     e0r - o0r, e0i - o0i, e1r - t1r, e1i - t1i, e2r - t2r, e2i - t2i, e3r - t3r, e3i - t3i)
end

# one DIF shuffle butterfly for one value (model lstage!, per register slot)
@inline function _ls(r, i, m::Int32, hi::Bool, wr, wi)
    o = shfl_xor_sync(0xffffffff, r, m); p = shfl_xor_sync(0xffffffff, i, m)
    a = hi ? (o - r) : (r + o); b = hi ? (p - i) : (i + p)
    (hi ? muladd(a, wr, -(b * wi)) : a, hi ? muladd(a, wi, b * wr) : b)
end

function shuffle843!(data, lwre, lwim, w32re, w32im, mwre, mwim, fwd::Val{FWD}) where {FWD}
    t = threadIdx().x - Int32(1)                 # 0..127
    blk = blockIdx().x
    l = t % Int32(32)
    w2 = t ÷ Int32(32)                           # warp = w in phase 1, ka-pair selector in phase 2
    base = (blk - Int32(1)) * Int32(1024)
    sre = CuStaticSharedArray(Float32, 1056)     # 32 rows × 33 (padded)
    sim = CuStaticSharedArray(Float32, 1056)
    @inbounds begin
        # coalesced load: p = 0..7 in registers
        d1 = data[base + t + 1];              d2 = data[base + t + Int32(128) + 1]
        d3 = data[base + t + Int32(256) + 1]; d4 = data[base + t + Int32(384) + 1]
        d5 = data[base + t + Int32(512) + 1]; d6 = data[base + t + Int32(640) + 1]
        d7 = data[base + t + Int32(768) + 1]; d8 = data[base + t + Int32(896) + 1]
        # FFT8 over p → slots = ka (natural)
        r1, i1, r2, i2, r3, i3, r4, i4, r5, i5, r6, i6, r7, i7, r8, i8 =
            _fft8(real(d1), imag(d1), real(d2), imag(d2), real(d3), imag(d3), real(d4), imag(d4),
                  real(d5), imag(d5), real(d6), imag(d6), real(d7), imag(d7), real(d8), imag(d8), fwd)
        # ω32^{w·ka} (ka = 0 is unity; warp-uniform table reads)
        wb = w2 * Int32(8)
        r2, i2 = _cmul(r2, i2, w32re[wb + 2], w32im[wb + 2])
        r3, i3 = _cmul(r3, i3, w32re[wb + 3], w32im[wb + 3])
        r4, i4 = _cmul(r4, i4, w32re[wb + 4], w32im[wb + 4])
        r5, i5 = _cmul(r5, i5, w32re[wb + 5], w32im[wb + 5])
        r6, i6 = _cmul(r6, i6, w32re[wb + 6], w32im[wb + 6])
        r7, i7 = _cmul(r7, i7, w32re[wb + 7], w32im[wb + 7])
        r8, i8 = _cmul(r8, i8, w32re[wb + 8], w32im[wb + 8])
        # exchange 1: write rows 8w+ka, cols l (conflict-free: fixed row across the warp)
        rb = wb * Int32(33) + l
        sre[rb + 1] = r1;              sim[rb + 1] = i1
        sre[rb + Int32(33) + 1] = r2;  sim[rb + Int32(33) + 1] = i2
        sre[rb + Int32(66) + 1] = r3;  sim[rb + Int32(66) + 1] = i3
        sre[rb + Int32(99) + 1] = r4;  sim[rb + Int32(99) + 1] = i4
        sre[rb + Int32(132) + 1] = r5; sim[rb + Int32(132) + 1] = i5
        sre[rb + Int32(165) + 1] = r6; sim[rb + Int32(165) + 1] = i6
        sre[rb + Int32(198) + 1] = r7; sim[rb + Int32(198) + 1] = i7
        sre[rb + Int32(231) + 1] = r8; sim[rb + Int32(231) + 1] = i8
        sync_threads()
        # read ka-pair {2w2, 2w2+1} across w = 0..3: row (8w + ka), col l
        ka0 = w2 + w2                            # 2w2
        a0 = ka0 * Int32(33) + l                 # w=0, d=0; +33 → d=1; +264 → next w
        b1r = sre[a0 + 1];             b1i = sim[a0 + 1]
        b2r = sre[a0 + Int32(264) + 1]; b2i = sim[a0 + Int32(264) + 1]
        b3r = sre[a0 + Int32(528) + 1]; b3i = sim[a0 + Int32(528) + 1]
        b4r = sre[a0 + Int32(792) + 1]; b4i = sim[a0 + Int32(792) + 1]
        c1r = sre[a0 + Int32(33) + 1];  c1i = sim[a0 + Int32(33) + 1]
        c2r = sre[a0 + Int32(297) + 1]; c2i = sim[a0 + Int32(297) + 1]
        c3r = sre[a0 + Int32(561) + 1]; c3i = sim[a0 + Int32(561) + 1]
        c4r = sre[a0 + Int32(825) + 1]; c4i = sim[a0 + Int32(825) + 1]
        # DFT4 over w (kw natural); slots 1-4 = (d=0, kw 0..3), slots 5-8 = (d=1, kw 0..3)
        r1, i1, r2, i2, r3, i3, r4, i4 = _fft4(b1r, b1i, b2r, b2i, b3r, b3i, b4r, b4i, fwd)
        r5, i5, r6, i6, r7, i7, r8, i8 = _fft4(c1r, c1i, c2r, c2i, c3r, c3i, c4r, c4i, fwd)
        # ω1024^{l·j}, j = ka + 8kw (warp-uniform j → coalesced [j*32 + l] reads); j=0 is unity
        m0 = ka0 * Int32(32) + l                 # j = ka0 + 8kw → addr ka0*32 + kw*256 + l
        if ka0 != Int32(0)                       # slot 1 (d=0, kw=0): j = 0 in warp 0 → unity
            r1, i1 = _cmul(r1, i1, mwre[m0 + 1], mwim[m0 + 1])
        end
        r2, i2 = _cmul(r2, i2, mwre[m0 + Int32(256) + 1], mwim[m0 + Int32(256) + 1])
        r3, i3 = _cmul(r3, i3, mwre[m0 + Int32(512) + 1], mwim[m0 + Int32(512) + 1])
        r4, i4 = _cmul(r4, i4, mwre[m0 + Int32(768) + 1], mwim[m0 + Int32(768) + 1])
        m1 = m0 + Int32(32)                      # j = ka0 + 1 + 8kw
        r5, i5 = _cmul(r5, i5, mwre[m1 + 1], mwim[m1 + 1])
        r6, i6 = _cmul(r6, i6, mwre[m1 + Int32(256) + 1], mwim[m1 + Int32(256) + 1])
        r7, i7 = _cmul(r7, i7, mwre[m1 + Int32(512) + 1], mwim[m1 + Int32(512) + 1])
        r8, i8 = _cmul(r8, i8, mwre[m1 + Int32(768) + 1], mwim[m1 + Int32(768) + 1])
        # FFT32 over l: 5 DIF shuffle stages on all 8 slots; lane l ends holding kl = brev5(l)
        hi16 = (l & Int32(16)) != Int32(0); wr = lwre[l + 1]; wi = lwim[l + 1]
        r1, i1 = _ls(r1, i1, Int32(16), hi16, wr, wi); r2, i2 = _ls(r2, i2, Int32(16), hi16, wr, wi)
        r3, i3 = _ls(r3, i3, Int32(16), hi16, wr, wi); r4, i4 = _ls(r4, i4, Int32(16), hi16, wr, wi)
        r5, i5 = _ls(r5, i5, Int32(16), hi16, wr, wi); r6, i6 = _ls(r6, i6, Int32(16), hi16, wr, wi)
        r7, i7 = _ls(r7, i7, Int32(16), hi16, wr, wi); r8, i8 = _ls(r8, i8, Int32(16), hi16, wr, wi)
        hi8 = (l & Int32(8)) != Int32(0); wr = lwre[l + Int32(32) + 1]; wi = lwim[l + Int32(32) + 1]
        r1, i1 = _ls(r1, i1, Int32(8), hi8, wr, wi); r2, i2 = _ls(r2, i2, Int32(8), hi8, wr, wi)
        r3, i3 = _ls(r3, i3, Int32(8), hi8, wr, wi); r4, i4 = _ls(r4, i4, Int32(8), hi8, wr, wi)
        r5, i5 = _ls(r5, i5, Int32(8), hi8, wr, wi); r6, i6 = _ls(r6, i6, Int32(8), hi8, wr, wi)
        r7, i7 = _ls(r7, i7, Int32(8), hi8, wr, wi); r8, i8 = _ls(r8, i8, Int32(8), hi8, wr, wi)
        hi4 = (l & Int32(4)) != Int32(0); wr = lwre[l + Int32(64) + 1]; wi = lwim[l + Int32(64) + 1]
        r1, i1 = _ls(r1, i1, Int32(4), hi4, wr, wi); r2, i2 = _ls(r2, i2, Int32(4), hi4, wr, wi)
        r3, i3 = _ls(r3, i3, Int32(4), hi4, wr, wi); r4, i4 = _ls(r4, i4, Int32(4), hi4, wr, wi)
        r5, i5 = _ls(r5, i5, Int32(4), hi4, wr, wi); r6, i6 = _ls(r6, i6, Int32(4), hi4, wr, wi)
        r7, i7 = _ls(r7, i7, Int32(4), hi4, wr, wi); r8, i8 = _ls(r8, i8, Int32(4), hi4, wr, wi)
        hi2 = (l & Int32(2)) != Int32(0); wr = lwre[l + Int32(96) + 1]; wi = lwim[l + Int32(96) + 1]
        r1, i1 = _ls(r1, i1, Int32(2), hi2, wr, wi); r2, i2 = _ls(r2, i2, Int32(2), hi2, wr, wi)
        r3, i3 = _ls(r3, i3, Int32(2), hi2, wr, wi); r4, i4 = _ls(r4, i4, Int32(2), hi2, wr, wi)
        r5, i5 = _ls(r5, i5, Int32(2), hi2, wr, wi); r6, i6 = _ls(r6, i6, Int32(2), hi2, wr, wi)
        r7, i7 = _ls(r7, i7, Int32(2), hi2, wr, wi); r8, i8 = _ls(r8, i8, Int32(2), hi2, wr, wi)
        hi1 = (l & Int32(1)) != Int32(0); wr = lwre[l + Int32(128) + 1]; wi = lwim[l + Int32(128) + 1]
        r1, i1 = _ls(r1, i1, Int32(1), hi1, wr, wi); r2, i2 = _ls(r2, i2, Int32(1), hi1, wr, wi)
        r3, i3 = _ls(r3, i3, Int32(1), hi1, wr, wi); r4, i4 = _ls(r4, i4, Int32(1), hi1, wr, wi)
        r5, i5 = _ls(r5, i5, Int32(1), hi1, wr, wi); r6, i6 = _ls(r6, i6, Int32(1), hi1, wr, wi)
        r7, i7 = _ls(r7, i7, Int32(1), hi1, wr, wi); r8, i8 = _ls(r8, i8, Int32(1), hi1, wr, wi)
        kl = _brev5(l)
        sync_threads()
        # exchange 2: write rows ka + 8kw = (2w2 + d) + 8kw, col kl (conflict-free: brev is a perm)
        e0 = ka0 * Int32(33) + kl                # d=0: rows ka0 + 8kw → +264 per kw
        sre[e0 + 1] = r1;              sim[e0 + 1] = i1
        sre[e0 + Int32(264) + 1] = r2; sim[e0 + Int32(264) + 1] = i2
        sre[e0 + Int32(528) + 1] = r3; sim[e0 + Int32(528) + 1] = i3
        sre[e0 + Int32(792) + 1] = r4; sim[e0 + Int32(792) + 1] = i4
        e1 = e0 + Int32(33)                      # d=1
        sre[e1 + 1] = r5;              sim[e1 + 1] = i5
        sre[e1 + Int32(264) + 1] = r6; sim[e1 + Int32(264) + 1] = i6
        sre[e1 + Int32(528) + 1] = r7; sim[e1 + Int32(528) + 1] = i7
        sre[e1 + Int32(792) + 1] = r8; sim[e1 + Int32(792) + 1] = i8
        sync_threads()
        # coalesced store: k = t + 128p → shared addr l*33 + (w2 + 4p)
        s0 = l * Int32(33) + w2
        data[base + t + 1]              = complex(sre[s0 + 1],            sim[s0 + 1])
        data[base + t + Int32(128) + 1] = complex(sre[s0 + Int32(4) + 1],  sim[s0 + Int32(4) + 1])
        data[base + t + Int32(256) + 1] = complex(sre[s0 + Int32(8) + 1],  sim[s0 + Int32(8) + 1])
        data[base + t + Int32(384) + 1] = complex(sre[s0 + Int32(12) + 1], sim[s0 + Int32(12) + 1])
        data[base + t + Int32(512) + 1] = complex(sre[s0 + Int32(16) + 1], sim[s0 + Int32(16) + 1])
        data[base + t + Int32(640) + 1] = complex(sre[s0 + Int32(20) + 1], sim[s0 + Int32(20) + 1])
        data[base + t + Int32(768) + 1] = complex(sre[s0 + Int32(24) + 1], sim[s0 + Int32(24) + 1])
        data[base + t + Int32(896) + 1] = complex(sre[s0 + Int32(28) + 1], sim[s0 + Int32(28) + 1])
    end
    nothing
end

struct Shuffle843{V}
    lwre::V; lwim::V; w32re::V; w32im::V; mwre::V; mwim::V
    fwd::Bool
end
function Shuffle843(; inverse::Bool = false)
    lw = lanefft_twiddles(Float32; inverse)
    ww = w32ka_twiddles(Float32; inverse)
    mw = mid_twiddles(Float32; inverse)
    Shuffle843(CuArray(lw[1]), CuArray(lw[2]), CuArray(ww[1]), CuArray(ww[2]),
               CuArray(mw[1]), CuArray(mw[2]), !inverse)
end
function (s::Shuffle843)(data)
    nb = length(data) ÷ 1024
    if s.fwd
        @cuda threads = 128 blocks = nb shuffle843!(data, s.lwre, s.lwim, s.w32re, s.w32im,
                                                    s.mwre, s.mwim, Val(true))
    else
        @cuda threads = 128 blocks = nb shuffle843!(data, s.lwre, s.lwim, s.w32re, s.w32im,
                                                    s.mwre, s.mwim, Val(false))
    end
    nothing
end

# ---- golden + bench -----------------------------------------------------------------------------
let
    include(joinpath(@__DIR__, "poc_common.jl"))
    k = Shuffle843()
    err = golden_check(x -> (k(vec(x)); CUDA.synchronize(); x), 1024, 64)
    @printf("shuffle843 golden rel-err: %.3e %s\n", err, err <= 1.0f-6 ? "✓" : "✗ FAIL")
    # inverse: ifft(fft(x)) == 1024·x
    ki = Shuffle843(inverse = true)
    xr = CUDA.rand(ComplexF32, 1024); x0 = Array(xr)
    k(xr); ki(xr)
    einv = maximum(abs.(Array(xr) ./ 1024.0f0 .- x0)) / maximum(abs.(x0))
    @printf("shuffle843 inverse roundtrip: %.3e %s\n", einv, einv <= 1.0f-6 ? "✓" : "✗ FAIL")
    if err <= 1.0f-6
        using AbstractFFTs
        nb = 4096
        xd = CUDA.rand(ComplexF32, 1024, nb)
        pc = plan_fft!(similar(xd), 1)
        m, _ = time_median_ns(() -> k(vec(xd)); reps = 150)
        mc, _ = time_median_ns(() -> (pc * xd; nothing); reps = 150)
        bytes = 2 * 1024 * nb * 8
        @printf("shuffle843 %.0f ns (%.0f GB/s)  cuFFT %.0f ns  ratio %.3f\n", m, bytes / m, mc, mc / m)
        println("clock: ", clock_state())
    end
end
