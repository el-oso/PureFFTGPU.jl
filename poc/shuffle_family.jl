# 8×W×32 shuffle kernel family: n = 256W, W warps/transform ∈ {1,2,4,8} → n = 256..2048.
# Contract: model_8x4x32.jl `model_kernel_W` (1e-15 both directions, exchange-2 bank audit
# 1-way conflict-free). W=4 restates the committed shuffle843.jl milestone (0.842× on galen)
# on the shared helpers. Chain per transform:
#   coalesced load (p in regs) → FFT8 over p → ω_{8W}^{w·ka} → [exchange 1 (W>1)] →
#   DFT-W over w → ω_{256W}^{l·(ka+8kw)} → FFT32 over l (5 shuffle stages) → [exchange 2] → store
# Exchange-2 layouts: W=4,8 row·33+kl; W=2 row·34+kl; W=1 row·32+(kl⊻4·row) warp-private slices.
# Shared is ONE ComplexF32 plane (8-byte ops): measured +5% over two Float32 planes on the 4070.
using CUDA, AbstractFFTs, Printf

# ---- twiddle tables (direction baked in) --------------------------------------------------------
function lanefft_twiddles(::Type{T}; inverse::Bool = false) where {T}
    s = inverse ? 2.0 : -2.0
    wre = Vector{T}(undef, 5 * 32); wim = Vector{T}(undef, 5 * 32)
    for (si, m) in enumerate((16, 8, 4, 2, 1)), l in 0:31
        w = cispi(s * (l % m) / (2m))
        wre[(si - 1) * 32 + l + 1] = T(real(w)); wim[(si - 1) * 32 + l + 1] = T(imag(w))
    end
    (wre, wim)
end

function w_twiddles(::Type{T}, W::Int; inverse::Bool = false) where {T}   # ω_{8W}^{w·ka} [w*8+ka]
    s = inverse ? 2.0 : -2.0
    wre = Vector{T}(undef, 8W); wim = Vector{T}(undef, 8W)
    for w in 0:(W - 1), ka in 0:7
        wv = cispi(s * w * ka / (8W))
        wre[w * 8 + ka + 1] = T(real(wv)); wim[w * 8 + ka + 1] = T(imag(wv))
    end
    (wre, wim)
end

function mid_twiddles(::Type{T}, W::Int; inverse::Bool = false) where {T} # ω_{256W}^{l·j} [j*32+l]
    s = inverse ? 2.0 : -2.0
    wre = Vector{T}(undef, 256W); wim = Vector{T}(undef, 256W)
    for j in 0:(8W - 1), l in 0:31
        w = cispi(s * l * j / (256W))
        wre[j * 32 + l + 1] = T(real(w)); wim[j * 32 + l + 1] = T(imag(w))
    end
    (wre, wim)
end

# ---- shared device helpers ----------------------------------------------------------------------
function wka32_twiddles(::Type{T}, nw::Int; inverse::Bool = false) where {T} # ω_{32nw}^{w·ka} [w*32+ka]
    s = inverse ? 2.0 : -2.0
    wre = Vector{T}(undef, 32nw); wim = Vector{T}(undef, 32nw)
    for w in 0:(nw - 1), ka in 0:31
        wv = cispi(s * w * ka / (32nw))
        wre[w * 32 + ka + 1] = T(real(wv)); wim[w * 32 + ka + 1] = T(imag(wv))
    end
    (wre, wim)
end

@inline _brev5(l::Int32) = ((l & Int32(1)) << 4) | ((l & Int32(2)) << 2) | (l & Int32(4)) |
                           ((l & Int32(8)) >> 2) | ((l & Int32(16)) >> 4)

@inline _cmul(xr, xi, wr, wi) = (muladd(xr, wr, -(xi * wi)), muladd(xr, wi, xi * wr))

@inline function _fft4(ar, ai, br, bi, cr, ci, dr, di, ::Val{FWD}) where {FWD}
    e0r = ar + cr; e0i = ai + ci; e1r = ar - cr; e1i = ai - ci
    o0r = br + dr; o0i = bi + di; o1r = br - dr; o1i = bi - di
    y1r = FWD ? (e1r + o1i) : (e1r - o1i); y1i = FWD ? (e1i - o1r) : (e1i + o1r)
    y3r = FWD ? (e1r - o1i) : (e1r + o1i); y3i = FWD ? (e1i + o1r) : (e1i - o1r)
    (e0r + o0r, e0i + o0i, y1r, y1i, e0r - o0r, e0i - o0i, y3r, y3i)
end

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

@inline function _ls(r, i, m::Int32, hi::Bool, wr, wi)
    o = shfl_xor_sync(0xffffffff, r, m); p = shfl_xor_sync(0xffffffff, i, m)
    a = hi ? (o - r) : (r + o); b = hi ? (p - i) : (i + p)
    (hi ? muladd(a, wr, -(b * wi)) : a, hi ? muladd(a, wi, b * wr) : b)
end

# 5 DIF shuffle stages on 8 register slots; lane l ends holding kl = brev5(l)
@inline function _lanefft32x8(r1, i1, r2, i2, r3, i3, r4, i4,
                              r5, i5, r6, i6, r7, i7, r8, i8, l::Int32, lwre, lwim)
    @inbounds begin
        hi = (l & Int32(16)) != Int32(0); wr = lwre[l + 1]; wi = lwim[l + 1]
        r1, i1 = _ls(r1, i1, Int32(16), hi, wr, wi); r2, i2 = _ls(r2, i2, Int32(16), hi, wr, wi)
        r3, i3 = _ls(r3, i3, Int32(16), hi, wr, wi); r4, i4 = _ls(r4, i4, Int32(16), hi, wr, wi)
        r5, i5 = _ls(r5, i5, Int32(16), hi, wr, wi); r6, i6 = _ls(r6, i6, Int32(16), hi, wr, wi)
        r7, i7 = _ls(r7, i7, Int32(16), hi, wr, wi); r8, i8 = _ls(r8, i8, Int32(16), hi, wr, wi)
        hi = (l & Int32(8)) != Int32(0); wr = lwre[l + Int32(33)]; wi = lwim[l + Int32(33)]
        r1, i1 = _ls(r1, i1, Int32(8), hi, wr, wi); r2, i2 = _ls(r2, i2, Int32(8), hi, wr, wi)
        r3, i3 = _ls(r3, i3, Int32(8), hi, wr, wi); r4, i4 = _ls(r4, i4, Int32(8), hi, wr, wi)
        r5, i5 = _ls(r5, i5, Int32(8), hi, wr, wi); r6, i6 = _ls(r6, i6, Int32(8), hi, wr, wi)
        r7, i7 = _ls(r7, i7, Int32(8), hi, wr, wi); r8, i8 = _ls(r8, i8, Int32(8), hi, wr, wi)
        hi = (l & Int32(4)) != Int32(0); wr = lwre[l + Int32(65)]; wi = lwim[l + Int32(65)]
        r1, i1 = _ls(r1, i1, Int32(4), hi, wr, wi); r2, i2 = _ls(r2, i2, Int32(4), hi, wr, wi)
        r3, i3 = _ls(r3, i3, Int32(4), hi, wr, wi); r4, i4 = _ls(r4, i4, Int32(4), hi, wr, wi)
        r5, i5 = _ls(r5, i5, Int32(4), hi, wr, wi); r6, i6 = _ls(r6, i6, Int32(4), hi, wr, wi)
        r7, i7 = _ls(r7, i7, Int32(4), hi, wr, wi); r8, i8 = _ls(r8, i8, Int32(4), hi, wr, wi)
        hi = (l & Int32(2)) != Int32(0); wr = lwre[l + Int32(97)]; wi = lwim[l + Int32(97)]
        r1, i1 = _ls(r1, i1, Int32(2), hi, wr, wi); r2, i2 = _ls(r2, i2, Int32(2), hi, wr, wi)
        r3, i3 = _ls(r3, i3, Int32(2), hi, wr, wi); r4, i4 = _ls(r4, i4, Int32(2), hi, wr, wi)
        r5, i5 = _ls(r5, i5, Int32(2), hi, wr, wi); r6, i6 = _ls(r6, i6, Int32(2), hi, wr, wi)
        r7, i7 = _ls(r7, i7, Int32(2), hi, wr, wi); r8, i8 = _ls(r8, i8, Int32(2), hi, wr, wi)
        hi = (l & Int32(1)) != Int32(0); wr = lwre[l + Int32(129)]; wi = lwim[l + Int32(129)]
        r1, i1 = _ls(r1, i1, Int32(1), hi, wr, wi); r2, i2 = _ls(r2, i2, Int32(1), hi, wr, wi)
        r3, i3 = _ls(r3, i3, Int32(1), hi, wr, wi); r4, i4 = _ls(r4, i4, Int32(1), hi, wr, wi)
        r5, i5 = _ls(r5, i5, Int32(1), hi, wr, wi); r6, i6 = _ls(r6, i6, Int32(1), hi, wr, wi)
        r7, i7 = _ls(r7, i7, Int32(1), hi, wr, wi); r8, i8 = _ls(r8, i8, Int32(1), hi, wr, wi)
    end
    (r1, i1, r2, i2, r3, i3, r4, i4, r5, i5, r6, i6, r7, i7, r8, i8)
end

# ---- W = 1 (n = 256): one warp/transform, 4 transforms per 128-thread block, warp-sync only ------
function shuffle256!(data, lwre, lwim, mwre, mwim, fwd::Val{FWD}) where {FWD}
    t = threadIdx().x - Int32(1)
    l = t % Int32(32)
    warp = t ÷ Int32(32)
    base = ((blockIdx().x - Int32(1)) * Int32(4) + warp) * Int32(256)
    sh = CuStaticSharedArray(ComplexF32, 1024)   # 4 warp-private 256-slices
    so = warp * Int32(256)
    @inbounds begin
        d1 = data[base + l + 1];              d2 = data[base + l + Int32(32) + 1]
        d3 = data[base + l + Int32(64) + 1];  d4 = data[base + l + Int32(96) + 1]
        d5 = data[base + l + Int32(128) + 1]; d6 = data[base + l + Int32(160) + 1]
        d7 = data[base + l + Int32(192) + 1]; d8 = data[base + l + Int32(224) + 1]
        r1, i1, r2, i2, r3, i3, r4, i4, r5, i5, r6, i6, r7, i7, r8, i8 =
            _fft8(real(d1), imag(d1), real(d2), imag(d2), real(d3), imag(d3), real(d4), imag(d4),
                  real(d5), imag(d5), real(d6), imag(d6), real(d7), imag(d7), real(d8), imag(d8), fwd)
        # ω256^{l·ka} (ka = 0 unity); table [ka*32 + l], coalesced
        r2, i2 = _cmul(r2, i2, mwre[l + Int32(33)],  mwim[l + Int32(33)])
        r3, i3 = _cmul(r3, i3, mwre[l + Int32(65)],  mwim[l + Int32(65)])
        r4, i4 = _cmul(r4, i4, mwre[l + Int32(97)],  mwim[l + Int32(97)])
        r5, i5 = _cmul(r5, i5, mwre[l + Int32(129)], mwim[l + Int32(129)])
        r6, i6 = _cmul(r6, i6, mwre[l + Int32(161)], mwim[l + Int32(161)])
        r7, i7 = _cmul(r7, i7, mwre[l + Int32(193)], mwim[l + Int32(193)])
        r8, i8 = _cmul(r8, i8, mwre[l + Int32(225)], mwim[l + Int32(225)])
        r1, i1, r2, i2, r3, i3, r4, i4, r5, i5, r6, i6, r7, i7, r8, i8 =
            _lanefft32x8(r1, i1, r2, i2, r3, i3, r4, i4, r5, i5, r6, i6, r7, i7, r8, i8, l, lwre, lwim)
        kl = _brev5(l)
        # exchange: addr = ka·32 + (kl ⊻ 4ka), warp-private slice (XOR swizzle, conflict-free)
        sh[so + kl + 1] = complex(r1, i1)
        sh[so + Int32(32) + (kl ⊻ Int32(4)) + 1] = complex(r2, i2)
        sh[so + Int32(64) + (kl ⊻ Int32(8)) + 1] = complex(r3, i3)
        sh[so + Int32(96) + (kl ⊻ Int32(12)) + 1] = complex(r4, i4)
        sh[so + Int32(128) + (kl ⊻ Int32(16)) + 1] = complex(r5, i5)
        sh[so + Int32(160) + (kl ⊻ Int32(20)) + 1] = complex(r6, i6)
        sh[so + Int32(192) + (kl ⊻ Int32(24)) + 1] = complex(r7, i7)
        sh[so + Int32(224) + (kl ⊻ Int32(28)) + 1] = complex(r8, i8)
        sync_warp()
        # read k = l + 32p: r = l%8, kl = l÷8 + 4p → addr = (l%8)·32 + ((l÷8 + 4p) ⊻ 4(l%8))
        rr = l % Int32(8); q = l ÷ Int32(8)
        rb = so + rr * Int32(32); rx = Int32(4) * rr
        data[base + l + 1]              = sh[rb + (q ⊻ rx) + 1]
        data[base + l + Int32(32) + 1]  = sh[rb + ((q + Int32(4)) ⊻ rx) + 1]
        data[base + l + Int32(64) + 1]  = sh[rb + ((q + Int32(8)) ⊻ rx) + 1]
        data[base + l + Int32(96) + 1]  = sh[rb + ((q + Int32(12)) ⊻ rx) + 1]
        data[base + l + Int32(128) + 1] = sh[rb + ((q + Int32(16)) ⊻ rx) + 1]
        data[base + l + Int32(160) + 1] = sh[rb + ((q + Int32(20)) ⊻ rx) + 1]
        data[base + l + Int32(192) + 1] = sh[rb + ((q + Int32(24)) ⊻ rx) + 1]
        data[base + l + Int32(224) + 1] = sh[rb + ((q + Int32(28)) ⊻ rx) + 1]
    end
    nothing
end

# ---- W = 2 (n = 512): 64 threads, ka-quad {4w2+d}, DFT2 over w, exchange-2 stride 34 ------------
function shuffle512!(data, lwre, lwim, wtre, wtim, mwre, mwim, fwd::Val{FWD}) where {FWD}
    t = threadIdx().x - Int32(1)
    l = t % Int32(32)
    w2 = t ÷ Int32(32)
    base = (blockIdx().x - Int32(1)) * Int32(512)
    sh = CuStaticSharedArray(ComplexF32, 544)    # 16 rows × 34
    @inbounds begin
        d1 = data[base + t + 1];              d2 = data[base + t + Int32(64) + 1]
        d3 = data[base + t + Int32(128) + 1]; d4 = data[base + t + Int32(192) + 1]
        d5 = data[base + t + Int32(256) + 1]; d6 = data[base + t + Int32(320) + 1]
        d7 = data[base + t + Int32(384) + 1]; d8 = data[base + t + Int32(448) + 1]
        r1, i1, r2, i2, r3, i3, r4, i4, r5, i5, r6, i6, r7, i7, r8, i8 =
            _fft8(real(d1), imag(d1), real(d2), imag(d2), real(d3), imag(d3), real(d4), imag(d4),
                  real(d5), imag(d5), real(d6), imag(d6), real(d7), imag(d7), real(d8), imag(d8), fwd)
        wb = w2 * Int32(8)                       # ω16^{w·ka}
        r2, i2 = _cmul(r2, i2, wtre[wb + 2], wtim[wb + 2])
        r3, i3 = _cmul(r3, i3, wtre[wb + 3], wtim[wb + 3])
        r4, i4 = _cmul(r4, i4, wtre[wb + 4], wtim[wb + 4])
        r5, i5 = _cmul(r5, i5, wtre[wb + 5], wtim[wb + 5])
        r6, i6 = _cmul(r6, i6, wtre[wb + 6], wtim[wb + 6])
        r7, i7 = _cmul(r7, i7, wtre[wb + 7], wtim[wb + 7])
        r8, i8 = _cmul(r8, i8, wtre[wb + 8], wtim[wb + 8])
        # exchange 1: rows 8w2+ka (16 × 33 layout inside the 544 buffer)
        rb = wb * Int32(33) + l
        sh[rb + 1] = complex(r1, i1);              sh[rb + Int32(33) + 1] = complex(r2, i2)
        sh[rb + Int32(66) + 1] = complex(r3, i3);  sh[rb + Int32(99) + 1] = complex(r4, i4)
        sh[rb + Int32(132) + 1] = complex(r5, i5); sh[rb + Int32(165) + 1] = complex(r6, i6)
        sh[rb + Int32(198) + 1] = complex(r7, i7); sh[rb + Int32(231) + 1] = complex(r8, i8)
        sync_threads()
        # read ka = 4w2 + d (d = 0..3), w = 0..1 → rows (8w + ka); DFT2 per d, slot = 2d + kw
        ka0 = Int32(4) * w2
        a0 = ka0 * Int32(33) + l
        b0 = sh[a0 + 1];             b1 = sh[a0 + Int32(264) + 1]
        c0 = sh[a0 + Int32(33) + 1]; c1 = sh[a0 + Int32(297) + 1]
        e0 = sh[a0 + Int32(66) + 1]; e1 = sh[a0 + Int32(330) + 1]
        g0 = sh[a0 + Int32(99) + 1]; g1 = sh[a0 + Int32(363) + 1]
        r1 = real(b0) + real(b1); i1 = imag(b0) + imag(b1)               # d=0: kw=0,1
        r2 = real(b0) - real(b1); i2 = imag(b0) - imag(b1)
        r3 = real(c0) + real(c1); i3 = imag(c0) + imag(c1)               # d=1
        r4 = real(c0) - real(c1); i4 = imag(c0) - imag(c1)
        r5 = real(e0) + real(e1); i5 = imag(e0) + imag(e1)               # d=2
        r6 = real(e0) - real(e1); i6 = imag(e0) - imag(e1)
        r7 = real(g0) + real(g1); i7 = imag(g0) + imag(g1)               # d=3
        r8 = real(g0) - real(g1); i8 = imag(g0) - imag(g1)
        # ω512^{l·j}, j = ka + 8kw = 4w2 + d + 8kw; addr = j·32 + l
        m0 = ka0 * Int32(32) + l
        if ka0 != Int32(0)                       # slot 1: j = 4w2, unity in warp 0
            r1, i1 = _cmul(r1, i1, mwre[m0 + 1], mwim[m0 + 1])
        end
        r2, i2 = _cmul(r2, i2, mwre[m0 + Int32(256) + 1], mwim[m0 + Int32(256) + 1])
        r3, i3 = _cmul(r3, i3, mwre[m0 + Int32(32) + 1],  mwim[m0 + Int32(32) + 1])
        r4, i4 = _cmul(r4, i4, mwre[m0 + Int32(288) + 1], mwim[m0 + Int32(288) + 1])
        r5, i5 = _cmul(r5, i5, mwre[m0 + Int32(64) + 1],  mwim[m0 + Int32(64) + 1])
        r6, i6 = _cmul(r6, i6, mwre[m0 + Int32(320) + 1], mwim[m0 + Int32(320) + 1])
        r7, i7 = _cmul(r7, i7, mwre[m0 + Int32(96) + 1],  mwim[m0 + Int32(96) + 1])
        r8, i8 = _cmul(r8, i8, mwre[m0 + Int32(352) + 1], mwim[m0 + Int32(352) + 1])
        r1, i1, r2, i2, r3, i3, r4, i4, r5, i5, r6, i6, r7, i7, r8, i8 =
            _lanefft32x8(r1, i1, r2, i2, r3, i3, r4, i4, r5, i5, r6, i6, r7, i7, r8, i8, l, lwre, lwim)
        kl = _brev5(l)
        sync_threads()
        # exchange 2: row r = 4w2 + d + 8kw, addr = r·34 + kl
        x0 = ka0 * Int32(34) + kl
        sh[x0 + 1] = complex(r1, i1)                                      # d=0 kw=0: r = 4w2
        sh[x0 + Int32(272) + 1] = complex(r2, i2)                         # kw=1: +8·34
        sh[x0 + Int32(34) + 1] = complex(r3, i3)                          # d=1 kw=0
        sh[x0 + Int32(306) + 1] = complex(r4, i4)
        sh[x0 + Int32(68) + 1] = complex(r5, i5)                          # d=2
        sh[x0 + Int32(340) + 1] = complex(r6, i6)
        sh[x0 + Int32(102) + 1] = complex(r7, i7)                         # d=3
        sh[x0 + Int32(374) + 1] = complex(r8, i8)
        sync_threads()
        # read k = t + 64p: r = l%16, kl = l÷16 + 2w2 + 4p → addr = (l%16)·34 + l÷16 + 2w2 + 4p
        s0 = (l % Int32(16)) * Int32(34) + l ÷ Int32(16) + Int32(2) * w2
        data[base + t + 1]              = sh[s0 + 1]
        data[base + t + Int32(64) + 1]  = sh[s0 + Int32(4) + 1]
        data[base + t + Int32(128) + 1] = sh[s0 + Int32(8) + 1]
        data[base + t + Int32(192) + 1] = sh[s0 + Int32(12) + 1]
        data[base + t + Int32(256) + 1] = sh[s0 + Int32(16) + 1]
        data[base + t + Int32(320) + 1] = sh[s0 + Int32(20) + 1]
        data[base + t + Int32(384) + 1] = sh[s0 + Int32(24) + 1]
        data[base + t + Int32(448) + 1] = sh[s0 + Int32(28) + 1]
    end
    nothing
end

# ---- W = 4 (n = 1024): the shuffle843 milestone on shared helpers -------------------------------
function shuffle1024!(data, lwre, lwim, wtre, wtim, mwre, mwim, fwd::Val{FWD}) where {FWD}
    t = threadIdx().x - Int32(1)
    l = t % Int32(32)
    w2 = t ÷ Int32(32)
    base = (blockIdx().x - Int32(1)) * Int32(1024)
    sh = CuStaticSharedArray(ComplexF32, 1056)   # 32 rows × 33
    @inbounds begin
        d1 = data[base + t + 1];              d2 = data[base + t + Int32(128) + 1]
        d3 = data[base + t + Int32(256) + 1]; d4 = data[base + t + Int32(384) + 1]
        d5 = data[base + t + Int32(512) + 1]; d6 = data[base + t + Int32(640) + 1]
        d7 = data[base + t + Int32(768) + 1]; d8 = data[base + t + Int32(896) + 1]
        r1, i1, r2, i2, r3, i3, r4, i4, r5, i5, r6, i6, r7, i7, r8, i8 =
            _fft8(real(d1), imag(d1), real(d2), imag(d2), real(d3), imag(d3), real(d4), imag(d4),
                  real(d5), imag(d5), real(d6), imag(d6), real(d7), imag(d7), real(d8), imag(d8), fwd)
        wb = w2 * Int32(8)                       # ω32^{w·ka}
        r2, i2 = _cmul(r2, i2, wtre[wb + 2], wtim[wb + 2])
        r3, i3 = _cmul(r3, i3, wtre[wb + 3], wtim[wb + 3])
        r4, i4 = _cmul(r4, i4, wtre[wb + 4], wtim[wb + 4])
        r5, i5 = _cmul(r5, i5, wtre[wb + 5], wtim[wb + 5])
        r6, i6 = _cmul(r6, i6, wtre[wb + 6], wtim[wb + 6])
        r7, i7 = _cmul(r7, i7, wtre[wb + 7], wtim[wb + 7])
        r8, i8 = _cmul(r8, i8, wtre[wb + 8], wtim[wb + 8])
        rb = wb * Int32(33) + l                  # exchange 1: rows 8w2+ka
        sh[rb + 1] = complex(r1, i1);              sh[rb + Int32(33) + 1] = complex(r2, i2)
        sh[rb + Int32(66) + 1] = complex(r3, i3);  sh[rb + Int32(99) + 1] = complex(r4, i4)
        sh[rb + Int32(132) + 1] = complex(r5, i5); sh[rb + Int32(165) + 1] = complex(r6, i6)
        sh[rb + Int32(198) + 1] = complex(r7, i7); sh[rb + Int32(231) + 1] = complex(r8, i8)
        sync_threads()
        ka0 = w2 + w2                            # ka-pair {2w2, 2w2+1} across w = 0..3
        a0 = ka0 * Int32(33) + l
        b1 = sh[a0 + 1];              b2 = sh[a0 + Int32(264) + 1]
        b3 = sh[a0 + Int32(528) + 1]; b4 = sh[a0 + Int32(792) + 1]
        c1 = sh[a0 + Int32(33) + 1];  c2 = sh[a0 + Int32(297) + 1]
        c3 = sh[a0 + Int32(561) + 1]; c4 = sh[a0 + Int32(825) + 1]
        r1, i1, r2, i2, r3, i3, r4, i4 = _fft4(real(b1), imag(b1), real(b2), imag(b2),
                                               real(b3), imag(b3), real(b4), imag(b4), fwd)
        r5, i5, r6, i6, r7, i7, r8, i8 = _fft4(real(c1), imag(c1), real(c2), imag(c2),
                                               real(c3), imag(c3), real(c4), imag(c4), fwd)
        m0 = ka0 * Int32(32) + l                 # ω1024^{l·(ka+8kw)}
        if ka0 != Int32(0)
            r1, i1 = _cmul(r1, i1, mwre[m0 + 1], mwim[m0 + 1])
        end
        r2, i2 = _cmul(r2, i2, mwre[m0 + Int32(256) + 1], mwim[m0 + Int32(256) + 1])
        r3, i3 = _cmul(r3, i3, mwre[m0 + Int32(512) + 1], mwim[m0 + Int32(512) + 1])
        r4, i4 = _cmul(r4, i4, mwre[m0 + Int32(768) + 1], mwim[m0 + Int32(768) + 1])
        m1 = m0 + Int32(32)
        r5, i5 = _cmul(r5, i5, mwre[m1 + 1], mwim[m1 + 1])
        r6, i6 = _cmul(r6, i6, mwre[m1 + Int32(256) + 1], mwim[m1 + Int32(256) + 1])
        r7, i7 = _cmul(r7, i7, mwre[m1 + Int32(512) + 1], mwim[m1 + Int32(512) + 1])
        r8, i8 = _cmul(r8, i8, mwre[m1 + Int32(768) + 1], mwim[m1 + Int32(768) + 1])
        r1, i1, r2, i2, r3, i3, r4, i4, r5, i5, r6, i6, r7, i7, r8, i8 =
            _lanefft32x8(r1, i1, r2, i2, r3, i3, r4, i4, r5, i5, r6, i6, r7, i7, r8, i8, l, lwre, lwim)
        kl = _brev5(l)
        sync_threads()
        x0 = ka0 * Int32(33) + kl                # exchange 2: rows (2w2+d)+8kw
        sh[x0 + 1] = complex(r1, i1)
        sh[x0 + Int32(264) + 1] = complex(r2, i2)
        sh[x0 + Int32(528) + 1] = complex(r3, i3)
        sh[x0 + Int32(792) + 1] = complex(r4, i4)
        x1 = x0 + Int32(33)
        sh[x1 + 1] = complex(r5, i5)
        sh[x1 + Int32(264) + 1] = complex(r6, i6)
        sh[x1 + Int32(528) + 1] = complex(r7, i7)
        sh[x1 + Int32(792) + 1] = complex(r8, i8)
        sync_threads()
        s0 = l * Int32(33) + w2                  # read k = t + 128p → addr = l·33 + w2 + 4p
        data[base + t + 1]              = sh[s0 + 1]
        data[base + t + Int32(128) + 1] = sh[s0 + Int32(4) + 1]
        data[base + t + Int32(256) + 1] = sh[s0 + Int32(8) + 1]
        data[base + t + Int32(384) + 1] = sh[s0 + Int32(12) + 1]
        data[base + t + Int32(512) + 1] = sh[s0 + Int32(16) + 1]
        data[base + t + Int32(640) + 1] = sh[s0 + Int32(20) + 1]
        data[base + t + Int32(768) + 1] = sh[s0 + Int32(24) + 1]
        data[base + t + Int32(896) + 1] = sh[s0 + Int32(28) + 1]
    end
    nothing
end

# ---- W = 8 (n = 2048): 256 threads, single ka = w2, DFT8 over w ---------------------------------
function shuffle2048!(data, lwre, lwim, wtre, wtim, mwre, mwim, fwd::Val{FWD}) where {FWD}
    t = threadIdx().x - Int32(1)
    l = t % Int32(32)
    w2 = t ÷ Int32(32)
    base = (blockIdx().x - Int32(1)) * Int32(2048)
    sh = CuStaticSharedArray(ComplexF32, 2112)   # 64 rows × 33
    @inbounds begin
        d1 = data[base + t + 1];               d2 = data[base + t + Int32(256) + 1]
        d3 = data[base + t + Int32(512) + 1];  d4 = data[base + t + Int32(768) + 1]
        d5 = data[base + t + Int32(1024) + 1]; d6 = data[base + t + Int32(1280) + 1]
        d7 = data[base + t + Int32(1536) + 1]; d8 = data[base + t + Int32(1792) + 1]
        r1, i1, r2, i2, r3, i3, r4, i4, r5, i5, r6, i6, r7, i7, r8, i8 =
            _fft8(real(d1), imag(d1), real(d2), imag(d2), real(d3), imag(d3), real(d4), imag(d4),
                  real(d5), imag(d5), real(d6), imag(d6), real(d7), imag(d7), real(d8), imag(d8), fwd)
        wb = w2 * Int32(8)                       # ω64^{w·ka}
        r2, i2 = _cmul(r2, i2, wtre[wb + 2], wtim[wb + 2])
        r3, i3 = _cmul(r3, i3, wtre[wb + 3], wtim[wb + 3])
        r4, i4 = _cmul(r4, i4, wtre[wb + 4], wtim[wb + 4])
        r5, i5 = _cmul(r5, i5, wtre[wb + 5], wtim[wb + 5])
        r6, i6 = _cmul(r6, i6, wtre[wb + 6], wtim[wb + 6])
        r7, i7 = _cmul(r7, i7, wtre[wb + 7], wtim[wb + 7])
        r8, i8 = _cmul(r8, i8, wtre[wb + 8], wtim[wb + 8])
        rb = wb * Int32(33) + l                  # exchange 1: rows 8w2+ka (64 rows)
        sh[rb + 1] = complex(r1, i1);              sh[rb + Int32(33) + 1] = complex(r2, i2)
        sh[rb + Int32(66) + 1] = complex(r3, i3);  sh[rb + Int32(99) + 1] = complex(r4, i4)
        sh[rb + Int32(132) + 1] = complex(r5, i5); sh[rb + Int32(165) + 1] = complex(r6, i6)
        sh[rb + Int32(198) + 1] = complex(r7, i7); sh[rb + Int32(231) + 1] = complex(r8, i8)
        sync_threads()
        a0 = w2 * Int32(33) + l                  # read ka = w2 across w = 0..7: rows 8w + w2
        b1 = sh[a0 + 1];               b2 = sh[a0 + Int32(264) + 1]
        b3 = sh[a0 + Int32(528) + 1];  b4 = sh[a0 + Int32(792) + 1]
        b5 = sh[a0 + Int32(1056) + 1]; b6 = sh[a0 + Int32(1320) + 1]
        b7 = sh[a0 + Int32(1584) + 1]; b8 = sh[a0 + Int32(1848) + 1]
        r1, i1, r2, i2, r3, i3, r4, i4, r5, i5, r6, i6, r7, i7, r8, i8 =
            _fft8(real(b1), imag(b1), real(b2), imag(b2), real(b3), imag(b3), real(b4), imag(b4),
                  real(b5), imag(b5), real(b6), imag(b6), real(b7), imag(b7), real(b8), imag(b8), fwd)
        m0 = w2 * Int32(32) + l                  # ω2048^{l·j}, j = w2 + 8kw
        if w2 != Int32(0)                        # slot 1: j = w2, unity in warp 0
            r1, i1 = _cmul(r1, i1, mwre[m0 + 1], mwim[m0 + 1])
        end
        r2, i2 = _cmul(r2, i2, mwre[m0 + Int32(256) + 1],  mwim[m0 + Int32(256) + 1])
        r3, i3 = _cmul(r3, i3, mwre[m0 + Int32(512) + 1],  mwim[m0 + Int32(512) + 1])
        r4, i4 = _cmul(r4, i4, mwre[m0 + Int32(768) + 1],  mwim[m0 + Int32(768) + 1])
        r5, i5 = _cmul(r5, i5, mwre[m0 + Int32(1024) + 1], mwim[m0 + Int32(1024) + 1])
        r6, i6 = _cmul(r6, i6, mwre[m0 + Int32(1280) + 1], mwim[m0 + Int32(1280) + 1])
        r7, i7 = _cmul(r7, i7, mwre[m0 + Int32(1536) + 1], mwim[m0 + Int32(1536) + 1])
        r8, i8 = _cmul(r8, i8, mwre[m0 + Int32(1792) + 1], mwim[m0 + Int32(1792) + 1])
        r1, i1, r2, i2, r3, i3, r4, i4, r5, i5, r6, i6, r7, i7, r8, i8 =
            _lanefft32x8(r1, i1, r2, i2, r3, i3, r4, i4, r5, i5, r6, i6, r7, i7, r8, i8, l, lwre, lwim)
        kl = _brev5(l)
        sync_threads()
        x0 = w2 * Int32(33) + kl                 # exchange 2: rows w2 + 8kw
        sh[x0 + 1] = complex(r1, i1)
        sh[x0 + Int32(264) + 1] = complex(r2, i2)
        sh[x0 + Int32(528) + 1] = complex(r3, i3)
        sh[x0 + Int32(792) + 1] = complex(r4, i4)
        sh[x0 + Int32(1056) + 1] = complex(r5, i5)
        sh[x0 + Int32(1320) + 1] = complex(r6, i6)
        sh[x0 + Int32(1584) + 1] = complex(r7, i7)
        sh[x0 + Int32(1848) + 1] = complex(r8, i8)
        sync_threads()
        # read k = t + 256p: r = l + 32(w2&1), kl = w2÷2 + 4p → addr = r·33 + kl
        s0 = (l + Int32(32) * (w2 & Int32(1))) * Int32(33) + w2 ÷ Int32(2)
        data[base + t + 1]               = sh[s0 + 1]
        data[base + t + Int32(256) + 1]  = sh[s0 + Int32(4) + 1]
        data[base + t + Int32(512) + 1]  = sh[s0 + Int32(8) + 1]
        data[base + t + Int32(768) + 1]  = sh[s0 + Int32(12) + 1]
        data[base + t + Int32(1024) + 1] = sh[s0 + Int32(16) + 1]
        data[base + t + Int32(1280) + 1] = sh[s0 + Int32(20) + 1]
        data[base + t + Int32(1536) + 1] = sh[s0 + Int32(24) + 1]
        data[base + t + Int32(1792) + 1] = sh[s0 + Int32(28) + 1]
    end
    nothing
end

# radix-16 butterfly, natural in/out (model fft16): two _fft8 over even/odd + ω16 combine
@inline function _fft16(v1r, v1i, v2r, v2i, v3r, v3i, v4r, v4i, v5r, v5i, v6r, v6i, v7r, v7i,
                        v8r, v8i, v9r, v9i, vAr, vAi, vBr, vBi, vCr, vCi, vDr, vDi, vEr, vEi,
                        vFr, vFi, vGr, vGi, fwd::Val{FWD}) where {FWD}
    e0r, e0i, e1r, e1i, e2r, e2i, e3r, e3i, e4r, e4i, e5r, e5i, e6r, e6i, e7r, e7i =
        _fft8(v1r, v1i, v3r, v3i, v5r, v5i, v7r, v7i, v9r, v9i, vBr, vBi, vDr, vDi, vFr, vFi, fwd)
    o0r, o0i, o1r, o1i, o2r, o2i, o3r, o3i, o4r, o4i, o5r, o5i, o6r, o6i, o7r, o7i =
        _fft8(v2r, v2i, v4r, v4i, v6r, v6i, v8r, v8i, vAr, vAi, vCr, vCi, vEr, vEi, vGr, vGi, fwd)
    c8 = 0.70710678118654752f0
    c1 = 0.92387953251128676f0                   # cos(π/8)
    s1 = 0.38268343236508977f0                   # sin(π/8)
    t1r = FWD ? muladd(c1, o1r, s1 * o1i) : muladd(c1, o1r, -(s1 * o1i))
    t1i = FWD ? muladd(c1, o1i, -(s1 * o1r)) : muladd(c1, o1i, s1 * o1r)
    t2r = FWD ? c8 * (o2r + o2i) : c8 * (o2r - o2i)
    t2i = FWD ? c8 * (o2i - o2r) : c8 * (o2i + o2r)
    t3r = FWD ? muladd(s1, o3r, c1 * o3i) : muladd(s1, o3r, -(c1 * o3i))
    t3i = FWD ? muladd(s1, o3i, -(c1 * o3r)) : muladd(s1, o3i, c1 * o3r)
    t4r = FWD ? o4i : -o4i
    t4i = FWD ? -o4r : o4r
    t5r = FWD ? muladd(-s1, o5r, c1 * o5i) : muladd(-s1, o5r, -(c1 * o5i))
    t5i = FWD ? muladd(-s1, o5i, -(c1 * o5r)) : muladd(-s1, o5i, c1 * o5r)
    t6r = FWD ? c8 * (o6i - o6r) : -(c8 * (o6r + o6i))
    t6i = FWD ? -(c8 * (o6r + o6i)) : c8 * (o6r - o6i)
    t7r = FWD ? muladd(-c1, o7r, s1 * o7i) : muladd(-c1, o7r, -(s1 * o7i))
    t7i = FWD ? muladd(-c1, o7i, -(s1 * o7r)) : muladd(-c1, o7i, s1 * o7r)
    (e0r + o0r, e0i + o0i, e1r + t1r, e1i + t1i, e2r + t2r, e2i + t2i, e3r + t3r, e3i + t3i,
     e4r + t4r, e4i + t4i, e5r + t5r, e5i + t5i, e6r + t6r, e6i + t6i, e7r + t7r, e7i + t7i,
     e0r - o0r, e0i - o0i, e1r - t1r, e1i - t1i, e2r - t2r, e2i - t2i, e3r - t3r, e3i - t3i,
     e4r - t4r, e4i - t4i, e5r - t5r, e5i - t5i, e6r - t6r, e6i - t6i, e7r - t7r, e7i - t7i)
end

# ---- n = 4096 v3 = 32(p) × 4(w) × 32(l): 128 threads × 32 regs, register FFT32s, NO shuffles ----
# Model: model_4096v3 (2.2e-15). pos = l + 32w + 128p; k = ka + 32kw + 128kl. The 8192-v4 design
# at half size: register FFT32 both ends, DFT4 over w between, r/i-split exchanges on ONE 16 KB
# Float32 plane → 4 blocks/SM (16 warps, 4-warp barriers). Factored ω4096^{l·j} = ω4096^{l·ka}
# (mid table, first 1024 entries = 8 KB) · ω128^{l·kw} (the wt table re-read coalesced) — all
# tables L1-resident beside the 64 KB shared carveout. Launch: threads=128, maxregs=128 (exactly
# 4 blocks × 128T × 128 regs). Replaced the EPT16 lane-shuffle kernel: 0.79 → 0.988 on galen.
function shuffle4096!(data, lwre, lwim, wtre, wtim, mwre, mwim, fwd::Val{FWD}) where {FWD}
    t = threadIdx().x - Int32(1)
    l = t % Int32(32)
    w2 = t ÷ Int32(32)
    base = (blockIdx().x - Int32(1)) * Int32(4096)
    sh = CuStaticSharedArray(Float32, 4096)
    @inbounds begin
        x1 = data[base + t + 1];                x2 = data[base + t + Int32(128) + 1]
        x3 = data[base + t + Int32(256) + 1];   x4 = data[base + t + Int32(384) + 1]
        x5 = data[base + t + Int32(512) + 1];   x6 = data[base + t + Int32(640) + 1]
        x7 = data[base + t + Int32(768) + 1];   x8 = data[base + t + Int32(896) + 1]
        x9 = data[base + t + Int32(1024) + 1];  xA = data[base + t + Int32(1152) + 1]
        xB = data[base + t + Int32(1280) + 1];  xC = data[base + t + Int32(1408) + 1]
        xD = data[base + t + Int32(1536) + 1];  xE = data[base + t + Int32(1664) + 1]
        xF = data[base + t + Int32(1792) + 1];  xG = data[base + t + Int32(1920) + 1]
        xH = data[base + t + Int32(2048) + 1];  xI = data[base + t + Int32(2176) + 1]
        xJ = data[base + t + Int32(2304) + 1];  xK = data[base + t + Int32(2432) + 1]
        xL = data[base + t + Int32(2560) + 1];  xM = data[base + t + Int32(2688) + 1]
        xN = data[base + t + Int32(2816) + 1];  xO = data[base + t + Int32(2944) + 1]
        xP = data[base + t + Int32(3072) + 1];  xQ = data[base + t + Int32(3200) + 1]
        xR = data[base + t + Int32(3328) + 1];  xS = data[base + t + Int32(3456) + 1]
        xT = data[base + t + Int32(3584) + 1];  xU = data[base + t + Int32(3712) + 1]
        xV = data[base + t + Int32(3840) + 1];  xW = data[base + t + Int32(3968) + 1]
        # FFT32 over p; outputs ka = 0..31 in banks a..h of 4
        ar1, ai1, ar2, ai2, ar3, ai3, ar4, ai4,
        br1, bi1, br2, bi2, br3, bi3, br4, bi4,
        cr1, ci1, cr2, ci2, cr3, ci3, cr4, ci4,
        dr1, di1, dr2, di2, dr3, di3, dr4, di4,
        er1, ei1, er2, ei2, er3, ei3, er4, ei4,
        fr1, fi1, fr2, fi2, fr3, fi3, fr4, fi4,
        gr1, gi1, gr2, gi2, gr3, gi3, gr4, gi4,
        hr1, hi1, hr2, hi2, hr3, hi3, hr4, hi4 =
            _fft32(x1, x2, x3, x4, x5, x6, x7, x8, x9, xA, xB, xC, xD, xE, xF, xG,
                   xH, xI, xJ, xK, xL, xM, xN, xO, xP, xQ, xR, xS, xT, xU, xV, xW, fwd)
        wb = w2 * Int32(32)                      # ω128^{w·ka}, [w*32 + ka] (broadcast)
        ar2, ai2 = _cmul(ar2, ai2, wtre[wb + 2], wtim[wb + 2])
        ar3, ai3 = _cmul(ar3, ai3, wtre[wb + 3], wtim[wb + 3])
        ar4, ai4 = _cmul(ar4, ai4, wtre[wb + 4], wtim[wb + 4])
        br1, bi1 = _cmul(br1, bi1, wtre[wb + 5], wtim[wb + 5])
        br2, bi2 = _cmul(br2, bi2, wtre[wb + 6], wtim[wb + 6])
        br3, bi3 = _cmul(br3, bi3, wtre[wb + 7], wtim[wb + 7])
        br4, bi4 = _cmul(br4, bi4, wtre[wb + 8], wtim[wb + 8])
        cr1, ci1 = _cmul(cr1, ci1, wtre[wb + 9], wtim[wb + 9])
        cr2, ci2 = _cmul(cr2, ci2, wtre[wb + 10], wtim[wb + 10])
        cr3, ci3 = _cmul(cr3, ci3, wtre[wb + 11], wtim[wb + 11])
        cr4, ci4 = _cmul(cr4, ci4, wtre[wb + 12], wtim[wb + 12])
        dr1, di1 = _cmul(dr1, di1, wtre[wb + 13], wtim[wb + 13])
        dr2, di2 = _cmul(dr2, di2, wtre[wb + 14], wtim[wb + 14])
        dr3, di3 = _cmul(dr3, di3, wtre[wb + 15], wtim[wb + 15])
        dr4, di4 = _cmul(dr4, di4, wtre[wb + 16], wtim[wb + 16])
        er1, ei1 = _cmul(er1, ei1, wtre[wb + 17], wtim[wb + 17])
        er2, ei2 = _cmul(er2, ei2, wtre[wb + 18], wtim[wb + 18])
        er3, ei3 = _cmul(er3, ei3, wtre[wb + 19], wtim[wb + 19])
        er4, ei4 = _cmul(er4, ei4, wtre[wb + 20], wtim[wb + 20])
        fr1, fi1 = _cmul(fr1, fi1, wtre[wb + 21], wtim[wb + 21])
        fr2, fi2 = _cmul(fr2, fi2, wtre[wb + 22], wtim[wb + 22])
        fr3, fi3 = _cmul(fr3, fi3, wtre[wb + 23], wtim[wb + 23])
        fr4, fi4 = _cmul(fr4, fi4, wtre[wb + 24], wtim[wb + 24])
        gr1, gi1 = _cmul(gr1, gi1, wtre[wb + 25], wtim[wb + 25])
        gr2, gi2 = _cmul(gr2, gi2, wtre[wb + 26], wtim[wb + 26])
        gr3, gi3 = _cmul(gr3, gi3, wtre[wb + 27], wtim[wb + 27])
        gr4, gi4 = _cmul(gr4, gi4, wtre[wb + 28], wtim[wb + 28])
        hr1, hi1 = _cmul(hr1, hi1, wtre[wb + 29], wtim[wb + 29])
        hr2, hi2 = _cmul(hr2, hi2, wtre[wb + 30], wtim[wb + 30])
        hr3, hi3 = _cmul(hr3, hi3, wtre[wb + 31], wtim[wb + 31])
        hr4, hi4 = _cmul(hr4, hi4, wtre[wb + 32], wtim[wb + 32])
        # ex1 write r: row = 32w2 + ka (128 rows); addr = row·32 + (l ⊻ ka)
        eb = wb * Int32(32)
        sh[eb + l + 1] = ar1
        sh[eb + Int32(32) + (l ⊻ Int32(1)) + 1] = ar2
        sh[eb + Int32(64) + (l ⊻ Int32(2)) + 1] = ar3
        sh[eb + Int32(96) + (l ⊻ Int32(3)) + 1] = ar4
        sh[eb + Int32(128) + (l ⊻ Int32(4)) + 1] = br1
        sh[eb + Int32(160) + (l ⊻ Int32(5)) + 1] = br2
        sh[eb + Int32(192) + (l ⊻ Int32(6)) + 1] = br3
        sh[eb + Int32(224) + (l ⊻ Int32(7)) + 1] = br4
        sh[eb + Int32(256) + (l ⊻ Int32(8)) + 1] = cr1
        sh[eb + Int32(288) + (l ⊻ Int32(9)) + 1] = cr2
        sh[eb + Int32(320) + (l ⊻ Int32(10)) + 1] = cr3
        sh[eb + Int32(352) + (l ⊻ Int32(11)) + 1] = cr4
        sh[eb + Int32(384) + (l ⊻ Int32(12)) + 1] = dr1
        sh[eb + Int32(416) + (l ⊻ Int32(13)) + 1] = dr2
        sh[eb + Int32(448) + (l ⊻ Int32(14)) + 1] = dr3
        sh[eb + Int32(480) + (l ⊻ Int32(15)) + 1] = dr4
        sh[eb + Int32(512) + (l ⊻ Int32(16)) + 1] = er1
        sh[eb + Int32(544) + (l ⊻ Int32(17)) + 1] = er2
        sh[eb + Int32(576) + (l ⊻ Int32(18)) + 1] = er3
        sh[eb + Int32(608) + (l ⊻ Int32(19)) + 1] = er4
        sh[eb + Int32(640) + (l ⊻ Int32(20)) + 1] = fr1
        sh[eb + Int32(672) + (l ⊻ Int32(21)) + 1] = fr2
        sh[eb + Int32(704) + (l ⊻ Int32(22)) + 1] = fr3
        sh[eb + Int32(736) + (l ⊻ Int32(23)) + 1] = fr4
        sh[eb + Int32(768) + (l ⊻ Int32(24)) + 1] = gr1
        sh[eb + Int32(800) + (l ⊻ Int32(25)) + 1] = gr2
        sh[eb + Int32(832) + (l ⊻ Int32(26)) + 1] = gr3
        sh[eb + Int32(864) + (l ⊻ Int32(27)) + 1] = gr4
        sh[eb + Int32(896) + (l ⊻ Int32(28)) + 1] = hr1
        sh[eb + Int32(928) + (l ⊻ Int32(29)) + 1] = hr2
        sh[eb + Int32(960) + (l ⊻ Int32(30)) + 1] = hr3
        sh[eb + Int32(992) + (l ⊻ Int32(31)) + 1] = hr4
        sync_threads()
        # ex1 read: ka = 8w2 + d, rows 32w + ka (+1024/w); col l ⊻ ka = xa ⊻ d
        ka0 = w2 << 3
        a0 = ka0 * Int32(32)
        xa = l ⊻ ka0
        rb0 = a0;  xk0 = xa
        rb1 = a0 + Int32(32);  xk1 = xa ⊻ Int32(1)
        rb2 = a0 + Int32(64);  xk2 = xa ⊻ Int32(2)
        rb3 = a0 + Int32(96);  xk3 = xa ⊻ Int32(3)
        rb4 = a0 + Int32(128);  xk4 = xa ⊻ Int32(4)
        rb5 = a0 + Int32(160);  xk5 = xa ⊻ Int32(5)
        rb6 = a0 + Int32(192);  xk6 = xa ⊻ Int32(6)
        rb7 = a0 + Int32(224);  xk7 = xa ⊻ Int32(7)
        ar1 = sh[rb0 + xk0 + 1]
        ar2 = sh[rb0 + Int32(1024) + xk0 + 1]
        ar3 = sh[rb0 + Int32(2048) + xk0 + 1]
        ar4 = sh[rb0 + Int32(3072) + xk0 + 1]
        br1 = sh[rb1 + xk1 + 1]
        br2 = sh[rb1 + Int32(1024) + xk1 + 1]
        br3 = sh[rb1 + Int32(2048) + xk1 + 1]
        br4 = sh[rb1 + Int32(3072) + xk1 + 1]
        cr1 = sh[rb2 + xk2 + 1]
        cr2 = sh[rb2 + Int32(1024) + xk2 + 1]
        cr3 = sh[rb2 + Int32(2048) + xk2 + 1]
        cr4 = sh[rb2 + Int32(3072) + xk2 + 1]
        dr1 = sh[rb3 + xk3 + 1]
        dr2 = sh[rb3 + Int32(1024) + xk3 + 1]
        dr3 = sh[rb3 + Int32(2048) + xk3 + 1]
        dr4 = sh[rb3 + Int32(3072) + xk3 + 1]
        er1 = sh[rb4 + xk4 + 1]
        er2 = sh[rb4 + Int32(1024) + xk4 + 1]
        er3 = sh[rb4 + Int32(2048) + xk4 + 1]
        er4 = sh[rb4 + Int32(3072) + xk4 + 1]
        fr1 = sh[rb5 + xk5 + 1]
        fr2 = sh[rb5 + Int32(1024) + xk5 + 1]
        fr3 = sh[rb5 + Int32(2048) + xk5 + 1]
        fr4 = sh[rb5 + Int32(3072) + xk5 + 1]
        gr1 = sh[rb6 + xk6 + 1]
        gr2 = sh[rb6 + Int32(1024) + xk6 + 1]
        gr3 = sh[rb6 + Int32(2048) + xk6 + 1]
        gr4 = sh[rb6 + Int32(3072) + xk6 + 1]
        hr1 = sh[rb7 + xk7 + 1]
        hr2 = sh[rb7 + Int32(1024) + xk7 + 1]
        hr3 = sh[rb7 + Int32(2048) + xk7 + 1]
        hr4 = sh[rb7 + Int32(3072) + xk7 + 1]
        sync_threads()
        # ex1 write + read i-phase (same addresses)
        sh[eb + l + 1] = ai1
        sh[eb + Int32(32) + (l ⊻ Int32(1)) + 1] = ai2
        sh[eb + Int32(64) + (l ⊻ Int32(2)) + 1] = ai3
        sh[eb + Int32(96) + (l ⊻ Int32(3)) + 1] = ai4
        sh[eb + Int32(128) + (l ⊻ Int32(4)) + 1] = bi1
        sh[eb + Int32(160) + (l ⊻ Int32(5)) + 1] = bi2
        sh[eb + Int32(192) + (l ⊻ Int32(6)) + 1] = bi3
        sh[eb + Int32(224) + (l ⊻ Int32(7)) + 1] = bi4
        sh[eb + Int32(256) + (l ⊻ Int32(8)) + 1] = ci1
        sh[eb + Int32(288) + (l ⊻ Int32(9)) + 1] = ci2
        sh[eb + Int32(320) + (l ⊻ Int32(10)) + 1] = ci3
        sh[eb + Int32(352) + (l ⊻ Int32(11)) + 1] = ci4
        sh[eb + Int32(384) + (l ⊻ Int32(12)) + 1] = di1
        sh[eb + Int32(416) + (l ⊻ Int32(13)) + 1] = di2
        sh[eb + Int32(448) + (l ⊻ Int32(14)) + 1] = di3
        sh[eb + Int32(480) + (l ⊻ Int32(15)) + 1] = di4
        sh[eb + Int32(512) + (l ⊻ Int32(16)) + 1] = ei1
        sh[eb + Int32(544) + (l ⊻ Int32(17)) + 1] = ei2
        sh[eb + Int32(576) + (l ⊻ Int32(18)) + 1] = ei3
        sh[eb + Int32(608) + (l ⊻ Int32(19)) + 1] = ei4
        sh[eb + Int32(640) + (l ⊻ Int32(20)) + 1] = fi1
        sh[eb + Int32(672) + (l ⊻ Int32(21)) + 1] = fi2
        sh[eb + Int32(704) + (l ⊻ Int32(22)) + 1] = fi3
        sh[eb + Int32(736) + (l ⊻ Int32(23)) + 1] = fi4
        sh[eb + Int32(768) + (l ⊻ Int32(24)) + 1] = gi1
        sh[eb + Int32(800) + (l ⊻ Int32(25)) + 1] = gi2
        sh[eb + Int32(832) + (l ⊻ Int32(26)) + 1] = gi3
        sh[eb + Int32(864) + (l ⊻ Int32(27)) + 1] = gi4
        sh[eb + Int32(896) + (l ⊻ Int32(28)) + 1] = hi1
        sh[eb + Int32(928) + (l ⊻ Int32(29)) + 1] = hi2
        sh[eb + Int32(960) + (l ⊻ Int32(30)) + 1] = hi3
        sh[eb + Int32(992) + (l ⊻ Int32(31)) + 1] = hi4
        sync_threads()
        ai1 = sh[rb0 + xk0 + 1]
        ai2 = sh[rb0 + Int32(1024) + xk0 + 1]
        ai3 = sh[rb0 + Int32(2048) + xk0 + 1]
        ai4 = sh[rb0 + Int32(3072) + xk0 + 1]
        bi1 = sh[rb1 + xk1 + 1]
        bi2 = sh[rb1 + Int32(1024) + xk1 + 1]
        bi3 = sh[rb1 + Int32(2048) + xk1 + 1]
        bi4 = sh[rb1 + Int32(3072) + xk1 + 1]
        ci1 = sh[rb2 + xk2 + 1]
        ci2 = sh[rb2 + Int32(1024) + xk2 + 1]
        ci3 = sh[rb2 + Int32(2048) + xk2 + 1]
        ci4 = sh[rb2 + Int32(3072) + xk2 + 1]
        di1 = sh[rb3 + xk3 + 1]
        di2 = sh[rb3 + Int32(1024) + xk3 + 1]
        di3 = sh[rb3 + Int32(2048) + xk3 + 1]
        di4 = sh[rb3 + Int32(3072) + xk3 + 1]
        ei1 = sh[rb4 + xk4 + 1]
        ei2 = sh[rb4 + Int32(1024) + xk4 + 1]
        ei3 = sh[rb4 + Int32(2048) + xk4 + 1]
        ei4 = sh[rb4 + Int32(3072) + xk4 + 1]
        fi1 = sh[rb5 + xk5 + 1]
        fi2 = sh[rb5 + Int32(1024) + xk5 + 1]
        fi3 = sh[rb5 + Int32(2048) + xk5 + 1]
        fi4 = sh[rb5 + Int32(3072) + xk5 + 1]
        gi1 = sh[rb6 + xk6 + 1]
        gi2 = sh[rb6 + Int32(1024) + xk6 + 1]
        gi3 = sh[rb6 + Int32(2048) + xk6 + 1]
        gi4 = sh[rb6 + Int32(3072) + xk6 + 1]
        hi1 = sh[rb7 + xk7 + 1]
        hi2 = sh[rb7 + Int32(1024) + xk7 + 1]
        hi3 = sh[rb7 + Int32(2048) + xk7 + 1]
        hi4 = sh[rb7 + Int32(3072) + xk7 + 1]
        # DFT4 over w per d (slot 4d + kw) + factored ω4096^{l·(ka+32kw)} =
        # ω4096^{l·ka} (mid table, first 1024 entries) · ω128^{l·kw} (the wt table, coalesced)
        ar1, ai1, ar2, ai2, ar3, ai3, ar4, ai4 =
            _fft4(ar1, ai1, ar2, ai2, ar3, ai3, ar4, ai4, fwd)
        br1, bi1, br2, bi2, br3, bi3, br4, bi4 =
            _fft4(br1, bi1, br2, bi2, br3, bi3, br4, bi4, fwd)
        cr1, ci1, cr2, ci2, cr3, ci3, cr4, ci4 =
            _fft4(cr1, ci1, cr2, ci2, cr3, ci3, cr4, ci4, fwd)
        dr1, di1, dr2, di2, dr3, di3, dr4, di4 =
            _fft4(dr1, di1, dr2, di2, dr3, di3, dr4, di4, fwd)
        er1, ei1, er2, ei2, er3, ei3, er4, ei4 =
            _fft4(er1, ei1, er2, ei2, er3, ei3, er4, ei4, fwd)
        fr1, fi1, fr2, fi2, fr3, fi3, fr4, fi4 =
            _fft4(fr1, fi1, fr2, fi2, fr3, fi3, fr4, fi4, fwd)
        gr1, gi1, gr2, gi2, gr3, gi3, gr4, gi4 =
            _fft4(gr1, gi1, gr2, gi2, gr3, gi3, gr4, gi4, fwd)
        hr1, hi1, hr2, hi2, hr3, hi3, hr4, hi4 =
            _fft4(hr1, hi1, hr2, hi2, hr3, hi3, hr4, hi4, fwd)
        kw2r = wtre[Int32(33) + l]; kw2i = wtim[Int32(33) + l]
        kw3r = wtre[Int32(65) + l]; kw3i = wtim[Int32(65) + l]
        kw4r = wtre[Int32(97) + l]; kw4i = wtim[Int32(97) + l]
        m0 = a0 + l
        war = mwre[m0 + 1]; wai = mwim[m0 + 1]
        ar1, ai1 = _cmul(ar1, ai1, war, wai)
        ar2, ai2 = _cmul(ar2, ai2, war, wai); ar2, ai2 = _cmul(ar2, ai2, kw2r, kw2i)
        ar3, ai3 = _cmul(ar3, ai3, war, wai); ar3, ai3 = _cmul(ar3, ai3, kw3r, kw3i)
        ar4, ai4 = _cmul(ar4, ai4, war, wai); ar4, ai4 = _cmul(ar4, ai4, kw4r, kw4i)
        wbr = mwre[m0 + Int32(32) + 1]; wbi = mwim[m0 + Int32(32) + 1]
        br1, bi1 = _cmul(br1, bi1, wbr, wbi)
        br2, bi2 = _cmul(br2, bi2, wbr, wbi); br2, bi2 = _cmul(br2, bi2, kw2r, kw2i)
        br3, bi3 = _cmul(br3, bi3, wbr, wbi); br3, bi3 = _cmul(br3, bi3, kw3r, kw3i)
        br4, bi4 = _cmul(br4, bi4, wbr, wbi); br4, bi4 = _cmul(br4, bi4, kw4r, kw4i)
        wcr = mwre[m0 + Int32(64) + 1]; wci = mwim[m0 + Int32(64) + 1]
        cr1, ci1 = _cmul(cr1, ci1, wcr, wci)
        cr2, ci2 = _cmul(cr2, ci2, wcr, wci); cr2, ci2 = _cmul(cr2, ci2, kw2r, kw2i)
        cr3, ci3 = _cmul(cr3, ci3, wcr, wci); cr3, ci3 = _cmul(cr3, ci3, kw3r, kw3i)
        cr4, ci4 = _cmul(cr4, ci4, wcr, wci); cr4, ci4 = _cmul(cr4, ci4, kw4r, kw4i)
        wdr = mwre[m0 + Int32(96) + 1]; wdi = mwim[m0 + Int32(96) + 1]
        dr1, di1 = _cmul(dr1, di1, wdr, wdi)
        dr2, di2 = _cmul(dr2, di2, wdr, wdi); dr2, di2 = _cmul(dr2, di2, kw2r, kw2i)
        dr3, di3 = _cmul(dr3, di3, wdr, wdi); dr3, di3 = _cmul(dr3, di3, kw3r, kw3i)
        dr4, di4 = _cmul(dr4, di4, wdr, wdi); dr4, di4 = _cmul(dr4, di4, kw4r, kw4i)
        wer = mwre[m0 + Int32(128) + 1]; wei = mwim[m0 + Int32(128) + 1]
        er1, ei1 = _cmul(er1, ei1, wer, wei)
        er2, ei2 = _cmul(er2, ei2, wer, wei); er2, ei2 = _cmul(er2, ei2, kw2r, kw2i)
        er3, ei3 = _cmul(er3, ei3, wer, wei); er3, ei3 = _cmul(er3, ei3, kw3r, kw3i)
        er4, ei4 = _cmul(er4, ei4, wer, wei); er4, ei4 = _cmul(er4, ei4, kw4r, kw4i)
        wfr = mwre[m0 + Int32(160) + 1]; wfi = mwim[m0 + Int32(160) + 1]
        fr1, fi1 = _cmul(fr1, fi1, wfr, wfi)
        fr2, fi2 = _cmul(fr2, fi2, wfr, wfi); fr2, fi2 = _cmul(fr2, fi2, kw2r, kw2i)
        fr3, fi3 = _cmul(fr3, fi3, wfr, wfi); fr3, fi3 = _cmul(fr3, fi3, kw3r, kw3i)
        fr4, fi4 = _cmul(fr4, fi4, wfr, wfi); fr4, fi4 = _cmul(fr4, fi4, kw4r, kw4i)
        wgr = mwre[m0 + Int32(192) + 1]; wgi = mwim[m0 + Int32(192) + 1]
        gr1, gi1 = _cmul(gr1, gi1, wgr, wgi)
        gr2, gi2 = _cmul(gr2, gi2, wgr, wgi); gr2, gi2 = _cmul(gr2, gi2, kw2r, kw2i)
        gr3, gi3 = _cmul(gr3, gi3, wgr, wgi); gr3, gi3 = _cmul(gr3, gi3, kw3r, kw3i)
        gr4, gi4 = _cmul(gr4, gi4, wgr, wgi); gr4, gi4 = _cmul(gr4, gi4, kw4r, kw4i)
        whr = mwre[m0 + Int32(224) + 1]; whi = mwim[m0 + Int32(224) + 1]
        hr1, hi1 = _cmul(hr1, hi1, whr, whi)
        hr2, hi2 = _cmul(hr2, hi2, whr, whi); hr2, hi2 = _cmul(hr2, hi2, kw2r, kw2i)
        hr3, hi3 = _cmul(hr3, hi3, whr, whi); hr3, hi3 = _cmul(hr3, hi3, kw3r, kw3i)
        hr4, hi4 = _cmul(hr4, hi4, whr, whi); hr4, hi4 = _cmul(hr4, hi4, kw4r, kw4i)
        s0 = t * Int32(32)
        sync_threads()
        # ex2 write r: row j = ka + 32kw (+1024/kw); addr = j·32 + (l ⊻ ka)
        sh[rb0 + xk0 + 1] = ar1
        sh[rb0 + Int32(1024) + xk0 + 1] = ar2
        sh[rb0 + Int32(2048) + xk0 + 1] = ar3
        sh[rb0 + Int32(3072) + xk0 + 1] = ar4
        sh[rb1 + xk1 + 1] = br1
        sh[rb1 + Int32(1024) + xk1 + 1] = br2
        sh[rb1 + Int32(2048) + xk1 + 1] = br3
        sh[rb1 + Int32(3072) + xk1 + 1] = br4
        sh[rb2 + xk2 + 1] = cr1
        sh[rb2 + Int32(1024) + xk2 + 1] = cr2
        sh[rb2 + Int32(2048) + xk2 + 1] = cr3
        sh[rb2 + Int32(3072) + xk2 + 1] = cr4
        sh[rb3 + xk3 + 1] = dr1
        sh[rb3 + Int32(1024) + xk3 + 1] = dr2
        sh[rb3 + Int32(2048) + xk3 + 1] = dr3
        sh[rb3 + Int32(3072) + xk3 + 1] = dr4
        sh[rb4 + xk4 + 1] = er1
        sh[rb4 + Int32(1024) + xk4 + 1] = er2
        sh[rb4 + Int32(2048) + xk4 + 1] = er3
        sh[rb4 + Int32(3072) + xk4 + 1] = er4
        sh[rb5 + xk5 + 1] = fr1
        sh[rb5 + Int32(1024) + xk5 + 1] = fr2
        sh[rb5 + Int32(2048) + xk5 + 1] = fr3
        sh[rb5 + Int32(3072) + xk5 + 1] = fr4
        sh[rb6 + xk6 + 1] = gr1
        sh[rb6 + Int32(1024) + xk6 + 1] = gr2
        sh[rb6 + Int32(2048) + xk6 + 1] = gr3
        sh[rb6 + Int32(3072) + xk6 + 1] = gr4
        sh[rb7 + xk7 + 1] = hr1
        sh[rb7 + Int32(1024) + xk7 + 1] = hr2
        sh[rb7 + Int32(2048) + xk7 + 1] = hr3
        sh[rb7 + Int32(3072) + xk7 + 1] = hr4
        sync_threads()
        # own-row read (row = t, col c at l ⊻ c) — r then i, fused with register FFT32
        gr1 = sh[s0 + l + 1]
        gr2 = sh[s0 + (l ⊻ Int32(1)) + 1]
        gr3 = sh[s0 + (l ⊻ Int32(2)) + 1]
        gr4 = sh[s0 + (l ⊻ Int32(3)) + 1]
        gr5 = sh[s0 + (l ⊻ Int32(4)) + 1]
        gr6 = sh[s0 + (l ⊻ Int32(5)) + 1]
        gr7 = sh[s0 + (l ⊻ Int32(6)) + 1]
        gr8 = sh[s0 + (l ⊻ Int32(7)) + 1]
        gr9 = sh[s0 + (l ⊻ Int32(8)) + 1]
        gr10 = sh[s0 + (l ⊻ Int32(9)) + 1]
        gr11 = sh[s0 + (l ⊻ Int32(10)) + 1]
        gr12 = sh[s0 + (l ⊻ Int32(11)) + 1]
        gr13 = sh[s0 + (l ⊻ Int32(12)) + 1]
        gr14 = sh[s0 + (l ⊻ Int32(13)) + 1]
        gr15 = sh[s0 + (l ⊻ Int32(14)) + 1]
        gr16 = sh[s0 + (l ⊻ Int32(15)) + 1]
        gr17 = sh[s0 + (l ⊻ Int32(16)) + 1]
        gr18 = sh[s0 + (l ⊻ Int32(17)) + 1]
        gr19 = sh[s0 + (l ⊻ Int32(18)) + 1]
        gr20 = sh[s0 + (l ⊻ Int32(19)) + 1]
        gr21 = sh[s0 + (l ⊻ Int32(20)) + 1]
        gr22 = sh[s0 + (l ⊻ Int32(21)) + 1]
        gr23 = sh[s0 + (l ⊻ Int32(22)) + 1]
        gr24 = sh[s0 + (l ⊻ Int32(23)) + 1]
        gr25 = sh[s0 + (l ⊻ Int32(24)) + 1]
        gr26 = sh[s0 + (l ⊻ Int32(25)) + 1]
        gr27 = sh[s0 + (l ⊻ Int32(26)) + 1]
        gr28 = sh[s0 + (l ⊻ Int32(27)) + 1]
        gr29 = sh[s0 + (l ⊻ Int32(28)) + 1]
        gr30 = sh[s0 + (l ⊻ Int32(29)) + 1]
        gr31 = sh[s0 + (l ⊻ Int32(30)) + 1]
        gr32 = sh[s0 + (l ⊻ Int32(31)) + 1]
        sync_threads()
        sh[rb0 + xk0 + 1] = ai1
        sh[rb0 + Int32(1024) + xk0 + 1] = ai2
        sh[rb0 + Int32(2048) + xk0 + 1] = ai3
        sh[rb0 + Int32(3072) + xk0 + 1] = ai4
        sh[rb1 + xk1 + 1] = bi1
        sh[rb1 + Int32(1024) + xk1 + 1] = bi2
        sh[rb1 + Int32(2048) + xk1 + 1] = bi3
        sh[rb1 + Int32(3072) + xk1 + 1] = bi4
        sh[rb2 + xk2 + 1] = ci1
        sh[rb2 + Int32(1024) + xk2 + 1] = ci2
        sh[rb2 + Int32(2048) + xk2 + 1] = ci3
        sh[rb2 + Int32(3072) + xk2 + 1] = ci4
        sh[rb3 + xk3 + 1] = di1
        sh[rb3 + Int32(1024) + xk3 + 1] = di2
        sh[rb3 + Int32(2048) + xk3 + 1] = di3
        sh[rb3 + Int32(3072) + xk3 + 1] = di4
        sh[rb4 + xk4 + 1] = ei1
        sh[rb4 + Int32(1024) + xk4 + 1] = ei2
        sh[rb4 + Int32(2048) + xk4 + 1] = ei3
        sh[rb4 + Int32(3072) + xk4 + 1] = ei4
        sh[rb5 + xk5 + 1] = fi1
        sh[rb5 + Int32(1024) + xk5 + 1] = fi2
        sh[rb5 + Int32(2048) + xk5 + 1] = fi3
        sh[rb5 + Int32(3072) + xk5 + 1] = fi4
        sh[rb6 + xk6 + 1] = gi1
        sh[rb6 + Int32(1024) + xk6 + 1] = gi2
        sh[rb6 + Int32(2048) + xk6 + 1] = gi3
        sh[rb6 + Int32(3072) + xk6 + 1] = gi4
        sh[rb7 + xk7 + 1] = hi1
        sh[rb7 + Int32(1024) + xk7 + 1] = hi2
        sh[rb7 + Int32(2048) + xk7 + 1] = hi3
        sh[rb7 + Int32(3072) + xk7 + 1] = hi4
        sync_threads()
        x1 = complex(gr1, sh[s0 + l + 1])
        x2 = complex(gr2, sh[s0 + (l ⊻ Int32(1)) + 1])
        x3 = complex(gr3, sh[s0 + (l ⊻ Int32(2)) + 1])
        x4 = complex(gr4, sh[s0 + (l ⊻ Int32(3)) + 1])
        x5 = complex(gr5, sh[s0 + (l ⊻ Int32(4)) + 1])
        x6 = complex(gr6, sh[s0 + (l ⊻ Int32(5)) + 1])
        x7 = complex(gr7, sh[s0 + (l ⊻ Int32(6)) + 1])
        x8 = complex(gr8, sh[s0 + (l ⊻ Int32(7)) + 1])
        x9 = complex(gr9, sh[s0 + (l ⊻ Int32(8)) + 1])
        xA = complex(gr10, sh[s0 + (l ⊻ Int32(9)) + 1])
        xB = complex(gr11, sh[s0 + (l ⊻ Int32(10)) + 1])
        xC = complex(gr12, sh[s0 + (l ⊻ Int32(11)) + 1])
        xD = complex(gr13, sh[s0 + (l ⊻ Int32(12)) + 1])
        xE = complex(gr14, sh[s0 + (l ⊻ Int32(13)) + 1])
        xF = complex(gr15, sh[s0 + (l ⊻ Int32(14)) + 1])
        xG = complex(gr16, sh[s0 + (l ⊻ Int32(15)) + 1])
        xH = complex(gr17, sh[s0 + (l ⊻ Int32(16)) + 1])
        xI = complex(gr18, sh[s0 + (l ⊻ Int32(17)) + 1])
        xJ = complex(gr19, sh[s0 + (l ⊻ Int32(18)) + 1])
        xK = complex(gr20, sh[s0 + (l ⊻ Int32(19)) + 1])
        xL = complex(gr21, sh[s0 + (l ⊻ Int32(20)) + 1])
        xM = complex(gr22, sh[s0 + (l ⊻ Int32(21)) + 1])
        xN = complex(gr23, sh[s0 + (l ⊻ Int32(22)) + 1])
        xO = complex(gr24, sh[s0 + (l ⊻ Int32(23)) + 1])
        xP = complex(gr25, sh[s0 + (l ⊻ Int32(24)) + 1])
        xQ = complex(gr26, sh[s0 + (l ⊻ Int32(25)) + 1])
        xR = complex(gr27, sh[s0 + (l ⊻ Int32(26)) + 1])
        xS = complex(gr28, sh[s0 + (l ⊻ Int32(27)) + 1])
        xT = complex(gr29, sh[s0 + (l ⊻ Int32(28)) + 1])
        xU = complex(gr30, sh[s0 + (l ⊻ Int32(29)) + 1])
        xV = complex(gr31, sh[s0 + (l ⊻ Int32(30)) + 1])
        xW = complex(gr32, sh[s0 + (l ⊻ Int32(31)) + 1])
        ar1, ai1, ar2, ai2, ar3, ai3, ar4, ai4,
        br1, bi1, br2, bi2, br3, bi3, br4, bi4,
        cr1, ci1, cr2, ci2, cr3, ci3, cr4, ci4,
        dr1, di1, dr2, di2, dr3, di3, dr4, di4,
        er1, ei1, er2, ei2, er3, ei3, er4, ei4,
        fr1, fi1, fr2, fi2, fr3, fi3, fr4, fi4,
        gr1, gi1, gr2, gi2, gr3, gi3, gr4, gi4,
        hr1, hi1, hr2, hi2, hr3, hi3, hr4, hi4 =
            _fft32(x1, x2, x3, x4, x5, x6, x7, x8, x9, xA, xB, xC, xD, xE, xF, xG,
                   xH, xI, xJ, xK, xL, xM, xN, xO, xP, xQ, xR, xS, xT, xU, xV, xW, fwd)
        # coalesced store: y[t + 128kl], kl natural in banks a..h of 4
        data[base + t + 1] = complex(ar1, ai1)
        data[base + t + Int32(128) + 1] = complex(ar2, ai2)
        data[base + t + Int32(256) + 1] = complex(ar3, ai3)
        data[base + t + Int32(384) + 1] = complex(ar4, ai4)
        data[base + t + Int32(512) + 1] = complex(br1, bi1)
        data[base + t + Int32(640) + 1] = complex(br2, bi2)
        data[base + t + Int32(768) + 1] = complex(br3, bi3)
        data[base + t + Int32(896) + 1] = complex(br4, bi4)
        data[base + t + Int32(1024) + 1] = complex(cr1, ci1)
        data[base + t + Int32(1152) + 1] = complex(cr2, ci2)
        data[base + t + Int32(1280) + 1] = complex(cr3, ci3)
        data[base + t + Int32(1408) + 1] = complex(cr4, ci4)
        data[base + t + Int32(1536) + 1] = complex(dr1, di1)
        data[base + t + Int32(1664) + 1] = complex(dr2, di2)
        data[base + t + Int32(1792) + 1] = complex(dr3, di3)
        data[base + t + Int32(1920) + 1] = complex(dr4, di4)
        data[base + t + Int32(2048) + 1] = complex(er1, ei1)
        data[base + t + Int32(2176) + 1] = complex(er2, ei2)
        data[base + t + Int32(2304) + 1] = complex(er3, ei3)
        data[base + t + Int32(2432) + 1] = complex(er4, ei4)
        data[base + t + Int32(2560) + 1] = complex(fr1, fi1)
        data[base + t + Int32(2688) + 1] = complex(fr2, fi2)
        data[base + t + Int32(2816) + 1] = complex(fr3, fi3)
        data[base + t + Int32(2944) + 1] = complex(fr4, fi4)
        data[base + t + Int32(3072) + 1] = complex(gr1, gi1)
        data[base + t + Int32(3200) + 1] = complex(gr2, gi2)
        data[base + t + Int32(3328) + 1] = complex(gr3, gi3)
        data[base + t + Int32(3456) + 1] = complex(gr4, gi4)
        data[base + t + Int32(3584) + 1] = complex(hr1, hi1)
        data[base + t + Int32(3712) + 1] = complex(hr2, hi2)
        data[base + t + Int32(3840) + 1] = complex(hr3, hi3)
        data[base + t + Int32(3968) + 1] = complex(hr4, hi4)
    end
    nothing
end

# ---- 32-point codelet: 2×_fft16 + ω32^k combine (the model's fft32) ------------------------------
@inline _twq(xr, xi, c, s, ::Val{FWD}) where {FWD} =          # x · cispi(∓k/16) = x · (c ∓ i·s)
    FWD ? (muladd(c, xr, s * xi), muladd(c, xi, -(s * xr))) :
          (muladd(c, xr, -(s * xi)), muladd(c, xi, s * xr))

@inline function _fft32(v1, v2, v3, v4, v5, v6, v7, v8, v9, vA, vB, vC, vD, vE, vF, vG,
                        vH, vI, vJ, vK, vL, vM, vN, vO, vP, vQ, vR, vS, vT, vU, vV, vW,
                        fwd::Val{FWD}) where {FWD}
    er1, ei1, er2, ei2, er3, ei3, er4, ei4, er5, ei5, er6, ei6, er7, ei7, er8, ei8,
    er9, ei9, erA, eiA, erB, eiB, erC, eiC, erD, eiD, erE, eiE, erF, eiF, erG, eiG =
        _fft16(real(v1), imag(v1), real(v3), imag(v3), real(v5), imag(v5), real(v7), imag(v7),
               real(v9), imag(v9), real(vB), imag(vB), real(vD), imag(vD), real(vF), imag(vF),
               real(vH), imag(vH), real(vJ), imag(vJ), real(vL), imag(vL), real(vN), imag(vN),
               real(vP), imag(vP), real(vR), imag(vR), real(vT), imag(vT), real(vV), imag(vV), fwd)
    or1, oi1, or2, oi2, or3, oi3, or4, oi4, or5, oi5, or6, oi6, or7, oi7, or8, oi8,
    or9, oi9, orA, oiA, orB, oiB, orC, oiC, orD, oiD, orE, oiE, orF, oiF, orG, oiG =
        _fft16(real(v2), imag(v2), real(v4), imag(v4), real(v6), imag(v6), real(v8), imag(v8),
               real(vA), imag(vA), real(vC), imag(vC), real(vE), imag(vE), real(vG), imag(vG),
               real(vI), imag(vI), real(vK), imag(vK), real(vM), imag(vM), real(vO), imag(vO),
               real(vQ), imag(vQ), real(vS), imag(vS), real(vU), imag(vU), real(vW), imag(vW), fwd)
    c8 = 0.70710678118654752f0
    ca = 0.98078528040323045f0; sa = 0.19509032201612827f0    # cos/sin(π/16)
    cb = 0.92387953251128676f0; sb = 0.38268343236508977f0    # cos/sin(2π/16)
    cc = 0.83146961230254524f0; sc = 0.55557023301960222f0    # cos/sin(3π/16)
    t2r, t2i = _twq(or2, oi2, ca, sa, fwd)
    t3r, t3i = _twq(or3, oi3, cb, sb, fwd)
    t4r, t4i = _twq(or4, oi4, cc, sc, fwd)
    t5r, t5i = _twq(or5, oi5, c8, c8, fwd)
    t6r, t6i = _twq(or6, oi6, sc, cc, fwd)
    t7r, t7i = _twq(or7, oi7, sb, cb, fwd)
    t8r, t8i = _twq(or8, oi8, sa, ca, fwd)
    t9r = FWD ? oi9 : -oi9                                    # k = 8: ∓i
    t9i = FWD ? -or9 : or9
    tAr, tAi = _twq(orA, oiA, -sa, ca, fwd)
    tBr, tBi = _twq(orB, oiB, -sb, cb, fwd)
    tCr, tCi = _twq(orC, oiC, -sc, cc, fwd)
    tDr, tDi = _twq(orD, oiD, -c8, c8, fwd)
    tEr, tEi = _twq(orE, oiE, -cc, sc, fwd)
    tFr, tFi = _twq(orF, oiF, -cb, sb, fwd)
    tGr, tGi = _twq(orG, oiG, -ca, sa, fwd)
    (er1 + or1, ei1 + oi1, er2 + t2r, ei2 + t2i, er3 + t3r, ei3 + t3i, er4 + t4r, ei4 + t4i,
     er5 + t5r, ei5 + t5i, er6 + t6r, ei6 + t6i, er7 + t7r, ei7 + t7i, er8 + t8r, ei8 + t8i,
     er9 + t9r, ei9 + t9i, erA + tAr, eiA + tAi, erB + tBr, eiB + tBi, erC + tCr, eiC + tCi,
     erD + tDr, eiD + tDi, erE + tEr, eiE + tEi, erF + tFr, eiF + tFi, erG + tGr, eiG + tGi,
     er1 - or1, ei1 - oi1, er2 - t2r, ei2 - t2i, er3 - t3r, ei3 - t3i, er4 - t4r, ei4 - t4i,
     er5 - t5r, ei5 - t5i, er6 - t6r, ei6 - t6i, er7 - t7r, ei7 - t7i, er8 - t8r, ei8 - t8i,
     er9 - t9r, ei9 - t9i, erA - tAr, eiA - tAi, erB - tBr, eiB - tBi, erC - tCr, eiC - tCi,
     erD - tDr, eiD - tDi, erE - tEr, eiE - tEi, erF - tFr, eiF - tFi, erG - tGr, eiG - tGi)
end

# ---- n = 8192 v4 = 32(p) × 8(w) × 32(l): 256 threads × 32 regs, register FFT32, NO shuffles -----
# Model: model_8192v4 (3.0e-15). pos = l + 32w + 256p; k = ka + 32kw + 256kl. cuFFT's own
# vector_fft<8192, EPT<32>> shape (256T × 80 regs × 33 KB plane, profiled 2026-07-03): the l-dim
# FFT32 runs in REGISTERS after a natural-order ex2 (col l ⊻ ka, no brev5) — thread t' = j reads
# its own row → _fft32 → stores land coalesced with no 3rd exchange. Both exchanges r/i-split on
# ONE 32 KB Float32 plane → 2 blocks/SM (v2's 64 KB complex plane = 1 block/SM was latency-bound:
# 0.62; the v2 lane-shuffle FFT32 = 320 shfl/thread cost 31.7 µs of 125 — measured by surgery).
# Phase-2 twiddle FACTORED: ω8192^{l·j} = ω8192^{l·ka} (mid table, first 1024 entries = 8 KB) ·
# ω256^{l·kw} (the wt table re-read coalesced) — the fused 64 KB mid table thrashed L1 beside the
# 66 KB shared carveout (10.2 µs measured). Launch with maxregs=128 (2 blocks × 256T × 128 = the
# whole regfile; default 90 regs spills 32 B and costs 46%). Golden history: v2 0.62, v3 (r/i
# split + shuffles) 0.52, v4b (register FFT32, fused table) 0.78, v4f (this) 0.844 raw on galen.
function shuffle8192!(data, lwre, lwim, wtre, wtim, mwre, mwim, fwd::Val{FWD}) where {FWD}
    t = threadIdx().x - Int32(1)
    l = t % Int32(32)
    w2 = t ÷ Int32(32)
    base = (blockIdx().x - Int32(1)) * Int32(8192)
    sh = CuStaticSharedArray(Float32, 8192)
    @inbounds begin
        x1 = data[base + t + 1];               x2 = data[base + t + Int32(256) + 1]
        x3 = data[base + t + Int32(512) + 1];  x4 = data[base + t + Int32(768) + 1]
        x5 = data[base + t + Int32(1024) + 1]; x6 = data[base + t + Int32(1280) + 1]
        x7 = data[base + t + Int32(1536) + 1]; x8 = data[base + t + Int32(1792) + 1]
        x9 = data[base + t + Int32(2048) + 1]; xA = data[base + t + Int32(2304) + 1]
        xB = data[base + t + Int32(2560) + 1]; xC = data[base + t + Int32(2816) + 1]
        xD = data[base + t + Int32(3072) + 1]; xE = data[base + t + Int32(3328) + 1]
        xF = data[base + t + Int32(3584) + 1]; xG = data[base + t + Int32(3840) + 1]
        xH = data[base + t + Int32(4096) + 1]; xI = data[base + t + Int32(4352) + 1]
        xJ = data[base + t + Int32(4608) + 1]; xK = data[base + t + Int32(4864) + 1]
        xL = data[base + t + Int32(5120) + 1]; xM = data[base + t + Int32(5376) + 1]
        xN = data[base + t + Int32(5632) + 1]; xO = data[base + t + Int32(5888) + 1]
        xP = data[base + t + Int32(6144) + 1]; xQ = data[base + t + Int32(6400) + 1]
        xR = data[base + t + Int32(6656) + 1]; xS = data[base + t + Int32(6912) + 1]
        xT = data[base + t + Int32(7168) + 1]; xU = data[base + t + Int32(7424) + 1]
        xV = data[base + t + Int32(7680) + 1]; xW = data[base + t + Int32(7936) + 1]
        ar1, ai1, ar2, ai2, ar3, ai3, ar4, ai4, ar5, ai5, ar6, ai6, ar7, ai7, ar8, ai8,
        br1, bi1, br2, bi2, br3, bi3, br4, bi4, br5, bi5, br6, bi6, br7, bi7, br8, bi8,
        cr1, ci1, cr2, ci2, cr3, ci3, cr4, ci4, cr5, ci5, cr6, ci6, cr7, ci7, cr8, ci8,
        dr1, di1, dr2, di2, dr3, di3, dr4, di4, dr5, di5, dr6, di6, dr7, di7, dr8, di8 =
            _fft32(x1, x2, x3, x4, x5, x6, x7, x8, x9, xA, xB, xC, xD, xE, xF, xG,
                   xH, xI, xJ, xK, xL, xM, xN, xO, xP, xQ, xR, xS, xT, xU, xV, xW, fwd)
        wb = w2 * Int32(32)
        ar2, ai2 = _cmul(ar2, ai2, wtre[wb + 2], wtim[wb + 2])
        ar3, ai3 = _cmul(ar3, ai3, wtre[wb + 3], wtim[wb + 3])
        ar4, ai4 = _cmul(ar4, ai4, wtre[wb + 4], wtim[wb + 4])
        ar5, ai5 = _cmul(ar5, ai5, wtre[wb + 5], wtim[wb + 5])
        ar6, ai6 = _cmul(ar6, ai6, wtre[wb + 6], wtim[wb + 6])
        ar7, ai7 = _cmul(ar7, ai7, wtre[wb + 7], wtim[wb + 7])
        ar8, ai8 = _cmul(ar8, ai8, wtre[wb + 8], wtim[wb + 8])
        br1, bi1 = _cmul(br1, bi1, wtre[wb + 9], wtim[wb + 9])
        br2, bi2 = _cmul(br2, bi2, wtre[wb + 10], wtim[wb + 10])
        br3, bi3 = _cmul(br3, bi3, wtre[wb + 11], wtim[wb + 11])
        br4, bi4 = _cmul(br4, bi4, wtre[wb + 12], wtim[wb + 12])
        br5, bi5 = _cmul(br5, bi5, wtre[wb + 13], wtim[wb + 13])
        br6, bi6 = _cmul(br6, bi6, wtre[wb + 14], wtim[wb + 14])
        br7, bi7 = _cmul(br7, bi7, wtre[wb + 15], wtim[wb + 15])
        br8, bi8 = _cmul(br8, bi8, wtre[wb + 16], wtim[wb + 16])
        cr1, ci1 = _cmul(cr1, ci1, wtre[wb + 17], wtim[wb + 17])
        cr2, ci2 = _cmul(cr2, ci2, wtre[wb + 18], wtim[wb + 18])
        cr3, ci3 = _cmul(cr3, ci3, wtre[wb + 19], wtim[wb + 19])
        cr4, ci4 = _cmul(cr4, ci4, wtre[wb + 20], wtim[wb + 20])
        cr5, ci5 = _cmul(cr5, ci5, wtre[wb + 21], wtim[wb + 21])
        cr6, ci6 = _cmul(cr6, ci6, wtre[wb + 22], wtim[wb + 22])
        cr7, ci7 = _cmul(cr7, ci7, wtre[wb + 23], wtim[wb + 23])
        cr8, ci8 = _cmul(cr8, ci8, wtre[wb + 24], wtim[wb + 24])
        dr1, di1 = _cmul(dr1, di1, wtre[wb + 25], wtim[wb + 25])
        dr2, di2 = _cmul(dr2, di2, wtre[wb + 26], wtim[wb + 26])
        dr3, di3 = _cmul(dr3, di3, wtre[wb + 27], wtim[wb + 27])
        dr4, di4 = _cmul(dr4, di4, wtre[wb + 28], wtim[wb + 28])
        dr5, di5 = _cmul(dr5, di5, wtre[wb + 29], wtim[wb + 29])
        dr6, di6 = _cmul(dr6, di6, wtre[wb + 30], wtim[wb + 30])
        dr7, di7 = _cmul(dr7, di7, wtre[wb + 31], wtim[wb + 31])
        dr8, di8 = _cmul(dr8, di8, wtre[wb + 32], wtim[wb + 32])
        eb = wb * Int32(32)
        ka0 = w2 << 2
        a0 = ka0 * Int32(32)
        xa = l ⊻ ka0
        b0 = a0 + Int32(32);  xb = xa ⊻ Int32(1)
        c0 = a0 + Int32(64);  xc = xa ⊻ Int32(2)
        d0 = a0 + Int32(96);  xd = xa ⊻ Int32(3)
        sh[eb + l + 1] = ar1
        sh[eb + Int32(32) + (l ⊻ Int32(1)) + 1] = ar2
        sh[eb + Int32(64) + (l ⊻ Int32(2)) + 1] = ar3
        sh[eb + Int32(96) + (l ⊻ Int32(3)) + 1] = ar4
        sh[eb + Int32(128) + (l ⊻ Int32(4)) + 1] = ar5
        sh[eb + Int32(160) + (l ⊻ Int32(5)) + 1] = ar6
        sh[eb + Int32(192) + (l ⊻ Int32(6)) + 1] = ar7
        sh[eb + Int32(224) + (l ⊻ Int32(7)) + 1] = ar8
        sh[eb + Int32(256) + (l ⊻ Int32(8)) + 1] = br1
        sh[eb + Int32(288) + (l ⊻ Int32(9)) + 1] = br2
        sh[eb + Int32(320) + (l ⊻ Int32(10)) + 1] = br3
        sh[eb + Int32(352) + (l ⊻ Int32(11)) + 1] = br4
        sh[eb + Int32(384) + (l ⊻ Int32(12)) + 1] = br5
        sh[eb + Int32(416) + (l ⊻ Int32(13)) + 1] = br6
        sh[eb + Int32(448) + (l ⊻ Int32(14)) + 1] = br7
        sh[eb + Int32(480) + (l ⊻ Int32(15)) + 1] = br8
        sh[eb + Int32(512) + (l ⊻ Int32(16)) + 1] = cr1
        sh[eb + Int32(544) + (l ⊻ Int32(17)) + 1] = cr2
        sh[eb + Int32(576) + (l ⊻ Int32(18)) + 1] = cr3
        sh[eb + Int32(608) + (l ⊻ Int32(19)) + 1] = cr4
        sh[eb + Int32(640) + (l ⊻ Int32(20)) + 1] = cr5
        sh[eb + Int32(672) + (l ⊻ Int32(21)) + 1] = cr6
        sh[eb + Int32(704) + (l ⊻ Int32(22)) + 1] = cr7
        sh[eb + Int32(736) + (l ⊻ Int32(23)) + 1] = cr8
        sh[eb + Int32(768) + (l ⊻ Int32(24)) + 1] = dr1
        sh[eb + Int32(800) + (l ⊻ Int32(25)) + 1] = dr2
        sh[eb + Int32(832) + (l ⊻ Int32(26)) + 1] = dr3
        sh[eb + Int32(864) + (l ⊻ Int32(27)) + 1] = dr4
        sh[eb + Int32(896) + (l ⊻ Int32(28)) + 1] = dr5
        sh[eb + Int32(928) + (l ⊻ Int32(29)) + 1] = dr6
        sh[eb + Int32(960) + (l ⊻ Int32(30)) + 1] = dr7
        sh[eb + Int32(992) + (l ⊻ Int32(31)) + 1] = dr8
        sync_threads()
        ar1 = sh[a0 + xa + 1]
        ar2 = sh[a0 + Int32(1024) + xa + 1]
        ar3 = sh[a0 + Int32(2048) + xa + 1]
        ar4 = sh[a0 + Int32(3072) + xa + 1]
        ar5 = sh[a0 + Int32(4096) + xa + 1]
        ar6 = sh[a0 + Int32(5120) + xa + 1]
        ar7 = sh[a0 + Int32(6144) + xa + 1]
        ar8 = sh[a0 + Int32(7168) + xa + 1]
        br1 = sh[b0 + xb + 1]
        br2 = sh[b0 + Int32(1024) + xb + 1]
        br3 = sh[b0 + Int32(2048) + xb + 1]
        br4 = sh[b0 + Int32(3072) + xb + 1]
        br5 = sh[b0 + Int32(4096) + xb + 1]
        br6 = sh[b0 + Int32(5120) + xb + 1]
        br7 = sh[b0 + Int32(6144) + xb + 1]
        br8 = sh[b0 + Int32(7168) + xb + 1]
        cr1 = sh[c0 + xc + 1]
        cr2 = sh[c0 + Int32(1024) + xc + 1]
        cr3 = sh[c0 + Int32(2048) + xc + 1]
        cr4 = sh[c0 + Int32(3072) + xc + 1]
        cr5 = sh[c0 + Int32(4096) + xc + 1]
        cr6 = sh[c0 + Int32(5120) + xc + 1]
        cr7 = sh[c0 + Int32(6144) + xc + 1]
        cr8 = sh[c0 + Int32(7168) + xc + 1]
        dr1 = sh[d0 + xd + 1]
        dr2 = sh[d0 + Int32(1024) + xd + 1]
        dr3 = sh[d0 + Int32(2048) + xd + 1]
        dr4 = sh[d0 + Int32(3072) + xd + 1]
        dr5 = sh[d0 + Int32(4096) + xd + 1]
        dr6 = sh[d0 + Int32(5120) + xd + 1]
        dr7 = sh[d0 + Int32(6144) + xd + 1]
        dr8 = sh[d0 + Int32(7168) + xd + 1]
        sync_threads()
        sh[eb + l + 1] = ai1
        sh[eb + Int32(32) + (l ⊻ Int32(1)) + 1] = ai2
        sh[eb + Int32(64) + (l ⊻ Int32(2)) + 1] = ai3
        sh[eb + Int32(96) + (l ⊻ Int32(3)) + 1] = ai4
        sh[eb + Int32(128) + (l ⊻ Int32(4)) + 1] = ai5
        sh[eb + Int32(160) + (l ⊻ Int32(5)) + 1] = ai6
        sh[eb + Int32(192) + (l ⊻ Int32(6)) + 1] = ai7
        sh[eb + Int32(224) + (l ⊻ Int32(7)) + 1] = ai8
        sh[eb + Int32(256) + (l ⊻ Int32(8)) + 1] = bi1
        sh[eb + Int32(288) + (l ⊻ Int32(9)) + 1] = bi2
        sh[eb + Int32(320) + (l ⊻ Int32(10)) + 1] = bi3
        sh[eb + Int32(352) + (l ⊻ Int32(11)) + 1] = bi4
        sh[eb + Int32(384) + (l ⊻ Int32(12)) + 1] = bi5
        sh[eb + Int32(416) + (l ⊻ Int32(13)) + 1] = bi6
        sh[eb + Int32(448) + (l ⊻ Int32(14)) + 1] = bi7
        sh[eb + Int32(480) + (l ⊻ Int32(15)) + 1] = bi8
        sh[eb + Int32(512) + (l ⊻ Int32(16)) + 1] = ci1
        sh[eb + Int32(544) + (l ⊻ Int32(17)) + 1] = ci2
        sh[eb + Int32(576) + (l ⊻ Int32(18)) + 1] = ci3
        sh[eb + Int32(608) + (l ⊻ Int32(19)) + 1] = ci4
        sh[eb + Int32(640) + (l ⊻ Int32(20)) + 1] = ci5
        sh[eb + Int32(672) + (l ⊻ Int32(21)) + 1] = ci6
        sh[eb + Int32(704) + (l ⊻ Int32(22)) + 1] = ci7
        sh[eb + Int32(736) + (l ⊻ Int32(23)) + 1] = ci8
        sh[eb + Int32(768) + (l ⊻ Int32(24)) + 1] = di1
        sh[eb + Int32(800) + (l ⊻ Int32(25)) + 1] = di2
        sh[eb + Int32(832) + (l ⊻ Int32(26)) + 1] = di3
        sh[eb + Int32(864) + (l ⊻ Int32(27)) + 1] = di4
        sh[eb + Int32(896) + (l ⊻ Int32(28)) + 1] = di5
        sh[eb + Int32(928) + (l ⊻ Int32(29)) + 1] = di6
        sh[eb + Int32(960) + (l ⊻ Int32(30)) + 1] = di7
        sh[eb + Int32(992) + (l ⊻ Int32(31)) + 1] = di8
        sync_threads()
        ai1 = sh[a0 + xa + 1]
        ai2 = sh[a0 + Int32(1024) + xa + 1]
        ai3 = sh[a0 + Int32(2048) + xa + 1]
        ai4 = sh[a0 + Int32(3072) + xa + 1]
        ai5 = sh[a0 + Int32(4096) + xa + 1]
        ai6 = sh[a0 + Int32(5120) + xa + 1]
        ai7 = sh[a0 + Int32(6144) + xa + 1]
        ai8 = sh[a0 + Int32(7168) + xa + 1]
        bi1 = sh[b0 + xb + 1]
        bi2 = sh[b0 + Int32(1024) + xb + 1]
        bi3 = sh[b0 + Int32(2048) + xb + 1]
        bi4 = sh[b0 + Int32(3072) + xb + 1]
        bi5 = sh[b0 + Int32(4096) + xb + 1]
        bi6 = sh[b0 + Int32(5120) + xb + 1]
        bi7 = sh[b0 + Int32(6144) + xb + 1]
        bi8 = sh[b0 + Int32(7168) + xb + 1]
        ci1 = sh[c0 + xc + 1]
        ci2 = sh[c0 + Int32(1024) + xc + 1]
        ci3 = sh[c0 + Int32(2048) + xc + 1]
        ci4 = sh[c0 + Int32(3072) + xc + 1]
        ci5 = sh[c0 + Int32(4096) + xc + 1]
        ci6 = sh[c0 + Int32(5120) + xc + 1]
        ci7 = sh[c0 + Int32(6144) + xc + 1]
        ci8 = sh[c0 + Int32(7168) + xc + 1]
        di1 = sh[d0 + xd + 1]
        di2 = sh[d0 + Int32(1024) + xd + 1]
        di3 = sh[d0 + Int32(2048) + xd + 1]
        di4 = sh[d0 + Int32(3072) + xd + 1]
        di5 = sh[d0 + Int32(4096) + xd + 1]
        di6 = sh[d0 + Int32(5120) + xd + 1]
        di7 = sh[d0 + Int32(6144) + xd + 1]
        di8 = sh[d0 + Int32(7168) + xd + 1]
        ar1, ai1, ar2, ai2, ar3, ai3, ar4, ai4, ar5, ai5, ar6, ai6, ar7, ai7, ar8, ai8 =
            _fft8(ar1, ai1, ar2, ai2, ar3, ai3, ar4, ai4, ar5, ai5, ar6, ai6, ar7, ai7, ar8, ai8, fwd)
        br1, bi1, br2, bi2, br3, bi3, br4, bi4, br5, bi5, br6, bi6, br7, bi7, br8, bi8 =
            _fft8(br1, bi1, br2, bi2, br3, bi3, br4, bi4, br5, bi5, br6, bi6, br7, bi7, br8, bi8, fwd)
        cr1, ci1, cr2, ci2, cr3, ci3, cr4, ci4, cr5, ci5, cr6, ci6, cr7, ci7, cr8, ci8 =
            _fft8(cr1, ci1, cr2, ci2, cr3, ci3, cr4, ci4, cr5, ci5, cr6, ci6, cr7, ci7, cr8, ci8, fwd)
        dr1, di1, dr2, di2, dr3, di3, dr4, di4, dr5, di5, dr6, di6, dr7, di7, dr8, di8 =
            _fft8(dr1, di1, dr2, di2, dr3, di3, dr4, di4, dr5, di5, dr6, di6, dr7, di7, dr8, di8, fwd)
        kw2r = wtre[Int32(33) + l];  kw2i = wtim[Int32(33) + l]
        kw3r = wtre[Int32(65) + l];  kw3i = wtim[Int32(65) + l]
        kw4r = wtre[Int32(97) + l];  kw4i = wtim[Int32(97) + l]
        kw5r = wtre[Int32(129) + l]; kw5i = wtim[Int32(129) + l]
        kw6r = wtre[Int32(161) + l]; kw6i = wtim[Int32(161) + l]
        kw7r = wtre[Int32(193) + l]; kw7i = wtim[Int32(193) + l]
        kw8r = wtre[Int32(225) + l]; kw8i = wtim[Int32(225) + l]
        m0 = a0 + l
        war = mwre[m0 + 1]; wai = mwim[m0 + 1]
        ar1, ai1 = _cmul(ar1, ai1, war, wai)
        ar2, ai2 = _cmul(ar2, ai2, war, wai); ar2, ai2 = _cmul(ar2, ai2, kw2r, kw2i)
        ar3, ai3 = _cmul(ar3, ai3, war, wai); ar3, ai3 = _cmul(ar3, ai3, kw3r, kw3i)
        ar4, ai4 = _cmul(ar4, ai4, war, wai); ar4, ai4 = _cmul(ar4, ai4, kw4r, kw4i)
        ar5, ai5 = _cmul(ar5, ai5, war, wai); ar5, ai5 = _cmul(ar5, ai5, kw5r, kw5i)
        ar6, ai6 = _cmul(ar6, ai6, war, wai); ar6, ai6 = _cmul(ar6, ai6, kw6r, kw6i)
        ar7, ai7 = _cmul(ar7, ai7, war, wai); ar7, ai7 = _cmul(ar7, ai7, kw7r, kw7i)
        ar8, ai8 = _cmul(ar8, ai8, war, wai); ar8, ai8 = _cmul(ar8, ai8, kw8r, kw8i)
        wb2r = mwre[m0 + Int32(32) + 1]; wb2i = mwim[m0 + Int32(32) + 1]
        br1, bi1 = _cmul(br1, bi1, wb2r, wb2i)
        br2, bi2 = _cmul(br2, bi2, wb2r, wb2i); br2, bi2 = _cmul(br2, bi2, kw2r, kw2i)
        br3, bi3 = _cmul(br3, bi3, wb2r, wb2i); br3, bi3 = _cmul(br3, bi3, kw3r, kw3i)
        br4, bi4 = _cmul(br4, bi4, wb2r, wb2i); br4, bi4 = _cmul(br4, bi4, kw4r, kw4i)
        br5, bi5 = _cmul(br5, bi5, wb2r, wb2i); br5, bi5 = _cmul(br5, bi5, kw5r, kw5i)
        br6, bi6 = _cmul(br6, bi6, wb2r, wb2i); br6, bi6 = _cmul(br6, bi6, kw6r, kw6i)
        br7, bi7 = _cmul(br7, bi7, wb2r, wb2i); br7, bi7 = _cmul(br7, bi7, kw7r, kw7i)
        br8, bi8 = _cmul(br8, bi8, wb2r, wb2i); br8, bi8 = _cmul(br8, bi8, kw8r, kw8i)
        wcr = mwre[m0 + Int32(64) + 1]; wci = mwim[m0 + Int32(64) + 1]
        cr1, ci1 = _cmul(cr1, ci1, wcr, wci)
        cr2, ci2 = _cmul(cr2, ci2, wcr, wci); cr2, ci2 = _cmul(cr2, ci2, kw2r, kw2i)
        cr3, ci3 = _cmul(cr3, ci3, wcr, wci); cr3, ci3 = _cmul(cr3, ci3, kw3r, kw3i)
        cr4, ci4 = _cmul(cr4, ci4, wcr, wci); cr4, ci4 = _cmul(cr4, ci4, kw4r, kw4i)
        cr5, ci5 = _cmul(cr5, ci5, wcr, wci); cr5, ci5 = _cmul(cr5, ci5, kw5r, kw5i)
        cr6, ci6 = _cmul(cr6, ci6, wcr, wci); cr6, ci6 = _cmul(cr6, ci6, kw6r, kw6i)
        cr7, ci7 = _cmul(cr7, ci7, wcr, wci); cr7, ci7 = _cmul(cr7, ci7, kw7r, kw7i)
        cr8, ci8 = _cmul(cr8, ci8, wcr, wci); cr8, ci8 = _cmul(cr8, ci8, kw8r, kw8i)
        wdr = mwre[m0 + Int32(96) + 1]; wdi = mwim[m0 + Int32(96) + 1]
        dr1, di1 = _cmul(dr1, di1, wdr, wdi)
        dr2, di2 = _cmul(dr2, di2, wdr, wdi); dr2, di2 = _cmul(dr2, di2, kw2r, kw2i)
        dr3, di3 = _cmul(dr3, di3, wdr, wdi); dr3, di3 = _cmul(dr3, di3, kw3r, kw3i)
        dr4, di4 = _cmul(dr4, di4, wdr, wdi); dr4, di4 = _cmul(dr4, di4, kw4r, kw4i)
        dr5, di5 = _cmul(dr5, di5, wdr, wdi); dr5, di5 = _cmul(dr5, di5, kw5r, kw5i)
        dr6, di6 = _cmul(dr6, di6, wdr, wdi); dr6, di6 = _cmul(dr6, di6, kw6r, kw6i)
        dr7, di7 = _cmul(dr7, di7, wdr, wdi); dr7, di7 = _cmul(dr7, di7, kw7r, kw7i)
        dr8, di8 = _cmul(dr8, di8, wdr, wdi); dr8, di8 = _cmul(dr8, di8, kw8r, kw8i)
        s0 = t * Int32(32)
        sync_threads()
        sh[a0 + xa + 1] = ar1
        sh[a0 + Int32(1024) + xa + 1] = ar2
        sh[a0 + Int32(2048) + xa + 1] = ar3
        sh[a0 + Int32(3072) + xa + 1] = ar4
        sh[a0 + Int32(4096) + xa + 1] = ar5
        sh[a0 + Int32(5120) + xa + 1] = ar6
        sh[a0 + Int32(6144) + xa + 1] = ar7
        sh[a0 + Int32(7168) + xa + 1] = ar8
        sh[b0 + xb + 1] = br1
        sh[b0 + Int32(1024) + xb + 1] = br2
        sh[b0 + Int32(2048) + xb + 1] = br3
        sh[b0 + Int32(3072) + xb + 1] = br4
        sh[b0 + Int32(4096) + xb + 1] = br5
        sh[b0 + Int32(5120) + xb + 1] = br6
        sh[b0 + Int32(6144) + xb + 1] = br7
        sh[b0 + Int32(7168) + xb + 1] = br8
        sh[c0 + xc + 1] = cr1
        sh[c0 + Int32(1024) + xc + 1] = cr2
        sh[c0 + Int32(2048) + xc + 1] = cr3
        sh[c0 + Int32(3072) + xc + 1] = cr4
        sh[c0 + Int32(4096) + xc + 1] = cr5
        sh[c0 + Int32(5120) + xc + 1] = cr6
        sh[c0 + Int32(6144) + xc + 1] = cr7
        sh[c0 + Int32(7168) + xc + 1] = cr8
        sh[d0 + xd + 1] = dr1
        sh[d0 + Int32(1024) + xd + 1] = dr2
        sh[d0 + Int32(2048) + xd + 1] = dr3
        sh[d0 + Int32(3072) + xd + 1] = dr4
        sh[d0 + Int32(4096) + xd + 1] = dr5
        sh[d0 + Int32(5120) + xd + 1] = dr6
        sh[d0 + Int32(6144) + xd + 1] = dr7
        sh[d0 + Int32(7168) + xd + 1] = dr8
        sync_threads()
        gr1 = sh[s0 + l + 1]
        gr2 = sh[s0 + (l ⊻ Int32(1)) + 1]
        gr3 = sh[s0 + (l ⊻ Int32(2)) + 1]
        gr4 = sh[s0 + (l ⊻ Int32(3)) + 1]
        gr5 = sh[s0 + (l ⊻ Int32(4)) + 1]
        gr6 = sh[s0 + (l ⊻ Int32(5)) + 1]
        gr7 = sh[s0 + (l ⊻ Int32(6)) + 1]
        gr8 = sh[s0 + (l ⊻ Int32(7)) + 1]
        gr9 = sh[s0 + (l ⊻ Int32(8)) + 1]
        gr10 = sh[s0 + (l ⊻ Int32(9)) + 1]
        gr11 = sh[s0 + (l ⊻ Int32(10)) + 1]
        gr12 = sh[s0 + (l ⊻ Int32(11)) + 1]
        gr13 = sh[s0 + (l ⊻ Int32(12)) + 1]
        gr14 = sh[s0 + (l ⊻ Int32(13)) + 1]
        gr15 = sh[s0 + (l ⊻ Int32(14)) + 1]
        gr16 = sh[s0 + (l ⊻ Int32(15)) + 1]
        gr17 = sh[s0 + (l ⊻ Int32(16)) + 1]
        gr18 = sh[s0 + (l ⊻ Int32(17)) + 1]
        gr19 = sh[s0 + (l ⊻ Int32(18)) + 1]
        gr20 = sh[s0 + (l ⊻ Int32(19)) + 1]
        gr21 = sh[s0 + (l ⊻ Int32(20)) + 1]
        gr22 = sh[s0 + (l ⊻ Int32(21)) + 1]
        gr23 = sh[s0 + (l ⊻ Int32(22)) + 1]
        gr24 = sh[s0 + (l ⊻ Int32(23)) + 1]
        gr25 = sh[s0 + (l ⊻ Int32(24)) + 1]
        gr26 = sh[s0 + (l ⊻ Int32(25)) + 1]
        gr27 = sh[s0 + (l ⊻ Int32(26)) + 1]
        gr28 = sh[s0 + (l ⊻ Int32(27)) + 1]
        gr29 = sh[s0 + (l ⊻ Int32(28)) + 1]
        gr30 = sh[s0 + (l ⊻ Int32(29)) + 1]
        gr31 = sh[s0 + (l ⊻ Int32(30)) + 1]
        gr32 = sh[s0 + (l ⊻ Int32(31)) + 1]
        sync_threads()
        sh[a0 + xa + 1] = ai1
        sh[a0 + Int32(1024) + xa + 1] = ai2
        sh[a0 + Int32(2048) + xa + 1] = ai3
        sh[a0 + Int32(3072) + xa + 1] = ai4
        sh[a0 + Int32(4096) + xa + 1] = ai5
        sh[a0 + Int32(5120) + xa + 1] = ai6
        sh[a0 + Int32(6144) + xa + 1] = ai7
        sh[a0 + Int32(7168) + xa + 1] = ai8
        sh[b0 + xb + 1] = bi1
        sh[b0 + Int32(1024) + xb + 1] = bi2
        sh[b0 + Int32(2048) + xb + 1] = bi3
        sh[b0 + Int32(3072) + xb + 1] = bi4
        sh[b0 + Int32(4096) + xb + 1] = bi5
        sh[b0 + Int32(5120) + xb + 1] = bi6
        sh[b0 + Int32(6144) + xb + 1] = bi7
        sh[b0 + Int32(7168) + xb + 1] = bi8
        sh[c0 + xc + 1] = ci1
        sh[c0 + Int32(1024) + xc + 1] = ci2
        sh[c0 + Int32(2048) + xc + 1] = ci3
        sh[c0 + Int32(3072) + xc + 1] = ci4
        sh[c0 + Int32(4096) + xc + 1] = ci5
        sh[c0 + Int32(5120) + xc + 1] = ci6
        sh[c0 + Int32(6144) + xc + 1] = ci7
        sh[c0 + Int32(7168) + xc + 1] = ci8
        sh[d0 + xd + 1] = di1
        sh[d0 + Int32(1024) + xd + 1] = di2
        sh[d0 + Int32(2048) + xd + 1] = di3
        sh[d0 + Int32(3072) + xd + 1] = di4
        sh[d0 + Int32(4096) + xd + 1] = di5
        sh[d0 + Int32(5120) + xd + 1] = di6
        sh[d0 + Int32(6144) + xd + 1] = di7
        sh[d0 + Int32(7168) + xd + 1] = di8
        sync_threads()
        x1 = complex(gr1, sh[s0 + l + 1])
        x2 = complex(gr2, sh[s0 + (l ⊻ Int32(1)) + 1])
        x3 = complex(gr3, sh[s0 + (l ⊻ Int32(2)) + 1])
        x4 = complex(gr4, sh[s0 + (l ⊻ Int32(3)) + 1])
        x5 = complex(gr5, sh[s0 + (l ⊻ Int32(4)) + 1])
        x6 = complex(gr6, sh[s0 + (l ⊻ Int32(5)) + 1])
        x7 = complex(gr7, sh[s0 + (l ⊻ Int32(6)) + 1])
        x8 = complex(gr8, sh[s0 + (l ⊻ Int32(7)) + 1])
        x9 = complex(gr9, sh[s0 + (l ⊻ Int32(8)) + 1])
        xA = complex(gr10, sh[s0 + (l ⊻ Int32(9)) + 1])
        xB = complex(gr11, sh[s0 + (l ⊻ Int32(10)) + 1])
        xC = complex(gr12, sh[s0 + (l ⊻ Int32(11)) + 1])
        xD = complex(gr13, sh[s0 + (l ⊻ Int32(12)) + 1])
        xE = complex(gr14, sh[s0 + (l ⊻ Int32(13)) + 1])
        xF = complex(gr15, sh[s0 + (l ⊻ Int32(14)) + 1])
        xG = complex(gr16, sh[s0 + (l ⊻ Int32(15)) + 1])
        xH = complex(gr17, sh[s0 + (l ⊻ Int32(16)) + 1])
        xI = complex(gr18, sh[s0 + (l ⊻ Int32(17)) + 1])
        xJ = complex(gr19, sh[s0 + (l ⊻ Int32(18)) + 1])
        xK = complex(gr20, sh[s0 + (l ⊻ Int32(19)) + 1])
        xL = complex(gr21, sh[s0 + (l ⊻ Int32(20)) + 1])
        xM = complex(gr22, sh[s0 + (l ⊻ Int32(21)) + 1])
        xN = complex(gr23, sh[s0 + (l ⊻ Int32(22)) + 1])
        xO = complex(gr24, sh[s0 + (l ⊻ Int32(23)) + 1])
        xP = complex(gr25, sh[s0 + (l ⊻ Int32(24)) + 1])
        xQ = complex(gr26, sh[s0 + (l ⊻ Int32(25)) + 1])
        xR = complex(gr27, sh[s0 + (l ⊻ Int32(26)) + 1])
        xS = complex(gr28, sh[s0 + (l ⊻ Int32(27)) + 1])
        xT = complex(gr29, sh[s0 + (l ⊻ Int32(28)) + 1])
        xU = complex(gr30, sh[s0 + (l ⊻ Int32(29)) + 1])
        xV = complex(gr31, sh[s0 + (l ⊻ Int32(30)) + 1])
        xW = complex(gr32, sh[s0 + (l ⊻ Int32(31)) + 1])
        ar1, ai1, ar2, ai2, ar3, ai3, ar4, ai4, ar5, ai5, ar6, ai6, ar7, ai7, ar8, ai8,
        br1, bi1, br2, bi2, br3, bi3, br4, bi4, br5, bi5, br6, bi6, br7, bi7, br8, bi8,
        cr1, ci1, cr2, ci2, cr3, ci3, cr4, ci4, cr5, ci5, cr6, ci6, cr7, ci7, cr8, ci8,
        dr1, di1, dr2, di2, dr3, di3, dr4, di4, dr5, di5, dr6, di6, dr7, di7, dr8, di8 =
            _fft32(x1, x2, x3, x4, x5, x6, x7, x8, x9, xA, xB, xC, xD, xE, xF, xG,
                   xH, xI, xJ, xK, xL, xM, xN, xO, xP, xQ, xR, xS, xT, xU, xV, xW, fwd)
        data[base + t + 1]               = complex(ar1, ai1)
        data[base + t + Int32(256) + 1]  = complex(ar2, ai2)
        data[base + t + Int32(512) + 1]  = complex(ar3, ai3)
        data[base + t + Int32(768) + 1]  = complex(ar4, ai4)
        data[base + t + Int32(1024) + 1] = complex(ar5, ai5)
        data[base + t + Int32(1280) + 1] = complex(ar6, ai6)
        data[base + t + Int32(1536) + 1] = complex(ar7, ai7)
        data[base + t + Int32(1792) + 1] = complex(ar8, ai8)
        data[base + t + Int32(2048) + 1] = complex(br1, bi1)
        data[base + t + Int32(2304) + 1] = complex(br2, bi2)
        data[base + t + Int32(2560) + 1] = complex(br3, bi3)
        data[base + t + Int32(2816) + 1] = complex(br4, bi4)
        data[base + t + Int32(3072) + 1] = complex(br5, bi5)
        data[base + t + Int32(3328) + 1] = complex(br6, bi6)
        data[base + t + Int32(3584) + 1] = complex(br7, bi7)
        data[base + t + Int32(3840) + 1] = complex(br8, bi8)
        data[base + t + Int32(4096) + 1] = complex(cr1, ci1)
        data[base + t + Int32(4352) + 1] = complex(cr2, ci2)
        data[base + t + Int32(4608) + 1] = complex(cr3, ci3)
        data[base + t + Int32(4864) + 1] = complex(cr4, ci4)
        data[base + t + Int32(5120) + 1] = complex(cr5, ci5)
        data[base + t + Int32(5376) + 1] = complex(cr6, ci6)
        data[base + t + Int32(5632) + 1] = complex(cr7, ci7)
        data[base + t + Int32(5888) + 1] = complex(cr8, ci8)
        data[base + t + Int32(6144) + 1] = complex(dr1, di1)
        data[base + t + Int32(6400) + 1] = complex(dr2, di2)
        data[base + t + Int32(6656) + 1] = complex(dr3, di3)
        data[base + t + Int32(6912) + 1] = complex(dr4, di4)
        data[base + t + Int32(7168) + 1] = complex(dr5, di5)
        data[base + t + Int32(7424) + 1] = complex(dr6, di6)
        data[base + t + Int32(7680) + 1] = complex(dr7, di7)
        data[base + t + Int32(7936) + 1] = complex(dr8, di8)
    end
    nothing
end

# ---- n = 16384 = 32(p) × 16(w) × 32(l): 512 threads × 32 regs, register FFT32s ------------------
# Model: model_16384 (4.3e-15). The v4 design scaled once more: DFT16 over w between two register
# FFT32s, r/i-split exchanges on ONE 64 KB dynamic F32 plane (needs the >48 KB opt-in attribute →
# precompiled kern at construction, @noinline vs the 1.12 host-JIT segfault), factored
# ω16384^{l·j} = ω16384^{l·ka} (mid, first 1024) · ω512^{l·kw} (wt re-read coalesced). 1 block/SM,
# 16 warps. Two-pass is arithmetically capped at 0.77 here (cuFFT streams 573 GB/s effective in
# ONE kernel — profiled 1024T EPT16, 66 KB padded plane); this lands 0.893 on galen (was 0.36).
function shuffle16384!(data, lwre, lwim, wtre, wtim, mwre, mwim, fwd::Val{FWD}) where {FWD}
    t = threadIdx().x - Int32(1)
    l = t % Int32(32)
    w2 = t ÷ Int32(32)
    base = (blockIdx().x - Int32(1)) * Int32(16384)
    sh = CuDynamicSharedArray(Float32, 16384)
    @inbounds begin
        x1 = data[base + t + 1];                x2 = data[base + t + Int32(512) + 1]
        x3 = data[base + t + Int32(1024) + 1];  x4 = data[base + t + Int32(1536) + 1]
        x5 = data[base + t + Int32(2048) + 1];  x6 = data[base + t + Int32(2560) + 1]
        x7 = data[base + t + Int32(3072) + 1];  x8 = data[base + t + Int32(3584) + 1]
        x9 = data[base + t + Int32(4096) + 1];  xA = data[base + t + Int32(4608) + 1]
        xB = data[base + t + Int32(5120) + 1];  xC = data[base + t + Int32(5632) + 1]
        xD = data[base + t + Int32(6144) + 1];  xE = data[base + t + Int32(6656) + 1]
        xF = data[base + t + Int32(7168) + 1];  xG = data[base + t + Int32(7680) + 1]
        xH = data[base + t + Int32(8192) + 1];  xI = data[base + t + Int32(8704) + 1]
        xJ = data[base + t + Int32(9216) + 1];  xK = data[base + t + Int32(9728) + 1]
        xL = data[base + t + Int32(10240) + 1]; xM = data[base + t + Int32(10752) + 1]
        xN = data[base + t + Int32(11264) + 1]; xO = data[base + t + Int32(11776) + 1]
        xP = data[base + t + Int32(12288) + 1]; xQ = data[base + t + Int32(12800) + 1]
        xR = data[base + t + Int32(13312) + 1]; xS = data[base + t + Int32(13824) + 1]
        xT = data[base + t + Int32(14336) + 1]; xU = data[base + t + Int32(14848) + 1]
        xV = data[base + t + Int32(15360) + 1]; xW = data[base + t + Int32(15872) + 1]
        # FFT32 over p; outputs ka = 0..31 in banks a..d of 8
        ar1, ai1, ar2, ai2, ar3, ai3, ar4, ai4, ar5, ai5, ar6, ai6, ar7, ai7, ar8, ai8,
        br1, bi1, br2, bi2, br3, bi3, br4, bi4, br5, bi5, br6, bi6, br7, bi7, br8, bi8,
        cr1, ci1, cr2, ci2, cr3, ci3, cr4, ci4, cr5, ci5, cr6, ci6, cr7, ci7, cr8, ci8,
        dr1, di1, dr2, di2, dr3, di3, dr4, di4, dr5, di5, dr6, di6, dr7, di7, dr8, di8 =
            _fft32(x1, x2, x3, x4, x5, x6, x7, x8, x9, xA, xB, xC, xD, xE, xF, xG,
                   xH, xI, xJ, xK, xL, xM, xN, xO, xP, xQ, xR, xS, xT, xU, xV, xW, fwd)
        wb = w2 * Int32(32)                      # ω512^{w·ka}, [w*32 + ka] (broadcast)
        ar2, ai2 = _cmul(ar2, ai2, wtre[wb + 2], wtim[wb + 2])
        ar3, ai3 = _cmul(ar3, ai3, wtre[wb + 3], wtim[wb + 3])
        ar4, ai4 = _cmul(ar4, ai4, wtre[wb + 4], wtim[wb + 4])
        ar5, ai5 = _cmul(ar5, ai5, wtre[wb + 5], wtim[wb + 5])
        ar6, ai6 = _cmul(ar6, ai6, wtre[wb + 6], wtim[wb + 6])
        ar7, ai7 = _cmul(ar7, ai7, wtre[wb + 7], wtim[wb + 7])
        ar8, ai8 = _cmul(ar8, ai8, wtre[wb + 8], wtim[wb + 8])
        br1, bi1 = _cmul(br1, bi1, wtre[wb + 9], wtim[wb + 9])
        br2, bi2 = _cmul(br2, bi2, wtre[wb + 10], wtim[wb + 10])
        br3, bi3 = _cmul(br3, bi3, wtre[wb + 11], wtim[wb + 11])
        br4, bi4 = _cmul(br4, bi4, wtre[wb + 12], wtim[wb + 12])
        br5, bi5 = _cmul(br5, bi5, wtre[wb + 13], wtim[wb + 13])
        br6, bi6 = _cmul(br6, bi6, wtre[wb + 14], wtim[wb + 14])
        br7, bi7 = _cmul(br7, bi7, wtre[wb + 15], wtim[wb + 15])
        br8, bi8 = _cmul(br8, bi8, wtre[wb + 16], wtim[wb + 16])
        cr1, ci1 = _cmul(cr1, ci1, wtre[wb + 17], wtim[wb + 17])
        cr2, ci2 = _cmul(cr2, ci2, wtre[wb + 18], wtim[wb + 18])
        cr3, ci3 = _cmul(cr3, ci3, wtre[wb + 19], wtim[wb + 19])
        cr4, ci4 = _cmul(cr4, ci4, wtre[wb + 20], wtim[wb + 20])
        cr5, ci5 = _cmul(cr5, ci5, wtre[wb + 21], wtim[wb + 21])
        cr6, ci6 = _cmul(cr6, ci6, wtre[wb + 22], wtim[wb + 22])
        cr7, ci7 = _cmul(cr7, ci7, wtre[wb + 23], wtim[wb + 23])
        cr8, ci8 = _cmul(cr8, ci8, wtre[wb + 24], wtim[wb + 24])
        dr1, di1 = _cmul(dr1, di1, wtre[wb + 25], wtim[wb + 25])
        dr2, di2 = _cmul(dr2, di2, wtre[wb + 26], wtim[wb + 26])
        dr3, di3 = _cmul(dr3, di3, wtre[wb + 27], wtim[wb + 27])
        dr4, di4 = _cmul(dr4, di4, wtre[wb + 28], wtim[wb + 28])
        dr5, di5 = _cmul(dr5, di5, wtre[wb + 29], wtim[wb + 29])
        dr6, di6 = _cmul(dr6, di6, wtre[wb + 30], wtim[wb + 30])
        dr7, di7 = _cmul(dr7, di7, wtre[wb + 31], wtim[wb + 31])
        dr8, di8 = _cmul(dr8, di8, wtre[wb + 32], wtim[wb + 32])
        # ex1 write r: row = 32w2 + ka (512 rows); addr = row·32 + (l ⊻ ka)
        eb = wb * Int32(32)
        sh[eb + l + 1] = ar1
        sh[eb + Int32(32) + (l ⊻ Int32(1)) + 1] = ar2
        sh[eb + Int32(64) + (l ⊻ Int32(2)) + 1] = ar3
        sh[eb + Int32(96) + (l ⊻ Int32(3)) + 1] = ar4
        sh[eb + Int32(128) + (l ⊻ Int32(4)) + 1] = ar5
        sh[eb + Int32(160) + (l ⊻ Int32(5)) + 1] = ar6
        sh[eb + Int32(192) + (l ⊻ Int32(6)) + 1] = ar7
        sh[eb + Int32(224) + (l ⊻ Int32(7)) + 1] = ar8
        sh[eb + Int32(256) + (l ⊻ Int32(8)) + 1] = br1
        sh[eb + Int32(288) + (l ⊻ Int32(9)) + 1] = br2
        sh[eb + Int32(320) + (l ⊻ Int32(10)) + 1] = br3
        sh[eb + Int32(352) + (l ⊻ Int32(11)) + 1] = br4
        sh[eb + Int32(384) + (l ⊻ Int32(12)) + 1] = br5
        sh[eb + Int32(416) + (l ⊻ Int32(13)) + 1] = br6
        sh[eb + Int32(448) + (l ⊻ Int32(14)) + 1] = br7
        sh[eb + Int32(480) + (l ⊻ Int32(15)) + 1] = br8
        sh[eb + Int32(512) + (l ⊻ Int32(16)) + 1] = cr1
        sh[eb + Int32(544) + (l ⊻ Int32(17)) + 1] = cr2
        sh[eb + Int32(576) + (l ⊻ Int32(18)) + 1] = cr3
        sh[eb + Int32(608) + (l ⊻ Int32(19)) + 1] = cr4
        sh[eb + Int32(640) + (l ⊻ Int32(20)) + 1] = cr5
        sh[eb + Int32(672) + (l ⊻ Int32(21)) + 1] = cr6
        sh[eb + Int32(704) + (l ⊻ Int32(22)) + 1] = cr7
        sh[eb + Int32(736) + (l ⊻ Int32(23)) + 1] = cr8
        sh[eb + Int32(768) + (l ⊻ Int32(24)) + 1] = dr1
        sh[eb + Int32(800) + (l ⊻ Int32(25)) + 1] = dr2
        sh[eb + Int32(832) + (l ⊻ Int32(26)) + 1] = dr3
        sh[eb + Int32(864) + (l ⊻ Int32(27)) + 1] = dr4
        sh[eb + Int32(896) + (l ⊻ Int32(28)) + 1] = dr5
        sh[eb + Int32(928) + (l ⊻ Int32(29)) + 1] = dr6
        sh[eb + Int32(960) + (l ⊻ Int32(30)) + 1] = dr7
        sh[eb + Int32(992) + (l ⊻ Int32(31)) + 1] = dr8
        sync_threads()
        # ex1 read: ka = 2w2 + d, rows 32w + ka (+1024/w); col l ⊻ ka = xa ⊻ d
        ka0 = w2 << 1
        rb0 = ka0 * Int32(32);  xa = l ⊻ ka0
        rb1 = rb0 + Int32(32);  xb = xa ⊻ Int32(1)
        er1 = sh[rb0 + xa + 1]
        er2 = sh[rb0 + Int32(1024) + xa + 1]
        er3 = sh[rb0 + Int32(2048) + xa + 1]
        er4 = sh[rb0 + Int32(3072) + xa + 1]
        er5 = sh[rb0 + Int32(4096) + xa + 1]
        er6 = sh[rb0 + Int32(5120) + xa + 1]
        er7 = sh[rb0 + Int32(6144) + xa + 1]
        er8 = sh[rb0 + Int32(7168) + xa + 1]
        er9 = sh[rb0 + Int32(8192) + xa + 1]
        erA = sh[rb0 + Int32(9216) + xa + 1]
        erB = sh[rb0 + Int32(10240) + xa + 1]
        erC = sh[rb0 + Int32(11264) + xa + 1]
        erD = sh[rb0 + Int32(12288) + xa + 1]
        erE = sh[rb0 + Int32(13312) + xa + 1]
        erF = sh[rb0 + Int32(14336) + xa + 1]
        erG = sh[rb0 + Int32(15360) + xa + 1]
        fr1 = sh[rb1 + xb + 1]
        fr2 = sh[rb1 + Int32(1024) + xb + 1]
        fr3 = sh[rb1 + Int32(2048) + xb + 1]
        fr4 = sh[rb1 + Int32(3072) + xb + 1]
        fr5 = sh[rb1 + Int32(4096) + xb + 1]
        fr6 = sh[rb1 + Int32(5120) + xb + 1]
        fr7 = sh[rb1 + Int32(6144) + xb + 1]
        fr8 = sh[rb1 + Int32(7168) + xb + 1]
        fr9 = sh[rb1 + Int32(8192) + xb + 1]
        frA = sh[rb1 + Int32(9216) + xb + 1]
        frB = sh[rb1 + Int32(10240) + xb + 1]
        frC = sh[rb1 + Int32(11264) + xb + 1]
        frD = sh[rb1 + Int32(12288) + xb + 1]
        frE = sh[rb1 + Int32(13312) + xb + 1]
        frF = sh[rb1 + Int32(14336) + xb + 1]
        frG = sh[rb1 + Int32(15360) + xb + 1]
        sync_threads()
        # ex1 write + read i-phase (same addresses)
        sh[eb + l + 1] = ai1
        sh[eb + Int32(32) + (l ⊻ Int32(1)) + 1] = ai2
        sh[eb + Int32(64) + (l ⊻ Int32(2)) + 1] = ai3
        sh[eb + Int32(96) + (l ⊻ Int32(3)) + 1] = ai4
        sh[eb + Int32(128) + (l ⊻ Int32(4)) + 1] = ai5
        sh[eb + Int32(160) + (l ⊻ Int32(5)) + 1] = ai6
        sh[eb + Int32(192) + (l ⊻ Int32(6)) + 1] = ai7
        sh[eb + Int32(224) + (l ⊻ Int32(7)) + 1] = ai8
        sh[eb + Int32(256) + (l ⊻ Int32(8)) + 1] = bi1
        sh[eb + Int32(288) + (l ⊻ Int32(9)) + 1] = bi2
        sh[eb + Int32(320) + (l ⊻ Int32(10)) + 1] = bi3
        sh[eb + Int32(352) + (l ⊻ Int32(11)) + 1] = bi4
        sh[eb + Int32(384) + (l ⊻ Int32(12)) + 1] = bi5
        sh[eb + Int32(416) + (l ⊻ Int32(13)) + 1] = bi6
        sh[eb + Int32(448) + (l ⊻ Int32(14)) + 1] = bi7
        sh[eb + Int32(480) + (l ⊻ Int32(15)) + 1] = bi8
        sh[eb + Int32(512) + (l ⊻ Int32(16)) + 1] = ci1
        sh[eb + Int32(544) + (l ⊻ Int32(17)) + 1] = ci2
        sh[eb + Int32(576) + (l ⊻ Int32(18)) + 1] = ci3
        sh[eb + Int32(608) + (l ⊻ Int32(19)) + 1] = ci4
        sh[eb + Int32(640) + (l ⊻ Int32(20)) + 1] = ci5
        sh[eb + Int32(672) + (l ⊻ Int32(21)) + 1] = ci6
        sh[eb + Int32(704) + (l ⊻ Int32(22)) + 1] = ci7
        sh[eb + Int32(736) + (l ⊻ Int32(23)) + 1] = ci8
        sh[eb + Int32(768) + (l ⊻ Int32(24)) + 1] = di1
        sh[eb + Int32(800) + (l ⊻ Int32(25)) + 1] = di2
        sh[eb + Int32(832) + (l ⊻ Int32(26)) + 1] = di3
        sh[eb + Int32(864) + (l ⊻ Int32(27)) + 1] = di4
        sh[eb + Int32(896) + (l ⊻ Int32(28)) + 1] = di5
        sh[eb + Int32(928) + (l ⊻ Int32(29)) + 1] = di6
        sh[eb + Int32(960) + (l ⊻ Int32(30)) + 1] = di7
        sh[eb + Int32(992) + (l ⊻ Int32(31)) + 1] = di8
        sync_threads()
        ei1 = sh[rb0 + xa + 1]
        ei2 = sh[rb0 + Int32(1024) + xa + 1]
        ei3 = sh[rb0 + Int32(2048) + xa + 1]
        ei4 = sh[rb0 + Int32(3072) + xa + 1]
        ei5 = sh[rb0 + Int32(4096) + xa + 1]
        ei6 = sh[rb0 + Int32(5120) + xa + 1]
        ei7 = sh[rb0 + Int32(6144) + xa + 1]
        ei8 = sh[rb0 + Int32(7168) + xa + 1]
        ei9 = sh[rb0 + Int32(8192) + xa + 1]
        eiA = sh[rb0 + Int32(9216) + xa + 1]
        eiB = sh[rb0 + Int32(10240) + xa + 1]
        eiC = sh[rb0 + Int32(11264) + xa + 1]
        eiD = sh[rb0 + Int32(12288) + xa + 1]
        eiE = sh[rb0 + Int32(13312) + xa + 1]
        eiF = sh[rb0 + Int32(14336) + xa + 1]
        eiG = sh[rb0 + Int32(15360) + xa + 1]
        fi1 = sh[rb1 + xb + 1]
        fi2 = sh[rb1 + Int32(1024) + xb + 1]
        fi3 = sh[rb1 + Int32(2048) + xb + 1]
        fi4 = sh[rb1 + Int32(3072) + xb + 1]
        fi5 = sh[rb1 + Int32(4096) + xb + 1]
        fi6 = sh[rb1 + Int32(5120) + xb + 1]
        fi7 = sh[rb1 + Int32(6144) + xb + 1]
        fi8 = sh[rb1 + Int32(7168) + xb + 1]
        fi9 = sh[rb1 + Int32(8192) + xb + 1]
        fiA = sh[rb1 + Int32(9216) + xb + 1]
        fiB = sh[rb1 + Int32(10240) + xb + 1]
        fiC = sh[rb1 + Int32(11264) + xb + 1]
        fiD = sh[rb1 + Int32(12288) + xb + 1]
        fiE = sh[rb1 + Int32(13312) + xb + 1]
        fiF = sh[rb1 + Int32(14336) + xb + 1]
        fiG = sh[rb1 + Int32(15360) + xb + 1]
        # DFT16 over w per d (slot 16d + kw) + factored ω16384^{l·(ka+32kw)} =
        # ω16384^{l·ka} (mid table, first 1024 entries) · ω512^{l·kw} (wt, coalesced)
        er1, ei1, er2, ei2, er3, ei3, er4, ei4, er5, ei5, er6, ei6, er7, ei7, er8, ei8,
        er9, ei9, erA, eiA, erB, eiB, erC, eiC, erD, eiD, erE, eiE, erF, eiF, erG, eiG =
            _fft16(er1, ei1, er2, ei2, er3, ei3, er4, ei4, er5, ei5, er6, ei6, er7, ei7, er8, ei8,
                   er9, ei9, erA, eiA, erB, eiB, erC, eiC, erD, eiD, erE, eiE, erF, eiF, erG, eiG, fwd)
        fr1, fi1, fr2, fi2, fr3, fi3, fr4, fi4, fr5, fi5, fr6, fi6, fr7, fi7, fr8, fi8,
        fr9, fi9, frA, fiA, frB, fiB, frC, fiC, frD, fiD, frE, fiE, frF, fiF, frG, fiG =
            _fft16(fr1, fi1, fr2, fi2, fr3, fi3, fr4, fi4, fr5, fi5, fr6, fi6, fr7, fi7, fr8, fi8,
                   fr9, fi9, frA, fiA, frB, fiB, frC, fiC, frD, fiD, frE, fiE, frF, fiF, frG, fiG, fwd)
        kw2r = wtre[Int32(33) + l]; kw2i = wtim[Int32(33) + l]
        kw3r = wtre[Int32(65) + l]; kw3i = wtim[Int32(65) + l]
        kw4r = wtre[Int32(97) + l]; kw4i = wtim[Int32(97) + l]
        kw5r = wtre[Int32(129) + l]; kw5i = wtim[Int32(129) + l]
        kw6r = wtre[Int32(161) + l]; kw6i = wtim[Int32(161) + l]
        kw7r = wtre[Int32(193) + l]; kw7i = wtim[Int32(193) + l]
        kw8r = wtre[Int32(225) + l]; kw8i = wtim[Int32(225) + l]
        kw9r = wtre[Int32(257) + l]; kw9i = wtim[Int32(257) + l]
        kwAr = wtre[Int32(289) + l]; kwAi = wtim[Int32(289) + l]
        kwBr = wtre[Int32(321) + l]; kwBi = wtim[Int32(321) + l]
        kwCr = wtre[Int32(353) + l]; kwCi = wtim[Int32(353) + l]
        kwDr = wtre[Int32(385) + l]; kwDi = wtim[Int32(385) + l]
        kwEr = wtre[Int32(417) + l]; kwEi = wtim[Int32(417) + l]
        kwFr = wtre[Int32(449) + l]; kwFi = wtim[Int32(449) + l]
        kwGr = wtre[Int32(481) + l]; kwGi = wtim[Int32(481) + l]
        m0 = rb0 + l
        war = mwre[m0 + 1]; wai = mwim[m0 + 1]
        er1, ei1 = _cmul(er1, ei1, war, wai)
        er2, ei2 = _cmul(er2, ei2, war, wai); er2, ei2 = _cmul(er2, ei2, kw2r, kw2i)
        er3, ei3 = _cmul(er3, ei3, war, wai); er3, ei3 = _cmul(er3, ei3, kw3r, kw3i)
        er4, ei4 = _cmul(er4, ei4, war, wai); er4, ei4 = _cmul(er4, ei4, kw4r, kw4i)
        er5, ei5 = _cmul(er5, ei5, war, wai); er5, ei5 = _cmul(er5, ei5, kw5r, kw5i)
        er6, ei6 = _cmul(er6, ei6, war, wai); er6, ei6 = _cmul(er6, ei6, kw6r, kw6i)
        er7, ei7 = _cmul(er7, ei7, war, wai); er7, ei7 = _cmul(er7, ei7, kw7r, kw7i)
        er8, ei8 = _cmul(er8, ei8, war, wai); er8, ei8 = _cmul(er8, ei8, kw8r, kw8i)
        er9, ei9 = _cmul(er9, ei9, war, wai); er9, ei9 = _cmul(er9, ei9, kw9r, kw9i)
        erA, eiA = _cmul(erA, eiA, war, wai); erA, eiA = _cmul(erA, eiA, kwAr, kwAi)
        erB, eiB = _cmul(erB, eiB, war, wai); erB, eiB = _cmul(erB, eiB, kwBr, kwBi)
        erC, eiC = _cmul(erC, eiC, war, wai); erC, eiC = _cmul(erC, eiC, kwCr, kwCi)
        erD, eiD = _cmul(erD, eiD, war, wai); erD, eiD = _cmul(erD, eiD, kwDr, kwDi)
        erE, eiE = _cmul(erE, eiE, war, wai); erE, eiE = _cmul(erE, eiE, kwEr, kwEi)
        erF, eiF = _cmul(erF, eiF, war, wai); erF, eiF = _cmul(erF, eiF, kwFr, kwFi)
        erG, eiG = _cmul(erG, eiG, war, wai); erG, eiG = _cmul(erG, eiG, kwGr, kwGi)
        wcr = mwre[m0 + Int32(32) + 1]; wci = mwim[m0 + Int32(32) + 1]
        fr1, fi1 = _cmul(fr1, fi1, wcr, wci)
        fr2, fi2 = _cmul(fr2, fi2, wcr, wci); fr2, fi2 = _cmul(fr2, fi2, kw2r, kw2i)
        fr3, fi3 = _cmul(fr3, fi3, wcr, wci); fr3, fi3 = _cmul(fr3, fi3, kw3r, kw3i)
        fr4, fi4 = _cmul(fr4, fi4, wcr, wci); fr4, fi4 = _cmul(fr4, fi4, kw4r, kw4i)
        fr5, fi5 = _cmul(fr5, fi5, wcr, wci); fr5, fi5 = _cmul(fr5, fi5, kw5r, kw5i)
        fr6, fi6 = _cmul(fr6, fi6, wcr, wci); fr6, fi6 = _cmul(fr6, fi6, kw6r, kw6i)
        fr7, fi7 = _cmul(fr7, fi7, wcr, wci); fr7, fi7 = _cmul(fr7, fi7, kw7r, kw7i)
        fr8, fi8 = _cmul(fr8, fi8, wcr, wci); fr8, fi8 = _cmul(fr8, fi8, kw8r, kw8i)
        fr9, fi9 = _cmul(fr9, fi9, wcr, wci); fr9, fi9 = _cmul(fr9, fi9, kw9r, kw9i)
        frA, fiA = _cmul(frA, fiA, wcr, wci); frA, fiA = _cmul(frA, fiA, kwAr, kwAi)
        frB, fiB = _cmul(frB, fiB, wcr, wci); frB, fiB = _cmul(frB, fiB, kwBr, kwBi)
        frC, fiC = _cmul(frC, fiC, wcr, wci); frC, fiC = _cmul(frC, fiC, kwCr, kwCi)
        frD, fiD = _cmul(frD, fiD, wcr, wci); frD, fiD = _cmul(frD, fiD, kwDr, kwDi)
        frE, fiE = _cmul(frE, fiE, wcr, wci); frE, fiE = _cmul(frE, fiE, kwEr, kwEi)
        frF, fiF = _cmul(frF, fiF, wcr, wci); frF, fiF = _cmul(frF, fiF, kwFr, kwFi)
        frG, fiG = _cmul(frG, fiG, wcr, wci); frG, fiG = _cmul(frG, fiG, kwGr, kwGi)
        s0 = t * Int32(32)
        sync_threads()
        # ex2 write r: row j = ka + 32kw (+1024/kw); addr = j·32 + (l ⊻ ka)
        sh[rb0 + xa + 1] = er1
        sh[rb0 + Int32(1024) + xa + 1] = er2
        sh[rb0 + Int32(2048) + xa + 1] = er3
        sh[rb0 + Int32(3072) + xa + 1] = er4
        sh[rb0 + Int32(4096) + xa + 1] = er5
        sh[rb0 + Int32(5120) + xa + 1] = er6
        sh[rb0 + Int32(6144) + xa + 1] = er7
        sh[rb0 + Int32(7168) + xa + 1] = er8
        sh[rb0 + Int32(8192) + xa + 1] = er9
        sh[rb0 + Int32(9216) + xa + 1] = erA
        sh[rb0 + Int32(10240) + xa + 1] = erB
        sh[rb0 + Int32(11264) + xa + 1] = erC
        sh[rb0 + Int32(12288) + xa + 1] = erD
        sh[rb0 + Int32(13312) + xa + 1] = erE
        sh[rb0 + Int32(14336) + xa + 1] = erF
        sh[rb0 + Int32(15360) + xa + 1] = erG
        sh[rb1 + xb + 1] = fr1
        sh[rb1 + Int32(1024) + xb + 1] = fr2
        sh[rb1 + Int32(2048) + xb + 1] = fr3
        sh[rb1 + Int32(3072) + xb + 1] = fr4
        sh[rb1 + Int32(4096) + xb + 1] = fr5
        sh[rb1 + Int32(5120) + xb + 1] = fr6
        sh[rb1 + Int32(6144) + xb + 1] = fr7
        sh[rb1 + Int32(7168) + xb + 1] = fr8
        sh[rb1 + Int32(8192) + xb + 1] = fr9
        sh[rb1 + Int32(9216) + xb + 1] = frA
        sh[rb1 + Int32(10240) + xb + 1] = frB
        sh[rb1 + Int32(11264) + xb + 1] = frC
        sh[rb1 + Int32(12288) + xb + 1] = frD
        sh[rb1 + Int32(13312) + xb + 1] = frE
        sh[rb1 + Int32(14336) + xb + 1] = frF
        sh[rb1 + Int32(15360) + xb + 1] = frG
        sync_threads()
        # own-row read (row = t, col c at l ⊻ c) — r then i, fused with register FFT32
        gr1 = sh[s0 + l + 1]
        gr2 = sh[s0 + (l ⊻ Int32(1)) + 1]
        gr3 = sh[s0 + (l ⊻ Int32(2)) + 1]
        gr4 = sh[s0 + (l ⊻ Int32(3)) + 1]
        gr5 = sh[s0 + (l ⊻ Int32(4)) + 1]
        gr6 = sh[s0 + (l ⊻ Int32(5)) + 1]
        gr7 = sh[s0 + (l ⊻ Int32(6)) + 1]
        gr8 = sh[s0 + (l ⊻ Int32(7)) + 1]
        gr9 = sh[s0 + (l ⊻ Int32(8)) + 1]
        gr10 = sh[s0 + (l ⊻ Int32(9)) + 1]
        gr11 = sh[s0 + (l ⊻ Int32(10)) + 1]
        gr12 = sh[s0 + (l ⊻ Int32(11)) + 1]
        gr13 = sh[s0 + (l ⊻ Int32(12)) + 1]
        gr14 = sh[s0 + (l ⊻ Int32(13)) + 1]
        gr15 = sh[s0 + (l ⊻ Int32(14)) + 1]
        gr16 = sh[s0 + (l ⊻ Int32(15)) + 1]
        gr17 = sh[s0 + (l ⊻ Int32(16)) + 1]
        gr18 = sh[s0 + (l ⊻ Int32(17)) + 1]
        gr19 = sh[s0 + (l ⊻ Int32(18)) + 1]
        gr20 = sh[s0 + (l ⊻ Int32(19)) + 1]
        gr21 = sh[s0 + (l ⊻ Int32(20)) + 1]
        gr22 = sh[s0 + (l ⊻ Int32(21)) + 1]
        gr23 = sh[s0 + (l ⊻ Int32(22)) + 1]
        gr24 = sh[s0 + (l ⊻ Int32(23)) + 1]
        gr25 = sh[s0 + (l ⊻ Int32(24)) + 1]
        gr26 = sh[s0 + (l ⊻ Int32(25)) + 1]
        gr27 = sh[s0 + (l ⊻ Int32(26)) + 1]
        gr28 = sh[s0 + (l ⊻ Int32(27)) + 1]
        gr29 = sh[s0 + (l ⊻ Int32(28)) + 1]
        gr30 = sh[s0 + (l ⊻ Int32(29)) + 1]
        gr31 = sh[s0 + (l ⊻ Int32(30)) + 1]
        gr32 = sh[s0 + (l ⊻ Int32(31)) + 1]
        sync_threads()
        sh[rb0 + xa + 1] = ei1
        sh[rb0 + Int32(1024) + xa + 1] = ei2
        sh[rb0 + Int32(2048) + xa + 1] = ei3
        sh[rb0 + Int32(3072) + xa + 1] = ei4
        sh[rb0 + Int32(4096) + xa + 1] = ei5
        sh[rb0 + Int32(5120) + xa + 1] = ei6
        sh[rb0 + Int32(6144) + xa + 1] = ei7
        sh[rb0 + Int32(7168) + xa + 1] = ei8
        sh[rb0 + Int32(8192) + xa + 1] = ei9
        sh[rb0 + Int32(9216) + xa + 1] = eiA
        sh[rb0 + Int32(10240) + xa + 1] = eiB
        sh[rb0 + Int32(11264) + xa + 1] = eiC
        sh[rb0 + Int32(12288) + xa + 1] = eiD
        sh[rb0 + Int32(13312) + xa + 1] = eiE
        sh[rb0 + Int32(14336) + xa + 1] = eiF
        sh[rb0 + Int32(15360) + xa + 1] = eiG
        sh[rb1 + xb + 1] = fi1
        sh[rb1 + Int32(1024) + xb + 1] = fi2
        sh[rb1 + Int32(2048) + xb + 1] = fi3
        sh[rb1 + Int32(3072) + xb + 1] = fi4
        sh[rb1 + Int32(4096) + xb + 1] = fi5
        sh[rb1 + Int32(5120) + xb + 1] = fi6
        sh[rb1 + Int32(6144) + xb + 1] = fi7
        sh[rb1 + Int32(7168) + xb + 1] = fi8
        sh[rb1 + Int32(8192) + xb + 1] = fi9
        sh[rb1 + Int32(9216) + xb + 1] = fiA
        sh[rb1 + Int32(10240) + xb + 1] = fiB
        sh[rb1 + Int32(11264) + xb + 1] = fiC
        sh[rb1 + Int32(12288) + xb + 1] = fiD
        sh[rb1 + Int32(13312) + xb + 1] = fiE
        sh[rb1 + Int32(14336) + xb + 1] = fiF
        sh[rb1 + Int32(15360) + xb + 1] = fiG
        sync_threads()
        x1 = complex(gr1, sh[s0 + l + 1])
        x2 = complex(gr2, sh[s0 + (l ⊻ Int32(1)) + 1])
        x3 = complex(gr3, sh[s0 + (l ⊻ Int32(2)) + 1])
        x4 = complex(gr4, sh[s0 + (l ⊻ Int32(3)) + 1])
        x5 = complex(gr5, sh[s0 + (l ⊻ Int32(4)) + 1])
        x6 = complex(gr6, sh[s0 + (l ⊻ Int32(5)) + 1])
        x7 = complex(gr7, sh[s0 + (l ⊻ Int32(6)) + 1])
        x8 = complex(gr8, sh[s0 + (l ⊻ Int32(7)) + 1])
        x9 = complex(gr9, sh[s0 + (l ⊻ Int32(8)) + 1])
        xA = complex(gr10, sh[s0 + (l ⊻ Int32(9)) + 1])
        xB = complex(gr11, sh[s0 + (l ⊻ Int32(10)) + 1])
        xC = complex(gr12, sh[s0 + (l ⊻ Int32(11)) + 1])
        xD = complex(gr13, sh[s0 + (l ⊻ Int32(12)) + 1])
        xE = complex(gr14, sh[s0 + (l ⊻ Int32(13)) + 1])
        xF = complex(gr15, sh[s0 + (l ⊻ Int32(14)) + 1])
        xG = complex(gr16, sh[s0 + (l ⊻ Int32(15)) + 1])
        xH = complex(gr17, sh[s0 + (l ⊻ Int32(16)) + 1])
        xI = complex(gr18, sh[s0 + (l ⊻ Int32(17)) + 1])
        xJ = complex(gr19, sh[s0 + (l ⊻ Int32(18)) + 1])
        xK = complex(gr20, sh[s0 + (l ⊻ Int32(19)) + 1])
        xL = complex(gr21, sh[s0 + (l ⊻ Int32(20)) + 1])
        xM = complex(gr22, sh[s0 + (l ⊻ Int32(21)) + 1])
        xN = complex(gr23, sh[s0 + (l ⊻ Int32(22)) + 1])
        xO = complex(gr24, sh[s0 + (l ⊻ Int32(23)) + 1])
        xP = complex(gr25, sh[s0 + (l ⊻ Int32(24)) + 1])
        xQ = complex(gr26, sh[s0 + (l ⊻ Int32(25)) + 1])
        xR = complex(gr27, sh[s0 + (l ⊻ Int32(26)) + 1])
        xS = complex(gr28, sh[s0 + (l ⊻ Int32(27)) + 1])
        xT = complex(gr29, sh[s0 + (l ⊻ Int32(28)) + 1])
        xU = complex(gr30, sh[s0 + (l ⊻ Int32(29)) + 1])
        xV = complex(gr31, sh[s0 + (l ⊻ Int32(30)) + 1])
        xW = complex(gr32, sh[s0 + (l ⊻ Int32(31)) + 1])
        ar1, ai1, ar2, ai2, ar3, ai3, ar4, ai4, ar5, ai5, ar6, ai6, ar7, ai7, ar8, ai8,
        br1, bi1, br2, bi2, br3, bi3, br4, bi4, br5, bi5, br6, bi6, br7, bi7, br8, bi8,
        cr1, ci1, cr2, ci2, cr3, ci3, cr4, ci4, cr5, ci5, cr6, ci6, cr7, ci7, cr8, ci8,
        dr1, di1, dr2, di2, dr3, di3, dr4, di4, dr5, di5, dr6, di6, dr7, di7, dr8, di8 =
            _fft32(x1, x2, x3, x4, x5, x6, x7, x8, x9, xA, xB, xC, xD, xE, xF, xG,
                   xH, xI, xJ, xK, xL, xM, xN, xO, xP, xQ, xR, xS, xT, xU, xV, xW, fwd)
        # coalesced store: y[t + 512kl], kl natural in banks a..d of 8
        data[base + t + 1] = complex(ar1, ai1)
        data[base + t + Int32(512) + 1] = complex(ar2, ai2)
        data[base + t + Int32(1024) + 1] = complex(ar3, ai3)
        data[base + t + Int32(1536) + 1] = complex(ar4, ai4)
        data[base + t + Int32(2048) + 1] = complex(ar5, ai5)
        data[base + t + Int32(2560) + 1] = complex(ar6, ai6)
        data[base + t + Int32(3072) + 1] = complex(ar7, ai7)
        data[base + t + Int32(3584) + 1] = complex(ar8, ai8)
        data[base + t + Int32(4096) + 1] = complex(br1, bi1)
        data[base + t + Int32(4608) + 1] = complex(br2, bi2)
        data[base + t + Int32(5120) + 1] = complex(br3, bi3)
        data[base + t + Int32(5632) + 1] = complex(br4, bi4)
        data[base + t + Int32(6144) + 1] = complex(br5, bi5)
        data[base + t + Int32(6656) + 1] = complex(br6, bi6)
        data[base + t + Int32(7168) + 1] = complex(br7, bi7)
        data[base + t + Int32(7680) + 1] = complex(br8, bi8)
        data[base + t + Int32(8192) + 1] = complex(cr1, ci1)
        data[base + t + Int32(8704) + 1] = complex(cr2, ci2)
        data[base + t + Int32(9216) + 1] = complex(cr3, ci3)
        data[base + t + Int32(9728) + 1] = complex(cr4, ci4)
        data[base + t + Int32(10240) + 1] = complex(cr5, ci5)
        data[base + t + Int32(10752) + 1] = complex(cr6, ci6)
        data[base + t + Int32(11264) + 1] = complex(cr7, ci7)
        data[base + t + Int32(11776) + 1] = complex(cr8, ci8)
        data[base + t + Int32(12288) + 1] = complex(dr1, di1)
        data[base + t + Int32(12800) + 1] = complex(dr2, di2)
        data[base + t + Int32(13312) + 1] = complex(dr3, di3)
        data[base + t + Int32(13824) + 1] = complex(dr4, di4)
        data[base + t + Int32(14336) + 1] = complex(dr5, di5)
        data[base + t + Int32(14848) + 1] = complex(dr6, di6)
        data[base + t + Int32(15360) + 1] = complex(dr7, di7)
        data[base + t + Int32(15872) + 1] = complex(dr8, di8)
    end
    nothing
end

# ---- host wrapper --------------------------------------------------------------------------------
struct ShuffleFFTW{V, FWD, K}
    n::Int
    lwre::V; lwim::V; wtre::V; wtim::V; mwre::V; mwim::V
    fwd::Val{FWD}
    kern::K                                      # precompiled kernel (16384: >48 KB shared opt-in)
end
function ShuffleFFTW(n::Int; inverse::Bool = false)
    W = n ÷ 256
    @assert W in (1, 2, 4, 8, 16, 32, 64)
    lw = lanefft_twiddles(Float32; inverse)
    wt = W == 64 ? wka32_twiddles(Float32, 16; inverse) :                # 16384: ω512 [w*32+ka]
         W == 32 ? wka32_twiddles(Float32, 8; inverse) :                 # 8192: ω256 [w*32+ka]
         W == 16 ? wka32_twiddles(Float32, 4; inverse) :                 # 4096: ω128 [w*32+ka]
         W > 1 ? w_twiddles(Float32, W; inverse) : (Float32[0.0f0], Float32[0.0f0])
    mw = mid_twiddles(Float32, W; inverse)                               # ω_{256W}^{l·j}
    if W >= 16                                   # 4096..16384 factor the mid twiddle: only
        mw = (mw[1][1:1024], mw[2][1:1024])      # ω^{l·ka} (ka ≤ 31) is read — 8 KB, L1-resident
    end
    d = (CuArray(lw[1]), CuArray(lw[2]), CuArray(wt[1]), CuArray(wt[2]),
         CuArray(mw[1]), CuArray(mw[2]))
    fwd = inverse ? Val(false) : Val(true)
    ShuffleFFTW(n, d..., fwd, n == 16384 ? _compile16384(d, fwd) : nothing)
end
@noinline function _compile16384(d, fwd)        # separate fn: inline @cuda expansion in the
    kern = @cuda launch = false maxregs = 128 shuffle16384!(CUDA.zeros(ComplexF32, 0), d..., fwd)
    attributes(kern.fun)[CUDA.FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES] = 65536  # constructor
    kern                                                                             # segfaults the 1.12 host JIT
end
function _launch(s::ShuffleFFTW, data, nb, fwd::Val)
    if s.n == 256
        @assert nb % 4 == 0
        @cuda threads = 128 blocks = (nb ÷ 4) shuffle256!(data, s.lwre, s.lwim, s.mwre, s.mwim, fwd)
    elseif s.n == 512
        @cuda threads = 64 blocks = nb shuffle512!(data, s.lwre, s.lwim, s.wtre, s.wtim, s.mwre, s.mwim, fwd)
    elseif s.n == 1024
        @cuda threads = 128 blocks = nb shuffle1024!(data, s.lwre, s.lwim, s.wtre, s.wtim, s.mwre, s.mwim, fwd)
    elseif s.n == 2048
        @cuda threads = 256 blocks = nb shuffle2048!(data, s.lwre, s.lwim, s.wtre, s.wtim, s.mwre, s.mwim, fwd)
    elseif s.n == 4096                           # 16 KB static shared, 4 blocks/SM at 128 regs
        @cuda threads = 128 blocks = nb maxregs = 128 shuffle4096!(data, s.lwre, s.lwim, s.wtre,
                                                                   s.wtim, s.mwre, s.mwim, fwd)
    elseif s.n == 8192                           # 32 KB static shared, 2 blocks/SM at 128 regs
        @cuda threads = 256 blocks = nb maxregs = 128 shuffle8192!(data, s.lwre, s.lwim, s.wtre,
                                                                   s.wtim, s.mwre, s.mwim, fwd)
    else                                         # 16384: 64 KB dynamic opt-in, 1 block/SM
        s.kern(data, s.lwre, s.lwim, s.wtre, s.wtim, s.mwre, s.mwim, fwd;
               threads = 512, blocks = nb, shmem = 65536)
    end
    nothing
end
(s::ShuffleFFTW)(data) = _launch(s, data, length(data) ÷ s.n, s.fwd)

# ---- golden + bench sweep -------------------------------------------------------------------------
let
    include(joinpath(@__DIR__, "poc_common.jl"))
    for n in (256, 512, 1024, 2048, 4096, 8192, 16384)
        k = ShuffleFFTW(n)
        err = golden_check(x -> (k(vec(x)); CUDA.synchronize(); x), n, 64)
        ki = ShuffleFFTW(n; inverse = true)
        xr = CUDA.rand(ComplexF32, n * 4); x0 = Array(xr)
        k(xr); ki(xr)
        einv = maximum(abs.(Array(xr) ./ Float32(n) .- x0)) / maximum(abs.(x0))
        ok = err <= 1.0f-6 && einv <= 1.0f-6
        @printf("n=%4d golden %.2e  inv-roundtrip %.2e %s\n", n, err, einv, ok ? "✓" : "✗ FAIL")
        ok || continue
        nb = 4_194_304 ÷ n                       # 32 MB working set (the L2-resident gate regime)
        xd = CUDA.rand(ComplexF32, n, nb)
        pc = plan_fft!(similar(xd), 1)
        m, _ = time_median_ns(() -> k(vec(xd)); reps = 150)
        mc, _ = time_median_ns(() -> (pc * xd; nothing); reps = 150)
        bytes = 2 * n * nb * 8
        @printf("n=%4d  shuffle %8.0f ns (%.0f GB/s)  cuFFT %8.0f ns  ratio %.3f\n",
                n, m, bytes / m, mc, mc / m)
    end
    println("clock: ", clock_state())
end
