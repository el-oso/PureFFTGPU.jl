# Four-step path for n > single-kernel range (arc-1 Phase B Task B3 — kernels).
#
# n = n1·n2 (n1 = 1 << (log2(n) >> 1), CPU FourStepPlan's split). With dim-1-only batched Stockham
# FFTs (stockham.jl), the derivation j = j1 + n1·j2, k = k2 + n2·k1 gives
#   y[k2 + n2·k1] = Σ_{j1} ω1^{j1·k1} · ω^{j1·k2} · ( Σ_{j2} X[j1, j2] · ω2^{j2·k2} )
# and the executable schedule (each FFT pass = one batched Stockham launch down dim 1):
#   T1:  x (n1×n2 view)      → S (n2×n1)          [tiled transpose]
#   F2:  FFT length n2 on S's n1·nbatch columns    [in-place]
#   T2W: S (n2×n1) → x (n1×n2), fused ω^{j1·k2}    [tiled transpose, twiddle on the write]
#   F1:  FFT length n1 on x's n2·nbatch columns    [in-place]
#   T3:  x (n1×n2) → S (n2×n1)                     [tiled transpose; S then holds y linearly]
#   cp:  S → x                                     [device memcpy]
# Three transposes are inherent to dim-1-only FFTs; their parity forces the final copy (recorded
# headroom: a strided-store FFT variant would remove T3+cp — do NOT chase before gate numbers).
#
# Twiddle table: W[k2 + n2·j1] = cispi(s·2·j1·k2/n), s = -1 forward / +1 inverse; the inner
# Stockham passes take their own (inverse-consistent) tables from stockham_twiddles.
#
# KA CPU-backend rule (see stockham.jl): locals don't survive @synchronize — the transpose kernels
# recompute their indices after the tile barrier.

const _TT = 16   # transpose tile (16×16 threads, Complex tile padded to kill bank conflicts)

function fourstep_twiddles(::Type{T}, n1::Int, n2::Int; inverse::Bool = false) where {T}
    s = inverse ? 2.0 : -2.0
    n = n1 * n2
    wre = Vector{T}(undef, n); wim = Vector{T}(undef, n)
    for j1 in 0:(n1 - 1), k2 in 0:(n2 - 1)
        w = cispi(s * j1 * k2 / n)
        wre[k2 + n2 * j1 + 1] = T(real(w))
        wim[k2 + n2 * j1 + 1] = T(imag(w))
    end
    (wre, wim)
end

# Factored form (mode :TW2): ω_n^{j1·k2} = ω_n^{j1·a} · ω_{n/32}^{j1·b} with k2 = a + 32b.
# The fused n-entry table STREAMS from global on the :TW pass (+50% pass-1 traffic; measured
# 20-25% of its time at L ≥ 512); the factored tables are 32·n1 and n/32 entries — L2-resident
# and reused across tiles/batches. Same trick as the family kernels' ω^{l·ka}·ω^{l·kw} factoring.
function fourstep_twiddles2(::Type{T}, n1::Int, n2::Int; inverse::Bool = false) where {T}
    s = inverse ? 2.0 : -2.0
    n = n1 * n2
    n2b = n2 ÷ 32
    are = Vector{T}(undef, 32n1); aim = Vector{T}(undef, 32n1)
    for j1 in 0:(n1 - 1), a in 0:31
        w = cispi(s * j1 * a / n)
        are[a + 32j1 + 1] = T(real(w)); aim[a + 32j1 + 1] = T(imag(w))
    end
    bre = Vector{T}(undef, n2b * n1); bim = Vector{T}(undef, n2b * n1)
    for j1 in 0:(n1 - 1), b in 0:(n2b - 1)
        w = cispi(s * j1 * b / (n ÷ 32))
        bre[b + n2b * j1 + 1] = T(real(w)); bim[b + n2b * j1 + 1] = T(imag(w))
    end
    (are, aim, bre, bim)
end

# dst[c, r, b] = src[r, c, b] — batched tiled transpose of (R, C) slices; ndrange
# (cld(R,_TT)·_TT, cld(C,_TT)·_TT, nbatch), workgroup (_TT, _TT, 1).
@kernel function _transpose_kernel!(dst, @Const(src))
    li, lj, _ = @index(Local, NTuple)
    gi, gj, gb = @index(Group, NTuple)
    tile = @localmem eltype(dst) (17, 16)
    R = Int32(size(src, 1)); C = Int32(size(src, 2))
    r = (Int32(gi) - Int32(1)) * Int32(16) + Int32(li)
    c = (Int32(gj) - Int32(1)) * Int32(16) + Int32(lj)
    if r <= R && c <= C
        @inbounds tile[li, lj] = src[r, c, gb]
    end
    @synchronize
    li, lj, _ = @index(Local, NTuple)
    gi, gj, gb = @index(Group, NTuple)
    R = Int32(size(src, 1)); C = Int32(size(src, 2))
    rt = (Int32(gj) - Int32(1)) * Int32(16) + Int32(li)     # transposed coords: read the tile swapped
    ct = (Int32(gi) - Int32(1)) * Int32(16) + Int32(lj)
    if rt <= C && ct <= R
        @inbounds dst[rt, ct, gb] = tile[lj, li]
    end
end

# T2W: dst[j1, k2, b] = src[k2, j1, b] · W[k2 + n2·j1] — the fused step-2 twiddle transpose.
# src is (n2, n1) slices, dst (n1, n2); W indexed exactly by src's linear layout.
@kernel function _transpose_twiddle_kernel!(dst, @Const(src), @Const(wre), @Const(wim))
    li, lj, _ = @index(Local, NTuple)
    gi, gj, gb = @index(Group, NTuple)
    tile = @localmem eltype(dst) (17, 16)
    R = Int32(size(src, 1)); C = Int32(size(src, 2))
    r = (Int32(gi) - Int32(1)) * Int32(16) + Int32(li)      # r = k2, c = j1
    c = (Int32(gj) - Int32(1)) * Int32(16) + Int32(lj)
    if r <= R && c <= C
        @inbounds begin
            v = src[r, c, gb]
            wr = wre[r + R * (c - 1)]; wi = wim[r + R * (c - 1)]
            tile[li, lj] = complex(muladd(real(v), wr, -(imag(v) * wi)),
                                   muladd(real(v), wi, imag(v) * wr))
        end
    end
    @synchronize
    li, lj, _ = @index(Local, NTuple)
    gi, gj, gb = @index(Group, NTuple)
    R = Int32(size(src, 1)); C = Int32(size(src, 2))
    rt = (Int32(gj) - Int32(1)) * Int32(16) + Int32(li)
    ct = (Int32(gi) - Int32(1)) * Int32(16) + Int32(lj)
    if rt <= C && ct <= R
        @inbounds dst[rt, ct, gb] = tile[lj, li]
    end
end

_tiles(R, C, nb) = (cld(R, _TT) * _TT, cld(C, _TT) * _TT, nb)

"""
Everything a four-step apply needs, prebuilt for (T, n, nbatch) on one backend. Buffers are NOT
held here (scratch is apply-time, Phase-1 discipline): `scratch` must be a device array with
`length == n*nbatch` (any shape; reshaped internally).
"""
struct FourStepKit{W, K1, K2, KT, KW}
    n::Int; n1::Int; n2::Int; nbatch::Int
    w1re::W; w1im::W        # inner Stockham tables, length n1
    w2re::W; w2im::W        # inner Stockham tables, length n2
    tre::W;  tim::W         # step-2 table, length n
    f1!::K1; f2!::K2        # Stockham launchers (dim-1, lengths n1 / n2)
    t!::KT; tw!::KW         # transpose kernels (plain / twiddle-fused)
end

function FourStepKit(backend, ::Type{T}, n::Int, nbatch::Int; inverse::Bool = false) where {T}
    l2 = trailing_zeros(n)
    (ispow2(n) && l2 >= 6) || throw(ArgumentError("four-step needs pow2 n ≥ 64, got $n"))
    n1 = 1 << (l2 >> 1); n2 = n ÷ n1
    (supported_single_kernel(T, n1) && supported_single_kernel(T, n2)) ||
        throw(ArgumentError("four-step split $n = $n1×$n2 exceeds the single-kernel range for $T"))
    up(v) = copyto!(KernelAbstractions.allocate(backend, T, length(v)), v)
    w1 = stockham_twiddles(T, n1; inverse); w2 = stockham_twiddles(T, n2; inverse)
    tw = fourstep_twiddles(T, n1, n2; inverse)
    FourStepKit(n, n1, n2, nbatch,
                up(w1[1]), up(w1[2]), up(w2[1]), up(w2[2]), up(tw[1]), up(tw[2]),
                stockham_kernel(backend, T, n1; inverse), stockham_kernel(backend, T, n2; inverse),
                _transpose_kernel!(backend, (_TT, _TT, 1)),
                _transpose_twiddle_kernel!(backend, (_TT, _TT, 1)))
end

# In-place four-step on x (length n·nbatch device array, batch-major columns); does NOT synchronize
# the backend (caller does, once). `scr` = device array, length n·nbatch.
function fourstep_apply!(k::FourStepKit, x, scr)
    n1, n2, nb = k.n1, k.n2, k.nbatch
    X3 = reshape(x, n1, n2, nb)                            # (j1, j2, b) view of x
    S3 = reshape(scr, n2, n1, nb)
    k.t!(S3, X3; ndrange = _tiles(n1, n2, nb))             # T1: S[j2, j1] = X[j1, j2]
    k.f2!(reshape(scr, n2, n1 * nb), k.w2re, k.w2im)       # F2: S[k2, j1]
    k.tw!(X3, S3, k.tre, k.tim; ndrange = _tiles(n2, n1, nb))  # T2W: X[j1, k2] = S·ω^{j1k2}
    k.f1!(reshape(x, n1, n2 * nb), k.w1re, k.w1im)         # F1: X[k1, k2]
    k.t!(S3, X3; ndrange = _tiles(n1, n2, nb))             # T3: S[k2, k1] = y linear
    copyto!(x, scr)
    x
end
