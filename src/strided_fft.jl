# 2-pass large-n path (arc-1 B3 redesign, user-approved 2026-07-02): the strided row-FFT kernel.
#
# The transpose-based four-step (fourstep.jl, kept as reference) makes 6 global sweeps and is
# bandwidth-capped at ~0.33× cuFFT. This kernel fuses transpose+FFT(+twiddle): a workgroup stages a
# W-row tile of an (R, L, nb) array in padded shared memory, FFTs the W length-L rows in-shared
# (same barrier-split radix stages as stockham.jl, reusing r4_read/r4_write!/r2_read/r2_write!),
# and stores through the tile — so large n needs exactly TWO sweeps:
#   pass 1 (mode :T, twiddle): src x  (n1, n2, nb) → dst scr (n2, n1, nb), scr[k2,j1] = FFT_n2(row j1)·ω^{j1k2}
#   pass 2 (mode :R, plain):   src scr (n2, n1, nb) → dst x  (n2, n1, nb), x[k2,k1] = FFT_n1(row k2)   (= y linear)
#
# Layout invariants (all stamped literal): threads = 256; W = (4096 F32 / 2048 F64) ÷ L rows per
# workgroup (shared 2 planes × W×(L+1) ≈ 33 KB, +1 pad kills tile bank conflicts); bpt = W·L/1024
# butterflies/thread/stage; global tiles are W-wide contiguous chunks (coalesced) on load AND store
# for both modes. Row counts R are powers of two ≥ 64 > W, so tiles never need row guards.
#
# KA CPU-backend rule (see stockham.jl): locals don't survive @synchronize — every barrier region
# recomputes its indices; butterfly registers cross via @private.

const _SFFT_TABLE = Dict{Tuple{Int, DataType, Int}, Any}()   # (L, T, W) → kernel fn

# Per-(L, T) tile width W: coalescing (wide W = wide contiguous chunks) vs occupancy (shared =
# 2·W·(L+1)·sizeof(T) per block) flips winner with L — measured, not derivable. Values below are
# the locked-clock eGPU (RTX 3050) sweep winners; B6 re-sweeps on the gate card and updates them.
const _SFFT_BEST_W = Dict{Tuple{Int, DataType}, Int}(
    # eGPU RTX 3050 locked-clock sweep 2026-07-02 (port/gpu_poc/RESULTS.md §W-sweep):
    (64, Float32) => 32, (128, Float32) => 16, (256, Float32) => 8,
    (512, Float32) => 8, (1024, Float32) => 4, (2048, Float32) => 2,
    (64, Float64) => 32, (128, Float64) => 16, (256, Float64) => 8,
    (512, Float64) => 4, (1024, Float64) => 2, (2048, Float64) => 1,
)

_sfft_w_candidates(L, ::Type{T}) where {T} = unique(filter(w -> w >= 1 &&
        2 * w * (L + 1) * sizeof(T) <= 49152, [2048 ÷ L, 4096 ÷ L, 8192 ÷ L]))

for (aL, oddL) in ((3, false), (3, true), (4, false), (4, true), (5, false), (5, true)),
    T in (Float32, Float64)
    # aL = number of radix-4 stages of L; L = 4^aL · (oddL ? 2 : 1)  → 64..2048
    L = 4^aL * (oddL ? 2 : 1)
    for W in _sfft_w_candidates(L, T)
    nthr = 256
    bpt = (W * L ÷ 4) ÷ nthr                       # ≥ 1 by construction (min W·L = budget ≥ 1024)
    epl = W * L ÷ nthr                             # load/store elements per thread
    Lp = L + 1                                     # padded shared row stride
    nt4 = L ÷ 4                                    # radix-4 butterflies per row

    idx = quote
        t1 = @index(Local, Linear)                 # bare assignments: the KA CPU transform only
        g1 = @index(Group, Linear)                 # rewrites @index in this proven position
        t  = Int32(t1) - Int32(1)
        gt = Int32(g1) - Int32(1)
        R  = Int32(size(src, 1))
        rowtiles = R ÷ $(Int32(W))
        bat = gt ÷ rowtiles
        r0  = (gt % rowtiles) * $(Int32(W))
    end

    body = Expr[]
    Ns = 1; off = 0
    for _ in 1:aL
        reads = Expr[]; writes = Expr[]
        for s in 0:(bpt - 1)
            push!(reads, quote
                bf = t + $(Int32(s * nthr))
                w  = bf ÷ $(Int32(nt4)); tt = bf % $(Int32(nt4))
                v = r4_read(shre, shim, wre, wim, w * $(Int32(Lp)), tt, $(Int32(nt4)), $(Int32(Ns)), $(Int32(off)), Val(false))
                @inbounds for q in 1:8; vv[$(8s) + q] = v[q]; end
            end)
            push!(writes, quote
                bf = t + $(Int32(s * nthr))
                w  = bf ÷ $(Int32(nt4)); tt = bf % $(Int32(nt4))
                v = @inbounds (vv[$(8s) + 1], vv[$(8s) + 2], vv[$(8s) + 3], vv[$(8s) + 4],
                               vv[$(8s) + 5], vv[$(8s) + 6], vv[$(8s) + 7], vv[$(8s) + 8])
                r4_write!(shre, shim, w * $(Int32(Lp)), tt, $(Int32(Ns)), v, fwd, Val(false))
            end)
        end
        push!(body, quote
            $idx
            $(reads...)
            @synchronize
            $idx
            $(writes...)
            @synchronize
        end)
        off += Ns; Ns *= 4
    end
    if oddL
        # radix-2 stage: L/2 butterflies per row = W·L/2 total = 2·bpt·nthr → r2 handles 2 per call
        reads = Expr[]; writes = Expr[]
        for s in 0:(bpt - 1)
            push!(reads, quote
                bf = t + $(Int32(s * nthr))                    # r2 pair id: covers 2 butterflies
                w  = bf ÷ $(Int32(nt4)); tt = bf % $(Int32(nt4))
                u = r2_read(shre, shim, wre, wim, w * $(Int32(Lp)), tt, $(Int32(nt4)), $(Int32(L ÷ 2)), $(Int32(off)), Val(false))
                @inbounds for q in 1:8; vv[$(8s) + q] = u[q]; end
            end)
            push!(writes, quote
                bf = t + $(Int32(s * nthr))
                w  = bf ÷ $(Int32(nt4)); tt = bf % $(Int32(nt4))
                u = @inbounds (vv[$(8s) + 1], vv[$(8s) + 2], vv[$(8s) + 3], vv[$(8s) + 4],
                               vv[$(8s) + 5], vv[$(8s) + 6], vv[$(8s) + 7], vv[$(8s) + 8])
                r2_write!(shre, shim, w * $(Int32(Lp)), tt, $(Int32(nt4)), $(Int32(L ÷ 2)), u, Val(false))
            end)
        end
        push!(body, quote
            $idx
            $(reads...)
            @synchronize
            $idx
            $(writes...)
            @synchronize
        end)
    end

    kname = Symbol(:_sfft_, L, :_, T, :_w, W, :_kernel!)
    @eval begin
        # dst/src 3-D device arrays; src (R, L, nb) transform along dim 2 of each row; MODE :T →
        # dst (L, R, nb) transposed store, :TW same + twiddle tre/tim[k + L·r], :TW2 same with the
        # FACTORED tables (tre/tim = ω_n^{j1·a} [a + 32j1], t2re/t2im = ω_{n/32}^{j1·b} [b + (L/32)j1],
        # k = a + 32b — L2-resident instead of streaming n entries); :R → dst (R, L, nb).
        @kernel function $kname(dst, @Const(src), @Const(wre), @Const(wim),
                                @Const(tre), @Const(tim), @Const(t2re), @Const(t2im),
                                fwd::Val, ::Val{MODE}) where {MODE}
            shre = @localmem $T ($(W * Lp),)
            shim = @localmem $T ($(W * Lp),)
            vv   = @private $T ($(8 * bpt),)
            $idx
            @inbounds for e in Int32(0):$(Int32(epl - 1))     # load tile: W-wide coalesced chunks
                el = t + e * $(Int32(nthr))
                w = el % $(Int32(W)); i = el ÷ $(Int32(W))
                c = src[(r0 + w) + R * i + R * $(Int32(L)) * bat + 1]
                shre[w * $(Int32(Lp)) + i + 1] = real(c)
                shim[w * $(Int32(Lp)) + i + 1] = imag(c)
            end
            @synchronize
            $(body...)
            $idx
            @inbounds for e in Int32(0):$(Int32(epl - 1))     # store tile (mode folds at compile time)
                el = t + e * $(Int32(nthr))
                if MODE === :R
                    # dst[(r0+w) + R·k]: w is the contiguous dst index → w-fast thread mapping
                    w = el % $(Int32(W)); k = el ÷ $(Int32(W))
                    vr = shre[w * $(Int32(Lp)) + k + 1]
                    vi = shim[w * $(Int32(Lp)) + k + 1]
                    dst[(r0 + w) + R * k + R * $(Int32(L)) * bat + 1] = complex(vr, vi)
                else
                    # dst[k + L·(r0+w)]: k is the contiguous dst index → k-fast thread mapping
                    k = el % $(Int32(L)); w = el ÷ $(Int32(L))
                    vr = shre[w * $(Int32(Lp)) + k + 1]
                    vi = shim[w * $(Int32(Lp)) + k + 1]
                    if MODE === :TW
                        twi = k + $(Int32(L)) * (r0 + w) + 1
                        wr = tre[twi]; wi2 = tim[twi]
                        vr, vi = muladd(vr, wr, -(vi * wi2)), muladd(vr, wi2, vi * wr)
                    elseif MODE === :TW2
                        a = k % Int32(32); b = k ÷ Int32(32)
                        i1 = a + Int32(32) * (r0 + w) + 1
                        wr = tre[i1]; wi2 = tim[i1]
                        vr, vi = muladd(vr, wr, -(vi * wi2)), muladd(vr, wi2, vi * wr)
                        i2 = b + $(Int32(L ÷ 32)) * (r0 + w) + 1
                        wr2 = t2re[i2]; wi3 = t2im[i2]
                        vr, vi = muladd(vr, wr2, -(vi * wi3)), muladd(vr, wi3, vi * wr2)
                    end
                    dst[k + $(Int32(L)) * (r0 + w) + $(Int32(L)) * R * bat + 1] = complex(vr, vi)
                end
            end
        end
        _SFFT_TABLE[($L, $T, $W)] = $kname
    end
    end   # for W
end

# Launcher: row-FFT of length L along dim 2 of src (R, L, nb). mode ∈ (:T, :TW, :R). W defaults to
# the measured best for (L, T) (falling back to the narrowest stamped candidate).
function strided_fft_kernel(backend, ::Type{T}, L::Int; inverse::Bool = false,
                            W::Int = get(_SFFT_BEST_W, (L, T), 0)) where {T}
    W == 0 && (W = minimum(_sfft_w_candidates(L, T)))
    kern = get(_SFFT_TABLE, (L, T, W), nothing)
    isnothing(kern) && throw(ArgumentError("no strided-FFT kernel for (L=$L, $T, W=$W)"))
    k = kern(backend, 256)
    fwd = Val(!inverse)
    function (dst, src, wre, wim, tre, tim, t2re, t2im, mode::Val)
        R, Lc, nb = size(src)
        Lc == L || throw(DimensionMismatch("src dim 2 = $Lc ≠ kernel L = $L"))
        k(dst, src, wre, wim, tre, tim, t2re, t2im, fwd, mode; ndrange = 256 * (R ÷ W) * nb)
        nothing
    end
end

"""
2-pass large-n kit: pass 1 = strided FFT(n2) + fused ω twiddle, transposed store x→scr; pass 2 =
strided FFT(n1), row store scr→x (result in x, linear order). Scratch: device array, length n·nb.
"""
struct TwoPassKit{W, K1, K2}
    n::Int; n1::Int; n2::Int; nbatch::Int
    w1re::W; w1im::W; w2re::W; w2im::W
    tre::W; tim::W; t2re::W; t2im::W                       # factored :TW2 tables
    p1!::K1; p2!::K2
end

function TwoPassKit(backend, ::Type{T}, n::Int, nbatch::Int; inverse::Bool = false) where {T}
    l2 = trailing_zeros(n)
    (ispow2(n) && l2 >= 12) || throw(ArgumentError("two-pass path expects pow2 n ≥ 4096, got $n"))
    n1 = 1 << (l2 >> 1); n2 = n ÷ n1
    (any(w -> haskey(_SFFT_TABLE, (n1, T, w)), _sfft_w_candidates(n1, T)) &&
     any(w -> haskey(_SFFT_TABLE, (n2, T, w)), _sfft_w_candidates(n2, T))) ||
        throw(ArgumentError("two-pass split $n = $n1×$n2 outside the strided-kernel range for $T"))
    up(v) = copyto!(KernelAbstractions.allocate(backend, T, length(v)), v)
    w1 = stockham_twiddles(T, n1; inverse); w2 = stockham_twiddles(T, n2; inverse)
    tw = fourstep_twiddles2(T, n1, n2; inverse)
    TwoPassKit(n, n1, n2, nbatch,
               up(w1[1]), up(w1[2]), up(w2[1]), up(w2[2]),
               up(tw[1]), up(tw[2]), up(tw[3]), up(tw[4]),
               strided_fft_kernel(backend, T, n2; inverse),
               strided_fft_kernel(backend, T, n1; inverse))
end

# In-place on x (length n·nbatch); scr same length; no backend sync inside (caller syncs).
function twopass_apply!(k::TwoPassKit, x, scr)
    n1, n2, nb = k.n1, k.n2, k.nbatch
    X = reshape(x, n1, n2, nb)
    S = reshape(scr, n2, n1, nb)
    k.p1!(S, X, k.w2re, k.w2im, k.tre, k.tim, k.t2re, k.t2im, Val(:TW2))  # scr[k2, j1] = FFT_n2(X[j1, :])·ω^{j1k2}
    k.p2!(X, S, k.w1re, k.w1im, k.tre, k.tim, k.t2re, k.t2im, Val(:R))     # x[k2 + n2·k1] = FFT_n1(S[k2, :])
    x
end
