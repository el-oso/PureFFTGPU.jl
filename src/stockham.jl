# KA-only Stockham kernel set for pow2 n (arc-1, Phase B Task B1). Generalized from the PoC
# template (port/gpu_poc/stockham_ka.jl; verdict port/gpu_poc/RESULTS.md: KA/native 1.011).
#
# Structure per transform: NT = n÷4 lanes, radix-4 stages (Ns = 1,4,…,4^(a-1)) + one final radix-2
# stage when log2(n) is odd; TWO shared planes (re/im) with barrier-split read/write phases (each
# stage reads its 4 inputs into registers, workgroup barrier, writes its 4 outputs — race-free and
# half the shared footprint of ping-pong, so F32 n=4096 / F64 n=2048 fit 48 KB default local mem).
# Small transforms pack B = max(1, 256÷NT) per workgroup. Batch = ndrange, one column per transform.
#
# Kernels are STAMPED per (n, T) by the file-level @eval loop below — literal strides/offsets and
# syntactically TOP-LEVEL @synchronize (required by the KA CPU backend, our GPU-less CI path); the
# GPU analogue of the CPU codebase's @generated-with-literal-indices discipline.
#
# Forward/inverse: twiddle tables are conjugated for the inverse AND the radix-4 butterfly's
# internal -i rotation is flipped via the Val{FWD} parameter (the DFT4 matrix's ±i is NOT a twiddle
# — conjugate tables alone would NOT invert it). The radix-2 butterfly has no internal rotation.
using KernelAbstractions

# ---- twiddle tables (host; caller uploads) --------------------------------------------------
function stockham_twiddles(::Type{T}, n::Int; inverse::Bool = false) where {T}
    (ispow2(n) && n ≥ 8) || throw(ArgumentError("n must be a power of two ≥ 8, got $n"))
    s = inverse ? 1 : -1
    l2 = trailing_zeros(n)
    a = l2 >> 1
    wre = T[]; wim = T[]
    Ns = 1
    for _ in 1:a                        # radix-4 stages: Ns entries each, w_k = cispi(∓2k/(4Ns))
        for k in 0:(Ns - 1)
            w = cispi(T(2 * s * k) / T(4 * Ns))
            push!(wre, real(w)); push!(wim, imag(w))
        end
        Ns *= 4
    end
    if isodd(l2)                        # final radix-2 stage: n÷2 entries, w_k = cispi(∓2k/n)
        for k in 0:(n ÷ 2 - 1)
            w = cispi(T(2 * s * k) / T(n))
            push!(wre, real(w)); push!(wim, imag(w))
        end
    end
    (wre, wim)
end

# ---- per-stage register phases (plain @inline fns — no syncs inside) -------------------------
@inline _zero8(::Type{T}) where {T} = ntuple(_ -> zero(T), Val(8))

# Shared-plane padding: physical index x + (x>>5) (one pad slot per 32) — halves the early-stage
# (Ns < 32) strided-scatter bank conflicts identified by the attribution probe (RESULTS.md).
@inline _pad32(x) = x + (x >> 5)
@inline _padsel(::Val{true}, x) = _pad32(x)
@inline _padsel(::Val{false}, x) = x

@inline function r4_read(re, im, wre, wim, base, tt, NT, Ns, off, PV::Val)
    k = tt % Ns
    @inbounds begin
        w1r = wre[off + k + 1]; w1i = wim[off + k + 1]
        w2r = muladd(w1r, w1r, -(w1i * w1i)); w2i = w1r * w1i + w1r * w1i
        w3r = muladd(w2r, w1r, -(w2i * w1i)); w3i = muladd(w2r, w1i, w2i * w1r)
        x0r = re[base + _padsel(PV, tt) + 1];          x0i = im[base + _padsel(PV, tt) + 1]
        a1r = re[base + _padsel(PV, tt + NT) + 1];     a1i = im[base + _padsel(PV, tt + NT) + 1]
        a2r = re[base + _padsel(PV, tt + 2NT) + 1];    a2i = im[base + _padsel(PV, tt + 2NT) + 1]
        a3r = re[base + _padsel(PV, tt + 3NT) + 1];    a3i = im[base + _padsel(PV, tt + 3NT) + 1]
        x1r = muladd(a1r, w1r, -(a1i * w1i)); x1i = muladd(a1r, w1i, a1i * w1r)
        x2r = muladd(a2r, w2r, -(a2i * w2i)); x2i = muladd(a2r, w2i, a2i * w2r)
        x3r = muladd(a3r, w3r, -(a3i * w3i)); x3i = muladd(a3r, w3i, a3i * w3r)
        (x0r, x0i, x1r, x1i, x2r, x2i, x3r, x3i)
    end
end

@inline function r4_write!(re, im, base, tt, Ns, v, ::Val{FWD}, PV::Val) where {FWD}
    (x0r, x0i, x1r, x1i, x2r, x2i, x3r, x3i) = v
    k = tt % Ns
    j = (tt ÷ Ns) * (4 * Ns) + k
    y0r = x0r + x2r; y0i = x0i + x2i
    y1r = x0r - x2r; y1i = x0i - x2i
    y2r = x1r + x3r; y2i = x1i + x3i
    y3r = FWD ? (x1i - x3i) : (x3i - x1i)     # ∓im * (x1 - x3): the DFT4 rotation, sign by direction
    y3i = FWD ? (x3r - x1r) : (x1r - x3r)
    @inbounds begin
        re[base + _padsel(PV, j) + 1]          = y0r + y2r; im[base + _padsel(PV, j) + 1]          = y0i + y2i
        re[base + _padsel(PV, j + Ns) + 1]     = y1r + y3r; im[base + _padsel(PV, j + Ns) + 1]     = y1i + y3i
        re[base + _padsel(PV, j + 2Ns) + 1]    = y0r - y2r; im[base + _padsel(PV, j + 2Ns) + 1]    = y0i - y2i
        re[base + _padsel(PV, j + 3Ns) + 1]    = y1r - y3r; im[base + _padsel(PV, j + 3Ns) + 1]    = y1i - y3i
    end
    nothing
end

# Radix-2 final stage: two butterflies per lane (k = tt and tt+NT); reads {k, k+n/2}, writes the
# same positions. Twiddle premultiplied in the read phase; no internal rotation (direction-free).
@inline function r2_read(re, im, wre, wim, base, tt, NT, half, off, PV::Val)
    @inbounds begin
        k1 = tt; k2 = tt + NT
        w1r = wre[off + k1 + 1]; w1i = wim[off + k1 + 1]
        w2r = wre[off + k2 + 1]; w2i = wim[off + k2 + 1]
        x0ar = re[base + _padsel(PV, k1) + 1];        x0ai = im[base + _padsel(PV, k1) + 1]
        b1r  = re[base + _padsel(PV, k1 + half) + 1]; b1i  = im[base + _padsel(PV, k1 + half) + 1]
        x0br = re[base + _padsel(PV, k2) + 1];        x0bi = im[base + _padsel(PV, k2) + 1]
        b2r  = re[base + _padsel(PV, k2 + half) + 1]; b2i  = im[base + _padsel(PV, k2 + half) + 1]
        wx1ar = muladd(b1r, w1r, -(b1i * w1i)); wx1ai = muladd(b1r, w1i, b1i * w1r)
        wx1br = muladd(b2r, w2r, -(b2i * w2i)); wx1bi = muladd(b2r, w2i, b2i * w2r)
        (x0ar, x0ai, wx1ar, wx1ai, x0br, x0bi, wx1br, wx1bi)
    end
end

@inline function r2_write!(re, im, base, tt, NT, half, u, PV::Val)
    (x0ar, x0ai, wx1ar, wx1ai, x0br, x0bi, wx1br, wx1bi) = u
    @inbounds begin
        k1 = tt; k2 = tt + NT
        re[base + _padsel(PV, k1) + 1]        = x0ar + wx1ar; im[base + _padsel(PV, k1) + 1]        = x0ai + wx1ai
        re[base + _padsel(PV, k1 + half) + 1] = x0ar - wx1ar; im[base + _padsel(PV, k1 + half) + 1] = x0ai - wx1ai
        re[base + _padsel(PV, k2) + 1]        = x0br + wx1br; im[base + _padsel(PV, k2) + 1]        = x0bi + wx1bi
        re[base + _padsel(PV, k2 + half) + 1] = x0br - wx1br; im[base + _padsel(PV, k2 + half) + 1] = x0bi - wx1bi
    end
    nothing
end

# ---- kernel stamping: one concrete @kernel per (n, T) ----------------------------------------
const _STOCKHAM_TABLE = Dict{Tuple{Int, DataType}, Any}()

for (a, odd) in ((1, true), (2, false), (2, true), (3, false), (3, true),
                 (4, false), (4, true), (5, false), (5, true), (6, false)),
    T in (Float32, Float64)

    n = 4^a * (odd ? 2 : 1)
    T === Float64 && n > 2048 && continue      # 2-plane F64 shared budget caps at 2048 (2×16 KB)
    nt = n ÷ 4                                 # radix-4 butterflies per stage
    # Cap workgroups at 512 threads: a 1024-thread block is the ONLY resident block on an SM
    # (1536-thread limit) and its barriers have nothing to hide behind — measured 0.567× cuFFT at
    # n=4096 with 1 butterfly/thread vs 512 threads × 2 butterflies/thread (only n=4096 hits this).
    ntb = n == 4096 ? 256 : min(nt, 512)       # threads per transform
    bpt = nt ÷ ntb                             # butterflies per thread (1, or 2 for n=4096)
    @assert !(odd && bpt > 1)                  # r2 stage assumes bpt == 1 (holds: 4096 is even-log2)
    b = max(1, 256 ÷ ntb)
    dopad = n <= 2048                          # measured: pad wins ≤2048, regresses 4096 (RESULTS.md)
    padn = dopad ? n + (n >> 5) : n
    shlen = padn * b

    # KA CPU-backend rule: the kernel is SPLIT at every @synchronize into separate workitem loops,
    # so plain locals do not survive barriers. Each barrier-delimited region therefore recomputes
    # the cheap index scalars (from @index — a few integer ops), and the 8 butterfly registers
    # cross their one barrier in a @private array (registers on GPU, per-item storage on CPU).
    idx = quote
        t    = @index(Local, Linear)
        g    = @index(Group, Linear)
        tt   = (Int32(t) - Int32(1)) % $(Int32(ntb))
        bt   = (Int32(t) - Int32(1)) ÷ $(Int32(ntb))
        col  = (Int32(g) - Int32(1)) * $(Int32(b)) + bt + Int32(1)
        base = bt * $(Int32(dopad ? n + (n >> 5) : n))
        active = col <= Int32(size(data, 2))
    end
    body = Expr[]
    Ns = 1; off = 0
    for _ in 1:a
        reads = Expr[]; writes = Expr[]
        for bb in 0:(bpt - 1)                  # butterfly ids: tt, tt + ntb, … (input stride stays n÷4)
            push!(reads, quote
                v = r4_read(re, im, wre, wim, base, tt + $(Int32(bb * ntb)), $(Int32(nt)), $(Int32(Ns)), $(Int32(off)), Val($dopad))
                @inbounds for q in 1:8; vv[$(8bb) + q] = v[q]; end
            end)
            push!(writes, quote
                v = @inbounds (vv[$(8bb) + 1], vv[$(8bb) + 2], vv[$(8bb) + 3], vv[$(8bb) + 4],
                               vv[$(8bb) + 5], vv[$(8bb) + 6], vv[$(8bb) + 7], vv[$(8bb) + 8])
                r4_write!(re, im, base, tt + $(Int32(bb * ntb)), $(Int32(Ns)), v, fwd, Val($dopad))
            end)
        end
        push!(body, quote
            $idx
            if active
                $(reads...)
            end
            @synchronize
            $idx
            if active
                $(writes...)
            end
            @synchronize
        end)
        off += Ns; Ns *= 4
    end
    if odd
        push!(body, quote
            $idx
            if active
                u = r2_read(re, im, wre, wim, base, tt, $(Int32(nt)), $(Int32(n ÷ 2)), $(Int32(off)), Val($dopad))
                @inbounds for q in 1:8; vv[q] = u[q]; end
            end
            @synchronize
            $idx
            if active
                u = @inbounds (vv[1], vv[2], vv[3], vv[4], vv[5], vv[6], vv[7], vv[8])
                r2_write!(re, im, base, tt, $(Int32(nt)), $(Int32(n ÷ 2)), u, Val($dopad))
            end
            @synchronize
        end)
    end

    kname = Symbol(:_stockham_, n, :_, T, :_kernel!)
    @eval begin
        @kernel function $kname(data, @Const(wre), @Const(wim), fwd::Val)
            re = @localmem $T ($shlen,)
            im = @localmem $T ($shlen,)
            vv = @private $T ($(8 * bpt),)
            $idx
            if active
                @inbounds for p in Int32(0):$(Int32(4bpt - 1))
                    i = tt + p * $(Int32(ntb))
                    c = data[i + 1, col]
                    re[base + _padsel(Val($dopad), i) + 1] = real(c); im[base + _padsel(Val($dopad), i) + 1] = imag(c)
                end
            end
            @synchronize
            $(body...)
            $idx
            if active
                @inbounds for p in Int32(0):$(Int32(4bpt - 1))
                    i = tt + p * $(Int32(ntb))
                    data[i + 1, col] = complex(re[base + _padsel(Val($dopad), i) + 1], im[base + _padsel(Val($dopad), i) + 1])
                end
            end
        end
        _STOCKHAM_TABLE[($n, $T)] = $kname
    end
end

# ---- n = 8192 Float32: register-resident single kernel (B6 lever 1) --------------------------
# 8192·F32 doesn't fit the 2-plane shared form (64 KB > 48 KB), and the two-pass path pays 2 global
# sweeps where cuFFT pays 1 (measured 0.50× — card-independent deficit). This variant keeps each
# thread's 4 butterflies (16 complex) in registers and exchanges ONE 32 KB plane at a time between
# radix-4 stages (write-re, sync, read-re, sync, write-im, sync, read-im, sync). Key structural
# facts: Stockham READ positions are stage-invariant (bf + p·2048 — only writes vary with Ns), and
# the final radix-2 stage pairs positions p/p+2 WITHIN each thread's registers — so it needs no
# exchange and stores straight to global (in-place positions, coalesced).
#
# ALL @private accesses use STAMPED LITERAL slot indices: dynamic `vv[4b+q]` indexing defeats SROA
# and spills the arrays to a per-thread local depot (measured: 128 B depot, 3153 local accesses,
# 15× slower than two-pass) — the GPU incarnation of the CPU runtime-tuple-indexing rule.
@inline _fwdbool(::Val{X}) where {X} = X

let nthr = 512, nt4 = 2048
    stage_bfly(b, Ns, off) = quote
        bf = tt + $(Int32(b * nthr))
        k = bf % $(Int32(Ns))
        w1r = wre[$(Int32(off)) + k + 1]; w1i = wim[$(Int32(off)) + k + 1]
        w2r = muladd(w1r, w1r, -(w1i * w1i)); w2i = w1r * w1i + w1r * w1i
        w3r = muladd(w2r, w1r, -(w2i * w1i)); w3i = muladd(w2r, w1i, w2i * w1r)
        x0r = vre[$(4b + 1)]; x0i = vim[$(4b + 1)]
        a1r = vre[$(4b + 2)]; a1i = vim[$(4b + 2)]
        a2r = vre[$(4b + 3)]; a2i = vim[$(4b + 3)]
        a3r = vre[$(4b + 4)]; a3i = vim[$(4b + 4)]
        x1r = muladd(a1r, w1r, -(a1i * w1i)); x1i = muladd(a1r, w1i, a1i * w1r)
        x2r = muladd(a2r, w2r, -(a2i * w2i)); x2i = muladd(a2r, w2i, a2i * w2r)
        x3r = muladd(a3r, w3r, -(a3i * w3i)); x3i = muladd(a3r, w3i, a3i * w3r)
        y3r = FWD ? (x1i - x3i) : (x3i - x1i)
        y3i = FWD ? (x3r - x1r) : (x1r - x3r)
        vre[$(4b + 1)] = x0r + x2r + (x1r + x3r);   vim[$(4b + 1)] = x0i + x2i + (x1i + x3i)
        vre[$(4b + 2)] = (x0r - x2r) + y3r;         vim[$(4b + 2)] = (x0i - x2i) + y3i
        vre[$(4b + 3)] = (x0r + x2r) - (x1r + x3r); vim[$(4b + 3)] = (x0i + x2i) - (x1i + x3i)
        vre[$(4b + 4)] = (x0r - x2r) - y3r;         vim[$(4b + 4)] = (x0i - x2i) - y3i
    end
    recompute = quote
        t1 = @index(Local, Linear)
        g1 = @index(Group, Linear)
        tt = Int32(t1) - Int32(1)
        col = Int32(g1)
        FWD = _fwdbool(fwd)          # kernel args persist across CPU-backend regions; locals don't
    end
    exchange(plane, Ns) = quote
        $([quote
            bf = tt + $(Int32(b * nthr))
            j = (bf ÷ $(Int32(Ns))) * $(Int32(4Ns)) + bf % $(Int32(Ns))
            @inbounds begin
                $([:(sh[j + $(Int32(q * Ns)) + 1] = $(plane)[$(4b + q + 1)]) for q in 0:3]...)
            end
        end for b in 0:3]...)
        @synchronize
        $recompute
        $([quote
            bf = tt + $(Int32(b * nthr))
            @inbounds begin
                $([:($(plane)[$(4b + q + 1)] = sh[bf + $(Int32(q * nt4)) + 1]) for q in 0:3]...)
            end
        end for b in 0:3]...)
        @synchronize
        $recompute
    end

    stages = Expr[]
    Ns = 1; off = 0
    for _ in 1:6
        push!(stages, quote
            $([stage_bfly(b, Ns, off) for b in 0:3]...)
            $(exchange(:vre, Ns))
            $(exchange(:vim, Ns))
        end)
        off += Ns; Ns *= 4
    end

    loads = [:(begin
                c = data[(tt + $(Int32(b * nthr))) + $(Int32(q * nt4)) + 1, col]
                vre[$(4b + q + 1)] = real(c); vim[$(4b + q + 1)] = imag(c)
            end) for b in 0:3 for q in 0:3]
    r2stores = [:(begin
                k = (tt + $(Int32(b * nthr))) + $(Int32(q * nt4))
                w1r = wre[$(Int32(1365)) + k + 1]; w1i = wim[$(Int32(1365)) + k + 1]
                br = vre[$(4b + q + 3)]; bi = vim[$(4b + q + 3)]
                wxr = muladd(br, w1r, -(bi * w1i)); wxi = muladd(br, w1i, bi * w1r)
                x0r = vre[$(4b + q + 1)]; x0i = vim[$(4b + q + 1)]
                data[k + 1, col]              = complex(x0r + wxr, x0i + wxi)
                data[k + $(Int32(4097)), col] = complex(x0r - wxr, x0i - wxi)
            end) for b in 0:3 for q in 0:1]

    @eval @kernel function _stockham_8192_Float32_kernel!(data, @Const(wre), @Const(wim), fwd::Val)
        sh  = @localmem Float32 (8192,)
        vre = @private Float32 (16,)
        vim = @private Float32 (16,)
        $recompute
        @inbounds begin                                    # load: registers direct from global
            $(loads...)
        end
        $(stages...)
        # radix-2 (twiddle table offset 1365) + store: pairs (q, q+2) are in-registers.
        @inbounds begin
            $(r2stores...)
        end
    end
    @eval _STOCKHAM_TABLE[(8192, Float32)] = _stockham_8192_Float32_kernel!
end

# ---- public (within the extension) constructors ----------------------------------------------
supported_single_kernel(::Type{T}, n::Integer) where {T} = haskey(_STOCKHAM_TABLE, (Int(n), T))

# Returns `(data, wre, wim) -> nothing`: one in-place launch, forward (or inverse) unnormalized,
# down dim 1 of a device (n, nbatch) matrix. Twiddles: device uploads of `stockham_twiddles(T, n;
# inverse)` — the caller owns them (they live in the plan, spec §3.2).
function stockham_kernel(backend, ::Type{T}, n::Int; inverse::Bool = false) where {T}
    kf = get(_STOCKHAM_TABLE, (n, T), nothing)
    isnothing(kf) && throw(ArgumentError("no single-kernel Stockham for (n=$n, $T); supported: pow2 8–4096 F32, 8–2048 F64"))
    ntb = n == 4096 ? 256 : min(n ÷ 4, 512)    # must mirror the stamping loop's thread shape
    b = max(1, 256 ÷ ntb)
    kern = kf(backend, b * ntb)
    fwd = Val(!inverse)
    (data, wre, wim) -> (kern(data, wre, wim, fwd; ndrange = b * ntb * cld(size(data, 2), b)); nothing)
end
