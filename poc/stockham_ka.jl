# KA twin: shared-memory Stockham radix-4 FFT, n = 1024 = 4^5, one workgroup per transform,
# 256 threads × 1 butterfly/stage, ping-pong between two split-plane (re/im) local buffers.
# Forward, unnormalized, in-place on a (1024, nbatch) device matrix. Twiddles precomputed:
# stage s (0-based) uses Ns = 4^s entries w_k = cis(-2π k / 4^{s+1}), packed at offset (4^s - 1) ÷ 3.
using KernelAbstractions
const KA = KernelAbstractions

# Twiddle tables (host build, device upload once).
function stockham1024_twiddles(::Type{Float32})
    wre = Float32[]; wim = Float32[]
    for s in 0:4
        Ns = 4^s
        for k in 0:(Ns - 1)
            w = cispi(-2 * k / (4 * Ns))
            push!(wre, real(w)); push!(wim, imag(w))
        end
    end
    (wre, wim)   # length 341 = (4^5 - 1) ÷ 3
end

# One radix-4 Stockham stage: butterfly `tt` (0-based), Ns/off literal per stage; src planes → dst planes.
# Kept as an @inline plain function so BOTH twins share the exact arithmetic (bit-identical by construction).
@inline function r4_stage!(dre, dim, sre, sim, wre, wim, tt::Int32, Ns::Int32, off::Int32)
    k = tt % Ns
    j = (tt ÷ Ns) * (4 * Ns) + k             # 0-based output base
    @inbounds begin
        w1r = wre[off + k + 1]; w1i = wim[off + k + 1]
        w2r = muladd(w1r, w1r, -(w1i * w1i)); w2i = 2 * w1r * w1i
        w3r = muladd(w2r, w1r, -(w2i * w1i)); w3i = muladd(w2r, w1i, w2i * w1r)
        x0r = sre[tt + 1];        x0i = sim[tt + 1]
        a1r = sre[tt + 257];      a1i = sim[tt + 257]
        a2r = sre[tt + 513];      a2i = sim[tt + 513]
        a3r = sre[tt + 769];      a3i = sim[tt + 769]
        x1r = muladd(a1r, w1r, -(a1i * w1i)); x1i = muladd(a1r, w1i, a1i * w1r)
        x2r = muladd(a2r, w2r, -(a2i * w2i)); x2i = muladd(a2r, w2i, a2i * w2r)
        x3r = muladd(a3r, w3r, -(a3i * w3i)); x3i = muladd(a3r, w3i, a3i * w3r)
        y0r = x0r + x2r; y0i = x0i + x2i
        y1r = x0r - x2r; y1i = x0i - x2i
        y2r = x1r + x3r; y2i = x1i + x3i
        y3r = x1i - x3i; y3i = x3r - x1r      # -im * (x1 - x3): forward sign
        dre[j + 1]          = y0r + y2r; dim[j + 1]          = y0i + y2i
        dre[j + Ns + 1]     = y1r + y3r; dim[j + Ns + 1]     = y1i + y3i
        dre[j + 2Ns + 1]    = y0r - y2r; dim[j + 2Ns + 1]    = y0i - y2i
        dre[j + 3Ns + 1]    = y1r - y3r; dim[j + 3Ns + 1]    = y1i - y3i
    end
    nothing
end

@kernel function stockham1024_ka_kernel!(data, @Const(wre), @Const(wim))
    t   = @index(Local, Linear)
    col = @index(Group, Linear)
    are = @localmem Float32 (1024,)
    aim = @localmem Float32 (1024,)
    bre = @localmem Float32 (1024,)
    bim = @localmem Float32 (1024,)
    tt = Int32(t - 1)
    @inbounds for p in Int32(0):Int32(3)
        i = tt + p * Int32(256)
        c = data[i + 1, col]
        are[i + 1] = real(c); aim[i + 1] = imag(c)
    end
    @synchronize
    r4_stage!(bre, bim, are, aim, wre, wim, tt, Int32(1),   Int32(0));  @synchronize
    r4_stage!(are, aim, bre, bim, wre, wim, tt, Int32(4),   Int32(1));  @synchronize
    r4_stage!(bre, bim, are, aim, wre, wim, tt, Int32(16),  Int32(5));  @synchronize
    r4_stage!(are, aim, bre, bim, wre, wim, tt, Int32(64),  Int32(21)); @synchronize
    r4_stage!(bre, bim, are, aim, wre, wim, tt, Int32(256), Int32(85)); @synchronize
    @inbounds for p in Int32(0):Int32(3)
        i = tt + p * Int32(256)
        data[i + 1, col] = complex(bre[i + 1], bim[i + 1])
    end
end

struct StockhamKA{D, W}
    wre::W
    wim::W
    kern::D
end

function StockhamKA(backend)
    wre, wim = stockham1024_twiddles(Float32)
    dev(v) = copyto!(KA.allocate(backend, Float32, length(v)), v)
    StockhamKA(dev(wre), dev(wim), stockham1024_ka_kernel!(backend, 256))
end

function (s::StockhamKA)(data)
    n, nbatch = size(data)
    @assert n == 1024
    s.kern(data, s.wre, s.wim; ndrange = 256 * nbatch)
    KA.synchronize(KA.get_backend(data))
    data
end
