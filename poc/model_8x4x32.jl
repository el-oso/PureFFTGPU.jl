# CPU model of the 8×4×32 shuffle kernel (RESULTS.md "NEXT KERNEL") — the transcription contract.
# n = 1024 = 8(p, register slots) × 4(w, warps) × 32(l, lanes); pos = l + 32w + 128p;
# 128 threads × 8 values. Chain:
#   FFT8 over p (regs, natural ka) → ω32^{w·ka} → [shared re-slot 1: thread (l,w2) takes
#   ka ∈ {2w2, 2w2+1} across all 4 w] → DFT4 over w (regs, kw natural) → ω1024^{l·(ka+8kw)}
#   → FFT32 over l (5 DIF shuffle stages, lane l ends holding kl = brev5(l)) →
#   [shared re-slot 2: y[ka + 8kw + 32kl], coalesced store]
# Phase 1 = naive sub-DFT index-algebra check; Phase 2 = kernel-faithful thread/shared/shuffle
# simulation. Both must match the reference DFT to ~1e-14 (F64).
using Printf, LinearAlgebra

brev5(l) = ((l & 1) << 4) | ((l & 2) << 2) | (l & 4) | ((l & 8) >> 2) | ((l & 16) >> 4)

refdft(x, s) = [sum(x[j + 1] * cispi(2.0 * s * j * k / length(x)) for j in 0:(length(x) - 1))
                for k in 0:(length(x) - 1)]

# ---- phase 1: index algebra with naive sub-DFTs --------------------------------------------
function model_naive(x, s)
    a = Array{ComplexF64}(undef, 32, 4, 8)                     # [l, w, ka]
    for l in 0:31, w in 0:3, ka in 0:7
        a[l + 1, w + 1, ka + 1] = sum(x[l + 32w + 128p + 1] * cispi(2s * p * ka / 8) for p in 0:7)
    end
    c = Array{ComplexF64}(undef, 32, 8, 4)                     # [l, ka, kw]
    for l in 0:31, ka in 0:7, kw in 0:3
        c[l + 1, ka + 1, kw + 1] = sum(a[l + 1, w + 1, ka + 1] * cispi(2s * w * ka / 32) *
                                       cispi(2s * w * kw / 4) for w in 0:3)
    end
    y = Vector{ComplexF64}(undef, 1024)
    for ka in 0:7, kw in 0:3, kl in 0:31
        y[ka + 8kw + 32kl + 1] = sum(c[l + 1, ka + 1, kw + 1] * cispi(2s * l * (ka + 8kw) / 1024) *
                                     cispi(2s * l * kl / 32) for l in 0:31)
    end
    y
end

# ---- phase 2: kernel-faithful simulation ----------------------------------------------------
# fft4/fft8: natural-in natural-out, the exact butterfly structure the kernel scalarizes.
function fft4(a, b, c, d, s)
    e0 = a + c; e1 = a - c; o0 = b + d; o1 = b - d
    r = s * im * o1                                            # ω4^s · o1  (forward s=-1: -i·o1)
    (e0 + o0, e1 + r, e0 - o0, e1 - r)
end
function fft8(v, s)
    e = fft4(v[1], v[3], v[5], v[7], s)
    o = fft4(v[2], v[4], v[6], v[8], s)
    t0 = o[1]; t1 = o[2] * cispi(s * 0.25); t2 = s * im * o[3]; t3 = o[4] * cispi(s * 0.75)
    (e[1] + t0, e[2] + t1, e[3] + t2, e[4] + t3,
     e[1] - t0, e[2] - t1, e[3] - t2, e[4] - t3)
end

# one DIF shuffle stage over 32 lanes (the _lstage the kernel runs per register slot)
function lstage!(vals, m, s)
    old = copy(vals)
    for l in 0:31
        o = old[xor(l, m) + 1]                                 # shfl_xor partner
        vals[l + 1] = (l & m) != 0 ?
            (o - old[l + 1]) * cispi(2s * (l % m) / (2m)) : old[l + 1] + o
    end
end
lanefft32!(vals, s) = foreach(m -> lstage!(vals, m, s), (16, 8, 4, 2, 1))   # lane l → kl = brev5(l)

function model_kernel(x, s)
    regs = [ComplexF64[x[t + 128p + 1] for p in 0:7] for t in 0:127]   # coalesced load, p in regs
    for t in 0:127                                             # FFT8 over p → slot = ka (natural)
        regs[t + 1] = collect(fft8(Tuple(regs[t + 1]), s))
        w = t ÷ 32
        for ka in 0:7                                          # ω32^{w·ka}
            regs[t + 1][ka + 1] *= cispi(2s * w * ka / 32)
        end
    end
    sh = Vector{ComplexF64}(undef, 1056)                       # 32 rows × 33 (padded) slots
    for t in 0:127                                             # exchange 1: write (8w+ka)·33 + l
        l = t % 32; w = t ÷ 32
        for ka in 0:7
            sh[(8w + ka) * 33 + l + 1] = regs[t + 1][ka + 1]
        end
    end
    for t in 0:127                                             # read ka-pair, DFT4 over w
        l = t % 32; w2 = t ÷ 32
        new = Vector{ComplexF64}(undef, 8)
        for d in 0:1
            ka = 2w2 + d
            y = fft4((sh[(8w + ka) * 33 + l + 1] for w in 0:3)..., s)
            for kw in 0:3                                      # slot = 4d + kw
                new[4d + kw + 1] = y[kw + 1] * cispi(2s * l * (ka + 8kw) / 1024)
            end
        end
        regs[t + 1] = new
    end
    for w2 in 0:3, slot in 1:8                                 # FFT32 over l, per warp per slot
        vals = ComplexF64[regs[l + 32w2 + 1][slot] for l in 0:31]
        lanefft32!(vals, s)
        for l in 0:31
            regs[l + 32w2 + 1][slot] = vals[l + 1]
        end
    end
    for t in 0:127                                             # exchange 2: write (ka+8kw)·33 + kl
        l = t % 32; w2 = t ÷ 32; kl = brev5(l)
        for d in 0:1, kw in 0:3
            sh[((2w2 + d) + 8kw) * 33 + kl + 1] = regs[t + 1][4d + kw + 1]
        end
    end
    y = Vector{ComplexF64}(undef, 1024)
    for t in 0:127                                             # coalesced store: k = t + 128p
        l = t % 32; w = t ÷ 32
        for p in 0:7
            y[t + 128p + 1] = sh[l * 33 + (w + 4p) + 1]
        end
    end
    y
end

# ---- parametric model: n = 256·W, W warps/transform, W ∈ {1,2,4,8} --------------------------
# Chain: FFT8 over p → ω_{8W}^{w·ka} → [exchange 1 (W>1): thread (l,w2) takes ka ∈
# {D·w2 + d, d = 0..D-1}, D = 8/W, across all W w] → DFT-W over w (slot = d·W + kw) →
# ω_{256W}^{l·(ka+8kw)} → FFT32 over l → [exchange 2: row r = ka + 8kw, col kl] → store.
# Exchange-2 addressing is per-W for bank-conflict-freeness on BOTH sides:
#   W=4,8: r·33 + kl   W=2: r·34 + kl   W=1: r·32 + (kl ⊻ 4r)  (XOR swizzle, no padding)
dftW(v, s) = length(v) == 2 ? [v[1] + v[2], v[1] - v[2]] :
             length(v) == 4 ? collect(fft4(v..., s)) : collect(fft8(Tuple(v), s))
ex2addr(W, r, kl) = W == 1 ? r * 32 + xor(kl, 4r) : W == 2 ? r * 34 + kl : r * 33 + kl

function model_kernel_W(x, s, W)
    nth = 32W; D = 8 ÷ W
    regs = [ComplexF64[x[t + nth * p + 1] for p in 0:7] for t in 0:(nth - 1)]
    for t in 0:(nth - 1)                                       # FFT8 over p + ω_{8W}^{w·ka}
        regs[t + 1] = collect(fft8(Tuple(regs[t + 1]), s))
        w = t ÷ 32
        for ka in 0:7
            regs[t + 1][ka + 1] *= cispi(2s * w * ka / (8W))
        end
    end
    if W > 1                                                   # exchange 1 + DFT-W + mid twiddle
        sh1 = Dict{Int, ComplexF64}()
        for t in 0:(nth - 1)
            l = t % 32; w = t ÷ 32
            for ka in 0:7
                a = (8w + ka) * 33 + l
                @assert !haskey(sh1, a)
                sh1[a] = regs[t + 1][ka + 1]
            end
        end
        for t in 0:(nth - 1)
            l = t % 32; w2 = t ÷ 32
            new = Vector{ComplexF64}(undef, 8)
            for d in 0:(D - 1)
                ka = D * w2 + d
                y = dftW([sh1[(8w + ka) * 33 + l] for w in 0:(W - 1)], s)
                for kw in 0:(W - 1)
                    new[d * W + kw + 1] = y[kw + 1] * cispi(2s * l * (ka + 8kw) / (256W))
                end
            end
            regs[t + 1] = new
        end
    else                                                       # W = 1: slots stay ka, j = ka
        for t in 0:31, ka in 0:7
            regs[t + 1][ka + 1] *= cispi(2s * t * ka / 256)
        end
    end
    for w2 in 0:(W - 1), slot in 1:8                           # FFT32 over l per warp per slot
        vals = ComplexF64[regs[l + 32w2 + 1][slot] for l in 0:31]
        lanefft32!(vals, s)
        for l in 0:31
            regs[l + 32w2 + 1][slot] = vals[l + 1]
        end
    end
    sh2 = Dict{Int, ComplexF64}()                              # exchange 2
    for t in 0:(nth - 1)
        l = t % 32; w2 = t ÷ 32; kl = brev5(l)
        for slot in 0:7
            d, kw = W > 1 ? divrem(slot, W) : (slot, 0)
            r = (D * w2 + d) + 8kw
            a = ex2addr(W, r, kl)
            @assert !haskey(sh2, a)
            sh2[a] = regs[t + 1][slot + 1]
        end
    end
    y = Vector{ComplexF64}(undef, 256W)
    for t in 0:(nth - 1), p in 0:7                             # coalesced store k = t + 32W·p
        k = t + nth * p
        y[k + 1] = sh2[ex2addr(W, k % (8W), k ÷ (8W))]
    end
    y
end

# bank-conflict audit for exchange 2 (both sides must be ≤1 access per bank per warp op)
function ex2_conflicts(W)
    worst = 1
    for w2 in 0:(W - 1), slot in 0:7                           # write side: one op per (w2, slot)
        d, kw = W > 1 ? divrem(slot, W) : (slot, 0)
        banks = [ex2addr(W, (8 ÷ W) * w2 + d + 8kw, brev5(l)) % 32 for l in 0:31]
        worst = max(worst, maximum(count(==(b), banks) for b in banks))
    end
    for w2 in 0:(W - 1), p in 0:7                              # read side: one op per (w2, p)
        banks = [ex2addr(W, (l + 32w2 + 32W * p) % (8W), (l + 32w2 + 32W * p) ÷ (8W)) % 32
                 for l in 0:31]
        worst = max(worst, maximum(count(==(b), banks) for b in banks))
    end
    worst
end

# ---- 4096 v2 = 16(p) × 8(w) × 32(l): 256 threads × 16 regs (EPT16, cuFFT-style), 2 exchanges -
# pos = l + 32w + 256p; k = ka + 16kw + 128kl. FFT16 over p → ω128^{w·ka} → [ex1: thread
# (l,w2) takes ka ∈ {2w2,2w2+1} across all 8 w] → DFT8 over w (slot 8d+kw) → ω4096^{l·(ka+16kw)}
# → FFT32 over l (16 slots) → [ex2: row j = ka+16kw, col kl] → y[k]. XOR-swizzled 128×32 shared.
function fft16(v, s)
    e = fft8((v[1], v[3], v[5], v[7], v[9], v[11], v[13], v[15]), s)
    o = fft8((v[2], v[4], v[6], v[8], v[10], v[12], v[14], v[16]), s)
    t = ntuple(k -> o[k] * cispi(s * (k - 1) / 8), 8)
    (ntuple(k -> e[k] + t[k], 8)..., ntuple(k -> e[k] - t[k], 8)...)
end

function model_4096v2(x, s)
    regs = [ComplexF64[x[t + 256p + 1] for p in 0:15] for t in 0:255]
    sh = Dict{Int, ComplexF64}()
    for t in 0:255                                             # FFT16 + ω128^{w·ka} + ex1 write
        l = t % 32; w = t ÷ 32
        r = fft16(Tuple(regs[t + 1]), s)
        for ka in 0:15
            a = xaddr(16w + ka, l)
            @assert !haskey(sh, a)
            sh[a] = r[ka + 1] * cispi(2s * w * ka / 128)
        end
    end
    for t in 0:255                                             # ex1 read + DFT8 over w + ω4096^{l·j}
        l = t % 32; w2 = t ÷ 32
        new = Vector{ComplexF64}(undef, 16)
        for d in 0:1
            ka = 2w2 + d
            y = fft8(Tuple(sh[xaddr(16w + ka, l)] for w in 0:7), s)
            for kw in 0:7
                new[8d + kw + 1] = y[kw + 1] * cispi(2s * l * (ka + 16kw) / 4096)
            end
        end
        regs[t + 1] = new
    end
    for w2 in 0:7, slot in 1:16                                # FFT32 over l per warp per slot
        vals = ComplexF64[regs[l + 32w2 + 1][slot] for l in 0:31]
        lanefft32!(vals, s)
        for l in 0:31
            regs[l + 32w2 + 1][slot] = vals[l + 1]
        end
    end
    sh2 = Dict{Int, ComplexF64}()
    for t in 0:255                                             # ex2 write: row j = ka + 16kw
        l = t % 32; w2 = t ÷ 32; kl = brev5(l)
        for d in 0:1, kw in 0:7
            a = xaddr((2w2 + d) + 16kw, kl)
            @assert !haskey(sh2, a)
            sh2[a] = regs[t + 1][8d + kw + 1]
        end
    end
    y = Vector{ComplexF64}(undef, 4096)
    for t in 0:255, p in 0:15                                  # coalesced store k = t + 256p
        k = t + 256p
        y[k + 1] = sh2[xaddr(k % 128, k ÷ 128)]
    end
    y
end

# ---- 8192 = 16(p) × 16(w) × 32(l): 512 threads × 16 regs (EPT16), 2 exchanges ----------------
# pos = l + 32w + 512p; k = ka + 16kw + 256kl. Thread (l,w2) takes the SINGLE ka = w2 across
# all 16 w → DFT16 over w. Shared 8192 complex = 64 KB (dynamic, opt-in). 256-row XOR swizzle.
function model_8192(x, s)
    regs = [ComplexF64[x[t + 512p + 1] for p in 0:15] for t in 0:511]
    sh = Dict{Int, ComplexF64}()
    for t in 0:511                                             # FFT16 + ω256^{w·ka} + ex1 write
        l = t % 32; w = t ÷ 32
        r = fft16(Tuple(regs[t + 1]), s)
        for ka in 0:15
            a = xaddr(16w + ka, l)
            @assert !haskey(sh, a)
            sh[a] = r[ka + 1] * cispi(2s * w * ka / 256)
        end
    end
    for t in 0:511                                             # ex1 read (ka = w2) + DFT16 over w
        l = t % 32; w2 = t ÷ 32
        y = fft16(Tuple(sh[xaddr(16w + w2, l)] for w in 0:15), s)
        regs[t + 1] = [y[kw + 1] * cispi(2s * l * (w2 + 16kw) / 8192) for kw in 0:15]
    end
    for w2 in 0:15, slot in 1:16                               # FFT32 over l per warp per slot
        vals = ComplexF64[regs[l + 32w2 + 1][slot] for l in 0:31]
        lanefft32!(vals, s)
        for l in 0:31
            regs[l + 32w2 + 1][slot] = vals[l + 1]
        end
    end
    sh2 = Dict{Int, ComplexF64}()
    for t in 0:511                                             # ex2 write: row j = w2 + 16kw
        l = t % 32; w2 = t ÷ 32; kl = brev5(l)
        for kw in 0:15
            a = xaddr(w2 + 16kw, kl)
            @assert !haskey(sh2, a)
            sh2[a] = regs[t + 1][kw + 1]
        end
    end
    y = Vector{ComplexF64}(undef, 8192)
    for t in 0:511, p in 0:15                                  # coalesced store k = t + 512p
        k = t + 512p
        y[k + 1] = sh2[xaddr(k % 256, k ÷ 256)]
    end
    y
end

# ---- 8192 v2 = 32(p) × 8(w) × 32(l): 256 threads × 32 regs (EPT32, the TurboFFT top tier) ----
# pos = l + 32w + 256p; k = ka + 32kw + 256kl. FFT32 over p (regs) → ω256^{w·ka} → [ex1: thread
# (l,w2) takes ka ∈ {4w2+d, d=0..3} across all 8 w] → DFT8 over w per d (slot 8d+kw) →
# ω8192^{l·(ka+32kw)} → FFT32 over l (32 slots) → [ex2: row j = ka+32kw] → y[k].
# 256 rows: row&31 = ka on BOTH exchanges (32w ≡ 32kw ≡ 0 mod 32); final read row = t itself.
function fft32(v, s)
    e = fft16(Tuple(v[1:2:31]), s)
    o = fft16(Tuple(v[2:2:32]), s)
    t = ntuple(k -> o[k] * cispi(s * (k - 1) / 16), 16)
    (ntuple(k -> e[k] + t[k], 16)..., ntuple(k -> e[k] - t[k], 16)...)
end

function model_8192v2(x, s)
    regs = [ComplexF64[x[t + 256p + 1] for p in 0:31] for t in 0:255]
    sh = Dict{Int, ComplexF64}()
    for t in 0:255                                             # FFT32 over p + ω256^{w·ka} + ex1 write
        l = t % 32; w = t ÷ 32
        r = fft32(regs[t + 1], s)
        for ka in 0:31
            a = (32w + ka) * 32 + xor(l, ka)                   # row 32w + ka; row&31 = ka
            @assert !haskey(sh, a)
            sh[a] = r[ka + 1] * cispi(2s * w * ka / 256)
        end
    end
    for t in 0:255                                             # ex1 read + DFT8 over w + ω8192^{l·j}
        l = t % 32; w2 = t ÷ 32
        new = Vector{ComplexF64}(undef, 32)
        for d in 0:3
            ka = 4w2 + d
            y = fft8(Tuple(sh[(32w + ka) * 32 + xor(l, ka)] for w in 0:7), s)
            for kw in 0:7
                new[8d + kw + 1] = y[kw + 1] * cispi(2s * l * (ka + 32kw) / 8192)
            end
        end
        regs[t + 1] = new
    end
    for w2 in 0:7, slot in 1:32                                # FFT32 over l per warp per slot
        vals = ComplexF64[regs[l + 32w2 + 1][slot] for l in 0:31]
        lanefft32!(vals, s)
        for l in 0:31
            regs[l + 32w2 + 1][slot] = vals[l + 1]
        end
    end
    sh2 = Dict{Int, ComplexF64}()
    for t in 0:255                                             # ex2 write: row j = ka + 32kw
        l = t % 32; w2 = t ÷ 32; kl = brev5(l)
        for d in 0:3, kw in 0:7
            ka = 4w2 + d
            a = (ka + 32kw) * 32 + xor(kl, ka)                 # row&31 = ka
            @assert !haskey(sh2, a)
            sh2[a] = regs[t + 1][8d + kw + 1]
        end
    end
    y = Vector{ComplexF64}(undef, 8192)
    for t in 0:255, p in 0:31                                  # store k = t + 256p: row = t, col = p
        y[t + 256p + 1] = sh2[t * 32 + xor(p, t % 32)]
    end
    y
end

# ---- 8192 v4 = v2 with the lane-shuffle FFT32 replaced by a register FFT32 (cuFFT's shape) ------
# Measured driver: v2's 4×_lanefft32x8 = 320 shfl/thread = 31.7 µs of 125 (surgery 2026-07-03);
# cuFFT's vector_fft<8192, EPT<32>> profile shows 256T × 80 regs × 33 KB plane, NO shuffles.
# ex2 goes natural-order (col l ⊻ ka, no brev5); thread t' = j = ka+32kw reads its OWN row's 32
# cols (l ⊻ (j&31)) → FFT32 in registers → stores y[j + 256kl] land coalesced with no 3rd exchange.
function model_8192v4(x, s)
    regs = [ComplexF64[x[t + 256p + 1] for p in 0:31] for t in 0:255]
    sh = Dict{Int, ComplexF64}()
    for t in 0:255                                             # FFT32 over p + ω256^{w·ka} + ex1
        l = t % 32; w = t ÷ 32
        r = fft32(regs[t + 1], s)
        for ka in 0:31
            a = (32w + ka) * 32 + xor(l, ka)
            @assert !haskey(sh, a)
            sh[a] = r[ka + 1] * cispi(2s * w * ka / 256)
        end
    end
    for t in 0:255                                             # ex1 read + DFT8 over w + ω8192^{l·j}
        l = t % 32; w2 = t ÷ 32
        new = Vector{ComplexF64}(undef, 32)
        for d in 0:3
            ka = 4w2 + d
            y = fft8(Tuple(sh[(32w + ka) * 32 + xor(l, ka)] for w in 0:7), s)
            for kw in 0:7
                new[8d + kw + 1] = y[kw + 1] * cispi(2s * l * (ka + 32kw) / 8192)
            end
        end
        regs[t + 1] = new
    end
    sh2 = Dict{Int, ComplexF64}()
    for t in 0:255                                             # ex2 write: row j = ka + 32kw, col l
        l = t % 32; w2 = t ÷ 32
        for d in 0:3, kw in 0:7
            ka = 4w2 + d
            a = (ka + 32kw) * 32 + xor(l, ka)                  # row&31 = ka
            @assert !haskey(sh2, a)
            sh2[a] = regs[t + 1][8d + kw + 1]
        end
    end
    y = Vector{ComplexF64}(undef, 8192)
    for t in 0:255                                             # read own row t → FFT32 → coalesced
        vals = ComplexF64[sh2[t * 32 + xor(l, t % 32)] for l in 0:31]
        r = fft32(vals, s)
        for kl in 0:31
            y[t + 256kl + 1] = r[kl + 1]
        end
    end
    y
end

# ---- 4096 v3 = 32(p) × 4(w) × 32(l): 128 threads × 32 regs, register FFT32s (8192-v4 clone) -----
# pos = l + 32w + 128p; k = ka + 32kw + 128kl. FFT32 over p → ω128^{w·ka} → ex1 (rows 32w+ka,
# 128 rows, col l⊻ka) → thread (l,w2) takes ka = 8w2+d, d = 0..7 → DFT4 over w per d (slot 4d+kw)
# → ω4096^{l·(ka+32kw)} → ex2 natural (row j = ka+32kw, col l⊻ka) → own-row read → register FFT32
# → coalesced y[j + 128kl]. Device: r/i-split 16 KB F32 plane (4 blocks/SM), factored
# ω4096^{l·j} = ω4096^{l·ka} · ω128^{l·kw}.
function model_4096v3(x, s)
    regs = [ComplexF64[x[t + 128p + 1] for p in 0:31] for t in 0:127]
    sh = Dict{Int, ComplexF64}()
    for t in 0:127                                             # FFT32 over p + ω128^{w·ka} + ex1
        l = t % 32; w = t ÷ 32
        r = fft32(regs[t + 1], s)
        for ka in 0:31
            a = (32w + ka) * 32 + xor(l, ka)
            @assert !haskey(sh, a)
            sh[a] = r[ka + 1] * cispi(2s * w * ka / 128)
        end
    end
    for t in 0:127                                             # ex1 read + DFT4 over w + ω4096^{l·j}
        l = t % 32; w2 = t ÷ 32
        new = Vector{ComplexF64}(undef, 32)
        for d in 0:7
            ka = 8w2 + d
            y = fft4((sh[(32w + ka) * 32 + xor(l, ka)] for w in 0:3)..., s)
            for kw in 0:3
                new[4d + kw + 1] = y[kw + 1] * cispi(2s * l * (ka + 32kw) / 4096)
            end
        end
        regs[t + 1] = new
    end
    sh2 = Dict{Int, ComplexF64}()
    for t in 0:127                                             # ex2 write: row j = ka + 32kw, col l
        l = t % 32; w2 = t ÷ 32
        for d in 0:7, kw in 0:3
            ka = 8w2 + d
            a = (ka + 32kw) * 32 + xor(l, ka)                  # row&31 = ka
            @assert !haskey(sh2, a)
            sh2[a] = regs[t + 1][4d + kw + 1]
        end
    end
    y = Vector{ComplexF64}(undef, 4096)
    for t in 0:127                                             # read own row t → FFT32 → coalesced
        vals = ComplexF64[sh2[t * 32 + xor(l, t % 32)] for l in 0:31]
        r = fft32(vals, s)
        for kl in 0:31
            y[t + 128kl + 1] = r[kl + 1]
        end
    end
    y
end

# ---- 16384 = 32(p) × 16(w) × 32(l): 512 threads × 32 regs (the v4 design scaled) ----------------
# cuFFT profile at 16384: ONE kernel, 1024T EPT16, 56 regs, 66 KB padded F32 dynamic plane —
# i.e. the full 16384-float r/i plane FITS in the 99 KB opt-in, no chunked exchange. Two-pass is
# ruled out arithmetically: cuFFT streams 573 GB/s effective; 2× traffic caps a two-pass at 0.77.
# pos = l + 32w + 512p; k = ka + 32kw + 512kl. FFT32 over p → ω512^{w·ka} → ex1 (rows 32w+ka,
# 512 rows) → thread (l,w2) takes ka = 2w2+d, d = 0..1 → DFT16 over w per d (slot 16d+kw) →
# ω16384^{l·(ka+32kw)} (device: factored ω16384^{l·ka} · ω512^{l·kw}) → ex2 natural (row j =
# ka+32kw, col l⊻ka) → own-row read → register FFT32 → coalesced y[j + 512kl].
function model_16384(x, s)
    regs = [ComplexF64[x[t + 512p + 1] for p in 0:31] for t in 0:511]
    sh = Dict{Int, ComplexF64}()
    for t in 0:511                                             # FFT32 over p + ω512^{w·ka} + ex1
        l = t % 32; w = t ÷ 32
        r = fft32(regs[t + 1], s)
        for ka in 0:31
            a = (32w + ka) * 32 + xor(l, ka)
            @assert !haskey(sh, a)
            sh[a] = r[ka + 1] * cispi(2s * w * ka / 512)
        end
    end
    for t in 0:511                                             # ex1 read + DFT16 over w + ω16384^{l·j}
        l = t % 32; w2 = t ÷ 32
        new = Vector{ComplexF64}(undef, 32)
        for d in 0:1
            ka = 2w2 + d
            y = fft16(Tuple(sh[(32w + ka) * 32 + xor(l, ka)] for w in 0:15), s)
            for kw in 0:15
                new[16d + kw + 1] = y[kw + 1] * cispi(2s * l * (ka + 32kw) / 16384)
            end
        end
        regs[t + 1] = new
    end
    sh2 = Dict{Int, ComplexF64}()
    for t in 0:511                                             # ex2 write: row j = ka + 32kw, col l
        l = t % 32; w2 = t ÷ 32
        for d in 0:1, kw in 0:15
            ka = 2w2 + d
            a = (ka + 32kw) * 32 + xor(l, ka)                  # row&31 = ka
            @assert !haskey(sh2, a)
            sh2[a] = regs[t + 1][16d + kw + 1]
        end
    end
    y = Vector{ComplexF64}(undef, 16384)
    for t in 0:511                                             # read own row t → FFT32 → coalesced
        vals = ComplexF64[sh2[t * 32 + xor(l, t % 32)] for l in 0:31]
        r = fft32(vals, s)
        for kl in 0:31
            y[t + 512kl + 1] = r[kl + 1]
        end
    end
    y
end

# ---- 4096 = 8(p) × 4(v) × 4(u) × 32(l): 512 threads (warp wu = u + 4v), 3 exchanges ----------
# pos = l + 32wu + 512p; k = ka + 8kv + 32ku + 128kl. Chain: FFT8 over p → ω32^{v·ka} →
# [ex1: thread (l,u,v2) takes ka ∈ {2v2,2v2+1} across v] → DFT4 over v (slot 4d+kv) →
# ω128^{u·m}, m = ka+8kv → [ex2: thread (l,wu′) takes m ∈ {2wu′,2wu′+1} across u] →
# DFT4 over u (slot 4e+ku) → ω4096^{l·(m+32ku)} → FFT32 over l → [ex3] → y[k].
# All exchanges XOR-swizzled: addr = row·32 + (col ⊻ (row & 31)), 128 rows — no padding, 32 KB.
xaddr(r, c) = r * 32 + xor(c, r & 31)

function model_4096(x, s)
    regs = [ComplexF64[x[t + 512p + 1] for p in 0:7] for t in 0:511]
    sh = Dict{Int, ComplexF64}()
    for t in 0:511                                             # FFT8 over p + ω32^{v·ka} + ex1 write
        l = t % 32; wu = t ÷ 32; u = wu % 4; v = wu ÷ 4
        r = collect(fft8(Tuple(regs[t + 1]), s))
        for ka in 0:7
            a = xaddr((8v + ka) + 32u, l)
            @assert !haskey(sh, a)
            sh[a] = r[ka + 1] * cispi(2s * v * ka / 32)
        end
    end
    for t in 0:511                                             # ex1 read + DFT4 over v + ω128^{u·m}
        l = t % 32; wu = t ÷ 32; u = wu % 4; v2 = wu ÷ 4
        new = Vector{ComplexF64}(undef, 8)
        for d in 0:1
            ka = 2v2 + d
            y = fft4((sh[xaddr((8v + ka) + 32u, l)] for v in 0:3)..., s)
            for kv in 0:3
                m = ka + 8kv
                new[4d + kv + 1] = y[kv + 1] * cispi(2s * u * m / 128)
            end
        end
        regs[t + 1] = new
    end
    sh2 = Dict{Int, ComplexF64}()
    for t in 0:511                                             # ex2 write: row m·4 + u
        l = t % 32; wu = t ÷ 32; u = wu % 4; v2 = wu ÷ 4
        for d in 0:1, kv in 0:3
            m = (2v2 + d) + 8kv
            a = xaddr(m * 4 + u, l)
            @assert !haskey(sh2, a)
            sh2[a] = regs[t + 1][4d + kv + 1]
        end
    end
    for t in 0:511                                             # ex2 read + DFT4 over u + ω4096^{l·j}
        l = t % 32; wu = t ÷ 32
        new = Vector{ComplexF64}(undef, 8)
        for e in 0:1
            m = 2wu + e
            y = fft4((sh2[xaddr(m * 4 + u, l)] for u in 0:3)..., s)
            for ku in 0:3
                new[4e + ku + 1] = y[ku + 1] * cispi(2s * l * (m + 32ku) / 4096)
            end
        end
        regs[t + 1] = new
    end
    for wu in 0:15, slot in 1:8                                # FFT32 over l per warp per slot
        vals = ComplexF64[regs[l + 32wu + 1][slot] for l in 0:31]
        lanefft32!(vals, s)
        for l in 0:31
            regs[l + 32wu + 1][slot] = vals[l + 1]
        end
    end
    sh3 = Dict{Int, ComplexF64}()
    for t in 0:511                                             # ex3 write: row j = m + 32ku, col kl
        l = t % 32; wu = t ÷ 32; kl = brev5(l)
        for e in 0:1, ku in 0:3
            j = (2wu + e) + 32ku
            a = xaddr(j, kl)
            @assert !haskey(sh3, a)
            sh3[a] = regs[t + 1][4e + ku + 1]
        end
    end
    y = Vector{ComplexF64}(undef, 4096)
    for t in 0:511, p in 0:7                                   # coalesced store k = t + 512p
        k = t + 512p
        y[k + 1] = sh3[xaddr(k % 128, k ÷ 128)]
    end
    y
end

# ---- checks ---------------------------------------------------------------------------------
let x = randn(ComplexF64, 1024)
    for s in (-1, 1)
        X = refdft(x, s)
        # standalone lane-FFT32 check (catches sim errors before the full chain)
        v32 = randn(ComplexF64, 32); r32 = refdft(v32, s)
        vv = copy(v32); lanefft32!(vv, s)
        e32 = maximum(abs(vv[l + 1] - r32[brev5(l) + 1]) for l in 0:31)
        e1 = norm(model_naive(x, s) - X) / norm(X)
        e2 = norm(model_kernel(x, s) - X) / norm(X)
        @printf("s=%+d  lanefft32 %.2e %s  naive %.2e %s  kernel-faithful %.2e %s\n",
                s, e32, e32 <= 1e-12 ? "✓" : "✗", e1, e1 <= 1e-13 ? "✓" : "✗",
                e2, e2 <= 1e-13 ? "✓" : "✗")
    end
    for W in (1, 2, 4, 8), s in (-1, 1)
        xw = randn(ComplexF64, 256W)
        eW = norm(model_kernel_W(xw, s, W) - refdft(xw, s)) / norm(refdft(xw, s))
        cf = ex2_conflicts(W)
        @printf("W=%d n=%4d s=%+d  parametric %.2e %s  ex2 worst bank conflict %d-way %s\n",
                W, 256W, s, eW, eW <= 1e-13 ? "✓" : "✗", cf, cf == 1 ? "✓" : "✗")
    end
    for s in (-1, 1)
        x4 = randn(ComplexF64, 4096)
        ev2 = norm(model_4096v2(x4, s) - refdft(x4, s)) / norm(refdft(x4, s))
        @printf("4096v2 s=%+d  model %.2e %s\n", s, ev2, ev2 <= 1e-13 ? "✓" : "✗")
        x8 = randn(ComplexF64, 8192)
        e8 = norm(model_8192(x8, s) - refdft(x8, s)) / norm(refdft(x8, s))
        @printf("8192   s=%+d  model %.2e %s\n", s, e8, e8 <= 1e-13 ? "✓" : "✗")
        e8b = norm(model_8192v2(x8, s) - refdft(x8, s)) / norm(refdft(x8, s))
        @printf("8192v2 s=%+d  model %.2e %s (EPT32)\n", s, e8b, e8b <= 1e-13 ? "✓" : "✗")
        e8d = norm(model_8192v4(x8, s) - refdft(x8, s)) / norm(refdft(x8, s))
        @printf("8192v4 s=%+d  model %.2e %s (EPT32, register FFT32, no shuffles)\n",
                s, e8d, e8d <= 1e-13 ? "✓" : "✗")
        e4v3 = norm(model_4096v3(x4, s) - refdft(x4, s)) / norm(refdft(x4, s))
        @printf("4096v3 s=%+d  model %.2e %s (EPT32, register FFT32, no shuffles)\n",
                s, e4v3, e4v3 <= 1e-13 ? "✓" : "✗")
        x16 = randn(ComplexF64, 16384)
        e16 = norm(model_16384(x16, s) - refdft(x16, s)) / norm(refdft(x16, s))
        @printf("16384  s=%+d  model %.2e %s (EPT32, register FFT32, single kernel)\n",
                s, e16, e16 <= 1e-13 ? "✓" : "✗")
        e4 = norm(model_4096(x4, s) - refdft(x4, s)) / norm(refdft(x4, s))
        # ex3-read bank audit (the only pattern not fixed-row): banks kl ⊻ (r & 31) per (wu, p)
        cf = maximum(maximum(count(==(b), banks) for b in banks) for banks in
                     ([xaddr((l + 32wu + 512p) % 128, (l + 32wu + 512p) ÷ 128) % 32 for l in 0:31]
                      for wu in 0:15, p in 0:7))
        @printf("4096 s=%+d  model %.2e %s  ex3-read worst conflict %d-way %s\n",
                s, e4, e4 <= 1e-13 ? "✓" : "✗", cf, cf == 1 ? "✓" : "✗")
    end
end
