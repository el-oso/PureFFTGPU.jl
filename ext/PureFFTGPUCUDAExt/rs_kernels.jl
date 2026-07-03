# Register-strided row-FFT kernels + the large-n F32 plan (CuLargePlan): the v4 treatment of
# the two-pass strided pass. Generated kernels rsfft{256,512,1024,2048}! (tile = W rows × L,
# W = 8192/L, 256 threads, row values in registers/EPT32; padded plane only for the r/i-split
# gather, the per-row exchange, and the :R/:RW2 store reorder). Store modes fold at compile
# time: :T transposed, :TW2 = :T + factored fourstep twiddle, :R row store, :RW2 = twiddle + :R.
# Routes (formal gate numbers, galen locked 1920, 2026-07-04):
#   2^18 = 512×512, 2^19 = 512×1024: register-strided TWO-pass (0.90 / 0.83 — GATE)
#   2^20 = 4096×256, 2^21 = 8192×256, 2^22 = 8192×512: THREE-sweep rs-:RW2 → contiguous family
#   kernel → native 32×32 transpose (0.73-0.76 — the arc-1 documented miss, was 0.56-0.71; the
#   robust ≥0.8 needs a fused-transpose family kernel, deferred to the parity endgame arc).
# Measured per-pass rates and the design log: port/gpu_poc/RESULTS.md, port/gpu_poc/regstrided2.jl.
# The transpose plateaus at ~425 GB/s on Ada regardless of swizzle/tile width (measured).

xn = ["x$(c)" for c in vcat('1':'9', 'A':'W')]
BK = ["a", "b", "c", "d"]
S16 = vcat(string.(1:9), ["A", "B", "C", "D", "E", "F", "G"])
dst32(pre) = join([begin
    grp = collect((8i):(8i + 7))
    "        " * join(["$(pre)$(BK[k ÷ 8 + 1])r$(k % 8 + 1), $(pre)$(BK[k ÷ 8 + 1])i$(k % 8 + 1)" for k in grp], ", ") *
        (i == 3 ? " =" : ",")
end for i in 0:3], "\n")
fftcall(v) = "            _fft32(" * join(v[1:16], ", ") * ",\n                   " * join(v[17:32], ", ") * ", fwd)"

function gen_rsfft(L::Int)
    W = 8192 ÷ L
    Lp = L + (L == 512 ? 17 : 1)                # padded row-region stride (529/1025/2049)
    plane = W * Lp
    tpr = 256 ÷ W                                # threads per row
    io = IOBuffer()
    p(s) = println(io, s)
    p("function rsfft$(L)!(dst, src, lamre, lamim, w64re, w64im, t1re, t1im, t2re, t2im,")
    p("                    fwd::Val{FWD}, ::Val{MODE}) where {FWD, MODE}")
    p("    t = threadIdx().x - Int32(1)")
    p("    gt = blockIdx().x - Int32(1)")
    p("    sh = CuStaticSharedArray(Float32, $plane)")
    p("    R = Int32(size(src, 1))")
    p("    rowtiles = R ÷ Int32($W)")
    p("    bat = gt ÷ rowtiles")
    p("    r0 = (gt % rowtiles) * Int32($W)")
    p("    row = t ÷ Int32($tpr)")
    p("    rb = row * Int32($Lp)")
    p("    @inbounds begin")
    # ---- gather: 32 el-mapped W-chunk loads; real → plane, imag held; then FFT-mapped reads
    for e in 0:31
        p("        c$(e + 1) = src[(r0 + (t + Int32($(256e))) % Int32($W)) + R * ((t + Int32($(256e))) ÷ Int32($W)) + R * Int32($L) * bat + 1]")
    end
    for e in 0:31
        p("        sh[((t + Int32($(256e))) % Int32($W)) * Int32($Lp) + (t + Int32($(256e))) ÷ Int32($W) + 1] = real(c$(e + 1))")
    end
    p("        sync_threads()")
    if L == 256
        p("        μ = t % Int32(8)")
        for q in 0:31
            p("        $(xn[q + 1])r = sh[rb + μ + Int32($(8q)) + 1]")
        end
    elseif L == 512
        p("        μ = t % Int32(16)")
        for q in 0:31
            p("        $(xn[q + 1])r = sh[rb + μ + Int32($(16q)) + 1]")
        end
    elseif L == 1024
        p("        λ = t % Int32(32)")
        for q in 0:31
            p("        $(xn[q + 1])r = sh[rb + λ + Int32($(32q)) + 1]")
        end
    else # 2048
        p("        ν = t % Int32(64)")
        p("        λ = ν % Int32(32)")
        p("        h = ν ÷ Int32(32)")
        for q in 0:31
            p("        $(xn[q + 1])r = sh[rb + ν + Int32($(64q)) + 1]")
        end
    end
    p("        sync_threads()")
    for e in 0:31
        p("        sh[((t + Int32($(256e))) % Int32($W)) * Int32($Lp) + (t + Int32($(256e))) ÷ Int32($W) + 1] = imag(c$(e + 1))")
    end
    p("        sync_threads()")
    ib = L in (256, 512) ? "μ" : L == 1024 ? "λ" : "ν"
    st1 = L == 256 ? 8 : L == 512 ? 16 : L == 1024 ? 32 : 64
    for q in 0:31
        idx = q == 0 ? ib : "$ib + Int32($(st1 * q))"
        p("        $(xn[q + 1])i = sh[rb + $idx + 1]")
    end
    for q in 0:31
        p("        $(xn[q + 1]) = complex($(xn[q + 1])r, $(xn[q + 1])i)")
    end
    # ---- register FFT32 over p → banks a..d (ka = 0..31)
    p(dst32(""))
    p(fftcall(xn))
    if L == 1024
        # ω1024^{λ·ka} [ka·32 + λ]
        for ka in 1:31
            bk = BK[ka ÷ 8 + 1]; sl = ka % 8 + 1
            p("        $(bk)r$(sl), $(bk)i$(sl) = _cmul($(bk)r$(sl), $(bk)i$(sl), lamre[λ + Int32($(32ka)) + 1], lamim[λ + Int32($(32ka)) + 1])")
        end
        p("        sync_threads()")
        for v in ("r", "i")
            for ka in 0:31
                bk = BK[ka ÷ 8 + 1]; sl = ka % 8 + 1
                col = ka == 0 ? "λ" : "(λ ⊻ Int32($ka))"
                off = ka == 0 ? "" : " + Int32($(32ka))"
                p("        sh[rb$(off) + $col + 1] = $(bk)$(v)$(sl)")
            end
            p("        sync_threads()")
            p("        s0 = rb + λ * Int32(32)")
            for l in 0:31
                col = l == 0 ? "λ" : "(λ ⊻ Int32($l))"
                if v == "r"
                    p("        gr$(l + 1) = sh[s0 + $col + 1]")
                else
                    p("        $(xn[l + 1]) = complex(gr$(l + 1), sh[s0 + $col + 1])")
                end
            end
            v == "r" && p("        sync_threads()")
        end
        p(dst32(""))
        p(fftcall(xn))
        # thread λ owns X[λ + 32kl], kl = 0..31 (bank slot order)
        p("        kbase = λ")
        kexpr = ["Int32($(32kl))" for kl in 0:31]
    elseif L == 256
        # ω256^{μ·ka} [ka·8 + μ]; 8-wide lines; thread μ takes lines {μ, μ+8, μ+16, μ+24}
        for ka in 1:31
            bk = BK[ka ÷ 8 + 1]; sl = ka % 8 + 1
            p("        $(bk)r$(sl), $(bk)i$(sl) = _cmul($(bk)r$(sl), $(bk)i$(sl), lamre[μ + Int32($(8ka)) + 1], lamim[μ + Int32($(8ka)) + 1])")
        end
        p("        sync_threads()")
        for v in ("r", "i")
            for ka in 0:31
                bk = BK[ka ÷ 8 + 1]; sl = ka % 8 + 1
                key = ka & 7
                col = key == 0 ? "μ" : "(μ ⊻ Int32($key))"
                off = ka == 0 ? "" : " + Int32($(8ka))"
                p("        sh[rb$(off) + $col + 1] = $(bk)$(v)$(sl)")
            end
            p("        sync_threads()")
            for j in 0:3, m in 0:7
                col = m == 0 ? "μ" : "(Int32($m) ⊻ μ)"
                p("        m$(j)$(v)$(m + 1) = sh[rb + μ * Int32(8) + Int32($(64j)) + $col + 1]")
            end
            v == "r" && p("        sync_threads()")
        end
        for j in 0:3
            args = join(["o$(j)r$(m + 1), o$(j)i$(m + 1)" for m in 0:7], ", ")
            ins = join(["m$(j)r$(m + 1), m$(j)i$(m + 1)" for m in 0:7], ", ")
            p("        $args =")
            p("            _fft8($ins, fwd)")
        end
        p("        kbase = μ")
    elseif L == 512
        # ω512^{μ·ka} [ka·16 + μ]
        for ka in 1:31
            bk = BK[ka ÷ 8 + 1]; sl = ka % 8 + 1
            p("        $(bk)r$(sl), $(bk)i$(sl) = _cmul($(bk)r$(sl), $(bk)i$(sl), lamre[μ + Int32($(16ka)) + 1], lamim[μ + Int32($(16ka)) + 1])")
        end
        p("        sync_threads()")
        # exchange slot: rb + ka·16 + (μ ⊻ (ka&15)); reader thread μ takes lines {μ, μ+16}
        for v in ("r", "i")
            for ka in 0:31
                bk = BK[ka ÷ 8 + 1]; sl = ka % 8 + 1
                key = ka & 15
                col = key == 0 ? "μ" : "(μ ⊻ Int32($key))"
                off = ka == 0 ? "" : " + Int32($(16ka))"
                p("        sh[rb$(off) + $col + 1] = $(bk)$(v)$(sl)")
            end
            p("        sync_threads()")
            for (li, base) in ((0, "μ * Int32(16)"), (1, "μ * Int32(16) + Int32(256)"))
                for m in 0:15
                    keyed = m == 0 ? "(μ ⊻ (μ % Int32(16)))" : "((μ ⊻ Int32($m)) ⊻ (μ % Int32(16)))"
                    # col = m ⊻ (ka&15) with ka = μ (+16): key = μ&15 = μ
                    col = m == 0 ? "μ" : "(Int32($m) ⊻ μ)"
                    nm = li == 0 ? "g$(v)$(m + 1)" : "h$(v)$(m + 1)"
                    p("        $nm = sh[rb + $base + $col + 1]")
                end
            end
            v == "r" && p("        sync_threads()")
        end
        # two register FFT16s: line μ (g), line μ+16 (h)
        for (pre, nm) in (("g", "e"), ("h", "f"))
            a1 = join(["$(nm)r$(S16[m + 1]), $(nm)i$(S16[m + 1])" for m in 0:7], ", ")
            a2 = join(["$(nm)r$(S16[m + 1]), $(nm)i$(S16[m + 1])" for m in 8:15], ", ")
            g1 = join(["$(pre)r$(m + 1), $(pre)i$(m + 1)" for m in 0:7], ", ")
            g2 = join(["$(pre)r$(m + 1), $(pre)i$(m + 1)" for m in 8:15], ", ")
            p("        $a1,")
            p("        $a2 =")
            p("            _fft16($g1,")
            p("                   $g2, fwd)")
        end
        # values: e-slot kμ ↔ X[μ + 32kμ]; f-slot kμ ↔ X[μ+16 + 32kμ]
        p("        kbase = μ")
        kexpr = String[]
    else # 2048
        # phase-1 twiddle ω64^{h·ka}: h = 1 warps multiply by w64[ka] (warp-uniform predicate)
        p("        if h == Int32(1)")
        for ka in 1:31
            bk = BK[ka ÷ 8 + 1]; sl = ka % 8 + 1
            p("            $(bk)r$(sl), $(bk)i$(sl) = _cmul($(bk)r$(sl), $(bk)i$(sl), w64re[Int32($(ka)) + 1], w64im[Int32($(ka)) + 1])")
        end
        p("        end")
        p("        sync_threads()")
        # ex1: line 32h + ka (64 lines × 32), col λ ⊻ ka; reader (λ, h2) takes ka = 16h2 + d
        p("        kd = h * Int32(16)                       # this thread reads ka = kd + d")
        for v in ("r", "i")
            for ka in 0:31
                bk = BK[ka ÷ 8 + 1]; sl = ka % 8 + 1
                col = ka == 0 ? "λ" : "(λ ⊻ Int32($ka))"
                p("        sh[rb + h * Int32(1024) + Int32($(32ka)) + $col + 1] = $(bk)$(v)$(sl)")
            end
            p("        sync_threads()")
            for d in 0:15, hh in 0:1
                nm = "$(v == "r" ? "g" : "q")$(d + 1)_$(hh)"
                p("        $nm = sh[rb + Int32($(1024hh)) + (kd + Int32($d)) * Int32(32) + (λ ⊻ (kd + Int32($d))) + 1]")
            end
            v == "r" && p("        sync_threads()")
        end
        # DFT2 over h per d → slots (d, kh); then ω2048^{λ·(ka+32kh)} = lam[ka·32+λ] · (kh=1: w64[λ])
        for d in 0:15
            p("        u$(d)0r = g$(d + 1)_0 + g$(d + 1)_1; u$(d)0i = q$(d + 1)_0 + q$(d + 1)_1")
            p("        u$(d)1r = g$(d + 1)_0 - g$(d + 1)_1; u$(d)1i = q$(d + 1)_0 - q$(d + 1)_1")
        end
        p("        wlr = w64re[λ + 1]; wli = w64im[λ + 1]")
        for d in 0:15
            p("        u$(d)0r, u$(d)0i = _cmul(u$(d)0r, u$(d)0i, lamre[(kd + Int32($d)) * Int32(32) + λ + 1], lamim[(kd + Int32($d)) * Int32(32) + λ + 1])")
            p("        u$(d)1r, u$(d)1i = _cmul(u$(d)1r, u$(d)1i, lamre[(kd + Int32($d)) * Int32(32) + λ + 1], lamim[(kd + Int32($d)) * Int32(32) + λ + 1])")
            p("        u$(d)1r, u$(d)1i = _cmul(u$(d)1r, u$(d)1i, wlr, wli)")
        end
        p("        sync_threads()")
        # ex2: line j = ka + 32kh ∈ 0..63, col λ ⊻ (j&31) = λ ⊻ ka; own-line read (thread ν)
        for v in ("r", "i")
            for d in 0:15, kh in 0:1
                fld = v == "r" ? "u$(d)$(kh)r" : "u$(d)$(kh)i"
                p("        sh[rb + Int32($(1024kh)) + (kd + Int32($d)) * Int32(32) + (λ ⊻ (kd + Int32($d))) + 1] = $fld")
            end
            p("        sync_threads()")
            p("        s0 = rb + ν * Int32(32)")
            for l in 0:31
                col = l == 0 ? "(ν % Int32(32))" : "((ν % Int32(32)) ⊻ Int32($l))"
                if v == "r"
                    p("        gr$(l + 1) = sh[s0 + $col + 1]")
                else
                    p("        $(xn[l + 1]) = complex(gr$(l + 1), sh[s0 + $col + 1])")
                end
            end
            v == "r" && p("        sync_threads()")
        end
        p(dst32(""))
        p(fftcall(xn))
        p("        kbase = ν")
        kexpr = ["Int32($(64kl))" for kl in 0:31]
    end
    # ---- store section (MODE folds) --------------------------------------------------------
    # value list: (kexpr offsets from kbase) per bank slot; L=512 uses e/f banks with its own ks
    vals = L == 256 ?
        [("o$(j)r$(kq + 1)", "o$(j)i$(kq + 1)",
          (8j + 32kq == 0 ? "" : " + Int32($(8j + 32kq))"), j) for j in 0:3 for kq in 0:7] :
        L == 512 ?
        [("$(nm)r$(S16[kμ + 1])", "$(nm)i$(S16[kμ + 1])",
          (li == 0 ? "" : " + Int32(16)") * " + Int32($(32kμ))", li)
         for (li, nm) in ((0, "e"), (1, "f")) for kμ in 0:15] :
        [("$(BK[kl ÷ 8 + 1])r$(kl % 8 + 1)", "$(BK[kl ÷ 8 + 1])i$(kl % 8 + 1)",
          kl == 0 ? "" : " + " * (L == 1024 ? "Int32($(32kl))" : "Int32($(64kl))"), 0) for kl in 0:31]
    abanks = L == 256 ? (0, 8, 16, 24) : L == 512 ? (0, 16) : (0,)
    p("        grow = r0 + row                           # global row")
    p("        if MODE === :TW2 || MODE === :RW2")
    for (bi, aoff) in enumerate(abanks)
        ao = aoff == 0 ? "kbase % Int32(32)" : "(kbase + Int32($aoff))"
        p("            tw$(bi)r = t1re[$ao + Int32(32) * grow + 1]")
        p("            tw$(bi)i = t1im[$ao + Int32(32) * grow + 1]")
    end
    for (vr, vi, off, bank) in vals
        boff = "(kbase$(off)) ÷ Int32(32)"
        p("            $vr, $vi = _cmul($vr, $vi, tw$(bank + 1)r, tw$(bank + 1)i)")
        p("            $vr, $vi = _cmul($vr, $vi, t2re[$boff + Int32($(L ÷ 32)) * grow + 1], t2im[$boff + Int32($(L ÷ 32)) * grow + 1])")
    end
    p("        end")
    p("        if MODE === :R || MODE === :RW2")
    p("            sync_threads()")
    for v in ("r", "i")
        for (vr, vi, off, _) in vals
            p("            sh[rb + kbase$(off) + 1] = $(v == "r" ? vr : vi)")
        end
        p("            sync_threads()")
        for e in 0:31
            nm = v == "r" ? "or$(e + 1)" : "oi$(e + 1)"
            p("            $nm = sh[((t + Int32($(256e))) % Int32($W)) * Int32($Lp) + (t + Int32($(256e))) ÷ Int32($W) + 1]")
        end
        v == "r" && p("            sync_threads()")
    end
    for e in 0:31
        p("            dst[(r0 + (t + Int32($(256e))) % Int32($W)) + R * ((t + Int32($(256e))) ÷ Int32($W)) + R * Int32($L) * bat + 1] = complex(or$(e + 1), oi$(e + 1))")
    end
    p("        else")
    p("            db = Int32($L) * grow + Int32($L) * R * bat + kbase")
    for (vr, vi, off, _) in vals
        p("            dst[db$(off) + 1] = complex($vr, $vi)")
    end
    p("        end")
    p("    end")
    p("    nothing")
    p("end")
    String(take!(io))
end

for L in (256, 512, 1024, 2048)
    ksrc = gen_rsfft(L); include_string(@__MODULE__, ksrc)
end

# ---- host-side tables + launcher ------------------------------------------------------------
function rs_tables(::Type{Float32}, L::Int; inverse::Bool = false)
    s = inverse ? 2.0 : -2.0
    if L == 256
        lamre = Float32[real(cispi(s * μ * ka / 256)) for ka in 0:31 for μ in 0:7]
        lamim = Float32[imag(cispi(s * μ * ka / 256)) for ka in 0:31 for μ in 0:7]
        w64 = (Float32[0], Float32[0])
    elseif L == 512
        lam = [Float32(fun(cispi(s * μ * ka / 512))) for fun in (real, imag), ka in 0:31, μ in 0:15]
        lamre = vec(lam[1, :, :]'); lamim = vec(lam[2, :, :]')     # [ka·16 + μ]
        w64 = (Float32[0], Float32[0])
    elseif L == 1024
        lamre = Float32[real(cispi(s * λ * ka / 1024)) for ka in 0:31 for λ in 0:31]
        lamim = Float32[imag(cispi(s * λ * ka / 1024)) for ka in 0:31 for λ in 0:31]
        w64 = (Float32[0], Float32[0])
    else
        lamre = Float32[real(cispi(s * λ * ka / 2048)) for ka in 0:31 for λ in 0:31]
        lamim = Float32[imag(cispi(s * λ * ka / 2048)) for ka in 0:31 for λ in 0:31]
        w64 = (Float32[real(cispi(s * k / 64)) for k in 0:31],     # ω64^{k}
               Float32[imag(cispi(s * k / 64)) for k in 0:31])
    end
    (CuArray(lamre), CuArray(lamim), CuArray(w64[1]), CuArray(w64[2]))
end

const _RS_KERNELS = Dict(256 => rsfft256!, 512 => rsfft512!, 1024 => rsfft1024!, 2048 => rsfft2048!)

function rs_launcher(::Type{Float32}, L::Int; inverse::Bool = false)
    f = _RS_KERNELS[L]
    tabs = rs_tables(Float32, L; inverse)
    fwd = Val(!inverse)
    W = 8192 ÷ L
    function (dst, src, t1re, t1im, t2re, t2im, mode::Val)
        R = size(src, 1); nb = size(src, 3)
        @cuda threads = 256 blocks = (R ÷ W) * nb maxregs = 128 f(
            dst, src, tabs..., t1re, t1im, t2re, t2im, fwd, mode)
        nothing
    end
end

# ---- native 32×32-tile transpose (all dims multiples of 32; padded tile, 4 rows/thread) -------
function ntranspose!(dst, src)
    tx = threadIdx().x - Int32(1)                # 0..31 (columns of the tile)
    ty = threadIdx().y - Int32(1)                # 0..7
    gx = blockIdx().x - Int32(1)                 # tile col index (src rows / 32)
    gy = blockIdx().y - Int32(1)                 # tile row index (src cols / 32)
    b = blockIdx().z - Int32(1)
    R = Int32(size(src, 1)); C = Int32(size(src, 2))
    tile = CuStaticSharedArray(ComplexF32, (33, 32))
    r = gx * Int32(32) + tx
    @inbounds for k in Int32(0):Int32(3)
        c = gy * Int32(32) + ty + Int32(8) * k
        tile[tx + 1, ty + Int32(8) * k + 1] = src[r + R * c + R * C * b + 1]
    end
    sync_threads()
    ct = gx * Int32(32) + ty
    rt = gy * Int32(32) + tx
    @inbounds for k in Int32(0):Int32(3)
        dst[rt + C * (ct + Int32(8) * k) + C * R * b + 1] = tile[ty + Int32(8) * k + 1, tx + 1]
    end
    nothing
end

# ---- factored fourstep twiddle tables (copy of PureFFTKAExt's fourstep_twiddles2; the B7
# package merge dedupes): ω_n^{j1·k2} = T1[a + 32j1] · T2[b + (n2/32)j1], k2 = a + 32b ---------
function _rs_fourstep_twiddles2(::Type{T}, n1::Int, n2::Int; inverse::Bool = false) where {T}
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

# ---- CuLargePlan: F32 large-n (2^18..2^22), batched-in-place ---------------------------------
# 2^18/2^19: two-pass  p1 = rs(n2, :TW2) x→S (n2-major), p2 = rs(n1, :R) S→x.
# 2^20+:     three-sweep p1 = rs(n2, :RW2) x→S (j1-contiguous), p2 = family(n1) in-place on S,
#            T = ntranspose! S→x. Scratch n·nbatch, plan-owned (alloc_scratch mints fresh).
struct CuLargePlan{P1, F2, W} <: PureFFT.AbstractFFTPlan{Float32}
    n::Int
    n1::Int
    n2::Int
    nbatch::Int
    inverse::Bool
    three::Bool
    p1!::P1
    fam2::F2                                     # ShuffleFFTW (three-sweep) or rs launcher (two-pass)
    t1re::W; t1im::W; t2re::W; t2im::W
    default_scratch::CuArray{ComplexF32, 1}
end

_rs_split(n::Int) = n == 1 << 18 ? (512, 512, false) :
                    n == 1 << 19 ? (512, 1024, false) :
                    n == 1 << 20 ? (1024, 1024, false) :
                    n == 1 << 21 ? (8192, 256, true) : (8192, 512, true)

function CuLargePlan(n::Int, nbatch::Int; inverse::Bool = false)
    n1, n2, three = _rs_split(n)
    tw = _rs_fourstep_twiddles2(Float32, n1, n2; inverse)
    p1! = rs_launcher(Float32, n2; inverse)
    fam2 = three ? ShuffleFFTW(n1; inverse) : rs_launcher(Float32, n1; inverse)
    scr = CUDA.zeros(ComplexF32, n * nbatch)
    CuLargePlan(n, n1, n2, nbatch, inverse, three, p1!, fam2,
                CuArray(tw[1]), CuArray(tw[2]), CuArray(tw[3]), CuArray(tw[4]), scr)
end

PureFFT.plan_length(p::CuLargePlan)::Int = p.n
PureFFT.plan_inverse(p::CuLargePlan)::Bool = p.inverse
PureFFT.alloc_scratch(p::CuLargePlan) = CUDA.zeros(ComplexF32, p.n * p.nbatch)

function _cularge_apply!(p::CuLargePlan, x, scr)
    length(x) == p.n * p.nbatch ||
        throw(DimensionMismatch("CuLargePlan n·nbatch = $(p.n * p.nbatch) ≠ input length $(length(x))"))
    n1, n2, nb = p.n1, p.n2, p.nbatch
    xv = vec(x)
    if p.three
        xr = reshape(xv, n1, n2, nb)
        S = reshape(vec(scr), n1, n2, nb)
        p.p1!(S, xr, p.t1re, p.t1im, p.t2re, p.t2im, Val(:RW2))
        p.fam2(vec(S))
        xout = reshape(xv, n2, n1, nb)
        @cuda threads = (32, 8) blocks = (n1 ÷ 32, n2 ÷ 32, nb) ntranspose!(xout, S)
    else
        xr = reshape(xv, n1, n2, nb)
        S = reshape(vec(scr), n2, n1, nb)
        p.p1!(S, xr, p.t1re, p.t1im, p.t2re, p.t2im, Val(:TW2))
        p.fam2(xr, S, p.t1re, p.t1im, p.t2re, p.t2im, Val(:R))
    end
    return x
end
# vector/matrix methods kept separate (the detect_ambiguities lesson vs src/threads.jl)
PureFFT.apply_unnormalized!(p::CuLargePlan, x::AbstractVector{ComplexF32}, scratch) =
    _cularge_apply!(p, x, isnothing(scratch) ? p.default_scratch : scratch)
PureFFT.apply_unnormalized!(p::CuLargePlan, x::AbstractMatrix{ComplexF32}, scratch) =
    _cularge_apply!(p, x, isnothing(scratch) ? p.default_scratch : scratch)
PureFFT.apply_unnormalized!(p::CuLargePlan, x::AbstractArray) =
    PureFFT.apply_unnormalized!(p, x, nothing)
