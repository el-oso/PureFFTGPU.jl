# Native CUDA.jl twin: mechanical translation of stockham_ka.jl — identical algorithm, identical
# launch shape (256 threads × nbatch blocks), identical shared layout (two split-plane ping-pong
# buffers), and the SAME r4_stage! arithmetic (bit-identical outputs by construction). The only
# differences are the kernel-language constructs: threadIdx/blockIdx, CuStaticSharedArray, sync_threads.
using CUDA

function stockham1024_native_kernel!(data, wre, wim)
    t   = threadIdx().x
    col = blockIdx().x
    are = CuStaticSharedArray(Float32, 1024)
    aim = CuStaticSharedArray(Float32, 1024)
    bre = CuStaticSharedArray(Float32, 1024)
    bim = CuStaticSharedArray(Float32, 1024)
    tt = Int32(t - 1)
    @inbounds for p in Int32(0):Int32(3)
        i = tt + p * Int32(256)
        c = data[i + 1, col]
        are[i + 1] = real(c); aim[i + 1] = imag(c)
    end
    sync_threads()
    r4_stage!(bre, bim, are, aim, wre, wim, tt, Int32(1),   Int32(0));  sync_threads()
    r4_stage!(are, aim, bre, bim, wre, wim, tt, Int32(4),   Int32(1));  sync_threads()
    r4_stage!(bre, bim, are, aim, wre, wim, tt, Int32(16),  Int32(5));  sync_threads()
    r4_stage!(are, aim, bre, bim, wre, wim, tt, Int32(64),  Int32(21)); sync_threads()
    r4_stage!(bre, bim, are, aim, wre, wim, tt, Int32(256), Int32(85)); sync_threads()
    @inbounds for p in Int32(0):Int32(3)
        i = tt + p * Int32(256)
        data[i + 1, col] = complex(bre[i + 1], bim[i + 1])
    end
    nothing
end

struct StockhamNative{W}
    wre::W
    wim::W
end

StockhamNative() = StockhamNative(CuArray(stockham1024_twiddles(Float32)[1]),
                                  CuArray(stockham1024_twiddles(Float32)[2]))

function (s::StockhamNative)(data::CuMatrix{ComplexF32})
    n, nbatch = size(data)
    @assert n == 1024
    @cuda threads = 256 blocks = nbatch stockham1024_native_kernel!(data, s.wre, s.wim)
    CUDA.synchronize()
    data
end
