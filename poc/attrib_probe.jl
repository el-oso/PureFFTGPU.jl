# Attribution probe (Ada campaign): where do the missing GB/s go at n=1024-shape?
# Four NATIVE skeletons (not FFTs — throughput ceilings only; probe-only, not wired anywhere):
#   copy      : load 4 complex/thread → store                      (global streaming ceiling)
#   shared    : + 5 rounds of shared write/barrier/read/barrier    (our exchange pipeline, no math)
#   sharedmath: shared + r4-style twiddle math per round           (≈ our real kernel's structure)
#   shuffle   : + 5 rounds of 4× shfl_sync lane exchanges, no shared/barriers (the KA-inexpressible form)
# All: 256 threads/block, 1024 complexF32 per block, in-place, 32 MB working set.
using CUDA, Printf
include(joinpath(@__DIR__, "poc_common.jl"))

function k_copy!(data)
    t = threadIdx().x; blk = blockIdx().x
    base = (blk - Int32(1)) * Int32(1024)
    @inbounds begin
        v1 = data[base + t]; v2 = data[base + t + Int32(256)]
        v3 = data[base + t + Int32(512)]; v4 = data[base + t + Int32(768)]
        s99 = 0.999f0   # perturbed store: a verbatim self-copy gets DCE-eliminated (measured 17 TB/s)
        data[base + t] = v1 * s99; data[base + t + Int32(256)] = v2 * s99
        data[base + t + Int32(512)] = v3 * s99; data[base + t + Int32(768)] = v4 * s99
    end
    nothing
end

function k_shared!(data)
    t = threadIdx().x; blk = blockIdx().x
    base = (blk - Int32(1)) * Int32(1024)
    sre = CuStaticSharedArray(Float32, 1024)
    sim = CuStaticSharedArray(Float32, 1024)
    @inbounds begin
        v1 = data[base + t]; v2 = data[base + t + Int32(256)]
        v3 = data[base + t + Int32(512)]; v4 = data[base + t + Int32(768)]
        for s in 1:5
            sre[t] = real(v1); sre[t + Int32(256)] = real(v2)
            sre[t + Int32(512)] = real(v3); sre[t + Int32(768)] = real(v4)
            sim[t] = imag(v1); sim[t + Int32(256)] = imag(v2)
            sim[t + Int32(512)] = imag(v3); sim[t + Int32(768)] = imag(v4)
            sync_threads()
            i = t == Int32(1024) ? Int32(1) : t + Int32(1)   # rotated re-gather (forces real traffic)
            v1 = complex(sre[i], sim[i]); v2 = complex(sre[i + Int32(255)], sim[i + Int32(255)])
            v3 = complex(sre[i + Int32(511)], sim[i + Int32(511)]); v4 = complex(sre[i + Int32(767)], sim[i + Int32(767)])
            sync_threads()
        end
        data[base + t] = v1; data[base + t + Int32(256)] = v2
        data[base + t + Int32(512)] = v3; data[base + t + Int32(768)] = v4
    end
    nothing
end

@inline function _mathmix(v1, v2, v3, v4, wr, wi)
    x1 = complex(muladd(real(v2), wr, -(imag(v2) * wi)), muladd(real(v2), wi, imag(v2) * wr))
    x2 = complex(muladd(real(v3), wr, -(imag(v3) * wi)), muladd(real(v3), wi, imag(v3) * wr))
    x3 = complex(muladd(real(v4), wr, -(imag(v4) * wi)), muladd(real(v4), wi, imag(v4) * wr))
    y0 = v1 + x2; y1 = v1 - x2
    y2 = x1 + x3; y3 = complex(imag(x1) - imag(x3), real(x3) - real(x1))
    (y0 + y2, y1 + y3, y0 - y2, y1 - y3)
end

function k_sharedmath!(data, wre, wim)
    t = threadIdx().x; blk = blockIdx().x
    base = (blk - Int32(1)) * Int32(1024)
    sre = CuStaticSharedArray(Float32, 1024)
    sim = CuStaticSharedArray(Float32, 1024)
    @inbounds begin
        v1 = data[base + t]; v2 = data[base + t + Int32(256)]
        v3 = data[base + t + Int32(512)]; v4 = data[base + t + Int32(768)]
        for s in 1:5
            sre[t] = real(v1); sre[t + Int32(256)] = real(v2)
            sre[t + Int32(512)] = real(v3); sre[t + Int32(768)] = real(v4)
            sim[t] = imag(v1); sim[t + Int32(256)] = imag(v2)
            sim[t + Int32(512)] = imag(v3); sim[t + Int32(768)] = imag(v4)
            sync_threads()
            i = t == Int32(1024) ? Int32(1) : t + Int32(1)
            v1 = complex(sre[i], sim[i]); v2 = complex(sre[i + Int32(255)], sim[i + Int32(255)])
            v3 = complex(sre[i + Int32(511)], sim[i + Int32(511)]); v4 = complex(sre[i + Int32(767)], sim[i + Int32(767)])
            wr = wre[t]; wi = wim[t]
            v1, v2, v3, v4 = _mathmix(v1, v2, v3, v4, wr, wi)
            sync_threads()
        end
        data[base + t] = v1; data[base + t + Int32(256)] = v2
        data[base + t + Int32(512)] = v3; data[base + t + Int32(768)] = v4
    end
    nothing
end

function k_shuffle!(data, wre, wim)
    t = threadIdx().x; blk = blockIdx().x
    base = (blk - Int32(1)) * Int32(1024)
    mask = 0xffffffff
    @inbounds begin
        v1 = data[base + t]; v2 = data[base + t + Int32(256)]
        v3 = data[base + t + Int32(512)]; v4 = data[base + t + Int32(768)]
        for s in 1:5
            # 4 lane exchanges per round ≈ one stage's data movement, register-only
            v1 = complex(shfl_xor_sync(mask, real(v1), 1), shfl_xor_sync(mask, imag(v1), 1))
            v2 = complex(shfl_xor_sync(mask, real(v2), 2), shfl_xor_sync(mask, imag(v2), 2))
            v3 = complex(shfl_xor_sync(mask, real(v3), 4), shfl_xor_sync(mask, imag(v3), 4))
            v4 = complex(shfl_xor_sync(mask, real(v4), 8), shfl_xor_sync(mask, imag(v4), 8))
            wr = wre[t]; wi = wim[t]
            v1, v2, v3, v4 = _mathmix(v1, v2, v3, v4, wr, wi)
        end
        data[base + t] = v1; data[base + t + Int32(256)] = v2
        data[base + t + Int32(512)] = v3; data[base + t + Int32(768)] = v4
    end
    nothing
end

xd = CUDA.rand(ComplexF32, 1024 * 4096)   # 32 MB: the L2-resident regime under test
wre = CUDA.rand(Float32, 256); wim = CUDA.rand(Float32, 256)
bytes = 2 * length(xd) * 8
println("clock: ", clock_state())
for (name, f!) in ("copy" => () -> (@cuda threads=256 blocks=4096 k_copy!(xd); nothing),
                   "shared" => () -> (@cuda threads=256 blocks=4096 k_shared!(xd); nothing),
                   "sharedmath" => () -> (@cuda threads=256 blocks=4096 k_sharedmath!(xd, wre, wim); nothing),
                   "shuffle" => () -> (@cuda threads=256 blocks=4096 k_shuffle!(xd, wre, wim); nothing))
    m, _ = time_median_ns(f!; reps = 100)
    @printf("%-11s %10.1f ns   %.0f GB/s\n", name, m, bytes / m)
end
println("reference: cuFFT n=1024 ≈ 874 GB/s; our KA kernel ≈ 570 GB/s")
