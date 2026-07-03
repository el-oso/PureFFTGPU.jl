# ReTestItems discovers every `@testitem` under test/. The suite runs on the KA CPU backend —
# no GPU required (the CI story); GPU-specific golden/gate runs live in bench/run_gpu.jl.
# Filtered runs: Pkg.test(test_args=["pat"]) — name-regex, OR'd.
using ReTestItems
using PureFFTGPU

if isempty(ARGS)
    runtests(PureFFTGPU)
else
    runtests(PureFFTGPU; name = Regex(join(ARGS, "|"), "i"))
end
