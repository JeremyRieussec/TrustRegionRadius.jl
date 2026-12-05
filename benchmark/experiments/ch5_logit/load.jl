# =============================================================================
# benchmark/experiments/ch5_logit/load.jl
#
# Load the chapter 5 campaign: the package, the harness and the archive layer of
# the benchmark, then the shared settings and every experiment.
#
#   julia --project=benchmark -e 'include("benchmark/experiments/ch5_logit/load.jl"); ch5_all(reduced = true)'
#
# Not through benchmark/initialisation.jl, which also loads CUTEst and the
# deterministic experiments: none of them is needed here, and CUTEst needs a
# Fortran compiler that this campaign has no use for. harness.jl falls back
# gracefully when CUTEst is absent.
# =============================================================================

using TrustRegionRadius
using LinearAlgebra, Random, Statistics, Printf
using TOML, Dates, JLD2
using Plots

const CH5_BENCH = normpath(joinpath(@__DIR__, "..", ".."))
include(joinpath(CH5_BENCH, "harness.jl"))
include(joinpath(CH5_BENCH, "archive.jl"))

include("common.jl")
include("c1_raw_size.jl")
include("c2_smoothing.jl")
include("c3_schemes.jl")
include("c4_crv_hazard.jl")
include("c6_size_vs_distance.jl")
include("c7_variances.jl")
include("c8_coactivation.jl")
include("c9_inner_product.jl")
include("run_all.jl")
