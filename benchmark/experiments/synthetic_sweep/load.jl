# =============================================================================
# benchmark/experiments/synthetic_sweep/load.jl
#
# Load the synthetic sweep: the chapter 5 campaign, whose settings, runner, scoring
# and checks it reuses, then the sweep itself.
#
#   julia +1.11.0 --project=benchmark -e 'include("benchmark/experiments/synthetic_sweep/load.jl"); synthetic_sweep(reduced = true)'
# =============================================================================

include(joinpath(@__DIR__, "..", "ch5_logit", "load.jl"))
include("synthetic_sweep.jl")
