# =============================================================================
# benchmark/experiments/ch5_logit/run_all.jl
#
# The entry point of the chapter 5 campaign: the checks, then every experiment in
# an order that lets the later ones reuse the runs of the earlier (C3 feeds C4, C5,
# C6, C7 and C9).
#
#   julia --project=benchmark -e 'include("benchmark/experiments/ch5_logit/load.jl"); ch5_all(reduced = true)'
#   julia --project=benchmark -e 'include("benchmark/experiments/ch5_logit/load.jl"); ch5_all()'
#
# One experiment alone: replace ch5_all() by its function, e.g. c3_schemes().
#
# On the data of the thesis experiments, which stay outside the repository:
#
#   julia --project=benchmark -e 'include("benchmark/experiments/ch5_logit/load.jl"); ch5_instance!(:L10; path = "<...>/L10.csv"); ch5_all(only = ["C3", "C5", "C6", "C8"])'
# =============================================================================

const CH5_EXPERIMENTS = [
    ("C1", c1_raw_size), ("C3", c3_schemes), ("C5", c5_radius), ("C4", c4_crv_hazard),
    ("C6", c6_size_vs_distance), ("C7", c7_variances), ("C8", c8_coactivation),
    ("C9", c9_inner_product), ("C2", c2_smoothing),
]

"""
    ch5_all(; reduced = false, only = nothing)

Check the constants and the reference arm, then run the experiments, each into its
own archive, on the instance chosen by `ch5_instance!` (the package's logit unless
told otherwise). The reference arm is always checked on the package's logit. `only` takes a vector of names such as `["C3", "C8"]`. Prints the wall
time of each, which REPRODUCE.md records.
"""
function ch5_all(; reduced::Bool = false, only = nothing)
    println("instance: ", ch5_instance_line())
    c = ch5_check_constants()
    @printf("f(0) - log 5 = %.3e, z(0.95) = %.10f\n", c.f0_err, c.z)
    t = @elapsed r = ch5_check_reference()
    @printf("reference arm: %s, %d iterations, %d terms (%.1f s)\n", r.stats.status,
            r.stats.iter, samples_used(r.nlp).total, t)
    times = Pair{String, Float64}[]
    for (nm, f) in CH5_EXPERIMENTS
        only === nothing || nm in only || continue
        t = @elapsed f(; reduced = reduced)
        push!(times, nm => t)
        @printf("%s done in %.1f s\n", nm, t)
    end
    println("\nwall time per experiment", reduced ? " (reduced)" : "", ":")
    for (nm, t) in times
        @printf("  %s  %8.1f s\n", nm, t)
    end
    return times
end
