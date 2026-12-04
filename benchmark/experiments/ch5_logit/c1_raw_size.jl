# =============================================================================
# C1. Figure 9 of the thesis: the sample size without smoothing.
#
# Update N-emp bare, independent draws (IRV), BHHH. The thesis reports that the
# size "is very unstable with large differences from one iteration to another".
# Two statistics answer it: the share of iterations at the floor N_min, and the
# spread of N_{k+1}/N_k, on the reference run and over the seeds.
# =============================================================================

function c1_raw_size(; reduced::Bool = false)
    ch5_check_constants()
    arch = ch5_archive("c1_raw_size"; reduced = reduced)
    label = "raw N-emp, IRV, BHHH"
    make = (prob, o) -> ch5_run(prob, ch5_certified(); scheme = :independent,
                                oracle_seed = o, label = label)
    save_config(arch; configs = [(label, () -> (rule = ch5_certified(), model = BHHHModel(),
                                                 subsolver = SteihaugCG()))],
                params = ch5_params(ch5_problem(0)), seed = collect(ch5_seeds(reduced).oracle),
                extra = ch5_extra(reduced = reduced,
                                  notes = Dict("scheme" => "independent (IRV)",
                                               "data_seeds" => ch5_seeds(reduced).data)))
    E = ch5_sweep(label, make; reduced = reduced)
    foreach(e -> ch5_check_active(e.run), E)

    at_floor(N) = count(==(CH5.N_min), N) / length(N)
    ratios(N) = [N[k + 1] / N[k] for k in 1:length(N) - 1]

    io = IOBuffer()
    println(io, "C1, figure 9: Update N-emp without smoothing, IRV, BHHH\n")
    print(io, CH5_ARM_HEADER, ch5_arm_row(label, E), "\n")
    @printf(io, "%-24s %-26s %-26s %-26s %-26s\n", "", "share at N_min",
            "min N_{k+1}/N_k", "max N_{k+1}/N_k", "N_max")
    ref = E[1].score
    @printf(io, "%-24s %-26.4f %-26.4g %-26.4g %-26d\n", "reference (0, 0)",
            at_floor(ref.Ng), minimum(ratios(ref.Ng)), maximum(ratios(ref.Ng)), maximum(ref.Ng))
    @printf(io, "%-24s %-26s %-26s %-26s %-26s\n", "all seeds, med [q10, q90]",
            ch5_quant([at_floor(e.score.Ng) for e in E]),
            ch5_quant([minimum(ratios(e.score.Ng)) for e in E]),
            ch5_quant([maximum(ratios(e.score.Ng)) for e in E]),
            ch5_quant([maximum(e.score.Ng) for e in E]))
    println(io, "\n", ch5_seed_lines(label, E))
    tab = String(take!(io)); print(tab)
    save_table(arch, "c1_raw_size.txt", tab)

    plt = plot(xlabel = "iteration k", ylabel = "N_k", yscale = :log10, legend = :topleft,
               title = "C1: Update N-emp without smoothing (IRV, BHHH)")
    for e in E[2:end]
        plot!(plt, 1:length(e.score.Ng), e.score.Ng; color = :gray, alpha = 0.25, label = "")
    end
    plot!(plt, 1:length(ref.Ng), ref.Ng; color = :black, lw = 1.5, label = "data 0, oracle 0")
    savefig_archived(arch, "c1_raw_size.pdf", plt)

    ch5_dat(arch, "c1-raw-size-reference.dat",
            ["C1, figure 9: N_k of Update N-emp without smoothing, IRV, BHHH, data seed 0, oracle seed 0",
             "iteration k = 1..K; N is the size drawn at iteration k"],
            ["k", "N"], [collect(1:length(ref.Ng)), ref.Ng])
    ch5_dat(arch, "c1-raw-size-seeds.dat",
            ["C1: one line per seed. share_floor = share of iterations at N_min = $(CH5.N_min)"],
            ["data_seed", "oracle_seed", "iters", "terms", "share_floor", "ratio_min",
             "ratio_max", "N_max", "g_true_final"],
            [[e.data_seed for e in E], [e.oracle_seed for e in E], [e.score.iters for e in E],
             [e.score.terms for e in E], [at_floor(e.score.Ng) for e in E],
             [minimum(ratios(e.score.Ng)) for e in E], [maximum(ratios(e.score.Ng)) for e in E],
             [maximum(e.score.Ng) for e in E], [e.score.g_final for e in E]])
    for e in E
        ch5_save_run(arch, @sprintf("c1_d%02d_o%02d", e.data_seed, e.oracle_seed), e.run, e.score)
    end
    finalize_archive(arch)
    return E
end
