# =============================================================================
# C6. Figure 14 of the thesis: the sample size against the distance to the solution.
#
# The reference arm (Naive(0.75, 2), Update N-emp, I/CRV, BHHH). The thesis says
# "the solution" without saying which; both are drawn: x^, the minimiser of f over
# the population, and beta*, the parameter that generated the data. They differ by
# about 8.5e-3 on data seed 0 of the package's logit and by 0.58 on the thesis data,
# so the two curves part once the run is that close.
# N_k is the size drawn at iteration k, from point x_{k-1}; it is drawn against the
# distance of that point.
# =============================================================================

function c6_size_vs_distance(; reduced::Bool = false)
    ch5_check_constants()
    arch = ch5_archive("c6_size_vs_distance"; reduced = reduced)
    seeds = reduced ? CH5_ONE_SEED : ch5_seeds(false)
    save_config(arch; configs = [(c3_label(:nested, "BHHH"), () -> (rule = ch5_naive(),
                                  model = BHHHModel(), subsolver = SteihaugCG()))],
                params = ch5_params(ch5_problem(0)), seed = collect(seeds.oracle),
                extra = ch5_extra(reduced = reduced, notes = Dict("data_seeds" => seeds.data)))
    E = c3_entries(:nested, "BHHH", () -> BHHHModel(); reduced = reduced, seeds = seeds)
    foreach(e -> ch5_check_active(e.run), E)
    gap = norm(ch5_minimiser(ch5_problem(0)) .- β_true(ch5_problem(0)))

    io = IOBuffer()
    println(io, "C6, figure 14: N_k against the distance of the point it was drawn at\n")
    @printf(io, "||x^ - beta*|| on data seed 0 = %.6e\n\n", gap)
    sc = E[1].score; K = sc.iters
    # The distance below which ||x - beta*|| stops tracking ||x - x^||: the first point
    # where the two differ by more than a factor 2.
    split = findfirst(i -> sc.dist_star[i] > 2 * sc.dist_hat[i], 1:K + 1)
    @printf(io, "reference: the two distances first differ by a factor 2 at point %s, where N = %s\n",
            split === nothing ? "-" : string(split - 1),
            split === nothing || split > K ? "-" : string(sc.Ng[split]))
    @printf(io, "reference: final distance to x^ %.3e, to beta* %.3e\n",
            sc.dist_hat[end], sc.dist_star[end])
    tab = String(take!(io)); print(tab)
    save_table(arch, "c6_size_vs_distance.txt", tab)

    d_hat = sc.dist_hat[1:K]; d_str = sc.dist_star[1:K]
    plt = plot(max.(d_hat, 1e-16), sc.Ng; xscale = :log10, yscale = :log10, xflip = true,
               marker = :circle, ms = 3, label = "against ||x - x^||",
               xlabel = "distance of the point N_k was drawn at", ylabel = "N_k",
               title = "C6: N_k against the distance (I/CRV, BHHH, data 0, oracle 0)")
    plot!(plt, d_str, sc.Ng; marker = :square, ms = 3, label = "against ||x - beta*||")
    vline!(plt, [gap]; ls = :dot, label = "||x^ - beta*||")
    savefig_archived(arch, "c6_size_vs_distance.pdf", plt)
    ch5_dat(arch, "c6-size-vs-distance.dat",
            ["C6, figure 14: N_k drawn at iteration k = 1..K from point x_{k-1}, and the distances of",
             "x_{k-1} to x^ (minimiser over the population) and to beta*. Naive(0.75, 2), Update N-emp,",
             @sprintf("I/CRV, BHHH, data seed 0, oracle seed 0. ||x^ - beta*|| = %.10e", gap)],
            ["k", "N", "dist_hat", "dist_star"], [collect(1:K), sc.Ng, d_hat, d_str])
    for e in E
        ch5_save_run(arch, @sprintf("c6_d%02d_o%02d", e.data_seed, e.oracle_seed), e.run, e.score)
    end
    finalize_archive(arch)
    return E
end
