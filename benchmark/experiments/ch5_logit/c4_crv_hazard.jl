# =============================================================================
# C4. Figure 12 of the thesis: the danger of common random variables.
#
# Under CRV (:prefix) the first N_k individuals are always the batch, so a run on a
# small N_k converges towards the minimiser of that prefix, and the thesis describes
# a cycle: a spike of N_k, a fall when the larger batch shows the run is far from
# the solution, possibly again. Two measures:
#
#   hazardous falls  falls of N_k decided while the exact gradient was rising, the
#                    count of task 14b: N_{k+1} < N_k with ||grad f(x_k)|| >
#                    ||grad f(x_{k-1})||;
#   rebounds         points at which ||x_k - x^|| climbs back to at least twice its
#                    running minimum, the trace a cycle leaves in the distance.
#
# On the population of the thesis the individuals are i.i.d., so a prefix is a
# random sample and the hazard should be mild. The labelled variant, outside the
# thesis, orders the same individuals so that a short prefix is atypical: sorted by
# the component of their score at x^ along x^, largest first. Only :prefix is
# affected by the order; the other two schemes are run on it as controls.
# =============================================================================

"The population of the thesis, its individuals reordered as described above."
function c4_ordered_problem()
    get!(_CH5_PROBLEMS, (0, true)) do
        prob = ch5_problem(0); xhat = ch5_minimiser(prob)
        S = scores(prob, xhat, collect(1:prob.M))
        key = vec(transpose(S) * (xhat ./ norm(xhat)))
        perm = sortperm(key; rev = true)
        MultinomialLogit(prob.X[perm, :, :], prob.y[perm]; β_star = β_true(prob))
    end
end

function c4_hazard(sc)
    N, g, d = sc.Ng, sc.g, sc.dist_hat
    falls = [k for k in 1:length(N) - 1 if N[k + 1] < N[k]]
    # N_{k+1} is decided at the end of iteration k, from the point x_k = g[k + 1].
    hz = [k for k in falls if k >= 1 && g[k + 1] > g[k]]
    runmin = accumulate(min, d)
    rebounds = count(j -> d[j] >= 2 * runmin[j - 1], 2:length(d))
    return (falls = length(falls), hazardous = length(hz), rebounds = rebounds)
end

function c4_crv_hazard(; reduced::Bool = false)
    ch5_check_constants()
    arch = ch5_archive("c4_crv_hazard"; reduced = reduced)
    seeds = reduced ? CH5_ONE_SEED : ch5_seeds(false)
    seeds_ordered = (oracle = seeds.oracle, data = Int[])
    save_config(arch; configs = [(string(s), () -> (rule = ch5_naive(), model = BHHHModel(),
                                                     subsolver = SteihaugCG()))
                                 for s in C3_SCHEMES],
                params = ch5_params(ch5_problem(0)), seed = collect(seeds.oracle),
                extra = ch5_extra(reduced = reduced, notes = Dict(
                    "population_iid" => "the thesis's, data seed 0 (and further data seeds)",
                    "population_ordered" => "outside the thesis: data seed 0 reordered by " *
                        "the score at x^ projected on x^/||x^||, largest first")))
    io = IOBuffer()
    println(io, "C4, figure 12: the CRV hazard, Naive(0.75, 2), Update N-emp, BHHH\n")
    R = Dict{Tuple{String, Symbol}, Any}()
    for (pop, mk) in (("i.i.d. (thesis)", nothing), ("ordered (outside the thesis)", c4_ordered_problem))
        @printf(io, "population: %s\n", pop)
        @printf(io, "%-14s %-22s %-22s %-22s %-22s %-22s\n", "scheme", "falls of N_k",
                "hazardous falls", "rebounds", "iterations", "terms")
        for sch in C3_SCHEMES
            E = if mk === nothing
                c3_entries(sch, "BHHH", () -> BHHHModel(); reduced = reduced, seeds = seeds)
            else
                lab = "C4 ordered, $sch"
                ch5_sweep(lab, (_, o) -> ch5_run(mk(), ch5_naive(); scheme = sch,
                                                 oracle_seed = o, label = lab);
                          reduced = reduced, seeds = seeds_ordered)
            end
            # The ordered problem's score must be against its own population, which
            # has the same minimiser; ch5_sweep scored it on data seed 0's problem,
            # whose individuals are the same, so f, grad f and x^ agree.
            R[(pop, sch)] = E
            H = [c4_hazard(e.score) for e in E]
            @printf(io, "%-14s %-22s %-22s %-22s %-22s %-22s\n", sch,
                    ch5_quant([h.falls for h in H]), ch5_quant([h.hazardous for h in H]),
                    ch5_quant([h.rebounds for h in H]), ch5_quant([e.score.iters for e in E]),
                    ch5_quant([e.score.terms for e in E]))
        end
        println(io)
    end
    tab = String(take!(io)); print(tab)
    save_table(arch, "c4_crv_hazard.txt", tab)

    for (pop, tag) in (("i.i.d. (thesis)", "iid"), ("ordered (outside the thesis)", "ordered"))
        p1 = plot(ylabel = "||x_k - x^||", yscale = :log10, legend = :topright,
                  title = "C4: $pop, data 0, oracle 0")
        p2 = plot(xlabel = "iteration k", ylabel = "N_k", yscale = :log10, legend = false)
        cols = Any[]; names = String[]
        for sch in C3_SCHEMES
            sc = R[(pop, sch)][1].score
            plot!(p1, 0:length(sc.dist_hat) - 1, max.(sc.dist_hat, 1e-16); label = string(sch))
            plot!(p2, 1:length(sc.Ng), sc.Ng; label = string(sch))
            append!(cols, [collect(0:length(sc.dist_hat) - 1), sc.dist_hat, sc.g,
                           collect(1:length(sc.Ng)), sc.Ng])
            append!(names, ["point_$sch", "dist_hat_$sch", "g_true_$sch", "k_$sch", "N_$sch"])
        end
        savefig_archived(arch, "c4_crv_hazard_$tag.pdf", plot(p1, p2; layout = (2, 1), size = (700, 700)))
        ch5_dat(arch, "c4-crv-hazard-$tag.dat",
                ["C4, figure 12: distance to x^ and exact ||grad f|| at point k = 0..K, N_k at iteration k = 1..K,",
                 "population $pop, Naive(0.75, 2), Update N-emp, BHHH, data seed 0, oracle seed 0."],
                names, cols)
        for sch in C3_SCHEMES, e in R[(pop, sch)]
            ch5_save_run(arch, @sprintf("c4_%s_%s_d%02d_o%02d", tag, sch, e.data_seed,
                                        e.oracle_seed), e.run, e.score)
        end
    end
    finalize_archive(arch)
    return R
end
