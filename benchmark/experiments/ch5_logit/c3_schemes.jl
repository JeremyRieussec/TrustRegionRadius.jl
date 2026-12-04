# =============================================================================
# C3. Figure 11 of the thesis: IRV, I/CRV and CRV.
# C5. Figure 13 of the thesis: the radius under the subsampled Hessian and BHHH.
#
# Naive(0.75, 2) over Update N-emp, the three schemes (:independent, :nested,
# :prefix) under BHHH and under the exact Hessian of the batch (the thesis's
# "subsampled Hessian", H_k = S_k), Jeremy's decision of 4 December 2026. The thesis
# reports that the common-variable schemes "use far less iterations to converge";
# the question is whether the advantage holds in iterations, in terms, or both, and
# on how many seeds.
#
# C5 reads the I/CRV runs of the same grid: the thesis does not say which scheme its
# figure 13 used, and I/CRV is the one it recommends after figure 12.
# =============================================================================

const C3_SCHEMES = (:independent, :nested, :prefix)
const C3_MODELS  = (("BHHH", () -> BHHHModel()), ("subsampled H", () -> ExactHessian()))

c3_label(sch, mname) = "C3 Naive, $sch, $mname"

function c3_entries(sch, mname, mk; reduced::Bool, seeds)
    lab = c3_label(sch, mname)
    return ch5_sweep(lab, (prob, o) -> ch5_run(prob, ch5_naive(); scheme = sch, model = mk(),
                                               oracle_seed = o, label = lab);
                     reduced = reduced, seeds = seeds)
end

function c3_schemes(; reduced::Bool = false)
    ch5_check_constants()
    arch = ch5_archive("c3_schemes"; reduced = reduced)
    seeds = reduced ? CH5_ONE_SEED : ch5_seeds(false)
    models = reduced ? C3_MODELS[1:1] : C3_MODELS
    save_config(arch; configs = [(c3_label(s, mn), () -> (rule = ch5_naive(), model = mk(),
                                                          subsolver = SteihaugCG()))
                                 for s in C3_SCHEMES for (mn, mk) in models],
                params = ch5_params(ch5_problem(0)), seed = collect(seeds.oracle),
                extra = ch5_extra(reduced = reduced, notes = Dict("data_seeds" => seeds.data)))
    io = IOBuffer()
    println(io, "C3, figure 11: the three schemes under Naive(0.75, 2), Update N-emp\n")
    R = Dict{Tuple{Symbol, String}, Any}()
    for (mn, mk) in models
        println(io, "model: ", mn)
        print(io, CH5_ARM_HEADER)
        for sch in C3_SCHEMES
            E = c3_entries(sch, mn, mk; reduced = reduced, seeds = seeds)
            foreach(e -> (ch5_check_active(e.run); ch5_check_naive_bound(e.run)), E)
            R[(sch, mn)] = E
            print(io, ch5_arm_row(string(sch), E))
        end
        println(io)
    end
    # Paired by seed: does the common scheme beat IRV on the same seed?
    println(io, "Paired by seed, against :independent on the same seed and model:")
    for (mn, _) in models, sch in (:nested, :prefix)
        A = R[(:independent, mn)]; B = R[(sch, mn)]
        fewer_it = count(i -> B[i].score.iters < A[i].score.iters, eachindex(A))
        fewer_tm = count(i -> B[i].score.terms < A[i].score.terms, eachindex(A))
        conv_b = count(i -> B[i].score.g_final <= CH5_G_TRUE, eachindex(B))
        conv_a = count(i -> A[i].score.g_final <= CH5_G_TRUE, eachindex(A))
        @printf(io, "  %-14s %-8s fewer iterations on %d of %d seeds, fewer terms on %d of %d; converged (exact) %d against %d\n",
                mn, sch, fewer_it, length(A), fewer_tm, length(A), conv_b, conv_a)
    end
    println(io)
    for (mn, _) in models, sch in C3_SCHEMES
        print(io, ch5_seed_lines("$sch, $mn", R[(sch, mn)]))
    end
    tab = String(take!(io)); print(tab)
    save_table(arch, "c3_schemes.txt", tab)

    for (mn, _) in models
        tag = mn == "BHHH" ? "bhhh" : "subsampledH"
        p1 = plot(ylabel = "N_k", yscale = :log10, legend = :bottomright,
                  title = "C3: schemes under $mn (data 0, oracle 0)")
        p2 = plot(xlabel = "iteration k", ylabel = "||x_k - x^||", yscale = :log10, legend = false)
        cols = Any[]; names = String[]
        for sch in C3_SCHEMES
            sc = R[(sch, mn)][1].score
            plot!(p1, 1:length(sc.Ng), sc.Ng; label = string(sch))
            plot!(p2, 0:length(sc.dist_hat) - 1, max.(sc.dist_hat, 1e-16); label = string(sch))
            append!(cols, [collect(1:length(sc.Ng)), sc.Ng, collect(0:length(sc.dist_hat) - 1),
                           sc.dist_hat, sc.dist_star, sc.cost])
            append!(names, ["k_$sch", "N_$sch", "point_$sch", "dist_hat_$sch",
                            "dist_star_$sch", "cost_$sch"])
        end
        savefig_archived(arch, "c3_schemes_$tag.pdf", plot(p1, p2; layout = (2, 1), size = (700, 700)))
        ch5_dat(arch, "c3-schemes-$tag.dat",
                ["C3, figure 11: N_k (iteration k = 1..K) and distances at point k = 0..K, model $mn,",
                 "Naive(0.75, 2), Update N-emp, data seed 0, oracle seed 0.",
                 "dist_hat to the minimiser over the population, dist_star to beta*; cost = cumulative terms after point k."],
                names, cols)
        for sch in C3_SCHEMES, e in R[(sch, mn)]
            ch5_save_run(arch, @sprintf("c3_%s_%s_d%02d_o%02d", tag, sch, e.data_seed,
                                        e.oracle_seed), e.run, e.score)
        end
    end
    finalize_archive(arch)
    return R
end

function c5_radius(; reduced::Bool = false)
    ch5_check_constants()
    arch = ch5_archive("c5_radius"; reduced = reduced)
    seeds = reduced ? CH5_ONE_SEED : ch5_seeds(false)
    save_config(arch; configs = [(c3_label(:nested, mn), () -> (rule = ch5_naive(), model = mk(),
                                                               subsolver = SteihaugCG()))
                                 for (mn, mk) in C3_MODELS],
                params = ch5_params(ch5_problem(0)), seed = collect(seeds.oracle),
                extra = ch5_extra(reduced = reduced,
                                  notes = Dict("scheme" => "nested (I/CRV), a reading",
                                               "data_seeds" => seeds.data)))
    io = IOBuffer()
    println(io, "C5, figure 13: the radius under the subsampled Hessian and under BHHH (I/CRV)\n")
    @printf(io, "%-14s %-26s %-26s %-26s\n", "model", "active iterations",
            "last active iteration", "iterations")
    R = Dict{String, Any}()
    for (mn, mk) in C3_MODELS
        E = c3_entries(:nested, mn, mk; reduced = reduced, seeds = seeds)
        foreach(e -> ch5_check_active(e.run), E)
        R[mn] = E
        act = [e.run.stats.solver_specific[:active_trajectory] for e in E]
        @printf(io, "%-14s %-26s %-26s %-26s\n", mn, ch5_quant(count.(act)),
                ch5_quant([something(findlast(a), 0) for a in act]),
                ch5_quant([e.score.iters for e in E]))
    end
    println(io, "\nreference seed (data 0, oracle 0):")
    for (mn, _) in C3_MODELS
        ss = R[mn][1].run.stats.solver_specific
        @printf(io, "  %-14s active at iterations %s\n", mn,
                string(findall(ss[:active_trajectory])))
    end
    tab = String(take!(io)); print(tab)
    save_table(arch, "c5_radius.txt", tab)

    panels = Any[]
    for (mn, _) in C3_MODELS
        e = R[mn][1]; ss = e.run.stats.solver_specific; K = e.run.stats.iter
        Δ = ss[:delta_trajectory][1:K]; s = ss[:step_trajectory]; act = ss[:active_trajectory]
        p = plot(1:K, Δ; yscale = :log10, label = "Delta_k", ylabel = mn,
                 title = mn == "BHHH" ? "" : "C5: radius and step (I/CRV, data 0, oracle 0)")
        plot!(p, 1:K, s; label = "||s_k||", ls = :dash)
        scatter!(p, findall(act), s[act]; label = "active", ms = 3)
        push!(panels, p)
        tag = mn == "BHHH" ? "bhhh" : "subsampledH"
        ch5_dat(arch, "c5-radius-$tag.dat",
                ["C5, figure 13: Delta_k, ||s_k|| and the activity flag at iteration k = 1..K, model $mn,",
                 "Naive(0.75, 2), Update N-emp, scheme nested (I/CRV), data seed 0, oracle seed 0."],
                ["k", "Delta", "step", "active", "accepted", "N"],
                [collect(1:K), Δ, s, act, ss[:accepted_trajectory], e.score.Ng])
    end
    plot!(panels[end]; xlabel = "iteration k")
    savefig_archived(arch, "c5_radius.pdf", plot(panels...; layout = (2, 1), size = (700, 700)))
    finalize_archive(arch)
    return R
end
