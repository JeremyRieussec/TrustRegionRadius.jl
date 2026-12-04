# =============================================================================
# C2. Figure 10 of the thesis: the smoothing techniques.
#
# The size update functions of section 5.2.2 over Update N-emp: none, Naive(0.75, 2),
# its monotone case a = 1, CMS(m̄) and CMS-cum(m̄) for m̄ in {2, 5, 10}. The thesis
# gives no m̄. Figure 10 compares Naive and CMS-cum; CMS is defined in the same
# section and drawn nowhere.
#
# The thesis does not say which scheme figure 10 used. It comes before I/CRV is
# introduced, so IRV is the first reading; but under IRV Naive does not converge in
# 300 iterations, which would empty the comparison the thesis draws ("the
# computational overhead [...] seems to be compensated by the fast convergence"). So
# both IRV and I/CRV are run, and the question is answered under each.
# =============================================================================

const C2_MBAR = (2, 5, 10)

function c2_arms(reduced::Bool)
    arms = Tuple{String, Function}[
        ("none", () -> ch5_certified()),
        ("Naive(0.75,2)", () -> ch5_naive()),
        ("monotone (a=1)", () -> ch5_naive(a = 1.0)),
    ]
    for m in (reduced ? (5,) : C2_MBAR)
        push!(arms, ("CMS($m)", () -> ch5_cms(m; mode = :cms)))
        push!(arms, ("CMS-cum($m)", () -> ch5_cms(m; mode = :cms_cum)))
    end
    return arms
end

function c2_smoothing(; reduced::Bool = false)
    ch5_check_constants()
    arch = ch5_archive("c2_smoothing"; reduced = reduced)
    schemes = reduced ? (:nested,) : (:independent, :nested)
    seeds = reduced ? CH5_ONE_SEED : ch5_seeds(false)
    arms = c2_arms(reduced)
    save_config(arch; configs = [(nm, () -> (rule = f(), model = BHHHModel(),
                                              subsolver = SteihaugCG())) for (nm, f) in arms],
                params = ch5_params(ch5_problem(0)), seed = collect(seeds.oracle),
                extra = ch5_extra(reduced = reduced,
                                  notes = Dict("schemes" => string.(collect(schemes)),
                                               "mbar_grid" => collect(C2_MBAR),
                                               "data_seeds" => seeds.data)))

    io = IOBuffer()
    println(io, "C2, figure 10: size update functions over Update N-emp, BHHH\n")
    R = Dict{Tuple{Symbol, String}, Any}()
    for sch in schemes
        @printf(io, "scheme = :%s\n", sch)
        print(io, CH5_ARM_HEADER)
        for (nm, f) in arms
            lab = "C2 $nm, $sch"
            E = ch5_sweep(lab, (prob, o) -> ch5_run(prob, f(); scheme = sch,
                                                    oracle_seed = o, label = lab);
                          reduced = reduced, seeds = seeds)
            foreach(e -> ch5_check_active(e.run), E)
            nm == "Naive(0.75,2)" && foreach(e -> ch5_check_naive_bound(e.run), E)
            R[(sch, nm)] = E
            print(io, ch5_arm_row(nm, E))
        end
        # When N first reaches the population, among the runs that reach it.
        println(io, "\nfirst iteration at N = M, med [q10, q90] over the runs that reach it (count):")
        for (nm, _) in arms
            v = [e.score.first_N_pop for e in R[(sch, nm)] if e.score.first_N_pop > 0]
            @printf(io, "  %-16s %-28s (%d of %d)\n", nm, ch5_quant(v), length(v),
                    length(R[(sch, nm)]))
        end
        println(io)
    end
    for sch in schemes, (nm, _) in arms
        print(io, ch5_seed_lines("$nm, $sch", R[(sch, nm)]))
    end
    tab = String(take!(io)); print(tab)
    save_table(arch, "c2_smoothing.txt", tab)

    for sch in schemes
        plt = plot(xlabel = "iteration k", ylabel = "N_k", yscale = :log10, legend = :bottomright,
                   title = "C2: size update functions (:$sch, data 0, oracle 0)")
        cols = Any[]; names = String[]
        for (nm, _) in arms
            e = R[(sch, nm)][1]
            plot!(plt, 1:length(e.score.Ng), e.score.Ng; label = nm)
            push!(cols, collect(1:length(e.score.Ng))); push!(cols, e.score.Ng)
            tag = replace(nm, r"[^A-Za-z0-9]" => "")
            push!(names, "k_" * tag); push!(names, "N_" * tag)
        end
        savefig_archived(arch, "c2_smoothing_$(sch).pdf", plt)
        ch5_dat(arch, "c2-smoothing-$(sch).dat",
                ["C2, figure 10: N_k under each size update function, scheme :$sch, BHHH,",
                 "data seed 0, oracle seed 0. Pairs of columns k_<arm>, N_<arm>; NaN pads a shorter run."],
                names, cols)
        for (nm, _) in arms, e in R[(sch, nm)]
            tag = replace(nm, r"[^A-Za-z0-9]" => "")
            ch5_save_run(arch, @sprintf("c2_%s_%s_d%02d_o%02d", sch, tag, e.data_seed,
                                        e.oracle_seed), e.run, e.score)
        end
    end
    finalize_archive(arch)
    return R
end
