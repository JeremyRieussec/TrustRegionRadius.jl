# =============================================================================
# C7. Figure 15 of the thesis: the empirical variance against the OP approximation.
#
# (a) Both estimates of Var(D_i) are formed on the same batch at every iteration of
#     a run and kept on its trace: the empirical variance of the paired differences
#     and s'B~s - (g~'s)^2. Their ratio is drawn against k and against ||s_k||; the
#     OP form is a first-order Taylor approximation, so it should degrade on large
#     steps. Both are formed with 1/(N - 1); the thesis writes the OP form with 1/N,
#     a factor N/(N - 1) that the figure leaves out.
# (b) An extension the thesis does not make: Update N-emp against Update N-OP as
#     rules, each under Naive(0.75, 2), I/CRV, BHHH.
# =============================================================================

function c7_variances(; reduced::Bool = false)
    ch5_check_constants()
    arch = ch5_archive("c7_variances"; reduced = reduced)
    seeds = reduced ? CH5_ONE_SEED : ch5_seeds(false)
    lab_op = "C7 Naive N-OP, nested, BHHH"
    save_config(arch; configs = [("N-emp", () -> (rule = ch5_naive(), model = BHHHModel(),
                                                  subsolver = SteihaugCG())),
                                 ("N-OP", () -> (rule = ch5_naive(variance = :outer_product),
                                                 model = BHHHModel(), subsolver = SteihaugCG()))],
                params = ch5_params(ch5_problem(0)), seed = collect(seeds.oracle),
                extra = ch5_extra(reduced = reduced, notes = Dict(
                    "scheme" => "nested (I/CRV)",
                    "normalisation" => "both variances with 1/(N-1); the thesis writes the OP form with 1/N")))
    Eemp = c3_entries(:nested, "BHHH", () -> BHHHModel(); reduced = reduced, seeds = seeds)
    Eop = ch5_sweep(lab_op, (prob, o) -> ch5_run(prob, ch5_naive(variance = :outer_product);
                                                 scheme = :nested, oracle_seed = o, label = lab_op);
                    reduced = reduced, seeds = seeds)
    foreach(e -> ch5_check_active(e.run), vcat(Eemp, Eop))

    # `local`: without it the closure would rebind the `ss` of the reference run below.
    ratio(e) = (local ss = e.run.stats.solver_specific;
                ss[:paired_op_variance_trajectory] ./ ss[:paired_variance_trajectory])
    io = IOBuffer()
    println(io, "C7, figure 15: OP approximation over empirical variance of the paired decrease\n")
    ref = Eemp[1]; ss = ref.run.stats.solver_specific
    r = ratio(ref); s = ss[:step_trajectory]
    ok = isfinite.(r)
    @printf(io, "reference run: ratio med [q10, q90] = %s over %d iterations\n",
            ch5_quant(r[ok]), count(ok))
    # Dependence on the step: the slope of log ratio against log ||s|| by least squares.
    x = log.(s[ok]); y = log.(r[ok])
    slope = length(x) > 1 ? cov(x, y) / var(x) : NaN
    @printf(io, "reference run: slope of log(ratio) on log(||s_k||) = %.4f\n", slope)
    allr = reduce(vcat, [filter(isfinite, ratio(e)) for e in Eemp])
    @printf(io, "all seeds (Update N-emp runs): ratio med [q10, q90] = %s over %d iterations\n\n",
            ch5_quant(allr), length(allr))
    println(io, "(b) the two rules, Naive(0.75, 2), I/CRV, BHHH")
    print(io, CH5_ARM_HEADER, ch5_arm_row("Update N-emp", Eemp), ch5_arm_row("Update N-OP", Eop))
    fewer_tm = count(i -> Eop[i].score.terms < Eemp[i].score.terms, eachindex(Eemp))
    @printf(io, "N-OP spends fewer terms than N-emp on %d of %d seeds\n", fewer_tm, length(Eemp))
    tab = String(take!(io)); print(tab)
    save_table(arch, "c7_variances.txt", tab)

    K = ref.run.stats.iter
    v_emp = ss[:paired_variance_trajectory]; v_op = ss[:paired_op_variance_trajectory]
    p1 = plot(1:K, v_emp; yscale = :log10, label = "empirical", ylabel = "Var(D_i)",
              title = "C7: the two variance estimates (I/CRV, BHHH, data 0, oracle 0)")
    plot!(p1, 1:K, v_op; label = "OP: s'Bs - (g's)^2", ls = :dash)
    p2 = scatter(s[ok], r[ok]; xscale = :log10, xlabel = "||s_k||", ylabel = "OP / empirical",
                 label = "", ms = 3)
    hline!(p2, [1.0]; ls = :dot, label = "")
    savefig_archived(arch, "c7_variances.pdf", plot(p1, p2; layout = (2, 1), size = (700, 700)))
    ch5_dat(arch, "c7-variances.dat",
            ["C7, figure 15: at iteration k = 1..K, the empirical variance of the paired decrease and",
             "its OP approximation on the same batch (both 1/(N-1)), the step norm and the size.",
             "Naive(0.75, 2), Update N-emp, I/CRV, BHHH, data seed 0, oracle seed 0."],
            ["k", "var_emp", "var_op", "ratio", "step", "N"],
            [collect(1:K), v_emp, v_op, r, s, ref.score.Ng])
    for e in Eop
        ch5_save_run(arch, @sprintf("c7_op_d%02d_o%02d", e.data_seed, e.oracle_seed), e.run, e.score)
    end
    for e in Eemp
        ch5_save_run(arch, @sprintf("c7_emp_d%02d_o%02d", e.data_seed, e.oracle_seed), e.run, e.score)
    end
    finalize_archive(arch)
    return (emp = Eemp, op = Eop)
end
