# =============================================================================
# benchmark/experiments/synthetic_sweep/synthetic_sweep.jl
#
# How the sample size, BHHH and the variance of the decrease behave on synthetic
# problems other than the logit of chapter 5: more alternatives, more parameters,
# other population sizes, other distances from the start to the solution, and other
# likelihoods (binary logit, probit, Gaussian linear regression).
#
# One factor is moved at a time from a base, the logit of the chapter 5 campaign
# (J = 5, n = 10, M = 100 000, ||beta*|| = 2.42). When n changes, beta* keeps the
# norm of the base, so that the distance from x0 = 0 to the solution is not moved
# with it; the norm has its own instances.
#
# Every instance runs the settings of thesis section 5.3.2 (see CH5 in
# ch5_logit/common.jl): Naive(0.75, 2) over Update N-emp, I/CRV, from x0 = 0, under
# BHHH and under the Hessian of the batch. Per run it records what C5, C7 and C8
# record on the chapter 5 logit: the iterations at which the radius constraint is
# active, the sample size, the error of the information identity over the
# population and over the batch, and the two estimates of the variance of the
# paired decrease.
#
#   julia +1.11.0 --project=benchmark -e 'include("benchmark/experiments/synthetic_sweep/load.jl"); synthetic_sweep(reduced = true)'
#   julia +1.11.0 --project=benchmark -e 'include("benchmark/experiments/synthetic_sweep/load.jl"); synthetic_sweep()'
# =============================================================================

"The iteration cap of the sweep, and its oracle seeds. Neither is in the thesis."
const SW = (kmax = 1000, seeds = 0:9, seeds_reduced = 0:0)

# The beta* of the chapter 5 logit, drawn as `MultinomialLogit(seed = 0)` draws it.
const _SW_BASE_BETA = randn(MersenneTwister(0), 10)

"""
    sw_beta(n; scale = 1) -> beta*

The generating parameters of an instance with `n` parameters: the beta* of the
chapter 5 logit when `n = 10`, and otherwise a direction drawn with seed 0 and given
the same norm, 2.42. `scale` multiplies the norm.
"""
function sw_beta(n::Int; scale::Real = 1.0)
    n == 10 && return scale .* _SW_BASE_BETA
    u = randn(MersenneTwister(0), n)
    return (scale * norm(_SW_BASE_BETA) / norm(u)) .* u
end

sw_logit(; J = 5, n = 10, M = 100_000, scale = 1.0, noise = 0.0) =
    MultinomialLogit(K = n, M = M, J = J, seed = 0, β_star = sw_beta(n; scale = scale),
                     noise = noise)

"""
    SW_INSTANCES

`(name, model, what, call)`. `what` says which factor the instance moves from its
base, and `call` is the Julia expression that builds the problem: it is evaluated as
written and copied into the archive, so the file that documents an instance cannot
differ from what was run. The first one is the population of the chapter 5 campaign itself, built by the
same call, and the sweep checks that it gives the reference run of that campaign.
"""
const SW_INSTANCES = [
    ("logit-base",     "logit", "base: J = 5, n = 10, M = 1e5, ||beta*|| = 2.42",
        "MultinomialLogit(K = 10, M = 100_000, J = 5, seed = 0, signal = 1.0)"),
    ("logit-J2",       "logit", "alternatives J = 2",        "sw_logit(J = 2)"),
    ("logit-J10",      "logit", "alternatives J = 10",       "sw_logit(J = 10)"),
    ("logit-J20",      "logit", "alternatives J = 20",       "sw_logit(J = 20)"),
    ("logit-n20",      "logit", "parameters n = 20",         "sw_logit(n = 20)"),
    ("logit-n50",      "logit", "parameters n = 50",         "sw_logit(n = 50)"),
    ("logit-M1e4",     "logit", "population M = 1e4",        "sw_logit(M = 10_000)"),
    ("logit-M1e6",     "logit", "population M = 1e6",        "sw_logit(M = 1_000_000)"),
    ("logit-norm0.3x", "logit", "||beta*|| times 0.3",       "sw_logit(scale = 0.3)"),
    ("logit-norm3x",   "logit", "||beta*|| times 3",         "sw_logit(scale = 3.0)"),
    ("logit-noise1",   "logit", "misspecified: noise = 1 on beta* per individual",
        "sw_logit(noise = 1.0)"),
    ("binary-base",    "binary logit", "base: n = 10, M = 1e5",
        "LogisticRegression(K = 10, M = 100_000, seed = 0, β_star = sw_beta(10))"),
    ("binary-n50",     "binary logit", "parameters n = 50",
        "LogisticRegression(K = 50, M = 100_000, seed = 0, β_star = sw_beta(50))"),
    ("binary-M1e6",    "binary logit", "population M = 1e6",
        "LogisticRegression(K = 10, M = 1_000_000, seed = 0, β_star = sw_beta(10))"),
    ("probit-base",    "probit", "base: n = 10, M = 1e5",
        "Probit(K = 10, M = 100_000, seed = 0, β_star = sw_beta(10))"),
    ("probit-n50",     "probit", "parameters n = 50",
        "Probit(K = 50, M = 100_000, seed = 0, β_star = sw_beta(50))"),
    ("probit-M1e6",    "probit", "population M = 1e6",
        "Probit(K = 10, M = 1_000_000, seed = 0, β_star = sw_beta(10))"),
    ("gauss-base",     "Gaussian linear", "base: n = 10, M = 1e5, sigma = 1",
        "LinearRegression(K = 10, M = 100_000, seed = 0, β_star = sw_beta(10), σ = 1.0)"),
    ("gauss-n50",      "Gaussian linear", "parameters n = 50",
        "LinearRegression(K = 50, M = 100_000, seed = 0, β_star = sw_beta(50), σ = 1.0)"),
    ("gauss-M1e6",     "Gaussian linear", "population M = 1e6",
        "LinearRegression(K = 10, M = 1_000_000, seed = 0, β_star = sw_beta(10), σ = 1.0)"),
]

sw_make(inst) = Core.eval(@__MODULE__, Meta.parse(inst[4]))

const SW_ARMS = (("BHHH", () -> BHHHModel()), ("subsampled H", () -> ExactHessian()))

# -----------------------------------------------------------------------------
# Files
# -----------------------------------------------------------------------------

function sw_archive(; reduced::Bool)
    arch = ExperimentArchive(tag = "sweep_synthetic" * (reduced ? "_reduced" : ""))
    prov = provenance()
    isempty(prov["git_commit"]) &&
        error("sw_archive: git gave no commit, and a data file without one cannot be traced")
    _CH5_PROVENANCE_AT_START[arch.dir] = prov
    return arch
end

"As `ch5_dat`, the instance line being that of the sweep."
function sw_dat(arch, filename, instance::AbstractString, header::Vector{String},
                names::Vector{String}, columns::Vector)
    prov = _CH5_PROVENANCE_AT_START[arch.dir]
    n = maximum(length, columns)
    path = joinpath(arch.data, filename)
    open(path, "w") do io
        println(io, "# ", filename, ", archive ", basename(arch.dir))
        println(io, "# TrustRegionRadius.jl commit ", prov["git_commit"],
                ", git_dirty = ", prov["git_dirty"], ", Julia ", prov["julia_version"])
        println(io, "# instance: ", instance)
        foreach(h -> println(io, "# ", h), header)
        println(io, join(names, " "))
        for i in 1:n
            println(io, join(map(c -> i <= length(c) ? _dat_value(c[i]) : "NaN", columns), " "))
        end
    end
    return path
end

sw_med(v) = (w = collect(Float64, filter(isfinite, v)); isempty(w) ? NaN : median(w))

# -----------------------------------------------------------------------------
# One instance
# -----------------------------------------------------------------------------

"""
    sw_minimiser(prob) -> x̂

The minimiser over the population, by the Newton iteration of `ch5_minimiser`, which
stops at ‖∇f‖ < 1e-13. With a million individuals the rounding of the sums leaves
‖∇f‖ near 1e-12 and the line search can no longer tell two values of f apart, so
`ch5_minimiser` never stops (measured on `logit-M1e6`, 5 December 2026). Here the
iteration also stops when the line search cuts a step while ‖∇f‖ < 1e-10: that is
the rounding floor, five orders below anything the sweep compares a run to. The
result is given to `ch5_run` through the cache of `ch5_minimiser`, and ‖∇f(x̂)‖ is
recorded with the instance.
"""
function sw_minimiser(prob)
    x = zeros(prob.n)
    for it in 1:100
        g = true_gradient(prob, x)
        norm(g) < 1e-13 && break
        d = -(Matrix(batch_hess(prob, x, 1:prob.M)) \ g)
        t, f0 = 1.0, ch5_f(prob, x)
        while ch5_f(prob, x .+ t .* d) > f0 + 1e-4 * t * dot(g, d)
            t /= 2
            t < 1e-12 && break
        end
        t < 1.0 && norm(g) < 1e-10 && break
        t < 1e-12 && error("sw_minimiser: line search failed at Newton iteration $it")
        x .+= t .* d
        it == 100 && error("sw_minimiser: Newton did not converge in 100 iterations")
    end
    _CH5_MINIMISERS[objectid(prob)] = x
    return x
end

"One line that says what the instance is, for the header of its data file."
function sw_describe(inst, prob)
    J = hasproperty(prob, :J) ? "J = $(prob.J), " : ""
    return @sprintf("%s (%s; %s), %sn = %d, M = %d, ||beta*|| = %.4f, at most %d iterations",
                    inst[1], inst[2], inst[3], J, prob.n, prob.M, norm(β_true(prob)), SW.kmax)
end

"""
    sw_instance(arch, inst, seeds) -> NamedTuple

Run one instance on every oracle seed under both models, write its trace and its
figure for the first seed, and return what the summary tables read. No run is left
out: one that does not converge counts in every statistic.
"""
function sw_instance(arch, inst, seeds)
    name, model, what, call = inst
    prob = sw_make(inst)
    xhat = sw_minimiser(prob); bstar = β_true(prob)
    x0 = zeros(prob.n)
    desc = sw_describe(inst, prob)
    id0 = information_identity_error(prob, x0).B_err
    idh = information_identity_error(prob, xhat).B_err

    R = Dict{String, Vector{Any}}()
    for (mn, mk) in SW_ARMS
        R[mn] = Any[]
        for o in seeds
            lab = "$name, $mn"
            r = ch5_run(prob, ch5_naive(); scheme = :nested, model = mk(), oracle_seed = o,
                        kmax = SW.kmax, label = lab, keep_batches = mn == "BHHH")
            ch5_check_active(r); ch5_check_naive_bound(r; M = prob.M)
            sc = ch5_score(prob, r)
            K = r.stats.iter; ss = r.stats.solver_specific
            act = ss[:active_trajectory]
            e = (oracle_seed = o, run = r, score = sc, k_act = something(findlast(act), 0),
                 n_act = count(act), k_pop = sc.first_N_pop)
            if mn == "BHHH"
                # The identity error at every iterate, over the population and over the
                # batch the model at that iterate is built on; then the batches are dropped.
                bpop = [information_identity_error(prob, x).B_err for x in r.X]
                bbat = [k < K ? information_identity_error(prob, r.X[k + 1];
                                                           batch = r.batches[k + 1]).B_err : NaN
                        for k in 0:K]
                empty!(r.batches)
                ev = c8_events(prob, e, bpop)
                ratio = ss[:paired_op_variance_trajectory] ./ ss[:paired_variance_trajectory]
                e = merge(e, (bpop = bpop, bbat = bbat, ev = ev, ratio = ratio))
            end
            push!(R[mn], e)
            ch5_save_run(arch, @sprintf("%s_%s_o%02d", name, mn == "BHHH" ? "bhhh" : "subH", o),
                         r, sc)
        end
    end

    # The trace and the figure of the first seed, BHHH.
    e = R["BHHH"][1]; ss = e.run.stats.solver_specific; K = e.score.iters
    Δ = ss[:delta_trajectory][1:K + 1]; stp = ss[:step_trajectory]; act = ss[:active_trajectory]
    v_emp = ss[:paired_variance_trajectory]; v_op = ss[:paired_op_variance_trajectory]
    pts = collect(0:K)
    sw_dat(arch, "sweep-$name.dat", desc,
           ["Naive(0.75, 2), Update N-emp, I/CRV, BHHH, oracle seed $(e.oracle_seed).",
            "Row k = point x_k (k = 0..K) and iteration k + 1, which starts there: N, step, active,",
            "var_emp and var_op are those of iteration k + 1 (-1 or NaN on the last row). dist_hat to the",
            "minimiser over the population. B_err_pop: error of the information identity over the",
            "population at x_k; B_err_batch: over the batch of iteration k + 1. var_emp, var_op: the",
            "empirical variance of the paired decrease and s'Bs - (g's)^2, both with 1/(N - 1).",
            @sprintf("events (iterations 1..K): k_act %d, k_grow %d, k_dist %d (point), k_id %d (point), k_pop %d",
                     e.ev.k_act, e.ev.k_grow, e.ev.k_dist, e.ev.k_id, e.ev.k_pop)],
           ["k", "dist_hat", "B_err_pop", "B_err_batch", "g_true", "Delta", "N_next", "step_next",
            "active_next", "var_emp_next", "var_op_next"],
           [pts, e.score.dist_hat, e.bpop, e.bbat, e.score.g, Δ, vcat(e.score.Ng, -1),
            vcat(stp, NaN), vcat(Int.(act), -1), vcat(v_emp, NaN), vcat(v_op, NaN)])
    p1 = plot(pts, max.(e.score.dist_hat, 1e-16); yscale = :log10, label = "||x_k - x^||", legend = :bottomleft,
              title = "$name: $what (BHHH, I/CRV, oracle $(e.oracle_seed))", titlefontsize = 9)
    plot!(p1, pts, e.bpop; label = "identity error, population")
    plot!(p1, pts, e.bbat; label = "identity error, batch", ls = :dash)
    p2 = plot(1:K, e.score.Ng; yscale = :log10, label = "N_k", legend = :topleft)
    p3 = plot(1:K, Δ[1:K]; yscale = :log10, label = "Delta_k")
    plot!(p3, 1:K, stp; label = "||s_k||", ls = :dash)
    scatter!(p3, findall(act), stp[act]; label = "active", ms = 3)
    ok = isfinite.(e.ratio) .& (e.ratio .> 0)
    p4 = scatter(findall(ok), e.ratio[ok]; yscale = :log10, label = "variance: OP / empirical",
                 ms = 3, xlabel = "iteration k")
    hline!(p4, [1.0]; ls = :dot, label = "")
    for p in (p1, p2, p3, p4)
        vline!(p, [e.ev.k_act]; ls = :dot, color = :gray, label = "")
    end
    savefig_archived(arch, "sweep_$name.pdf",
                     plot(p1, p2, p3, p4; layout = (4, 1), size = (700, 1100)))

    # What the summary reads, as plain arrays, in one file per instance: the instances can
    # then run in several processes, and one that is already there is not run again.
    B = R["BHHH"]; H = R["subsampled H"]
    cfg = Dict{String, Any}(
        "model" => model, "what" => what, "call" => call, "n" => prob.n, "M" => prob.M,
        "beta_star" => collect(bstar), "norm_beta_star" => norm(bstar),
        "x0" => "zeros(n)", "oracle_seeds" => collect(seeds),
        "data_hash" => string(hash((prob.X, prob.y)); base = 16),
        "minimiser" => collect(xhat),
        "minimiser_grad_norm" => norm(true_gradient(prob, xhat)),
        "git_commit" => _CH5_PROVENANCE_AT_START[arch.dir]["git_commit"])
    hasproperty(prob, :J) && (cfg["J"] = prob.J)
    arm(E) = Dict{String, Any}(
        "seed" => [x.oracle_seed for x in E], "iters" => [x.score.iters for x in E],
        "terms" => [x.score.terms for x in E], "g_final" => [x.score.g_final for x in E],
        "status" => [string(x.score.status) for x in E],
        "k_act" => [x.k_act for x in E], "n_act" => [x.n_act for x in E],
        "k_pop" => [x.k_pop for x in E], "secs" => [x.run.secs for x in E])
    dB = arm(B)
    dB["N_free"] = [x.ev.N_free for x in B]; dB["k_id"] = [x.ev.k_id for x in B]
    dB["k_grow"] = [x.ev.k_grow for x in B]; dB["k_dist"] = [x.ev.k_dist for x in B]
    dB["ratio"] = reduce(vcat, [filter(x -> isfinite(x) && x > 0, x.ratio) for x in B])
    s = Dict{String, Any}(
        "name" => name, "model" => model, "what" => what, "desc" => desc, "cfg" => cfg,
        "J" => hasproperty(prob, :J) ? prob.J : 0, "n" => prob.n, "M" => prob.M,
        "norm_star" => norm(bstar), "gap" => norm(xhat .- bstar),
        "f0" => ch5_f(prob, x0), "fhat" => ch5_f(prob, xhat), "id0" => id0, "idh" => idh,
        "B" => dB, "H" => arm(H))
    if name == "logit-base" && 0 in seeds
        i = findfirst(==(0), dB["seed"])
        (dB["status"][i] == "first_order" && dB["iters"][i] == 26 && dB["terms"][i] == 962_672) ||
            error("check failed: logit-base, oracle seed 0, gave $(dB["status"][i]), " *
                  "$(dB["iters"][i]) iterations and $(dB["terms"][i]) terms, not the " *
                  "reference run of the chapter 5 campaign")
    end
    save_data(arch, sw_summary_file(name); summary = s)
    return s
end

sw_summary_file(name) = "summary_" * name * ".jld2"

# -----------------------------------------------------------------------------
# The sweep
# -----------------------------------------------------------------------------

"""
    synthetic_sweep(; reduced = false, only = nothing, resume = nothing, report = true)

Run every instance of [`SW_INSTANCES`](@ref), or those named in `only`, into one
archive tagged `sweep_synthetic`: a trace and a figure per instance, every run as
JLD2, and a summary file per instance; then [`sweep_report`](@ref) writes the
tables and the summary figures. The reduced version keeps one oracle seed.

`resume` takes the directory of an archive of the sweep: the instances it already
holds are not run again. Several processes can so share one archive, each with its
own `only` and `report = false`, from a clean tree; each instance records the commit
it ran at, and the report is then made once. `only = String[]` creates the archive and runs nothing.
"""
function synthetic_sweep(; reduced::Bool = false, only = nothing, resume = nothing,
                         report::Bool = true)
    insts = [i for i in SW_INSTANCES if only === nothing || i[1] in only]
    if resume === nothing
        arch = sw_archive(reduced = reduced)
        seeds = reduced ? SW.seeds_reduced : SW.seeds
        extra = ch5_extra(reduced = reduced)
        foreach(k -> delete!(extra["ch5"], k), ("M", "J", "P", "signal"))
        extra["ch5"]["kmax"] = SW.kmax
        delete!(extra["provenance_of_settings"], "not_in_thesis_from_task14b")
        extra["provenance_of_settings"]["not_in_thesis"] =
            "max_iterations = $(SW.kmax); tol = 1e-6 on the sampled gradient, from task 14b"
        extra["instance"] = Dict{String, Any}("name" => "synthetic sweep",
            "max_iterations" => SW.kmax, "problem" => "see tables/sweep_instances.toml")
        extra["instances"] = Dict{String, Any}(i[1] => "$(i[2]); $(i[3]); $(i[4])"
                                               for i in SW_INSTANCES)
        base = sw_make(SW_INSTANCES[1])
        save_config(arch; configs = [(mn, () -> (rule = ch5_naive(), model = mk(),
                                                 subsolver = SteihaugCG())) for (mn, mk) in SW_ARMS],
                    params = ch5_params(base; kmax = SW.kmax), seed = collect(seeds), extra = extra)
        base = nothing
    else
        arch = reopen_archive(String(resume))
        occursin("sweep_synthetic", arch.tag) || error("synthetic_sweep: not an archive of the sweep")
        reduced = endswith(arch.tag, "_reduced")
        seeds = reduced ? SW.seeds_reduced : SW.seeds
        # An instance records the commit it ran at, which may be later than the archive's.
        prov = provenance(); cfg = arch.meta["config"]["provenance"]
        (cfg["git_dirty"] || !prov["git_dirty"]) ||
            error("synthetic_sweep: the archive was started from a clean tree, and this one is not")
        _CH5_PROVENANCE_AT_START[arch.dir] = prov
    end
    println("archive: ", arch.dir); flush(stdout)

    for inst in insts
        if isfile(joinpath(arch.data, sw_summary_file(inst[1])))
            @printf("%-16s already there\n", inst[1]); continue
        end
        fail = joinpath(arch.data, "failed_" * inst[1] * ".txt")
        ok = true
        t = @elapsed try
            sw_instance(arch, inst, seeds)
            rm(fail; force = true)
        catch err
            err isa InterruptException && rethrow()
            msg = sprint(showerror, err)
            startswith(msg, "check failed") && rethrow()
            write(fail, first(msg, 2000)); ok = false
        end
        @printf("%-16s %s in %.1f s\n", inst[1], ok ? "done" : "FAILED", t)
        flush(stdout)
        empty!(_CH5_MINIMISERS); GC.gc()
    end
    return report ? sweep_report(arch) : arch
end

"""
    sweep_report(arch) -> summaries

The tables, the file that documents the instances, the numbers behind the summary
figures and the figures, from the summary files the archive holds. An instance with
no summary file is named as missing, with its error if it raised one.
"""
sweep_report(dir::AbstractString) = sweep_report(reopen_archive(dir))
function sweep_report(arch)
    haskey(_CH5_PROVENANCE_AT_START, arch.dir) || (_CH5_PROVENANCE_AT_START[arch.dir] = provenance())
    S = Dict{String, Any}[]; missing_ = Tuple{String, String}[]
    for inst in SW_INSTANCES
        f = joinpath(arch.data, sw_summary_file(inst[1]))
        if isfile(f)
            push!(S, JLD2.load(f, "summary"))
        else
            g = joinpath(arch.data, "failed_" * inst[1] * ".txt")
            push!(missing_, (inst[1], isfile(g) ? "raised: " * first(read(g, String), 300) : "not run"))
        end
    end
    isempty(S) && error("sweep_report: no instance in $(arch.dir)")
    runs(s) = length(s["B"]["seed"])
    conv(d) = count(<=(CH5_G_TRUE), d["g_final"])
    sd = S[1]["B"]["seed"]

    io = IOBuffer()
    println(io, "Synthetic sweep: Naive(0.75, 2), Update N-emp, I/CRV, x0 = 0, the settings of thesis")
    println(io, "section 5.3.2, at most $(SW.kmax) iterations, oracle seeds $(first(sd)) to $(last(sd)).")
    println(io, "Statistics over the seeds are median [q10, q90]. No run is left out.\n")
    println(io, "1. The instances. B_err = ||B - H|| / ||H|| over the population, the error of the")
    println(io, "   information identity, at x0 = 0 and at the minimiser x^.\n")
    @printf(io, "%-16s %-16s %3s %3s %8s %9s %10s %9s %9s %9s %9s\n", "instance", "model", "J",
            "n", "M", "||beta*||", "||x^-b*||", "f(0)", "f(x^)", "B_err(0)", "B_err(x^)")
    for s in S
        @printf(io, "%-16s %-16s %3s %3d %8d %9.4f %10.3e %9.5f %9.5f %9.4f %9.4f\n", s["name"],
                s["model"], s["J"] == 0 ? "-" : string(s["J"]), s["n"], s["M"], s["norm_star"],
                s["gap"], s["f0"], s["fhat"], s["id0"], s["idh"])
    end
    println(io, "\n2. BHHH. conv = runs whose last point has exact ||grad f|| <= 1e-6. epochs = terms / M.")
    println(io, "   k_act = last iteration with the radius constraint active; k_pop = first iteration with")
    println(io, "   N = M (0 = never). pop<=act: runs in which N reaches M no later than the radius is")
    println(io, "   freed; act<pop: runs in which the radius is freed first. N_free = N at iteration")
    println(io, "   k_act + 1. ratio = OP estimate over empirical variance of the paired decrease, all")
    println(io, "   iterations of all seeds pooled.\n")
    @printf(io, "%-16s %5s %-19s %-22s %-19s %-19s %8s %8s %-24s %-22s\n", "instance", "conv",
            "iterations", "epochs", "k_act", "k_pop", "pop<=act", "act<pop", "N_free", "ratio")
    popfirst_(d) = count(i -> d["k_pop"][i] > 0 && d["k_pop"][i] <= d["k_act"][i], eachindex(d["k_pop"]))
    freefirst(d) = count(i -> d["k_pop"][i] > 0 && d["k_act"][i] < d["k_pop"][i], eachindex(d["k_pop"]))
    for s in S
        d = s["B"]
        @printf(io, "%-16s %2d/%-2d %-19s %-22s %-19s %-19s %8d %8d %-24s %-22s\n", s["name"],
                conv(d), runs(s), ch5_quant(d["iters"]), ch5_quant(d["terms"] ./ s["M"]),
                ch5_quant(d["k_act"]), ch5_quant(d["k_pop"]), popfirst_(d), freefirst(d),
                ch5_quant(filter(>(0), d["N_free"])), ch5_quant(d["ratio"]))
    end
    println(io, "\n3. The Hessian of the batch (subsampled H), same columns.\n")
    @printf(io, "%-16s %5s %-19s %-22s %-19s %-19s\n", "instance", "conv", "iterations",
            "epochs", "k_act", "k_pop")
    for s in S
        d = s["H"]
        @printf(io, "%-16s %2d/%-2d %-19s %-22s %-19s %-19s\n", s["name"], conv(d), runs(s),
                ch5_quant(d["iters"]), ch5_quant(d["terms"] ./ s["M"]), ch5_quant(d["k_act"]),
                ch5_quant(d["k_pop"]))
    end
    if !isempty(missing_)
        println(io, "\nInstances with no row above:")
        foreach(f -> println(io, "  ", f[1], ": ", f[2]), missing_)
    end
    tab = String(take!(io)); print(tab)
    save_table(arch, "sweep_summary.txt", tab)

    # What it takes to build each instance again, and a hash of its data to check it by.
    open(joinpath(arch.tables, "sweep_instances.toml"), "w") do f
        println(f, "# The instances of the synthetic sweep. `call` is the expression that was evaluated,")
        println(f, "# with sw_beta and sw_logit as defined in synthetic_sweep.jl. data_hash is Base.hash of")
        println(f, "# (X, y) under the Julia version of experiment_config.toml. The solver settings, the")
        println(f, "# commit and the manifest hashes are in experiment_config.toml.")
        println(f, "# An instance with no git_commit of its own ran at the commit of experiment_config.toml.")
        TOML.print(f, Dict{String, Any}(s["name"] => s["cfg"] for s in S); sorted = true)
    end

    # The numbers behind the tables and the summary figures, one row per instance.
    med(key, arm) = [sw_med(s[arm][key]) for s in S]
    itB = med("iters", "B"); itH = med("iters", "H"); actB = med("k_act", "B")
    popB = [sw_med([k == 0 ? NaN : k for k in s["B"]["k_pop"]]) for s in S]
    ratio = [sw_med(s["B"]["ratio"]) for s in S]
    names_ = [s["name"] for s in S]
    sw_dat(arch, "sweep-summary.dat", "the synthetic sweep, one row per instance",
           ["Row i = instance i of: " * join(["$i $nm" for (i, nm) in enumerate(names_)], ", ") * ".",
            "Medians over the oracle seeds. it = iterations, ep = terms / M, k_act = last active",
            "iteration, k_pop = first iteration with N = M (NaN if never on every seed), ratio = OP over",
            "empirical variance. _B under BHHH, _H under the Hessian of the batch. conv = runs converged",
            "on the exact gradient, of `runs`."],
           ["i", "J", "n", "M", "norm_star", "gap", "B_err_0", "B_err_hat", "runs", "conv_B", "it_B",
            "ep_B", "k_act_B", "k_pop_B", "pop_first", "free_first", "ratio", "conv_H", "it_H",
            "ep_H", "k_act_H"],
           [collect(1:length(S)), [s["J"] for s in S], [s["n"] for s in S], [s["M"] for s in S],
            [s["norm_star"] for s in S], [s["gap"] for s in S], [s["id0"] for s in S],
            [s["idh"] for s in S], runs.(S), [conv(s["B"]) for s in S], itB,
            [sw_med(s["B"]["terms"] ./ s["M"]) for s in S], actB, popB,
            [popfirst_(s["B"]) for s in S], [freefirst(s["B"]) for s in S], ratio,
            [conv(s["H"]) for s in S], itH, [sw_med(s["H"]["terms"] ./ s["M"]) for s in S],
            med("k_act", "H")])
    col(key) = reduce(vcat, [vcat(s["B"][key], s["H"][key]) for s in S])
    sw_dat(arch, "sweep-runs.dat", "the synthetic sweep, one row per run",
           ["instance i as in sweep-summary.dat; model 1 = BHHH, 2 = Hessian of the batch.",
            "K iterations, terms, exact ||grad f|| at the last point, k_act, k_pop (0 = never)."],
           ["i", "model", "oracle_seed", "K", "terms", "g_final", "k_act", "k_pop"],
           [reduce(vcat, [fill(i, 2 * runs(s)) for (i, s) in enumerate(S)]),
            reduce(vcat, [vcat(fill(1, runs(s)), fill(2, runs(s))) for s in S]),
            col("seed"), col("iters"), col("terms"), col("g_final"), col("k_act"), col("k_pop")])

    n = length(S); xs = 1:n
    kw = (xticks = (xs, names_), xrotation = 60, bottom_margin = 12Plots.mm, size = (900, 500))
    pa = scatter(xs, itB; yscale = :log10, label = "BHHH", ylabel = "iterations (median)",
                 title = "Synthetic sweep: iterations", kw...)
    scatter!(pa, xs, itH; label = "Hessian of the batch", marker = :square)
    savefig_archived(arch, "sweep_iterations.pdf", pa)
    pb = scatter(xs, actB ./ itB; label = "k_act / K: radius freed", ylabel = "share of the run",
                 title = "Synthetic sweep, BHHH: when the radius is freed and when N = M",
                 ylims = (0, 1.05), kw...)
    scatter!(pb, xs, popB ./ itB; label = "k_pop / K: N reaches M", marker = :square)
    savefig_archived(arch, "sweep_order.pdf", pb)
    # Drawn on a log scale with a floor of 1e-4: the identity is exact at x0 = 0 for the two
    # binary models, where every probability is 1/2.
    fl(v) = max.(v, 1e-4)
    pc = scatter(xs, fl([s["id0"] for s in S]); yscale = :log10, label = "identity error at x0",
                 ylabel = "relative error (floor 1e-4)",
                 title = "Synthetic sweep: BHHH and the variance", kw...)
    scatter!(pc, xs, fl([s["idh"] for s in S]); label = "identity error at x^", marker = :square)
    scatter!(pc, xs, fl(abs.(ratio .- 1)); label = "|variance ratio - 1| (median)", marker = :diamond)
    savefig_archived(arch, "sweep_identity_variance.pdf", pc)
    finalize_archive(arch)
    return S
end
