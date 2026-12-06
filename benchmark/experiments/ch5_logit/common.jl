# =============================================================================
# benchmark/experiments/ch5_logit/common.jl
#
# What every experiment of the chapter 5 campaign shares: the settings of the
# thesis, section 5.3.2, the problem and its minimiser, one function that runs a
# configuration and collects its iterates, one that scores a run after the fact on
# the exact objective, the checks every script makes before it writes anything, and
# the writer of the plain-text data files the defence visuals read.
#
# Loaded by load.jl. No experiment redefines anything here.
# =============================================================================

# -----------------------------------------------------------------------------
# The settings
# -----------------------------------------------------------------------------

"""
    CH5

The constants of the thesis, chapter 5, section 5.3.2 ("Logit experiment"), as
printed there, and the two settings that come from the package's reproduction of
August (task 14b) because the thesis states none.
"""
const CH5 = (
    # The problem: 100 000 individuals, 5 alternatives, p = 10.
    M = 100_000, J = 5, P = 10, signal = 1.0,
    # Section 5.3.2 as printed.
    N0 = 100, N_min = 10, N_incr = 10, z_printed = 1.6449, p_level = 0.95,
    η1 = 0.01, η2 = 0.8, γ1 = 0.5, γ2 = 0.9, γ3 = 1.5, Δ0_factor = 0.1,
    # Naive(0.75, 2.0), the smoothing the thesis retains.
    a = 0.75, b = 2.0,
    # Not in the thesis: task 14b's cap and tolerance on the sampled gradient.
    kmax = 300, tol = 1e-6,
)

"Which of the settings above come from the thesis and which do not, for every config."
const CH5_PROVENANCE = Dict{String, Any}(
    "from_thesis_section_5_3_2" => "M, J, P, N0, N_min, N_incr, z_0.95 (p = 0.95), " *
        "eta1, eta2, gamma1-3, Delta0 = 0.1 ||g~_0|| on S_0, x0 = 0, Naive(0.75, 2.0)",
    "not_in_thesis_from_task14b" => "max_iterations = 300, tol = 1e-6 on the sampled gradient",
    "reading_acceptance" => "eta = eta1 = 0.01: the thesis accepts on eta1",
    "reading_radius" => "RDelta takes gamma1*Delta, gamma2*Delta, gamma3*Delta, the bounds " *
        "of the intervals of step 7",
    "reading_noise" => "noise = 0: no per-individual perturbation of beta*",
    "iteration_numbering" => "iterations 1..K as in the solver trace; point k is x_k, " *
        "k = 0..K",
)

"""
    ch5_seeds(reduced) -> (oracle, data)

Jeremy's decision of 4 December 2026: the population of the thesis (data seed 0)
with oracle seeds 0 to 30, and 10 further populations (data seeds 1 to 10, with β*
held at the value of data seed 0) under oracle seed 0. The reduced version keeps
oracle seeds 0 and 1 and no further population; the experiments with many arms
reduce further, to the reference seed alone, through `CH5_ONE_SEED`.

On the `:L10` instance there is one population and a BHHH run takes some twenty times
as many iterations: oracle seeds 0 to 9, and oracle seed 0 alone in the reduced version.
"""
function ch5_seeds(reduced::Bool)
    CH5_INSTANCE[] === :L10 &&
        return reduced ? (oracle = 0:0, data = Int[]) : (oracle = 0:9, data = Int[])
    return reduced ? (oracle = 0:1, data = Int[]) : (oracle = 0:30, data = collect(1:10))
end

"The reference seed alone, for the reduced version of an experiment with many arms."
const CH5_ONE_SEED = (oracle = 0:0, data = Int[])

# -----------------------------------------------------------------------------
# The instance
# -----------------------------------------------------------------------------

"""
    CH5_INSTANCE

Which logit the campaign runs on, set by [`ch5_instance!`](@ref).

- `:package`, the default: the package's `MultinomialLogit` with `signal = 1`, for
  which ‖β*‖ = 2.42. BHHH runs last about 28 iterations.
- `:L10`: the data of the thesis experiments, the first 100 000 rows of the file
  `L10.csv` written in 2021 by `dataGenerator.ipynb`. β* is the Fibonacci sequence
  modulo 100, (0, 1, 1, 2, 3, 5, 8, 13, 21, 34), of norm 43.24; the attributes are
  standard normal, the noise is Gumbel, and the chosen alternative is stored first.
  The file stays where it is: only its path and a hash of its content are recorded.
  BHHH runs last several hundred iterations, so the cap is 1000 rather than 300, and
  the seeds are oracle seeds 0 to 9 on this one population.
"""
const CH5_INSTANCE = Ref{Symbol}(:package)
const _CH5_L10 = Ref{Any}(nothing)

"The β* of the thesis data: the Fibonacci sequence modulo 100, as in its generator."
function ch5_fibonacci(n::Int)
    b = [0.0, 1.0]
    for k in 3:n
        push!(b, (b[k - 2] + b[k - 1]) % 100)
    end
    return b[1:n]
end

"""
    ch5_instance!(:package)
    ch5_instance!(:L10; path)

Choose the instance and forget every cached problem, minimiser and run.
"""
function ch5_instance!(which::Symbol;
                       path::Union{AbstractString, Nothing} = get(ENV, "CH5_L10_PATH", nothing))
    which in (:package, :L10) || error("ch5_instance!: unknown instance $which")
    if which === :L10
        path !== nothing && isfile(path) ||
            error("ch5_instance!: give the path of L10.csv, as `path` or in ENV[\"CH5_L10_PATH\"]")
        _CH5_L10[] = (path = abspath(path), hash = _content_hash(path))
    end
    CH5_INSTANCE[] = which
    empty!(_CH5_PROBLEMS); empty!(_CH5_MINIMISERS); empty!(_CH5_RUNS)
    _CH5_PACKAGE_PROBLEM[] = nothing
    return which
end

"The iteration cap of the instance. Neither value is in the thesis."
ch5_kmax() = CH5_INSTANCE[] === :L10 ? 1000 : CH5.kmax

"What a configuration and a data file record of the instance."
function ch5_instance_record()
    CH5_INSTANCE[] === :L10 || return Dict{String, Any}(
        "name" => "package", "max_iterations" => ch5_kmax(),
        "problem" => "MultinomialLogit(K = 10, M = 100_000, J = 5, seed = d, signal = 1), " *
                     "not the data of the thesis figures")
    return Dict{String, Any}(
        "name" => "L10", "max_iterations" => ch5_kmax(),
        "problem" => "the data of the thesis experiments: first 100 000 rows of L10.csv, " *
                     "beta* = Fibonacci mod 100, chosen alternative first",
        "file" => _CH5_L10[].path, "file_hash" => _CH5_L10[].hash)
end

"The instance in one line, for the header of a data file. The file by name and hash, not by path."
function ch5_instance_line()
    CH5_INSTANCE[] === :L10 || return "package MultinomialLogit, signal = 1 (||beta*|| = 2.42), " *
                                      "not the data of the thesis figures"
    return "thesis data, first $(CH5.M) rows of $(basename(_CH5_L10[].path)) (content hash " *
           "$(_CH5_L10[].hash)), beta* = Fibonacci mod 100 (norm 43.24), at most $(ch5_kmax()) iterations"
end

"Read the first `M` rows of `L10.csv`: `J` alternatives of `K` attributes, the chosen one first."
function ch5_read_L10(path::AbstractString; M::Int = CH5.M, J::Int = CH5.J, K::Int = CH5.P)
    X = Array{Float64, 3}(undef, M, J, K)
    open(path) do io
        readline(io)                                   # the header x1, ..., x50
        for i in 1:M
            v = parse.(Float64, split(readline(io), ','))
            length(v) == J * K || error("ch5_read_L10: row $i has $(length(v)) values")
            for j in 1:J, k in 1:K
                X[i, j, k] = v[(j - 1) * K + k]
            end
        end
    end
    return MultinomialLogit(X, ones(Int, M); β_star = ch5_fibonacci(K))
end

# -----------------------------------------------------------------------------
# The problem and its minimiser
# -----------------------------------------------------------------------------

const _CH5_PROBLEMS = Dict{Tuple{Int, Bool}, Any}()

# Kept alive once built: the minimisers are cached by object identity.
const _CH5_PACKAGE_PROBLEM = Ref{Any}(nothing)

"The package's logit of data seed 0, whatever the instance: the reference check runs on it."
function ch5_package_problem()
    CH5_INSTANCE[] === :package && return ch5_problem(0)
    _CH5_PACKAGE_PROBLEM[] === nothing &&
        (_CH5_PACKAGE_PROBLEM[] = MultinomialLogit(K = CH5.P, M = CH5.M, J = CH5.J, seed = 0,
                                                   signal = CH5.signal))
    return _CH5_PACKAGE_PROBLEM[]
end

"""
    ch5_problem(data_seed = 0) -> MultinomialLogit

The logit of the instance. On `:package`, data seed 0 is the population of task 14b,
and any other data seed draws a new population **from the same β***, that of data
seed 0, so that the robustness runs vary the population and nothing else: in
`MultinomialLogit` the seed also draws β* when none is given. On `:L10` there is one
population, the thesis data, under data seed 0.
"""
function ch5_problem(data_seed::Int = 0)
    get!(_CH5_PROBLEMS, (data_seed, false)) do
        if CH5_INSTANCE[] === :L10
            data_seed == 0 || error("ch5_problem: the L10 instance has one population")
            return ch5_read_L10(_CH5_L10[].path)
        end
        data_seed == 0 && return MultinomialLogit(K = CH5.P, M = CH5.M, J = CH5.J,
                                                  seed = 0, signal = CH5.signal)
        β0 = β_true(ch5_problem(0))
        MultinomialLogit(K = CH5.P, M = CH5.M, J = CH5.J, seed = data_seed,
                         β_star = β0, signal = CH5.signal)
    end
end

ch5_f(prob, x) = sum(loss_terms(prob, x, 1:prob.M)) / prob.M

const _CH5_MINIMISERS = Dict{UInt, Vector{Float64}}()

"""
    ch5_minimiser(prob) -> x̂

The minimiser of f over the whole population, by Newton's method on the exact
Hessian with an Armijo backtrack. The problem is convex. Asserts ‖∇f(x̂)‖ < 1e-12.
"""
function ch5_minimiser(prob)
    get!(_CH5_MINIMISERS, objectid(prob)) do
        x = zeros(prob.n)
        for it in 1:100
            g = true_gradient(prob, x)
            if norm(g) < 1e-13
                @assert norm(true_gradient(prob, x)) < 1e-12
                return x
            end
            d = -(Matrix(batch_hess(prob, x, 1:prob.M)) \ g)
            t, f0 = 1.0, ch5_f(prob, x)
            while ch5_f(prob, x .+ t .* d) > f0 + 1e-4 * t * dot(g, d)
                t /= 2
                t < 1e-12 && error("ch5_minimiser: line search failed at Newton iteration $it")
            end
            x .+= t .* d
        end
        error("ch5_minimiser: Newton did not converge in 100 iterations")
    end
end

# -----------------------------------------------------------------------------
# The rules
# -----------------------------------------------------------------------------

"Update N-emp (`:empirical`) or N-OP (`:outer_product`), bare."
ch5_certified(; variance::Symbol = :empirical) =
    CertifiedDecrease(p = CH5.p_level, N_min = CH5.N_min, N_start = CH5.N0,
                      variance = variance)

"The certified rule under Naive(a, b) with the rising floor of step 6."
ch5_naive(; a = CH5.a, b = CH5.b, variance::Symbol = :empirical) =
    SmoothedSize(ch5_certified(variance = variance); a = a, b = b,
                 N_floor = CH5.N_min, N_incr = CH5.N_incr, N_start = CH5.N0)

"CMS(m̄) or CMS-cum(m̄), with the floor of step 6 applied at block ends."
ch5_cms(m_max::Int; mode::Symbol = :cms) =
    BlockSize(ch5_certified(); m_max = m_max, mode = mode,
              N_floor = CH5.N_min, N_incr = CH5.N_incr, N_start = CH5.N0)

"The trust-region parameters of section 5.3.2, with Δ₀ = 0.1‖g̃₀‖ on S₀."
function ch5_params(prob; kmax::Int = ch5_kmax())
    g0 = zeros(prob.n)
    batch_grad!(prob, zeros(prob.n), 1:CH5.N0, g0)
    return TRParams(max_iterations = kmax, tol = CH5.tol, η = CH5.η1, η1 = CH5.η1,
                    η2 = CH5.η2, Δ0 = CH5.Δ0_factor * norm(g0))
end

ch5_radius_rule() = RDelta(γ1 = CH5.γ1, γ2 = CH5.γ2, γ3 = CH5.γ3)

# -----------------------------------------------------------------------------
# One run
# -----------------------------------------------------------------------------

"""
    ch5_run(prob, rule; scheme, model, oracle_seed, kmax, label) -> NamedTuple

One run of S-TR on `prob`, everything not named being section 5.3.2. Returns the
stats, the oracle, the iterates `X` (x₀ then one per iteration, collected through
the solver's callback), the cumulative cost after each iteration as the package
counts it (`samples_used(nlp).total`, which includes any work a rule charges
beyond the batches), and the wall time.

The callback is not called on an iteration that ends the run by stagnation, so on
a `:stalled` exit the final point is appended from `stats.solution` and the cost
from the oracle, and `stalled_append` says so.
"""
function ch5_run(prob, rule; scheme::Symbol = :nested, model = BHHHModel(),
                 oracle_seed::Int = 0, kmax::Int = ch5_kmax(), label::AbstractString = "",
                 keep_batches::Bool = false)
    xhat = ch5_minimiser(prob)
    nlp = FiniteSumNLP(prob, rule; x0 = zeros(prob.n), seed = oracle_seed,
                       replace = false, N_init = CH5.N0, scheme = scheme)
    X = [zeros(prob.n)]
    cost = [0]
    # With `keep_batches`, the gradient batch of each iteration, for the statistics C8
    # forms on the batch rather than on the population.
    batches = Vector{Vector{Int}}()
    cb = (n, s, t) -> (push!(X, copy(s.core.x)); push!(cost, samples_used(n).total);
                       keep_batches && push!(batches, copy(n.batch_g)); nothing)
    secs = @elapsed st = tr_solve(nlp; rule = ch5_radius_rule(), model = model,
                                  subsolver = SteihaugCG(), trace = true, x_ref = xhat,
                                  callback = cb, params = ch5_params(prob; kmax = kmax))
    appended = false
    if length(X) == st.iter
        push!(X, copy(st.solution)); push!(cost, samples_used(nlp).total)
        appended = true
    end
    length(X) == st.iter + 1 || error("ch5_run: $(length(X)) iterates for $(st.iter) iterations")
    cost[end] == samples_used(nlp).total || error("ch5_run: cost trace does not end at the total")
    return (label = String(label), stats = st, nlp = nlp, X = X, cost = cost,
            secs = secs, scheme = scheme, model = string(nameof(typeof(model))),
            oracle_seed = oracle_seed, stalled_append = appended, batches = batches)
end

# -----------------------------------------------------------------------------
# Scoring after the fact
# -----------------------------------------------------------------------------

"""
    ch5_score(prob, run) -> NamedTuple

The same after-the-fact score for every run, on the exact objective over the whole
population and never on the run's own stopping test: f, ‖∇f‖, ‖x − x̂‖ and
‖x − β*‖ at every iterate, the final values, and the two cumulative costs, the
package's and one that also counts the evaluation of the trial point on the
objective batch (`+ N_k^obj` per iteration).
"""
function ch5_score(prob, run)
    xhat = ch5_minimiser(prob); bstar = β_true(prob)
    ss = run.stats.solver_specific
    Ng = ss[:grad_sample_trajectory]; Nf = ss[:obj_sample_trajectory]
    K  = run.stats.iter
    f    = [ch5_f(prob, x) for x in run.X]
    g    = [norm(true_gradient(prob, x)) for x in run.X]
    dhat = [norm(x .- xhat) for x in run.X]
    dstr = [norm(x .- bstar) for x in run.X]
    cost_trial = run.cost .+ vcat(0, cumsum(Nf[1:K]))
    return (iters = K, status = run.stats.status, terms = run.cost[end],
            terms_trial = cost_trial[end], f = f, g = g, dist_hat = dhat,
            dist_star = dstr, cost = run.cost, cost_trial = cost_trial,
            Ng = Ng[1:K], Nf = Nf[1:K],
            first_N_pop = something(findfirst(==(prob.M), Ng[1:K]), 0),
            g_final = g[end], f_final = f[end], dist_final = dhat[end])
end

# -----------------------------------------------------------------------------
# Checks: each script stops rather than write a wrong figure
# -----------------------------------------------------------------------------

"f(0) = log J on the population, and z_{0.95} = 1.6449 to the four decimals printed."
function ch5_check_constants(prob = ch5_problem(0))
    e = abs(ch5_f(prob, zeros(prob.n)) - log(prob.J))
    e < 1e-12 || error("check failed: |f(0) - log J| = $e")
    z = ch5_certified().z
    round(z; digits = 4) == CH5.z_printed ||
        error("check failed: z(p = 0.95) = $z does not round to $(CH5.z_printed)")
    return (f0_err = e, z = z)
end

"""
    ch5_check_reference() -> run

The reference arm of task 14b at the current commit: Naive(0.75, 2), nested, BHHH,
data seed 0, oracle seed 0, at most 300 iterations, on the package's logit whatever
the instance. It must give `first_order`, 26 iterations and 962 672 terms; anything
else is the first result, and the script stops.
"""
function ch5_check_reference()
    r = ch5_run(ch5_package_problem(), ch5_naive(); scheme = :nested, kmax = CH5.kmax,
                label = "reference")
    tot = samples_used(r.nlp).total
    (r.stats.status === :first_order && r.stats.iter == 26 && tot == 962_672) ||
        error("check failed: the reference arm gave $(r.stats.status), $(r.stats.iter) " *
              "iterations and $tot terms, not first_order, 26 and 962 672")
    return r
end

"The activity flag against ‖s_k‖ = Δ_k, to 1e-9 relative, on every iteration."
function ch5_check_active(run)
    ss = run.stats.solver_specific
    s, Δ, act = ss[:step_trajectory], ss[:delta_trajectory], ss[:active_trajectory]
    for i in eachindex(act)
        on = isapprox(s[i], Δ[i]; rtol = 1e-9, atol = 0.0)
        on == act[i] || error("check failed: activity flag disagrees with ‖s‖ = Δ at " *
                              "iteration $i of $(run.label)")
    end
    return true
end

"""
    ch5_check_naive_bound(run; a, b)

The Naive(a, b) bound on the sizes the run actually drew: `a·N_k ≤ N_{k+1} ≤ b·N_k`,
except where the rising floor wins (documented in `SmoothedSize`) or the
population caps the size.
"""
function ch5_check_naive_bound(run; a = CH5.a, b = CH5.b, M = CH5.M)
    N = run.stats.solver_specific[:grad_sample_trajectory]
    for k in 1:length(N) - 1
        lo = ceil(Int, a * N[k] - 1e-9); hi = ceil(Int, b * N[k] - 1e-9)
        floor_k = CH5.N_min + CH5.N_incr * (k + 1)
        ok = (lo <= N[k + 1] <= hi) || (N[k + 1] == min(floor_k, M) && N[k + 1] > hi) ||
             (N[k + 1] == M && N[k + 1] <= hi)
        ok || error("check failed: Naive bound broken at iteration $(k + 1) of " *
                    "$(run.label): N = $(N[k]) then $(N[k + 1])")
    end
    return true
end

# -----------------------------------------------------------------------------
# Archives and data files
# -----------------------------------------------------------------------------

"""
    ch5_archive(tag; reduced) -> ExperimentArchive

A dated archive under `benchmark/results/`, tagged `ch5_<tag>`, or `ch5_L10_<tag>` on
the thesis data, and `_reduced` for the short version, so a reduced run never stands
in for a campaign nor one instance for the other.
"""
function ch5_archive(tag::AbstractString; reduced::Bool)
    inst = CH5_INSTANCE[] === :L10 ? "L10_" : ""
    arch = ExperimentArchive(tag = "ch5_" * inst * tag * (reduced ? "_reduced" : ""))
    prov = provenance()
    isempty(prov["git_commit"]) &&
        error("ch5_archive: git gave no commit, and a data file without one cannot be traced")
    _CH5_PROVENANCE_AT_START[arch.dir] = prov
    return arch
end

# The provenance of each archive, taken once when it is created. The data files are
# written hours later in a full campaign, and asking git again then can fail or see
# another state: on 5 December 2026 the two C2 files came out with an empty commit.
const _CH5_PROVENANCE_AT_START = Dict{String, Any}()

"The `extra` table every configuration carries."
function ch5_extra(; reduced::Bool, notes::Dict = Dict{String, Any}())
    d = Dict{String, Any}("ch5" => Dict{String, Any}(string(k) => _toml_value(v)
                                                    for (k, v) in pairs(CH5)),
                          "provenance_of_settings" => copy(CH5_PROVENANCE),
                          "instance" => ch5_instance_record(),
                          "reduced" => reduced)
    if CH5_INSTANCE[] === :L10          # no signal, and its own cap
        delete!(d["ch5"], "signal")
        d["ch5"]["kmax"] = ch5_kmax()
        delete!(d["provenance_of_settings"], "not_in_thesis_from_task14b")
        d["provenance_of_settings"]["not_in_thesis"] =
            "max_iterations = $(ch5_kmax()); tol = 1e-6 on the sampled gradient, from task 14b"
    end
    isempty(notes) || (d["notes"] = Dict{String, Any}(string(k) => _toml_value(v)
                                                      for (k, v) in notes))
    return d
end

"""
    ch5_dat(arch, filename, header, names, columns) -> path

Write the values a figure draws as a whitespace-separated table in `data/`, read by
the defence visuals without recomputation. The header records where they come from:
the archive, the commit and whether the tree was dirty when the archive was created,
the Julia version, the instance, then the lines given. Columns may differ in length; a short column is padded with `NaN`.
"""
function ch5_dat(arch, filename::AbstractString, header::Vector{String},
                 names::Vector{String}, columns::Vector)
    prov = _CH5_PROVENANCE_AT_START[arch.dir]
    n = maximum(length, columns)
    path = joinpath(arch.data, filename)
    open(path, "w") do io
        println(io, "# ", filename, ", archive ", basename(arch.dir))
        println(io, "# TrustRegionRadius.jl commit ", prov["git_commit"],
                ", git_dirty = ", prov["git_dirty"], ", Julia ", prov["julia_version"])
        println(io, "# instance: ", ch5_instance_line())
        for h in header
            println(io, "# ", h)
        end
        println(io, join(names, " "))
        for i in 1:n
            vals = map(columns) do c
                i <= length(c) ? _dat_value(c[i]) : "NaN"
            end
            println(io, join(vals, " "))
        end
    end
    return path
end

_dat_value(v::Bool) = v ? "1" : "0"
_dat_value(v::Integer) = string(v)
_dat_value(v::Real) = isfinite(v) ? @sprintf("%.10e", v) : (isnan(v) ? "NaN" : string(v))
_dat_value(v) = string(v)

"Store a run, its score and its iterates in `data/` as JLD2."
function ch5_save_run(arch, name::AbstractString, run, sc)
    ss = run.stats.solver_specific
    traj = Dict{String, Any}(string(k) => v for (k, v) in ss if v isa AbstractVector)
    save_data(arch, name * ".jld2";
              label = run.label, scheme = string(run.scheme), model = run.model,
              oracle_seed = run.oracle_seed, status = string(run.stats.status),
              iterations = run.stats.iter, samples_total = samples_used(run.nlp).total,
              secs = run.secs, stalled_append = run.stalled_append,
              iterates = reduce(hcat, run.X), cost = run.cost, trajectories = traj,
              score_f = sc.f, score_g = sc.g, dist_hat = sc.dist_hat,
              dist_star = sc.dist_star, cost_trial = sc.cost_trial)
end

"Median and the 10 % and 90 % quantiles, as one string for a table."
function ch5_quant(v)
    w = collect(Float64, filter(isfinite, v))
    isempty(w) && return "-"
    q = quantile(w, [0.1, 0.5, 0.9])
    return @sprintf("%.4g [%.4g, %.4g]", q[2], q[1], q[3])
end

# -----------------------------------------------------------------------------
# One arm over the seeds
# -----------------------------------------------------------------------------

# Runs already made in this session, so that experiments sharing an arm (C3, C4
# and C5; C6 and C8) do not run it twice. Keyed on the arm's label and the seeds.
const _CH5_RUNS = Dict{Tuple{String, Int, Int}, Any}()

"""
    ch5_sweep(label, make_run; reduced) -> Vector{NamedTuple}

Run one arm on every seed of [`ch5_seeds`](@ref): data seed 0 under each oracle
seed, then each further population under oracle seed 0. `make_run(prob, oracle_seed)`
returns a [`ch5_run`](@ref). Each entry carries the seeds, the run and its score.
Runs already made under the same label in this session are reused.
"""
function ch5_sweep(label::AbstractString, make_run; reduced::Bool,
                   seeds = ch5_seeds(reduced))
    s = seeds
    pairs_ = vcat([(0, o) for o in s.oracle], [(d, 0) for d in s.data])
    out = NamedTuple[]
    for (d, o) in pairs_
        key = (String(label), d, o)
        entry = get!(_CH5_RUNS, key) do
            prob = ch5_problem(d)
            r = make_run(prob, o)
            (data_seed = d, oracle_seed = o, run = r, score = ch5_score(prob, r))
        end
        push!(out, entry)
    end
    return out
end

"The exact-gradient level below which a run is counted as converged after the fact."
const CH5_G_TRUE = 1e-6

"""
    ch5_arm_row(label, entries) -> String

One line of an arm's summary over its seeds: runs, how many reported `first_order`,
how many reached ‖∇f‖ ≤ 1e-6 on the exact gradient, and median [10 %, 90 %] of the
iterations, the terms and the final exact gradient.
"""
function ch5_arm_row(label, entries)
    sc = [e.score for e in entries]
    n_fo = count(s -> s.status === :first_order, sc)
    n_tr = count(s -> s.g_final <= CH5_G_TRUE, sc)
    return @sprintf("%-34s %4d %5d %5d   %-26s %-30s %-30s\n", label, length(sc), n_fo, n_tr,
                    ch5_quant([s.iters for s in sc]), ch5_quant([s.terms for s in sc]),
                    ch5_quant([s.g_final for s in sc]))
end

const CH5_ARM_HEADER = @sprintf("%-34s %4s %5s %5s   %-26s %-30s %-30s\n", "arm", "runs",
    "f.o.", "true", "iterations med [q10, q90]", "terms med [q10, q90]",
    "exact ||grad f|| med [q10, q90]") *
    "f.o. = the run reported first_order; true = exact ||grad f|| <= 1e-6 at its last point\n" *
    "-"^150 * "\n"

"The per-seed lines of an arm, for a table: seeds, status, iterations, terms, exact gradient."
function ch5_seed_lines(label, entries)
    io = IOBuffer()
    for e in entries
        s = e.score
        @printf(io, "%-34s data %2d oracle %2d  %-11s it %4d  terms %10d  ||grad f|| %.3e  N=M at %d\n",
                label, e.data_seed, e.oracle_seed, string(s.status), s.iters, s.terms,
                s.g_final, s.first_N_pop)
    end
    return String(take!(io))
end
