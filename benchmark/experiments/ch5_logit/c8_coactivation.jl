# =============================================================================
# C8. Co-activation, the closing paragraph of section 5.3.2, which no figure of the
# thesis shows: the outer product becomes a Hessian, the sample size rises and the
# radius is left free, all three as the iterates approach the solution.
#
# The reference arm of C5 under BHHH (Naive(0.75, 2), Update N-emp, I/CRV), on every
# seed. On one trace: the distance to x^, the information-identity error at x_k over
# the population and over the batch the model at x_k is built on, N_k, Delta_k,
# ||s_k||, the activity flag and theta_k = Delta_k/||g~_k||.
#
# Five dates per run, defined in the plan of 4 December 2026 and computed here:
#
#   k_act   the last active iteration (0 if none);
#   k_pop   the first iteration at which N_k = M (0 if never);
#   k_grow  the start of the growth of N_k: the last iteration, up to k_pop (or K),
#           at which N_k attains its minimum over that range;
#   k_dist  the change of slope of log10 ||x_k - x^||: the break of the two-segment
#           least-squares fit, over all breaks with at least three points a side;
#   k_id    the first point at which the identity error over the population falls
#           below twice its value at x^. A threshold relative to the floor carries to
#           other populations, which an absolute one does not.
#
# The question it answers: in which order these happen, on how many seeds, and how
# large the sample is when the radius is freed (N at iteration k_act + 1, the first
# inactive one).
# =============================================================================

"Break of a two-segment least-squares fit of y on x, at least `m` points a side."
function c8_break(y::Vector{Float64}; m::Int = 3)
    n = length(y); x = collect(0.0:n - 1)
    n < 2m && return 0
    sse(a, b) = (xs = x[a:b]; ys = y[a:b]; β = [ones(length(xs)) xs] \ ys;
                 sum(abs2, ys .- [ones(length(xs)) xs] * β))
    best, kb = Inf, 0
    for b in m:n - m
        v = sse(1, b) + sse(b + 1, n)
        v < best && (best = v; kb = b)
    end
    return kb               # last point of the first segment, as a point index 0..K
end

function c8_events(prob, e, berr_pop)
    ss = e.run.stats.solver_specific; sc = e.score; K = sc.iters
    act = ss[:active_trajectory]; N = sc.Ng
    k_act = something(findlast(act), 0)
    k_pop = sc.first_N_pop
    upto = k_pop > 0 ? k_pop : K
    nmin = minimum(N[1:upto])
    k_grow = findlast(==(nmin), N[1:upto])
    d = sc.dist_hat
    keep = findall(>(0), d)
    k_dist = c8_break(log10.(d[keep])); k_dist = k_dist == 0 ? 0 : keep[k_dist] - 1
    floor_ = information_identity_error(prob, ch5_minimiser(prob)).B_err
    i = findfirst(<=(2 * floor_), berr_pop)
    k_id = i === nothing ? -1 : i - 1
    N_free = k_act < K ? N[k_act + 1] : 0
    return (k_act = k_act, k_pop = k_pop, k_grow = k_grow, k_dist = k_dist, k_id = k_id,
            N_free = N_free, floor = floor_)
end

"The events in the order they happen, ties joined by '='."
function c8_order(ev)
    pairs_ = [("act", ev.k_act), ("pop", ev.k_pop), ("grow", ev.k_grow),
              ("dist", ev.k_dist), ("id", ev.k_id)]
    pairs_ = filter(p -> p[2] > 0, pairs_)        # never-reached events are left out
    sort!(pairs_; by = last)
    out = IOBuffer()
    for (i, (nm, k)) in enumerate(pairs_)
        i > 1 && print(out, k == pairs_[i - 1][2] ? " = " : " < ")
        print(out, nm)
    end
    return String(take!(out))
end

function c8_coactivation(; reduced::Bool = false)
    ch5_check_constants()
    arch = ch5_archive("c8_coactivation"; reduced = reduced)
    seeds = ch5_seeds(reduced)
    lab = "C8 reference, batches kept"
    save_config(arch; configs = [(lab, () -> (rule = ch5_naive(), model = BHHHModel(),
                                              subsolver = SteihaugCG()))],
                params = ch5_params(ch5_problem(0)), seed = collect(seeds.oracle),
                extra = ch5_extra(reduced = reduced, notes = Dict(
                    "scheme" => "nested (I/CRV)", "data_seeds" => seeds.data,
                    "k_id_threshold" => "2 x the identity error at x^, over the population")))
    # The identity error over each batch is taken as soon as the run ends and the batches
    # are then dropped: on the thesis data a run keeps some 300 batches of the whole
    # population, which ten runs could not all hold.
    function run_with_batch_error(prob, o)
        r = ch5_run(prob, ch5_naive(); scheme = :nested, oracle_seed = o, label = lab,
                    keep_batches = true)
        K = r.stats.iter
        bbat = [k < K ? information_identity_error(prob, r.X[k + 1];
                                                   batch = r.batches[k + 1]).B_err : NaN
                for k in 0:K]
        empty!(r.batches)
        return merge(r, (bbat = bbat,))
    end
    E = ch5_sweep(lab, run_with_batch_error; reduced = reduced, seeds = seeds)
    foreach(e -> ch5_check_active(e.run), E)

    io = IOBuffer()
    println(io, "C8, co-activation: Naive(0.75, 2), Update N-emp, I/CRV, BHHH\n")
    @printf(io, "%-8s %-8s %6s %6s %6s %6s %6s %6s %8s  %s\n", "data", "oracle", "K",
            "k_act", "k_grow", "k_dist", "k_id", "k_pop", "N_free", "order")
    rows = NamedTuple[]
    for e in E
        prob = ch5_problem(e.data_seed); K = e.score.iters
        bpop = [information_identity_error(prob, x).B_err for x in e.run.X]
        bbat = e.run.bbat
        ev = c8_events(prob, e, bpop)
        push!(rows, (e = e, ev = ev, bpop = bpop, bbat = bbat))
        @printf(io, "%-8d %-8d %6d %6d %6d %6d %6d %6d %8d  %s\n", e.data_seed, e.oracle_seed,
                K, ev.k_act, ev.k_grow, ev.k_dist, ev.k_id, ev.k_pop, ev.N_free, c8_order(ev))
    end
    println(io)
    n = length(rows)
    @printf(io, "radius freed before N reaches M (k_act < k_pop, k_pop > 0): %d of %d runs\n",
            count(r -> r.ev.k_pop > 0 && r.ev.k_act < r.ev.k_pop, rows), n)
    @printf(io, "N reaches M before the radius is freed (k_pop <= k_act): %d of %d runs\n",
            count(r -> r.ev.k_pop > 0 && r.ev.k_pop <= r.ev.k_act, rows), n)
    @printf(io, "N when the radius is freed, med [q10, q90]: %s\n",
            ch5_quant([r.ev.N_free for r in rows if r.ev.N_free > 0]))
    @printf(io, "k_pop - k_act, med [q10, q90]: %s\n",
            ch5_quant([r.ev.k_pop - r.ev.k_act for r in rows if r.ev.k_pop > 0]))
    println(io, "\norders and how many runs follow each:")
    for (o, c) in sort(collect(Dict(o => count(r -> c8_order(r.ev) == o, rows)
                                     for o in unique(c8_order.(getfield.(rows, :ev)))));
                       by = last, rev = true)
        @printf(io, "  %3d  %s\n", c, o)
    end
    tab = String(take!(io)); print(tab)
    save_table(arch, "c8_coactivation.txt", tab)

    r = rows[1]; e = r.e; ss = e.run.stats.solver_specific; K = e.score.iters
    Δ = ss[:delta_trajectory][1:K + 1]; gs = ss[:grad_trajectory][1:K + 1]
    θ = Δ ./ gs
    pts = collect(0:K)
    p1 = plot(pts, max.(e.score.dist_hat, 1e-16); yscale = :log10, label = "||x_k - x^||",
              title = "C8: co-activation (I/CRV, BHHH, data 0, oracle 0)")
    plot!(p1, pts, r.bpop; label = "identity error, population")
    plot!(p1, pts, r.bbat; label = "identity error, batch", ls = :dash)
    p2 = plot(1:K, e.score.Ng; yscale = :log10, label = "N_k", legend = :topleft)
    p3 = plot(1:K, Δ[1:K]; yscale = :log10, label = "Delta_k", xlabel = "iteration k")
    plot!(p3, 1:K, ss[:step_trajectory]; label = "||s_k||", ls = :dash)
    act = ss[:active_trajectory]
    scatter!(p3, findall(act), ss[:step_trajectory][act]; label = "active", ms = 3)
    for p in (p1, p2, p3)
        vline!(p, [r.ev.k_act]; ls = :dot, color = :gray, label = "")
    end
    savefig_archived(arch, "c8_coactivation.pdf", plot(p1, p2, p3; layout = (3, 1), size = (700, 900)))

    Nk = vcat(e.score.Ng, -1); stp = vcat(ss[:step_trajectory], NaN)
    ac = vcat(Int.(act), -1); acc = vcat(Int.(ss[:accepted_trajectory]), -1)
    ch5_dat(arch, "c8-coactivation.dat",
            ["C8, co-activation, data seed 0, oracle seed 0: Naive(0.75, 2), Update N-emp, I/CRV, BHHH.",
             "Row k = point x_k (k = 0..K) and iteration k + 1, which starts there: N, step, active and",
             "accepted are those of iteration k + 1 (-1 or NaN on the last row). Delta and theta = Delta/||g~||",
             "are at x_k. B_err_pop over the population, B_err_batch over the batch of iteration k + 1.",
             @sprintf("events (iterations 1..K): k_act %d, k_grow %d, k_dist %d (point), k_id %d (point), k_pop %d",
                      r.ev.k_act, r.ev.k_grow, r.ev.k_dist, r.ev.k_id, r.ev.k_pop),
             @sprintf("identity error at x^ = %.6e; k_id threshold = %.6e", r.ev.floor, 2 * r.ev.floor)],
            ["k", "dist_hat", "dist_star", "B_err_pop", "B_err_batch", "f_true", "g_true", "Delta",
             "theta", "N_next", "step_next", "active_next", "accepted_next"],
            [pts, e.score.dist_hat, e.score.dist_star, r.bpop, r.bbat, e.score.f, e.score.g, Δ, θ,
             Nk, stp, ac, acc])
    ch5_dat(arch, "c8-events.dat",
            ["C8: the five dates per run (iterations 1..K; k_dist and k_id are point indices 0..K;",
             "0 = never, k_id = -1 = never below the threshold). N_free = N at iteration k_act + 1."],
            ["data_seed", "oracle_seed", "K", "k_act", "k_grow", "k_dist", "k_id", "k_pop", "N_free"],
            [[x.e.data_seed for x in rows], [x.e.oracle_seed for x in rows],
             [x.e.score.iters for x in rows], [x.ev.k_act for x in rows],
             [x.ev.k_grow for x in rows], [x.ev.k_dist for x in rows], [x.ev.k_id for x in rows],
             [x.ev.k_pop for x in rows], [x.ev.N_free for x in rows]])
    for x in rows
        ch5_save_run(arch, @sprintf("c8_d%02d_o%02d", x.e.data_seed, x.e.oracle_seed), x.e.run, x.e.score)
        save_data(arch, @sprintf("c8_identity_d%02d_o%02d.jld2", x.e.data_seed, x.e.oracle_seed);
                  B_err_pop = x.bpop, B_err_batch = x.bbat, events = Dict(pairs(x.ev)))
    end
    finalize_archive(arch)
    return rows
end
