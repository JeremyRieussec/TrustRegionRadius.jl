# =============================================================================
# C9. Section 5.4 of the thesis: the inner-product test as a special case.
#
# The thesis sets s_k = -nu g~ in Update N-OP and reads off the inner-product test of
# Bollapragada, Byrd and Nocedal, with 1/theta in the role of z. Written out:
#
#   N-OP with s = -nu g~:   nu^2 (g~'B~g~ - ||g~||^4) / (theta^2 mu~^2)
#   InnerProductTest:       Var_i(grad F_i' g~) / (theta^2 ||g~||^4)
#
# They coincide when mu~ is its linearisation -nu ||g~||^2 and the variance has one
# normalisation: B~ - g~g~' is the 1/N covariance, Var_i the 1/(N - 1) one, so the
# ratio is (N - 1)/N exactly. With the actual sampled decrease the two differ by
# (nu ||g~||^2 / mu~)^2, a factor 1 + O(nu). This script checks the first statement to
# rounding at several points of the reference run and batch sizes, checks that the
# package's InnerProductTest and batch_stats compute the right-hand side, and measures
# the second against nu.
# =============================================================================

const C9_NU = (1e-4, 1e-3, 1e-2, 1e-1, 1.0)

function c9_inner_product(; reduced::Bool = false)
    ch5_check_constants()
    arch = ch5_archive("c9_inner_product"; reduced = reduced)
    save_config(arch; params = ch5_params(ch5_problem(0)), seed = [0],
                extra = ch5_extra(reduced = reduced, notes = Dict(
                    "nu_grid" => collect(C9_NU), "theta" => "1/z_0.95")))
    prob = ch5_problem(0)
    ref = c3_entries(:nested, "BHHH", () -> BHHHModel(); reduced = true, seeds = CH5_ONE_SEED)[1]
    X = ref.run.X; K = length(X) - 1
    points = reduced ? [0, K] : unique([0, 2, 5, 10, K ÷ 2, K])
    sizes = reduced ? (100,) : (100, 1_000, 10_000)
    z = ch5_certified().z; θ = 1 / z
    io = IOBuffer()
    println(io, "C9, section 5.4: Update N-OP with s = -nu g~ against the inner-product test\n")
    @printf(io, "%6s %7s %8s %14s %14s %16s %10s %12s\n", "point", "N", "nu", "N-OP (lin mu)",
            "IPT", "ratio-(N-1)/N", "IPT rule", "mu/mu_lin")
    rows = NamedTuple[]
    worst = 0.0
    for k in points, N in sizes
        x = X[k + 1]; b = collect(1:N)
        S = scores(prob, x, b)
        g = vec(sum(S; dims = 2)) ./ N
        B = (S * S') ./ N
        w = vec(transpose(S) * g); ip2 = sum(abs2, w .- sum(w) / N) / (N - 1)
        st_ip2 = batch_stats(prob, x, b, g).ip²
        isapprox(st_ip2, ip2; rtol = 1e-10) ||
            error("check failed: batch_stats ip² $(st_ip2) against $(ip2) at point $k, N = $N")
        N_ipt = ip2 / (θ^2 * norm(g)^4)
        rule_N = grad_sample_size(InnerProductTest(θ = θ, N_min = 1),
                                  SamplingState(1, 1.0, norm(g), 0.0, 0.0, ip2, 0.0, NaN, N))
        rule_N == max(ceil(Int, N_ipt), 1) ||
            error("check failed: InnerProductTest gives $rule_N, not ceil($N_ipt)")
        f0 = sum(loss_terms(prob, x, b)) / N
        for ν in C9_NU
            s = -ν .* g
            op = dot(s, B * s) - dot(g, s)^2
            μlin = -ν * dot(g, g)
            μ = sum(loss_terms(prob, x .+ s, b)) / N - f0
            N_lin = op / (θ^2 * μlin^2)
            dev = N_lin / N_ipt - (N - 1) / N
            worst = max(worst, abs(dev))
            push!(rows, (point = k, N = N, nu = ν, N_op_lin = N_lin, N_ipt = N_ipt,
                         N_op_act = op / (θ^2 * μ^2), mu_ratio = μ / μlin, dev = dev))
            @printf(io, "%6d %7d %8.0e %14.6g %14.6g %16.3e %10d %12.6f\n", k, N, ν, N_lin, N_ipt,
                    dev, rule_N, μ / μlin)
        end
    end
    @printf(io, "\nlargest |N-OP(lin)/IPT - (N-1)/N| over the grid: %.3e\n", worst)
    worst < 1e-10 || error("check failed: the identity of section 5.4 does not hold to rounding " *
                           "(largest deviation $worst)")
    println(io, "\nwith the actual decrease, N-OP/IPT = ((N-1)/N) (mu_lin/mu)^2; |mu/mu_lin - 1| by nu:")
    for ν in C9_NU
        v = [abs(r.mu_ratio - 1) for r in rows if r.nu == ν]
        @printf(io, "  nu = %8.0e   med %.3e, max %.3e\n", ν, median(v), maximum(v))
    end
    tab = String(take!(io)); print(tab)
    save_table(arch, "c9_inner_product.txt", tab)

    plt = plot(xscale = :log10, yscale = :log10, xlabel = "nu", ylabel = "|mu~/mu~_lin - 1|",
               title = "C9: the actual decrease against its linearisation", legend = :topleft)
    for k in points
        v = [(r.nu, abs(r.mu_ratio - 1)) for r in rows if r.point == k && r.N == first(sizes)]
        plot!(plt, first.(v), max.(last.(v), 1e-300); marker = :circle, label = "point $k")
    end
    savefig_archived(arch, "c9_inner_product.pdf", plt)
    ch5_dat(arch, "c9-inner-product.dat",
            ["C9, section 5.4: at point k of the reference run (Naive(0.75, 2), Update N-emp, I/CRV, BHHH,",
             "data seed 0, oracle seed 0), on the batch 1..N, with s = -nu g~ and theta = 1/z_0.95:",
             "N-OP with the linearised decrease, the inner-product test, N-OP with the actual decrease,",
             "mu~/mu~_lin, and N-OP(lin)/IPT - (N-1)/N, which is zero to rounding."],
            ["point", "N", "nu", "N_op_lin", "N_ipt", "N_op_actual", "mu_ratio", "deviation"],
            [[r.point for r in rows], [r.N for r in rows], [r.nu for r in rows],
             [r.N_op_lin for r in rows], [r.N_ipt for r in rows], [r.N_op_act for r in rows],
             [r.mu_ratio for r in rows], [r.dev for r in rows]])
    finalize_archive(arch)
    return rows
end
