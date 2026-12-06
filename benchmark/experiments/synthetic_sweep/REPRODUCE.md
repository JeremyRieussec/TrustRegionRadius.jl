# Reproducing the synthetic sweep

The sweep asks how the sample size, BHHH and the variance of the decrease behave on
synthetic problems other than the logit of chapter 5. It runs the settings of thesis
section 5.3.2 (Naive(0.75, 2) over Update N-emp, I/CRV, x0 = 0, the constants of `CH5`
in `../ch5_logit/common.jl`) on 20 instances, under BHHH and under the Hessian of the
batch, with oracle seeds 0 to 9 and at most 1000 iterations.

## The instances

One factor moves at a time from a base. When the number of parameters changes, β*
keeps the norm of the base, 2.42, so that the distance from x0 = 0 to the solution
does not move with it; the norm has its own two instances.

| Family | Base | Instances |
|---|---|---|
| multinomial logit | J = 5, n = 10, M = 100 000, the population of the chapter 5 campaign | J = 2, 10, 20; n = 20, 50; M = 10 000, 1 000 000; ‖β*‖ × 0.3, × 3; `noise = 1` (misspecified) |
| binary logit (`LogisticRegression`) | n = 10, M = 100 000 | n = 50; M = 1 000 000 |
| probit (`Probit`) | n = 10, M = 100 000 | n = 50; M = 1 000 000 |
| Gaussian linear regression (`LinearRegression`, σ = 1) | n = 10, M = 100 000 | n = 50; M = 1 000 000 |

The Gaussian linear regression is the linear least-squares problem read as a
likelihood. The package's two other problems are left out, and why: `exponential_fit`
is not convex and its gradient in the decay rates vanishes at x0 = 0, and
`MLPClassifier` is not convex either, so neither has the minimiser over the
population that every distance of the sweep is measured to.

Each instance is one Julia expression, kept as a string in `SW_INSTANCES`, evaluated
as written and copied into the archive. All data are drawn with `seed = 0`.

## What records a run

In the archive `benchmark/results/exp_<timestamp>_sweep_synthetic[_reduced]/`:

- `experiment_config.toml`: the commit, `git_dirty`, the Julia version, the content
  hashes of the manifests, the solver settings, the rule, the two models, the oracle
  seeds, and which settings are from the thesis and which are not;
- `tables/sweep_instances.toml`: per instance, the expression that built it, n, M, J,
  β*, the minimiser over the population, the oracle seeds and a hash of its data,
  by which a regenerated instance can be checked;
- `tables/sweep_summary.txt`: the three summary tables;
- `data/sweep-<instance>.dat`: the trace of the first seed under BHHH; `data/sweep-summary.dat`
  and `data/sweep-runs.dat`: the numbers of the tables, per instance and per run; the header of
  each says what its columns are and where it comes from;
- `data/<instance>_{bhhh,subH}_o<seed>.jld2`: every run, with its iterates and its trace;
  `data/summary_<instance>.jld2`: what the tables read;
- `figures/sweep_<instance>.pdf` and the three summary figures.

## Commands

From the repository root, in the `benchmark` environment under Julia 1.11.0 (see
`../ch5_logit/REPRODUCE.md` for the environment and the manifest). One seed per
instance:

```
julia +1.11.0 --project=benchmark -e "include(\"benchmark/experiments/synthetic_sweep/load.jl\"); synthetic_sweep(reduced = true)"
```

The whole sweep in one process, from a clean tree:

```
julia +1.11.0 --project=benchmark -e "include(\"benchmark/experiments/synthetic_sweep/load.jl\"); synthetic_sweep()"
```

In several processes sharing one archive: create it, run each group with `resume`,
then make the report. An instance the archive already holds is not run again, so an
interrupted sweep is resumed the same way.

```
julia +1.11.0 --project=benchmark -e "include(\"benchmark/experiments/synthetic_sweep/load.jl\"); synthetic_sweep(only = String[], report = false)"
julia +1.11.0 --project=benchmark -e "include(\"benchmark/experiments/synthetic_sweep/load.jl\"); synthetic_sweep(only = [\"logit-n50\", \"binary-n50\"], resume = ARGS[1], report = false)" <archive>
julia +1.11.0 --project=benchmark -e "include(\"benchmark/experiments/synthetic_sweep/load.jl\"); sweep_report(ARGS[1])" <archive>
```

## Checks

- `logit-base` is built by the call of the chapter 5 campaign, and under oracle seed 0
  its BHHH run must be that campaign's reference run: `first_order`, 26 iterations,
  962 672 terms. Otherwise the sweep stops.
- In every run, the active flag agrees with ‖s_k‖ = Δ_k and every sample size respects
  the Naive bound.
- The minimiser over the population is Newton's, stopped at ‖∇f‖ < 1e-13 or, with a
  million individuals, at the rounding floor near 1e-12 where the line search can no
  longer tell two values of f apart. ‖∇f(x̂)‖ is recorded per instance.
- No run is left out for not converging: convergence on the exact gradient is counted
  per instance. An instance that raises an error is named in the summary with its
  error, and has no row.

## Wall times

Measured on 5 December 2026 under Julia 1.11.0, ten seeds per instance, four processes
sharing the machine with another campaign, so these are upper bounds. Most instances
with n = 10 and M up to 100 000 took 3 to 12 minutes (`logit-M1e4` 31 s, `logit-J20`
25 min, `logit-n20` 20 min); those with a million individuals 21 to 66 minutes;
`binary-n50` 14 min, `gauss-n50` 45 min, `probit-n50` 1 h 43 min and `logit-n50`
3 h 10 min.
