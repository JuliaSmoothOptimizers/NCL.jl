# NCL benchmarks

Scripts to measure how changes to NCL or its subproblem solvers affect a large set of problems.

## Problem sets

- `tax`: the optimal income tax problems shipped in `data/` (`tax1D`, `tax2D`, `pTax3D`, `pTax4D`, `pTax5D`), read with AmplNLReader.
- `cutest`: every constrained CUTEst problem within a size limit (`--max-var`, `--max-con`, both 100 by default), read with CUTEst.jl.
  CUTEst.jl downloads the SIF collection on first use and needs `gfortran`.

## Setup

```
julia --project=benchmark -e 'using Pkg; Pkg.instantiate()'
```

The environment uses the NCL checkout in the parent directory, so results reflect whatever is checked out.
KNITRO needs a license; leave it out of `--solvers` if you do not have one.

## Running

```
julia --project=benchmark benchmark/run_benchmarks.jl --set tax --solvers ipopt,madnlp
julia --project=benchmark benchmark/run_benchmarks.jl --set cutest --solvers ipopt --max-var 200 --max-con 200
julia --project=benchmark benchmark/run_benchmarks.jl --set cutest --problems HS71,HS100
```

Each run writes `benchmark/results/<tag>_<set>.csv` with one row per (solver, problem): final status, status of the last subproblem, objective, residual norm ‖r‖∞, constraint violation of the original problem (absolute, and per constraint relative to max(1, |cᵢ(x)|)), dual feasibility, complementarity, outer and inner iterations, subproblem time and evaluation counts.
The tag defaults to the current git branch, and each row records the commit (with `-dirty` if `src/` or `ext/` has uncommitted changes).
`--max-time` (300 s by default) caps the total subproblem time, checked after each outer iteration, and each IPOPT or KNITRO subproblem, so a solve can overshoot it by at most one subproblem.
See the header of `run_benchmarks.jl` for all options.

## Comparing two versions

```
git checkout main
julia --project=benchmark benchmark/run_benchmarks.jl --set cutest
git checkout my-branch
julia --project=benchmark benchmark/run_benchmarks.jl --set cutest
julia --project=benchmark benchmark/compare.jl benchmark/results/main_cutest.csv benchmark/results/my-branch_cutest.csv
```

To compare NCL parameters on the same commit, pass keyword arguments of `NCLSolve` with `--ncl-kwargs`:

```
julia --project=benchmark benchmark/run_benchmarks.jl --set tax --tag default
julia --project=benchmark benchmark/run_benchmarks.jl --set tax --tag paper --ncl-kwargs η_init=1e-2,ω_init=1e-2
julia --project=benchmark benchmark/compare.jl benchmark/results/default_tax.csv benchmark/results/paper_tax.csv
```

Values are read as integers, floats or booleans, `--tag` is required, and each row records the keywords in the `ncl_kwargs` column.
The keywords must be ones `NCLSolve` declares at the checked-out commit; subsolver options are not accepted here.

`compare.jl` and `plots.jl` count a `first_order` row whose relative constraint violation or complementarity exceeds 1e-6 (`--feas-tol` in `compare.jl`) as a `false_solve`: before #121 and #123, NCL could report convergence at an infeasible point or before complementarity was satisfied.

For each solver, `compare.jl` reports the number of problems solved, problems whose status changed, problems where both runs succeed but reach different objectives, and the shifted geometric mean of inner iterations, outer iterations and time over problems both runs solve.

## Figures

```
julia --project=benchmark benchmark/plots.jl benchmark/results/main_cutest.csv benchmark/results/my-branch_cutest.csv
```

For each solver, `plots.jl` writes performance profiles drawn with SolverBenchmark to `benchmark/results/figures/<set>_<solver>_<base>_vs_<new>.png` (or a directory given as third argument), for the measures (time, inner and outer iterations) that differ between the runs. The two runs need different tags.
