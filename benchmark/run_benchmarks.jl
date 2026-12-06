# Run NCL on a problem set with one or more subproblem solvers and save the results to CSV.
#
#   julia --project=benchmark benchmark/run_benchmarks.jl [options]
#
# Options:
#   --set tax|cutest        problem set (default: tax)
#   --solvers a,b,...       subproblem solvers among ipopt, madnlp, knitro (default: ipopt,madnlp)
#   --problems A,B,...      restrict to these problems
#   --max-var N             CUTEst only: maximum number of variables (default: 100)
#   --max-con N             CUTEst only: maximum number of constraints (default: 100)
#   --max-time T            time limit in seconds per problem (default: 300)
#   --ncl-kwargs K=V,...    extra keyword arguments for NCLSolve, e.g. η_init=1e-2,ω_init=1e-2
#   --tag NAME              label for this run (default: current git branch;
#                           required with --ncl-kwargs)
#   --out-dir DIR           where to write results (default: benchmark/results)
#   --verbose               show NCL warnings
#
# Results go to <out-dir>/<tag>_<set>.csv, one row per (solver, problem), written as
# soon as each solve finishes so that an interrupted sweep keeps its results.

using AmplNLReader, CUTEst
using KNITRO, NLPModelsKnitro, MadNLP, NLPModelsIpopt
using NCL, NLPModels, SolverCore
using CSV, DataFrames, Logging, Printf

include("problems.jl")
include("solvers.jl")

function parse_args(args)
  opts = Dict{String, String}(
    "set" => "tax",
    "solvers" => "ipopt,madnlp",
    "problems" => "",
    "max-var" => "100",
    "max-con" => "100",
    "max-time" => "300",
    "ncl-kwargs" => "",
    "tag" => "",
    "out-dir" => joinpath(@__DIR__, "results"),
  )
  verbose = false
  i = 1
  while i ≤ length(args)
    arg = args[i]
    if arg == "--verbose"
      verbose = true
    elseif startswith(arg, "--") && haskey(opts, arg[3:end]) && i < length(args)
      opts[arg[3:end]] = args[i + 1]
      i += 1
    else
      error("unrecognized argument $arg")
    end
    i += 1
  end
  return opts, verbose
end

split_list(s) = isempty(s) ? String[] : String.(split(s, ','))

# Parse "k1=v1,k2=v2" into a NamedTuple of NCLSolve keyword arguments.
# Values are read as Int, Float64 or Bool.
function parse_kwargs(s)
  pairs = Pair{Symbol, Any}[]
  for item in split_list(s)
    kv = split(item, '=')
    length(kv) == 2 || error("--ncl-kwargs: expected key=value, got $item")
    key, val = strip.(kv)
    v = something(tryparse(Int, val), tryparse(Float64, val), tryparse(Bool, val), Some(nothing))
    v === nothing && error("--ncl-kwargs: cannot parse value $val of $key")
    push!(pairs, Symbol(key) => v)
  end
  return NamedTuple(pairs)
end

git(args...) =
  try
    readchomp(Cmd(`git $args`; dir = @__DIR__))
  catch
    "unknown"
  end

# Largest violation of a constraint relative to max(1, |cᵢ(x)|), the measure NCL's convergence
# test uses since #121. Computed here so that runs of NCL before #121 can be checked too.
function scaled_violation(nlp, x)
  cx = cons(nlp, x)
  v = max.(get_lcon(nlp) .- cx, cx .- get_ucon(nlp), 0)
  return isempty(v) ? 0.0 : maximum(v ./ max.(1, abs.(cx)))
end

# |multiplier| times the distance to the nearest finite bound, relative to max(1, |value|).
function scaled_gap(mult, v, l, u)
  gap = max(min(v - l, u - v), 0) / max(1, abs(v))
  return isfinite(gap) ? abs(mult) * gap : zero(gap)
end

# Largest scaled_gap over the constraints and the bounds on x, the complementarity measure
# NCL's convergence test uses since #123. Computed here so that earlier versions can be checked too.
function complementarity(nlp, stats)
  x = stats.solution
  compl =
    maximum(scaled_gap.(stats.multipliers, cons(nlp, x), get_lcon(nlp), get_ucon(nlp)); init = 0.0)
  if !isempty(stats.multipliers_L)
    compl = max(
      compl,
      maximum(scaled_gap.(stats.multipliers_L, x, get_lvar(nlp), Inf); init = 0.0),
      maximum(scaled_gap.(stats.multipliers_U, x, -Inf, get_uvar(nlp)); init = 0.0),
    )
  end
  return compl
end

function run_one(solve, name, constructor; max_time, ncl_kwargs = (;))
  nlp = constructor()
  row = (
    problem = name,
    nvar = get_nvar(nlp),
    ncon = get_ncon(nlp),
    status = "exception",
    sub_status = "",
    objective = NaN,
    residual = NaN,
    primal_feas = NaN,
    scaled_primal_feas = NaN,
    dual_feas = NaN,
    complementarity = NaN,
    outer_iter = 0,
    inner_iter = 0,
    time = NaN,
    neval_obj = 0,
    neval_cons = 0,
    neval_hess = 0,
  )
  try
    stats = solve(nlp; max_time, ncl_kwargs...)
    r = stats.solver_specific[:residuals]
    # Read the counters before scaled_violation and complementarity evaluate the constraints.
    nevals =
      (neval_obj = neval_obj(nlp), neval_cons = neval_cons(nlp), neval_hess = neval_hess(nlp))
    row = merge(
      row,
      (
        status = string(stats.status),
        sub_status = string(stats.solver_specific[:sub_status]),
        objective = stats.objective,
        residual = isempty(r) ? 0.0 : maximum(abs, r),
        primal_feas = stats.primal_feas,
        scaled_primal_feas = scaled_violation(nlp, stats.solution),
        dual_feas = stats.dual_feas,
        complementarity = complementarity(nlp, stats),
        outer_iter = stats.solver_specific[:outer_iter],
        inner_iter = stats.iter,
        time = stats.elapsed_time,
        nevals...,
      ),
    )
  catch e
    e isa InterruptException && rethrow()
    @error "$name failed" exception = (e, catch_backtrace())
  finally
    finalize_model(nlp)
  end
  return row
end

function main(args)
  opts, verbose = parse_args(args)
  set = opts["set"]
  solvers = split_list(opts["solvers"])
  for s in solvers
    haskey(SOLVERS, s) || error("unknown solver $s; choose among $(join(keys(SOLVERS), ", "))")
  end
  max_time = parse(Float64, opts["max-time"])
  ncl_kwargs = parse_kwargs(opts["ncl-kwargs"])
  # NCLSolve forwards unknown keywords to the subsolver, which may reject them (IPOPT) or ignore
  # them (MadNLP), so check them against the NCLSolve of the checked-out commit.
  known = Base.kwarg_decl(which(NCLSolve, Tuple{NCLModel}))
  unknown = setdiff(keys(ncl_kwargs), known)
  isempty(unknown) ||
    error("--ncl-kwargs: not keywords of NCLSolve at this commit: $(join(unknown, ", "))")
  problems = problem_set(
    set;
    problems = split_list(opts["problems"]),
    max_var = parse(Int, opts["max-var"]),
    max_con = parse(Int, opts["max-con"]),
  )
  isempty(problems) && error("no problems selected")

  rev = git("rev-parse", "--short", "HEAD")
  dirty = isempty(git("status", "--porcelain", "--", "../src", "../ext")) ? "" : "-dirty"
  # Keyword names such as η_init are not valid in file names, so runs with keywords must be named.
  isempty(ncl_kwargs) || !isempty(opts["tag"]) || error("--ncl-kwargs requires --tag")
  tag = isempty(opts["tag"]) ? git("rev-parse", "--abbrev-ref", "HEAD") : opts["tag"]
  tag = replace(tag, r"[^A-Za-z0-9_.-]" => "_")
  mkpath(opts["out-dir"])
  outfile = joinpath(opts["out-dir"], "$(tag)_$(set).csv")
  isfile(outfile) && rm(outfile)

  kwargs_str = join(["$k=$v" for (k, v) in pairs(ncl_kwargs)], ",")
  @info "benchmarking $(length(problems)) $set problems with $(join(solvers, ", ")) at $rev$dirty" *
        (isempty(ncl_kwargs) ? "" : " with $kwargs_str") *
        " → $outfile"
  logger = verbose ? current_logger() : ConsoleLogger(stderr, Logging.Error)
  with_logger(logger) do
    for s in solvers
      solve = SOLVERS[s]
      # Compile before timing anything.
      run_one(solve, first(problems)...; max_time, ncl_kwargs)
      for (k, (name, constructor)) in enumerate(problems)
        row = run_one(solve, name, constructor; max_time, ncl_kwargs)
        row = merge((rev = rev * dirty, set = set, solver = s, ncl_kwargs = kwargs_str), row)
        CSV.write(outfile, [row]; append = isfile(outfile))
        @printf(
          stderr,
          "[%s %4d/%d] %-10s %-14s %5d %5d %9.2e %7.1e %7.2f\n",
          s,
          k,
          length(problems),
          name,
          row.status,
          row.outer_iter,
          row.inner_iter,
          row.objective,
          row.residual,
          row.time
        )
      end
    end
  end
  return outfile
end

main(ARGS)
