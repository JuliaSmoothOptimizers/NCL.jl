export AbstractNCLSubSolver, NCLSolve

"""
    AbstractNCLSubSolver

Abstract type from which NCL subproblem solvers derive.
A subproblem solver must be a callable struct and should return an `AbstractExecutionStats` instance (that can be stored inside the solver and updated for efficiency).

NCL subproblem solvers conform to the following API:

## Constructor mandatory arguments

- `ncl_model::NCLModel`: the NCL model to be solved as a subproblem.

## Constructor keyword arguments
#
- `dfeas_abs_tol::eltype(ncl_model)`: the absolute tolerance on dual feasibility;
- `pfeas_abs_tol::eltype(ncl_model)`: the absolute tolerance on primal feasibility;
- `compl_abs_tol::eltype(ncl_model)`: the absolute tolerance on complementarity.

Additional keyword arguments are passed to the inner solver constructor.
Such arguments can be used, e.g., with the KnitroNCLSubSolver to set `linear_api = false` in case the model type used does not support the linear API (e.g., an `AmplModel`).

## Solver arguments

- `ncl_model::NCLModel`: the NCL model to be solved as a subproblem;
- `outer_iter::Int`: the outer iteration counter;
- `rel_tol::eltype(ncl_model)`: the relative stopping tolerance.

## Solver keyword arguments

- `x0::AbstractVector = get_x0(ncl_model)`: the initial guess.

All other keyword arguments will be passed directly to the underlying solver.
"""
abstract type AbstractNCLSubSolver <: AbstractOptimizationSolver end

name(sub::AbstractNCLSubSolver) = sub.name
stats(sub::AbstractNCLSubSolver) = sub.stats
mu_init(sub::AbstractNCLSubSolver) = sub.mu_init
elapsed_time(sub::AbstractNCLSubSolver) = sub.stats.elapsed_time

failed(stats::AbstractExecutionStats) = stats.status ∉ (:first_order, :acceptable)

# Constraint violation v = max(lcon − c(x), c(x) − ucon, 0) of the original problem at x.
# The subsolver only satisfies c(x) + r = 0 to its own tolerance, so a small ‖r‖ does not
# imply that x is feasible.
# Return ‖v‖∞ and ‖v ./ max(1, |c(x)|)‖∞. The convergence test uses the latter: IPOPT relaxes
# each bound by 1e-8 relative (bound_relax_factor), e.g. by 2.8e-3 on HS84, where a bound is 277200.
function primal_residual(nlp::AbstractNLPModel, cx::AbstractVector)
  v = max.(get_lcon(nlp) .- cx, cx .- get_ucon(nlp), 0)
  return norm(v, Inf), norm(v ./ max.(1, abs.(cx)), Inf)
end

# |multiplier| times the distance to the nearest finite bound, relative to max(1, |value|) as
# for the constraint violation; zero when there is no finite bound.
function scaled_gap(mult, v, l, u)
  gap = max(min(v - l, u - v), 0) / max(1, abs(v))
  return isfinite(gap) ? abs(mult) * gap : zero(gap)
end

# Complementarity of the original problem at x, with the subproblem multipliers: the largest
# scaled_gap over the constraints and the bounds on x. The subsolver solves each subproblem only
# to tolerance ω, so a point can satisfy ‖r‖ ≤ feas_tol and the dual residual test while
# y · slack is still of order ω.
function complementarity(
  nlp::AbstractNLPModel,
  x::AbstractVector,
  cx::AbstractVector,
  sub_stats::AbstractExecutionStats,
)
  compl = maximum(scaled_gap.(sub_stats.multipliers, cx, get_lcon(nlp), get_ucon(nlp)); init = 0.0)
  if has_bounds(nlp)
    nx = length(x)
    zL = view(sub_stats.multipliers_L, 1:nx)
    zU = view(sub_stats.multipliers_U, 1:nx)
    lvar = get_lvar(nlp)
    uvar = get_uvar(nlp)
    # The distance to the lower bound only, then to the upper bound only.
    compl = max(
      compl,
      maximum(scaled_gap.(zL, x, lvar, oftype.(lvar, Inf)); init = 0.0),
      maximum(scaled_gap.(zU, x, oftype.(uvar, -Inf), uvar); init = 0.0),
    )
  end
  return compl
end

# Dual residual ‖∇f + Jᵀy − zL + zU‖ of the original problem at the subproblem solution,
# with the subproblem multipliers. Unlike sub_stats.dual_feas, it is not scaled by the subsolver.
function dual_residual(ncl::NCLModel, sub_stats::AbstractExecutionStats)
  xr = sub_stats.solution
  d = grad(ncl, xr) + jtprod(ncl, xr, sub_stats.multipliers)
  if has_bounds(ncl)
    d .-= sub_stats.multipliers_L .- sub_stats.multipliers_U
  end
  return norm(view(d, 1:get_nx(ncl)), Inf)
end

"""
    NCLSolve(ncl::NCLModel; kwargs...)
    NCLSolve(ncl::NCLModel, params::NCLParameterSet; kwargs...)
    NCLSolve(nlp::AbstractNLPModel, args...; kwargs...)

Solve problem `ncl` using Algorithm NCL.
If `nlp` is not already an `NCLModel`, it will be converted to one, and the default subproblem solver will be used.
If `nlp` does not have constraints other than bound constraints, an error will be thrown.
In that case, `nlp` should be passed directly to an unconstrained or bound-constrained solver.
It could also be passed directly to one of the NCL subproblem solvers that are currently supported.

The solver stops under the following circumstances:

1. The subproblem solver succeeds, the norm of the residual variables and the constraint violation of the original problem, relative to max(1, |cᵢ(x)|) for each constraint i, fall below `feas_tol`, and the dual feasibility residual and the complementarity of the original problem, with the subproblem multipliers, fall below `opt_tol`;
2. the maximum number of outer iterations `max_iter_NCL` is attained;
3. the problem is found to be (locally) infeasible.

## Keyword arguments

- `opt_tol::Float64 = 1.0e-6`: dual feasibility stopping tolerance;
- `feas_tol::Float64 = 1.0e-6`: primal feasibility stopping tolerance;
- `max_iter_NCL::Int = 20`: maximum number of outer iterations;
- `η_init = $(NCL_η_init)`: initial primal feasibility tolerance, see [`NCLParameterSet`](@ref);
- `ω_init = $(NCL_ω_init)`: initial dual feasibility tolerance, see [`NCLParameterSet`](@ref);
- `ρ_init = $(NCL_ρ_init)`: initial penalty parameter, see [`NCLParameterSet`](@ref);
- `ρ_max = $(NCL_ρ_max)`: maximum penalty parameter, see [`NCLParameterSet`](@ref);
- `τ_η = $(NCL_τ_η)`: decrease factor of η on successful iterations, see [`NCLParameterSet`](@ref);
- `τ_ω = $(NCL_τ_ω)`: decrease factor of ω on successful iterations, see [`NCLParameterSet`](@ref);
- `τ_ρ = $(NCL_τ_ρ)`: increase factor of ρ on unsuccessful iterations, see [`NCLParameterSet`](@ref);
- `subsolver::AbstractNCLSubSolver = IpoptNCLSubSolver(ncl)`: subproblem solver;
- `verbose::Bool = true`: whether to display progress information at each iteration.

The seven parameter keywords above are used to build an [`NCLParameterSet`](@ref).
To reuse a parameter set, pass it as second argument instead: `NCLSolve(ncl, params; kwargs...)`; the seven keywords are then not accepted.

Additional keyword arguments will be passed directly to the subproblem solver.
"""
function NCLSolve(nlp::AbstractNLPModel, args...; kwargs...)
  if unconstrained(nlp) || bound_constrained(nlp)
    error("NCL is designed for constrained problems only")
  end
  NCLSolve(NCLModel(nlp), args...; kwargs...)
end

function NCLSolve(
  ncl::NCLModel;
  η_init::Real = get(NCL_η_init, ncl),
  ω_init::Real = get(NCL_ω_init, ncl),
  ρ_init::Real = get(NCL_ρ_init, ncl),
  ρ_max::Real = get(NCL_ρ_max, ncl),
  τ_η::Real = get(NCL_τ_η, ncl),
  τ_ω::Real = get(NCL_τ_ω, ncl),
  τ_ρ::Real = get(NCL_τ_ρ, ncl),
  kwargs...,
)
  params = NCLParameterSet(ncl; η_init, ω_init, ρ_init, ρ_max, τ_η, τ_ω, τ_ρ)
  return NCLSolve(ncl, params; kwargs...)
end

function NCLSolve(
  ncl::NCLModel,
  params::NCLParameterSet;
  opt_tol::Float64 = 1.0e-6,
  feas_tol::Float64 = 1.0e-6,
  max_iter_NCL::Int = 20,
  subsolver::AbstractNCLSubSolver = IpoptNCLSubSolver(ncl),
  verbose::Bool = true,
  kwargs...,  # will be passed directly to inner solver
)
  if verbose
    @info "NCL: using subsolver $(name(subsolver))"
  end

  nlp = get_nlp(ncl)
  NLPModels.reset!(ncl)

  nx = get_nx(ncl)
  nr = get_nr(ncl)

  τ_ρ = value(params.τ_ρ)  # factor by which we increase ρ on unsuccessful iterations
  τ_η = value(params.τ_η)  # factor by which we decrease η on successful iterations
  τ_ω = value(params.τ_ω)  # factor by which we decrease ω on successful iterations

  set_penalty_parameter!(ncl, value(params.ρ_init))
  ρ_max = value(params.ρ_max)

  η = value(params.η_init)  # initial primal feasibility tolerance
  ω = value(params.ω_init)  # initial dual feasibility tolerance

  xr = copy(get_x0(ncl))
  x = xr[1:nx]
  r = xr[(nx + 1):(nx + nr)]
  rNorm = norm(r, Inf)
  y = get_y0(ncl)
  # The residual variables are free, so ncl has bounds only if nlp does.
  # Without bounds, the subsolver stats has empty bound multipliers.
  z = zeros(has_bounds(ncl) ? get_nvar(ncl) : 0)

  # Initialize multipliers in subsolver.stats.
  # The subsolver uses these to warm start.
  sub_stats = stats(subsolver)
  SolverCore.reset!(sub_stats)
  set_multipliers!(sub_stats, y, z, z)
  dual_feas = sub_stats.dual_feas
  primal_feas, scaled_primal_feas = primal_residual(nlp, cons(nlp, x))

  if verbose
    @info @sprintf(
      "%5s  %5s  %9s  %7s  %7s  %7s  %7s  %7s  %7s  %7s  %7s  %6s",
      "outer",
      "inner",
      "NCL obj",
      "‖r‖",
      "η",
      "‖∇L‖",
      "ω",
      "ρ",
      "μ init",
      "‖y‖",
      "‖x‖",
      "time"
    )
  end

  k = 0
  t = 0.0
  iter_count = 0
  converged = false
  infeasible = false
  tired = k ≥ max_iter_NCL

  while !(converged || infeasible || tired)
    k += 1

    # solve subproblem
    subsolver(ncl, k, ω; x0 = xr, kwargs...)

    sub_failed = failed(sub_stats)
    sub_failed && @warn "subsolver returns with status " sub_stats.status

    xr = sub_stats.solution
    x = xr[1:nx]
    r = xr[(nx + 1):(nx + nr)]
    rNorm = norm(r, Inf)
    cx = cons(nlp, x)
    primal_feas, scaled_primal_feas = primal_residual(nlp, cx)
    dual_feas = dual_residual(ncl, sub_stats)
    compl = complementarity(nlp, x, cx, sub_stats)
    inner = sub_stats.iter
    Δt = elapsed_time(subsolver)
    t += Δt

    iter_count += inner

    if verbose
      @info @sprintf(
        "%5d  %5d  %9.2e  %7.1e  %7.1e  %7.1e  %7.1e  %7.1e  %7.1e  %7.1e  %7.1e  %6.2f",
        k,
        inner,
        obj(ncl, xr),
        rNorm,
        η,
        dual_feas,
        ω,
        get_penalty_parameter(ncl),
        mu_init(subsolver),
        norm(get_multipliers(ncl), Inf),
        norm(x),
        Δt
      )
    end

    # If the subsolver failed, r and dual_feas may be stale: treat the iteration as unsuccessful.
    if !sub_failed && rNorm ≤ max(η, feas_tol)
      add_to_multipliers!(ncl, get_penalty_parameter(ncl), r)  # ncl.y .+= ncl.ρ .* r
      η = η / τ_η
      ω = ω / τ_ω

    else
      ρ = get_penalty_parameter(ncl)
      # Only declare infeasibility once a subproblem has been solved with ρ = ρ_max.
      if ρ ≥ ρ_max
        infeasible = !isfinite(rNorm) || rNorm > feas_tol
        if infeasible && isfinite(rNorm)
          @warn "\nin NCLSolve($(get_name(nlp))): maximum penalty ρ = " *
                string(ρ_max) *
                " reached at iteration k = " *
                string(k) *
                " with residual norm " *
                string(rNorm) *
                ", declaring infeasibility."
        elseif infeasible
          @warn "\nin NCLSolve($(get_name(nlp))): maximum penalty ρ = " *
                string(ρ_max) *
                " reached at iteration k = " *
                string(k) *
                " with non-finite residual norm, declaring infeasibility."
        else
          @warn "\nin NCLSolve($(get_name(nlp))): maximum penalty ρ = " *
                string(ρ_max) *
                " reached at iteration k = " *
                string(k) *
                " with small residual norm " *
                string(rNorm) *
                ", not declaring infeasibility."
        end
      else
        set_penalty_parameter!(ncl, min(ρ * τ_ρ, ρ_max))
      end
    end

    converged =
      !sub_failed &&
      rNorm ≤ feas_tol &&
      scaled_primal_feas ≤ feas_tol &&
      dual_feas ≤ opt_tol &&
      compl ≤ opt_tol
    tired = k ≥ max_iter_NCL
  end

  if converged
    status = :first_order
  elseif infeasible
    status = :infeasible
  elseif tired
    status = :max_iter
  else
    status = sub_stats.status
  end
  if has_bounds(nlp)
    zL = sub_stats.multipliers_L[1:nx]
    zU = sub_stats.multipliers_U[1:nx]
  end

  ncl_stats = GenericExecutionStats(
    nlp,
    status = status,
    solution = x,
    iter = iter_count,
    primal_feas = primal_feas,
    dual_feas = dual_feas,
    objective = obj(nlp, x),
    elapsed_time = t,
    # NCL finds y with ∇φ - Jᵀy = 0 (φ = ±f); JSO solvers return y with ∇f + Jᵀy = 0.
    multipliers = get_minimize(nlp) ? -get_multipliers(ncl) : copy(get_multipliers(ncl)),
    #! doesn't work... counters = nlp.counters,
    solver_specific = Dict(
      :internal_msg => converged ? :Solve_Succeeded : :Solve_Failed,
      :residuals => r,
      :outer_iter => k,
    ),
  )
  if has_bounds(nlp)
    set_bounds_multipliers!(ncl_stats, zL, zU)
  end
  return ncl_stats
end
