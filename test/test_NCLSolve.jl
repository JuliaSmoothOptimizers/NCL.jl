@testset "No solver by default" begin
  @test_throws ErrorException IpoptNCLSubSolver()
  @test_throws ErrorException KnitroNCLSubSolver()
  @test_throws ErrorException MadNLPNCLSubSolver()
end

@testset "Unconstrained problem errors out" begin
  f(x) = zero(eltype(x))
  x0 = [0.0]
  model = ADNLPModel(f, x0)
  @test_throws ErrorException NCLSolve(model)
end

@testset "Bound-constrained problem errors out" begin
  f(x) = zero(eltype(x))
  x0 = [0.0]
  lvar = [-1.0]
  uvar = [1.0]
  model = ADNLPModel(f, x0, lvar, uvar)
  @test_throws ErrorException NCLSolve(model)
end

using NLPModelsIpopt
using OptimizationProblems, OptimizationProblems.ADNLPProblems

@testset "IPOPT solver available" begin
  model = hs16()
  ncl_model = NCLModel(model)
  sub = IpoptNCLSubSolver(ncl_model)
  @test NCL.name(sub) == "IPOPT"
end

@testset "IPOPT solves one NCL problem" begin
  model = hs16()
  ncl_model = NCLModel(model)
  subsolver = IpoptNCLSubSolver(ncl_model)
  stats = subsolver(ncl_model, 1, 1.0e-5)
  @test !NCL.failed(stats)
end

@testset "IPOPT solver only supports Float64" begin
  model = hs16(; type = Float32)
  ncl_model = NCLModel(model)
  @test_throws ErrorException IpoptNCLSubSolver(ncl_model)
end

@testset "Simple solve with IPOPT" begin
  model = hs16()
  ncl_model = NCLModel(model)
  subsolver = IpoptNCLSubSolver(ncl_model)
  stats = NCLSolve(ncl_model; subsolver = subsolver, verbose = false)
  @test stats.status == :first_order
end

@testset "max_iter_NCL bounds the number of outer iterations" begin
  # The constraint is imposed twice so that LICQ fails and NCL needs several (3) outer iterations.
  f(x) = (x[1] - 2)^2 + (x[2] - 1)^2
  c(x) = [x[1]^2 - x[2], x[1]^2 - x[2]]
  model = ADNLPModel(f, [0.0, 0.0], [-10.0, -10.0], [10.0, 10.0], c, [-Inf, -Inf], [0.0, 0.0])
  for max_iter_NCL in (1, 2)
    stats = NCLSolve(model; max_iter_NCL = max_iter_NCL, verbose = false)
    @test stats.status == :max_iter
    @test stats.solver_specific[:outer_iter] == max_iter_NCL
  end
end

@testset "Solve a maximization problem with IPOPT" begin
  # maximize -‖x - (1, 2)‖² subject to ‖x‖² ≤ 1: the solution is (1, 2) / √5.
  f(x) = -(x[1] - 1)^2 - (x[2] - 2)^2
  c(x) = [x[1]^2 + x[2]^2]
  model = ADNLPModel(f, [0.0, 0.0], [-2.0, -2.0], [2.0, 2.0], c, [-Inf], [1.0]; minimize = false)
  stats = NCLSolve(model; verbose = false)
  @test stats.status == :first_order
  @test isapprox(stats.solution, [1.0, 2.0] / sqrt(5), atol = 1.0e-4)
  @test isapprox(stats.objective, -(sqrt(5) - 1)^2, atol = 1.0e-4)
end

@testset "NCLParameterSet" begin
  model = hs16()
  ncl = NCLModel(model)
  params = NCLParameterSet(ncl)
  @test NCL.value(params.η_init) == 1.0e-2
  @test NCL.value(params.ω_init) == 1.0e-2
  @test NCL.value(params.ρ_init) == 100
  @test NCL.value(params.ρ_max) == 1.0e+12
  @test NCL.value(params.τ_η) == NCL.value(params.τ_ω) == NCL.value(params.τ_ρ) == 10

  params = NCLParameterSet(ncl; η_init = 10, ω_init = 10)
  @test NCL.value(params.η_init) == 10
  @test NCL.value(params.ω_init) == 10

  @test_throws AssertionError NCLParameterSet(ncl; η_init = 0)
  @test_throws AssertionError NCLParameterSet(ncl; ω_init = -1)
  @test_throws AssertionError NCLParameterSet(ncl; ρ_init = 1.0e+3, ρ_max = 1.0e+2)
  @test_throws AssertionError NCLParameterSet(ncl; τ_η = 1)
  @test_throws AssertionError NCLParameterSet(ncl; τ_ω = 0.5)
  @test_throws AssertionError NCLParameterSet(ncl; τ_ρ = 1)
end

@testset "NCLSolve uses the initial parameters it is given" begin
  model = hs16()
  # The defaults of NCL.jl before #104.
  stats = NCLSolve(model; η_init = 10, ω_init = 10, verbose = false)
  @test stats.status == :first_order

  ncl = NCLModel(model)
  params = NCLParameterSet(ncl; η_init = 1.0e-2, ω_init = 1.0e-2, ρ_init = 1.0e+3)
  stats = NCLSolve(ncl; params, max_iter_NCL = 1, verbose = false)
  @test get_penalty_parameter(ncl) ≥ 1.0e+3

  # ρ never exceeds ρ_max, even when it starts there.
  ncl = NCLModel(model)
  NCLSolve(ncl; ρ_init = 1.0e+4, ρ_max = 1.0e+4, max_iter_NCL = 3, verbose = false)
  @test get_penalty_parameter(ncl) == 1.0e+4
end

@testset "Convergence requires feasibility of the original problem" begin
  # x0 violates x₁² + x₂² = 1 by 2.5e-3, below IPOPT's constr_viol_tol of 0.1, and the
  # objective is constant, so with the default ω = 10 IPOPT returns x0 with r = 0.
  model = ADNLPModel(x -> 0.0, [1.0, 0.05], x -> [x[1]^2 + x[2]^2], [1.0], [1.0])
  stats = NCLSolve(model; verbose = false)
  @test stats.status == :first_order
  @test stats.primal_feas ≤ 1.0e-6
  @test abs(sum(abs2, stats.solution) - 1) ≤ 1.0e-6
end

@testset "Convergence requires complementarity" begin
  # Projection of (1, 2) onto the unit disk. A subproblem solved to tolerance ω leaves
  # x inside the disk with y · (1 - ‖x‖²) of order ω, although ‖r‖ and the dual residual are tiny.
  model =
    ADNLPModel(x -> (x[1] - 1)^2 + (x[2] - 2)^2, [0.0, 0.0], x -> [x[1]^2 + x[2]^2], [-Inf], [1.0])
  stats = NCLSolve(model; verbose = false)
  @test stats.status == :first_order
  @test abs(stats.multipliers[1]) * (1 - sum(abs2, stats.solution)) ≤ 1.0e-6
  @test isapprox(stats.solution, [1.0, 2.0] / sqrt(5); atol = 1.0e-6)
end

@testset "Feasibility is relative to the size of the constraints" begin
  # HS84: IPOPT relaxes the bound 277200 of the third constraint by 1e-8 relative, and the
  # solution violates it by 2.8e-3 in absolute terms.
  a = [
    -24345,
    -8720288.849,
    150512.5253,
    -156.6950325,
    476470.3222,
    729482.8271,
    -145421.402,
    2931.1506,
    -40.427932,
    5106.192,
    15711.36,
    -155011.1084,
    4360.53352,
    12.9492344,
    10236.884,
    13176.786,
    -326669.5104,
    7390.68412,
    -27.8986976,
    16643.076,
    30988.146,
  ]
  f(x) = -a[1] - a[2] * x[1] - x[1] * (a[3] * x[2] + a[4] * x[3] + a[5] * x[4] + a[6] * x[5])
  g(x, k) = x[1] * (a[k] + a[k + 1] * x[2] + a[k + 2] * x[3] + a[k + 3] * x[4] + a[k + 4] * x[5])
  c(x) = [g(x, 7), g(x, 12), g(x, 17)]
  lvar = [0.0, 1.2, 20.0, 9.0, 6.5]
  uvar = [1000.0, 2.4, 60.0, 9.3, 7.0]
  model =
    ADNLPModel(f, [2.52, 2.0, 37.5, 9.25, 6.8], lvar, uvar, c, zeros(3), [2.94e5, 2.94e5, 2.772e5])
  stats = NCLSolve(model; verbose = false)
  @test stats.status == :first_order
  @test isapprox(stats.objective, -5280335.133; rtol = 1.0e-6)
end

@testset "Solve problem without variable bounds with IPOPT" begin
  # Neither x nor the residuals are bounded: projection of (1, 2) onto the unit disk.
  model =
    ADNLPModel(x -> (x[1] - 1)^2 + (x[2] - 2)^2, [0.0, 0.0], x -> [x[1]^2 + x[2]^2], [-Inf], [1.0])
  @test !has_bounds(model)
  stats = NCLSolve(model; verbose = false)
  @test stats.status == :first_order
  @test isapprox(stats.solution, [1.0, 2.0] / sqrt(5); atol = 1.0e-5)
end

# A subsolver that fails immediately and returns its initial point with zero primal and dual residuals.
mutable struct FailingSubSolver <: NCL.AbstractNCLSubSolver
  name::String
  stats::NCL.SolverCore.GenericExecutionStats
  mu_init::Float64
end

FailingSubSolver(ncl::NCLModel) =
  FailingSubSolver("failing", NCL.SolverCore.GenericExecutionStats(ncl), 0.1)

function (sub::FailingSubSolver)(ncl::NCLModel, outer_iter::Int, ω; x0 = get_x0(ncl), kwargs...)
  stats = sub.stats
  NCL.SolverCore.set_status!(stats, :exception)
  NCL.SolverCore.set_solution!(stats, copy(x0))
  NCL.SolverCore.set_primal_residual!(stats, 0.0)
  NCL.SolverCore.set_dual_residual!(stats, 0.0)
  NCL.SolverCore.set_iter!(stats, 0)
  return stats
end

@testset "Subsolver failure is not reported as convergence" begin
  ncl_model = NCLModel(hs16())
  stats =
    NCLSolve(ncl_model; subsolver = FailingSubSolver(ncl_model), max_iter_NCL = 2, verbose = false)
  @test stats.status != :first_order
end

@testset "primal_feas is the constraint violation at the solution" begin
  f(x) = (x[1] - 2)^2 + (x[2] - 1)^2
  c(x) = [x[1]^2 - x[2], x[1]^2 - x[2]]
  model = ADNLPModel(f, [0.0, 0.0], [-10.0, -10.0], [10.0, 10.0], c, [-Inf, -Inf], [0.0, 0.0])
  for max_iter_NCL in (1, 20)
    stats = NCLSolve(model; max_iter_NCL = max_iter_NCL, verbose = false)
    cx = cons(model, stats.solution)
    @test stats.primal_feas ≈ maximum(max.(cx .- model.meta.ucon, 0))
  end
end

@testset "dual_feas is the dual residual of the original problem" begin
  f(x) = (x[1] - 2)^2 + (x[2] - 1)^2
  c(x) = [x[1]^2 + x[2]^2]
  model = ADNLPModel(f, [0.0, 0.0], [-10.0, -10.0], [0.5, 10.0], c, [-Inf], [1.0])
  ncl = NCLModel(model)
  subsolver = IpoptNCLSubSolver(ncl)
  stats = NCLSolve(ncl; subsolver, verbose = false)
  sub = NCL.stats(subsolver)
  x, nx = stats.solution, get_nvar(model)
  z = sub.multipliers_L[1:nx] - sub.multipliers_U[1:nx]
  @test stats.dual_feas ≈ maximum(abs, grad(model, x) + jtprod(model, x, sub.multipliers) - z)
  @test stats.dual_feas ≤ 1.0e-6
end

@testset "Constraint multipliers follow the JSO sign convention" begin
  # Minimize ‖x - (2, 1)‖² subject to a constraint on ‖x‖², written in three equivalent ways.
  f(x) = (x[1] - 2)^2 + (x[2] - 1)^2
  lvar, uvar = [-10.0, -10.0], [10.0, 10.0]
  models = [
    ADNLPModel(f, [0.0, 0.0], lvar, uvar, x -> [x[1]^2 + x[2]^2], [-Inf], [1.0]),
    ADNLPModel(f, [0.0, 0.0], lvar, uvar, x -> [1 - x[1]^2 - x[2]^2], [0.0], [Inf]),
    ADNLPModel(
      x -> -f(x),
      [0.0, 0.0],
      lvar,
      uvar,
      x -> [x[1]^2 + x[2]^2],
      [-Inf],
      [1.0];
      minimize = false,
    ),
  ]
  for model in models
    stats = NCLSolve(model; verbose = false)
    ref = ipopt(model; print_level = 0)
    @test stats.status == :first_order
    @test isapprox(stats.multipliers, ref.multipliers, rtol = 1.0e-4)
  end
end

@testset "Declare infeasibility at max penalty" begin
  # x is fixed at 0, while x + r == 100 forces a persistent residual r = 100.
  f(x) = zero(eltype(x))
  x0 = [0.0]
  lvar = [0.0]
  uvar = [0.0]
  c(x) = [x[1]]
  lcon = [100.0]
  ucon = [100.0]
  infeas_model = ADNLPModel(f, x0, lvar, uvar, c, lcon, ucon; name = "infeasible-rho-max")

  ncl_model = NCLModel(infeas_model; resid_linear = false)
  stats = NCLSolve(ncl_model, verbose = false)

  @test stats.status == :infeasible
  @test get(stats.solver_specific, :internal_msg, nothing) == :Solve_Failed
  @test maximum(abs, get(stats.solver_specific, :residuals, [0.0])) > 1.0e-6
  # One subproblem for each ρ = 1e2, 1e3, …, 1e12, the last at ρ_max.
  @test stats.solver_specific[:outer_iter] == 11
end

using MadNLP

@testset "MadNLP solver available" begin
  model = hs16()
  ncl_model = NCLModel(model)
  sub = MadNLPNCLSubSolver(ncl_model)
  @test NCL.name(sub) == "MadNLP"
end

@testset "MadNLP solves one NCL problem" begin
  model = hs16()
  ncl_model = NCLModel(model)
  subsolver = MadNLPNCLSubSolver(ncl_model)
  stats = subsolver(ncl_model, 1, 1.0e-5)
  @test !NCL.failed(stats)
end

@testset "Simple solve with MadNLP" begin
  model = hs16()
  ncl_model = NCLModel(model)
  sub = MadNLPNCLSubSolver(ncl_model)
  stats = NCLSolve(ncl_model, subsolver = sub, verbose = false)
  @test stats.status == :first_order
end

@testset "Solve problem without variable bounds with MadNLP" begin
  model =
    ADNLPModel(x -> (x[1] - 1)^2 + (x[2] - 2)^2, [0.0, 0.0], x -> [x[1]^2 + x[2]^2], [-Inf], [1.0])
  ncl_model = NCLModel(model)
  sub = MadNLPNCLSubSolver(ncl_model)
  stats = NCLSolve(ncl_model, subsolver = sub, verbose = false)
  @test stats.status == :first_order
  @test isapprox(stats.solution, [1.0, 2.0] / sqrt(5); atol = 1.0e-4)
end

using AmplNLReader

@testset "Simple TAX problem with IPOPT" begin
  model = AmplModel(joinpath(@__DIR__, "..", "data", "tax1D.nl"))
  ncl_model = NCLModel(model)
  stats = NCLSolve(ncl_model, verbose = false)
  @test stats.status == :first_order
end

@testset "Simple TAX problem with MadNLP" begin
  model = AmplModel(joinpath(@__DIR__, "..", "data", "tax1D.nl"))
  ncl_model = NCLModel(model)
  sub = MadNLPNCLSubSolver(ncl_model)
  stats = NCLSolve(ncl_model, subsolver = sub, verbose = false)
  @test stats.status == :first_order
end

@testset "Simple MPEC with IPOPT" begin
  model = AmplModel(joinpath(@__DIR__, "..", "data", "simplempec.nl"))
  ncl_model = NCLModel(model)
  stats = NCLSolve(ncl_model, verbose = false)
  @test stats.status == :first_order
end

@testset "Simple MPEC with MadNLP" begin
  model = AmplModel(joinpath(@__DIR__, "..", "data", "simplempec.nl"))
  ncl_model = NCLModel(model)
  sub = MadNLPNCLSubSolver(ncl_model)
  stats = NCLSolve(ncl_model, subsolver = sub, verbose = false)
  @test stats.status == :first_order
end

using KNITRO

knitro_available = try
  # KNITRO.has_knitro() returns true even if there is no valid license, and seems fairly useless
  KNITRO.KN_new()
  true
catch
  false
end

if knitro_available
  @info "KNITRO is available. Running KNITRO tests."

  using NLPModelsKnitro

  @testset "KNITRO solver available" begin
    model = hs16()
    ncl_model = NCLModel(model)
    sub = KnitroNCLSubSolver(ncl_model)
    @test NCL.name(sub) == "KNITRO"
  end

  @testset "KNITRO solves one NCL problem" begin
    model = hs16()
    ncl_model = NCLModel(model)
    subsolver = KnitroNCLSubSolver(ncl_model)
    stats = subsolver(ncl_model, 1, 1.0e-5)
    @test !NCL.failed(stats)
  end

  @testset "Simple solve with KNITRO" begin
    model = hs16()
    ncl_model = NCLModel(model)
    sub = KnitroNCLSubSolver(ncl_model)
    stats = NCLSolve(ncl_model, subsolver = sub, verbose = false)
    @test stats.status == :first_order
  end

  @testset "Solve problem without variable bounds with KNITRO" begin
    model = ADNLPModel(
      x -> (x[1] - 1)^2 + (x[2] - 2)^2,
      [0.0, 0.0],
      x -> [x[1]^2 + x[2]^2],
      [-Inf],
      [1.0],
    )
    ncl_model = NCLModel(model)
    sub = KnitroNCLSubSolver(ncl_model)
    stats = NCLSolve(ncl_model, subsolver = sub, verbose = false)
    @test stats.status == :first_order
    @test isapprox(stats.solution, [1.0, 2.0] / sqrt(5); atol = 1.0e-5)
  end

  @testset "Simple TAX problem with KNITRO" begin
    model = AmplModel(joinpath(@__DIR__, "..", "data", "tax1D.nl"))
    ncl_model = NCLModel(model)
    sub = KnitroNCLSubSolver(ncl_model, linear_api = false)
    stats = NCLSolve(ncl_model, subsolver = sub, verbose = false)
    @test stats.status == :first_order
  end

  @testset "Simple MPEC with KNITRO" begin
    model = AmplModel(joinpath(@__DIR__, "..", "data", "simplempec.nl"))
    ncl_model = NCLModel(model)
    sub = KnitroNCLSubSolver(ncl_model, linear_api = false)
    stats = NCLSolve(ncl_model, subsolver = sub, verbose = false)
    @test stats.status == :first_order
  end
else
  @warn "KNITRO not available. Skipping KNITRO tests."
end
