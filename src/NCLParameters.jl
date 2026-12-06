export NCLParameterSet

const NCL_η_init = DefaultParameter(nlp -> eltype(nlp.meta.x0)(1.0e-2), "T(1.0e-2)")
const NCL_ω_init = DefaultParameter(nlp -> eltype(nlp.meta.x0)(1.0e-2), "T(1.0e-2)")
const NCL_ρ_init = DefaultParameter(nlp -> eltype(nlp.meta.x0)(100), "T(100)")
const NCL_ρ_max = DefaultParameter(nlp -> eltype(nlp.meta.x0)(1.0e+12), "T(1.0e+12)")
const NCL_τ_η = DefaultParameter(nlp -> eltype(nlp.meta.x0)(10), "T(10)")
const NCL_τ_ω = DefaultParameter(nlp -> eltype(nlp.meta.x0)(10), "T(10)")
const NCL_τ_ρ = DefaultParameter(nlp -> eltype(nlp.meta.x0)(10), "T(10)")

"""
    NCLParameterSet(nlp; η_init, ω_init, ρ_init, ρ_max, τ_η, τ_ω, τ_ρ)

Parameter set for [`NCLSolve`](@ref).
Each parameter has a domain, so the set can be tuned with tools built on SolverParameters.jl.

# Keyword arguments

- `η_init = $(NCL_η_init)`: initial primal feasibility tolerance on ‖r‖ (`η_init > 0`);
- `ω_init = $(NCL_ω_init)`: initial dual feasibility tolerance passed to the subsolver (`ω_init > 0`);
- `ρ_init = $(NCL_ρ_init)`: initial penalty parameter (`0 < ρ_init ≤ ρ_max`);
- `ρ_max = $(NCL_ρ_max)`: maximum penalty parameter;
- `τ_η = $(NCL_τ_η)`: factor by which η is decreased after a successful outer iteration (`τ_η > 1`);
- `τ_ω = $(NCL_τ_ω)`: factor by which ω is decreased after a successful outer iteration (`τ_ω > 1`);
- `τ_ρ = $(NCL_τ_ρ)`: factor by which ρ is increased after an unsuccessful outer iteration (`τ_ρ > 1`).

`η_init` and `ω_init` follow Algorithm NCL in Ma, Judd, Orban and Saunders (2018).
NCL.jl used to start both at 10; on CUTEst and the tax problems, 1e-2 needs about a third fewer
outer iterations without solving fewer problems (see #104).
"""
struct NCLParameterSet{T} <: AbstractParameterSet
  η_init::Parameter{T, RealInterval{T}}
  ω_init::Parameter{T, RealInterval{T}}
  ρ_init::Parameter{T, RealInterval{T}}
  ρ_max::Parameter{T, RealInterval{T}}
  τ_η::Parameter{T, RealInterval{T}}
  τ_ω::Parameter{T, RealInterval{T}}
  τ_ρ::Parameter{T, RealInterval{T}}
end

function NCLParameterSet(
  nlp::AbstractNLPModel{T};
  η_init::Real = get(NCL_η_init, nlp),
  ω_init::Real = get(NCL_ω_init, nlp),
  ρ_init::Real = get(NCL_ρ_init, nlp),
  ρ_max::Real = get(NCL_ρ_max, nlp),
  τ_η::Real = get(NCL_τ_η, nlp),
  τ_ω::Real = get(NCL_τ_ω, nlp),
  τ_ρ::Real = get(NCL_τ_ρ, nlp),
) where {T}
  @assert η_init > 0 "η_init must satisfy η_init > 0"
  @assert ω_init > 0 "ω_init must satisfy ω_init > 0"
  @assert 0 < ρ_init ≤ ρ_max "ρ_init and ρ_max must satisfy 0 < ρ_init ≤ ρ_max"
  @assert τ_η > 1 "τ_η must satisfy τ_η > 1"
  @assert τ_ω > 1 "τ_ω must satisfy τ_ω > 1"
  @assert τ_ρ > 1 "τ_ρ must satisfy τ_ρ > 1"

  positive = RealInterval(zero(T), T(Inf), lower_open = true, upper_open = true)
  above_one = RealInterval(one(T), T(Inf), lower_open = true, upper_open = true)
  NCLParameterSet{T}(
    Parameter(T(η_init), positive),
    Parameter(T(ω_init), positive),
    Parameter(T(ρ_init), positive),
    Parameter(T(ρ_max), positive),
    Parameter(T(τ_η), above_one),
    Parameter(T(τ_ω), above_one),
    Parameter(T(τ_ρ), above_one),
  )
end
