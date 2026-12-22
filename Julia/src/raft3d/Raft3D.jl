"""
Untethered finite-width flexible raft on water, elliptical planform (a disc for a = b).

Spectral Galerkin formulation in horizontal wavenumber space: the pressure under the raft is expanded in
a basis whose Fourier transforms are closed-form Bessel expressions, the water enters through the symbol
`Lambda(k; omega, U)`, and the plate is a Kirchhoff plate with free edge.
"""
module Raft3D

using LinearAlgebra
using Statistics
using QuadGK
using SpecialFunctions

export Params

"""Geometry, material, fluid and motor parameters (SI units)."""
Base.@kwdef struct Params
    a::Float64 = 0.025            # semi-axis along the direction of travel
    b::Float64 = 0.025            # semi-axis across it
    H::Float64 = 5e-3             # water depth
    rho::Float64 = 1000.0
    nu::Float64 = 1e-6
    sigma::Float64 = 0.0722
    g::Float64 = 9.81
    D::Float64 = 1e3              # plate bending rigidity
    nu_p::Float64 = 0.3           # plate Poisson ratio
    mu::Float64 = 0.1             # plate mass per area
    tau::Float64 = 0.0            # Kelvin-Voigt time
    m_p::Float64 = 0.13e-3        # motor eccentric mass
    r_e::Float64 = 2.5e-3         # eccentric radius
    h_m::Float64 = 0.0            # motor height above the midplane; not measured for the SurferBot
    x_m::Float64 = -0.006         # motor position along the axis
    omega::Float64 = 2pi * 80
    alpha_f::Float64 = 1.0        # friction factor
    motor::Symbol = :point        # :point or :line (spread across the width)
    load::Symbol = :motor         # :motor or :uniform_pressure (T3D-5)
    p0::Float64 = 1.0
    basis::Symbol = :standard
    m_p_scale::Float64 = 1.0
    tangential_load::Bool = true
end

capillary_length(p::Params) = sqrt(p.sigma / (p.rho * p.g))

include("statics.jl")
include("plate.jl")
include("water.jl")
include("solve.jl")
include("sources.jl")

end # module
