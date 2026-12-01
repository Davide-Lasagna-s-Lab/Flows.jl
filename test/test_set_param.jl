import LinearAlgebra: Diagonal, mul!

# Lorenz equations with the parameter ρ, and their tangent
mutable struct LorenzRho
    ρ::Float64
end
function (eq::LorenzRho)(t, u, dudt)
    x, y, z = u
    dudt[1] = 10*(y - x)
    dudt[2] = eq.ρ*x - y - x*z
    dudt[3] = -8/3*z + x*y
    return dudt
end
Flows.set_param!(eq::LorenzRho, ρ) = (eq.ρ = ρ; eq)

mutable struct LorenzRhoTan
    ρ::Float64
end
function (eq::LorenzRhoTan)(t, u, dudt, v, dvdt)
    x, y, z = u
    dvdt[1] = 10*(v[2] - v[1])
    dvdt[2] = (eq.ρ - z)*v[1] - v[2] - x*v[3]
    dvdt[3] = y*v[1] + x*v[2] - 8/3*v[3]
    return dvdt
end
Flows.set_param!(eq::LorenzRhoTan, ρ) = (eq.ρ = ρ; eq)

# a quadrature of x², which does not depend on the parameter
struct QuadX2 end
(::QuadX2)(t, u, dudt, v, dvdt, q, dqdt) = (dqdt[1] = u[1]^2; dqdt)
Flows.set_param!(q::QuadX2, p) = q

# the same quadrature, without a method of set_param!
struct QuadNoMethod end
(::QuadNoMethod)(t, u, dudt, v, dvdt, q, dqdt) = (dqdt[1] = u[1]^2; dqdt)

# a diagonal linear operator scaled by the parameter μ
mutable struct ScaledDiag
    μ::Float64
    d::Vector{Float64}
end
_diag(A::ScaledDiag) = Diagonal(A.μ .* A.d)
mul!(out, A::ScaledDiag, z) = mul!(out, _diag(A), z)
Flows.ImcA!(A::ScaledDiag, c::Real, y, z) = ImcA!(_diag(A), c, y, z)
Flows.etdrk4_coeffs(A::ScaledDiag, Δt::Real) = etdrk4_coeffs(_diag(A), Δt)
Flows.etdrk2_coeffs(A::ScaledDiag, Δt::Real) = etdrk2_coeffs(_diag(A), Δt)
Flows.set_param!(A::ScaledDiag, μ) = (A.μ = μ; A)

# a nonlinear term that does not depend on the parameter
struct SinTerm end
(::SinTerm)(t, u, dudt) = (dudt .= sin.(u) .+ 0.3 .* circshift(u, 1); dudt)
Flows.set_param!(g::SinTerm, p) = g

_named_rhs!(t, u, dudt) = (dudt .= -u; dudt)

const _d  = [-1.0, -10.0, -50.0, -300.0]
const _u₀ = [1.0, -0.5, 0.3, 0.8]

@testset "set_param! explicit and coupled flows  " begin
    x₀ = [1.0, 2.0, 25.0]
    ϕ  = flow(LorenzRho(28.0), RK4(zeros(3)), TimeStepConstant(1e-3))
    @test set_param!(ϕ, 25.0) === ϕ
    ref = flow(LorenzRho(25.0), RK4(zeros(3)), TimeStepConstant(1e-3))
    @test ϕ(copy(x₀), (0, 1)) == ref(copy(x₀), (0, 1))

    # coupled, with a quadrature and missing linear parts
    lin(ρ, q) = flow(couple(LorenzRho(ρ), LorenzRhoTan(ρ), q),
                     RK4(couple(zeros(3), zeros(3), zeros(1))), TimeStepConstant(1e-3))
    z₀() = couple(copy(x₀), [1.0, 0.0, 0.0], [0.0])
    @test_throws "Flows.set_param! has no method for a term of type QuadNoMethod" set_param!(lin(28.0, QuadNoMethod()), 25.0)
    ψ = set_param!(lin(28.0, QuadX2()), 25.0)
    a, b = ψ(z₀(), (0, 1)), lin(25.0, QuadX2())(z₀(), (0, 1))
    @test all(a[i] == b[i] for i in 1:3)

    # a named function has no method
    @test_throws "Flows.set_param! has no method for the function _named_rhs!" set_param!(
        flow(_named_rhs!, RK4(zeros(3)), TimeStepConstant(1e-3)), 1.0)
end

@testset "set_param! IMEX and exponential flows  " begin
    for meth in (CB3R2R3e, ETDRK4, ETDRK2)
        ϕ = flow(SinTerm(), ScaledDiag(1.0, _d), meth(zeros(4)), TimeStepConstant(0.25))
        ϕ(copy(_u₀), (0, 1))           # fills any cached coefficients at μ = 1
        set_param!(ϕ, 0.5)
        ref = flow(SinTerm(), ScaledDiag(0.5, _d), meth(zeros(4)), TimeStepConstant(0.25))
        @test ϕ(copy(_u₀), (0, 1)) == ref(copy(_u₀), (0, 1))
    end

    # the exponential schemes cache coefficients computed from the operator, which setting the
    # parameter of the system alone leaves stale (with a step that is exact in binary, so that
    # every step has the same length and the coefficients are not recomputed for that reason)
    ϕ = flow(SinTerm(), ScaledDiag(1.0, _d), ETDRK4(zeros(4)), TimeStepConstant(0.25))
    ϕ(copy(_u₀), (0, 1))
    set_param!(ϕ.sys, 0.5)
    ref = flow(SinTerm(), ScaledDiag(0.5, _d), ETDRK4(zeros(4)), TimeStepConstant(0.25))
    @test ϕ(copy(_u₀), (0, 1)) != ref(copy(_u₀), (0, 1))
end

@testset "set_param! closures                     " begin
    x₀ = [1.0, 2.0, 25.0]
    ref = flow(LorenzRho(25.0), RK4(zeros(3)), TimeStepConstant(1e-3))(copy(x₀), (0, 1))

    # a closure that captures the equation, as a `splitexim` wrapper does
    eq = LorenzRho(28.0)
    g  = (t, u, dudt) -> eq(t, u, dudt)
    ϕ  = set_param!(flow(g, RK4(zeros(3)), TimeStepConstant(1e-3)), 25.0)
    @test eq.ρ == 25.0
    @test ϕ(copy(x₀), (0, 1)) == ref

    # a closure that captures only a number has nothing to update
    ρ₀ = 28.0
    h  = (t, u, dudt) -> (dudt .= ρ₀ .* u; dudt)
    @test_throws "Flows.set_param! found nothing to update in the closure" set_param!(
        flow(h, RK4(zeros(3)), TimeStepConstant(1e-3)), 25.0)

    # a captured variable that is reassigned is held in a box
    eqb = LorenzRho(1.0)
    eqb = LorenzRho(28.0)
    gb  = (t, u, dudt) -> eqb(t, u, dudt)
    @test getfield(gb, 1) isa Core.Box
    set_param!(gb, 25.0)
    @test eqb.ρ == 25.0

    # a recursive local function captures itself
    eqr = LorenzRho(28.0)
    function rec(t, u, dudt, k=1)
        k == 0 && return dudt
        eqr(t, u, dudt)
        return rec(t, u, dudt, k - 1)
    end
    set_param!(rec, 25.0)
    @test eqr.ρ == 25.0
end

@testset "ParamTerm                               " begin
    # a closure capturing the equation and a bare parameter value, reached through the wrapper
    for meth in (CB3R2R3e, ETDRK4)
        A  = ScaledDiag(1.0, _d)
        s₀ = 0.3
        g  = (t, u, dudt) -> (dudt .= sin.(u) .+ s₀ .* circshift(u, 1); dudt)
        ϕ  = flow(ParamTerm(g, SinTerm()), ParamTerm(A, A), meth(zeros(4)), TimeStepConstant(0.01))
        set_param!(ϕ, 0.5)
        @test A.μ == 0.5
        ref = flow(SinTerm(), ScaledDiag(0.5, _d), meth(zeros(4)), TimeStepConstant(0.01))
        @test ϕ(copy(_u₀), (0, 1)) == ref(copy(_u₀), (0, 1))
    end

    # the wrapper allocates nothing beyond what the wrapped terms do
    plain   = flow(SinTerm(), ScaledDiag(1.0, _d), CB3R2R3e(zeros(4)), TimeStepConstant(0.01))
    wrapped = flow(ParamTerm(SinTerm(), SinTerm()), ParamTerm(ScaledDiag(1.0, _d), nothing),
                   CB3R2R3e(zeros(4)), TimeStepConstant(0.01))
    fun(ϕ, x, span) = @allocated ϕ(x, span)
    fun(plain, copy(_u₀), (0, 1)); fun(wrapped, copy(_u₀), (0, 1))
    @test fun(wrapped, copy(_u₀), (0, 1)) == fun(plain, copy(_u₀), (0, 1))
end
