# Changing a parameter

Parameter studies, continuation and finite differences in a parameter all need the same flow
at a sequence of parameter values. [`set_param!`](@ref) changes the parameter of an existing
[`Flow`](@ref) in place, so the flow, its buffers and any FFT plans or other work arrays held
by its terms are built only once.

## The hook

`set_param!(ϕ, p)` calls `set_param!(term, p)` on every term the flow was built from: each
explicit term `g`, each linear term `A`, and each component of a [`Coupled`](@ref) term. You
define the method for the types of your own terms; it mutates the term and returns it.

```julia
mutable struct Lorenz
    ρ::Float64
end
function (eq::Lorenz)(t, u, dudt)
    x, y, z = u
    dudt[1] = 10*(y - x)
    dudt[2] = eq.ρ*x - y - x*z
    dudt[3] = -8/3*z + x*y
    return dudt
end
Flows.set_param!(eq::Lorenz, ρ) = (eq.ρ = ρ; eq)

ϕ = flow(Lorenz(28.0), RK4(zeros(3)), TimeStepConstant(1e-3))
set_param!(ϕ, 24.0)            # ϕ now integrates the Lorenz equations at ρ = 24
```

After the terms are updated, `set_param!` clears any coefficients the scheme has computed from
the old operators (those of [`ETDRK4`](@ref) and [`ETDRK2`](@ref)), so the next step uses the
new ones. Data already recorded at the old parameter, in a storage, a stage cache or a
monitor, is not touched.

## Every term needs a method

A term without a method makes `set_param!` throw an `ArgumentError` that names its type. This
applies also to terms that do not depend on the parameter, such as a quadrature: give them a
no-op method, so that no term can keep an old parameter unnoticed.

```julia
Flows.set_param!(q::MyQuadrature, p) = q
```

A missing linear part, `nothing`, is skipped.

## Closures

Equation packages often return their terms as closures, for example a `splitexim(eq)` that
returns a function calling `eq`. A closure is a type of its own, but `set_param!` reaches the
variables it captured: it calls `set_param!` on each of them that has a method (looking inside
captured closures and boxed variables), so a method for the equation is enough. It throws if
the closure captured nothing that has a method, such as a closure that captured only a number.

Two cases need care:

- A closure that captures both an equation and a bare parameter value, such as a
  `Re::Float64`, has its equation updated and keeps the old value.
- A closure written at global scope captures no variables: the global variables it uses are
  not captured, so `set_param!` cannot reach them.

For these, wrap the term in a [`ParamTerm`](@ref), which behaves as the term and passes
`set_param!` on to a target of your choice:

```julia
FN, FL = splitexim(eq)
ϕ = flow(ParamTerm(FN, eq), ParamTerm(FL, eq), CB3R2R3e(x), TimeStepConstant(Δt))
```

Neither the closure forwarding nor the wrapper costs anything in a time step: the forwarding
runs only when `set_param!` is called, and the wrapper's call is inlined.
