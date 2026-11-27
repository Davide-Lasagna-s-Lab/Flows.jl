# Mutate the parameter of a flow propagator and its underlying system.

"""
    set_param!(term, p) -> term

Set the parameter of `term` to `p` by mutating it, and return it. This is the hook through
which a [`Flow`](@ref) changes parameter without being rebuilt: `set_param!(ϕ::Flow, p)` calls
`set_param!` on every term the flow was built from, that is each explicit term `g`, each
linear term `A` and each component of a [`Coupled`](@ref) term, and then clears any coefficients
the integration scheme has cached from the old operators.

Define a method for each type of term in your equations:

```julia
mutable struct Lorenz
    ρ::Float64
end
(eq::Lorenz)(t, u, dudt) = ...

Flows.set_param!(eq::Lorenz, ρ) = (eq.ρ = ρ; eq)
```

A term that does not depend on the parameter still needs a method, a no-op returning the
term, so that no term keeps an old parameter unnoticed: without a method, `set_param!` throws
an `ArgumentError` naming the type. A missing linear part, `nothing`, is skipped.

A closure, such as the explicit term returned by an equation package's `splitexim`, is a type
of its own. `set_param!` reaches the variables it captured: it calls `set_param!` on each of
them that has a method of its own (looking inside closures it captured), and throws if none
has. A closure that captures both an equation and a bare parameter value, such as `Re::Float64`,
therefore updates the equation and keeps the old value. Wrap such a term in a
[`ParamTerm`](@ref), or make it a callable struct with its own method.
"""
set_param!(term, p) =
    throw(ArgumentError("Flows.set_param! has no method for a term of type $(typeof(term)); " *
                        "define Flows.set_param!(::T, p) for it, returning the term, as a " *
                        "no-op if the term does not depend on the parameter"))

set_param!(::Nothing, p) = nothing

set_param!(c::Coupled, p) = (foreach(x -> set_param!(x, p), c.args); c)

function set_param!(sys::System, p)
    set_param!(sys.g, p)
    set_param!(sys.A, p)

    return sys
end

function set_param!(ϕ::Flow, p)
    set_param!(ϕ.sys, p)
    _reset_operator_cache!(ϕ.meth)
    return ϕ
end

# Coefficients a scheme has computed from the operators of the system. Only the exponential
# schemes keep any; they are recomputed at the next step.
_reset_operator_cache!(::AbstractMethod) = nothing
_reset_operator_cache!(m::Union{ETDRK4, ETDRK2}) = (m.Δt[] = NaN; nothing)

# ---------------------------------------------------------------------------- #
# Closures

# whether `x` has a method of `set_param!` other than the generic fallback and the method for
# closures
_has_own_method(x, p) =
    which(set_param!, Tuple{typeof(x), typeof(p)}).sig ∉
        (Tuple{typeof(set_param!), Any, Any}, Tuple{typeof(set_param!), Function, Any})

# the captured variables of the closure `f` that have a method of their own, looking inside
# boxed variables and captured closures; `seen` guards against recursive local functions
function _captured_targets!(out, f, p, seen)
    f in seen && return out
    push!(seen, f)
    for i in 1:fieldcount(typeof(f))
        isdefined(f, i) || continue
        v = getfield(f, i)
        if v isa Core.Box
            isdefined(v, :contents) || continue
            v = v.contents
        end
        if v === nothing
            continue
        elseif _has_own_method(v, p)
            push!(out, v)
        elseif v isa Function && fieldcount(typeof(v)) > 0
            _captured_targets!(out, v, p, seen)
        end
    end
    return out
end

function set_param!(f::Function, p)
    fieldcount(typeof(f)) > 0 ||
        throw(ArgumentError("Flows.set_param! has no method for the function $f, which " *
                            "captures no variables (the global variables a function uses are " *
                            "not captured); define Flows.set_param!(::typeof($f), p) for it, " *
                            "returning it, as a no-op if it does not depend on the parameter, " *
                            "or wrap it in a Flows.ParamTerm"))
    targets = _captured_targets!(Any[], f, p, Base.IdSet{Any}())
    isempty(targets) &&
        throw(ArgumentError("Flows.set_param! found nothing to update in the closure of type " *
                            "$(typeof(f)): none of its captured variables " *
                            "($(join(fieldnames(typeof(f)), ", "))) has a method of " *
                            "Flows.set_param!. Wrap it in a Flows.ParamTerm, or give it a " *
                            "method, as a no-op if it does not depend on the parameter"))
    foreach(x -> set_param!(x, p), targets)
    return f
end

# ---------------------------------------------------------------------------- #
# Explicit wrapper

"""
    ParamTerm(term, target)

A term of a [`Flow`](@ref) that behaves as `term` and whose parameter is set by setting that
of `target`: `set_param!(w, p)` calls `set_param!(target, p)`. Use it for a term, typically a
closure, whose parameter `set_param!` cannot reach by itself, for example

```julia
FN, FL = splitexim(eq)
ϕ = flow(ParamTerm(FN, eq), ParamTerm(FL, eq), CB3R2R3e(x), TimeStepConstant(Δt))
```

Calls are forwarded to `term`, and so are `mul!`, [`ImcA!`](@ref), `ImcA_mul!`,
[`etdrk4_coeffs`](@ref) and [`etdrk2_coeffs`](@ref), so a `ParamTerm` can wrap a linear term
as well as an explicit one. Code that dispatches on the type of `term`, or reads its fields,
sees the wrapper instead.
"""
struct ParamTerm{T, G} <: Function
      term::T
    target::G
end

@inline (w::ParamTerm)(args...) = w.term(args...)

set_param!(w::ParamTerm, p) = (set_param!(w.target, p); w)

LinearAlgebra.mul!(out, w::ParamTerm, z) = mul!(out, w.term, z)
ImcA!(w::ParamTerm, c::Real, y, z) = ImcA!(w.term, c, y, z)
ImcA_mul!(w::ParamTerm, c::Real, y, z) = ImcA_mul!(w.term, c, y, z)
etdrk4_coeffs(w::ParamTerm, Δt::Real) = etdrk4_coeffs(w.term, Δt)
etdrk2_coeffs(w::ParamTerm, Δt::Real) = etdrk2_coeffs(w.term, Δt)
