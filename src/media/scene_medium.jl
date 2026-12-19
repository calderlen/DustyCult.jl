"""
A named projected screen or 3D volume coupled to material microphysics
and an arbitrary motion or frame attachment.

`motion` is deliberately unconstrained: the dynamics layer owns how a world
coordinate is transformed into this medium's local frame. `temperature` and
`emission_scale` may be constants or callables accepting `(time, state)` (or
just `time`). Set `gravity`, `equilibrium` and `sublimation` independently
for each projected or volumetric medium. Equilibrium supplies a local
temperature in place of the optional prescribed temperature.
"""
struct SceneMedium{F<:AbstractDensityField,M<:AbstractMaterial,MO,TT,TE,G,E,S}
    id::Symbol
    field::F
    material::M
    motion::MO
    temperature::TT
    emission_scale::TE
    gravity::G
    equilibrium::E
    sublimation::S

    function SceneMedium(
        id,
        field::F,
        material::M,
        motion::MO,
        temperature::TT,
        emission_scale::TE,
        gravity::G=nothing,
        equilibrium::E=nothing,
        sublimation::S=nothing,
    ) where {F<:AbstractDensityField,M<:AbstractMaterial,MO,TT,TE,G,E,S}
        identifier = Symbol(id)
        isempty(String(identifier)) && throw(ArgumentError("a scene medium requires a non-empty id"))
        gravity isa Union{Nothing,GravityConstraint} || throw(ArgumentError("expected a GravityConstraint"))
        equilibrium isa Union{Nothing,RadiativeEquilibrium,SpectralEquilibrium} ||
            throw(ArgumentError("expected RadiativeEquilibrium or SpectralEquilibrium"))
        sublimation isa Union{Nothing,DustSublimation} || throw(ArgumentError("expected DustSublimation"))
        equilibrium !== nothing && temperature !== nothing &&
            throw(ArgumentError("choose either radiative equilibrium or a prescribed temperature"))
        sublimation !== nothing && temperature === nothing && equilibrium === nothing &&
            throw(ArgumentError("sublimation needs equilibrium or a prescribed temperature"))
        _check_gravity(field, gravity, identifier)
        if temperature isa Number
            isfinite(temperature) && temperature > 0 ||
                throw(ArgumentError("medium temperature must be finite and positive"))
        elseif temperature !== nothing
            _medium_require_callable_property(temperature, "temperature")
        end
        if emission_scale isa Number
            isfinite(emission_scale) && emission_scale >= 0 ||
                throw(ArgumentError("medium emission_scale must be finite and non-negative"))
            emission_scale > 0 && temperature === nothing && equilibrium === nothing &&
                throw(ArgumentError("a positive medium emission_scale requires a temperature"))
        else
            _medium_require_callable_property(emission_scale, "emission_scale")
        end
        new{F,M,MO,TT,TE,G,E,S}(identifier, field, material, motion, temperature, emission_scale,
                               gravity, equilibrium, sublimation)
    end
end

SceneMedium(
    id,
    field::AbstractDensityField,
    material::AbstractMaterial;
    motion=nothing,
    temperature=nothing,
    emission_scale=0.0,
    gravity=nothing,
    equilibrium=nothing,
    sublimation=nothing,
) = SceneMedium(id, field, material, motion, temperature, emission_scale, gravity, equilibrium,
                sublimation isa Real ? DustSublimation(sublimation) : sublimation)

"""Return the medium's declared gravity limits, nominal extent and compatibility."""
gravity_report(m::SceneMedium) = m.gravity === nothing ? nothing : _gravity_report(m.field,m.gravity)

_gravity_allowed(m::SceneMedium) =
    m.gravity === nothing || m.gravity.mode !== :reject || gravity_report(m).fits

"""Resolved direct-beam interaction with one scene medium at one ray coordinate."""
struct MediumInteraction{TC,TA,TS,TT,TB,TR}
    column_density::TC
    absorption_depth::TA
    scattering_depth::TS
    total_depth::TT
    transmission::TB
    thermal_weight::TR
end

"""
Evaluate a medium's local projected column. Volumes give the full face-on
column here. These medium helpers describe the unmodified input profile.
Use `scene_column_density` for the surviving column with the actual pose
and emitting point, or `ray_column_density` for arbitrary raw local rays.
"""
medium_column_density(medium::SceneMedium, local_x, local_y, t=0.0) =
    projected_column_density(medium.field, local_x, local_y, t)

"""Evaluate a prescribed temperature. For local equilibrium use `dust_conditions`."""
medium_temperature(medium::SceneMedium, t=0.0, state=nothing) =
    _evaluate_medium_property(medium.temperature, t, state)

"""Evaluate a constant or time-dependent thermal-emission scale."""
function medium_emission_scale(medium::SceneMedium, t=0.0, state=nothing)
    scale = _evaluate_medium_property(medium.emission_scale, t, state)
    scale === nothing || (isfinite(scale) && scale >= 0) ||
        throw(ArgumentError("evaluated medium emission_scale must be finite and non-negative"))
    scale
end

medium_absorption_depth(medium::SceneMedium, local_x, local_y, wavelength, t=0.0) =
    medium_column_density(medium, local_x, local_y, t) *
    absorption_opacity(medium.material, wavelength)

medium_scattering_depth(medium::SceneMedium, local_x, local_y, wavelength, t=0.0) =
    medium_column_density(medium, local_x, local_y, t) *
    scattering_opacity(medium.material, wavelength)

medium_extinction_depth(medium::SceneMedium, local_x, local_y, wavelength, t=0.0) =
    medium_column_density(medium, local_x, local_y, t) *
    extinction_opacity(medium.material, wavelength)

medium_transmission(medium::SceneMedium, local_x, local_y, wavelength, t=0.0) =
    exp(-medium_extinction_depth(medium, local_x, local_y, wavelength, t))

"""
Dimensionless LTE slab-emission weight,
`emission_scale * (1 - exp(-tau_abs))`. The transfer renderer multiplies this
by its selected source function (for example, a Planck spectrum at
`medium_temperature`).
"""
function medium_thermal_weight(medium::SceneMedium, local_x, local_y, wavelength, t=0.0, state=nothing)
    scale = medium_emission_scale(medium, t, state)
    scale === nothing && return zero(local_x + local_y + wavelength)
    _thermal_weight(scale, medium_absorption_depth(medium, local_x, local_y, wavelength, t))
end

_thermal_weight(scale, absorption_depth) = scale * (-expm1(-absorption_depth))

"""Return all direct-beam and thermal-weight primitives for one medium ray."""
function medium_interaction(medium::SceneMedium, local_x, local_y, wavelength, t=0.0, state=nothing)
    column = medium_column_density(medium, local_x, local_y, t)
    absorption_depth = column * absorption_opacity(medium.material, wavelength)
    scattering_depth = column * scattering_opacity(medium.material, wavelength)
    total_depth = absorption_depth + scattering_depth
    transmission = exp(-total_depth)
    scale = medium_emission_scale(medium, t, state)
    thermal_weight = scale === nothing ? zero(transmission) : _thermal_weight(scale, absorption_depth)
    MediumInteraction(
        column,
        absorption_depth,
        scattering_depth,
        total_depth,
        transmission,
        thermal_weight,
    )
end

"""The material phase function associated with one scene medium."""
medium_phase_function(medium::SceneMedium, cos_scattering_angle, wavelength) =
    phase_function(medium.material, cos_scattering_angle, wavelength)

_evaluate_medium_property(::Nothing, t, state) = nothing
_evaluate_medium_property(value::Number, t, state) = value

function _evaluate_medium_property(property, t, state)
    if applicable(property, t, state)
        property(t, state)
    elseif applicable(property, t)
        property(t)
    else
        throw(ArgumentError("time-dependent medium property must accept (time, state) or time"))
    end
end

function _medium_require_callable_property(property, name)
    (applicable(property, 0.0, nothing) || applicable(property, 0.0)) ||
        throw(ArgumentError("medium $name must be a number, nothing, or a callable accepting time"))
    nothing
end
