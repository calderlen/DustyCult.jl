"""A projected column or volumetric density in a medium's local frame."""
abstract type AbstractDensityField end

"""
    DustyCult.projected_column_density(field, x, y, t=0)

Evaluate the projected column at local sky-plane coordinates and time `t`.
"""
projected_column_density(field::AbstractDensityField, x, y) =
    projected_column_density(field, x, y, 0.0)

"""
An asymmetric generalized Gaussian with independent scales on either side.
Both axes use `exp(-abs(distance / scale)^shape_exponent / 2)`. The default
exponent 2 gives a Gaussian, 1 gives exponential wings, and larger exponents
flatten the center. The scales are standard deviations only at exponent 2.
"""
struct AsymmetricGaussianDensity{T} <: AbstractDensityField
    peak_column::T
    sigma_positive::T
    sigma_negative::T
    sigma_cross::T
    angle::T
    shape_exponent::T

    function AsymmetricGaussianDensity(
        peak_column, sigma_positive, sigma_negative, sigma_cross, angle, shape_exponent=2,
    )
        values = promote(peak_column, sigma_positive, sigma_negative, sigma_cross, angle, shape_exponent)
        _density_require_nonnegative(values[1], "Gaussian peak column")
        _density_require_positive(values[2], "positive-side Gaussian scale")
        _density_require_positive(values[3], "negative-side Gaussian scale")
        _density_require_positive(values[4], "cross-stream Gaussian scale")
        _density_require_finite(values[5], "Gaussian angle")
        _density_require_positive(values[6], "Gaussian shape exponent")
        new{typeof(values[1])}(values...)
    end
end

AsymmetricGaussianDensity(;
    peak_column=1.0,
    sigma_positive=0.25,
    sigma_negative=0.25,
    sigma_cross=0.25,
    angle=0.0,
    shape_exponent=2,
) = AsymmetricGaussianDensity(peak_column, sigma_positive, sigma_negative, sigma_cross, angle, shape_exponent)

# Use a symmetric zero tangent on the axes, including when fitting the exponent.
function _gaussian_power(z, p)
    !(p isa ForwardDiff.Dual) && p == 2 && return z^2
    iszero(_scene_primal_value(z)) && return zero(z + p)
    abs(z)^p
end

function projected_column_density(field::AsymmetricGaussianDensity, x, y, t)
    along, across = _rotated_coordinates(x, y, field.angle)
    sigma_along = ifelse(along >= 0, field.sigma_positive, field.sigma_negative)
    p = field.shape_exponent
    field.peak_column * exp(-0.5 * (
        _gaussian_power(along / sigma_along, p) + _gaussian_power(across / field.sigma_cross, p)
    ))
end

"""
A dust curtain with one or two logistic edges. Set either position to
`nothing` for a single edge. Ingress fills the positive side of the local
normal, egress the negative side. Both boundaries bend by the same
`curvature * across^2` and rotate together about the local origin.

`column` is the plateau scale before the tapers overlap. Use `BoundedDensity`
to limit the transverse extent.
"""
struct FiniteDustCurtainDensity{T,I,E} <: AbstractDensityField
    column::T
    ingress_position::I
    egress_position::E
    ingress_softness::T
    egress_softness::T
    angle::T
    curvature::T
    rotation_rate::T
    reference_time::T

    function FiniteDustCurtainDensity(
        column, ingress_position, egress_position, ingress_softness, egress_softness,
        angle, curvature=0, rotation_rate=0, reference_time=0,
    )
        _density_require_nonnegative(column, "curtain column")
        ingress_position === nothing && egress_position === nothing &&
            throw(ArgumentError("a curtain needs at least one edge"))
        ingress_position === nothing || _density_require_finite(ingress_position, "curtain ingress position")
        egress_position === nothing || _density_require_finite(egress_position, "curtain egress position")
        if ingress_position !== nothing && egress_position !== nothing
            ingress_position < egress_position || throw(ArgumentError("curtain ingress must precede egress"))
        end
        _density_require_positive(ingress_softness, "curtain ingress softness")
        _density_require_positive(egress_softness, "curtain egress softness")
        all(isfinite, (angle, curvature, rotation_rate, reference_time)) ||
            throw(ArgumentError("curtain orientation, curvature, rotation rate and epoch must be finite"))
        values = promote(ingress_softness, egress_softness, angle, curvature, rotation_rate, reference_time)
        T = promote_type(typeof(column), typeof(values[1]))
        new{T,typeof(ingress_position),typeof(egress_position)}(
            column, ingress_position, egress_position, values...,
        )
    end
end

FiniteDustCurtainDensity(;
    column=1.0,
    ingress_position=-0.5,
    egress_position=0.5,
    ingress_softness=0.05,
    egress_softness=0.05,
    angle=0.0,
    curvature=0.0,
    rotation_rate=0.0,
    reference_time=0.0,
) = FiniteDustCurtainDensity(
    column, ingress_position, egress_position, ingress_softness, egress_softness,
    angle, curvature, rotation_rate, reference_time,
)

function projected_column_density(field::FiniteDustCurtainDensity, x, y, t)
    angle = field.angle + field.rotation_rate * (t - field.reference_time)
    along, across = _rotated_coordinates(x, y, angle)
    bend = field.curvature * across^2
    left, right = field.ingress_position, field.egress_position
    enter = left === nothing ? one(along) : _logistic((along - (left + bend)) / field.ingress_softness)
    leave = right === nothing ? one(along) : _logistic(((right + bend) - along) / field.egress_softness)
    field.column * enter * leave
end

"""A one-sided exponential tail with a Gaussian transverse cross-section."""
struct ExponentialTailDensity{T} <: AbstractDensityField
    peak_column::T
    scale_length::T
    transverse_width::T
    angle::T
    head_softness::T
    direction::Int

    function ExponentialTailDensity(peak_column, scale_length, transverse_width, angle, head_softness, direction::Integer)
        values = promote(peak_column, scale_length, transverse_width, angle, head_softness)
        _density_require_nonnegative(values[1], "tail peak column")
        _density_require_positive(values[2], "tail scale length")
        _density_require_positive(values[3], "tail transverse width")
        _density_require_finite(values[4], "tail angle")
        _density_require_positive(values[5], "tail head softness")
        direction in (-1, 1) || throw(ArgumentError("tail direction must be -1 or 1"))
        new{typeof(values[1])}(values..., Int(direction))
    end
end

ExponentialTailDensity(;
    peak_column=1.0,
    scale_length=0.5,
    transverse_width=0.25,
    angle=0.0,
    head_softness=0.02,
    direction=-1,
) = ExponentialTailDensity(peak_column, scale_length, transverse_width, angle, head_softness, direction)

function projected_column_density(field::ExponentialTailDensity, x, y, t)
    along, across = _rotated_coordinates(x, y, field.angle)
    tail_coordinate = field.direction * along
    gate = _logistic(tail_coordinate / field.head_softness)
    positive_distance = field.head_softness * _softplus(tail_coordinate / field.head_softness)
    field.peak_column * gate * exp(-positive_distance / field.scale_length) *
        exp(-0.5 * (across / field.transverse_width)^2)
end

"""
    FiniteDiskDensity(; radius, column=1, core_radius=nothing, slope=nothing, ...)
    FiniteDiskDensity(outer_radii, columns; ...)

A projected elliptical disk. The default is a uniform disk. Supply both
`core_radius` and `slope` for a cored power law, or pass increasing outer
radii and a column per zone for concentric rings. Zero columns give gaps.
Every profile uses the same `axis_ratio`, `angle`, and `edge_softness`.
"""
struct FiniteDiskDensity{T,R,C,P} <: AbstractDensityField
    outer_radii::R
    columns::C
    axis_ratio::T
    angle::T
    edge_softness::T
    power_law::P

    function FiniteDiskDensity(
        outer_radii, columns; axis_ratio=1.0, angle=0.0, edge_softness=0.01,
        core_radius=nothing, slope=nothing,
    )
        radii = outer_radii isa Tuple ? outer_radii : collect(outer_radii)
        levels = columns isa Tuple ? columns : collect(columns)
        radii isa Union{Tuple,AbstractVector} && levels isa Union{Tuple,AbstractVector} ||
            throw(ArgumentError("disk radii and columns must be one-dimensional sequences"))
        length(radii) == length(levels) > 0 ||
            throw(ArgumentError("a disk needs one column per radial zone and at least one zone"))
        for i in eachindex(radii)
            _density_require_positive(radii[i], "disk radius")
            i > 1 && radii[i] <= radii[i-1] &&
                throw(ArgumentError("disk radii must be strictly increasing"))
            _density_require_nonnegative(levels[i], "disk column")
        end
        _density_require_positive(axis_ratio, "disk axis ratio")
        _density_require_finite(angle, "disk angle")
        _density_require_positive(edge_softness, "disk edge softness")

        power_law = nothing
        if core_radius !== nothing || slope !== nothing
            length(radii) == 1 && core_radius !== nothing && slope !== nothing ||
                throw(ArgumentError("a power-law disk needs one zone, a core radius and a slope"))
            _density_require_positive(core_radius, "disk core radius")
            core_radius < first(radii) || throw(ArgumentError("disk core must lie inside the outer edge"))
            _density_require_positive(slope, "disk slope")
            power_law = (; core_radius, slope)
        end
        geometry = promote(axis_ratio, angle, edge_softness)
        new{typeof(geometry[1]),typeof(radii),typeof(levels),typeof(power_law)}(
            radii, levels, geometry..., power_law,
        )
    end
end

FiniteDiskDensity(; radius, column=1.0, kwargs...) =
    FiniteDiskDensity((radius,), (column,); kwargs...)

FiniteDiskDensity(column, radius, axis_ratio, angle, edge_softness) =
    FiniteDiskDensity(; column, radius, axis_ratio, angle, edge_softness)

function projected_column_density(field::FiniteDiskDensity, x, y, t)
    along, across = _rotated_coordinates(x, y, field.angle)
    radius = _scene_radial_coordinate(along, across / field.axis_ratio)
    width = field.edge_softness
    total = field.columns[1] * _logistic((field.outer_radii[1] - radius) / width)
    law = field.power_law
    if law !== nothing
        return total * (one(radius) + (radius / law.core_radius)^2)^(-law.slope / 2)
    end
    for i in 2:length(field.outer_radii)
        outside = _logistic((radius - field.outer_radii[i-1]) / width)
        inside = _logistic((field.outer_radii[i] - radius) / width)
        total += field.columns[i] * inside * outside
    end
    total
end

"""A projected, rotating AA Tau-like azimuthal warp on an inclined annulus."""
struct InnerWarpDensity{T} <: AbstractDensityField
    peak_column::T
    radius::T
    radial_width::T
    axis_ratio::T
    angle::T
    period::T
    phase::T
    azimuth_half_width::T
    reference_time::T

    function InnerWarpDensity(
        peak_column,
        radius,
        radial_width,
        axis_ratio,
        angle,
        period,
        phase,
        azimuth_half_width,
        reference_time,
    )
        values = promote(
            peak_column,
            radius,
            radial_width,
            axis_ratio,
            angle,
            period,
            phase,
            azimuth_half_width,
            reference_time,
        )
        _density_require_nonnegative(values[1], "warp peak column")
        _density_require_positive(values[2], "warp radius")
        _density_require_positive(values[3], "warp radial width")
        _density_require_positive(values[4], "warp axis ratio")
        _density_require_finite(values[5], "warp angle")
        _density_require_positive(values[6], "warp period")
        _density_require_finite(values[7], "warp phase")
        0 < values[8] <= pi || throw(ArgumentError("warp azimuth half-width must lie in (0, pi]"))
        _density_require_finite(values[9], "warp reference time")
        new{typeof(values[1])}(values...)
    end
end

InnerWarpDensity(;
    peak_column=1.0,
    radius=1.0,
    radial_width=0.15,
    axis_ratio=0.2,
    angle=0.0,
    period=5.0,
    phase=0.0,
    azimuth_half_width=0.5,
    reference_time=0.0,
) = InnerWarpDensity(
    peak_column,
    radius,
    radial_width,
    axis_ratio,
    angle,
    period,
    phase,
    azimuth_half_width,
    reference_time,
)

function projected_column_density(field::InnerWarpDensity, x, y, t)
    along, across_projected = _rotated_coordinates(x, y, field.angle)
    across = across_projected / field.axis_ratio
    radius = _scene_radial_coordinate(along, across)
    azimuth = _scene_azimuth(across, along)
    rotating_phase = field.phase + 2pi * (t - field.reference_time) / field.period
    azimuth_offset = _scene_azimuth(
        sin(azimuth - rotating_phase),
        cos(azimuth - rotating_phase),
    )
    radial_profile = exp(-0.5 * ((radius - field.radius) / field.radial_width)^2)
    azimuth_profile = if abs(azimuth_offset) <= field.azimuth_half_width
        cos(pi * azimuth_offset / (2 * field.azimuth_half_width))^2
    else
        zero(azimuth_offset)
    end
    field.peak_column * radial_profile * azimuth_profile
end

_density_normalized_gaussian(delta_x, delta_y, width) =
    exp(-0.5 * (delta_x^2 + delta_y^2) / width^2) / (2pi * width^2)

function _validate_production(rate, start, stop)
    if rate isa Real
        _density_require_nonnegative(rate, "column production rate")
    elseif !applicable(rate, 0.0)
        throw(ArgumentError("column production rate must be a number or a function of time"))
    end
    _density_require_finite(start, "production start time")
    if stop !== nothing
        stop isa Real && isfinite(stop) && stop > start ||
            throw(ArgumentError("production end time must be finite and later than the start"))
    end
end

_injection_rate(rate::Real, time) = rate
function _injection_rate(rate, time)
    value = rate(time)
    value isa Real || throw(ArgumentError("column production rate must return a real number"))
    _density_require_nonnegative(value, "column production rate")
    value
end

"""
A stream of Gaussian parcels under constant acceleration. Velocity and
acceleration components are signed and are rotated together by `position_angle`
(radians) into the local sky plane at construction. The source stays at
`(source_x, source_y)`. A positive `dust_growth_timescale` delays dust formation.

`column_production_rate` is spatially integrated injection per unit time, either
a nonnegative constant or a function of absolute launch time. Existing parcels
keep moving and fading after `production_end_time` until `maximum_cohort_age`.
"""
struct BallisticStream{T,R,E,G} <: AbstractDensityField
    column_production_rate::R
    source_x::T
    source_y::T
    launch_velocity_x::T
    launch_velocity_y::T
    acceleration_x::T
    acceleration_y::T
    cohort_width::T
    maximum_cohort_age::T
    destruction_timescale::T
    production_start_time::T
    age_samples::Int
    production_end_time::E
    dust_growth_timescale::G

    function BallisticStream(
        column_production_rate, source_x, source_y, launch_velocity_x, launch_velocity_y,
        acceleration_x, acceleration_y, cohort_width, maximum_cohort_age, destruction_timescale,
        production_start_time, age_samples::Integer, production_end_time=nothing,
        dust_growth_timescale=nothing,
    )
        _validate_production(column_production_rate, production_start_time, production_end_time)
        values = promote(source_x, source_y, launch_velocity_x, launch_velocity_y,
            acceleration_x, acceleration_y, cohort_width, maximum_cohort_age,
            destruction_timescale, production_start_time)
        all(isfinite, values[1:6]) || throw(ArgumentError("stream position, velocity, and acceleration must be finite"))
        _density_require_positive(cohort_width, "stream cohort width")
        _density_require_positive(maximum_cohort_age, "stream maximum cohort age")
        _density_require_positive(destruction_timescale, "stream destruction timescale")
        dust_growth_timescale === nothing ||
            _density_require_positive(dust_growth_timescale, "dust growth timescale")
        age_samples >= 2 || throw(ArgumentError("stream age_samples must be at least 2"))
        new{typeof(values[1]),typeof(column_production_rate),typeof(production_end_time),typeof(dust_growth_timescale)}(
            column_production_rate, values..., Int(age_samples), production_end_time, dust_growth_timescale,
        )
    end
end

function BallisticStream(;
    column_production_rate=1.0,
    source_x=0.0,
    source_y=0.0,
    launch_velocity_x=1.0,
    launch_velocity_y=0.0,
    acceleration_x=0.0,
    acceleration_y=0.0,
    position_angle=0.0,
    cohort_width=0.05,
    maximum_cohort_age=1.0,
    destruction_timescale=1.0,
    dust_growth_timescale=nothing,
    production_start_time=0.0,
    production_end_time=nothing,
    age_samples=32,
)
    _density_require_finite(position_angle, "stream position angle")
    # The inverse coordinate rotation maps launch-frame vectors to sky coordinates.
    vx, vy = _rotated_coordinates(launch_velocity_x, launch_velocity_y, -position_angle)
    ax, ay = _rotated_coordinates(acceleration_x, acceleration_y, -position_angle)
    BallisticStream(
        column_production_rate, source_x, source_y, vx, vy, ax, ay, cohort_width,
        maximum_cohort_age, destruction_timescale, production_start_time, age_samples,
        production_end_time, dust_growth_timescale,
    )
end

function projected_column_density(field::BallisticStream, x, y, t)
    # Clip the midpoint rule to the active launch window, even for short pulses.
    elapsed = t - field.production_start_time
    stop = field.production_end_time
    youngest = stop === nothing ? zero(elapsed) : max(zero(elapsed), t - stop)
    oldest = min(elapsed, field.maximum_cohort_age)
    column = zero(x + y + elapsed)
    oldest <= youngest && return column
    step = (oldest - youngest) / field.age_samples
    growth = field.dust_growth_timescale
    for index in 1:field.age_samples
        age = youngest + (index - 0.5) * step
        rate = _injection_rate(field.column_production_rate, t - age)
        center_x = field.source_x + field.launch_velocity_x * age + 0.5 * field.acceleration_x * age^2
        center_y = field.source_y + field.launch_velocity_y * age + 0.5 * field.acceleration_y * age^2
        fraction = exp(-age / field.destruction_timescale)
        growth === nothing || (fraction *= -expm1(-age / growth))
        kernel = _density_normalized_gaussian(x - center_x, y - center_y, field.cohort_width)
        column += rate * fraction * step * kernel
    end
    column
end

"""One independently moving and expanding clump within a collision-debris field."""
struct DebrisClump{T}
    initial_column::T
    initial_x::T
    initial_y::T
    velocity_x::T
    velocity_y::T
    initial_width::T
    expansion_speed::T
    formation_time::T
    lifetime::T

    function DebrisClump(
        initial_column,
        initial_x,
        initial_y,
        velocity_x,
        velocity_y,
        initial_width,
        expansion_speed,
        formation_time,
        lifetime,
    )
        values = promote(
            initial_column,
            initial_x,
            initial_y,
            velocity_x,
            velocity_y,
            initial_width,
            expansion_speed,
            formation_time,
            lifetime,
        )
        _density_require_nonnegative(values[1], "debris initial column")
        all(isfinite, values[2:5]) || throw(ArgumentError("debris position and velocity must be finite"))
        _density_require_positive(values[6], "debris initial width")
        _density_require_nonnegative(values[7], "debris expansion speed")
        _density_require_finite(values[8], "debris formation time")
        _density_require_positive(values[9], "debris lifetime")
        new{typeof(values[1])}(values...)
    end
end

DebrisClump(;
    initial_column=1.0,
    initial_x=0.0,
    initial_y=0.0,
    velocity_x=0.0,
    velocity_y=0.0,
    initial_width=0.1,
    expansion_speed=0.0,
    formation_time=0.0,
    lifetime=1.0,
) = DebrisClump(
    initial_column,
    initial_x,
    initial_y,
    velocity_x,
    velocity_y,
    initial_width,
    expansion_speed,
    formation_time,
    lifetime,
)

"""
    CollisionDebris(; velocities, background_column=0, ...)
    CollisionDebris(clumps; background_column=0)

Fragments drift, expand, and fade after formation. Supply one `(vx, vy)`
pair per fragment and share the other `DebrisClump` parameters, or pass
individual `DebrisClump` values for independent initial conditions.
"""
struct CollisionDebris{C<:Tuple,T} <: AbstractDensityField
    clumps::C
    background_column::T

    function CollisionDebris(clumps::C, background_column) where {C<:Tuple}
        isempty(clumps) && throw(ArgumentError("collision debris requires at least one clump"))
        all(clump -> clump isa DebrisClump, clumps) ||
            throw(ArgumentError("all collision-debris entries must be DebrisClump values"))
        _density_require_nonnegative(background_column, "debris background column")
        new{C,typeof(background_column)}(clumps, background_column)
    end
end

CollisionDebris(clumps; background_column=0.0) = CollisionDebris(Tuple(clumps), background_column)

function CollisionDebris(; velocities, background_column=0.0, kwargs...)
    (haskey(kwargs, :velocity_x) || haskey(kwargs, :velocity_y)) &&
        throw(ArgumentError("supply fragment velocities only through velocities"))
    clumps = map(velocities) do velocity
        velocity isa Union{Tuple,AbstractVector} && length(velocity) == 2 ||
            throw(ArgumentError("each debris velocity needs two components"))
        DebrisClump(; velocity_x=velocity[1], velocity_y=velocity[2], kwargs...)
    end
    CollisionDebris(clumps; background_column)
end

function projected_column_density(field::CollisionDebris, x, y, t)
    total = zero(x + y + field.background_column) + field.background_column
    for clump in field.clumps
        age = t - clump.formation_time
        age < 0 && continue
        width = clump.initial_width + clump.expansion_speed * age
        center_x = clump.initial_x + clump.velocity_x * age
        center_y = clump.initial_y + clump.velocity_y * age
        dilution = (clump.initial_width / width)^2
        survival = exp(-age / clump.lifetime)
        total += clump.initial_column * dilution * survival *
            exp(-0.5 * ((x - center_x)^2 + (y - center_y)^2) / width^2)
    end
    total
end

"""
An exact finite elliptical truncation of any projected density field.

The wrapped field is unchanged inside the inner ellipse, transitions with a
continuously differentiable cubic taper, and is exactly zero at and beyond
`semi_major_axis`. This is a prescribed projected boundary for circumstellar,
circumbinary, or circumplanetary material; it does not enforce Hill, Roche, or
long-term dynamical stability.
"""
struct BoundedDensity{F<:AbstractDensityField,T} <: AbstractDensityField
    field::F
    semi_major_axis::T
    axis_ratio::T
    position_angle::T
    center_x::T
    center_y::T
    taper_fraction::T

    function BoundedDensity(
        field::F,
        semi_major_axis,
        axis_ratio,
        position_angle,
        center_x,
        center_y,
        taper_fraction,
    ) where {F<:AbstractDensityField}
        _has_volume(field) && throw(ArgumentError(
            "BoundedDensity clips projected screens. Set the volume's own bounds instead."))
        values = promote(
            semi_major_axis,
            axis_ratio,
            position_angle,
            center_x,
            center_y,
            taper_fraction,
        )
        _density_require_positive(values[1], "bounded-density semi-major axis")
        isfinite(values[2]) && 0 < values[2] <= 1 || throw(ArgumentError(
            "bounded-density axis_ratio must be finite and lie in (0, 1]",
        ))
        all(isfinite, values[3:5]) || throw(ArgumentError(
            "bounded-density angle and center must be finite",
        ))
        isfinite(values[6]) && 0 < values[6] <= 1 || throw(ArgumentError(
            "bounded-density taper_fraction must be finite and lie in (0, 1]",
        ))
        new{F,typeof(values[1])}(field, values...)
    end
end

function BoundedDensity(
    field::AbstractDensityField;
    semi_major_axis,
    axis_ratio=1.0,
    position_angle=0.0,
    center_x=0.0,
    center_y=0.0,
    taper_fraction=0.1,
)
    BoundedDensity(
        field,
        semi_major_axis,
        axis_ratio,
        position_angle,
        center_x,
        center_y,
        taper_fraction,
    )
end

function projected_column_density(field::BoundedDensity, x, y, t)
    base_column = projected_column_density(field.field, x, y, t)
    along, across = _rotated_coordinates(
        x - field.center_x,
        y - field.center_y,
        field.position_angle,
    )
    elliptical_radius = _scene_radial_coordinate(along, across / field.axis_ratio)
    inner_radius = field.semi_major_axis * (one(field.taper_fraction) - field.taper_fraction)
    if elliptical_radius <= inner_radius
        return base_column
    elseif elliptical_radius >= field.semi_major_axis
        return zero(base_column)
    end
    taper_coordinate = (elliptical_radius - inner_radius) /
        (field.semi_major_axis - inner_radius)
    taper = one(taper_coordinate) - 3 * taper_coordinate^2 + 2 * taper_coordinate^3
    base_column * taper
end

"""An additive composition in one shared local frame. Volumes retain their ray geometry."""
struct CompositeDensity{F<:Tuple,W<:Tuple} <: AbstractDensityField
    fields::F
    weights::W

    function CompositeDensity(fields::F, weights::W) where {F<:Tuple,W<:Tuple}
        isempty(fields) && throw(ArgumentError("a composite density requires at least one field"))
        length(fields) == length(weights) || throw(ArgumentError("composite fields and weights must have equal lengths"))
        all(field -> field isa AbstractDensityField, fields) ||
            throw(ArgumentError("all composite entries must be density fields"))
        all(weight -> isfinite(weight) && weight >= 0, weights) ||
            throw(ArgumentError("composite weights must be finite and non-negative"))
        new{F,W}(fields, weights)
    end
end

CompositeDensity(fields; weights=ntuple(_ -> 1.0, length(fields))) =
    CompositeDensity(Tuple(fields), Tuple(weights))

function projected_column_density(field::CompositeDensity, x, y, t)
    total = field.weights[1] * projected_column_density(field.fields[1], x, y, t)
    for index in 2:length(field.fields)
        total += field.weights[index] * projected_column_density(field.fields[index], x, y, t)
    end
    total
end

function _density_require_finite(value, name)
    isfinite(value) || throw(ArgumentError("$name must be finite"))
    nothing
end

function _density_require_positive(value, name)
    isfinite(value) && value > 0 || throw(ArgumentError("$name must be finite and positive"))
    nothing
end

function _density_require_nonnegative(value, name)
    isfinite(value) && value >= 0 || throw(ArgumentError("$name must be finite and non-negative"))
    nothing
end
