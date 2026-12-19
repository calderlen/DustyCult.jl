"""A product of multiplicative variability terms plus their additive emission."""
struct CompositeVariability{TC<:Tuple} <: AbstractVariability
    components::TC
end

CompositeVariability(components::AbstractVariability...) = CompositeVariability(tuple(components...))
CompositeVariability(components::AbstractVector{<:AbstractVariability}) =
    CompositeVariability(Tuple(components))

function brightness_modulation(variability::CompositeVariability, emitter, x, y, wavelength, t)
    modulation = one(wavelength)
    for component in variability.components
        modulation *= brightness_modulation(component, emitter, x, y, wavelength, t)
    end
    modulation
end

function additive_surface_brightness(variability::CompositeVariability, emitter, x, y, wavelength, t)
    brightness = zero(wavelength)
    for component in variability.components
        brightness += additive_surface_brightness(component, emitter, x, y, wavelength, t)
    end
    brightness
end


"""
A circular temperature perturbation fixed to a rotating source.

When `lifetime` is `nothing`, the spot is persistent. Otherwise it grows near
`birth_time`, persists for `lifetime`, and decays smoothly. `edge_width` is an
angular feather width in radians; zero gives a hard boundary.
"""
struct Spot{TL,TLat,TR,TT,TB,TLife,TG,TD,TE}
    longitude::TL
    latitude::TLat
    angular_radius::TR
    temperature_ratio::TT
    birth_time::TB
    lifetime::TLife
    growth_time::TG
    decay_time::TD
    edge_width::TE
end

function Spot(;
    longitude=0.0,
    latitude=0.0,
    angular_radius=0.1,
    temperature_ratio=0.8,
    birth_time=0.0,
    lifetime=nothing,
    growth_time=0.0,
    decay_time=0.0,
    edge_width=0.02,
)
    0 < angular_radius <= pi || throw(ArgumentError("spot angular_radius must lie in (0, pi]"))
    -pi / 2 <= latitude <= pi / 2 || throw(ArgumentError("spot latitude must lie in [-pi/2, pi/2]"))
    temperature_ratio > 0 || throw(ArgumentError("spot temperature_ratio must be positive"))
    lifetime === nothing || lifetime > 0 || throw(ArgumentError("spot lifetime must be positive"))
    growth_time >= 0 || throw(ArgumentError("spot growth_time must be non-negative"))
    decay_time >= 0 || throw(ArgumentError("spot decay_time must be non-negative"))
    edge_width >= 0 || throw(ArgumentError("spot edge_width must be non-negative"))
    Spot(
        longitude,
        latitude,
        angular_radius,
        temperature_ratio,
        birth_time,
        lifetime,
        growth_time,
        decay_time,
        edge_width,
    )
end

"""A rotating collection of cool or hot surface spots."""
struct SpotMap{TS<:Tuple,TP,TE,TI,TA} <: AbstractVariability
    spots::TS
    rotation_period::TP
    epoch::TE
    inclination::TI
    position_angle::TA
end

function SpotMap(
    spots::Tuple;
    rotation_period,
    epoch=0.0,
    inclination=pi / 2,
    position_angle=0.0,
)
    all(spot -> spot isa Spot, spots) || throw(ArgumentError("SpotMap entries must be Spot values"))
    rotation_period > 0 || throw(ArgumentError("rotation_period must be positive"))
    0 <= inclination <= pi || throw(ArgumentError("inclination must lie in [0, pi]"))
    SpotMap(spots, rotation_period, epoch, inclination, position_angle)
end

SpotMap(spots::AbstractVector{<:Spot}; kwargs...) = SpotMap(Tuple(spots); kwargs...)
SpotMap(spots::Spot...; kwargs...) = SpotMap(tuple(spots...); kwargs...)

function brightness_modulation(spot_map::SpotMap, emitter, x, y, wavelength, t)
    factor = one(wavelength)
    phase = 2pi * (t - spot_map.epoch) / spot_map.rotation_period
    for spot in spot_map.spots
        spatial_weight = _rotating_spot_weight(
            x,
            y,
            source_radius(emitter),
            spot.longitude + phase,
            spot.latitude,
            spot.angular_radius,
            spot.edge_width,
            spot_map.inclination,
            spot_map.position_angle,
        )
        activity = _source_transient_activity(
            t,
            spot.birth_time,
            spot.lifetime,
            spot.growth_time,
            spot.decay_time,
        )
        contrast = _spot_temperature_contrast(emitter, wavelength, spot.temperature_ratio)
        factor *= one(contrast) + spatial_weight * activity * (contrast - one(contrast))
    end
    factor
end


"""
A deterministic pulsation mode.

`degree` and `order` control a low-cost projected surface polynomial rather
than a full non-radial pulsation calculation. The amplitude is a log-intensity
amplitude, keeping the predicted surface brightness positive.
"""
struct PulsationMode{TA,TP,TPh,TE,TW,TR} <: AbstractVariability
    amplitude::TA
    period::TP
    phase::TPh
    epoch::TE
    degree::Int
    order::Int
    wavelength_index::TW
    reference_wavelength::TR
end

function PulsationMode(;
    amplitude,
    period,
    phase=0.0,
    epoch=0.0,
    degree::Integer=0,
    order::Integer=0,
    wavelength_index=0.0,
    reference_wavelength=550.0,
)
    period > 0 || throw(ArgumentError("pulsation period must be positive"))
    degree >= 0 || throw(ArgumentError("pulsation degree must be non-negative"))
    abs(order) <= degree || throw(ArgumentError("abs(order) cannot exceed degree"))
    reference_wavelength > 0 || throw(ArgumentError("reference_wavelength must be positive"))
    PulsationMode(
        amplitude,
        period,
        phase,
        epoch,
        Int(degree),
        Int(order),
        wavelength_index,
        reference_wavelength,
    )
end

struct PulsationModes{TM<:Tuple} <: AbstractVariability
    modes::TM
end

PulsationModes(modes::PulsationMode...) = PulsationModes(tuple(modes...))
PulsationModes(modes::AbstractVector{<:PulsationMode}) = PulsationModes(Tuple(modes))

brightness_modulation(mode::PulsationMode, emitter, x, y, wavelength, t) =
    exp(_pulsation_log_modulation(mode, emitter, x, y, wavelength, t))

function brightness_modulation(modes::PulsationModes, emitter, x, y, wavelength, t)
    log_modulation = zero(wavelength)
    for mode in modes.modes
        log_modulation += _pulsation_log_modulation(mode, emitter, x, y, wavelength, t)
    end
    exp(log_modulation)
end

additive_surface_brightness(::PulsationMode, emitter, x, y, wavelength, t) = zero(wavelength)
additive_surface_brightness(::PulsationModes, emitter, x, y, wavelength, t) = zero(wavelength)


"""A rotating additive accretion hot spot."""
struct AccretionHotSpot{TL,TLat,TR,TI,TT,TW,TU,TB,TLife,TG,TD,TE}
    longitude::TL
    latitude::TLat
    angular_radius::TR
    intensity::TI
    temperature::TT
    reference_wavelength::TW
    wavelength_unit_m::TU
    birth_time::TB
    lifetime::TLife
    growth_time::TG
    decay_time::TD
    edge_width::TE
end

function AccretionHotSpot(;
    longitude=0.0,
    latitude=0.0,
    angular_radius=0.05,
    intensity=0.1,
    temperature=8000.0,
    reference_wavelength=550.0,
    wavelength_unit_m=1e-9,
    birth_time=0.0,
    lifetime=nothing,
    growth_time=0.0,
    decay_time=0.0,
    edge_width=0.02,
)
    0 < angular_radius <= pi || throw(ArgumentError("hot-spot angular_radius must lie in (0, pi]"))
    -pi / 2 <= latitude <= pi / 2 || throw(ArgumentError("hot-spot latitude must lie in [-pi/2, pi/2]"))
    intensity >= 0 || throw(ArgumentError("hot-spot intensity must be non-negative"))
    temperature > 0 || throw(ArgumentError("hot-spot temperature must be positive"))
    reference_wavelength > 0 || throw(ArgumentError("reference_wavelength must be positive"))
    wavelength_unit_m > 0 || throw(ArgumentError("wavelength_unit_m must be positive"))
    lifetime === nothing || lifetime > 0 || throw(ArgumentError("hot-spot lifetime must be positive"))
    growth_time >= 0 || throw(ArgumentError("growth_time must be non-negative"))
    decay_time >= 0 || throw(ArgumentError("decay_time must be non-negative"))
    edge_width >= 0 || throw(ArgumentError("edge_width must be non-negative"))
    AccretionHotSpot(
        longitude,
        latitude,
        angular_radius,
        intensity,
        temperature,
        reference_wavelength,
        wavelength_unit_m,
        birth_time,
        lifetime,
        growth_time,
        decay_time,
        edge_width,
    )
end

"""
Rotating accretion hot spots plus an optional spatially uniform continuum.

`continuum_log_amplitude` supplies a positive periodic modulation around the
continuum intensity. Set `continuum_intensity=0` to disable it.
"""
struct AccretionVariability{TH<:Tuple,TP,TE,TI,TA,TCI,TCT,TCW,TCU,TCA,TCP,TCPh} <: AbstractVariability
    hot_spots::TH
    rotation_period::TP
    epoch::TE
    inclination::TI
    position_angle::TA
    continuum_intensity::TCI
    continuum_temperature::TCT
    continuum_reference_wavelength::TCW
    continuum_wavelength_unit_m::TCU
    continuum_log_amplitude::TCA
    continuum_period::TCP
    continuum_phase::TCPh
end

function AccretionVariability(
    hot_spots::Tuple=();
    rotation_period=1.0,
    epoch=0.0,
    inclination=pi / 2,
    position_angle=0.0,
    continuum_intensity=0.0,
    continuum_temperature=8000.0,
    continuum_reference_wavelength=550.0,
    continuum_wavelength_unit_m=1e-9,
    continuum_log_amplitude=0.0,
    continuum_period=1.0,
    continuum_phase=0.0,
)
    all(spot -> spot isa AccretionHotSpot, hot_spots) ||
        throw(ArgumentError("AccretionVariability entries must be AccretionHotSpot values"))
    rotation_period > 0 || throw(ArgumentError("rotation_period must be positive"))
    0 <= inclination <= pi || throw(ArgumentError("inclination must lie in [0, pi]"))
    continuum_intensity >= 0 || throw(ArgumentError("continuum_intensity must be non-negative"))
    continuum_temperature > 0 || throw(ArgumentError("continuum_temperature must be positive"))
    continuum_reference_wavelength > 0 || throw(ArgumentError("continuum_reference_wavelength must be positive"))
    continuum_wavelength_unit_m > 0 || throw(ArgumentError("continuum_wavelength_unit_m must be positive"))
    continuum_period > 0 || throw(ArgumentError("continuum_period must be positive"))
    AccretionVariability(
        hot_spots,
        rotation_period,
        epoch,
        inclination,
        position_angle,
        continuum_intensity,
        continuum_temperature,
        continuum_reference_wavelength,
        continuum_wavelength_unit_m,
        continuum_log_amplitude,
        continuum_period,
        continuum_phase,
    )
end

AccretionVariability(hot_spots::AbstractVector{<:AccretionHotSpot}; kwargs...) =
    AccretionVariability(Tuple(hot_spots); kwargs...)

brightness_modulation(::AccretionVariability, emitter, x, y, wavelength, t) = one(wavelength)

function additive_surface_brightness(accretion::AccretionVariability, emitter, x, y, wavelength, t)
    phase = 2pi * (t - accretion.epoch) / accretion.rotation_period
    brightness = zero(wavelength)
    for hot_spot in accretion.hot_spots
        spatial_weight = _rotating_spot_weight(
            x,
            y,
            source_radius(emitter),
            hot_spot.longitude + phase,
            hot_spot.latitude,
            hot_spot.angular_radius,
            hot_spot.edge_width,
            accretion.inclination,
            accretion.position_angle,
        )
        activity = _source_transient_activity(
            t,
            hot_spot.birth_time,
            hot_spot.lifetime,
            hot_spot.growth_time,
            hot_spot.decay_time,
        )
        spectrum = normalized_planck_radiance(
            wavelength,
            hot_spot.temperature,
            hot_spot.reference_wavelength,
            hot_spot.temperature;
            wavelength_unit_m=hot_spot.wavelength_unit_m,
        )
        brightness += hot_spot.intensity * spatial_weight * activity * spectrum
    end

    continuum_phase = 2pi * (t - accretion.epoch) / accretion.continuum_period +
        accretion.continuum_phase
    continuum_modulation = exp(accretion.continuum_log_amplitude * sin(continuum_phase))
    continuum_spectrum = normalized_planck_radiance(
        wavelength,
        accretion.continuum_temperature,
        accretion.continuum_reference_wavelength,
        accretion.continuum_temperature;
        wavelength_unit_m=accretion.continuum_wavelength_unit_m,
    )
    brightness + accretion.continuum_intensity * continuum_modulation * continuum_spectrum
end


"""Positive periodic and secular modulation for an emitting decretion disk."""
struct DecretionVariability{TA,TP,TPh,TE,TS,TT,TW,TR} <: AbstractVariability
    log_amplitude::TA
    period::TP
    phase::TPh
    epoch::TE
    secular_rate::TS
    secular_timescale::TT
    wavelength_index::TW
    reference_wavelength::TR
end


function DecretionVariability(;
    log_amplitude=0.0,
    period=1.0,
    phase=0.0,
    epoch=0.0,
    secular_rate=0.0,
    secular_timescale=1.0,
    wavelength_index=0.0,
    reference_wavelength=4600.0,
)
    period > 0 || throw(ArgumentError("period must be positive"))
    secular_timescale > 0 || throw(ArgumentError("secular_timescale must be positive"))
    reference_wavelength > 0 || throw(ArgumentError("reference_wavelength must be positive"))
    DecretionVariability(
        log_amplitude,
        period,
        phase,
        epoch,
        secular_rate,
        secular_timescale,
        wavelength_index,
        reference_wavelength,
    )
end


function brightness_modulation(variability::DecretionVariability, emitter, x, y, wavelength, t)
    chromaticity = (wavelength / variability.reference_wavelength)^variability.wavelength_index
    phase = 2pi * (t - variability.epoch) / variability.period + variability.phase
    secular = variability.secular_rate * (t - variability.epoch) / variability.secular_timescale
    exp(chromaticity * (variability.log_amplitude * sin(phase) + secular))
end


"""
A deterministic damped quasi-periodic log-brightness component.

This is a differentiable mean function, not a random-process likelihood. A
separate covariance model should be used when stochastic variability is to be
marginalized rather than explicitly parameterized.
"""
struct DampedQuasiPeriodicVariability{TA,TP,TD,TPh,TE,TW,TR} <: AbstractVariability
    log_amplitude::TA
    period::TP
    damping_timescale::TD
    phase::TPh
    epoch::TE
    wavelength_index::TW
    reference_wavelength::TR
end


function DampedQuasiPeriodicVariability(;
    log_amplitude,
    period,
    damping_timescale,
    phase=0.0,
    epoch=0.0,
    wavelength_index=0.0,
    reference_wavelength=550.0,
)
    period > 0 || throw(ArgumentError("period must be positive"))
    damping_timescale > 0 || throw(ArgumentError("damping_timescale must be positive"))
    reference_wavelength > 0 || throw(ArgumentError("reference_wavelength must be positive"))
    DampedQuasiPeriodicVariability(
        log_amplitude,
        period,
        damping_timescale,
        phase,
        epoch,
        wavelength_index,
        reference_wavelength,
    )
end


function brightness_modulation(variability::DampedQuasiPeriodicVariability, emitter, x, y, wavelength, t)
    elapsed = t - variability.epoch
    envelope = exp(-abs(elapsed) / variability.damping_timescale)
    phase = 2pi * elapsed / variability.period + variability.phase
    chromaticity = (wavelength / variability.reference_wavelength)^variability.wavelength_index
    exp(variability.log_amplitude * envelope * cos(phase) * chromaticity)
end


additive_surface_brightness(::SpotMap, emitter, x, y, wavelength, t) = zero(wavelength)
additive_surface_brightness(::DecretionVariability, emitter, x, y, wavelength, t) = zero(wavelength)
additive_surface_brightness(::DampedQuasiPeriodicVariability, emitter, x, y, wavelength, t) = zero(wavelength)


function _pulsation_log_modulation(mode, emitter, x, y, wavelength, t)
    radius = source_radius(emitter)
    projected_radius = _scene_radial_coordinate(x, y) / radius
    projected_radius > 1 && return zero(wavelength)
    mu_local = sqrt(max(zero(projected_radius), one(projected_radius) - projected_radius^2))
    absolute_order = abs(mode.order)
    spatial = if mode.degree == 0
        one(projected_radius)
    else
        projected_radius^absolute_order * mu_local^(mode.degree - absolute_order)
    end
    if absolute_order > 0
        spatial *= cos(mode.order * _scene_azimuth(y, x))
    end
    chromaticity = (wavelength / mode.reference_wavelength)^mode.wavelength_index
    phase = 2pi * (t - mode.epoch) / mode.period + mode.phase
    mode.amplitude * spatial * chromaticity * sin(phase)
end


function _spot_temperature_contrast(emitter, wavelength, temperature_ratio)
    temperature = source_temperature(emitter)
    temperature === nothing && return temperature_ratio^4
    planck_temperature_contrast(
        wavelength,
        temperature * temperature_ratio,
        temperature;
        wavelength_unit_m=_spot_wavelength_unit(emitter),
    )
end

function _spot_wavelength_unit(emitter)
    spectrum = source_spectrum(emitter)
    spectrum isa BlackbodySourceSpectrum && return spectrum.wavelength_unit_m
    if emitter isa StellarPhotosphere && emitter.star.gravity_darkening !== nothing
        return emitter.star.gravity_darkening.wavelength_unit_m
    end
    1e-9
end


function _source_transient_activity(t, birth_time, lifetime, growth_time, decay_time)
    lifetime === nothing && return one(t - birth_time)
    death_time = birth_time + lifetime
    rise = growth_time > 0 ? _logistic((t - birth_time) / growth_time) : (t >= birth_time)
    fall = decay_time > 0 ? _logistic((death_time - t) / decay_time) : (t <= death_time)
    rise * fall
end


function _rotating_spot_weight(
    x,
    y,
    radius,
    longitude,
    latitude,
    angular_radius,
    edge_width,
    inclination,
    position_angle,
)
    radius > 0 || return zero(x + y)
    x_normalized = x / radius
    y_normalized = y / radius
    projected_radius_squared = x_normalized^2 + y_normalized^2
    projected_radius_squared <= 1 || return zero(projected_radius_squared)
    z_normalized = sqrt(max(zero(projected_radius_squared), one(projected_radius_squared) - projected_radius_squared))

    sine_inclination = sin(inclination)
    cosine_inclination = cos(inclination)
    cosine_angle = cos(position_angle)
    sine_angle = sin(position_angle)
    spin_axis = (
        sine_inclination * cosine_angle,
        sine_inclination * sine_angle,
        cosine_inclination,
    )
    equatorial_axis = (-sine_angle, cosine_angle, zero(cosine_angle))
    meridional_axis = (
        -cosine_inclination * cosine_angle,
        -cosine_inclination * sine_angle,
        sine_inclination,
    )

    cosine_latitude = cos(latitude)
    spot_center = ntuple(3) do index
        cosine_latitude * cos(longitude) * equatorial_axis[index] +
            cosine_latitude * sin(longitude) * meridional_axis[index] +
            sin(latitude) * spin_axis[index]
    end
    dot_product = clamp(
        x_normalized * spot_center[1] +
            y_normalized * spot_center[2] +
            z_normalized * spot_center[3],
        -one(projected_radius_squared),
        one(projected_radius_squared),
    )

    threshold = cos(angular_radius)
    if edge_width <= 0
        return dot_product >= threshold
    end
    dot_width = max(abs(sin(angular_radius) * edge_width), edge_width^2)
    (one(dot_product) + tanh((dot_product - threshold) / dot_width)) / 2
end
