"""A deliberately non-emitting source component."""
struct NoEmission <: AbstractEmitter end

source_extent(::NoEmission) = (0.0, 0.0)
source_radius(::NoEmission) = 0.0
emitter_support(::NoEmission, x, y, t=0.0) = false
intrinsic_surface_brightness(::NoEmission, x, y, wavelength, t=0.0) = zero(wavelength)

function emitter_grid(::NoEmission; n::Integer=2, n_x::Integer=n, n_y::Integer=n)
    image_plane_grid(1.0; n_x=max(n_x, 2), n_y=max(n_y, 2))
end

integrated_monochromatic_flux(::NoEmission, grid::EmitterGrid, wavelength, t=0.0) = zero(wavelength)

"""
Front-surface line-of-sight depth relative to an emitter body's origin.

Emitter grids are already projected image-plane grids. The default is a flat
projected surface; spherical photospheres and planets override this hook so a
renderer can compare foreground geometry against the actual front surface.
"""
emitter_line_of_sight_depth(::AbstractEmitter, x, y, t=0.0) = zero(x + y)

"""
Whether an already projected emitter map should additionally follow the
body's sky-plane position angle. Full three-dimensional inclination must not
be applied a second time to these grids.
"""
emitter_follows_body_position_angle(::AbstractEmitter) = false


"""
A limb- and optionally gravity-darkened stellar photosphere.

The wrapped `star` uses DustyCult's existing `StarParams`/`I` implementation.
`spectrum` supplies the unresolved stellar SED; the wavelength-dependent `I`
method still supplies local gravity-darkening contrast.
"""
struct StellarPhotosphere{P<:StarParams,S<:AbstractSourceSpectrum,V<:AbstractVariability} <: AbstractEmitter
    star::P
    spectrum::S
    variability::V
    quadrature::Symbol

    function StellarPhotosphere(
        star::P,
        spectrum::S,
        variability::V,
        quadrature::Symbol=:cartesian,
    ) where {P<:StarParams,S<:AbstractSourceSpectrum,V<:AbstractVariability}
        gravity_darkening = star.gravity_darkening
        quadrature in (:cartesian, :polar) || throw(ArgumentError("unknown stellar quadrature"))
        quadrature === :polar && gravity_darkening !== nothing &&
            throw(ArgumentError("polar quadrature requires a spherical photosphere"))
        if gravity_darkening !== nothing && spectrum isa BlackbodySourceSpectrum
            spectrum.wavelength_unit_m ≈ gravity_darkening.wavelength_unit_m || throw(ArgumentError(
                "stellar spectrum and gravity darkening must use the same wavelength unit",
            ))
            scale = max(
                abs(spectrum.temperature),
                abs(gravity_darkening.polar_temperature),
                one(spectrum.temperature + gravity_darkening.polar_temperature),
            )
            abs(spectrum.temperature - gravity_darkening.polar_temperature) <= 1e-10 * scale ||
                throw(ArgumentError(
                    "stellar thermal-spectrum temperature must match gravity-darkening polar_temperature",
                ))
        end
        new{P,S,V}(star, spectrum, variability, quadrature)
    end
end

StellarPhotosphere(star; spectrum=GraySourceSpectrum(), variability=NoVariability(),
                   quadrature=:cartesian) =
    StellarPhotosphere(star, spectrum, variability, quadrature)

# Integrate the circular limb exactly in the projected area element
# R² μ dμ dφ. Use Gauss–Legendre in μ and a periodic rule in azimuth.
function emitter_grid(e::StellarPhotosphere; n::Integer=_default_grid_size(e),
                      n_x::Integer=n, n_y::Integer=n)
    e.quadrature === :cartesian && return image_plane_grid(e.star.R; n_x, n_y)
    n_x >= 2 && n_y >= 2 || throw(ArgumentError("stellar grid sizes must be at least two"))
    rule = _legendre_rule(n_x)
    radius = e.star.R
    mu = [(x + 1)/2 for (x, _) in rule]
    r = radius .* sqrt.(1 .- mu.^2)
    angle = ((1:2n_y) .- 0.5) ./ n_y
    x = cospi.(angle) .* transpose(r)
    y = sinpi.(angle) .* transpose(r)
    weights = [π * radius^2 * mu[i] * rule[i][2] / (2n_y) for _ in angle, i in 1:n_x]
    EmitterGrid(x, y, weights)
end

source_spectrum(emitter::StellarPhotosphere) = emitter.spectrum
emitter_variability(emitter::StellarPhotosphere) = emitter.variability
emitter_support(emitter::StellarPhotosphere, x, y, t=0.0) =
    stellar_surface_point(x, y, emitter.star) !== nothing
source_extent(emitter::StellarPhotosphere) = (emitter.star.R, emitter.star.R)
source_radius(emitter::StellarPhotosphere) = emitter.star.R

function emitter_line_of_sight_depth(emitter::StellarPhotosphere, x, y, t=0.0)
    surface = stellar_surface_point(x, y, emitter.star)
    surface === nothing ? zero(x + y) : surface.z
end

function source_temperature(emitter::StellarPhotosphere)
    emitter.spectrum isa BlackbodySourceSpectrum && return emitter.spectrum.temperature
    gravity_darkening = emitter.star.gravity_darkening
    gravity_darkening === nothing ? nothing : gravity_darkening.polar_temperature
end

function intrinsic_surface_brightness(emitter::StellarPhotosphere, x, y, wavelength, t=0.0)
    I(x, y, emitter.star, wavelength) * spectral_radiance(emitter.spectrum, wavelength)
end

# Correct for finite pixel sampling and oblate geometry on the same grid used
# for occultation. Only the unocculted, non-variable photosphere sets the scale.
function _integrate_emitter(transmission::F, emitter::StellarPhotosphere, grid, wavelength, t,
                            variable, resolved=nothing) where {F}
    star = emitter.star
    profile = _limb_profile(star.limb_darkening, wavelength)
    scale = star.I0 * spectral_radiance(emitter.spectrum, wavelength)
    uniform = darkened = visible = extra = zero(t + wavelength)
    for i in eachindex(grid.x)
        grid.mask[i] || continue
        x, y = grid.x[i], grid.y[i]
        surface = stellar_surface_point(x, y, star)
        surface === nothing && continue
        weight = grid.weights[i] * _gravity_darkening_factor(surface, star, wavelength)
        local_flux = weight * profile(surface.mu)
        uniform += weight
        darkened += local_flux

        through = _pixel_transmission(transmission, i, x, y)
        if variable
            local_flux *= brightness_modulation(emitter.variability, emitter, x, y, wavelength, t)
            additive = through * grid.weights[i] *
                additive_surface_brightness(emitter.variability, emitter, x, y, wavelength, t)
            extra += additive
            resolved === nothing || (resolved.extra[i] = additive)
        end
        resolved === nothing || (resolved.flux[i] = through * local_flux)
        visible += through * local_flux
    end
    iszero(uniform) && return extra
    darkened > 0 || throw(ArgumentError("stellar grid does not resolve the limb profile"))
    if resolved !== nothing
        factor = scale * uniform / darkened
        @. resolved.flux = factor * resolved.flux + resolved.extra
    end
    scale * uniform * (visible / darkened) + extra
end

"""A uniformly bright circular or projected-elliptical emitting surface."""
struct UniformEmitter{TR,TQ,TA,TI,S<:AbstractSourceSpectrum,V<:AbstractVariability} <: AbstractEmitter
    semi_major_axis::TR
    axis_ratio::TQ
    position_angle::TA
    intensity::TI
    spectrum::S
    variability::V
end

function UniformEmitter(;
    radius=1.0,
    axis_ratio=1.0,
    position_angle=0.0,
    intensity=1.0,
    spectrum=GraySourceSpectrum(),
    variability=NoVariability(),
)
    radius > 0 || throw(ArgumentError("uniform-emitter radius must be positive"))
    0 < axis_ratio <= 1 || throw(ArgumentError("uniform-emitter axis_ratio must lie in (0, 1]"))
    intensity >= 0 || throw(ArgumentError("uniform-emitter intensity must be non-negative"))
    UniformEmitter(radius, axis_ratio, position_angle, intensity, spectrum, variability)
end

source_spectrum(emitter::UniformEmitter) = emitter.spectrum
emitter_variability(emitter::UniformEmitter) = emitter.variability
source_extent(emitter::UniformEmitter) = _source_ellipse_extent(
    emitter.semi_major_axis,
    emitter.axis_ratio,
    emitter.position_angle,
)
source_radius(emitter::UniformEmitter) = emitter.semi_major_axis

function emitter_support(emitter::UniformEmitter, x, y, t=0.0)
    x_rotated, y_rotated = _rotated_coordinates(x, y, emitter.position_angle)
    (x_rotated / emitter.semi_major_axis)^2 +
        (y_rotated / (emitter.semi_major_axis * emitter.axis_ratio))^2 <= 1
end

function intrinsic_surface_brightness(emitter::UniformEmitter, x, y, wavelength, t=0.0)
    emitter.intensity * spectral_radiance(emitter.spectrum, wavelength)
end


"""
A uniformly bright planetary disk with optional thermal spectrum and phase
modulation. `phase_log_amplitude=0` gives constant emission; nonzero values
produce a positive sinusoidal phase curve in log intensity.
"""
struct PlanetEmitter{TR,TI,TS<:AbstractSourceSpectrum,V<:AbstractVariability,TA,TP,TE,TPh} <: AbstractEmitter
    radius::TR
    intensity::TI
    spectrum::TS
    variability::V
    phase_log_amplitude::TA
    orbital_period::TP
    epoch::TE
    phase::TPh
end


function PlanetEmitter(;
    radius=1.0,
    intensity=0.0,
    spectrum=GraySourceSpectrum(),
    variability=NoVariability(),
    phase_log_amplitude=0.0,
    orbital_period=1.0,
    epoch=0.0,
    phase=0.0,
)
    radius > 0 || throw(ArgumentError("planet radius must be positive"))
    intensity >= 0 || throw(ArgumentError("planet intensity must be non-negative"))
    orbital_period > 0 || throw(ArgumentError("orbital_period must be positive"))
    PlanetEmitter(
        radius,
        intensity,
        spectrum,
        variability,
        phase_log_amplitude,
        orbital_period,
        epoch,
        phase,
    )
end


source_spectrum(emitter::PlanetEmitter) = emitter.spectrum
emitter_variability(emitter::PlanetEmitter) = emitter.variability
source_extent(emitter::PlanetEmitter) = (emitter.radius, emitter.radius)
source_radius(emitter::PlanetEmitter) = emitter.radius

emitter_support(emitter::PlanetEmitter, x, y, t=0.0) = x^2 + y^2 <= emitter.radius^2

function emitter_line_of_sight_depth(emitter::PlanetEmitter, x, y, t=0.0)
    projected_squared = x^2 + y^2
    projected_squared <= emitter.radius^2 || return zero(projected_squared)
    sqrt(max(zero(projected_squared), emitter.radius^2 - projected_squared))
end

_default_grid_size(::PlanetEmitter) = 81

function intrinsic_surface_brightness(emitter::PlanetEmitter, x, y, wavelength, t=0.0)
    orbital_phase = 2pi * (t - emitter.epoch) / emitter.orbital_period + emitter.phase
    phase_factor = exp(emitter.phase_log_amplitude * cos(orbital_phase))
    emitter.intensity * phase_factor * spectral_radiance(emitter.spectrum, wavelength)
end

"""
Projected, optically thick radial disk emitter.

The disk temperature is `T_inner * (r / r_inner)^(-temperature_power)`.
`surface_brightness_power` supplies an additional radial emissivity profile and
`emissivity_index` supplies a modified-blackbody wavelength dependence. This is
a projected emitting surface; self-absorption belongs in a transfer solver.
"""
struct DiskSurfaceEmitter{TRI,TRO,TInc,TA,TI,TT,TTP,TRP,TE,TW,TU,V<:AbstractVariability} <: AbstractEmitter
    inner_radius::TRI
    outer_radius::TRO
    inclination::TInc
    position_angle::TA
    intensity_scale::TI
    inner_temperature::TT
    temperature_power::TTP
    surface_brightness_power::TRP
    emissivity_index::TE
    reference_wavelength::TW
    wavelength_unit_m::TU
    variability::V
end

function DiskSurfaceEmitter(;
    inner_radius,
    outer_radius,
    inclination=0.0,
    position_angle=0.0,
    intensity_scale=1.0,
    inner_temperature,
    temperature_power=0.75,
    surface_brightness_power=0.0,
    emissivity_index=0.0,
    reference_wavelength=4600.0,
    wavelength_unit_m=1e-9,
    variability=NoVariability(),
)
    inner_radius > 0 || throw(ArgumentError("disk inner_radius must be positive"))
    outer_radius > inner_radius || throw(ArgumentError("disk outer_radius must exceed inner_radius"))
    0 <= inclination < pi / 2 || throw(ArgumentError("disk inclination must lie in [0, pi/2)"))
    intensity_scale >= 0 || throw(ArgumentError("disk intensity_scale must be non-negative"))
    inner_temperature > 0 || throw(ArgumentError("disk inner_temperature must be positive"))
    temperature_power >= 0 || throw(ArgumentError("disk temperature_power must be non-negative"))
    reference_wavelength > 0 || throw(ArgumentError("disk reference_wavelength must be positive"))
    wavelength_unit_m > 0 || throw(ArgumentError("disk wavelength_unit_m must be positive"))

    DiskSurfaceEmitter(
        inner_radius,
        outer_radius,
        inclination,
        position_angle,
        intensity_scale,
        inner_temperature,
        temperature_power,
        surface_brightness_power,
        emissivity_index,
        reference_wavelength,
        wavelength_unit_m,
        variability,
    )
end

emitter_variability(emitter::DiskSurfaceEmitter) = emitter.variability
source_spectrum(emitter::DiskSurfaceEmitter) = BlackbodySourceSpectrum(
    temperature=emitter.inner_temperature,
    emissivity_index=emitter.emissivity_index,
    reference_wavelength=emitter.reference_wavelength,
    wavelength_unit_m=emitter.wavelength_unit_m,
)
source_extent(emitter::DiskSurfaceEmitter) = _source_ellipse_extent(
    emitter.outer_radius,
    cos(emitter.inclination),
    emitter.position_angle,
)
source_radius(emitter::DiskSurfaceEmitter) = emitter.outer_radius
emitter_follows_body_position_angle(::DiskSurfaceEmitter) = true

function emitter_line_of_sight_depth(emitter::DiskSurfaceEmitter, x, y, t=0.0)
    x_rotated, y_rotated = _rotated_coordinates(x, y, emitter.position_angle)
    deprojected_radius = _scene_radial_coordinate(
        x_rotated,
        y_rotated / cos(emitter.inclination),
    )
    emitter.inner_radius <= deprojected_radius <= emitter.outer_radius || return zero(x + y)
    y_rotated * tan(emitter.inclination)
end

_default_grid_size(::DiskSurfaceEmitter) = 151

function emitter_support(emitter::DiskSurfaceEmitter, x, y, t=0.0)
    radius = _deprojected_emitter_radius(
        x,
        y,
        cos(emitter.inclination),
        emitter.position_angle,
    )
    emitter.inner_radius <= radius <= emitter.outer_radius
end

function intrinsic_surface_brightness(emitter::DiskSurfaceEmitter, x, y, wavelength, t=0.0)
    radius = _deprojected_emitter_radius(
        x,
        y,
        cos(emitter.inclination),
        emitter.position_angle,
    )
    radial_ratio = radius / emitter.inner_radius
    temperature = emitter.inner_temperature * radial_ratio^(-emitter.temperature_power)
    thermal = normalized_planck_radiance(
        wavelength,
        temperature,
        emitter.reference_wavelength,
        emitter.inner_temperature;
        wavelength_unit_m=emitter.wavelength_unit_m,
    )
    emissivity = (wavelength / emitter.reference_wavelength)^(-emitter.emissivity_index)
    emitter.intensity_scale * radial_ratio^(-emitter.surface_brightness_power) * thermal * emissivity
end

"""
Projected optically thin envelope emission with a smooth radial core.

The volume emissivity is integrated along the line of sight with midpoint
quadrature. The resulting projected map is rendered as a screen at its body's
origin (`emitter_line_of_sight_depth == 0`); it does not assign individual
depths to volume-emission nodes. Self-absorption and multiple scattering belong
in a transfer model.
"""
struct EnvelopeEmitter{TRI,TRO,TC,TQ,TA,TI,TT,TTP,TRP,TE,TW,TU,V<:AbstractVariability} <: AbstractEmitter
    inner_radius::TRI
    outer_radius::TRO
    core_radius::TC
    axis_ratio::TQ
    position_angle::TA
    intensity_scale::TI
    reference_temperature::TT
    temperature_power::TTP
    radial_power::TRP
    emissivity_index::TE
    reference_wavelength::TW
    wavelength_unit_m::TU
    variability::V
    line_of_sight_nodes::Int
end

function EnvelopeEmitter(;
    inner_radius=0.0,
    outer_radius,
    core_radius,
    axis_ratio=1.0,
    position_angle=0.0,
    intensity_scale=1.0,
    reference_temperature,
    temperature_power=0.0,
    radial_power=2.0,
    emissivity_index=1.0,
    reference_wavelength=4600.0,
    wavelength_unit_m=1e-9,
    variability=NoVariability(),
    line_of_sight_nodes::Integer=48,
)
    inner_radius >= 0 || throw(ArgumentError("envelope inner_radius must be non-negative"))
    outer_radius > inner_radius || throw(ArgumentError("envelope outer_radius must exceed inner_radius"))
    core_radius > 0 || throw(ArgumentError("envelope core_radius must be positive"))
    0 < axis_ratio <= 1 || throw(ArgumentError("envelope axis_ratio must lie in (0, 1]"))
    intensity_scale >= 0 || throw(ArgumentError("envelope intensity_scale must be non-negative"))
    reference_temperature > 0 || throw(ArgumentError("envelope reference_temperature must be positive"))
    temperature_power >= 0 || throw(ArgumentError("envelope temperature_power must be non-negative"))
    reference_wavelength > 0 || throw(ArgumentError("envelope reference_wavelength must be positive"))
    wavelength_unit_m > 0 || throw(ArgumentError("envelope wavelength_unit_m must be positive"))
    line_of_sight_nodes >= 2 || throw(ArgumentError("line_of_sight_nodes must be at least 2"))

    EnvelopeEmitter(
        inner_radius,
        outer_radius,
        core_radius,
        axis_ratio,
        position_angle,
        intensity_scale,
        reference_temperature,
        temperature_power,
        radial_power,
        emissivity_index,
        reference_wavelength,
        wavelength_unit_m,
        variability,
        Int(line_of_sight_nodes),
    )
end

emitter_variability(emitter::EnvelopeEmitter) = emitter.variability
source_spectrum(emitter::EnvelopeEmitter) = BlackbodySourceSpectrum(
    temperature=emitter.reference_temperature,
    emissivity_index=emitter.emissivity_index,
    reference_wavelength=emitter.reference_wavelength,
    wavelength_unit_m=emitter.wavelength_unit_m,
)
source_extent(emitter::EnvelopeEmitter) = _source_ellipse_extent(
    emitter.outer_radius,
    emitter.axis_ratio,
    emitter.position_angle,
)
source_radius(emitter::EnvelopeEmitter) = emitter.outer_radius
emitter_follows_body_position_angle(::EnvelopeEmitter) = true
emitter_line_of_sight_depth(::EnvelopeEmitter, x, y, t=0.0) = zero(x + y)

_default_grid_size(::EnvelopeEmitter) = 151

function emitter_support(emitter::EnvelopeEmitter, x, y, t=0.0)
    radius = _deprojected_emitter_radius(x, y, emitter.axis_ratio, emitter.position_angle)
    radius <= emitter.outer_radius
end

function intrinsic_surface_brightness(emitter::EnvelopeEmitter, x, y, wavelength, t=0.0)
    projected_radius = _deprojected_emitter_radius(
        x,
        y,
        emitter.axis_ratio,
        emitter.position_angle,
    )
    projected_radius < emitter.outer_radius || return zero(wavelength)
    maximum_depth = sqrt(max(
        zero(projected_radius),
        emitter.outer_radius^2 - projected_radius^2,
    ))
    depth_step = 2 * maximum_depth / emitter.line_of_sight_nodes
    wavelength_emissivity = (
        wavelength / emitter.reference_wavelength
    )^(-emitter.emissivity_index)
    brightness = zero(wavelength * emitter.intensity_scale)

    for index in 1:emitter.line_of_sight_nodes
        depth = -maximum_depth + (index - 0.5) * depth_step
        volume_radius = _scene_radial_coordinate(projected_radius, depth)
        if volume_radius >= emitter.inner_radius
            scaled_radius = sqrt(one(volume_radius) + (volume_radius / emitter.core_radius)^2)
            temperature = emitter.reference_temperature * scaled_radius^(-emitter.temperature_power)
            thermal = normalized_planck_radiance(
                wavelength,
                temperature,
                emitter.reference_wavelength,
                emitter.reference_temperature;
                wavelength_unit_m=emitter.wavelength_unit_m,
            )
            brightness += scaled_radius^(-emitter.radial_power) * thermal
        end
    end
    emitter.intensity_scale * depth_step * brightness * wavelength_emissivity
end

function _deprojected_emitter_radius(x, y, axis_ratio, position_angle)
    x_rotated, y_rotated = _rotated_coordinates(x, y, position_angle)
    _scene_radial_coordinate(x_rotated, y_rotated / axis_ratio)
end
