"""A spatially resolved source of monochromatic specific intensity."""
abstract type AbstractEmitter end

"""A time-dependent transformation of an emitter's surface brightness."""
abstract type AbstractVariability end

"""A wavelength-dependent relative specific-intensity law."""
abstract type AbstractSourceSpectrum end

"""No time-dependent source variability."""
struct NoVariability <: AbstractVariability end

"""A wavelength-independent source spectrum."""
struct GraySourceSpectrum <: AbstractSourceSpectrum end

"""
A Planck spectrum at `temperature` in kelvin, normalized to unity at
`reference_wavelength`. The default `emissivity_index=0` gives a pure blackbody.
For a modified blackbody, the emissivity scales as `(λ / λ_ref)^(-emissivity_index)`.
"""
struct BlackbodySourceSpectrum{T1<:Real,T2<:Real,T3<:Real,T4<:Real} <: AbstractSourceSpectrum
    temperature::T1
    emissivity_index::T2
    reference_wavelength::T3
    wavelength_unit_m::T4
end

function BlackbodySourceSpectrum(;
    temperature,
    emissivity_index=0.0,
    reference_wavelength=550.0,
    wavelength_unit_m=1e-9,
)
    isfinite(temperature) && temperature > 0 || throw(ArgumentError("temperature must be finite and positive"))
    isfinite(emissivity_index) || throw(ArgumentError("emissivity_index must be finite"))
    isfinite(reference_wavelength) && reference_wavelength > 0 ||
        throw(ArgumentError("reference_wavelength must be finite and positive"))
    isfinite(wavelength_unit_m) && wavelength_unit_m > 0 ||
        throw(ArgumentError("wavelength_unit_m must be finite and positive"))
    BlackbodySourceSpectrum(temperature, emissivity_index, reference_wavelength, wavelength_unit_m)
end

"""
    DustyCult.TabulatedSourceSpectrum(wavelengths, fluxes)

Sample a source spectrum by linear interpolation of flux per unit wavelength
(`F_lambda`). Use the same wavelength units as the bandpasses (normally nm).
The supplied scale is preserved. Requests outside the table raise an error.
"""
struct TabulatedSourceSpectrum{W<:Real,F<:Real} <: AbstractSourceSpectrum
    wavelengths::Vector{W}
    fluxes::Vector{F}

    function TabulatedSourceSpectrum(
        wavelengths::AbstractVector{W}, fluxes::AbstractVector{F},
    ) where {W<:Real,F<:Real}
        length(wavelengths) == length(fluxes) || throw(ArgumentError(
            "a source spectrum needs one flux per wavelength",
        ))
        length(wavelengths) >= 2 || throw(ArgumentError("a source spectrum needs at least two wavelengths"))
        all(x -> isfinite(x) && x > 0, wavelengths) || throw(ArgumentError(
            "source wavelengths must be finite and positive",
        ))
        grid = collect(wavelengths)
        all(i -> grid[i-1] < grid[i], 2:length(grid)) || throw(ArgumentError(
            "source wavelengths must be strictly increasing",
        ))
        all(x -> isfinite(x) && x >= 0, fluxes) || throw(ArgumentError(
            "source fluxes must be finite and non-negative",
        ))
        new{W,F}(grid, collect(fluxes))
    end
end

"""
Image-plane quadrature for one emitter.

Coordinates and weights may be vectors or matrices, but all arrays must have
the same shape. `mask` is deliberately independent of any fitted support so a
cache never captures parameter-dependent geometry.
"""
struct EmitterGrid{TX,TY,TW,TM}
    x::TX
    y::TY
    weights::TW
    mask::TM
end

function EmitterGrid(x, y, weights; mask=trues(size(x)))
    size(x) == size(y) == size(weights) == size(mask) ||
        throw(ArgumentError("emitter-grid coordinates, weights, and mask must have the same shape"))
    all(isfinite, weights) || throw(ArgumentError("emitter-grid weights must be finite"))
    all(>=(0), weights) || throw(ArgumentError("emitter-grid weights must be non-negative"))
    EmitterGrid(x, y, weights, mask)
end

function image_plane_grid(x_extent, y_extent=x_extent; n_x::Integer=101, n_y::Integer=n_x)
    n_x >= 2 || throw(ArgumentError("n_x must be at least 2"))
    n_y >= 2 || throw(ArgumentError("n_y must be at least 2"))
    x_extent > 0 || throw(ArgumentError("x_extent must be positive"))
    y_extent > 0 || throw(ArgumentError("y_extent must be positive"))

    dx = 2 * x_extent / n_x
    dy = 2 * y_extent / n_y
    xs = [-x_extent + (index - 0.5) * dx for index in 1:n_x]
    ys = [-y_extent + (index - 0.5) * dy for index in 1:n_y]
    x = [x_value for _ in ys, x_value in xs]
    y = [y_value for y_value in ys, _ in xs]
    EmitterGrid(x, y, fill(dx * dy, n_y, n_x))
end

source_spectrum(::AbstractEmitter) = GraySourceSpectrum()
emitter_variability(::AbstractEmitter) = NoVariability()

"""
Return the image-plane half-widths `(x_extent, y_extent)` required to render an
emitter. Emitting sources return positive values; `NoEmission` returns zeros.
"""
function source_extent end

"""Characteristic radius used by surface-variability maps."""
function source_radius(emitter::AbstractEmitter)
    x_extent, y_extent = source_extent(emitter)
    max(x_extent, y_extent)
end

"""Characteristic effective temperature, or `nothing` when it is undefined."""
function source_temperature(emitter::AbstractEmitter)
    spectrum = source_spectrum(emitter)
    spectrum isa BlackbodySourceSpectrum ? spectrum.temperature : nothing
end

_default_grid_size(::AbstractEmitter) = 101

"""
Construct the default image-plane quadrature for an emitter.

The mask remains parameter-independent. `surface_brightness` evaluates the
support so a cached grid can be reused while source parameters are sampled.
"""
function emitter_grid(emitter::AbstractEmitter;
    n::Integer=_default_grid_size(emitter), n_x::Integer=n, n_y::Integer=n)
    image_plane_grid(source_extent(emitter)...; n_x, n_y)
end

spectral_radiance(::GraySourceSpectrum, wavelength) = one(wavelength)

function spectral_radiance(spectrum::BlackbodySourceSpectrum, wavelength)
    blackbody = normalized_planck_radiance(
        wavelength,
        spectrum.temperature,
        spectrum.reference_wavelength;
        wavelength_unit_m=spectrum.wavelength_unit_m,
    )
    blackbody * (wavelength / spectrum.reference_wavelength)^(-spectrum.emissivity_index)
end

function spectral_radiance(spectrum::TabulatedSourceSpectrum, wavelength)
    i, fraction = _interpolation_interval(spectrum.wavelengths, wavelength, "source wavelength")
    flux = spectrum.fluxes
    (1 - fraction) * flux[i] + fraction * flux[i + 1]
end

"""Whether an image-plane coordinate lies on the emitter."""
emitter_support(::AbstractEmitter, x, y, t=0.0) = true

"""Static monochromatic surface brightness before source variability."""
function intrinsic_surface_brightness end

"""Multiplicative source-variability factor at a surface coordinate."""
brightness_modulation(::AbstractVariability, emitter, x, y, wavelength, t) = one(wavelength)

"""Additive source-variability brightness at a surface coordinate."""
additive_surface_brightness(::AbstractVariability, emitter, x, y, wavelength, t) = zero(wavelength)

function apply_source_variability(base_brightness, variability, emitter, x, y, wavelength, t)
    base_brightness * brightness_modulation(variability, emitter, x, y, wavelength, t) +
        additive_surface_brightness(variability, emitter, x, y, wavelength, t)
end

function surface_brightness(emitter::AbstractEmitter, x, y, wavelength, t=0.0)
    emitter_support(emitter, x, y, t) || return zero(wavelength)
    base = intrinsic_surface_brightness(emitter, x, y, wavelength, t)
    apply_source_variability(base, emitter_variability(emitter), emitter, x, y, wavelength, t)
end

function integrated_monochromatic_flux(emitter::AbstractEmitter, grid::EmitterGrid, wavelength, t=0.0)
    _integrate_emitter((x, y) -> 1, emitter, grid, wavelength, t, true)
end

# An optional, pre-zeroed buffer records the light in each ray for shadow imaging.
function _integrate_emitter(transmission::F, emitter, grid, wavelength, t, variable,
                            resolved=nothing) where {F}
    flux = zero(t + wavelength)
    for i in eachindex(grid.x)
        grid.mask[i] || continue
        x, y = grid.x[i], grid.y[i]
        if variable
            intensity = surface_brightness(emitter, x, y, wavelength, t)
        else
            emitter_support(emitter, x, y, t) || continue
            intensity = intrinsic_surface_brightness(emitter, x, y, wavelength, t)
        end
        iszero(intensity) && continue
        contribution = intensity * _pixel_transmission(transmission, i, x, y) * grid.weights[i]
        resolved === nothing || (resolved.flux[i] = contribution)
        flux += contribution
    end
    flux
end

function integrated_monochromatic_flux(
    emitter::AbstractEmitter,
    wavelength,
    t=0.0;
    grid=emitter_grid(emitter),
)
    integrated_monochromatic_flux(emitter, grid, wavelength, t)
end

"""Integrate an emitter over sampled wavelengths with caller-supplied weights."""
function integrated_band_flux(emitter::AbstractEmitter, grid::EmitterGrid, wavelengths, weights, t=0.0)
    length(wavelengths) == length(weights) ||
        throw(ArgumentError("wavelengths and weights must have the same length"))
    isempty(wavelengths) && throw(ArgumentError("a band integration needs at least one wavelength"))
    sum(
        weight * integrated_monochromatic_flux(emitter, grid, wavelength, t)
        for (wavelength, weight) in zip(wavelengths, weights)
    )
end

function _source_ellipse_extent(semi_major, axis_ratio, position_angle)
    semi_minor = semi_major * axis_ratio
    cosine = cos(position_angle)
    sine = sin(position_angle)
    (
        _scene_radial_coordinate(semi_major * cosine, semi_minor * sine),
        _scene_radial_coordinate(semi_major * sine, semi_minor * cosine),
    )
end
