"""Wavelength-dependent interaction properties of an occulting or emitting medium."""
abstract type AbstractMaterial end

"""
    DustyCult.GrayMaterial(kappa_abs, kappa_sca; asymmetry=0)
    DustyCult.GrayMaterial(; extinction=1, albedo=0, asymmetry=0)

A wavelength-independent material. Opacities multiply the column density
returned by a density field, so their physical units are the reciprocal of
the column-density unit selected by the caller. `asymmetry` is the
Henyey--Greenstein scattering parameter and must lie strictly in `(-1, 1)`.
"""
struct GrayMaterial{TA,TS,TG} <: AbstractMaterial
    kappa_abs::TA
    kappa_sca::TS
    asymmetry::TG

    function GrayMaterial(kappa_abs::TA, kappa_sca::TS, asymmetry::TG) where {TA,TS,TG}
        _material_require_nonnegative_finite(kappa_abs, "absorption opacity")
        _material_require_nonnegative_finite(kappa_sca, "scattering opacity")
        _material_require_asymmetry(asymmetry)
        new{TA,TS,TG}(kappa_abs, kappa_sca, asymmetry)
    end
end

GrayMaterial(kappa_abs, kappa_sca; asymmetry=0.0) =
    GrayMaterial(kappa_abs, kappa_sca, asymmetry)

function GrayMaterial(; extinction=1.0, albedo=0.0, asymmetry=0.0)
    _material_require_nonnegative_finite(extinction, "extinction opacity")
    _material_require_unit_interval(albedo, "single-scattering albedo")
    GrayMaterial(extinction * (one(albedo) - albedo), extinction * albedo, asymmetry)
end

"""
Absorption and scattering power laws with
`kappa(lambda) = kappa(reference_wavelength) *
(lambda/reference_wavelength)^(-index)`. Independent indices allow the
single-scattering albedo to vary with wavelength.
"""
struct PowerLawMaterial{TA,TS,TL,TIA,TIS,TG} <: AbstractMaterial
    kappa_abs_reference::TA
    kappa_sca_reference::TS
    reference_wavelength::TL
    absorption_index::TIA
    scattering_index::TIS
    asymmetry::TG

    function PowerLawMaterial(
        kappa_abs_reference::TA,
        kappa_sca_reference::TS,
        reference_wavelength::TL,
        absorption_index::TIA,
        scattering_index::TIS,
        asymmetry::TG,
    ) where {TA,TS,TL,TIA,TIS,TG}
        _material_require_nonnegative_finite(kappa_abs_reference, "reference absorption opacity")
        _material_require_nonnegative_finite(kappa_sca_reference, "reference scattering opacity")
        _material_require_positive_finite(reference_wavelength, "reference wavelength")
        _material_require_finite(absorption_index, "absorption index")
        _material_require_finite(scattering_index, "scattering index")
        _material_require_asymmetry(asymmetry)
        new{TA,TS,TL,TIA,TIS,TG}(
            kappa_abs_reference,
            kappa_sca_reference,
            reference_wavelength,
            absorption_index,
            scattering_index,
            asymmetry,
        )
    end
end

function PowerLawMaterial(;
    extinction_reference=1.0,
    albedo=0.0,
    reference_wavelength=550.0,
    absorption_index=0.0,
    scattering_index=absorption_index,
    asymmetry=0.0,
)
    _material_require_nonnegative_finite(extinction_reference, "reference extinction opacity")
    _material_require_unit_interval(albedo, "reference single-scattering albedo")
    PowerLawMaterial(
        extinction_reference * (one(albedo) - albedo),
        extinction_reference * albedo,
        reference_wavelength,
        absorption_index,
        scattering_index,
        asymmetry,
    )
end

"""
    DustyCult.TabulatedDustMaterial(wavelengths, kappa_abs, kappa_sca; asymmetry=0)

Piecewise-linearly interpolated dust properties. Values outside the wavelength
table are clamped to the nearest endpoint. `asymmetry` may be a scalar or one
value per wavelength.
"""
struct TabulatedDustMaterial{TW<:AbstractVector,TA<:AbstractVector,TS<:AbstractVector,TG<:AbstractVector} <: AbstractMaterial
    wavelengths::TW
    kappa_abs::TA
    kappa_sca::TS
    asymmetry::TG

    function TabulatedDustMaterial(
        wavelengths::TW,
        kappa_abs::TA,
        kappa_sca::TS,
        asymmetry::TG,
    ) where {TW<:AbstractVector,TA<:AbstractVector,TS<:AbstractVector,TG<:AbstractVector}
        count = length(wavelengths)
        count >= 2 || throw(ArgumentError("a tabulated material requires at least two wavelengths"))
        length(kappa_abs) == count || throw(ArgumentError("absorption opacity must match wavelengths"))
        length(kappa_sca) == count || throw(ArgumentError("scattering opacity must match wavelengths"))
        length(asymmetry) == count || throw(ArgumentError("asymmetry must match wavelengths"))
        all(isfinite, wavelengths) || throw(ArgumentError("tabulated wavelengths must be finite"))
        all(>(0), wavelengths) || throw(ArgumentError("tabulated wavelengths must be positive"))
        all(diff(wavelengths) .> 0) || throw(ArgumentError("tabulated wavelengths must be strictly increasing"))
        all(value -> isfinite(value) && value >= 0, kappa_abs) ||
            throw(ArgumentError("tabulated absorption opacities must be finite and non-negative"))
        all(value -> isfinite(value) && value >= 0, kappa_sca) ||
            throw(ArgumentError("tabulated scattering opacities must be finite and non-negative"))
        all(value -> isfinite(value) && -1 < value < 1, asymmetry) ||
            throw(ArgumentError("tabulated scattering asymmetries must lie in (-1, 1)"))
        new{TW,TA,TS,TG}(wavelengths, kappa_abs, kappa_sca, asymmetry)
    end
end

function TabulatedDustMaterial(wavelengths, kappa_abs, kappa_sca; asymmetry=0.0)
    wavelength_values = collect(wavelengths)
    absorption_values = collect(kappa_abs)
    scattering_values = collect(kappa_sca)
    asymmetry_values = asymmetry isa AbstractVector ? collect(asymmetry) : fill(asymmetry, length(wavelength_values))
    TabulatedDustMaterial(wavelength_values, absorption_values, scattering_values, asymmetry_values)
end

"""Absorption opacity per unit column density at `wavelength`."""
absorption_opacity(material::GrayMaterial, wavelength) =
    (_material_require_positive_finite(wavelength, "wavelength"); material.kappa_abs)

function absorption_opacity(material::PowerLawMaterial, wavelength)
    _material_require_positive_finite(wavelength, "wavelength")
    material.kappa_abs_reference *
        (wavelength / material.reference_wavelength)^(-material.absorption_index)
end

function absorption_opacity(material::TabulatedDustMaterial, wavelength)
    _material_require_positive_finite(wavelength, "wavelength")
    _material_linear_interpolate(material.wavelengths, material.kappa_abs, wavelength)
end

"""Scattering opacity per unit column density at `wavelength`."""
scattering_opacity(material::GrayMaterial, wavelength) =
    (_material_require_positive_finite(wavelength, "wavelength"); material.kappa_sca)

function scattering_opacity(material::PowerLawMaterial, wavelength)
    _material_require_positive_finite(wavelength, "wavelength")
    material.kappa_sca_reference *
        (wavelength / material.reference_wavelength)^(-material.scattering_index)
end

function scattering_opacity(material::TabulatedDustMaterial, wavelength)
    _material_require_positive_finite(wavelength, "wavelength")
    _material_linear_interpolate(material.wavelengths, material.kappa_sca, wavelength)
end

"""Total extinction opacity, equal to absorption plus scattering opacity."""
extinction_opacity(material::AbstractMaterial, wavelength) =
    absorption_opacity(material, wavelength) + scattering_opacity(material, wavelength)

"""Henyey--Greenstein asymmetry parameter at `wavelength`."""
scattering_asymmetry(material::GrayMaterial, wavelength) =
    (_material_require_positive_finite(wavelength, "wavelength"); material.asymmetry)

scattering_asymmetry(material::PowerLawMaterial, wavelength) =
    (_material_require_positive_finite(wavelength, "wavelength"); material.asymmetry)

function scattering_asymmetry(material::TabulatedDustMaterial, wavelength)
    _material_require_positive_finite(wavelength, "wavelength")
    _material_linear_interpolate(material.wavelengths, material.asymmetry, wavelength)
end

"""Single-scattering albedo at `wavelength`."""
function single_scattering_albedo(material::AbstractMaterial, wavelength)
    absorption = absorption_opacity(material, wavelength)
    scattering = scattering_opacity(material, wavelength)
    extinction = absorption + scattering
    iszero(extinction) ? zero(extinction) : scattering / extinction
end

albedo(material::AbstractMaterial, wavelength) = single_scattering_albedo(material, wavelength)

"""Normalized Henyey--Greenstein phase function in inverse steradians."""
function henyey_greenstein_phase(cos_scattering_angle, asymmetry)
    _material_require_finite(cos_scattering_angle, "cosine of the scattering angle")
    -1 <= cos_scattering_angle <= 1 ||
        throw(ArgumentError("cosine of the scattering angle must lie in [-1, 1]"))
    _material_require_asymmetry(asymmetry)
    g, mu = asymmetry, cos_scattering_angle
    # Both terms are nonnegative, even close to either scattering peak.
    base = g >= 0 ? (1 - g)^2 + 2g * (1 - mu) : (1 + g)^2 - 2g * (1 + mu)
    (1 - g) * (1 + g) / (4 * pi * base * sqrt(base))
end

phase_function(material::AbstractMaterial, cos_scattering_angle, wavelength) =
    henyey_greenstein_phase(cos_scattering_angle, scattering_asymmetry(material, wavelength))

"""Extinction optical depth through `column_density` of `material`."""
function material_optical_depth(material::AbstractMaterial, column_density, wavelength)
    _material_require_nonnegative_finite(column_density, "column density")
    column_density * extinction_opacity(material, wavelength)
end

material_transmission(material::AbstractMaterial, column_density, wavelength) =
    exp(-material_optical_depth(material, column_density, wavelength))

"""Single-interaction direct-beam fractions for a homogeneous column."""
function slab_interaction_fractions(material::AbstractMaterial, column_density, wavelength)
    transmitted = material_transmission(material, column_density, wavelength)
    interacted = one(transmitted) - transmitted
    scattering_fraction = single_scattering_albedo(material, wavelength)
    (
        transmitted=transmitted,
        absorbed=interacted * (one(scattering_fraction) - scattering_fraction),
        scattered=interacted * scattering_fraction,
    )
end

function _material_linear_interpolate(grid, values, coordinate)
    coordinate <= first(grid) && return first(values)
    coordinate >= last(grid) && return last(values)
    lower_index = searchsortedlast(grid, coordinate)
    fraction = (coordinate - grid[lower_index]) / (grid[lower_index + 1] - grid[lower_index])
    values[lower_index] + fraction * (values[lower_index + 1] - values[lower_index])
end

function _material_require_finite(value, name)
    isfinite(value) || throw(ArgumentError("$name must be finite"))
    nothing
end


function _material_require_positive_finite(value, name)
    isfinite(value) && value > 0 || throw(ArgumentError("$name must be finite and positive"))
    nothing
end


function _material_require_nonnegative_finite(value, name)
    isfinite(value) && value >= 0 || throw(ArgumentError("$name must be finite and non-negative"))
    nothing
end


function _material_require_unit_interval(value, name)
    isfinite(value) && 0 <= value <= 1 || throw(ArgumentError("$name must lie in [0, 1]"))
    nothing
end


function _material_require_asymmetry(value)
    isfinite(value) && -1 < value < 1 ||
        throw(ArgumentError("scattering asymmetry must lie in (-1, 1)"))
    nothing
end
