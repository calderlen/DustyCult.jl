"""Angular intensity profile with unit mean over a projected spherical disk."""
abstract type AbstractLimbDarkening end

"""Quadratic limb darkening with wavelength-independent coefficients. Zero coefficients give a uniform disk."""
struct QuadraticLimbDarkening{T1<:Real,T2<:Real} <: AbstractLimbDarkening
    u1::T1
    u2::T2

    function QuadraticLimbDarkening(u1::T1, u2::T2) where {T1<:Real,T2<:Real}
        isfinite(u1) && isfinite(u2) && u1 >= 0 && u1 + u2 <= 1 && u1 + 2u2 >= 0 ||
            throw(ArgumentError("quadratic limb darkening requires finite coefficients with u1 ≥ 0, u1 + u2 ≤ 1 and u1 + 2u2 ≥ 0"))
        new{T1,T2}(u1, u2)
    end
end

QuadraticLimbDarkening(; u1=0.0, u2=0.0) = QuadraticLimbDarkening(u1, u2)

"""
    DustyCult.TabulatedLimbDarkening(wavelengths, mu, intensities)

Each row of `intensities` gives the profile at one wavelength, with columns
ordered from the limb (`mu=0`) to the center (`mu=1`). Both axes must increase.
Normalize each row to unit projected mean before interpolating linearly in
both coordinates. The emitter's spectrum supplies the wavelength dependence
of the total flux. No extrapolation is performed.
"""
struct TabulatedLimbDarkening{T<:Real} <: AbstractLimbDarkening
    wavelengths::Vector{Float64}
    mu::Vector{Float64}
    intensities::Matrix{T}

    function TabulatedLimbDarkening(wavelengths, mu, intensities::AbstractMatrix{<:Real})
        wave = collect(Float64, wavelengths)
        angles = collect(Float64, mu)
        length(wave) >= 2 && all(x -> isfinite(x) && x > 0, wave) && all(diff(wave) .> 0) ||
            throw(ArgumentError("supply at least two finite, positive, strictly increasing wavelengths"))
        length(angles) >= 2 && first(angles) == 0 && last(angles) == 1 && all(diff(angles) .> 0) ||
            throw(ArgumentError("mu must increase strictly from 0 to 1"))
        size(intensities) == (length(wave), length(angles)) ||
            throw(ArgumentError("intensities must have one row per wavelength and one column per mu"))
        all(x -> isfinite(x) && x >= 0, intensities) ||
            throw(ArgumentError("limb intensities must be finite and non-negative"))

        profiles = Matrix{promote_type(Float64, eltype(intensities))}(intensities)
        for row in eachrow(profiles)
            # Exact 2 ∫ mu I(mu) dmu for the piecewise-linear angular profile.
            disk_mean = zero(eltype(profiles))
            for j in 1:length(angles)-1
                a, b = angles[j], angles[j + 1]
                disk_mean += (b - a) / 3 * ((2a + b) * row[j] + (a + 2b) * row[j + 1])
            end
            isfinite(disk_mean) && disk_mean > 0 ||
                throw(ArgumentError("each limb profile must have a positive finite disk mean"))
            row ./= disk_mean
        end
        new{eltype(profiles)}(wave, angles, profiles)
    end
end

# Fix the wavelength once per disk, before visiting the image pixels.
function _limb_profile(model::QuadraticLimbDarkening, wavelength)
    (; u1, u2) = model
    disk_mean = 1 - u1 / 3 - u2 / 6
    mu -> (1 - u1 * (1 - mu) - u2 * (1 - mu)^2) / disk_mean
end

function _limb_profile(model::TabulatedLimbDarkening, wavelength)
    wavelength === nothing && throw(ArgumentError("tabulated limb darkening requires a wavelength"))
    i, f = _interpolation_interval(model.wavelengths, wavelength, "limb-darkening wavelength")
    values = model.intensities
    function profile(mu)
        j, g = _interpolation_interval(model.mu, mu, "mu")
        left = (1 - f) * values[i, j] + f * values[i + 1, j]
        right = (1 - f) * values[i, j + 1] + f * values[i + 1, j + 1]
        (1 - g) * left + g * right
    end
end

"""Evaluate the brightness relative to the disk mean at viewing-angle cosine `mu`."""
function limb_darkening(model::AbstractLimbDarkening, mu, wavelength=nothing)
    0 <= _scene_primal_value(mu) <= 1 || throw(ArgumentError("mu must lie in [0, 1]"))
    _limb_profile(model, wavelength)(mu)
end
