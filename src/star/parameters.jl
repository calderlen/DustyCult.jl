"""
Gravity-darkening parameters for a uniformly rotating oblate star.

`rotation_fraction` is the angular rotation rate divided by the equatorial
breakup rate. `beta` is defined by `T_eff ∝ g_eff^beta`. The projected spin
axis has inclination zero when viewed pole-on, and `position_angle` is measured
counterclockwise from the positive sky-plane x axis. Wavelengths are converted
to meters with `wavelength_unit_m` for the monochromatic Planck contrast.

When `polar_radius_ratio` is omitted, an oblate Roche approximation
`R_p/R_eq = 1 / (1 + rotation_fraction^2 / 2)` is used.
"""
struct GravityDarkeningParams{T1<:Real,T2<:Real,T3<:Real,T4<:Real,T5<:Real,T6,T7<:Real}
    rotation_fraction::T1
    beta::T2
    inclination::T3
    position_angle::T4
    polar_temperature::T5
    polar_radius_ratio::T6
    wavelength_unit_m::T7

    function GravityDarkeningParams(
        rotation_fraction::T1,
        beta::T2,
        inclination::T3,
        position_angle::T4,
        polar_temperature::T5,
        polar_radius_ratio::T6,
        wavelength_unit_m::T7,
    ) where {T1<:Real,T2<:Real,T3<:Real,T4<:Real,T5<:Real,T6,T7<:Real}
        isfinite(rotation_fraction) && 0 <= rotation_fraction < 1 || throw(ArgumentError(
            "rotation_fraction must be finite and lie in [0, 1)",
        ))
        isfinite(beta) && beta >= 0 || throw(ArgumentError(
            "gravity-darkening beta must be finite and non-negative",
        ))
        isfinite(inclination) && 0 <= inclination <= pi || throw(ArgumentError(
            "gravity-darkening inclination must be finite and lie in [0, pi]",
        ))
        isfinite(position_angle) || throw(ArgumentError(
            "gravity-darkening position_angle must be finite",
        ))
        isfinite(polar_temperature) && polar_temperature > 0 || throw(ArgumentError(
            "gravity-darkening polar_temperature must be finite and positive",
        ))
        if polar_radius_ratio !== nothing
            polar_radius_ratio isa Real || throw(ArgumentError(
                "polar_radius_ratio must be nothing or real",
            ))
            isfinite(polar_radius_ratio) && 0 < polar_radius_ratio <= 1 || throw(ArgumentError(
                "polar_radius_ratio must be finite and lie in (0, 1]",
            ))
        end
        isfinite(wavelength_unit_m) && wavelength_unit_m > 0 || throw(ArgumentError(
            "gravity-darkening wavelength_unit_m must be finite and positive",
        ))
        new{T1,T2,T3,T4,T5,T6,T7}(
            rotation_fraction,
            beta,
            inclination,
            position_angle,
            polar_temperature,
            polar_radius_ratio,
            wavelength_unit_m,
        )
    end
end

function GravityDarkeningParams(;
    rotation_fraction,
    beta=0.25,
    inclination=pi / 2,
    position_angle=0.0,
    polar_temperature,
    polar_radius_ratio=nothing,
    wavelength_unit_m=1e-9,
)
    promoted = promote(
        rotation_fraction,
        beta,
        inclination,
        position_angle,
        polar_temperature,
        wavelength_unit_m,
    )
    promoted_polar_ratio = polar_radius_ratio === nothing ? nothing : convert(typeof(first(promoted)), polar_radius_ratio)
    GravityDarkeningParams(
        promoted[1],
        promoted[2],
        promoted[3],
        promoted[4],
        promoted[5],
        promoted_polar_ratio,
        promoted[6],
    )
end

"""Stellar radius, disk-mean intensity scale before gravity darkening, and surface profiles."""
struct StarParams{T1<:Real,T2<:Real,L<:AbstractLimbDarkening,G}
    R::T1
    I0::T2
    limb_darkening::L
    gravity_darkening::G

    function StarParams(
        radius::T1,
        intensity::T2,
        limb_darkening::L,
        gravity_darkening::G,
    ) where {T1<:Real,T2<:Real,L<:AbstractLimbDarkening,G}
        isfinite(radius) && radius > 0 || throw(ArgumentError(
            "stellar radius must be finite and positive",
        ))
        isfinite(intensity) && intensity >= 0 || throw(ArgumentError(
            "stellar intensity must be finite and non-negative",
        ))
        gravity_darkening === nothing || gravity_darkening isa GravityDarkeningParams ||
            throw(ArgumentError(
                "gravity_darkening must be nothing or GravityDarkeningParams",
            ))
        new{T1,T2,L,G}(radius, intensity, limb_darkening, gravity_darkening)
    end
end

function StarParams(;
    R=1.0,
    I0=1.0,
    limb_darkening=QuadraticLimbDarkening(),
    gravity_darkening=nothing,
)
    StarParams(R, I0, limb_darkening, gravity_darkening)
end

function polar_radius_ratio(parameters::GravityDarkeningParams)
    something(
        parameters.polar_radius_ratio,
        inv(1 + parameters.rotation_fraction^2 / 2),
    )
end
