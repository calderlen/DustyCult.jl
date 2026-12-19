function mu(x, y, R)
    r2 = x^2 + y^2
    r2 > R^2 && return 0.0
    sqrt(max(0.0, 1 - r2 / R^2))
end

function mu(x, y, star::StarParams)
    surface = stellar_surface_point(x, y, star)
    surface === nothing ? 0.0 : surface.mu
end

function limb_darkening(x::Real, y::Real, star::StarParams, wavelength=nothing)
    surface = stellar_surface_point(x, y, star)
    surface === nothing ? 0.0 : limb_darkening(star.limb_darkening, surface.mu, wavelength)
end

"""
Return the front-facing surface point and projected normal for a sky coordinate.

The gravity-darkened surface is represented by an oblate spheroid whose
equatorial radius is `star.R`. A star without gravity darkening is spherical.
`nothing` is returned outside the projected photosphere.
"""
function stellar_surface_point(x, y, star::StarParams)
    parameters = star.gravity_darkening
    if parameters === nothing
        radius_squared = star.R^2
        projected_squared = x^2 + y^2
        projected_squared > radius_squared && return nothing
        z = sqrt(max(zero(projected_squared), radius_squared - projected_squared))
        mu_local = z / star.R
        return (; x, y, z, mu=mu_local, spin_axis=(0.0, 0.0, 1.0))
    end

    equatorial_radius = star.R
    polar_radius = equatorial_radius * polar_radius_ratio(parameters)
    spin_axis = _spin_axis(parameters)
    spin_x, spin_y, spin_z = spin_axis
    inverse_equatorial_squared = inv(equatorial_radius^2)
    axis_delta = inv(polar_radius^2) - inverse_equatorial_squared
    projected_spin_coordinate = spin_x * x + spin_y * y

    quadratic_a = inverse_equatorial_squared + axis_delta * spin_z^2
    quadratic_b = 2 * axis_delta * spin_z * projected_spin_coordinate
    quadratic_c = (x^2 + y^2) * inverse_equatorial_squared + axis_delta * projected_spin_coordinate^2 - 1
    discriminant = quadratic_b^2 - 4 * quadratic_a * quadratic_c
    discriminant < 0 && return nothing

    z = (-quadratic_b + sqrt(max(zero(discriminant), discriminant))) / (2 * quadratic_a)
    spin_coordinate = projected_spin_coordinate + spin_z * z
    normal_x = x * inverse_equatorial_squared + axis_delta * spin_coordinate * spin_x
    normal_y = y * inverse_equatorial_squared + axis_delta * spin_coordinate * spin_y
    normal_z = z * inverse_equatorial_squared + axis_delta * spin_coordinate * spin_z
    normal_norm = sqrt(normal_x^2 + normal_y^2 + normal_z^2)
    mu_local = clamp(normal_z / normal_norm, 0.0, 1.0)

    (; x, y, z, mu=mu_local, spin_axis)
end

"""
Return the normalized projected-silhouette quadratic of a stellar photosphere.

For a gravity-darkened star this is the exact orthogonal projection of the
same oblate spheroid used by `stellar_surface_point`.  Consequently values at
or below one have exactly the same support as the emitting photosphere.  The
coordinates are relative to the stellar centroid.
"""
function stellar_projected_silhouette_quadratic(x, y, star::StarParams)
    parameters = star.gravity_darkening
    parameters === nothing && return (x^2 + y^2) / star.R^2

    equatorial_squared = star.R^2
    polar_squared = (star.R * polar_radius_ratio(parameters))^2
    spin_x, spin_y, _ = _spin_axis(parameters)
    axis_delta = polar_squared - equatorial_squared

    covariance_xx = equatorial_squared + axis_delta * spin_x^2
    covariance_xy = axis_delta * spin_x * spin_y
    covariance_yy = equatorial_squared + axis_delta * spin_y^2
    determinant = covariance_xx * covariance_yy - covariance_xy^2
    determinant > 0 || throw(DomainError(
        determinant,
        "projected stellar covariance must be positive definite",
    ))

    (
        covariance_yy * x^2 -
        2 * covariance_xy * x * y +
        covariance_xx * y^2
    ) / determinant
end

"""Local effective gravity divided by the polar effective gravity."""
function effective_gravity_ratio(x, y, star::StarParams)
    parameters = star.gravity_darkening
    parameters === nothing && return stellar_surface_point(x, y, star) === nothing ? 0.0 : 1.0
    surface = stellar_surface_point(x, y, star)
    surface === nothing && return 0.0

    _effective_gravity_ratio(surface, star, parameters)
end

function _effective_gravity_ratio(surface, star, parameters)
    equatorial_radius = star.R
    x_normalized = surface.x / equatorial_radius
    y_normalized = surface.y / equatorial_radius
    z_normalized = surface.z / equatorial_radius
    spin_x, spin_y, spin_z = surface.spin_axis
    radius = sqrt(x_normalized^2 + y_normalized^2 + z_normalized^2)
    inverse_radius_cubed = inv(radius^3)
    spin_coordinate = spin_x * x_normalized + spin_y * y_normalized + spin_z * z_normalized
    perpendicular_x = x_normalized - spin_coordinate * spin_x
    perpendicular_y = y_normalized - spin_coordinate * spin_y
    perpendicular_z = z_normalized - spin_coordinate * spin_z
    rotation_squared = parameters.rotation_fraction^2

    gravity_x = -x_normalized * inverse_radius_cubed + rotation_squared * perpendicular_x
    gravity_y = -y_normalized * inverse_radius_cubed + rotation_squared * perpendicular_y
    gravity_z = -z_normalized * inverse_radius_cubed + rotation_squared * perpendicular_z
    effective_gravity = sqrt(gravity_x^2 + gravity_y^2 + gravity_z^2)
    polar_gravity = inv(polar_radius_ratio(parameters)^2)
    max(effective_gravity / polar_gravity, eps(Float64))
end

function local_effective_temperature(x, y, star::StarParams)
    parameters = star.gravity_darkening
    parameters === nothing && throw(ArgumentError("star does not have gravity darkening configured"))
    surface = stellar_surface_point(x, y, star)
    surface === nothing && return 0.0
    parameters.polar_temperature * _effective_gravity_ratio(surface, star, parameters)^parameters.beta
end

"""
Relative local surface brightness produced by gravity darkening.

Without a wavelength this is the bolometric `T^4` contrast. At a wavelength it
is the Planck specific-intensity ratio relative to the pole.
"""
function gravity_darkening_factor(x, y, star::StarParams, wavelength=nothing)
    surface = stellar_surface_point(x, y, star)
    surface === nothing ? 0.0 : _gravity_darkening_factor(surface, star, wavelength)
end

function I(x, y, star::StarParams, wavelength=nothing)
    surface = stellar_surface_point(x, y, star)
    surface === nothing && return 0.0
    gravity_factor = _gravity_darkening_factor(surface, star, wavelength)
    star.I0 * limb_darkening(star.limb_darkening, surface.mu, wavelength) * gravity_factor
end

function _gravity_darkening_factor(surface, star, wavelength)
    parameters = star.gravity_darkening
    parameters === nothing && return 1.0
    temperature_ratio = _effective_gravity_ratio(surface, star, parameters)^parameters.beta
    wavelength === nothing && return temperature_ratio^4
    planck_temperature_contrast(
        wavelength, parameters.polar_temperature * temperature_ratio, parameters.polar_temperature;
        wavelength_unit_m=parameters.wavelength_unit_m,
    )
end

function _spin_axis(parameters::GravityDarkeningParams)
    sin_inclination = sin(parameters.inclination)
    (
        sin_inclination * cos(parameters.position_angle),
        sin_inclination * sin(parameters.position_angle),
        cos(parameters.inclination),
    )
end
