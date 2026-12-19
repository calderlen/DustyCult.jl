"""
A density per unit volume in a medium's comoving Cartesian frame.
Define `volume_density(field, x, y, z, t)` and `volume_half_extents(field, t)`
for a custom bounded volume. The latter returns a tuple of positive half
widths enclosing all nonzero density. Use one consistent length unit for
positions and density so the ray integral has the material's column units.
"""
abstract type AbstractVolumeDensity <: AbstractDensityField end

_has_volume(field::AbstractDensityField) = field isa AbstractVolumeDensity
_has_volume(field::CompositeDensity) = any(_has_volume, field.fields)

"""Evaluate local volume density, with the optional time defaulting to zero."""
volume_density(f::AbstractVolumeDensity, x, y, z) = volume_density(f, x, y, z, 0.0)

"""Local half widths (x, y, z) of an enclosing box at time t."""
function volume_half_extents end

function _positive_axes(axes, label)
    length(axes) == 3 || throw(ArgumentError("$label must have three components"))
    for a in axes
        _density_require_positive(a, label)
    end
    promote(float(axes[1]), float(axes[2]), float(axes[3]))
end

"""
    VolumeDensity3D(density; half_extents)

A user function `density(x, y, z, t)` inside a box centered on the medium.
The function must return finite, nonnegative density. Outside the box the
density is zero. The scene motion supplies the translation and rotation.
"""
struct VolumeDensity3D{F,T} <: AbstractVolumeDensity
    density::F
    half_extents::NTuple{3,T}
    function VolumeDensity3D(density; half_extents)
        axes = _positive_axes(half_extents, "volume half extents")
        new{typeof(density),typeof(first(axes))}(density, axes)
    end
end

volume_half_extents(f::VolumeDensity3D, t) = f.half_extents

function volume_density(f::VolumeDensity3D, x, y, z, t)
    a, b, c = f.half_extents
    (abs(x) <= a && abs(y) <= b && abs(z) <= c) || return zero(x + y + z)
    rho = f.density(x, y, z, t)
    _density_require_nonnegative(rho, "volume density")
    rho
end

"""A uniform solid ellipsoid with local principal semi-axes and volume density."""
struct Ellipsoid3D{T} <: AbstractVolumeDensity
    semi_axes::NTuple{3,T}
    density::T
    function Ellipsoid3D(; semi_axes, density=1.0)
        _density_require_nonnegative(density, "ellipsoid density")
        a, b, c, rho = promote(_positive_axes(semi_axes, "ellipsoid semi-axes")..., density)
        new{typeof(a)}((a, b, c), rho)
    end
end

"""An equal-axis `Ellipsoid3D` with a closed-form chord integral."""
UniformSphere3D(; radius, density=1.0) =
    Ellipsoid3D(; semi_axes=(radius, radius, radius), density)

volume_half_extents(f::Ellipsoid3D, t) = f.semi_axes

function volume_density(f::Ellipsoid3D, x, y, z, t)
    a, b, c = f.semi_axes
    (x/a)^2 + (y/b)^2 + (z/c)^2 <= 1 ? f.density : zero(f.density)
end

"""A triaxial Gaussian truncated on the ellipsoid at `cutoff` standard deviations."""
struct GaussianCloud3D{T} <: AbstractVolumeDensity
    sigma::NTuple{3,T}
    peak_density::T
    cutoff::T
    function GaussianCloud3D(; sigma, peak_density=1.0, cutoff=6.0)
        _density_require_nonnegative(peak_density, "cloud peak density")
        _density_require_positive(cutoff, "cloud cutoff")
        axes = _positive_axes(sigma, "Gaussian widths")
        a, b, c, rho, n = promote(axes..., peak_density, cutoff)
        new{typeof(a)}((a, b, c), rho, n)
    end
end

volume_half_extents(f::GaussianCloud3D, t) = f.sigma .* f.cutoff

function volume_density(f::GaussianCloud3D, x, y, z, t)
    a, b, c = f.sigma
    q = (x/a)^2 + (y/b)^2 + (z/c)^2
    q <= f.cutoff^2 ? f.peak_density * exp(-q/2) : zero(q * f.peak_density)
end

"""
    RingedDisk3D(outer_radii, columns; half_height, inner_radius=0)

Concentric annuli of uniform density between z = ±half_height. Columns are
face-on integrals through both sides of the disk. A zero column leaves a gap.
Each boundary is intersected analytically, even for a very narrow annulus.
"""
struct RingedDisk3D{T,R,C} <: AbstractVolumeDensity
    outer_radii::R
    columns::C
    half_height::T
    inner_radius::T
    function RingedDisk3D(outer_radii, columns; half_height, inner_radius=0.0)
        _density_require_positive(half_height, "disk half height")
        _density_require_nonnegative(inner_radius, "inner disk radius")
        radii = outer_radii isa Tuple ? outer_radii : collect(outer_radii)
        levels = columns isa Tuple ? columns : collect(columns)
        radii isa Union{Tuple,AbstractVector} && levels isa Union{Tuple,AbstractVector} ||
            throw(ArgumentError("ring radii and columns must be one-dimensional sequences"))
        length(radii) == length(levels) > 0 ||
            throw(ArgumentError("supply a face-on column for each ring"))
        last = inner_radius
        for i in eachindex(radii)
            _density_require_positive(radii[i], "ring outer radius")
            radii[i] > last || throw(ArgumentError("ring radii must increase from inner_radius"))
            _density_require_nonnegative(levels[i], "ring column")
            last = radii[i]
        end
        h, r = promote(float(half_height), float(inner_radius))
        new{typeof(h),typeof(radii),typeof(levels)}(radii, levels, h, r)
    end
end

"""One finite, optionally hollow annulus with a specified face-on column."""
CylindricalDisk3D(; radius, half_height, column=1.0, inner_radius=0.0) =
    RingedDisk3D((radius,), (column,); half_height, inner_radius)

volume_half_extents(f::RingedDisk3D, t) =
    (last(f.outer_radii), last(f.outer_radii), f.half_height)

function volume_density(f::RingedDisk3D, x, y, z, t)
    r2 = x*x + y*y
    if abs(z) <= f.half_height && r2 >= f.inner_radius^2
        for i in eachindex(f.outer_radii)
            r2 <= f.outer_radii[i]^2 && return f.columns[i] / (2*f.half_height)
        end
    end
    zero(first(f.columns)/f.half_height)
end

# A positive core regularizes profiles that extend all the way to the axis.
function _validate_radial_range(inner, outer, core)
    _density_require_nonnegative(inner, "inner radius")
    _density_require_positive(outer, "outer radius")
    _density_require_nonnegative(core, "core radius")
    inner < outer || throw(ArgumentError("inner radius must be smaller than outer radius"))
    inner > 0 || core > 0 || throw(ArgumentError("supply a positive core or inner radius"))
end

# Integral of u^(1-p) from u_min to one. The expansion also gives the
# derivative with respect to p at p = 2 for ForwardDiff.
function _disk_area(inner, outer, core, slope)
    s2 = outer^2 + core^2
    logu = log((inner^2 + core^2)/s2)/2
    x = (2 - slope) * logu
    factor = abs(_scene_primal_value(x)) < 1e-5 ?
        1 + x/2 + x^2/6 + x^3/24 : expm1(x)/x
    -2pi * s2 * logu * factor
end

"""
    FlaredDisk3D(; radius, scale_height, inner_radius=0, core_radius=...,
                 column=nothing, dust_mass=nothing, slope=1, flaring_index=1,
                 warp_amplitude=0, phase=0, angular_speed=0, reference_time=0)

With u² = (r² + core_radius²)/(radius² + core_radius²), the face-on
column is column*u^(-slope) and H = scale_height*u^flaring_index. Scale
height and column refer to the outer edge. Supply either a column (default
one) or an integrated dust mass. With a cavity the default core is zero,
otherwise it is radius/4. The vertical Gaussian is normalized over ±6H.

The warp displaces the midplane by warp_amplitude*(r/radius)^2 times
sin(azimuth - phase - angular_speed*(t - reference_time)). Angles are in radians.
"""
struct FlaredDisk3D{T} <: AbstractVolumeDensity
    radius::T
    inner_radius::T
    core_radius::T
    column::T
    scale_height::T
    slope::T
    flaring_index::T
    warp_amplitude::T
    phase::T
    angular_speed::T
    reference_time::T
    function FlaredDisk3D(; radius, scale_height, inner_radius=0.0,
        core_radius=inner_radius > 0 ? 0.0 : radius/4,
        column=nothing, dust_mass=nothing, slope=1.0, flaring_index=1.0,
        warp_amplitude=0.0, phase=0.0, angular_speed=0.0, reference_time=0.0)
        _validate_radial_range(inner_radius, radius, core_radius)
        _density_require_positive(scale_height, "outer scale height")
        _density_require_nonnegative(flaring_index, "flaring index")
        for v in (slope, warp_amplitude, phase, angular_speed, reference_time)
            _density_require_finite(v, "disk parameter")
        end
        if dust_mass !== nothing
            column === nothing || throw(ArgumentError("choose column or dust_mass"))
            _density_require_nonnegative(dust_mass, "dust mass")
            column = dust_mass / _disk_area(inner_radius, radius, core_radius, slope)
        end
        sigma = something(column, 1.0)
        _density_require_nonnegative(sigma, "outer disk column")
        values = promote(float(radius), inner_radius, core_radius, sigma, scale_height,
                         slope, flaring_index, warp_amplitude, phase, angular_speed, reference_time)
        new{typeof(first(values))}(values...)
    end
end

"""A flared disk with a prescribed, optionally rotating vertical displacement."""
WarpedDisk3D(; warp_amplitude, kwargs...) = FlaredDisk3D(; warp_amplitude, kwargs...)

_disk_height_bound(f::FlaredDisk3D) = 6*f.scale_height + abs(f.warp_amplitude)
volume_half_extents(f::FlaredDisk3D, t) = (f.radius, f.radius, _disk_height_bound(f))

# Hoist the trigonometry and radial normalization out of the depth quadrature.
function _disk_profile(f, t)
    sine, cosine = sincos(f.phase + f.angular_speed*(t-f.reference_time))
    warp = f.warp_amplitude / f.radius^2
    # Check the full values including dual tangents before simplifying powers.
    simple = isone(f.slope) && isone(f.flaring_index)
    norm = f.column / (_GAUSSIAN_NORM_6*f.scale_height)
    (; sine, cosine, warp, simple, norm, invH=inv(f.scale_height),
       invr2=inv(f.radius^2 + f.core_radius^2))
end

const _GAUSSIAN_NORM_6 = sqrt(2pi) * 0.9999999980268247  # sqrt(2pi) * erf(6/sqrt(2))

@inline function _disk_density(f, profile, x, y, z)
    r2 = x*x + y*y
    u2 = (r2 + f.core_radius^2) * profile.invr2
    mid = iszero(profile.warp) ? zero(profile.warp) :
        profile.warp * _scene_radial_coordinate(x,y) * (y*profile.cosine - x*profile.sine)
    height = (z-mid)*profile.invH
    if profile.simple
        # For slope = flaring_index = 1 the square roots cancel exactly.
        uinv2 = inv(u2)
        dz2 = height^2 * uinv2
        dz2 > 36 && return zero(dz2)
        return profile.norm * uinv2 * exp(-0.5*dz2)
    end
    logu = log(u2)/2
    dz = height * exp(-f.flaring_index * logu)
    abs(dz) > 6 && return zero(dz)
    profile.norm * exp(-(f.slope + f.flaring_index)*logu - 0.5*dz^2)
end

function volume_density(f::FlaredDisk3D, x, y, z, t)
    f.inner_radius^2 <= x^2 + y^2 <= f.radius^2 || return zero(f.column + x + y + z)
    _disk_density(f, _disk_profile(f,t), x, y, z)
end

"""Spherical shell with a cored power law and a specified density at the outer edge."""
struct Envelope3D{T} <: AbstractVolumeDensity
    radius::T
    inner_radius::T
    core_radius::T
    density::T
    slope::T
    function Envelope3D(; radius, inner_radius=0.0, core_radius=inner_radius > 0 ? 0.0 : radius/4,
                        density=1.0, slope=2.0)
        _validate_radial_range(inner_radius, radius, core_radius)
        _density_require_nonnegative(density, "envelope density")
        _density_require_finite(slope, "envelope slope")
        args = promote(float(radius), inner_radius, core_radius, density, slope)
        new{typeof(first(args))}(args...)
    end
end

volume_half_extents(f::Envelope3D, t) = (f.radius, f.radius, f.radius)

function volume_density(f::Envelope3D, x, y, z, t)
    r2 = x*x + y*y + z*z
    f.inner_radius^2 <= r2 <= f.radius^2 || return zero(f.density + r2)
    f.density * ((r2 + f.core_radius^2)/(f.radius^2 + f.core_radius^2))^(-f.slope/2)
end

"""Exponential tail along local +x, with a Gaussian cross section truncated at six widths."""
struct DustTail3D{T} <: AbstractVolumeDensity
    length::T
    scale_length::T
    sigma_y::T
    sigma_z::T
    peak_density::T
    function DustTail3D(; length, scale_length, sigma_y, sigma_z=sigma_y, peak_density=1.0)
        for v in (length, scale_length, sigma_y, sigma_z)
            _density_require_positive(v, "tail dimension")
        end
        _density_require_nonnegative(peak_density, "tail peak density")
        args = promote(float(length), scale_length, sigma_y, sigma_z, peak_density)
        new{typeof(first(args))}(args...)
    end
end

volume_half_extents(f::DustTail3D, t) = (f.length, 6*f.sigma_y, 6*f.sigma_z)

function volume_density(f::DustTail3D, x, y, z, t)
    if 0 <= x <= f.length && abs(y) <= 6*f.sigma_y && abs(z) <= 6*f.sigma_z
        return f.peak_density * exp(-x/f.scale_length - 0.5*((y/f.sigma_y)^2 + (z/f.sigma_z)^2))
    end
    zero(f.peak_density + x + y + z)
end
