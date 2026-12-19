# Analytic scales in the same mass and length units as the binary orbit.
function _binary_scales(a, host, other, e)
    for x in (a, host, other)
        isfinite(x) && x > 0 || throw(ArgumentError("separation and masses must be positive and finite"))
    end
    0 <= e < 1 || throw(ArgumentError("eccentricity must lie in [0, 1)"))
    a*(1-e)
end

"""Small-mass-ratio Hill estimate. For eccentric orbits use the periastron heuristic."""
function hill_radius(a, host, other; eccentricity=0.0)
    r = _binary_scales(a, host, other, eccentricity)
    r*cbrt(host/(3*other))
end

"""Eggleton (1983) volume-equivalent lobe. Nonzero eccentricity uses periastron as an estimate."""
function roche_lobe_radius(a, host, other; eccentricity=0.0)
    r = _binary_scales(a, host, other, eccentricity)
    u = cbrt(host/other)
    r*0.49*u^2/(0.6*u^2 + log1p(u))
end

"""Circumstellar outer edge from Pichardo et al. (2005), equation 6. Supply the semimajor axis."""
function tidal_truncation_radius(a, host, other; eccentricity=0.0)
    _binary_scales(a, host, other, eccentricity)
    f = host/(host+other)
    0.01 <= f <= 0.99 && eccentricity <= 0.9 ||
        throw(ArgumentError("circumstellar fit requires host mass fraction 0.01–0.99 and e ≤ 0.9"))
    # Tables 1 and 3 use q_i = M_host/M_other (eq. 5) in the correction.
    # The mass fraction f above only specifies the fitted range.
    0.733*roche_lobe_radius(a,host,other)*(1-eccentricity)^1.20*(host/other)^0.07
end

"""Circumbinary inner edge from Pichardo et al. (2008). Both mass fractions must be at least 0.1."""
function circumbinary_inner_radius(a, m1, m2; eccentricity=0.0)
    _binary_scales(a,m1,m2,eccentricity)
    f = m2/(m1+m2)
    0.1 <= f <= 0.9 && eccentricity <= 0.9 ||
        throw(ArgumentError("circumbinary fit requires mass fraction 0.1–0.9 and e ≤ 0.9"))
    # The fractional power has no finite eccentricity derivative at the endpoint.
    e_term = iszero(_scene_primal_value(eccentricity)) ? zero(eccentricity) : eccentricity^0.32
    1.93*a*(1 + 1.01*e_term)*(f*(1-f))^0.043
end

"""All three coplanar tidal edges for one binary."""
function tidal_edges(a, m1, m2, e=0.0)
    (primary=tidal_truncation_radius(a,m1,m2; eccentricity=e),
     secondary=tidal_truncation_radius(a,m2,m1; eccentricity=e),
     cavity=circumbinary_inner_radius(a,m1,m2; eccentricity=e))
end

tidal_edges(pair::BarycentricKeplerPair) = tidal_edges(pair.relative_orbit.semi_major_axis,
    pair.primary_mass, pair.secondary_mass, pair.relative_orbit.eccentricity)

"""
    GravityConstraint(pair, host; prescription=:tidal, mode=:truncate, extent=nothing)
    GravityConstraint(; inner_radius=0, outer_radius=Inf, mode=:truncate, ...)

Define a radial bound about the medium's local origin. Place the medium at
the host with its motion. The pair supplies scales only. Hosts are :primary,
:secondary and :circumbinary. Tidal limits are cylindrical. Hill and Roche
limits approximate spheres. For warning or rejection, supply a nominal
(inner, outer) extent for fields without a known disk radius.
"""
struct GravityConstraint{T,E}
    inner_radius::T
    outer_radius::T
    geometry::Symbol
    mode::Symbol
    prescription::Symbol
    extent::E

    function GravityConstraint(; inner_radius=0., outer_radius=Inf, geometry=:cylindrical,
                               mode=:truncate, prescription=:manual, extent=nothing)
        _density_require_nonnegative(inner_radius,"inner limit")
        outer_radius > inner_radius || throw(ArgumentError("outer limit must exceed inner limit"))
        geometry in (:spherical,:cylindrical) || throw(ArgumentError("unknown gravity geometry"))
        mode in (:none,:warn,:truncate,:reject) || throw(ArgumentError("unknown gravity mode"))
        if extent !== nothing
            length(extent) == 2 && 0 <= extent[1] < extent[2] && isfinite(extent[2]) ||
                throw(ArgumentError("extent must contain finite, increasing inner and outer radii"))
            extent = (extent[1],extent[2])
        end
        rin, rout = promote(float(inner_radius), float(outer_radius))
        new{typeof(rin),typeof(extent)}(rin,rout,geometry,mode,prescription,extent)
    end
end

function GravityConstraint(pair::BarycentricKeplerPair, host::Symbol;
                           prescription=:tidal, mode=:truncate, extent=nothing)
    a = pair.relative_orbit.semi_major_axis
    eccentricity = pair.relative_orbit.eccentricity
    m1, m2 = pair.primary_mass, pair.secondary_mass
    if host === :circumbinary
        prescription === :tidal || throw(ArgumentError("circumbinary disks use the tidal cavity"))
        inner_radius = circumbinary_inner_radius(a,m1,m2; eccentricity)
        return GravityConstraint(; inner_radius, mode, prescription, extent)
    end
    host in (:primary,:secondary) || throw(ArgumentError("unknown disk host"))
    m, other = host === :primary ? (m1,m2) : (m2,m1)
    radius = if prescription === :hill
        hill_radius(a,m,other; eccentricity)
    elseif prescription === :roche
        roche_lobe_radius(a,m,other; eccentricity)
    elseif prescription === :tidal
        tidal_truncation_radius(a,m,other; eccentricity)
    else
        throw(ArgumentError("prescription must be :hill, :roche or :tidal"))
    end
    geometry = prescription === :tidal ? :cylindrical : :spherical
    GravityConstraint(; outer_radius=radius, mode, geometry, prescription, extent)
end

# Warning and rejection use nominal edges. Logistic tails are not infinite disks.
_nominal_extent(f, geometry) = nothing
function _ring_extent(f, inner)
    i = findfirst(x -> !iszero(_scene_primal_value(x)),f.columns)
    j = findlast(x -> !iszero(_scene_primal_value(x)),f.columns)
    i === nothing && return (Inf,0.)
    (i == 1 ? inner : f.outer_radii[i-1], f.outer_radii[j])
end
_nominal_extent(f::FiniteDiskDensity,g) = _ring_extent(f,0.)
_nominal_extent(f::BoundedDensity,g) =
    (0., f.semi_major_axis + _scene_radial_coordinate(f.center_x,f.center_y))
function _nominal_extent(f::RingedDisk3D,g)
    r, R = _ring_extent(f,f.inner_radius)
    (r, g === :spherical && R > 0 ? sqrt(R^2+f.half_height^2) : R)
end
_nominal_extent(f::FlaredDisk3D,g) = (f.inner_radius,
    g === :spherical ? sqrt(f.radius^2+_disk_height_bound(f)^2) : f.radius)
_nominal_extent(f::Envelope3D,g) = (g === :spherical ? f.inner_radius : 0., f.radius)
function _nominal_extent(f::Union{Ellipsoid3D,GaussianCloud3D},g)
    a,b,c = volume_half_extents(f,0.)
    (0., g === :spherical ? max(a,b,c) : max(a,b))
end
function _nominal_extent(f::Union{DustTail3D,VolumeDensity3D},g)
    a,b,c = volume_half_extents(f,0.)
    (0., sqrt(a^2+b^2+(g === :spherical ? c^2 : 0)))
end
function _nominal_extent(f::CompositeDensity,g)
    inner, outer = Inf, 0.
    for (field,weight) in zip(f.fields,f.weights)
        iszero(_scene_primal_value(weight)) && continue
        extent = _nominal_extent(field,g)
        extent === nothing && return nothing
        inner, outer = min(inner,extent[1]), max(outer,extent[2])
    end
    (inner,outer)
end

function _gravity_report(field, g::GravityConstraint)
    extent = g.extent === nothing ? _nominal_extent(field,g.geometry) : g.extent
    fits = extent === nothing ? missing :
        extent[1] >= g.inner_radius && extent[2] <= g.outer_radius
    (; mode=g.mode, prescription=g.prescription, geometry=g.geometry,
       limits=(g.inner_radius,g.outer_radius), extent, fits)
end

function _check_gravity(field, g, id)
    (g === nothing || g.mode in (:none,:truncate)) && return
    report = _gravity_report(field,g)
    ismissing(report.fits) && throw(ArgumentError(
        "supply extent=(inner, outer) to evaluate the nominal gravity limits of $id"))
    if !report.fits && g.mode === :warn
        @warn "Medium $id extends outside its gravity limits" report
    end
end
