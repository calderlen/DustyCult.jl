# A ray is o + s*d in the medium's local frame. Rigid motions preserve
# length, so d is a unit vector and the integration variable is distance.
# A ray starting at the emitting surface uses s >= minimum_foreground_separation.
# A column through the whole volume (e.g. isothermal slab emission) uses -Inf.

# Fixed Gauss–Legendre nodes, independent of fitted parameters. Store pairs in
# a vector so compilation cost is independent of the chosen quadrature order.
function _legendre_rule(n)
    n >= 1 || throw(ArgumentError("volume_samples must be positive"))
    rule = Vector{Tuple{Float64,Float64}}(undef, n)
    for i in 1:cld(n, 2)
        x = cospi((i - 0.25)/(n + 0.5))
        for iter in 1:50
            p, prev = x, 1.0
            for k in 2:n
                p, prev = ((2k-1)*x*p - (k-1)*prev)/k, p
            end
            dp = n*(prev - x*p)/(1-x*x)
            step = p/dp
            if abs(step) <= 2eps(Float64)
                w = 2/((1-x*x)*dp^2)
                rule[i] = (-x, w)
                rule[n+1-i] = (x, w)
                break
            end
            iter == 50 && error("Gauss–Legendre root did not converge")
            x -= step
        end
    end
    rule
end

const _STANDARD_RULES = map(_legendre_rule, (8, 16, 32, 64, 128))

function _volume_rule(n)
    for (i, size) in enumerate((8, 16, 32, 64, 128))
        size == n && return _STANDARD_RULES[i]
    end
    _legendre_rule(n)
end

# Parallel rays include exactly edge-on planes represented with cos(pi/2).
_parallel(x) = abs(_scene_primal_value(x)) <= 8eps(Float64)

@inline function _slab(o, d, a, b)
    if _parallel(d)
        inf = oftype(float(o+d+a+b), Inf)
        return a <= o <= b ? (-inf, inf) : nothing
    end
    minmax((a-o)/d, (b-o)/d)
end

@inline function _clip(interval, limits)
    (interval === nothing || limits === nothing) && return nothing
    lo, hi = max(interval[1], limits[1]), min(interval[2], limits[2])
    _scene_primal_value(hi) > _scene_primal_value(lo) ? (lo, hi) : nothing
end

# Cross products give a stable perpendicular distance even when a small
# occulter is far from the source. A tangent has zero path length.
@inline function _ball(o, d, radius)
    a = scene_dot(d, d)
    perp = scene_cross(o, d)
    delta = radius^2*a - scene_dot(perp, perp)
    _scene_primal_value(delta) > 0 || return nothing
    center = -scene_dot(o, d)/a
    width = sqrt(delta)/a
    (center-width, center+width)
end

@inline function _cylinder(o, d, radius)
    if _parallel(d.x) && _parallel(d.y)
        inf = oftype(float(o.x+d.x+radius), Inf)
        return o.x^2 + o.y^2 <= radius^2 ? (-inf, inf) : nothing
    end
    a = d.x^2 + d.y^2
    delta = radius^2*a - (o.x*d.y - o.y*d.x)^2
    _scene_primal_value(delta) > 0 || return nothing
    center = -(o.x*d.x + o.y*d.y)/a
    width = sqrt(delta)/a
    (center-width, center+width)
end

@inline _span(interval) = interval === nothing ? 0.0 : interval[2] - interval[1]

# A clipped segment uses both ends. The usual unbounded ray starts at smin.
_limits(smin::Real) = (smin, Inf)
_limits(segment::Tuple) = segment

# Spatially varying survival or temperature needs a sample of the material
# along the ray. Retain the analytic integrals for constant coefficients.
struct _DustQuadrature{R,F}
    nodes::R
    sample::F
end

function _integral(rho, interval, o, d, rule::_DustQuadrature)
    mid = (interval[1] + interval[2])/2
    half = (interval[2] - interval[1])/2
    total = zero(mid + o.x)
    for (node, weight) in rule.nodes
        s = mid + half*node
        x, y, z = o.x+s*d.x, o.y+s*d.y, o.z+s*d.z
        total += rule.sample(s, x, y, z, half*weight*rho(x,y,z))
    end
    total
end

function _integral(rho, interval, o, d, rule)
    mid = (interval[1] + interval[2])/2
    half = (interval[2] - interval[1])/2
    total = zero(mid + o.x)
    for (node, weight) in rule
        s = mid + half*node
        total += weight*rho(o.x+s*d.x, o.y+s*d.y, o.z+s*d.z)
    end
    half*total
end

# Integrate the two sides of a cavity independently. Sampling across the
# empty center would miss narrow annuli and give incorrect radius gradients.
function _outside_hole(rho::F, interval, hole, o, d, rule) where {F}
    gap = _clip(interval, hole)
    gap === nothing && return _integral(rho, interval, o, d, rule)
    total = zero(interval[1] + interval[2] + o.x)
    if interval[1] < gap[1]
        total += _integral(rho, (interval[1], gap[1]), o, d, rule)
    end
    if gap[2] < interval[2]
        total += _integral(rho, (gap[2], interval[2]), o, d, rule)
    end
    total
end

function _box_span(f, axes, o, d, limits)
    a, b, c = axes
    xmin = f isa DustTail3D ? zero(a) : -a
    span = _clip(limits, _slab(o.x, d.x, xmin, a))
    span = _clip(span, _slab(o.y, d.y, -b, b))
    _clip(span, _slab(o.z, d.z, -c, c))
end

function _ray_column(f::AbstractVolumeDensity, o, d, t, smin, rule)
    axes = volume_half_extents(f, t)
    span = _box_span(f, axes, o, d, _limits(smin))
    span === nothing && return zero(o.x + sum(axes))
    _integral((x,y,z) -> volume_density(f,x,y,z,t), span, o, d, rule)
end

_rescale(v, axes) = SceneVector3(v.x/axes[1], v.y/axes[2], v.z/axes[3])

function _ray_column(f::Ellipsoid3D, o, d, t, smin, rule)
    local_o, local_d = _rescale(o, f.semi_axes), _rescale(d, f.semi_axes)
    chord = _clip(_limits(smin), _ball(local_o, local_d, 1))
    if rule isa _DustQuadrature && chord !== nothing
        return _integral((x,y,z) -> f.density, chord, o,d,rule)
    end
    f.density * _span(chord)
end

import Distributions

function _ray_column(f::GaussianCloud3D, o, d, t, smin, rule)
    u, v = _rescale(o,f.sigma), _rescale(d,f.sigma)
    chord = _clip(_limits(smin), _ball(u,v,f.cutoff))
    chord === nothing && return zero(f.peak_density + o.x)
    rule isa _DustQuadrature && return _integral((x,y,z) -> volume_density(f,x,y,z,t),
                                                  chord, o,d,rule)
    speed = scene_norm(v)
    along = scene_dot(u,v)/speed
    cross = scene_cross(u,v)
    peak = f.peak_density * exp(-scene_dot(cross,cross)/(2speed^2))
    a, b = speed*chord[1] + along, speed*chord[2] + along
    normal = Distributions.Normal()
    area = a > 0 ? Distributions.ccdf(normal,a) - Distributions.ccdf(normal,b) :
                   Distributions.cdf(normal,b) - Distributions.cdf(normal,a)
    peak * sqrt(2pi) * area / speed
end

function _ray_column(f::RingedDisk3D, o, d, t, smin, rule)
    slab = _clip(_limits(smin), _slab(o.z, d.z, -f.half_height, f.half_height))
    total = zero(o.x + f.half_height + first(f.columns) + first(f.outer_radii))
    slab === nothing && return total
    if rule isa _DustQuadrature
        if _parallel(d.x) && _parallel(d.y)
            rho = volume_density(f,o.x,o.y,zero(o.z),t)
            return _integral((x,y,z) -> rho, slab, o,d,rule)
        end
        hole = f.inner_radius > 0 ? _cylinder(o,d,f.inner_radius) : nothing
        for i in eachindex(f.outer_radii)
            edge = _cylinder(o,d,f.outer_radii[i])
            span = _clip(slab,edge)
            if span !== nothing && !iszero(f.columns[i])
                level = f.columns[i]/(2*f.half_height)
                total += _outside_hole((x,y,z) -> level,span,hole,o,d,rule)
            end
            hole = edge
        end
        return total
    end
    if _parallel(d.x) && _parallel(d.y)
        return _span(slab) * volume_density(f, o.x, o.y, zero(o.z), t)
    end
    inner = f.inner_radius > 0 ? _span(_clip(slab, _cylinder(o,d,f.inner_radius))) : zero(total)
    for i in eachindex(f.outer_radii)
        outer = _span(_clip(slab, _cylinder(o,d,f.outer_radii[i])))
        total += f.columns[i] * (outer-inner)
        inner = outer
    end
    total / (2*f.half_height)
end

function _ray_column(f::Envelope3D, o, d, t, smin, rule)
    span = _clip(_limits(smin), _ball(o,d,f.radius))
    span === nothing && return zero(o.x + f.density)
    hole = f.inner_radius > 0 ? _ball(o,d,f.inner_radius) : nothing
    _outside_hole((x,y,z) -> volume_density(f,x,y,z,t), span, hole, o, d, rule)
end

# Tighten the vertical bounds using the radii actually visited by the ray.
# The largest radius is at one of the segment endpoints. Over this interval
# H <= H(rmax), and |grad(z_warp)| <= 2 |amplitude| rmax / radius².
# This prevents the nodes from skipping a narrow inner layer in a nearly
# face-on view. Every iteration preserves the entire nonzero support.
@inline function _disk_interval(f, profile, o, d, span)
    _parallel(d.z) && return span
    for _ in 1:3
        a, b = span
        r2 = max((o.x+a*d.x)^2 + (o.y+a*d.y)^2, (o.x+b*d.x)^2 + (o.y+b*d.y)^2)
        r2 < f.inner_radius^2 && return nothing
        r2 >= f.radius^2 && iszero(profile.warp) && return span
        h = f.scale_height * ((r2 + f.core_radius^2)*profile.invr2)^(f.flaring_index/2)
        zmid, spread = zero(h), zero(h)
        if !iszero(profile.warp)
            mid = (a+b)/2
            x, y = o.x + mid*d.x, o.y + mid*d.y
            zmid = profile.warp * _scene_radial_coordinate(x,y) * (y*profile.cosine - x*profile.sine)
            rmax = iszero(_scene_primal_value(r2)) ? zero(r2) : sqrt(r2)
            spread = abs(profile.warp)*(b-a)*_scene_radial_coordinate(d.x,d.y)*rmax
        end
        tighter = _clip(span, _slab(o.z, d.z, zmid-6h-spread, zmid+6h+spread))
        tighter === nothing && return nothing
        _span(tighter) >= 0.9*(b-a) && return tighter
        span = tighter
    end
    span
end

function _ray_column(f::FlaredDisk3D, o, d, t, smin, rule)
    Z = _disk_height_bound(f)
    span = _clip(_limits(smin), _slab(o.z,d.z,-Z,Z))
    span = _clip(span, _cylinder(o,d,f.radius))
    empty = zero(o.x + f.column + t)
    span === nothing && return empty
    profile = _disk_profile(f,t)
    span = _disk_interval(f, profile, o, d, span)
    span === nothing && return empty
    face_on = _parallel(d.x) && _parallel(d.y)
    hole = !face_on && f.inner_radius > 0 ? _cylinder(o,d,f.inner_radius) : nothing
    _outside_hole((x,y,z) -> _disk_density(f,profile,x,y,z), span, hole, o, d, rule)
end

# Projected screens already specify line-of-sight columns. No inclination
# multiplier applies to their two-dimensional density.
@inline function _screen_distance(o, d, smin)
    _parallel(d.z) && return nothing
    s = -o.z/d.z
    s > smin ? s : nothing
end

@inline function _screen_coordinates(o, d, smin)
    s = _screen_distance(o, d, smin)
    s === nothing && return nothing
    (o.x+s*d.x, o.y+s*d.y)
end

function _screen_column(f, o, d, t, smin)
    xy = _screen_coordinates(o, d, smin)
    xy === nothing ? zero(o.x) : projected_column_density(f, xy[1], xy[2], t)
end

_ray_column(f::AbstractDensityField, o, d, t, smin, rule) = _screen_column(f, o, d, t, smin)

function _ray_column(f::CompositeDensity, o, d, t, smin, rule)
    _has_volume(f) || return _screen_column(f, o, d, t, smin)
    sum(map(f.fields, f.weights) do field, weight
        weight * _ray_column(field, o, d, t, smin, rule)
    end)
end

"""
    ray_column_density(field, origin, direction, t=0; minimum_distance=0, volume_samples=64)

Column along a forward ray in the field's local frame. Supply three-tuples
or SceneVector3 coordinates. The direction is normalized internally.
"""
function ray_column_density(field::AbstractDensityField, origin, direction, t=0.0;
                            minimum_distance=0.0, volume_samples::Integer=64)
    _density_require_nonnegative(minimum_distance, "minimum ray distance")
    o = origin isa SceneVector3 ? origin : SceneVector3(origin)
    d = direction isa SceneVector3 ? direction : SceneVector3(direction)
    all(isfinite, Tuple(o)) || throw(ArgumentError("ray origin must be finite"))
    speed = scene_norm(d)
    _density_require_positive(speed, "ray direction norm")
    _ray_column(field, o, d/speed, t, minimum_distance, _volume_rule(volume_samples))
end

# Local face-on column, e.g. for medium_interaction outside a scene.
# Rendering a volume always uses its actual 3-D pose and the source depth.
function projected_column_density(f::AbstractVolumeDensity, x, y, t; volume_samples::Integer=64)
    _ray_column(f, SceneVector3(x,y,0.0), SceneVector3(0.,0.,1.), t,
                -Inf, _volume_rule(volume_samples))
end

projected_column_density(f::AbstractVolumeDensity, x, y; kwargs...) =
    projected_column_density(f, x, y, 0.0; kwargs...)
