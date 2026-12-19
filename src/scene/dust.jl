# Compile per-medium physics in the local frame once per scene time.
# With no modifiers, dispatch directly to the original screen/volume path.
function _prepare_dust(m, pose, bodies, state, cache)
    g = m.gravity !== nothing && m.gravity.mode === :truncate ? m.gravity : nothing
    if m.equilibrium === nothing && m.sublimation === nothing
        g === nothing && return nothing
        return (gravity=g, heat=nothing, law=nothing)
    end
    heat = if m.equilibrium === nothing
        T = medium_temperature(m,state.time,state)
        _density_require_positive(T,"prescribed dust temperature")
        T
    elseif m.equilibrium isa SpectralEquilibrium
        _spectral_heaters(m.equilibrium, cache, bodies, state.body_poses, pose)
    else
        _heaters(m.equilibrium, bodies, state.body_poses, pose)
    end
    (gravity=g, heat, law=m.sublimation)
end

# A pre-projected elliptical disk carries its own radial coordinate. For an
# intrinsically round tilted plane (axis_ratio=1), x and y are already local.
_disk_radius2(f,x,y) = x^2+y^2
function _disk_radius2(f::Union{FiniteDiskDensity,InnerWarpDensity},x,y)
    along, across = _rotated_coordinates(x,y,f.angle)
    along^2 + (across/f.axis_ratio)^2
end

function _gravity_inside(f,g,x,y,z)
    g === nothing && return true
    r2 = _disk_radius2(f,x,y) + (g.geometry === :spherical ? z^2 : zero(z))
    g.inner_radius^2 <= r2 <= g.outer_radius^2
end

function _dust_sample(physics, s, x, y, z, mass, layers)
    iszero(mass) && return mass
    T = _local_temperature(physics.heat,x,y,z)
    surviving = mass*dust_survival_fraction(T,physics.law)
    if layers !== nothing && !iszero(surviving)
        push!(layers,(s,surviving,T))
    end
    surviving
end

function _dust_screen(f,physics,x,y,t,layers,scale,s)
    _gravity_inside(f,physics.gravity,x,y,zero(x)) || return zero(x+y)
    raw = scale*projected_column_density(f,x,y,t)
    _dust_sample(physics,s,x,y,zero(x+y),raw,layers)
end

function _dust_column(f,physics,o,d,t,smin,rule,layers=nothing,scale=1)
    s = _screen_distance(o, d, smin)
    s === nothing && return zero(o.x)
    _dust_screen(f,physics,o.x+s*d.x,o.y+s*d.y,t,layers,scale,s)
end

function _dust_column(f::CompositeDensity,physics,o,d,t,smin,rule,layers=nothing,scale=1)
    sum(map(f.fields,f.weights) do field, weight
        _dust_column(field,physics,o,d,t,smin,rule,layers,scale*weight)
    end)
end

# Clip at the actual radius crossings before depth quadrature, preserving
# narrow rings and the derivatives of moving boundaries.
_gravity_span(g,o,d,r) = g.geometry === :spherical ? _ball(o,d,r) : _cylinder(o,d,r)

function _excluding(integrate::F, span, hole, initial) where {F}
    span === nothing && return initial
    gap = _clip(span,hole)
    gap === nothing && return integrate(span)
    total = initial
    span[1] < gap[1] && (total += integrate((span[1],gap[1])))
    gap[2] < span[2] && (total += integrate((gap[2],span[2])))
    total
end

# Each star contributes P/max(b² + (s-c)², floor²) to the heating power.
# With several stars the hot set can have disjoint components. Isolate the
# crossings of the *sum* before integrating density, even in narrow cavities.
function _ray_power(stars,s)
    sum(map(stars) do h
        h.power / max(h.perp2 + (s-h.center)^2, h.floor2)
    end)
end

# Make hard survival decisions in kelvin, just as dust_survival_fraction does.
# Converting the threshold back to power can move an entire distance-floor
# plateau to the wrong side of equality.
_below_threshold(heat::Tuple, power, T) =
    sqrt(sqrt(_scene_primal_value(power))) < _scene_primal_value(T)

function _below_threshold(heat::_SpectralHeat, power, T)
    # Conservative power bounds can fall outside the tabulated temperature range.
    p = log(_scene_primal_value(power))
    grid = heat.cooling.logpower
    p < _scene_primal_value(first(grid)) && return true
    p > _scene_primal_value(last(grid)) && return false
    _scene_primal_value(_spectral_temperature(heat.cooling,power)) < _scene_primal_value(T)
end

function _thermal_crossings!(cuts, stars, cool, limit, a, b, depth)
    lower = upper = slope_min = slope_max = zero(limit)
    for h in stars
        lo, hi = a-h.center, b-h.center
        nearest = h.perp2 + clamp(zero(lo),lo,hi)^2
        farthest = h.perp2 + max(lo^2,hi^2)
        r2min, r2max = max(h.floor2,nearest), max(h.floor2,farthest)
        lower += h.power/r2max
        upper += h.power/r2min
        # Enclose half the derivative, including zero on the distance floor.
        farthest <= h.floor2 && continue
        left = min(-hi/r2min^2,-hi/r2max^2)
        right = max(-lo/r2min^2,-lo/r2max^2)
        slope_min += h.power * (nearest <= h.floor2 ? min(left,0) : left)
        slope_max += h.power * (nearest <= h.floor2 ? max(right,0) : right)
    end
    (!cool(lower) || cool(upper)) && return
    mid = (a+b)/2
    if slope_min < 0 < slope_max && depth > 0 && a < mid < b
        _thermal_crossings!(cuts,stars,cool,limit,a,mid,depth-1)
        _thermal_crossings!(cuts,stars,cool,limit,mid,b,depth-1)
        return
    end
    # A monotone interval has at most one transition. Interpolating the
    # final bracket retains derivatives of a moving, non-tangent crossing.
    pa, pb = _ray_power(stars,a), _ray_power(stars,b)
    left_cool = cool(pa)
    left_cool == cool(pb) && return
    for _ in 1:36
        mid = (a+b)/2
        a < mid < b || break
        pm = _ray_power(stars,mid)
        if left_cool == cool(pm)
            a, pa = mid, pm
        else
            b, pb = mid, pm
        end
    end
    push!(cuts, a + (b-a)*clamp((limit-pa)/(pb-pa),0,1))
    nothing
end

function _cool_segments(integrate::F, f, heat, T, limit, span, o, d, t) where {F}
    bounds = _box_span(f,volume_half_extents(f,t),o,d,span)
    bounds === nothing && return zero(o.x)
    a,b = bounds
    stars = map(_heat_sources(heat)) do h
        delta = o-h.position
        perp = scene_cross(delta,d)
        (; center=-scene_dot(delta,d), perp2=scene_dot(perp,perp), h.power, h.floor2)
    end
    total = zero(a+b+_ray_power(stars,a)+limit)
    cuts = typeof(total)[]
    cool(power) = _below_threshold(heat,power,T)
    _thermal_crossings!(cuts,stars,cool,limit,a,b,36)
    push!(cuts,b)
    for edge in cuts
        if edge > a && cool(_ray_power(stars,(a+edge)/2))
            total += integrate((a,edge))
        end
        a = edge
    end
    total
end

function _dust_segment(f,physics,o,d,t,span,rule,layers,scale)
    heat, law = physics.heat, physics.law
    if heat isa Real
        fraction = dust_survival_fraction(heat,law)
        iszero(fraction) && return zero(fraction)
        return scale*fraction*_ray_column(f,o,d,t,span,rule)
    end
    hard = law !== nothing && iszero(law.width)
    function integrate(allowed)
        if layers === nothing && (law === nothing || hard)
            return scale*_ray_column(f,o,d,t,allowed,rule)
        end
        sample(s,x,y,z,mass) = _dust_sample(physics,s,x,y,z,scale*mass,layers)
        _ray_column(f,o,d,t,allowed,_DustQuadrature(rule,sample))
    end
    hard || return integrate(span)
    stars = _heat_sources(heat)
    limit = _cooling_power(heat,law.temperature)
    length(stars) > 1 && return _cool_segments(integrate,f,heat,law.temperature,limit,span,o,d,t)
    # A single off-axis star admits an analytic spherical exclusion.
    h = only(stars)
    _below_threshold(heat,h.power/h.floor2,law.temperature) && return integrate(span)
    radius = heat isa Tuple ? sqrt(h.power)/law.temperature^2 : sqrt(h.power/limit)
    hole = _ball(o-h.position,d,radius)
    _excluding(integrate,span,hole,zero(o.x))
end

function _dust_column(f::AbstractVolumeDensity,physics,o,d,t,smin,rule,layers=nothing,scale=1)
    g = physics.gravity
    span = (smin, Inf)
    if g !== nothing && isfinite(g.outer_radius)
        span = _clip(span, _gravity_span(g,o,d,g.outer_radius))
        span === nothing && return zero(o.x)
    end
    # A ray running along the cylindrical inner rim belongs to the disk.
    hole = if g !== nothing && g.inner_radius > 0
        if g.geometry === :cylindrical && _parallel(d.x) && _parallel(d.y)
            o.x^2+o.y^2 < g.inner_radius^2 && return zero(o.x)
            nothing
        else
            _gravity_span(g,o,d,g.inner_radius)
        end
    end
    _excluding(span,hole,zero(o.x)) do interval
        _dust_segment(f,physics,o,d,t,interval,rule,layers,scale)
    end
end

@inline function _active_column(f,physics,o,d,t,smin,rule)
    if physics === nothing || (physics.gravity === nothing && physics.law === nothing)
        return _ray_column(f,o,d,t,smin,rule)
    end
    _dust_column(f,physics,o,d,t,smin,rule)
end

# Combine projected columns with the same weights and per-field radii as
# _dust_column. Volume densities have different units and share a radial mask.
function _gravity_columns(f,g,x,y,z,t)
    column = projected_column_density(f,x,y,t)
    allowed = _gravity_inside(f,g,x,y,z)
    (column, allowed ? column : zero(column), false)
end

_gravity_columns(f::AbstractVolumeDensity,g,x,y,z,t) =
    (0, 0, !iszero(volume_density(f,x,y,z,t)))

function _gravity_columns(f::CompositeDensity,g,x,y,z,t)
    total = kept = 0
    volume = false
    for (field,weight) in zip(f.fields,f.weights)
        iszero(weight) && continue
        raw, allowed, present = _gravity_columns(field,g,x,y,z,t)
        total += weight*raw
        kept += weight*allowed
        volume |= present
    end
    (total, kept, volume)
end

"""
Temperature [K], gravity mask and dust survival at local (x,y,z) in a scene medium.
For composite screens, `retained` is the fraction of the weighted column left.
When co-located screen and volume material have different retained fractions,
`retained` is `missing` and the two fractions are reported separately.
"""
function dust_conditions(scene::PhysicalScene, id, point, t=0.; state=scene_state(scene,t))
    medium = scene_medium(scene,id)
    i = findfirst(m -> m.id === medium.id, scene.media)
    physics = state.medium_physics[i]
    x,y,z = Tuple(point)
    T = physics === nothing || physics.heat === nothing ? medium_temperature(medium,t,state) :
        _local_temperature(physics.heat,x,y,z)
    survival = dust_survival_fraction(T,medium.sublimation)
    g = physics === nothing ? nothing : physics.gravity
    # Away from the plane of a mixed field only the volume mask applies.
    if medium.field isa CompositeDensity && g !== nothing && (iszero(z) || !_has_volume(medium.field))
        raw, kept, volume = _gravity_columns(medium.field,g,x,y,z,t)
        if !iszero(raw)
            screen_retained = survival * (kept/raw)
            if volume
                volume_allowed = _gravity_inside(medium.field,g,x,y,z)
                volume_retained = volume_allowed ? survival : zero(survival)
                retained = screen_retained == volume_retained ? screen_retained : missing
                return (; temperature=T, gravity_allowed=volume_allowed || !iszero(kept),
                        survival, retained, screen_retained, volume_retained)
            end
            return (; temperature=T, gravity_allowed=!iszero(kept), survival, retained=screen_retained)
        elseif !volume
            return (; temperature=T, gravity_allowed=false, survival, retained=zero(survival))
        end
    end
    inside = _gravity_inside(medium.field,g,x,y,z)
    (; temperature=T, gravity_allowed=inside, survival, retained=inside ? survival : zero(survival))
end

"""Surviving column from a world-space emitting point toward the observer (+z)."""
function scene_column_density(scene::PhysicalScene,id,point,t=0.;state=scene_state(scene,t))
    medium = scene_medium(scene,id)
    i = findfirst(m -> m.id === medium.id, scene.media)
    pose = state.medium_poses[i]
    world = point isa SceneVector3 ? point : SceneVector3(point)
    origin = inverse_transform_point(pose,world)
    _active_column(medium.field,state.medium_physics[i],origin,_observer_direction(pose),
                   t,scene.settings.minimum_foreground_separation,_volume_rule(scene.settings.volume_samples))
end
