# One coefficient per medium and wavelength. Neither the beam geometry nor
# the mass columns depend on wavelength.
function _optics(media, wavelength, scattering_scale)
    map(media) do medium
        material = medium.material
        extinction = extinction_opacity(material, wavelength)
        scatter = if iszero(scattering_scale)
            zero(extinction)
        else
            single_scattering_albedo(material, wavelength) *
                medium_phase_function(medium, one(wavelength), wavelength) * scattering_scale
        end
        (; extinction, scatter)
    end
end

_observer_direction(pose) = SceneVector3(pose.orientation[7], pose.orientation[8], pose.orientation[9])

@inline function _columns(scene, state, point, rule, excluded=nothing)
    map(scene.media, state.medium_poses, state.medium_physics) do medium, pose, physics
        medium.id === excluded && return zero(point.x)
        origin = inverse_transform_point(pose, point)
        _active_column(medium.field, physics, origin, _observer_direction(pose), state.time,
                       scene.settings.minimum_foreground_separation, rule)
    end
end

# Optical depths add. In the optional single-scattering approximation each
# source term is attenuated by every other medium exactly once.
@inline function _attenuation(columns, optics)
    depth = zero(first(columns)*first(optics).extinction)
    scattered = zero(depth)
    for i in eachindex(columns)
        tau = columns[i]*optics[i].extinction
        # A pure absorber still attenuates light scattered by earlier media.
        iszero(scattered) || (scattered *= exp(-tau))
        if !iszero(optics[i].scatter) && !iszero(tau)
            scattered += exp(-depth)*(-expm1(-tau))*optics[i].scatter
        end
        depth += tau
    end
    exp(-depth) + scattered
end

_attenuation(::Tuple{}, ::Tuple{}) = 1.0

@inline function _foreground(scene, state, point, source_index, rule, excluded=nothing)
    body = _ray_body_transmission(scene, state, source_index, point)
    iszero(body) && return nothing
    (; body, columns=_columns(scene, state, point, rule, excluded))
end

@inline _through(ray, optics) = ray.body * _attenuation(ray.columns, optics)
_through(::Nothing, optics) = 0.0

# Address by original grid index. Some emitters visit a different set of
# nonzero-intensity pixels at each wavelength, so a sequential cursor is unsafe.
struct _BandTransmission{R,O}
    rays::R
    optics::O
end

@inline _pixel_transmission(f, i, x, y) = f(x,y)
@inline _pixel_transmission(f::_BandTransmission, i, x, y) =
    _through(f.rays[i], f.optics)

function _source_rays(emitter, grid, t, scene, state, source_index, rule)
    pose = state.body_poses[source_index]
    map(eachindex(grid.x)) do i
        grid.mask[i] || return nothing
        x, y = grid.x[i], grid.y[i]
        emitter_support(emitter,x,y,t) || return nothing
        point = _emitter_world_point(emitter, pose, x, y, t)
        _foreground(scene, state, point, source_index, rule)
    end
end

function _thermal_rays(scene, state, medium, pose, grid, physics)
    rule = _volume_rule(scene.settings.volume_samples)
    map(eachindex(grid.x)) do pixel
        x, y = grid.x[pixel], grid.y[pixel]
        offset = SceneVector3(x, y, zero(x+y))
        layers = medium.equilibrium === nothing ? nothing : Tuple{Real,Real,Real}[]
        if _has_volume(medium.field)
            point = pose.position + offset
            origin = inverse_transform_direction(pose, offset)
            direction = _observer_direction(pose)
        else
            point = transform_point(pose, offset)
            origin, direction = offset, SceneVector3(0.,0.,1.)
        end
        if layers === nothing
            column = _active_column(medium.field,physics,origin,direction,state.time,-Inf,rule)
        else
            column = _dust_column(medium.field,physics,origin,direction,state.time,-Inf,rule,layers)
        end
        iszero(column) && return nothing
        foreground = _foreground(scene, state, point, nothing, rule, medium.id)
        (; column, foreground, layers=_ordered_layers(layers))
    end
end

# A ring or a composite may visit depth intervals in any order. Sort from
# the far side toward the observer, then keep a compact, typed cache for
# all wavelengths. Each quadrature weight represents one isothermal layer.
_ordered_layers(::Nothing) = nothing
function _ordered_layers(layers)
    sort!(layers; by=first)
    map(layer -> (layer[2],layer[3]), layers)
end

function _layer_emission(layers, absorption, wavelength, eq, settings)
    intensity = zero(wavelength + absorption)
    for (column,T) in layers
        source = normalized_planck_radiance(wavelength,T,
            settings.thermal_reference_wavelength,eq.reference_temperature;
            wavelength_unit_m=settings.wavelength_unit_m)
        intensity += (source-intensity)*(-expm1(-absorption*column))
    end
    intensity
end
