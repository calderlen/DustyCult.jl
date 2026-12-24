"""
Integrate one luminous body through every foreground body and medium.

Emitter grids are already projected image-plane quadratures, so their x/y
coordinates are not subjected to another 3-D inclination or area factor. The
emitter itself owns inclination and internal position angle; emitters that opt
in through `emitter_follows_body_position_angle` additionally follow the
body's sky-plane attitude. Positive world z points toward the observer.
Compact silhouettes use the hard or softened boundary selected in
`RenderSettings`; all medium fields remain evaluated in their own local frames.
"""
function source_monochromatic_flux(
    scene::PhysicalScene,
    source::SceneBody,
    t,
    wavelength;
    state=scene_state(scene, t),
)
    _scene_body_emits(source) || return zero(t + wavelength)
    _source_flux(source, t, (wavelength,), (1,), scene.settings;
        scene, state, source_index=_scene_body_index(scene, source.id))
end

# A single wavelength and a full passband use the same quadrature. The grid
# belongs to the emitter and is independent of wavelength.
function _source_flux(source, t, wavelengths, weights, settings;
    scene=nothing, state=nothing, source_index=nothing)
    scattering_scale = settings.include_single_scattering ? settings.scattering_scale : 0
    emitter = source.emitter
    grid = emitter_grid(emitter; n=settings.source_grid_points)
    foreground = scene !== nothing && (length(scene.bodies) > 1 || !isempty(scene.media))
    rule = foreground ? _volume_rule(settings.volume_samples) : nothing
    if foreground && weights !== nothing && length(wavelengths) == 1
        # Trace directly for a single wavelength, without materializing a cache.
        wavelength = first(wavelengths)
        optics = _optics(scene.media, wavelength, scattering_scale)
        value = _integrate_emitter(emitter, grid, wavelength, t, true) do x, y
            point = _emitter_world_point(emitter, state.body_poses[source_index], x, y, t)
            _through(_foreground(scene, state, point, source_index, rule), optics)
        end
        return first(weights) * value
    end
    rays = foreground ? _source_rays(emitter, grid, t, scene, state, source_index, rule) : nothing
    _wavelength_integral(wavelengths, weights) do wavelength
        transmission = foreground ?
            _BandTransmission(rays, _optics(scene.media, wavelength, scattering_scale)) :
            ((x, y) -> one(wavelength))
        _integrate_emitter(transmission, emitter, grid, wavelength, t, scene !== nothing)
    end
end

# Keep the monochromatic samples for a spectrograph, or reduce directly for
# a single passband. Both paths trace each emitter's geometry only once.
_wavelength_integral(f, wavelengths, ::Nothing) = map(f, wavelengths)
function _wavelength_integral(f, wavelengths, weights)
    flux = zero(first(wavelengths))
    for (wavelength, weight) in zip(wavelengths, weights)
        flux += weight * f(wavelength)
    end
    flux
end

_empty_flux(t, wavelengths, weights) = zero(t + first(wavelengths))
_empty_flux(t, wavelengths, ::Nothing) = zeros(typeof(t + first(wavelengths)), length(wavelengths))

function _emitter_world_point(emitter, pose, local_x, local_y, t)
    offset_x, offset_y = if emitter_follows_body_position_angle(emitter)
        position_angle = atan(pose.orientation[4], pose.orientation[1])
        _rotated_coordinates(local_x, local_y, -position_angle)
    else
        (local_x, local_y)
    end
    depth = emitter_line_of_sight_depth(emitter, local_x, local_y, t)
    SceneVector3(
        pose.position.x + offset_x,
        pose.position.y + offset_y,
        pose.position.z + depth,
    )
end

"""Intrinsic, non-variable monochromatic flux of one luminous body."""
function unobscured_source_monochromatic_flux(
    source::SceneBody,
    t,
    wavelength;
    settings::RenderSettings=RenderSettings(),
)
    _scene_body_emits(source) || return zero(t + wavelength)
    _source_flux(source, t, (wavelength,), (1,), settings)
end

"""
Integrate the approximate LTE emission of all emitting media.

Projected media use a local canvas. Volumes use a sky-facing canvas through
their center and a full line-of-sight column, including for edge-on disks.
Prescribed temperatures use one slab. Radiative equilibrium uses successive
layers at their local grain temperatures. Other media and bodies attenuate
this emission from the canvas depth, without interleaving distinct media.
"""
material_thermal_monochromatic_flux(scene::PhysicalScene, t, wavelength; state=scene_state(scene, t)) =
    _thermal_flux(scene, t, (wavelength,), (1,), state)

function _thermal_flux(scene, t, wavelengths, weights, state)
    (; material_grid_points, material_emission_extent) = scene.settings
    grid = nothing
    flux = _empty_flux(t, wavelengths, weights)
    for (index, medium) in enumerate(scene.media)
        scale = medium_emission_scale(medium, t, state)
        (scale === nothing || iszero(scale)) && continue
        if grid === nothing
            material_emission_extent !== nothing && material_emission_extent > 0 ||
                throw(ArgumentError("thermal emission requires a positive material_emission_extent"))
            grid = image_plane_grid(material_emission_extent;
                n_x=material_grid_points, n_y=material_grid_points)
        end
        pose = state.medium_poses[index]
        area_factor = _has_volume(medium.field) ? 1.0 : abs(pose.orientation[9])
        _parallel(area_factor) && continue
        physics = state.medium_physics[index]
        eq = medium.equilibrium
        temperature = if eq === nothing
            T = medium.sublimation === nothing ? medium_temperature(medium,t,state) : physics.heat
            T !== nothing && isfinite(T) && T > 0 || throw(ArgumentError(
                "thermally emitting medium $(medium.id) requires a positive temperature",
            ))
            T
        end
        rays = _thermal_rays(scene, state, medium, pose, grid, physics)
        flux += _wavelength_integral(wavelengths, weights) do wavelength
            monochromatic = zero(t + wavelength)
            absorption = absorption_opacity(medium.material, wavelength)
            optics = _optics(scene.media, wavelength, 0)
            source_function = eq === nothing ? normalized_planck_radiance(
                wavelength, temperature, scene.settings.thermal_reference_wavelength;
                wavelength_unit_m=scene.settings.wavelength_unit_m,
            ) : nothing
            for pixel in eachindex(grid.x)
                ray = rays[pixel]
                ray === nothing && continue
                emission = if eq === nothing
                    source_function * _thermal_weight(scale, absorption * ray.column)
                else
                    scale * _layer_emission(ray.layers,absorption,wavelength,eq,scene.settings)
                end
                monochromatic += emission * area_factor *
                    grid.weights[pixel] * _through(ray.foreground, optics)
            end
            monochromatic
        end
    end
    flux
end

"""Total monochromatic flux from every luminous body and emitting medium."""
function scene_monochromatic_flux(scene::PhysicalScene, t, wavelength; state=scene_state(scene, t))
    wavelength > 0 || throw(ArgumentError("wavelength must be positive"))
    _scene_flux(scene, t, (wavelength,), (1,), state)
end

"""Integrate the physical scene through one instrumental bandpass."""
scene_band_flux(scene::PhysicalScene, t, bandpass::Bandpass; state=scene_state(scene, t)) =
    _scene_flux(scene, t, bandpass.wavelengths, bandpass.weights, state)

function _scene_flux(scene, t, wavelengths, weights, state)
    flux = _empty_flux(t, wavelengths, weights)
    for (source_index, source) in enumerate(scene.bodies)
        _scene_body_emits(source) || continue
        flux += _source_flux(source, t, wavelengths, weights, scene.settings;
            scene, state, source_index)
    end
    if scene.settings.include_thermal_emission
        flux += _thermal_flux(scene, t, wavelengths, weights, state)
    end
    flux
end

"""
    scene_spectrum(scene, t, wavelengths; exposure_seconds=0, time_unit_seconds=86400)

Return the emergent flux density at each wavelength (normally nm), including
all luminous bodies and enabled dust emission. Average over the exposure
before applying any instrumental response or continuum normalization.
"""
function scene_spectrum(scene::PhysicalScene, t, wavelengths::AbstractVector;
    exposure_seconds=0.0, time_unit_seconds=86400.0)
    _check_spectral_grid(t, wavelengths, exposure_seconds, time_unit_seconds)
    _scene_spectrum(scene, t, wavelengths, exposure_seconds, time_unit_seconds)
end

function _check_spectral_grid(t, wavelengths, exposure, unit)
    isfinite(t) || throw(ArgumentError("nonfinite spectral epoch"))
    isfinite(exposure) && exposure >= 0 || throw(ArgumentError("invalid spectral exposure"))
    isfinite(unit) && unit > 0 || throw(ArgumentError("invalid time unit"))
    !isempty(wavelengths) && all(w -> isfinite(w) && w > 0, wavelengths) &&
        all(i -> wavelengths[i-1] < wavelengths[i], 2:length(wavelengths)) ||
        throw(ArgumentError("supply increasing, positive, finite spectral wavelengths"))
end

function _scene_spectrum(scene, t, wavelengths, exposure, unit)
    n = iszero(exposure) ? 1 : scene.settings.exposure_samples
    n == 1 && return _scene_flux(scene, t, wavelengths, nothing, scene_state(scene, t))
    total = _empty_flux(t, wavelengths, nothing)
    for i in 1:n
        time = _exposure_midpoint(t, exposure / unit, i, n)
        total += _scene_flux(scene, time, wavelengths, nothing, scene_state(scene, time))
    end
    total / n
end

"""Intrinsic flux of all body emitters with occlusion, media, and variability disabled."""
function unobscured_scene_monochromatic_flux(scene::PhysicalScene, t, wavelength)
    wavelength > 0 || throw(ArgumentError("wavelength must be positive"))
    _unobscured_flux(scene, t, (wavelength,), (1,))
end

"""Band-integrated unobscured, non-variable body-emitter flux."""
unobscured_scene_band_flux(scene::PhysicalScene, t, bandpass::Bandpass) =
    _unobscured_flux(scene, t, bandpass.wavelengths, bandpass.weights)

function _unobscured_flux(scene, t, wavelengths, weights)
    flux = zero(t + first(wavelengths))
    for source in scene.bodies
        _scene_body_emits(source) || continue
        flux += _source_flux(source, t, wavelengths, weights, scene.settings)
    end
    flux
end

_exposure_midpoint(time, duration, index, count) =
    count == 1 ? time : time + ((index - 0.5) / count - 0.5) * duration

"""Midpoint-quadrature average over a finite observation exposure."""
function exposure_averaged_scene_flux(
    scene::PhysicalScene,
    time,
    exposure_seconds,
    bandpass::Bandpass;
    time_unit_seconds=86400.0,
)
    exposure_seconds >= 0 || throw(ArgumentError("exposure_seconds must be non-negative"))
    time_unit_seconds > 0 || throw(ArgumentError("time_unit_seconds must be positive"))
    count = iszero(exposure_seconds) ? 1 : scene.settings.exposure_samples
    count == 1 && return scene_band_flux(scene, time, bandpass)

    duration = exposure_seconds / time_unit_seconds
    flux = zero(time + first(bandpass.wavelengths))
    for index in 1:count
        flux += scene_band_flux(scene, _exposure_midpoint(time, duration, index, count), bandpass)
    end
    flux / count
end

function exposure_averaged_scene_flux(
    scene::PhysicalScene, time, exposure_seconds, bandpass::Bandpass, calibration::PhotometricCalibration,
)
    exposure_averaged_scene_flux(scene, time, exposure_seconds, bandpass;
        time_unit_seconds=calibration.time_unit_seconds)
end

"""Predict an `ObservationSet` using an explicit photometric calibration."""
predict_observations(
    scene::PhysicalScene, observations::ObservationSet, calibration::PhotometricCalibration,
) = predict_observations(scene, PhotometricDataset(observations, calibration))

function _predict_observation(scene, dataset, i, row, cache, event)
    obs, c = dataset.observations, dataset.calibration
    if scene === nothing
        row.mode === :ratio && return 1.0
        row.mode === :magnitude_ratio && return row.baseline
        throw(ArgumentError("direct flux and zero-point magnitudes require an outside_scene"))
    end

    row.bandpass === nothing && throw(ArgumentError("no bandpass registered for observation $i"))
    flux = exposure_averaged_scene_flux(scene, obs.time[i], obs.exposure_seconds[i], row.bandpass, c)
    flux >= 0 || throw(ArgumentError("modeled scene flux cannot be negative"))
    row.mode === :direct && return row.scale * flux
    if row.mode === :magnitude_zero_point
        return 2.5 * (log10(row.zero_point) - _scene_log10_flux(flux, log10(row.scale)))
    end

    reference = _reference_flux(scene, c, row, cache, event)
    row.mode === :ratio && return flux / reference
    row.baseline - 2.5 * _scene_log10_flux(flux, -log10(reference))
end

function _reference_flux(scene, c, row, cache, event)
    reference = row.reference
    if reference === nothing
        reference = get!(cache, (event, row.bandpass)) do
            unobscured_scene_band_flux(scene, c.reference_time, row.bandpass)
        end
    end
    reference > 0 || throw(ArgumentError("reference scene flux must be positive"))
    reference
end

"""
Return the base-10 logarithm of the calibrated flux for a magnitude.

Exact zero flux is physically allowed for a complete eclipse and can also
arise by underflow in an opaque prior proposal.  A magnitude-only Float64
floor converts that case to a finite, effectively impossible prediction while
preserving a zero tangent for ForwardDiff. Flux-space predictions remain zero.
"""
function _scene_log10_flux(value, log_gain=0)
    primal = _scene_primal_value(value)
    primal >= 0 || throw(ArgumentError("magnitude conversion requires non-negative flux"))
    iszero(primal) && return zero(value) + log10(floatmin(Float64))
    # Scale subnormal values exactly so ForwardDiff can form the reciprocal
    # in the log derivative without overflowing before multiplying the tangent.
    if primal < floatmin(typeof(float(primal)))
        return log10(value * 0x1p64) - log10(0x1p64) + log_gain
    end
    log10(value) + log_gain
end

"""A separately parameterized physical scene for every event window."""
struct EventSceneSeries{W,S,O}
    windows::W
    scenes::S
    outside_scene::O
end

_gravity_allowed(series::EventSceneSeries) =
    all(_gravity_allowed,values(series.scenes)) && _gravity_allowed(series.outside_scene)

function EventSceneSeries(windows, scenes; outside_scene=nothing)
    scene_map = Dict{Tuple{String,String},PhysicalScene}()
    for (identifier, scene) in pairs(scenes)
        scene isa PhysicalScene || throw(ArgumentError(
            "every event scene must be a PhysicalScene",
        ))
        identifier isa Tuple && length(identifier) == 2 || throw(ArgumentError(
            "event scenes must be keyed by (candidate_id, event_id) tuples",
        ))
        key = (strip(string(identifier[1])), strip(string(identifier[2])))
        isempty(key[1]) && throw(ArgumentError("event-scene candidate_id cannot be empty"))
        isempty(key[2]) && throw(ArgumentError("event-scene event_id cannot be empty"))
        haskey(scene_map, key) && throw(ArgumentError("duplicate event scene key $key"))
        scene_map[key] = scene
    end
    outside_scene === nothing || outside_scene isa PhysicalScene || throw(ArgumentError(
        "outside_scene must be nothing or a PhysicalScene",
    ))
    for window in windows
        key = event_window_key(window)
        haskey(scene_map, key) || throw(ArgumentError(
            "no physical scene supplied for event $key",
        ))
    end
    EventSceneSeries(windows, scene_map, outside_scene)
end

"""Predict every row in its original measurement units."""
predict_observations(scene::Union{PhysicalScene,EventSceneSeries}, dataset::PhotometricDataset) =
    _predict_photometry(scene, dataset, _prepare_photometry(dataset))

function _predict_photometry(model, dataset, prepared)
    events = if model isa EventSceneSeries
        model.windows === prepared.windows ? prepared.events :
            event_membership(dataset.observations, model.windows)
    end
    cache = Dict{Tuple{Union{Nothing,Tuple{String,String}},Bandpass},Any}()
    predictions = map(eachindex(prepared.rows)) do i
        event = events === nothing ? nothing : events[i]
        scene = if model isa EventSceneSeries
            event === nothing ? model.outside_scene : model.scenes[event]
        else
            model
        end
        _predict_observation(scene, dataset, i, prepared.rows[i], cache, event)
    end
    # A constant outside-event prediction can coexist with ForwardDiff values.
    isempty(predictions) && return Float64[]
    isconcretetype(eltype(predictions)) && return predictions
    convert(Vector{mapreduce(typeof, promote_type, predictions)}, predictions)
end

function _scene_body_index(scene::PhysicalScene, identifier)
    key = string(identifier)
    index = findfirst(body -> string(body.id) == key, scene.bodies)
    index === nothing && throw(KeyError("physical scene has no body named $key"))
    index
end

function _ray_body_transmission(scene, state, source_index, source_point)
    settings = scene.settings
    transmission = one(source_point.x + source_point.y + source_point.z)
    for (body_index, body) in enumerate(scene.bodies)
        body_index == source_index && continue
        body.shape isa TransparentShape && continue
        pose = state.body_poses[body_index]
        pose.position.z > source_point.z + settings.minimum_foreground_separation || continue
        quadratic = projected_silhouette_quadratic(
            body,
            pose,
            source_point.x,
            source_point.y,
        )
        if iszero(settings.body_edge_softness)
            quadratic <= one(quadratic) && return zero(transmission)
        else
            coverage = _logistic(
                (one(quadratic) - quadratic) / settings.body_edge_softness,
            )
            transmission *= one(coverage) - coverage
        end
    end
    transmission
end
