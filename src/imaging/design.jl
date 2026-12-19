"""
Fixed-geometry shadow response. Each row of `matrix` uses the same order as
`data`. Column j corresponds to `vec(field.columns)[j]` in Julia order.
`baseline` is the flux with the target transparent, including variability and
any other occultations. Magnitude rows use flux ratios or calibrated flux
before the logarithm, according to the calibration mode.
`covered` records geometric sensitivity and `sensitive` additionally requires
nonzero extinction. Neither mask guarantees a unique reconstruction.
"""
struct ShadowDesign{D,S}
    data::D
    settings::S
    medium_id::Symbol
    x_extent::Float64
    y_extent::Float64
    matrix::Matrix{Float64}
    baseline::Vector{Float64}
    covered::BitMatrix
    sensitive::BitMatrix
    clear_flux::Vector{Float64}
    # For each distinct extinction, retain only nonzero (observation, pixel, flux) terms.
    response::Dict{Float64,Vector{Tuple{Int,Int,Float64}}}
    magnitude_offset::Vector{Union{Nothing,Float64}}
end

function _shadow_cell(medium, pose, physics, point, minimum_distance)
    xy = _screen_coordinates(inverse_transform_point(pose, point),
                             _observer_direction(pose), minimum_distance)
    xy === nothing && return 0
    if physics !== nothing
        _gravity_inside(medium.field, physics.gravity, xy[1], xy[2], 0.) || return 0
    end
    _shadow_pixel(medium.field, xy...)
end

# Trace once per source ray and exposure midpoint. Excluding the unknown
# screen leaves a fixed transmission from every other foreground object.
# Row 1 of bins is light missing the screen. Pixel j contributes to row j+1.
function _shadow_source!(bins, scene, state, source, source_index, target, pass)
    emitter = source.emitter
    settings = scene.settings
    grid = emitter_grid(emitter; n=settings.source_grid_points)
    rule = _volume_rule(settings.volume_samples)
    medium = scene.media[target]
    pose, physics = state.medium_poses[target], state.medium_physics[target]
    t = state.time
    cells = ones(Int, length(grid.x))
    rays = map(eachindex(grid.x)) do i
        grid.mask[i] || return nothing
        x, y = grid.x[i], grid.y[i]
        emitter_support(emitter, x, y, t) || return nothing
        point = _emitter_world_point(emitter, state.body_poses[source_index], x, y, t)
        cells[i] += _shadow_cell(medium, pose, physics, point, settings.minimum_foreground_separation)
        _foreground(scene, state, point, source_index, rule, medium.id)
    end

    resolved = (flux=zeros(length(cells)), extra=zeros(length(cells)))
    for (k, wavelength) in enumerate(pass.wavelengths)
        iszero(pass.weights[k]) && continue
        fill!(resolved.flux, 0.)
        fill!(resolved.extra, 0.)
        beam = _BandTransmission(rays, _optics(scene.media, wavelength, 0))
        _integrate_emitter(beam, emitter, grid, wavelength, t, true, resolved)
        for i in eachindex(cells)
            bins[cells[i], k] += resolved.flux[i]
        end
    end
end

function _shadow_exposure(scene, target, data, i, pass)
    obs = data.observations
    duration = obs.exposure_seconds[i] / data.calibration.time_unit_seconds
    count = iszero(duration) ? 1 : scene.settings.exposure_samples
    bins = zeros(1 + length(scene.media[target].field.columns), length(pass.weights))
    for j in 1:count
        t = _exposure_midpoint(obs.time[i], duration, j, count)
        state = scene_state(scene, t)
        if scene.settings.include_thermal_emission
            for m in scene.media
                scale = medium_emission_scale(m, t, state)
                scale === nothing || iszero(scale) || throw(ArgumentError(
                    "shadow imaging requires zero thermal emission from media"))
            end
        end
        for (index, source) in enumerate(scene.bodies)
            _scene_body_emits(source) || continue
            _shadow_source!(bins, scene, state, source, index, target, pass)
        end
    end
    bins ./= count
end

function _shadow_calibration(scene, calibration, row, cache)
    row.mode === :direct && return row.scale, nothing
    # The renderer floors an exactly zero calibrated flux before dividing by
    # the zero point. Keep that division as an additive magnitude offset.
    row.mode === :magnitude_zero_point && return row.scale, 2.5 * log10(row.zero_point)
    reference = _reference_flux(scene, calibration, row, cache, nothing)
    inv(reference), row.baseline
end

"""
    shadow_design(scene, dataset, medium_id)

Precompute the response of a `PixelatedDensity` screen. Its dimensions and
pose are used but its input columns are ignored. The matrix maps achromatic
blocked fractions to flux decrements. The wavelength-resolved response
also supports nonlinear, shared dust columns with `predict_shadow`.

Rebuild after changing the geometry, material, source, observation times,
exposures or calibration. Use direct extinction without scattered or thermal
light. Spatially varying sublimation of the target is unsupported.
"""
function shadow_design(scene::PhysicalScene, dataset::PhotometricDataset, medium_id)
    isempty(dataset) && throw(ArgumentError("shadow imaging requires observations"))
    medium = scene_medium(scene, medium_id)
    field = medium.field
    field isa PixelatedDensity || throw(ArgumentError("target must have a PixelatedDensity field"))
    medium.sublimation === nothing || throw(ArgumentError("disable sublimation on the target screen"))
    scene.settings.include_single_scattering &&
        throw(ArgumentError("shadow imaging requires direct extinction without single scattering"))
    target = findfirst(m -> m.id === medium.id, scene.media)
    n, p = length(dataset), length(field.columns)
    matrix = zeros(n, p)
    baseline, clear = zeros(n), zeros(n)
    offsets = Vector{Union{Nothing,Float64}}(undef, n)
    response = Dict{Float64,Vector{Tuple{Int,Int,Float64}}}()
    sensitive = falses(size(field.columns))
    cache = Dict{Tuple{Nothing,Bandpass},Any}()
    for (i, row) in enumerate(_prepare_photometry(dataset).rows)
        pass = row.bandpass
        pass === nothing && throw(ArgumentError("no bandpass registered for observation $i"))
        gain, offsets[i] = _shadow_calibration(scene, dataset.calibration, row, cache)
        _density_require_positive(gain, "shadow flux calibration")
        bins = _shadow_exposure(scene, target, dataset, i, pass)
        for (k, wavelength) in enumerate(pass.wavelengths)
            weight = gain * pass.weights[k]
            iszero(weight) && continue
            extinction = Float64(extinction_opacity(medium.material, wavelength))
            _density_require_nonnegative(extinction, "screen extinction")
            terms = get!(response, extinction) do
                Tuple{Int,Int,Float64}[]
            end
            clear[i] += weight * bins[1, k]
            for j in 1:p
                contribution = weight * bins[1+j, k]
                iszero(contribution) && continue
                _density_require_nonnegative(contribution, "shadow response")
                matrix[i, j] += contribution
                if iszero(extinction)
                    clear[i] += contribution
                else
                    push!(terms, (i, j, contribution))
                    sensitive[j] = true
                end
            end
            baseline[i] += weight * sum(@view bins[:, k])
        end
        _density_require_nonnegative(baseline[i], "transparent flux")
    end
    covered = BitMatrix(reshape(any(>(0), matrix; dims=1), size(field.columns)))
    ShadowDesign(deepcopy(dataset), scene.settings, medium.id, Float64(field.x_extent), Float64(field.y_extent),
                 matrix, baseline, covered, sensitive, clear, response, offsets)
end

"""
    predict_shadow(design, columns)

Predict the original photometric units from a nonnegative dust column map.
Transmission is evaluated separately at each wavelength before integrating
the passband. Summing transmitted light avoids cancellation in deep eclipses.
"""
function predict_shadow(design::ShadowDesign, columns::AbstractMatrix{<:Real})
    Base.require_one_based_indexing(columns)
    size(columns) == size(design.covered) || throw(DimensionMismatch("wrong shadow map shape"))
    all(c -> isfinite(c) && c >= 0, columns) ||
        throw(ArgumentError("pixel columns must be finite and nonnegative"))
    _predict_shadow(design, columns)
end

function _predict_shadow(design, columns)
    T = promote_type(Float64, eltype(columns))
    model = Vector{T}(design.clear_flux)
    flat = vec(columns)
    transmission = Vector{T}(undef, length(flat))
    for (extinction, terms) in design.response
        isempty(terms) && continue
        @. transmission = exp(-extinction * flat)
        for (i, j, weight) in terms
            model[i] += weight * transmission[j]
        end
    end
    for (i, offset) in enumerate(design.magnitude_offset)
        offset === nothing && continue
        model[i] = offset - 2.5 * log10(_scene_magnitude_positive_flux(model[i]))
    end
    model
end
