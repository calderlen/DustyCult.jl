const PHOTOMETRIC_CALIBRATION_MODES = (
    :ratio,
    :direct,
    :magnitude_ratio,
    :magnitude_zero_point,
)

"""
Bandpass and calibration information for heterogeneous photometry.

Every key is an exact `band` label. Use distinct labels for measurements that
require different calibrations, even when they share a response curve.
`time_unit_seconds` converts exposure durations from seconds to the time units
of the observations (days by default). The four `calibration_modes` are listed below.

- `:ratio` returns raw scene flux divided by a reference scene flux and is the
  default for `:relative_flux` rows.
- `:direct` returns raw scene flux times `scale_values[key]` and is the default
  for `:flux_density` and `:absolute_flux` rows.
- `:magnitude_ratio` adds a relative-flux magnitude change to
  `baseline_values[key]` and is the default for `:magnitude` rows.
- `:magnitude_zero_point` returns
  `-2.5log10(scale_values[key] * raw_scene_flux /
  magnitude_zero_point_fluxes[key])`.

The direct modes never divide by an unobscured scene. Consequently static disk
or envelope emission and its SED remain in an absolute-flux likelihood instead
of being absorbed into a normalization. A missing direct scale means one. For
zero-point magnitudes, `scale_values[key] * raw_scene_flux` and the strictly
positive zero-point flux must use the same units (for example, Jy).

`reference_scene_fluxes` optionally fixes the denominator used by ratio modes.
When absent, the renderer evaluates the unobscured, non-variable body emitters
at `reference_time`. `censoring_uncertainties` supplies a positive likelihood
scale when a censored row has no catalog uncertainty; an explicit keyed value
is required instead of assuming an exact censoring threshold.
"""
struct PhotometricCalibration{T}
    bandpasses::Dict{String,Bandpass}
    calibration_modes::Dict{String,Symbol}
    scale_values::Dict{String,Any}
    baseline_values::Dict{String,Any}
    magnitude_zero_point_fluxes::Dict{String,Any}
    reference_scene_fluxes::Dict{String,Any}
    censoring_uncertainties::Dict{String,Any}
    reference_time::T
    time_unit_seconds::Float64
end

function PhotometricCalibration(
    bandpasses::AbstractDict;
    calibration_modes=Dict{String,Symbol}(),
    scale_values=Dict{String,Any}(),
    baseline_values=Dict{String,Any}(),
    magnitude_zero_point_fluxes=Dict{String,Any}(),
    reference_scene_fluxes=Dict{String,Any}(),
    censoring_uncertainties=Dict{String,Any}(),
    reference_time=0.0,
    time_unit_seconds=86400.0,
)
    time_unit_seconds > 0 || throw(ArgumentError("time_unit_seconds must be positive"))

    isempty(bandpasses) && throw(ArgumentError("at least one bandpass is required"))
    passbands = Dict{String,Bandpass}()
    for (name, pass) in bandpasses
        pass isa Bandpass || throw(ArgumentError("expected a Bandpass for $name"))
        passbands[string(name)] = pass
    end
    modes = Dict{String,Symbol}(
        string(name) => Symbol(mode) for (name, mode) in pairs(calibration_modes)
    )
    all(mode -> mode in PHOTOMETRIC_CALIBRATION_MODES, Base.values(modes)) ||
        throw(ArgumentError(
            "calibration modes must be one of $(join(string.(PHOTOMETRIC_CALIBRATION_MODES), ", "))",
        ))
    by_key(mapping) = Dict{String,Any}(string(key) => value for (key, value) in pairs(mapping))
    PhotometricCalibration(
        passbands,
        modes,
        by_key(scale_values),
        by_key(baseline_values),
        by_key(magnitude_zero_point_fluxes),
        by_key(reference_scene_fluxes),
        by_key(censoring_uncertainties),
        reference_time,
        Float64(time_unit_seconds),
    )
end

"""Observations bundled with the passbands and normalization they require."""
struct PhotometricDataset{O<:ObservationSet,C<:PhotometricCalibration}
    observations::O
    calibration::C
end

Base.length(dataset::PhotometricDataset) = length(dataset.observations)
Base.isempty(dataset::PhotometricDataset) = isempty(dataset.observations)

function subset_photometric_dataset(dataset::PhotometricDataset, indices)
    PhotometricDataset(subset_observations(dataset.observations, indices), dataset.calibration)
end

function _required_photometry(mapping, band, name, index)
    value = get(mapping, band, nothing)
    value === nothing && throw(ArgumentError("no $name for band $band at observation $index"))
    value
end

function observation_calibration_mode(c::PhotometricCalibration, obs::ObservationSet, i)
    kind = obs.value_kind[i]
    default = kind === :relative_flux ? :ratio : kind === :magnitude ? :magnitude_ratio : :direct
    get(c.calibration_modes, obs.band[i], default)
end

"""Substitute missing errors only for censored rows entering the likelihood."""
function photometric_uncertainties(dataset::PhotometricDataset, indices=eachindex(dataset.observations.time))
    obs = dataset.observations
    errors = copy(obs.uncertainty)
    for i in indices
        obs.censoring[i] !== :none && isnan(errors[i]) || continue
        fallback = _required_photometry(dataset.calibration.censoring_uncertainties,
            obs.band[i], "censoring uncertainty", i)
        fallback isa Real && isfinite(fallback) && fallback > 0 || throw(ArgumentError(
            "censoring uncertainty must be finite and positive at observation $i",
        ))
        if !(fallback isa eltype(errors))
            errors = convert(Vector{promote_type(eltype(errors), typeof(fallback))}, errors)
        end
        errors[i] = fallback
    end
    errors
end

function _validate_observation_calibration_mode(mode, kind, index)
    valid = (kind === :relative_flux && mode === :ratio) ||
        ((kind === :flux_density || kind === :absolute_flux) && mode === :direct) ||
        (kind === :magnitude && (mode === :magnitude_ratio || mode === :magnitude_zero_point))
    valid || throw(ArgumentError(
        "calibration mode $mode is incompatible with value kind $kind at observation $index",
    ))
    nothing
end

# Resolve only data-dependent quantities here. Reference flux through a given
# bandpass still depends on the sampled scene and is cached per prediction.
function _prepare_photometry(dataset, windows=nothing)
    obs, c = dataset.observations, dataset.calibration
    rows = map(eachindex(obs.time)) do i
        band = obs.band[i]
        mode = observation_calibration_mode(c, obs, i)
        _validate_observation_calibration_mode(mode, obs.value_kind[i], i)
        baseline = mode === :magnitude_ratio ?
            _required_photometry(c.baseline_values, band, "baseline", i) : nothing
        zero_point = mode === :magnitude_zero_point ?
            _required_photometry(c.magnitude_zero_point_fluxes, band, "magnitude zero-point flux", i) : nothing
        scale = get(c.scale_values, band, 1.0)
        if mode in (:direct, :magnitude_zero_point)
            scale > 0 || throw(ArgumentError("direct photometric scale must be positive"))
        end
        zero_point === nothing || zero_point > 0 || throw(ArgumentError("zero-point flux must be positive"))
        (; mode, scale, baseline, zero_point,
            bandpass=get(c.bandpasses, band, nothing),
            reference=get(c.reference_scene_fluxes, band, nothing))
    end
    events = windows === nothing ? nothing : event_membership(obs, windows)
    (; rows, windows, events)
end

"""
Construct baseline calibration values from per-band observation medians.

Use medians for normalized variability. Supply calibrated `baseline_values`
when modeling colors or absolute fluxes.
"""
function median_baseline_values(observations::ObservationSet)
    groups = Dict{String,Vector{Float64}}()
    for index in eachindex(observations.time)
        observations.censoring[index] === :none || continue
        isfinite(observations.value[index]) || continue
        key = observations.band[index]
        push!(get!(groups, key, Float64[]), observations.value[index])
    end
    Dict(key => median(values) for (key, values) in groups if !isempty(values))
end
