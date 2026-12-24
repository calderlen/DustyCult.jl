# Inference accepts only prepared measurements.
_observation_set(obs::ObservationSet) = obs
_observation_set(data::PhotometricDataset) = data.observations
_observation_set(data) = throw(ArgumentError(
    "expected an ObservationSet, PhotometricDataset or JointDataset, got $(typeof(data)). " *
    "Select your columns with DustyCult.ObservationSet(time, value, uncertainty; band=band).",
))

scene_observed(data) = _observation_set(data).value
scene_times(data) = _observation_set(data).time
scene_valid_indices(data) = eachindex(scene_times(data))

scene_subset_observations(data::PhotometricDataset, indices) = subset_photometric_dataset(data, indices)
scene_subset_observations(obs::ObservationSet, indices) = subset_observations(obs, indices)

function _observation_indices(n, indices)
    rows = collect(indices)
    if rows isa AbstractVector{Bool}
        length(rows) == n || throw(DimensionMismatch("expected one mask entry per observation"))
        return findall(rows)
    end
    collect(Int, rows)
end

function _prepare_likelihood(data, indices=nothing)
    obs = _observation_set(data)
    valid_indices = indices === nothing ? eachindex(obs.time) : _observation_indices(length(obs), indices)
    errors = data isa PhotometricDataset ? photometric_uncertainties(data, valid_indices) : obs.uncertainty
    points = map(valid_indices) do i
        isfinite(errors[i]) && errors[i] > 0 || throw(ArgumentError(
            "supply a positive uncertainty for observation $i or " *
            "provide a censoring uncertainty in PhotometricCalibration for a limit",
        ))
        (; kind=obs.censoring[i], observed=obs.value[i], error=errors[i],
            lower=obs.lower_bound[i], upper=obs.upper_bound[i])
    end
    (; n_rows=length(obs), valid_indices, points)
end
