# An epoch is indivisible even when the spectrum has a diagonal error model.
# Fitting and prediction retain every channel, while LOO omits the entire visit.
function scene_times(d::JointDataset)
    t = d.photometry === nothing ? Float64[] : scene_times(d.photometry)
    vcat(t, Float64[v.time for v in d.visits])
end

function scene_observed(d::JointDataset)
    values = d.photometry === nothing ? Float64[] : copy(scene_observed(d.photometry))
    for visit in d.visits
        append!(values, visit.value)
    end
    values
end

function scene_subset_observations(d::JointDataset, indices)
    idx = _observation_indices(length(d), indices)
    issorted(idx) && allunique(idx) || throw(ArgumentError("select joint units in dataset order"))
    checkbounds(1:length(d), idx)
    n = _nphot(d)
    photo = d.photometry === nothing ? nothing :
        subset_photometric_dataset(d.photometry, filter(<=(n), idx))
    JointDataset(photo, d.visits[filter(>(n), idx) .- n]; time_unit_seconds=d.time_unit_seconds)
end

function _predict_scene(spec, scene, d::JointDataset, prepared)
    prepared === nothing ? predict_scene(spec, scene, d) : _predict_joint(scene, d, prepared)
end

struct _JointLikelihood{D,I,P}
    data::D
    n_rows::Int
    valid_indices::I
    points::P
end

function _prepare_likelihood(d::JointDataset, indices=nothing)
    units = indices === nothing ? (1:length(d)) : _observation_indices(length(d), indices)
    checkbounds(1:length(d), units)
    points = if d.photometry !== nothing
        if indices === nothing
            _prepare_likelihood(d.photometry).points
        else
            # Excluded limits need no censoring calibration.
            selected = filter(<=(_nphot(d)), units)
            Dict(zip(selected, _prepare_likelihood(d.photometry, selected).points))
        end
    end
    n = isempty(d.visits) ? _nphot(d) : last(last(d.spectral_ranges))
    _JointLikelihood(d, n, units, points)
end

function _visit_logdensity(v::SpectralVisit, predicted)
    # Most likelihoods accept a view. Respect callbacks declared for Vector.
    p = applicable(v.loglikelihood, v.value, predicted) ? predicted : collect(predicted)
    score = v.loglikelihood(v.value, p)
    score isa Real && (isfinite(score) || score == -Inf) ||
        throw(ArgumentError("loglikelihood for $(v.id) must return a finite real scalar or -Inf"))
    score
end

function _likelihood_term(l::_JointLikelihood, modeled, j, index)
    d = l.data
    index <= _nphot(d) && return _point_loglikelihood(l.points[index], modeled[index])
    i = index - _nphot(d)
    _visit_logdensity(d.visits[i], view(modeled, d.spectral_ranges[i]))
end

function _same_observations(a::JointDataset, b::JointDataset)
    a === b && return true
    a.time_unit_seconds == b.time_unit_seconds && length(a.visits) == length(b.visits) || return false
    _same_observations(a.photometry, b.photometry) || return false
    all(zip(a.visits, b.visits)) do (x,y)
        x.id == y.id && x.time == y.time && x.exposure_seconds == y.exposure_seconds &&
            x.wavelengths == y.wavelengths && x.value == y.value && isequal(x.response, y.response) &&
            _same_noise(x.loglikelihood, y.loglikelihood)
    end
end

_same_noise(a, b) = isequal(a,b)
_same_noise(a::_SpectralGaussian, b::_SpectralGaussian) = _same_fields(a,b)
