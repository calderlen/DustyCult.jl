# Use one vector of standard-normal innovations. In particular, do not make
# a separate compiled NamedTuple type for every possible image dimension.
struct _ShadowFitSpec{D}
    name::String
    design::D
    median_column::Float64
    log_std::Float64
    correlation_length::Float64
end

function _shadow_spec(design; median_column, log_std=1., correlation_length=0.)
    _density_require_positive(median_column, "prior median column")
    _density_require_positive(log_std, "prior log standard deviation")
    _density_require_nonnegative(correlation_length, "correlation length")
    any(design.sensitive) || throw(ArgumentError("no observations are sensitive to the dust columns"))
    _ShadowFitSpec("shadow_$(design.medium_id)", design, Float64(median_column),
                   Float64(log_std), Float64(correlation_length))
end

# Separable stationary Gaussian field. Filtering in each direction gives
# corr = exp(-(|dx| + |dy|)/length) and unit marginal variance, including
# at the edges. The normalized prior also covers unobserved pixels.
function _shadow_columns(spec, innovations)
    design = spec.design
    ny, nx = size(design.covered)
    z = reshape(copy(innovations), ny, nx)
    length_scale = spec.correlation_length
    if length_scale > 0
        dx = 2 * design.x_extent / nx / length_scale
        dy = 2 * design.y_extent / ny / length_scale
        rx, sx = exp(-dx), sqrt(-expm1(-2dx))
        ry, sy = exp(-dy), sqrt(-expm1(-2dy))
        for x in 2:nx, y in 1:ny
            z[y, x] = rx * z[y, x-1] + sx * z[y, x]
        end
        for x in 1:nx, y in 2:ny
            z[y, x] = ry * z[y-1, x] + sy * z[y, x]
        end
    end
    location = log(spec.median_column)
    @. z = exp(location + spec.log_std * z)
    z
end

Turing.@model function _shadow_model(spec, likelihood)
    innovation ~ Turing.filldist(Normal(), length(spec.design.covered))
    columns = _shadow_columns(spec, innovation)
    if !all(isfinite, columns)
        Turing.@addlogprob! -Inf
        return nothing
    end
    prediction = _predict_shadow(spec.design, columns)
    Turing.@addlogprob! _scene_total_loglikelihood(likelihood, prediction)
    return columns
end

"""Construct the Turing model used by `fit_shadow` with the same prior keywords."""
function shadow_model(design::ShadowDesign; kwargs...)
    spec = _shadow_spec(design; kwargs...)
    _shadow_model(spec, _prepare_likelihood(design.data))
end

# Reuse the standard fit, chain diagnostics, predictive draws and scoring.
_prepare_prediction(data, spec::_ShadowFitSpec) = nothing
_scene_model(data, spec::_ShadowFitSpec, inputs) = _shadow_model(spec, inputs.likelihood)
_render_settings(design::ShadowDesign) = design.settings

function _posterior_prediction(sampled, row, spec::_ShadowFitSpec, data, photometry; scene_data=data)
    columns = _shadow_columns(spec, collect(sampled[row, :]))
    spec.design, _predict_shadow(spec.design, columns)
end

function _posterior_tables(source, spec::_ShadowFitSpec)
    (; covered, sensitive) = spec.design
    shape = size(covered)
    p = length(covered)
    sampled_samples = source[!, [Symbol("innovation[$j]") for j in 1:p]]
    physical = Matrix{Float64}(undef, nrow(source), p)
    for i in axes(physical, 1)
        physical[i, :] .= vec(_shadow_columns(spec, collect(sampled_samples[i, :])))
    end
    names = [Symbol("column[$y,$x]") for (y, x) in Tuple.(vec(CartesianIndices(covered)))]
    samples = DataFrame(physical, names; copycols=false)
    intervals = scene_posterior_predictive_intervals(physical)
    column_intervals = (; lower=reshape(intervals.lower, shape),
                          median=reshape(intervals.median, shape),
                          upper=reshape(intervals.upper, shape), intervals.probabilities)
    column_maps = reshape(transpose(physical), shape..., nrow(source))
    (; samples, sampled_samples, column_maps, column_intervals, covered, sensitive)
end

"""
    fit_shadow(design; median_column, log_std=1., correlation_length=0., kwargs...)

Fit one shared, positive dust column map at fixed geometry and material with
Turing. The lognormal prior has the given median and natural-log standard
deviation. A positive correlation length in scene length units smooths the
log columns along both grid axes. Zero gives independent pixels.

Accepts the sampling and prediction keywords of `fit_scene`. In addition to
the usual diagnostics and predictions, `column_maps[:, :, i]` corresponds to
posterior row i. `column_intervals` gives marginal 16/50/84 percentiles.
Pixels where `sensitive` is false are informed only by the spatial prior.
"""
function fit_shadow(design::ShadowDesign; median_column, log_std=1.,
                    correlation_length=0., kwargs...)
    spec = _shadow_spec(design; median_column, log_std, correlation_length)
    _fit(design.data, spec; kwargs...)
end
