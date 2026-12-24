using ADTypes: AutoForwardDiff
using Distributions: Normal, logpdf, logcdf, logccdf
using Random
import Turing

_fit_windows(::SceneFitSpec) = nothing

function _prepare_prediction(observations, spec)
    spec.predictor === _default_scene_predictor || return nothing
    if observations isa PhotometricDataset
        return _prepare_photometry(observations, _fit_windows(spec))
    elseif observations isa JointDataset
        return _prepare_joint(observations, _fit_windows(spec))
    end
    nothing
end

function _predict_scene(spec, scene, observations, photometry)
    if photometry !== nothing && scene isa Union{PhysicalScene,EventSceneSeries}
        return _predict_photometry(scene, observations, photometry)
    end
    predict_scene(spec, scene, observations)
end

function _prepare_fit(observations, spec)
    likelihood = _prepare_likelihood(observations)
    isempty(likelihood.valid_indices) && throw(ArgumentError("scene likelihood has no usable observations"))
    (; likelihood, photometry=_prepare_prediction(observations, spec))
end

"""Construct a Turing model with fixed observation inputs and one scene per draw."""
scene_family_model(observations, spec::SceneFitSpec) =
    _scene_model(observations, spec, _prepare_fit(observations, spec))

Turing.@model function _scene_model(observations, spec::SceneFitSpec, inputs)
    raw_parameter = Vector{Real}(undef, length(spec.parameters))
    for index in eachindex(spec.parameters)
        raw_parameter[index] ~ spec.parameters[index].prior
    end
    scene = build_scene_from_parameters(spec, raw_parameter, observations)
    Turing.@addlogprob! _scene_score(spec, scene, observations, inputs)
end

function _scene_score(spec, scene, observations, inputs)
    _gravity_allowed(scene) || return -Inf
    modeled = try
        _predict_scene(spec, scene, observations, inputs.photometry)
    catch err
        err isa UndefinedSpectrum || rethrow()
        return -Inf
    end
    _scene_total_loglikelihood(inputs.likelihood, modeled)
end

"""Sample with ForwardDiff NUTS by default, or pass a custom Turing sampler."""
sample_scene(observations, spec::SceneFitSpec; kwargs...) =
    _sample_model(scene_family_model(observations, spec); kwargs...).chain

function _sample_model(
    model;
    n_samples=1000,
    n_adapt=1000,
    n_chains=4,
    parallel=Turing.MCMCSerial(),
    progress=true,
    target_accept=0.8,
    max_depth=10,
    sampler=nothing,
    adtype=AutoForwardDiff(),
    rng=Random.default_rng(),
    kwargs...,
)
    # Turing controls adaptation separately from the number of discarded draws.
    algorithm = sampler === nothing ? Turing.NUTS(n_adapt, target_accept; adtype, max_depth) : sampler
    chain = Turing.sample(rng, model, algorithm, parallel, n_samples, n_chains;
        num_warmup=n_adapt, discard_initial=n_adapt, progress, kwargs...)
    configuration = (;
        n_samples, n_adapt, n_chains, parallel, progress,
        sampler=sampler === nothing ? (; type="Turing.NUTS", target_accept, max_depth, adtype) : sampler,
        rng_type=string(typeof(rng)), rng_state_recorded=false, extra_keywords=(; kwargs...),
    )
    (; chain, configuration)
end

_point_loglikelihood(point, modeled) = _scene_point_loglikelihood(
    point.kind, modeled, point.observed, point.error, point.lower, point.upper,
)

_likelihood_term(likelihood, modeled, j, index) =
    _point_loglikelihood(likelihood.points[j], modeled[index])

function _scene_total_loglikelihood(likelihood, modeled)
    length(modeled) == likelihood.n_rows || throw(ArgumentError(
        "predict_observations must return one value per observation row",
    ))
    total = 0.0
    for (j, index) in enumerate(likelihood.valid_indices)
        total += _likelihood_term(likelihood, modeled, j, index)
    end
    total
end

function _scene_point_loglikelihood(kind, modeled, observed, error, lower, upper)
    kind === :none && return logpdf(Normal(modeled, error), observed)

    distribution = Normal(modeled, error)
    if kind === :upper
        logcdf(distribution, upper)
    elseif kind === :lower
        logccdf(distribution, lower)
    elseif kind === :interval
        _scene_interval_logprobability(distribution, lower, upper, modeled)
    else
        throw(ArgumentError("unsupported observation censoring kind: $kind"))
    end
end

"""Stable log probability for an interval under a normal distribution."""
function _scene_interval_logprobability(distribution::Normal, lower, upper, location)
    lower <= upper || throw(ArgumentError("interval-censoring lower bound exceeds upper bound"))
    lower == upper && return -Inf

    # Narrow intervals can have identical rounded CDFs, even in log space.
    # Integrate the normal density about the midpoint through second order.
    width = upper - lower
    w = width / std(distribution)
    if w < 1e-3
        mid = lower + width / 2
        z = (mid - location) / std(distribution)
        if abs(z * w) < 1e-3
            return log(width) + logpdf(distribution, mid) + log1p(((z*w)^2 - w^2) / 24)
        end
    end

    # Subtract the smaller same-tail probabilities.  Using CDF values for an
    # interval far above the location subtracts two numbers rounded to one;
    # the complementary-CDF representation retains the tail probability.
    if lower >= location
        _scene_logdiffexp(
            logccdf(distribution, lower),
            logccdf(distribution, upper),
        )
    else
        _scene_logdiffexp(
            logcdf(distribution, upper),
            logcdf(distribution, lower),
        )
    end
end

function _scene_logdiffexp(log_x, log_y)
    log_x > log_y || return -Inf
    delta = log_y - log_x
    log_x + (delta < -log(2) ? log1p(-exp(delta)) : log(-expm1(delta)))
end
