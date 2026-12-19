using DataFrames
import PosteriorStats
using Random
using Statistics: mean, var

function _predictive_criteria(log_likelihood)
    # PSIS estimates sampling efficiency within chains. WAIC pools all draws.
    pooled = reshape(log_likelihood, :, size(log_likelihood, 3))
    n_draws, n_points = size(pooled)
    n_draws >= 4 || throw(ArgumentError("scene comparison requires at least four posterior draws"))
    loo = PosteriorStats.loo(log_likelihood)
    pareto_k = loo.pointwise.pareto_shape
    loo_reliable = all(k -> isfinite(k) && k <= 0.7, pareto_k) && all(isfinite, loo.pointwise.reff)
    lppd = _scene_logmeanexp.(eachcol(pooled))
    penalty = [var(point; corrected=true) for point in eachcol(pooled)]
    waic = -2 .* (lppd .- penalty)
    waic_se = n_points > 1 ? sqrt(n_points * var(waic; corrected=true)) : 0.0
    (; pooled, n_draws, n_points, lppd, penalty, waic, waic_se, loo, pareto_k, loo_reliable)
end

"""Calculate WAIC and PSIS-LOO from all retained draws of a scene fit."""
function scene_information_criteria(fit; name=nothing)
    criteria = _predictive_criteria(scene_pointwise_loglikelihoods(fit))
    (; n_draws, n_points, loo, pareto_k, loo_reliable) = criteria
    best_log_likelihood = maximum(sum(criteria.pooled; dims=2))
    parameter_count = ncol(fit.sampled_samples)
    model_name = something(name, fit.model_name)

    (;
        model=string(model_name),
        n_parameters=parameter_count,
        n_points,
        n_draws,
        best_log_likelihood,
        waic=sum(criteria.waic),
        waic_se=criteria.waic_se,
        p_waic=sum(criteria.penalty),
        elpd_loo=loo.estimates.elpd,
        elpd_loo_se=loo.estimates.se_elpd,
        looic=-2 * loo.estimates.elpd,
        p_loo=loo.estimates.p,
        pareto_k_max=maximum(pareto_k),
        loo_reliable,
        aic_approx=2parameter_count - 2best_log_likelihood,
        bic_approx=log(n_points) * parameter_count - 2best_log_likelihood,
    )
end

"""
Compare scene families evaluated on exactly the same usable observations.

This reports WAIC and PSIS-LOO. Check the Pareto shape diagnostic before using
the LOO scores. For repeated dips, prefer exact leave-one-event-out refits.
"""
function compare_scene_fits(fits)
    entries = fits isa AbstractDict ? collect(pairs(fits)) : collect(enumerate(fits))
    isempty(entries) && throw(ArgumentError("at least one fitted scene is required"))
    reference = last(first(entries))
    for (name, fit) in entries
        hasproperty(fit, :observations) && hasproperty(fit, :valid_indices) ||
            throw(ArgumentError("scene fit $name must retain observations and valid indices"))
    end
    indices = reference.valid_indices
    indices == scene_valid_indices(reference.observations) || throw(ArgumentError(
        "reference scene fit usable indices do not match its retained observations",
    ))
    for (name, fit) in Iterators.drop(entries, 1)
        fit.valid_indices == indices || throw(ArgumentError(
            "scene fit $name does not use the same valid likelihood rows",
        ))
        _same_observations(reference.observations, fit.observations) || throw(ArgumentError(
            "scene fit $name uses different observations or photometric calibration",
        ))
    end

    table = DataFrame([
        scene_information_criteria(fit; name=string(name))
        for (name, fit) in entries
    ])
    minimum_waic = minimum(table.waic)
    table.delta_waic = table.waic .- minimum_waic
    relative_weight = exp.(-0.5 .* table.delta_waic)
    table.waic_weight = relative_weight ./ sum(relative_weight)
    minimum_looic = minimum(table.looic)
    table.delta_looic = table.looic .- minimum_looic
    loo_relative_weight = exp.(-0.5 .* table.delta_looic)
    table.loo_weight = loo_relative_weight ./ sum(loo_relative_weight)
    loo_order = sortperm(table.looic)
    loo_rank = similar(loo_order)
    loo_rank[loo_order] = eachindex(loo_order)
    table.loo_rank = loo_rank
    sort!(table, :waic)
    table.rank = collect(1:nrow(table))
    select!(
        table,
        :rank,
        :model,
        :waic,
        :delta_waic,
        :waic_weight,
        :waic_se,
        :p_waic,
        :looic,
        :delta_looic,
        :loo_weight,
        :loo_rank,
        :elpd_loo,
        :elpd_loo_se,
        :p_loo,
        :pareto_k_max,
        :loo_reliable,
        :aic_approx,
        :bic_approx,
        :best_log_likelihood,
        :n_parameters,
        :n_points,
        :n_draws,
    )
    table
end

# Compare columns in row order. isequal handles matching NaNs and missing values.
_same_fields(a, b) = all(k -> isequal(getfield(a, k), getfield(b, k)), fieldnames(typeof(a)))

function _same_observations(a, b)
    a === b && return true
    typeof(a) === typeof(b) || return false
    _same_fields(_observation_set(a), _observation_set(b)) || return false
    a isa ObservationSet && return true

    left, right = a.calibration, b.calibration
    left === right && return true
    for key in fieldnames(PhotometricCalibration)
        key === :bandpasses && continue
        isequal(getfield(left, key), getfield(right, key)) || return false
    end
    # Independently loaded response curves can have identical samples.
    keys(left.bandpasses) == keys(right.bandpasses) || return false
    all(_same_fields(pass, right.bandpasses[key]) for (key, pass) in left.bandpasses)
end

"""
Estimate a scene family's marginal likelihood by direct prior Monte Carlo.

This is a proper evidence estimator: every raw parameter is drawn independently
from the prior declared in `SceneFitSpec`, and the evidence is the prior mean of
the complete data likelihood. It is deliberately conservative about its
diagnostics because prior Monte Carlo becomes inefficient when the posterior
occupies a tiny fraction of prior volume. A low `effective_samples` value means
the estimate should be replaced by a dedicated nested-sampling or
thermodynamic-integration run before interpreting Bayes factors.
"""
function estimate_scene_log_evidence(
    observations,
    spec::SceneFitSpec;
    n_prior_draws::Integer=10_000,
    rng=Random.default_rng(),
)
    n_prior_draws >= 2 || throw(ArgumentError("scene evidence requires at least two prior draws"))
    inputs = _prepare_fit(observations, spec)
    valid_indices = inputs.likelihood.valid_indices

    log_likelihood = Vector{Float64}(undef, n_prior_draws)
    for draw in eachindex(log_likelihood)
        sampled_values = [rand(rng, parameter.prior) for parameter in spec.parameters]
        scene = build_scene_from_parameters(spec, sampled_values, observations)
        log_likelihood[draw] = _scene_score(spec, scene, observations, inputs)
    end

    any(isnan, log_likelihood) && throw(ArgumentError(
        "prior-predictive likelihood evaluation returned NaN",
    ))
    any(==(Inf), log_likelihood) && throw(ArgumentError(
        "prior-predictive likelihood evaluation returned positive infinity",
    ))
    finite_values = filter(isfinite, log_likelihood)
    isempty(finite_values) && throw(ArgumentError(
        "all prior-predictive likelihood evaluations were non-finite",
    ))
    maximum_loglikelihood = maximum(finite_values)
    scaled_likelihood = map(log_likelihood) do value
        value === -Inf ? 0.0 : exp(value - maximum_loglikelihood)
    end
    mean_scaled = mean(scaled_likelihood)
    mean_scaled > 0 || throw(ArgumentError("prior-predictive evidence underflowed to zero"))
    log_evidence = maximum_loglikelihood + log(mean_scaled)
    variance_scaled = var(scaled_likelihood; corrected=true)
    log_evidence_se = sqrt(variance_scaled / n_prior_draws) / mean_scaled
    weight_sum = sum(scaled_likelihood)
    effective_samples = weight_sum^2 / sum(abs2, scaled_likelihood)

    summary = (;
        model=spec.name,
        method=:prior_monte_carlo,
        n_prior_draws=Int(n_prior_draws),
        n_zero_likelihood=count(==(-Inf), log_likelihood),
        n_points=length(valid_indices),
        log_evidence,
        log_evidence_se,
        effective_samples,
        effective_fraction=effective_samples / n_prior_draws,
        reliable=effective_samples >= 100 && log_evidence_se <= 0.25,
        maximum_loglikelihood,
    )
    (; summary, log_likelihood, valid_indices)
end

"""
Compare marginal likelihoods for a dictionary of model names and `DustyCult.SceneFitSpec` values.

Dictionary keys label the results. Models draw from `rng` in alphabetical
order so the same seed gives the same estimates across dictionary layouts.
The comparison table is ranked by evidence. Individual estimates retain
the prior-draw log likelihoods and their observation indices.
"""
function compare_scene_evidence(
    observations,
    models::AbstractDict{String,<:SceneFitSpec};
    n_prior_draws::Integer=10_000,
    rng=Random.default_rng(),
)
    isempty(models) && throw(ArgumentError("at least one scene specification is required"))
    any(name -> isempty(strip(name)), keys(models)) &&
        throw(ArgumentError("scene evidence model names cannot be empty"))

    estimates = Dict{String,NamedTuple}()
    for name in sort!(collect(keys(models)))
        estimate = estimate_scene_log_evidence(observations, models[name]; n_prior_draws, rng)
        summary = (; estimate.summary..., model=name)
        estimates[name] = (; estimate..., summary)
    end

    table = DataFrame([estimate.summary for estimate in values(estimates)])
    table.delta_log_evidence = table.log_evidence .- maximum(table.log_evidence)
    relative = exp.(table.delta_log_evidence)
    table.equal_prior_probability = relative ./ sum(relative)
    sort!(table, :log_evidence; rev=true)
    table.rank = collect(1:nrow(table))
    select!(table, :rank, :model, :log_evidence, :log_evidence_se, :delta_log_evidence,
        :equal_prior_probability, :effective_samples, :effective_fraction, :reliable,
        :maximum_loglikelihood, :n_prior_draws, :n_zero_likelihood, :n_points, :method)
    (; comparison=table, estimates, observations, specifications=models)
end

"""
Aggregate pointwise posterior log likelihoods into event, visit, or season units.

`groups` may align with every observation row or only with `fit.valid_indices`.
The returned array has dimensions (draw, chain, group).
"""
function scene_grouped_loglikelihoods(fit, groups)
    group_values = collect(groups)
    valid_groups = if length(group_values) == length(scene_observed(fit.observations))
        group_values[fit.valid_indices]
    elseif length(group_values) == length(fit.valid_indices)
        group_values
    else
        throw(ArgumentError(
            "group labels must align with all observation rows or usable likelihood rows",
        ))
    end

    log_likelihood = scene_pointwise_loglikelihoods(fit)
    labels = unique(valid_groups)
    grouped = zeros(Float64, size(fit.chain_rows)..., length(labels))
    for (group_index, label) in enumerate(labels)
        for point in findall(isequal(label), valid_groups)
            @views grouped[:, :, group_index] .+= log_likelihood[:, :, point]
        end
    end
    (; log_likelihood=grouped, labels, valid_groups)
end

"""Grouped WAIC and PSIS-LOO for event-, visit-, or season-level predictive units."""
function scene_grouped_information_criteria(fit, groups; name=nothing)
    grouped = scene_grouped_loglikelihoods(fit, groups)
    log_likelihood = grouped.log_likelihood
    (; n_draws, lppd, penalty, waic, waic_se, loo, pareto_k, loo_reliable) =
        _predictive_criteria(log_likelihood)
    per_group = DataFrame(
        group=grouped.labels,
        lppd=lppd,
        p_waic=penalty,
        waic=waic,
        elpd_loo=loo.pointwise.elpd,
        pareto_k=pareto_k,
    )
    summary = (;
        model=string(something(name, fit.model_name)),
        n_groups=length(grouped.labels),
        n_draws,
        grouped_waic=sum(waic),
        grouped_waic_se=waic_se,
        grouped_p_waic=sum(penalty),
        grouped_elpd_loo=loo.estimates.elpd,
        grouped_elpd_loo_se=loo.estimates.se_elpd,
        grouped_looic=-2 * loo.estimates.elpd,
        grouped_p_loo=loo.estimates.p,
        pareto_k_max=maximum(pareto_k),
        loo_reliable,
    )
    (; summary, per_group, log_likelihood, labels=grouped.labels)
end

"""
Return log likelihoods for `PosteriorStats.loo` in (draw, chain, predictive unit) order.

Pass event IDs for whole dips or visit IDs to group correlated exposures.
"""
function scene_psis_loo_input(fit; groups=nothing)
    if groups === nothing
        return (;
            log_likelihood=scene_pointwise_loglikelihoods(fit),
            labels=copy(fit.valid_indices),
            unit=:observation,
        )
    end
    grouped = scene_grouped_loglikelihoods(fit, groups)
    (;
        log_likelihood=grouped.log_likelihood,
        labels=grouped.labels,
        unit=:group,
    )
end

function _scene_logmeanexp(values)
    isempty(values) && throw(ArgumentError("logmeanexp requires at least one value"))
    any(isnan, values) && throw(ArgumentError("logmeanexp input contains NaN"))
    maximum_value = maximum(values)
    maximum_value === -Inf && return -Inf
    maximum_value === Inf && return Inf
    maximum_value + log(mean(exp.(values .- maximum_value)))
end
