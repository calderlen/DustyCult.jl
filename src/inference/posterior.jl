using DataFrames
import MCMCDiagnosticTools
using Random
using Statistics: quantile

function _parameter_column(source, base, index, parameter, scale)
    raw = source[!, Symbol(base, "[$index]")]
    scale === :sampled && return parameter.sampled_name, raw
    scale === :physical && return parameter.physical_name, scene_transform_parameter.(Ref(parameter), raw)
    throw(ArgumentError("scale must be :physical or :sampled"))
end

scene_samples_table(chain, spec::SceneFitSpec; scale=:physical) =
    _samples_table(DataFrame(chain), spec, Symbol(scale))

function _samples_table(source, spec::SceneFitSpec, scale)
    table = DataFrame()
    for (index, parameter) in enumerate(spec.parameters)
        name, values = _parameter_column(source, "raw_parameter", index, parameter, scale)
        table[!, name] = values
    end
    table
end

function _posterior_tables(source, spec::SceneFitSpec)
    (; samples=_samples_table(source, spec, :physical),
        sampled_samples=_samples_table(source, spec, :sampled))
end

# Each column points into the posterior tables in iteration order for one chain.
function _chain_rows(source)
    stack(groupby(source, :chain; sort=true)) do chain
        parentindices(chain)[1][sortperm(chain.iter)]
    end
end

function _parameter_diagnostics(samples, chain_rows)
    draws, chains = size(chain_rows)
    rows = map(names(samples)) do parameter
        x = samples[!, parameter][chain_rows]
        # The default split-chain ESS needs more than four draws per half.
        if draws < 10
            rhat = chains > 1 && draws >= 4 ? MCMCDiagnosticTools.rhat(x) : missing
            return (; parameter, rhat, ess_bulk=missing, ess_tail=missing, mcse=missing)
        end
        bulk = MCMCDiagnosticTools.ess_rhat(x)
        (; parameter, rhat=chains > 1 ? bulk.rhat : missing, ess_bulk=bulk.ess,
            ess_tail=MCMCDiagnosticTools.ess(x; kind=:tail),
            mcse=MCMCDiagnosticTools.mcse(x))
    end
    DataFrame(rows)
end

_posterior_scene(spec::SceneFitSpec, raw, observations) =
    build_scene_from_parameters(spec, raw, observations)

_render_settings(scene) = nothing
_render_settings(scene::PhysicalScene) = scene.settings

function _render_settings(series::EventSceneSeries)
    events = Dict(key => _render_settings(scene) for (key, scene) in series.scenes)
    (; events, outside_scene=_render_settings(series.outside_scene))
end

function _posterior_prediction(sampled, row, spec, observations, photometry; scene_data=observations)
    scene = _posterior_scene(spec, collect(sampled[row, :]), scene_data)
    scene, collect(_predict_scene(spec, scene, observations, photometry))
end

function _predictive_draws(sampled, spec, observations, n_draws, rng,
    photometry=_prepare_prediction(observations, spec); scene_data=observations)
    count = min(Int(n_draws), nrow(sampled))
    count > 0 || throw(ArgumentError("at least one posterior draw is required"))
    rows = randperm(rng, nrow(sampled))[1:count]
    fluxes = nothing
    settings = Vector{Any}(undef, count)
    for (i, row) in enumerate(rows)
        scene, modeled = _posterior_prediction(sampled, row, spec, observations, photometry; scene_data)
        if i == 1
            fluxes = Matrix{Float64}(undef, count, length(modeled))
        elseif length(modeled) != size(fluxes, 2)
            throw(ArgumentError("prediction length changed between posterior draws"))
        end
        fluxes[i, :] .= modeled
        settings[i] = _render_settings(scene)
    end
    render_settings = allequal(settings) ? first(settings) : settings
    (; fluxes, rows, render_settings)
end

function scene_posterior_predictive_fluxes(
    chain, spec::SceneFitSpec, observations; n_draws=200, rng=Random.default_rng(),
)
    sampled = scene_samples_table(chain, spec; scale=:sampled)
    _predictive_draws(sampled, spec, observations, n_draws, rng).fluxes
end

function scene_posterior_predictive_intervals(predictions; probabilities=(0.16, 0.5, 0.84))
    length(probabilities) == 3 || throw(ArgumentError("exactly three interval probabilities are required"))
    all(probability -> 0 <= probability <= 1, probabilities) || throw(ArgumentError(
        "posterior predictive probabilities must lie in [0, 1]",
    ))
    n_points = size(predictions, 2)
    lower = Vector{Float64}(undef, n_points)
    median = similar(lower)
    upper = similar(lower)
    for point in 1:n_points
        values = view(predictions, :, point)
        lower[point], median[point], upper[point] = quantile(values, probabilities)
    end
    (; lower, median, upper, probabilities)
end

function scene_loglikelihood_draws(observations, predictions; valid_indices=nothing)
    _loglikelihood_draws(_prepare_likelihood(observations, valid_indices), predictions)
end

function _loglikelihood_draws(likelihood, predictions)
    size(predictions, 2) == likelihood.n_rows || throw(ArgumentError(
        "prediction matrix must have one column per observation row",
    ))
    result = Matrix{Float64}(undef, size(predictions, 1), length(likelihood.valid_indices))
    for draw in axes(predictions, 1)
        _pointwise_loglikelihood!(@view(result[draw, :]), likelihood, @view(predictions[draw, :]))
    end
    result
end

function _pointwise_loglikelihood!(result, likelihood, modeled)
    length(modeled) == likelihood.n_rows || throw(ArgumentError(
        "predict_observations must return one value per observation row",
    ))
    for (j, index) in enumerate(likelihood.valid_indices)
        result[j] = _point_loglikelihood(likelihood.points[j], modeled[index])
    end
end

fit_scene(observations, spec::SceneFitSpec; kwargs...) = _fit(observations, spec; kwargs...)

function _fit(observations, spec; n_predictive_draws=200, rng=Random.default_rng(), kwargs...)
    inputs = _prepare_fit(observations, spec)
    model = _scene_model(observations, spec, inputs)
    sampling = _sample_model(model; rng, kwargs...)
    source = DataFrame(sampling.chain)
    tables = _posterior_tables(source, spec)
    chain_rows = _chain_rows(source)
    diagnostics = _parameter_diagnostics(tables.samples, chain_rows)
    # Reserve one seed even when plotting is off so later fits in a batch stay reproducible.
    predictive_rng = Xoshiro(rand(rng, UInt64))
    draws = n_predictive_draws === nothing ? (; fluxes=nothing, rows=Int[], render_settings=nothing) :
        _predictive_draws(tables.sampled_samples, spec, observations, n_predictive_draws,
            predictive_rng, inputs.photometry)
    predictive_fluxes = draws.fluxes
    predictive_intervals = predictive_fluxes === nothing ? nothing :
        scene_posterior_predictive_intervals(predictive_fluxes)
    pointwise_loglikelihood = predictive_fluxes === nothing ? nothing :
        _loglikelihood_draws(inputs.likelihood, predictive_fluxes)
    posterior_predictive = (;
        requested_draw_count=n_predictive_draws, realized_draw_count=length(draws.rows),
        interval_probabilities=predictive_intervals === nothing ? nothing : collect(predictive_intervals.probabilities),
        rng_type=string(typeof(predictive_rng)), rng_state_recorded=false,
    )
    (;
        model_name=spec.name, spec, observations, chain=sampling.chain, chain_rows, diagnostics, tables...,
        predictive_draw_indices=draws.rows, predictive_fluxes, predictive_intervals,
        valid_indices=inputs.likelihood.valid_indices, pointwise_loglikelihood,
        render_settings=draws.render_settings,
        configuration=(; sampling=sampling.configuration, posterior_predictive),
    )
end

"""
Evaluate every retained draw in (iteration, chain, observation) order.
Reuse the rows already rendered for prediction and evaluate the rest on demand.
"""
function scene_pointwise_loglikelihoods(fit)
    inputs = _prepare_fit(fit.observations, fit.spec)
    result = Array{Float64}(undef, size(fit.chain_rows)..., length(fit.valid_indices))
    cached = zeros(Int, length(fit.chain_rows))
    cached[fit.predictive_draw_indices] .= eachindex(fit.predictive_draw_indices)
    for index in CartesianIndices(fit.chain_rows)
        row = fit.chain_rows[index]
        destination = @view result[index, :]
        if cached[row] != 0
            destination .= @view fit.pointwise_loglikelihood[cached[row], :]
        else
            _, modeled = _posterior_prediction(fit.sampled_samples, row, fit.spec,
                fit.observations, inputs.photometry)
            _pointwise_loglikelihood!(destination, inputs.likelihood, modeled)
        end
    end
    result
end
