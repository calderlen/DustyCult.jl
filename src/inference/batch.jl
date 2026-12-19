using DataFrames
using Random

function _check_batch(windows, fit_kwargs)
    isempty(windows) && throw(ArgumentError("at least one event window is required"))
    # Turing can silently accept unused keywords forwarded through fit_scene.
    for option in (:skip, :resume_fits, :on_fit_complete, :continue_on_error)
        haskey(fit_kwargs, option) && throw(ArgumentError("unsupported batch keyword: $option"))
    end
end

function _fit_event(window, data, builder, fit_kwargs)
    isempty(data) && throw(ArgumentError("no observations to fit for $(event_window_key(window))"))
    spec = builder(window, data)
    spec isa SceneFitSpec || throw(ArgumentError("the event builder must return a SceneFitSpec"))
    fit_scene(data, spec; fit_kwargs...)
end

"""
Fit one scene family independently in each supplied window.

`spec_builder(window, data)` receives the selected rows, including any
`context_selector` rows. Fits are keyed by `(candidate_id, event_id)`.
An empty selection or a failed fit stops the batch.
"""
function fit_event_windows(
    observations, windows::EventWindowSet, spec_builder;
    context_selector=nothing, fit_kwargs...,
)
    _check_batch(windows, fit_kwargs)
    fits = Dict{Tuple{String,String},NamedTuple}()
    for window in windows
        data = slice_event_window(observations, window; context_selector)
        fits[event_window_key(window)] = _fit_event(window, data, spec_builder, fit_kwargs)
    end
    (; windows, fits)
end

"""
Fit all requested scene families on the same rows of each dip.

Pass a dictionary of string labels to builders accepting `(window, data)`.
Within each window, models run in alphabetical order by label. Set `compare=true`
to compute WAIC and PSIS-LOO across all draws for two or more models.
"""
function fit_event_model_grid(
    observations, windows::EventWindowSet, builders::AbstractDict{String};
    context_selector=nothing, compare::Bool=false, fit_kwargs...,
)
    _check_batch(windows, fit_kwargs)
    isempty(builders) && throw(ArgumentError("at least one model builder is required"))
    labels = sort!(collect(keys(builders)))
    any(label -> isempty(strip(label)), labels) && throw(ArgumentError("model names cannot be empty"))

    fits = Dict{Tuple{String,String},Dict{String,NamedTuple}}()
    comparisons = Dict{Tuple{String,String},DataFrame}()
    for window in windows
        key = event_window_key(window)
        data = slice_event_window(observations, window; context_selector)
        event_fits = Dict{String,NamedTuple}()
        for label in labels
            event_fits[label] = _fit_event(window, data, builders[label], fit_kwargs)
        end
        fits[key] = event_fits
        if compare && length(event_fits) >= 2
            comparisons[key] = compare_scene_fits(event_fits)
        end
    end
    (; windows, fits, comparisons)
end

"""
Refit on every observation outside each held-out window for a single target.

`spec_builder(held_out_window, training_data)` receives the training rows only.
The scene builder also uses training data for each posterior draw. The predictor
receives the held-out rows to evaluate their times, bands and exposures.
The joint score marginalizes the whole event over posterior draws. Pointwise
scores marginalize each measurement separately. Held-out predictions use
freshly selected training draws even when `n_predictive_draws=nothing`.

Rows of each held-out log likelihood matrix map to training posterior rows
via `held_out_predictive_draw_indices`. Columns map to original observation
rows via `held_out_observation_ids`.
"""
function leave_one_event_out_refits(
    observations, windows::EventWindowSet, spec_builder;
    n_held_out_predictive_draws::Integer=200,
    held_out_predictive_rng=Random.default_rng(),
    fit_kwargs...,
)
    _check_batch(windows, fit_kwargs)
    n_held_out_predictive_draws >= 1 || throw(ArgumentError(
        "n_held_out_predictive_draws must be positive",
    ))
    rows = NamedTuple[]
    fits = Dict{Tuple{String,String},NamedTuple}()
    held_out_loglikelihoods = Dict{Tuple{String,String},Matrix{Float64}}()
    held_out_observation_ids = Dict{Tuple{String,String},Vector{Int}}()
    held_out_predictive_draw_indices = Dict{Tuple{String,String},Vector{Int}}()
    all_indices = eachindex(scene_times(observations))

    for window in windows
        key = event_window_key(window)
        held_out_indices = event_window_indices(observations, window)
        training_indices = setdiff(all_indices, held_out_indices)
        isempty(held_out_indices) && throw(ArgumentError("held-out event $key has no observations"))
        isempty(training_indices) && throw(ArgumentError("no training observations remain for $key"))

        held_out = scene_subset_observations(observations, held_out_indices)
        training = scene_subset_observations(observations, training_indices)
        likelihood = _prepare_likelihood(held_out)
        fit = _fit_event(window, training, spec_builder, fit_kwargs)
        draws = _predictive_draws(fit.sampled_samples, fit.spec, held_out,
            n_held_out_predictive_draws, held_out_predictive_rng; scene_data=training)
        log_likelihood = _loglikelihood_draws(likelihood, draws.fluxes)
        pointwise = _scene_logmeanexp.(eachcol(log_likelihood))
        joint_by_draw = vec(sum(log_likelihood; dims=2))

        fits[key] = fit
        held_out_loglikelihoods[key] = log_likelihood
        held_out_observation_ids[key] = held_out_indices[likelihood.valid_indices]
        held_out_predictive_draw_indices[key] = draws.rows
        push!(rows, (;
            window.candidate_id, window.event_id,
            n_train=length(training_indices),
            n_held_out=length(held_out_indices),
            n_held_out_usable=size(log_likelihood, 2),
            n_held_out_predictive_draws=size(log_likelihood, 1),
            joint_event_log_predictive_density=_scene_logmeanexp(joint_by_draw),
            summed_pointwise_elpd=sum(pointwise),
            mean_pointwise_elpd=mean(pointwise),
        ))
    end
    (; observations, windows, fits, scores=DataFrame(rows), held_out_loglikelihoods,
        held_out_observation_ids, held_out_predictive_draw_indices)
end
