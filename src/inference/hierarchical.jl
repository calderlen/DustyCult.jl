const HierarchicalEventKey = Tuple{String,String}

"""
One conditionally sampled parameter repeated for every event in a joint fit.

`prior_builder(shared_parameters, event_key)` is evaluated inside the Turing
model after the shared parameters have been sampled and transformed to their
physical scale. It must return the prior distribution for the event parameter
on its sampled (pre-transform) scale. `event_key` is always the full
`(candidate_id, event_id)` tuple from the target's event windows.

As in `SceneParameterSpec`, `transform=:affine` maps each draw to
`offset + scale * sampled_value`. All events use the same offset and scale.
"""
struct HierarchicalEventParameterSpec{F} <: AbstractSceneParameter
    sampled_name::Symbol
    physical_name::Symbol
    prior_builder::F
    transform::Symbol
    lower::Float64
    upper::Float64
    offset::Float64
    scale::Float64

    function HierarchicalEventParameterSpec(
        sampled_name, physical_name, prior_builder, transform, lower, upper, offset=0.0, scale=1.0,
    )
        settings = _transform_settings(transform, lower, upper, offset, scale)
        new{typeof(prior_builder)}(Symbol(sampled_name), Symbol(physical_name), prior_builder, settings...)
    end
end

function HierarchicalEventParameterSpec(
    sampled_name,
    physical_name,
    prior_builder;
    transform=:identity,
    lower=-Inf,
    upper=Inf,
    offset=0.0,
    scale=1.0,
)
    HierarchicalEventParameterSpec(sampled_name, physical_name, prior_builder,
        transform, lower, upper, offset, scale)
end

"""
A genuinely hierarchical specification for a joint series of event windows.

Shared parameters are ordinary `SceneParameterSpec`s. They are sampled and
transformed before any event prior is constructed. Repeated parameters are
`HierarchicalEventParameterSpec`s whose priors may therefore depend on the
sampled physical hyperparameters and on the full event key.

The specification owns an `EventWindowSet`, so the exact time bounds,
censoring/recovery flags, gaps, and metadata remain attached to the joint fit.

`build_scene` receives `(shared_parameters, event_parameters)` or those two
arguments followed by `observations`. `event_parameters` is a dictionary keyed
by `(candidate_id, event_id)` and holding one physical `NamedTuple` per event.
The builder returns the `EventSceneSeries` (or another predictable scene object)
used by `predictor`.
"""
struct HierarchicalEventSeriesSpec{F,P}
    name::String
    windows::EventWindowSet
    event_keys::Vector{HierarchicalEventKey}
    shared_parameters::Vector{SceneParameterSpec}
    event_parameters::Vector{HierarchicalEventParameterSpec}
    build_scene::F
    predictor::P
end

function HierarchicalEventSeriesSpec(
    name,
    windows::EventWindowSet,
    shared_parameters,
    event_parameters,
    build_scene;
    predictor=_default_scene_predictor,
)
    isempty(windows) && throw(ArgumentError("a hierarchical event series requires at least one event"))
    keys = HierarchicalEventKey[event_window_key(window) for window in windows]
    shared = SceneParameterSpec[parameter for parameter in shared_parameters]
    repeated = HierarchicalEventParameterSpec[parameter for parameter in event_parameters]
    isempty(shared) && throw(ArgumentError(
        "a hierarchical event series requires at least one shared or hyperparameter",
    ))
    isempty(repeated) && throw(ArgumentError(
        "a hierarchical event series requires at least one conditional event parameter",
    ))
    _require_unique_scene_parameter_names(shared; reserved=(:draw_index,))
    _require_unique_scene_parameter_names(repeated; reserved=(:draw_index, :candidate_id, :event_id))

    HierarchicalEventSeriesSpec{typeof(build_scene),typeof(predictor)}(
        string(name),
        windows,
        keys,
        shared,
        repeated,
        build_scene,
        predictor,
    )
end

_fit_windows(spec::HierarchicalEventSeriesSpec) = spec.windows

function _event_parameters(spec, sampled_values)
    width = length(spec.event_parameters)
    length(sampled_values) == width * length(spec.event_keys) || throw(ArgumentError(
        "event sampled value count does not match hierarchical specification",
    ))
    events = Dict{HierarchicalEventKey,Any}()
    for (i, key) in enumerate(spec.event_keys)
        rows = (i - 1) * width + 1:i * width
        events[key] = _physical_parameters(spec.event_parameters, sampled_values[rows])
    end
    events
end

function hierarchical_physical_parameters(spec, shared_sampled_values, event_sampled_values)
    shared = _physical_parameters(spec.shared_parameters, shared_sampled_values)
    shared, _event_parameters(spec, event_sampled_values)
end

function build_event_series_from_parameters(
    spec::HierarchicalEventSeriesSpec,
    shared_sampled_values,
    event_sampled_values,
    observations=nothing,
)
    shared, events = hierarchical_physical_parameters(
        spec,
        shared_sampled_values,
        event_sampled_values,
    )
    _build_scene(spec.build_scene, observations, shared, events)
end

_hierarchical_event_raw_index(spec, event_index, parameter_index) =
    (event_index - 1) * length(spec.event_parameters) + parameter_index

"""Turing model with conditional event priors and a shared joint likelihood."""
hierarchical_event_series_model(observations, spec::HierarchicalEventSeriesSpec) =
    _scene_model(observations, spec, _prepare_fit(observations, spec))

function _scene_model(observations, spec::HierarchicalEventSeriesSpec, inputs)
    _validate_hierarchical_event_observations(observations, spec)
    _event_series_model(observations, spec, inputs)
end

Turing.@model function _event_series_model(observations, spec, inputs)
    shared_raw_parameter = Vector{Real}(undef, length(spec.shared_parameters))
    for index in eachindex(spec.shared_parameters)
        shared_raw_parameter[index] ~ spec.shared_parameters[index].prior
    end
    shared = _physical_parameters(spec.shared_parameters, shared_raw_parameter)

    event_parameter_count = length(spec.event_keys) * length(spec.event_parameters)
    event_raw_parameter = Vector{Real}(undef, event_parameter_count)
    for (event_index, event_key) in enumerate(spec.event_keys)
        for (parameter_index, parameter) in enumerate(spec.event_parameters)
            raw_index = _hierarchical_event_raw_index(spec, event_index, parameter_index)
            conditional_prior = parameter.prior_builder(shared, event_key)
            event_raw_parameter[raw_index] ~ conditional_prior
        end
    end

    events = _event_parameters(spec, event_raw_parameter)
    scene = _build_scene(spec.build_scene, observations, shared, events)
    Turing.@addlogprob! _scene_score(spec, scene, observations, inputs)
end

sample_event_series(observations, spec::HierarchicalEventSeriesSpec; kwargs...) =
    _sample_model(hierarchical_event_series_model(observations, spec); kwargs...).chain

function _validate_hierarchical_event_observations(observations, spec)
    for window in spec.windows
        isempty(event_window_indices(observations, window)) && throw(ArgumentError(
            "hierarchical event $(event_window_key(window)) contains no observations",
        ))
    end
    nothing
end

"""
Return shared, event-long, and combined-wide posterior sample tables.

The event table always retains separate `candidate_id` and `event_id` columns.
The wide table supports model comparison. Its event column names use a
length-prefixed encoding to avoid tuple collisions.
"""
hierarchical_event_samples_table(chain, spec::HierarchicalEventSeriesSpec; scale=:physical) =
    _samples_table(DataFrame(chain), spec, Symbol(scale))

function _samples_table(source, spec::HierarchicalEventSeriesSpec, scale)
    draws = 1:nrow(source)
    shared = DataFrame(draw_index=draws)
    events = DataFrame(
        draw_index=repeat(draws; outer=length(spec.event_keys)),
        candidate_id=repeat(first.(spec.event_keys); inner=length(draws)),
        event_id=repeat(last.(spec.event_keys); inner=length(draws)),
    )
    wide = DataFrame()
    for (i, parameter) in enumerate(spec.shared_parameters)
        name, values = _parameter_column(source, "shared_raw_parameter", i, parameter, scale)
        shared[!, name] = values
        wide[!, Symbol("shared__", name)] = values
    end

    # Store event columns in the same order as the model's flat raw vector.
    for (i, key) in enumerate(spec.event_keys)
        rows = (i - 1) * length(draws) .+ draws
        for (j, parameter) in enumerate(spec.event_parameters)
            index = _hierarchical_event_raw_index(spec, i, j)
            name, values = _parameter_column(source, "event_raw_parameter", index, parameter, scale)
            if i == 1
                events[!, name] = Vector{Float64}(undef, nrow(events))
            end
            events[rows, name] = values
            wide[!, _hierarchical_event_sample_column(key, name)] = values
        end
    end
    (; shared, events, wide)
end

function _posterior_tables(source, spec::HierarchicalEventSeriesSpec)
    physical = _samples_table(source, spec, :physical)
    sampled = _samples_table(source, spec, :sampled)
    (; spec.windows, event_keys=copy(spec.event_keys),
        samples=physical.wide, sampled_samples=sampled.wide,
        shared_samples=physical.shared, sampled_shared_samples=sampled.shared,
        event_samples=physical.events, sampled_event_samples=sampled.events)
end

function _posterior_scene(spec::HierarchicalEventSeriesSpec, raw, observations)
    n = length(spec.shared_parameters)
    build_event_series_from_parameters(spec, raw[1:n], raw[n+1:end], observations)
end

function event_series_posterior_predictive_fluxes(
    chain, spec::HierarchicalEventSeriesSpec, observations; n_draws=200, rng=Random.default_rng(),
)
    sampled = hierarchical_event_samples_table(chain, spec; scale=:sampled)
    _predictive_draws(sampled.wide, spec, observations, n_draws, rng).fluxes
end

fit_event_series(observations, spec::HierarchicalEventSeriesSpec; kwargs...) =
    _fit(observations, spec; kwargs...)

function _hierarchical_event_sample_column(event_key, parameter_name)
    candidate_id, event_id = event_key
    Symbol(
        "event__",
        ncodeunits(candidate_id),
        "_",
        candidate_id,
        "__",
        ncodeunits(event_id),
        "_",
        event_id,
        "__",
        parameter_name,
    )
end
