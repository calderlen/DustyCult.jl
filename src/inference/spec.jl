using Distributions

const SCENE_PARAMETER_TRANSFORMS = (:identity, :log, :softplus, :bounded, :affine)

abstract type AbstractSceneParameter end

"""
One continuously sampled scene parameter and its physical transformation.

`prior` describes the sampled value. With `transform=:affine`, the scene
builder receives `offset + scale * sampled_value` under `physical_name`.
The offset defaults to zero and the scale to one. Both must be finite and
the scale must be nonzero.
"""
struct SceneParameterSpec{D} <: AbstractSceneParameter
    sampled_name::Symbol
    physical_name::Symbol
    prior::D
    transform::Symbol
    lower::Float64
    upper::Float64
    offset::Float64
    scale::Float64

    function SceneParameterSpec(
        sampled_name, physical_name, prior, transform, lower, upper, offset=0.0, scale=1.0,
    )
        settings = _transform_settings(transform, lower, upper, offset, scale)
        new{typeof(prior)}(Symbol(sampled_name), Symbol(physical_name), prior, settings...)
    end
end

function SceneParameterSpec(
    sampled_name,
    physical_name,
    prior;
    transform=:identity,
    lower=-Inf,
    upper=Inf,
    offset=0.0,
    scale=1.0,
)
    SceneParameterSpec(sampled_name, physical_name, prior, transform, lower, upper, offset, scale)
end

function _transform_settings(transform, lower, upper, offset, scale)
    transform = Symbol(transform)
    transform in SCENE_PARAMETER_TRANSFORMS || throw(ArgumentError(
        "unsupported scene parameter transform: $transform",
    ))
    lower = Float64(lower)
    upper = Float64(upper)
    offset = Float64(offset)
    scale = Float64(scale)
    if transform === :affine
        isfinite(offset) || throw(ArgumentError("affine offset must be finite"))
        isfinite(scale) && !iszero(scale) || throw(ArgumentError("affine scale must be finite and nonzero"))
    elseif !iszero(offset) || !isone(scale)
        throw(ArgumentError("offset and scale require transform=:affine"))
    end
    if transform === :bounded
        isfinite(lower) && isfinite(upper) && lower < upper || throw(ArgumentError(
            "bounded parameters require finite lower < upper",
        ))
    end

    (transform, lower, upper, offset, scale)
end

"""
A complete continuous-parameter specification for a photometric scene.

`build_scene` must accept either `(physical_parameters)` or
`(physical_parameters, observations)`. Physical parameters are supplied as a
`NamedTuple`. The resulting scene is passed to
`DustyCult.predict_observations(scene, observations)`.
"""
struct SceneFitSpec{F,P}
    name::String
    parameters::Vector{SceneParameterSpec}
    build_scene::F
    predictor::P
end

function SceneFitSpec(
    name,
    parameters,
    build_scene;
    predictor=_default_scene_predictor,
)
    parameters = SceneParameterSpec[parameter for parameter in parameters]
    isempty(parameters) && throw(ArgumentError("a scene fit requires at least one sampled parameter"))
    _require_unique_scene_parameter_names(parameters)
    SceneFitSpec{typeof(build_scene),typeof(predictor)}(
        string(name),
        parameters,
        build_scene,
        predictor,
    )
end

function scene_transform_parameter(parameter::AbstractSceneParameter, sampled_value)
    if parameter.transform === :identity
        sampled_value
    elseif parameter.transform === :affine
        parameter.offset + parameter.scale * sampled_value
    elseif parameter.transform === :log
        exp(sampled_value)
    elseif parameter.transform === :softplus
        _softplus(sampled_value)
    elseif parameter.transform === :bounded
        parameter.lower + (parameter.upper - parameter.lower) * _logistic(sampled_value)
    else
        throw(ArgumentError("unsupported scene parameter transform: $(parameter.transform)"))
    end
end

function scene_inverse_transform(parameter::AbstractSceneParameter, physical_value)
    if parameter.transform === :identity
        physical_value
    elseif parameter.transform === :affine
        (physical_value - parameter.offset) / parameter.scale
    elseif parameter.transform === :log
        physical_value > 0 || throw(DomainError(physical_value, "a log-transformed physical value must be positive"))
        log(physical_value)
    elseif parameter.transform === :softplus
        physical_value > 0 || throw(DomainError(physical_value, "a softplus-transformed physical value must be positive"))
        physical_value > 30 ? physical_value : log(expm1(physical_value))
    elseif parameter.transform === :bounded
        parameter.lower < physical_value < parameter.upper || throw(DomainError(
            physical_value,
            "a bounded physical value must lie strictly between its bounds",
        ))
        fraction = (physical_value - parameter.lower) / (parameter.upper - parameter.lower)
        log(fraction) - log1p(-fraction)
    else
        throw(ArgumentError("unsupported scene parameter transform: $(parameter.transform)"))
    end
end

function _physical_parameters(parameters, sampled_values)
    length(sampled_values) == length(parameters) || throw(ArgumentError(
        "sampled value count does not match parameter specification",
    ))
    names = Tuple(parameter.physical_name for parameter in parameters)
    values = Tuple(scene_transform_parameter(p, x) for (p, x) in zip(parameters, sampled_values))
    NamedTuple{names}(values)
end

scene_physical_parameters(spec::SceneFitSpec, sampled_values) =
    _physical_parameters(spec.parameters, sampled_values)

function _build_scene(builder, observations, parameters...)
    if observations !== nothing && applicable(builder, parameters..., observations)
        return builder(parameters..., observations)
    end
    builder(parameters...)
end

function build_scene_from_parameters(spec::SceneFitSpec, sampled_values, observations=nothing)
    _build_scene(spec.build_scene, observations, scene_physical_parameters(spec, sampled_values))
end

predict_scene(spec, scene, observations) = spec.predictor(scene, observations)
_default_scene_predictor(scene, observations) = predict_observations(scene, observations)

function _require_unique_scene_parameter_names(parameters; reserved=())
    sampled_names = getfield.(parameters, :sampled_name)
    physical_names = getfield.(parameters, :physical_name)
    allunique(sampled_names) || throw(ArgumentError("sampled scene parameter names must be unique"))
    allunique(physical_names) || throw(ArgumentError("physical scene parameter names must be unique"))
    for name in reserved
        (name in sampled_names || name in physical_names) && throw(ArgumentError(
            "parameter name $name is reserved for posterior table metadata",
        ))
    end
    nothing
end
