"""
Numerical controls for deterministic scene rendering.

The grid sizes are fixed integers so quadrature dimensions never depend on a
sampled physical parameter. `exposure_samples` sets the number of midpoint
samples per finite exposure. A single sample evaluates the central time.
`volume_samples` sets the Gauss–Legendre order per continuous ray segment.
Analytic columns bypass quadrature unless a varying survival fraction or
thermal source function requires sampling along the ray.
`material_emission_extent` is the half-width of
the local square canvas used for every thermally emitting medium; it must be
supplied whenever thermal medium emission is enabled. `body_edge_softness` is
a dimensionless smoothing width in normalized projected-silhouette quadratic.
A small positive value anti-aliases compact-body boundaries and gives gradient
samplers useful local derivatives; zero requests an exact hard raster edge.
`scattering_scale` is an effective collection solid angle multiplying the
normalized phase function in the deliberately single-scattering approximation.
"""
struct RenderSettings{TE,TS,TF,TT,TR,TU}
    source_grid_points::Int
    material_grid_points::Int
    material_emission_extent::TE
    exposure_samples::Int
    include_single_scattering::Bool
    include_thermal_emission::Bool
    scattering_scale::TS
    minimum_foreground_separation::TF
    body_edge_softness::TT
    thermal_reference_wavelength::TR
    wavelength_unit_m::TU
    volume_samples::Int
end

# Retain the original positional constructor.
RenderSettings(args::Vararg{Any,11}) = RenderSettings(args..., 64)

function RenderSettings(;
    source_grid_points::Integer=81,
    material_grid_points::Integer=81,
    material_emission_extent=nothing,
    exposure_samples::Integer=1,
    volume_samples::Integer=64,
    include_single_scattering=false,
    include_thermal_emission=true,
    scattering_scale=1.0,
    minimum_foreground_separation=0.0,
    body_edge_softness=0.02,
    thermal_reference_wavelength=550.0,
    wavelength_unit_m=1e-9,
)
    source_grid_points >= 5 || throw(ArgumentError(
        "source_grid_points must be at least five",
    ))
    material_grid_points >= 5 || throw(ArgumentError(
        "material_grid_points must be at least five",
    ))
    exposure_samples >= 1 || throw(ArgumentError("exposure_samples must be positive"))
    volume_samples >= 1 || throw(ArgumentError("volume_samples must be positive"))
    material_emission_extent === nothing ||
        (isfinite(material_emission_extent) && material_emission_extent > 0) ||
        throw(ArgumentError(
            "material_emission_extent must be finite and positive when supplied",
        ))
    isfinite(scattering_scale) && scattering_scale >= 0 || throw(ArgumentError(
        "scattering_scale must be finite and non-negative",
    ))
    isfinite(minimum_foreground_separation) && minimum_foreground_separation >= 0 ||
        throw(ArgumentError(
            "minimum_foreground_separation must be finite and non-negative",
        ))
    isfinite(body_edge_softness) && body_edge_softness >= 0 || throw(ArgumentError(
        "body_edge_softness must be finite and non-negative",
    ))
    isfinite(thermal_reference_wavelength) && thermal_reference_wavelength > 0 ||
        throw(ArgumentError(
            "thermal_reference_wavelength must be finite and positive",
        ))
    isfinite(wavelength_unit_m) && wavelength_unit_m > 0 || throw(ArgumentError(
        "wavelength_unit_m must be finite and positive",
    ))

    RenderSettings(
        Int(source_grid_points),
        Int(material_grid_points),
        material_emission_extent,
        Int(exposure_samples),
        Bool(include_single_scattering),
        Bool(include_thermal_emission),
        scattering_scale,
        minimum_foreground_separation,
        body_edge_softness,
        thermal_reference_wavelength,
        wavelength_unit_m,
        Int(volume_samples),
    )
end

"""
A complete physical scene rendered along the positive z direction.

Every luminous or compact object is a `SceneBody`; every resolved attenuating
or emitting field is a `SceneMedium`. Hierarchy is represented by the motion
objects themselves (for example, `AttachedMotion` and
`BarycentricComponentMotion`), so the scene owns no parallel parent graph and
there are no hidden host-name lookups.
"""
struct PhysicalScene{B<:Tuple,M<:Tuple,S<:RenderSettings,H<:Tuple}
    bodies::B
    media::M
    settings::S
    spectral_cache::H
end

function PhysicalScene(bodies::Tuple, media::Tuple, settings::RenderSettings)
    cache = map(m -> _spectral_cache(m,bodies,settings),media)
    PhysicalScene(bodies,media,settings,cache)
end

function PhysicalScene(bodies, media=(); settings=RenderSettings())
    body_values = Tuple(bodies)
    medium_values = Tuple(media)
    isempty(body_values) && throw(ArgumentError("a physical scene requires at least one body"))
    all(body -> body isa SceneBody, body_values) || throw(ArgumentError(
        "all physical-scene bodies must be SceneBody objects",
    ))
    all(medium -> medium isa SceneMedium, medium_values) || throw(ArgumentError(
        "all physical-scene media must be SceneMedium objects",
    ))
    settings isa RenderSettings || throw(ArgumentError(
        "physical-scene settings must be a RenderSettings object",
    ))

    body_identifiers = string.(getproperty.(body_values, :id))
    length(unique(body_identifiers)) == length(body_identifiers) || throw(ArgumentError(
        "physical-scene body identifiers must be unique",
    ))
    all(identifier -> !isempty(identifier), body_identifiers) || throw(ArgumentError(
        "physical-scene body identifiers cannot be empty",
    ))

    medium_identifiers = string.(getproperty.(medium_values, :id))
    length(unique(medium_identifiers)) == length(medium_identifiers) || throw(ArgumentError(
        "physical-scene medium identifiers must be unique",
    ))
    isempty(intersect(Set(body_identifiers), Set(medium_identifiers))) || throw(ArgumentError(
        "body and medium identifiers must be distinct",
    ))

    for body in body_values
        body.emitter === nothing || body.emitter isa AbstractEmitter || throw(ArgumentError(
            "body $(body.id) emitter must be nothing or an AbstractEmitter",
        ))
        validate_body_emitter_consistency(body)
        validate_body_motion_mass(body)
    end
    any(_scene_body_emits, body_values) || throw(ArgumentError(
        "a physical scene requires at least one luminous SceneBody",
    ))

    for medium in medium_values
        if medium.equilibrium !== nothing
            for (id, _) in medium.equilibrium.sources
                string(id) in body_identifiers || throw(ArgumentError("unknown illuminating body $id"))
            end
        end
        motion = medium.motion
        motion === nothing || motion isa AbstractMotion || motion isa Pose3D || throw(ArgumentError(
            "medium $(medium.id) motion must be nothing, a Pose3D, or an AbstractMotion",
        ))
    end

    PhysicalScene(body_values, medium_values, settings)
end

_scene_body_emits(body::SceneBody) =
    body.emitter isa AbstractEmitter && !(body.emitter isa NoEmission)

"""Return all luminous bodies in their scene order."""
emitting_bodies(scene::PhysicalScene) = Tuple(body for body in scene.bodies if _scene_body_emits(body))

"""Resolve a body by identifier."""
function scene_body(scene::PhysicalScene, identifier)
    key = string(identifier)
    for body in scene.bodies
        string(body.id) == key && return body
    end
    throw(KeyError("physical scene has no body named $key"))
end

"""Resolve a medium by identifier."""
function scene_medium(scene::PhysicalScene, identifier)
    key = string(identifier)
    for medium in scene.media
        string(medium.id) == key && return medium
    end
    throw(KeyError("physical scene has no medium named $key"))
end

"""Return the inertial pose of a scene medium at time `t`."""
function medium_pose(medium::SceneMedium, t=0.0)
    motion = medium.motion
    if motion === nothing
        zero_time = zero(t)
        return Pose3D(SceneVector3(zero_time, zero_time, zero_time))
    elseif motion isa Pose3D
        return motion
    end
    motion_pose(motion, t)
end

"""Cached poses and body velocities for one renderer time sample."""
struct PhysicalSceneState{T,BP,BV,MP,P}
    time::T
    body_poses::BP
    body_velocities::BV
    medium_poses::MP
    medium_physics::P
end

PhysicalSceneState(t,poses,velocities,frames) =
    PhysicalSceneState(t,poses,velocities,frames,map(_ -> nothing,frames))

_gravity_allowed(scene::PhysicalScene) = all(_gravity_allowed,scene.media)
_gravity_allowed(other) = true

function scene_state(scene::PhysicalScene, t)
    for medium in scene.media
        _gravity_allowed(medium) || throw(DomainError(gravity_report(medium),
            "medium $(medium.id) lies outside its gravitational limits"))
    end
    base = PhysicalSceneState(
        t,
        map(body -> body_pose(body, t), scene.bodies),
        map(body -> body_velocity(body, t), scene.bodies),
        map(medium -> medium_pose(medium, t), scene.media),
    )
    physics = map(scene.media,base.medium_poses,scene.spectral_cache) do medium, pose, cache
        _prepare_dust(medium, pose, scene.bodies, base, cache)
    end
    PhysicalSceneState(t,base.body_poses,base.body_velocities,base.medium_poses,physics)
end
