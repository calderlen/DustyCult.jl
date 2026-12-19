"""Projected three-dimensional shape carried by a physical scene body."""
abstract type AbstractBodyShape end

"""A mass-carrying body with no opaque projected silhouette."""
struct TransparentShape <: AbstractBodyShape end

"""A hard spherical body with radius in scene length units."""
struct Sphere{T<:Real} <: AbstractBodyShape
    radius::T

    function Sphere(radius::T) where {T<:Real}
        radius > 0 || throw(ArgumentError("sphere radius must be positive"))
        new{T}(radius)
    end
end

Sphere(; radius) = Sphere(radius)

"""
An axisymmetric oblate spheroid.

The symmetry axis is the local z axis. `polar_radius` may equal, but cannot
exceed, `equatorial_radius`; arbitrary sky orientation comes from the body's
`Pose3D`.
"""
struct OblateSpheroid{TE<:Real,TP<:Real} <: AbstractBodyShape
    equatorial_radius::TE
    polar_radius::TP

    function OblateSpheroid(equatorial_radius::TE, polar_radius::TP) where {TE<:Real,TP<:Real}
        equatorial_radius > 0 || throw(ArgumentError("equatorial_radius must be positive"))
        polar_radius > 0 || throw(ArgumentError("polar_radius must be positive"))
        polar_radius <= equatorial_radius || throw(ArgumentError(
            "polar_radius cannot exceed equatorial_radius for an oblate spheroid",
        ))
        new{TE,TP}(equatorial_radius, polar_radius)
    end
end

OblateSpheroid(; equatorial_radius, polar_radius) =
    OblateSpheroid(equatorial_radius, polar_radius)

"""
Triaxial ellipsoidal approximation to a Roche-distorted body.

The local x axis points toward the companion, local y is tangential in the
orbital plane, and local z is the spin/polar axis. This is an approximate hard
silhouette, not an equipotential surface solver.
"""
struct RocheEllipsoid{TX<:Real,TY<:Real,TZ<:Real} <: AbstractBodyShape
    companion_axis_radius::TX
    tangential_radius::TY
    polar_radius::TZ

    function RocheEllipsoid(
        companion_axis_radius::TX,
        tangential_radius::TY,
        polar_radius::TZ,
    ) where {TX<:Real,TY<:Real,TZ<:Real}
        companion_axis_radius > 0 || throw(ArgumentError(
            "companion_axis_radius must be positive",
        ))
        tangential_radius > 0 || throw(ArgumentError("tangential_radius must be positive"))
        polar_radius > 0 || throw(ArgumentError("polar_radius must be positive"))
        new{TX,TY,TZ}(companion_axis_radius, tangential_radius, polar_radius)
    end
end

RocheEllipsoid(; companion_axis_radius, tangential_radius, polar_radius) =
    RocheEllipsoid(companion_axis_radius, tangential_radius, polar_radius)

"""
A physical component in a rendered scene.

`id` identifies the component, `mass` participates in dynamics, `shape`
defines its opaque silhouette, `emitter` is either an emitter implementation
or `nothing`, and `motion` supplies its inertial pose. Massless emitting or
occulting tracers are allowed, but negative masses are rejected.
"""
struct SceneBody{I,T<:Real,S<:AbstractBodyShape,E,M<:AbstractMotion}
    id::I
    mass::T
    shape::S
    emitter::E
    motion::M

    function SceneBody(
        id::I,
        mass::T,
        shape::S,
        emitter::E,
        motion::M,
    ) where {I,T<:Real,S<:AbstractBodyShape,E,M<:AbstractMotion}
        isfinite(mass) || throw(ArgumentError("body mass must be finite"))
        mass >= 0 || throw(ArgumentError("body mass must be non-negative"))
        new{I,T,S,E,M}(id, mass, shape, emitter, motion)
    end
end

function SceneBody(
    id;
    mass=0.0,
    shape=TransparentShape(),
    emitter=nothing,
    motion=StaticMotion(),
)
    SceneBody(id, mass, shape, emitter, motion)
end

"""
Validate the physical size contract between a built-in compact emitter and its
opaque body shape.

Transparent bodies and custom emitter implementations are left to the caller.
Known spherical/oblate stellar and planetary emitters are rejected when their
emitting support and occulting silhouette disagree, rather than allowing one
radius to generate the light and another to block it.
"""
function validate_body_emitter_consistency(body::SceneBody)
    emitter = body.emitter
    shape = body.shape
    (emitter === nothing || emitter isa NoEmission || shape isa TransparentShape) &&
        return nothing

    if emitter isa StellarPhotosphere
        equatorial_radius = emitter.star.R
        gravity = emitter.star.gravity_darkening
        polar_radius = gravity === nothing ? equatorial_radius :
            equatorial_radius * polar_radius_ratio(gravity)
        if shape isa Sphere
            _body_require_same_scale(shape.radius, equatorial_radius, body.id, "stellar radius")
            _body_scales_match(polar_radius, equatorial_radius) || throw(ArgumentError(
                "gravity-darkened body $(body.id) requires an OblateSpheroid silhouette",
            ))
        elseif shape isa OblateSpheroid
            _body_require_same_scale(
                shape.equatorial_radius,
                equatorial_radius,
                body.id,
                "stellar equatorial radius",
            )
            _body_require_same_scale(
                shape.polar_radius,
                polar_radius,
                body.id,
                "stellar polar radius",
            )
        elseif shape isa RocheEllipsoid
            throw(ArgumentError(
                "RocheEllipsoid body $(body.id) requires an emitter with matching triaxial support; " *
                "StellarPhotosphere is spherical or oblate",
            ))
        end
    elseif emitter isa PlanetEmitter
        shape isa Sphere || throw(ArgumentError(
            "PlanetEmitter body $(body.id) requires a Sphere silhouette or a custom matching emitter",
        ))
        _body_require_same_scale(shape.radius, emitter.radius, body.id, "planetary radius")
    elseif emitter isa UniformEmitter
        shape isa Sphere || throw(ArgumentError(
            "UniformEmitter body $(body.id) supports validated compact geometry only with Sphere",
        ))
        _body_scales_match(emitter.axis_ratio, one(emitter.axis_ratio)) || throw(ArgumentError(
            "spherical body $(body.id) requires a circular UniformEmitter",
        ))
        _body_require_same_scale(
            shape.radius,
            emitter.semi_major_axis,
            body.id,
            "uniform-emitter radius",
        )
    elseif emitter isa DiskSurfaceEmitter || emitter isa EnvelopeEmitter
        throw(ArgumentError(
            "projected extended emitter body $(body.id) must use TransparentShape; " *
            "represent a central compact object as a separate SceneBody",
        ))
    end
    nothing
end

"""Validate body mass against a built-in barycentric component motion."""
function validate_body_motion_mass(body::SceneBody)
    motion = _body_mass_constraint_motion(body.motion)
    motion isa BarycentricComponentMotion || return nothing
    expected_mass = motion.component === :primary ?
        motion.pair.primary_mass : motion.pair.secondary_mass
    _body_require_same_scale(body.mass, expected_mass, body.id, "barycentric component mass")
    nothing
end

_body_mass_constraint_motion(motion::CompanionLockedMotion) =
    _body_mass_constraint_motion(motion.body_motion)
_body_mass_constraint_motion(motion::PrecessingMotion) =
    _body_mass_constraint_motion(motion.base)
_body_mass_constraint_motion(motion::SkyPlaneMotion) =
    _body_mass_constraint_motion(motion.base)
_body_mass_constraint_motion(motion) = motion

function _body_require_same_scale(actual, expected, identifier, quantity)
    _body_scales_match(actual, expected) || throw(ArgumentError(
        "body $(identifier) $quantity is inconsistent: shape/mass value $actual, expected $expected",
    ))
    nothing
end

function _body_scales_match(left, right)
    scale = max(abs(left), abs(right), one(left + right))
    abs(left - right) <= 1e-8 * scale
end

"""Return a body's inertial pose at time `t`."""
body_pose(body::SceneBody, t) = motion_pose(body.motion, t)

"""Return a body's inertial velocity at time `t`."""
body_velocity(body::SceneBody, t) = motion_velocity(body.motion, t)

"""Return the sky-plane center `(x, y)` of a body at time `t`."""
function projected_center(body::SceneBody, t)
    position = body_pose(body, t).position
    (position.x, position.y)
end

"""
Return the normalized projected-silhouette quadratic at sky coordinate `(x,y)`.

Values at or below one lie inside an opaque silhouette. `Inf` denotes a
transparent shape. For a rotated ellipsoid this computes the exact orthogonal
projection along the scene z axis rather than a central planar slice.

The body-level method additionally keeps a gravity-darkened stellar emitter
and its validated `OblateSpheroid` silhouette on the same projected geometry.
`GravityDarkeningParams.inclination` and `.position_angle` are authoritative
for that pair; the body's motion supplies the centroid.
"""
projected_silhouette_quadratic(::TransparentShape, pose::Pose3D, x, y) = Inf

function projected_silhouette_quadratic(shape::Sphere, pose::Pose3D, x, y)
    delta_x = x - pose.position.x
    delta_y = y - pose.position.y
    (delta_x^2 + delta_y^2) / shape.radius^2
end

function projected_silhouette_quadratic(shape::OblateSpheroid, pose::Pose3D, x, y)
    _projected_ellipsoid_quadratic(
        (shape.equatorial_radius, shape.equatorial_radius, shape.polar_radius),
        pose,
        x,
        y,
    )
end

function projected_silhouette_quadratic(shape::RocheEllipsoid, pose::Pose3D, x, y)
    _projected_ellipsoid_quadratic(
        (
            shape.companion_axis_radius,
            shape.tangential_radius,
            shape.polar_radius,
        ),
        pose,
        x,
        y,
    )
end

function projected_silhouette_quadratic(body::SceneBody, pose::Pose3D, x, y)
    emitter = body.emitter
    if body.shape isa OblateSpheroid &&
       emitter isa StellarPhotosphere &&
       emitter.star.gravity_darkening !== nothing
        return stellar_projected_silhouette_quadratic(
            x - pose.position.x,
            y - pose.position.y,
            emitter.star,
        )
    end
    projected_silhouette_quadratic(body.shape, pose, x, y)
end

"""
Return whether sky coordinate `(x, y)` falls inside a body's projected shape.

`tolerance` is a non-negative dimensionless slack on the normalized silhouette
quadratic, useful only for numerical boundary decisions.
"""
function projected_contains(
    shape::AbstractBodyShape,
    pose::Pose3D,
    x,
    y;
    tolerance=0.0,
)
    tolerance >= 0 || throw(ArgumentError("projected-containment tolerance must be non-negative"))
    projected_silhouette_quadratic(shape, pose, x, y) <= one(tolerance) + tolerance
end

function projected_contains(body::SceneBody, x, y, t=0.0; tolerance=0.0)
    tolerance >= 0 || throw(ArgumentError("projected-containment tolerance must be non-negative"))
    quadratic = projected_silhouette_quadratic(body, body_pose(body, t), x, y)
    quadratic <= one(tolerance) + tolerance
end

function _projected_ellipsoid_quadratic(axes, pose::Pose3D, x, y)
    axis_x, axis_y, axis_z = axes
    orientation = pose.orientation
    axis_x_squared = axis_x^2
    axis_y_squared = axis_y^2
    axis_z_squared = axis_z^2

    # The projected ellipse covariance is the upper-left 2-by-2 block of
    # R * diag(a^2, b^2, c^2) * transpose(R).
    covariance_xx = orientation[1]^2 * axis_x_squared +
        orientation[2]^2 * axis_y_squared +
        orientation[3]^2 * axis_z_squared
    covariance_xy = orientation[1] * orientation[4] * axis_x_squared +
        orientation[2] * orientation[5] * axis_y_squared +
        orientation[3] * orientation[6] * axis_z_squared
    covariance_yy = orientation[4]^2 * axis_x_squared +
        orientation[5]^2 * axis_y_squared +
        orientation[6]^2 * axis_z_squared
    determinant = covariance_xx * covariance_yy - covariance_xy^2
    determinant > 0 || throw(DomainError(
        determinant,
        "projected ellipsoid covariance must be positive definite",
    ))

    delta_x = x - pose.position.x
    delta_y = y - pose.position.y
    (
        covariance_yy * delta_x^2 -
        2 * covariance_xy * delta_x * delta_y +
        covariance_xx * delta_y^2
    ) / determinant
end

"""
Return the body's line-of-sight coordinate at time `t`.

Positive z points toward the observer, so larger values are closer to the
observer and can occult components with smaller z values.
"""
line_of_sight_coordinate(body::SceneBody, t) = body_pose(body, t).position.z

"""Return whether `front` is physically in front of `behind` at time `t`."""
function is_foreground(
    front::SceneBody,
    behind::SceneBody,
    t;
    minimum_separation=0.0,
)
    minimum_separation >= 0 || throw(ArgumentError("minimum_separation must be non-negative"))
    line_of_sight_coordinate(front, t) >
        line_of_sight_coordinate(behind, t) + minimum_separation
end

"""
Return whether an opaque body blocks a specified ray toward a source body.

The ray is identified by its inertial sky coordinate `(x, y)`. A body never
blocks a source at the same line-of-sight coordinate.
"""
function body_occults(
    occulter::SceneBody,
    source::SceneBody,
    x,
    y,
    t;
    minimum_separation=0.0,
    tolerance=0.0,
)
    is_foreground(
        occulter,
        source,
        t;
        minimum_separation=minimum_separation,
    ) && projected_contains(occulter, x, y, t; tolerance=tolerance)
end

"""Order bodies by line-of-sight position at time `t`."""
function line_of_sight_order(bodies::Tuple, t; foreground_first=true)
    ordered = sort(
        collect(bodies);
        by=body -> line_of_sight_coordinate(body, t),
        rev=foreground_first,
    )
    Tuple(ordered)
end

function line_of_sight_order(bodies::AbstractVector, t; foreground_first=true)
    sort(
        collect(bodies);
        by=body -> line_of_sight_coordinate(body, t),
        rev=foreground_first,
    )
end

"""Return bodies lying in front of `source`, preserving foreground order."""
function foreground_bodies(bodies::Tuple, source::SceneBody, t; minimum_separation=0.0)
    ordered = line_of_sight_order(bodies, t)
    Tuple(
        body for body in ordered
        if body !== source && is_foreground(
            body,
            source,
            t;
            minimum_separation=minimum_separation,
        )
    )
end
