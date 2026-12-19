import AstroLib

"""A small, allocation-free Cartesian vector used by the scene dynamics."""
struct SceneVector3{T<:Real}
    x::T
    y::T
    z::T
end

function SceneVector3(x::Real, y::Real, z::Real)
    promoted = promote(x, y, z)
    SceneVector3{typeof(promoted[1])}(promoted...)
end

SceneVector3(x::Real=0.0) = SceneVector3(x, zero(x), zero(x))

Base.zero(::Type{SceneVector3{T}}) where {T<:Real} = SceneVector3(zero(T), zero(T), zero(T))
Base.zero(vector::SceneVector3) = zero(typeof(vector))
Base.:+(left::SceneVector3, right::SceneVector3) = SceneVector3(left.x + right.x, left.y + right.y, left.z + right.z)
Base.:-(left::SceneVector3, right::SceneVector3) = SceneVector3(left.x - right.x, left.y - right.y, left.z - right.z)
Base.:-(vector::SceneVector3) = SceneVector3(-vector.x, -vector.y, -vector.z)
Base.:*(scale::Real, vector::SceneVector3) = SceneVector3(scale * vector.x, scale * vector.y, scale * vector.z)
Base.:*(vector::SceneVector3, scale::Real) = scale * vector
Base.:/(vector::SceneVector3, scale::Real) = SceneVector3(vector.x / scale, vector.y / scale, vector.z / scale)

scene_dot(left::SceneVector3, right::SceneVector3) = left.x * right.x + left.y * right.y + left.z * right.z
scene_norm(vector::SceneVector3) = sqrt(scene_dot(vector, vector))

scene_cross(left::SceneVector3, right::SceneVector3) = SceneVector3(
    left.y * right.z - left.z * right.y,
    left.z * right.x - left.x * right.z,
    left.x * right.y - left.y * right.x,
)

SceneVector3(values::Tuple{Vararg{Real,3}}) = SceneVector3(values...)
Base.Tuple(vector::SceneVector3) = (vector.x, vector.y, vector.z)

"""
Position and velocity in the scene's inertial frame.

The positive z axis points toward the observer. A material component can
attenuate a source only when its z coordinate is at least the source's z
coordinate.
"""
struct State3D{P<:SceneVector3,V<:SceneVector3}
    position::P
    velocity::V
end

State3D(position::SceneVector3) = State3D(position, zero(position))
State3D() = State3D(SceneVector3())

function compose_states(parent::State3D, relative::State3D)
    State3D(parent.position + relative.position, parent.velocity + relative.velocity)
end

abstract type AbstractMotion end

"""A fixed displacement from a component's parent frame."""
Base.@kwdef struct StaticMotion{T1<:Real,T2<:Real,T3<:Real} <: AbstractMotion
    x::T1 = 0.0
    y::T2 = 0.0
    z::T3 = 0.0
end

"""
A circular three-dimensional orbit relative to a parent frame.

`phase` is the orbital-plane longitude at `epoch`. Angles are radians. The
positive z axis points toward the observer.
"""
Base.@kwdef struct CircularOrbit{T1<:Real,T2<:Real,T3<:Real,T4<:Real,T5<:Real,T6<:Real} <: AbstractMotion
    period::T1
    radius::T2
    inclination::T3 = pi / 2
    ascending_node::T4 = 0.0
    phase::T5 = 0.0
    epoch::T6 = 0.0
end

function orbital_period(orbit::CircularOrbit)
    orbit.period > 0 || throw(ArgumentError("circular-orbit period must be positive"))
    orbit.period
end

motion_state(motion::StaticMotion, t) = State3D(SceneVector3(motion.x, motion.y, motion.z))

function motion_state(orbit::CircularOrbit, t)
    orbit.period > 0 || throw(ArgumentError("circular-orbit period must be positive"))
    orbit.radius >= 0 || throw(ArgumentError("circular-orbit radius must be non-negative"))

    angular_frequency = 2pi / orbit.period
    longitude = orbit.phase + angular_frequency * (t - orbit.epoch)
    orbital_position = SceneVector3(orbit.radius * cos(longitude), orbit.radius * sin(longitude), zero(longitude))
    orbital_velocity = SceneVector3(
        -orbit.radius * angular_frequency * sin(longitude),
        orbit.radius * angular_frequency * cos(longitude),
        zero(longitude),
    )
    State3D(
        _orient_orbital_vector(orbital_position, orbit.inclination, orbit.ascending_node),
        _orient_orbital_vector(orbital_velocity, orbit.inclination, orbit.ascending_node),
    )
end

function _orient_orbital_vector(vector, inclination, ascending_node, omega=0.0)
    cosine_omega = cos(omega)
    sine_omega = sin(omega)
    argument_x = cosine_omega * vector.x - sine_omega * vector.y
    argument_y = sine_omega * vector.x + cosine_omega * vector.y
    inclined_y = cos(inclination) * argument_y
    inclined_z = sin(inclination) * argument_y
    cosine_node = cos(ascending_node)
    sine_node = sin(ascending_node)
    SceneVector3(
        cosine_node * argument_x - sine_node * inclined_y,
        sine_node * argument_x + cosine_node * inclined_y,
        inclined_z,
    )
end

# ---------------------------------------------------------------------------
# Physical scene poses and hierarchical dynamics
# ---------------------------------------------------------------------------

"""
A rigid three-dimensional pose in the scene inertial frame.

`position` is the origin of the local frame. `orientation` is a row-major
3-by-3 matrix that maps local vectors into the parent frame. The positive z
axis points toward the observer. The compact tuple representation avoids a
linear-algebra dependency and remains compatible with dual numbers.
"""
struct Pose3D{T<:Real}
    position::SceneVector3{T}
    orientation::NTuple{9,T}

    function Pose3D{T}(
        position::SceneVector3{T},
        orientation::NTuple{9,<:Real},
    ) where {T<:Real}
        # Validate at the precision used to construct the rotation. A higher
        # precision position cannot recover digits lost in a Float32 rotation.
        _validate_pose_components(position, orientation)
        new{T}(position, _widen_rotation(T, orientation))
    end
end

function Pose3D(
    position::SceneVector3,
    orientation::Tuple,
)
    length(orientation) == 9 || throw(ArgumentError("orientation must contain nine values"))
    all(value -> value isa Real, orientation) || throw(ArgumentError(
        "orientation entries must be real",
    ))
    rotation = promote(orientation...)
    T = promote_type(typeof(position.x), typeof(first(rotation)))
    Pose3D{T}(SceneVector3{T}(position.x, position.y, position.z), rotation)
end

Pose3D(
    position::Tuple{Vararg{Real,3}},
    orientation::Tuple{Vararg{Real,9}},
) =
    Pose3D(SceneVector3(position), orientation)

function Pose3D(position::SceneVector3)
    zero_value = zero(position.x + position.y + position.z)
    one_value = one(zero_value)
    Pose3D(
        position,
        (
            one_value, zero_value, zero_value,
            zero_value, one_value, zero_value,
            zero_value, zero_value, one_value,
        ),
    )
end

Pose3D(position::Tuple{Vararg{Real,3}}) = Pose3D(SceneVector3(position))
Pose3D() = Pose3D(SceneVector3())

"""Return the identity pose using numeric type `T`."""
function identity_pose(::Type{T}=Float64) where {T<:Real}
    zero_value = zero(T)
    one_value = one(T)
    Pose3D{T}(
        SceneVector3{T}(zero_value, zero_value, zero_value),
        (
            one_value, zero_value, zero_value,
            zero_value, one_value, zero_value,
            zero_value, zero_value, one_value,
        ),
    )
end

"""Transform a local direction into the parent frame without translation."""
function transform_direction(pose::Pose3D, vector::SceneVector3)
    _scene_matvec(pose.orientation, vector)
end

transform_direction(pose::Pose3D, vector::Tuple{Vararg{Real,3}}) =
    Tuple(transform_direction(pose, SceneVector3(vector)))

"""Transform a local point into the parent frame."""
transform_point(pose::Pose3D, point::SceneVector3) =
    pose.position + transform_direction(pose, point)

transform_point(pose::Pose3D, point::Tuple{Vararg{Real,3}}) =
    Tuple(transform_point(pose, SceneVector3(point)))

"""Transform a parent-frame direction into the local frame."""
function inverse_transform_direction(pose::Pose3D, vector::SceneVector3)
    _scene_matvec(_scene_transpose(pose.orientation), vector)
end

inverse_transform_direction(pose::Pose3D, vector::Tuple{Vararg{Real,3}}) =
    Tuple(inverse_transform_direction(pose, SceneVector3(vector)))

"""Transform a parent-frame point into the local frame."""
inverse_transform_point(pose::Pose3D, point::SceneVector3) =
    inverse_transform_direction(pose, point - pose.position)

inverse_transform_point(pose::Pose3D, point::Tuple{Vararg{Real,3}}) =
    Tuple(inverse_transform_point(pose, SceneVector3(point)))

"""Compose `parent` with a pose expressed in the parent's local frame."""
function compose_pose(parent::Pose3D, child_pose::Pose3D)
    Pose3D(
        transform_point(parent, child_pose.position),
        _scene_matmul(parent.orientation, child_pose.orientation),
    )
end

"""Return the inverse rigid transform."""
function inverse_pose(pose::Pose3D)
    inverse_orientation = _scene_transpose(pose.orientation)
    inverse_position = -_scene_matvec(inverse_orientation, pose.position)
    Pose3D(inverse_position, inverse_orientation)
end

"""
Return a row-major rotation matrix for a right-handed axis-angle rotation.

The axis is normalized internally and must be nonzero.
"""
function axis_angle_orientation(axis::SceneVector3, angle)
    ax, ay, az, angle = promote(axis.x, axis.y, axis.z, float(angle))
    axis = SceneVector3(ax, ay, az)
    axis_norm = scene_norm(axis)
    axis_norm > 0 || throw(ArgumentError("rotation axis must be nonzero"))
    unit_axis = axis / axis_norm
    x, y, z = unit_axis.x, unit_axis.y, unit_axis.z
    sine, cosine = sincos(angle)
    complement = one(cosine) - cosine
    (
        cosine + x * x * complement,
        x * y * complement - z * sine,
        x * z * complement + y * sine,
        y * x * complement + z * sine,
        cosine + y * y * complement,
        y * z * complement - x * sine,
        z * x * complement - y * sine,
        z * y * complement + x * sine,
        cosine + z * z * complement,
    )
end

axis_angle_orientation(axis::Tuple{Vararg{Real,3}}, angle) =
    axis_angle_orientation(SceneVector3(axis), angle)

_rotation_tolerance(T) = max(1e-8, 8eps(float(_scene_primal_value(one(T)))))

# Re-orthogonalize a valid lower-precision basis when widening it. Otherwise
# its original roundoff can fail validation on the next pose composition.
function _widen_rotation(::Type{T}, r::NTuple{9,R}) where {T,R}
    _rotation_tolerance(R) <= _rotation_tolerance(T) && return r
    x = SceneVector3{T}(r[1], r[4], r[7])
    y = SceneVector3{T}(r[2], r[5], r[8])
    x = x / scene_norm(x)
    z = scene_cross(x, y)
    z = z / scene_norm(z)
    y = scene_cross(z, x)
    (x.x, y.x, z.x, x.y, y.y, z.y, x.z, y.z, z.z)
end

function _validate_pose_components(position, orientation)
    all(isfinite, Tuple(position)) || throw(ArgumentError("pose position must be finite"))
    all(isfinite, orientation) || throw(ArgumentError("pose orientation must be finite"))

    column_x = SceneVector3(orientation[1], orientation[4], orientation[7])
    column_y = SceneVector3(orientation[2], orientation[5], orientation[8])
    column_z = SceneVector3(orientation[3], orientation[6], orientation[9])
    tolerance = _rotation_tolerance(eltype(orientation))
    unit_value = one(scene_dot(column_x, column_x))
    for (name, column) in (("x", column_x), ("y", column_y), ("z", column_z))
        abs(scene_dot(column, column) - unit_value) <= tolerance || throw(ArgumentError(
            "pose orientation $name axis must have unit length",
        ))
    end
    abs(scene_dot(column_x, column_y)) <= tolerance &&
        abs(scene_dot(column_x, column_z)) <= tolerance &&
        abs(scene_dot(column_y, column_z)) <= tolerance || throw(ArgumentError(
            "pose orientation axes must be mutually orthogonal",
        ))
    determinant = scene_dot(column_x, scene_cross(column_y, column_z))
    determinant > zero(determinant) || throw(ArgumentError(
        "pose orientation must be right-handed",
    ))
    abs(determinant - one(determinant)) <= tolerance || throw(ArgumentError(
        "pose orientation determinant must equal one",
    ))
    nothing
end

function _scene_matvec(matrix::NTuple{9,<:Real}, vector::SceneVector3)
    SceneVector3(
        matrix[1] * vector.x + matrix[2] * vector.y + matrix[3] * vector.z,
        matrix[4] * vector.x + matrix[5] * vector.y + matrix[6] * vector.z,
        matrix[7] * vector.x + matrix[8] * vector.y + matrix[9] * vector.z,
    )
end

function _scene_matmul(a::NTuple{9,A}, b::NTuple{9,B}) where {A<:Real,B<:Real}
    T = promote_type(A, B)
    left, right = _widen_rotation(T, a), _widen_rotation(T, b)
    ntuple(Val(9)) do linear_index
        row = (linear_index - 1) ÷ 3 + 1
        column = (linear_index - 1) % 3 + 1
        left[3 * (row - 1) + 1] * right[column] +
            left[3 * (row - 1) + 2] * right[3 + column] +
            left[3 * (row - 1) + 3] * right[6 + column]
    end
end

_scene_transpose(matrix::NTuple{9,<:Real}) = (
    matrix[1], matrix[4], matrix[7],
    matrix[2], matrix[5], matrix[8],
    matrix[3], matrix[6], matrix[9],
)

_scene_identity_orientation(value) = (
    one(value), zero(value), zero(value),
    zero(value), one(value), zero(value),
    zero(value), zero(value), one(value),
)

function _scene_rotation_x(angle)
    s, c = sincos(angle)
    z, u = zero(c), one(c)
    (u, z, z, z, c, -s, z, s, c)
end

function _scene_rotation_z(angle)
    s, c = sincos(angle)
    z, u = zero(c), one(c)
    (c, -s, z, s, c, z, z, z, u)
end

function _scene_orbital_orientation(inclination, ascending_node, argument_of_periapsis)
    inc, node, arg = promote(float(inclination), float(ascending_node), float(argument_of_periapsis))
    _scene_matmul(_scene_matmul(_scene_rotation_z(node), _scene_rotation_x(inc)), _scene_rotation_z(arg))
end

"""Return the rigid pose for a motion at time `t`."""
motion_pose(motion::AbstractMotion, t) = Pose3D(motion_state(motion, t).position)

motion_velocity(motion::AbstractMotion, t) = motion_state(motion, t).velocity

function motion_angular_velocity(motion::AbstractMotion, t)
    position = motion_pose(motion, t).position
    SceneVector3(zero(position.x), zero(position.y), zero(position.z))
end

function motion_pose(orbit::CircularOrbit, t)
    state = motion_state(orbit, t)
    orientation = _scene_orbital_orientation(
        orbit.inclination,
        orbit.ascending_node,
        zero(orbit.phase),
    )
    Pose3D(state.position, orientation)
end

"""
Constant-velocity translation with a fixed three-dimensional orientation.
"""
struct LinearMotion{TT<:Real,P<:Pose3D,V<:SceneVector3} <: AbstractMotion
    reference_time::TT
    reference_pose::P
    velocity::V
end

function LinearMotion(;
    reference_time=0.0,
    position=(0.0, 0.0, 0.0),
    velocity=(0.0, 0.0, 0.0),
    orientation=nothing,
)
    reference_pose = orientation === nothing ? Pose3D(position) : Pose3D(position, orientation)
    velocity_vector = SceneVector3(velocity)
    isfinite(reference_time) || throw(ArgumentError("reference_time must be finite"))
    all(isfinite, Tuple(velocity_vector)) || throw(ArgumentError("velocity must be finite"))
    LinearMotion(reference_time, reference_pose, velocity_vector)
end

function motion_pose(motion::LinearMotion, t)
    elapsed = t - motion.reference_time
    Pose3D(
        motion.reference_pose.position + elapsed * motion.velocity,
        motion.reference_pose.orientation,
    )
end

motion_velocity(motion::LinearMotion, t) = motion.velocity
motion_state(motion::LinearMotion, t) =
    State3D(motion_pose(motion, t).position, motion_velocity(motion, t))

"""
Return the Keplerian period for a semimajor axis and total system mass.

All quantities use caller-consistent units. `gravitational_constant` must use
the corresponding length cubed per mass per time squared units.
"""
function kepler_period(semi_major_axis, total_mass; gravitational_constant=1.0)
    semi_major_axis > 0 || throw(ArgumentError("semi_major_axis must be positive"))
    total_mass > 0 || throw(ArgumentError("total_mass must be positive"))
    gravitational_constant > 0 || throw(ArgumentError("gravitational_constant must be positive"))
    a, mass, G = promote(float(semi_major_axis), float(total_mass), float(gravitational_constant))
    2 * oftype(a, pi) * sqrt(a^3 / (G * mass))
end

"""Return the semimajor axis implied by period and total mass."""
function kepler_semimajor_axis(period, total_mass; gravitational_constant=1.0)
    period > 0 || throw(ArgumentError("period must be positive"))
    total_mass > 0 || throw(ArgumentError("total_mass must be positive"))
    gravitational_constant > 0 || throw(ArgumentError("gravitational_constant must be positive"))
    p, mass, G = promote(float(period), float(total_mass), float(gravitational_constant))
    cbrt(G * mass * (p / (2 * oftype(p, pi)))^2)
end

"""Return the total mass implied by a Keplerian period and semimajor axis."""
function kepler_total_mass(period, semi_major_axis; gravitational_constant=1.0)
    period > 0 || throw(ArgumentError("period must be positive"))
    semi_major_axis > 0 || throw(ArgumentError("semi_major_axis must be positive"))
    gravitational_constant > 0 || throw(ArgumentError("gravitational_constant must be positive"))
    p, a, G = promote(float(period), float(semi_major_axis), float(gravitational_constant))
    4 * oftype(p, pi)^2 * a^3 / (G * p^2)
end

"""
A physical three-dimensional elliptic orbit about a focus.

The period is derived from `semi_major_axis`, `total_mass`, and
`gravitational_constant`; it is deliberately not an independent field.
Angles are radians and the orbit is bound, so `eccentricity` lies in `[0, 1)`.
The returned position is the orbiting component relative to the focus.
"""
struct KeplerOrbit{TA<:Real,TE<:Real,TI<:Real,TW<:Real,TN<:Real,TT<:Real,TM<:Real,TG<:Real} <: AbstractMotion
    semi_major_axis::TA
    eccentricity::TE
    inclination::TI
    argument_of_periapsis::TW
    longitude_of_ascending_node::TN
    time_of_periapsis::TT
    total_mass::TM
    gravitational_constant::TG

    function KeplerOrbit(
        semi_major_axis::TA,
        eccentricity::TE,
        inclination::TI,
        argument_of_periapsis::TW,
        longitude_of_ascending_node::TN,
        time_of_periapsis::TT,
        total_mass::TM,
        gravitational_constant::TG,
    ) where {TA<:Real,TE<:Real,TI<:Real,TW<:Real,TN<:Real,TT<:Real,TM<:Real,TG<:Real}
        semi_major_axis > 0 || throw(ArgumentError("semi_major_axis must be positive"))
        0 <= eccentricity < 1 || throw(ArgumentError("eccentricity must lie in [0, 1)"))
        0 <= inclination <= pi || throw(ArgumentError("inclination must lie in [0, pi]"))
        isfinite(argument_of_periapsis) || throw(ArgumentError("argument_of_periapsis must be finite"))
        isfinite(longitude_of_ascending_node) || throw(ArgumentError("longitude_of_ascending_node must be finite"))
        isfinite(time_of_periapsis) || throw(ArgumentError("time_of_periapsis must be finite"))
        total_mass > 0 || throw(ArgumentError("total_mass must be positive"))
        gravitational_constant > 0 || throw(ArgumentError("gravitational_constant must be positive"))
        new{TA,TE,TI,TW,TN,TT,TM,TG}(
            semi_major_axis,
            eccentricity,
            inclination,
            argument_of_periapsis,
            longitude_of_ascending_node,
            time_of_periapsis,
            total_mass,
            gravitational_constant,
        )
    end
end

function KeplerOrbit(;
    semi_major_axis,
    total_mass,
    eccentricity=0.0,
    inclination=pi / 2,
    argument_of_periapsis=0.0,
    longitude_of_ascending_node=0.0,
    time_of_periapsis=0.0,
    gravitational_constant=1.0,
)
    KeplerOrbit(
        semi_major_axis,
        eccentricity,
        inclination,
        argument_of_periapsis,
        longitude_of_ascending_node,
        time_of_periapsis,
        total_mass,
        gravitational_constant,
    )
end

orbital_period(orbit::KeplerOrbit) = kepler_period(
    orbit.semi_major_axis,
    orbit.total_mass;
    gravitational_constant=orbit.gravitational_constant,
)

function _physical_kepler_state(orbit::KeplerOrbit, t)
    period = orbital_period(orbit)
    mean_motion = 2pi / period
    mean_anomaly = mean_motion * (t - orbit.time_of_periapsis)
    eccentric_anomaly = AstroLib.kepler_solver(mean_anomaly, orbit.eccentricity)
    cosine_eccentric = cos(eccentric_anomaly)
    sine_eccentric = sin(eccentric_anomaly)
    eccentric_factor = sqrt(1 - orbit.eccentricity^2)
    denominator = 1 - orbit.eccentricity * cosine_eccentric

    orbital_position = SceneVector3(
        orbit.semi_major_axis * (cosine_eccentric - orbit.eccentricity),
        orbit.semi_major_axis * eccentric_factor * sine_eccentric,
        zero(eccentric_anomaly),
    )
    eccentric_anomaly_rate = mean_motion / denominator
    orbital_velocity = SceneVector3(
        -orbit.semi_major_axis * sine_eccentric * eccentric_anomaly_rate,
        orbit.semi_major_axis * eccentric_factor * cosine_eccentric * eccentric_anomaly_rate,
        zero(eccentric_anomaly),
    )
    orientation = _scene_orbital_orientation(
        orbit.inclination,
        orbit.longitude_of_ascending_node,
        orbit.argument_of_periapsis,
    )
    (
        Pose3D(_scene_matvec(orientation, orbital_position), orientation),
        _scene_matvec(orientation, orbital_velocity),
    )
end

motion_pose(orbit::KeplerOrbit, t) = first(_physical_kepler_state(orbit, t))
motion_velocity(orbit::KeplerOrbit, t) = last(_physical_kepler_state(orbit, t))
motion_state(orbit::KeplerOrbit, t) = State3D(motion_pose(orbit, t).position, motion_velocity(orbit, t))

"""
A physically coupled two-body orbit about a moving barycenter.

`relative_orbit` is the secondary-minus-primary separation orbit and must use
the sum of the two component masses. `barycenter_motion` may itself be attached
to a wider hierarchy.
"""
struct BarycentricKeplerPair{T1<:Real,T2<:Real,O<:KeplerOrbit,M<:AbstractMotion}
    primary_mass::T1
    secondary_mass::T2
    relative_orbit::O
    barycenter_motion::M

    function BarycentricKeplerPair(
        primary_mass::T1,
        secondary_mass::T2,
        relative_orbit::O,
        barycenter_motion::M,
    ) where {T1<:Real,T2<:Real,O<:KeplerOrbit,M<:AbstractMotion}
        primary_mass > 0 || throw(ArgumentError("primary_mass must be positive"))
        secondary_mass > 0 || throw(ArgumentError("secondary_mass must be positive"))
        expected_mass = primary_mass + secondary_mass
        scale = max(abs(expected_mass), abs(relative_orbit.total_mass), one(expected_mass))
        abs(relative_orbit.total_mass - expected_mass) <= 1e-10 * scale || throw(ArgumentError(
            "relative_orbit.total_mass must equal primary_mass + secondary_mass",
        ))
        new{T1,T2,O,M}(primary_mass, secondary_mass, relative_orbit, barycenter_motion)
    end
end

orbital_period(pair::BarycentricKeplerPair) = orbital_period(pair.relative_orbit)

function BarycentricKeplerPair(;
    primary_mass,
    secondary_mass,
    semi_major_axis,
    eccentricity=0.0,
    inclination=pi / 2,
    argument_of_periapsis=0.0,
    longitude_of_ascending_node=0.0,
    time_of_periapsis=0.0,
    gravitational_constant=1.0,
    barycenter_motion=StaticMotion(),
)
    relative_orbit = KeplerOrbit(
        semi_major_axis=semi_major_axis,
        total_mass=primary_mass + secondary_mass,
        eccentricity=eccentricity,
        inclination=inclination,
        argument_of_periapsis=argument_of_periapsis,
        longitude_of_ascending_node=longitude_of_ascending_node,
        time_of_periapsis=time_of_periapsis,
        gravitational_constant=gravitational_constant,
    )
    BarycentricKeplerPair(
        primary_mass,
        secondary_mass,
        relative_orbit,
        barycenter_motion,
    )
end

"""
Return barycentric poses and velocities for both components at time `t`.

The result is a named tuple with `primary_pose`, `secondary_pose`,
`primary_velocity`, `secondary_velocity`, `relative_position`, and
`relative_velocity` fields.
"""
function barycentric_state(pair::BarycentricKeplerPair, t)
    barycenter_pose = motion_pose(pair.barycenter_motion, t)
    barycenter_velocity = motion_velocity(pair.barycenter_motion, t)
    barycenter_angular_velocity = motion_angular_velocity(pair.barycenter_motion, t)
    relative_pose = motion_pose(pair.relative_orbit, t)
    relative_velocity = motion_velocity(pair.relative_orbit, t)
    total_mass = pair.primary_mass + pair.secondary_mass
    primary_fraction = pair.secondary_mass / total_mass
    secondary_fraction = pair.primary_mass / total_mass
    primary_local_position = -primary_fraction * relative_pose.position
    secondary_local_position = secondary_fraction * relative_pose.position
    primary_local_velocity = -primary_fraction * relative_velocity
    secondary_local_velocity = secondary_fraction * relative_velocity

    component_orientation = _scene_matmul(
        barycenter_pose.orientation,
        relative_pose.orientation,
    )
    primary_pose = Pose3D(
        transform_point(barycenter_pose, primary_local_position),
        component_orientation,
    )
    secondary_pose = Pose3D(
        transform_point(barycenter_pose, secondary_local_position),
        component_orientation,
    )
    primary_offset = transform_direction(barycenter_pose, primary_local_position)
    secondary_offset = transform_direction(barycenter_pose, secondary_local_position)
    primary_velocity = barycenter_velocity +
        scene_cross(barycenter_angular_velocity, primary_offset) +
        transform_direction(barycenter_pose, primary_local_velocity)
    secondary_velocity = barycenter_velocity +
        scene_cross(barycenter_angular_velocity, secondary_offset) +
        transform_direction(barycenter_pose, secondary_local_velocity)

    (
        primary_pose=primary_pose,
        secondary_pose=secondary_pose,
        primary_velocity=primary_velocity,
        secondary_velocity=secondary_velocity,
        relative_position=secondary_pose.position - primary_pose.position,
        relative_velocity=secondary_velocity - primary_velocity,
        barycenter_pose=barycenter_pose,
    )
end

"""Motion of one component of a `BarycentricKeplerPair`."""
struct BarycentricComponentMotion{P<:BarycentricKeplerPair} <: AbstractMotion
    pair::P
    component::Symbol

    function BarycentricComponentMotion(pair::P, component) where {P<:BarycentricKeplerPair}
        component = Symbol(component)
        component in (:primary, :secondary) || throw(ArgumentError(
            "component must be :primary or :secondary",
        ))
        new{P}(pair, component)
    end
end

component_motion(pair::BarycentricKeplerPair, component) =
    BarycentricComponentMotion(pair, component)

function motion_pose(motion::BarycentricComponentMotion, t)
    state = barycentric_state(motion.pair, t)
    motion.component === :primary ? state.primary_pose : state.secondary_pose
end

function motion_velocity(motion::BarycentricComponentMotion, t)
    state = barycentric_state(motion.pair, t)
    motion.component === :primary ? state.primary_velocity : state.secondary_velocity
end

function motion_angular_velocity(motion::BarycentricComponentMotion, t)
    motion_angular_velocity(motion.pair.barycenter_motion, t)
end

motion_state(motion::BarycentricComponentMotion, t) =
    State3D(motion_pose(motion, t).position, motion_velocity(motion, t))

"""
Synchronous attitude for a Roche-distorted body orbiting a companion.

The returned origin and velocity follow `body_motion`. Its local x axis points
from the body toward `companion_motion`, its local z axis follows the
instantaneous orbital angular momentum, and y completes a right-handed frame.
The two motions must therefore have nonzero separation and nonzero transverse
relative velocity at every evaluated time.
Computing the angular velocity also differentiates the relative velocity
with respect to time. Custom motions must support ForwardDiff for that operation.
"""
struct CompanionLockedMotion{B<:AbstractMotion,C<:AbstractMotion} <: AbstractMotion
    body_motion::B
    companion_motion::C
end

function motion_pose(motion::CompanionLockedMotion, t)
    locked = _companion_locked_state(motion, t)
    Pose3D(locked.body_position, locked.orientation)
end

motion_velocity(motion::CompanionLockedMotion, t) =
    motion_velocity(motion.body_motion, t)

motion_state(motion::CompanionLockedMotion, t) =
    State3D(motion_pose(motion, t).position, motion_velocity(motion, t))

function motion_angular_velocity(motion::CompanionLockedMotion, t)
    locked = _companion_locked_state(motion, t)
    # h/r² turns the x axis toward the companion. Since the z axis follows
    # h = r × v, a changing plane adds spin r (h ⋅ a) / |h|². Differentiate
    # only the relative velocity projected onto the current, fixed h.
    h = locked.angular_momentum
    normal_acceleration = ForwardDiff.derivative(float(t)) do time
        v = motion_velocity(motion.companion_motion, time) - motion_velocity(motion.body_motion, time)
        scene_dot(h, v)
    end
    h / locked.separation_squared + (normal_acceleration / scene_dot(h, h)) * locked.relative_position
end

function _companion_locked_state(motion::CompanionLockedMotion, t)
    body_pose_value = motion_pose(motion.body_motion, t)
    companion_pose_value = motion_pose(motion.companion_motion, t)
    relative_position = companion_pose_value.position - body_pose_value.position
    relative_velocity = motion_velocity(motion.companion_motion, t) -
        motion_velocity(motion.body_motion, t)
    separation_squared = scene_dot(relative_position, relative_position)
    separation_squared > zero(separation_squared) || throw(ArgumentError(
        "companion-locked motions require nonzero body-companion separation",
    ))
    angular_momentum = scene_cross(relative_position, relative_velocity)
    angular_momentum_norm = scene_norm(angular_momentum)
    angular_momentum_norm > zero(angular_momentum_norm) || throw(ArgumentError(
        "companion-locked motions require nonzero orbital angular momentum",
    ))

    axis_x = relative_position / sqrt(separation_squared)
    axis_z = angular_momentum / angular_momentum_norm
    axis_y = scene_cross(axis_z, axis_x)
    axis_y_norm = scene_norm(axis_y)
    axis_y_norm > zero(axis_y_norm) || throw(ArgumentError(
        "companion-locked frame axes are degenerate",
    ))
    axis_y = axis_y / axis_y_norm
    axis_z = scene_cross(axis_x, axis_y)
    orientation = (
        axis_x.x, axis_y.x, axis_z.x,
        axis_x.y, axis_y.y, axis_z.y,
        axis_x.z, axis_y.z, axis_z.z,
    )
    (
        body_position=body_pose_value.position,
        relative_position=relative_position,
        orientation=orientation,
        angular_momentum=angular_momentum,
        separation_squared=separation_squared,
    )
end

"""
Project a three-dimensional parent motion onto a sky-plane attachment frame.

The wrapped origin and translational velocity are retained, while its attitude
is reduced to rotation about the observer-directed z axis. This is the correct
parent frame for DustyCult's already-projected two-dimensional density fields:
the host position angle is inherited without applying the host inclination a
second time. Use `AttachedMotion` directly for a genuinely intrinsic 3-D
component whose plane should follow the full parent attitude.
"""
struct SkyPlaneMotion{M<:AbstractMotion} <: AbstractMotion
    base::M
end

function motion_pose(motion::SkyPlaneMotion, t)
    base_pose = motion_pose(motion.base, t)
    projected_norm_squared = base_pose.orientation[1]^2 + base_pose.orientation[4]^2
    projected_norm_squared > zero(projected_norm_squared) || throw(ArgumentError(
        "sky-plane motion requires a local x axis with a nonzero sky projection",
    ))
    position_angle = atan(base_pose.orientation[4], base_pose.orientation[1])
    Pose3D(base_pose.position, _scene_rotation_z(position_angle))
end

motion_velocity(motion::SkyPlaneMotion, t) = motion_velocity(motion.base, t)

function motion_angular_velocity(motion::SkyPlaneMotion, t)
    pose = motion_pose(motion.base, t)
    axis_x = SceneVector3(
        pose.orientation[1],
        pose.orientation[4],
        pose.orientation[7],
    )
    projected_norm_squared = axis_x.x^2 + axis_x.y^2
    projected_norm_squared > zero(projected_norm_squared) || throw(ArgumentError(
        "sky-plane motion requires a local x axis with a nonzero sky projection",
    ))
    axis_velocity = scene_cross(motion_angular_velocity(motion.base, t), axis_x)
    position_angle_rate = (
        axis_x.x * axis_velocity.y - axis_x.y * axis_velocity.x
    ) / projected_norm_squared
    SceneVector3(
        zero(position_angle_rate),
        zero(position_angle_rate),
        position_angle_rate,
    )
end

motion_state(motion::SkyPlaneMotion, t) =
    State3D(motion_pose(motion, t).position, motion_velocity(motion, t))

"""
A local motion rigidly attached to a parent motion.

The child's local translation and orientation are composed with the parent
pose. Velocities include the parent's rotational `omega cross r` contribution.
"""
struct AttachedMotion{P<:AbstractMotion,L<:AbstractMotion} <: AbstractMotion
    parent::P
    relative::L
end

AttachedMotion(parent::AbstractMotion) = AttachedMotion(parent, StaticMotion())

motion_pose(motion::AttachedMotion, t) =
    compose_pose(motion_pose(motion.parent, t), motion_pose(motion.relative, t))

function motion_velocity(motion::AttachedMotion, t)
    parent_pose = motion_pose(motion.parent, t)
    local_pose = motion_pose(motion.relative, t)
    parent_velocity = motion_velocity(motion.parent, t)
    parent_angular_velocity = motion_angular_velocity(motion.parent, t)
    world_offset = transform_direction(parent_pose, local_pose.position)
    parent_velocity + scene_cross(parent_angular_velocity, world_offset) +
        transform_direction(parent_pose, motion_velocity(motion.relative, t))
end

function motion_angular_velocity(motion::AttachedMotion, t)
    parent_pose = motion_pose(motion.parent, t)
    motion_angular_velocity(motion.parent, t) +
        transform_direction(parent_pose, motion_angular_velocity(motion.relative, t))
end

motion_state(motion::AttachedMotion, t) =
    State3D(motion_pose(motion, t).position, motion_velocity(motion, t))

"""
Orientation precession applied in the local frame of another motion.

The wrapped motion's position is unchanged. `axis` is expressed in its local
frame, `angular_rate` is radians per unit time, and `phase` is the rotation at
`reference_time`.
"""
struct PrecessingMotion{M<:AbstractMotion,A<:SceneVector3,T1<:Real,T2<:Real,T3<:Real} <: AbstractMotion
    base::M
    axis::A
    angular_rate::T1
    phase::T2
    reference_time::T3
end

function PrecessingMotion(
    base::AbstractMotion;
    axis=(0.0, 0.0, 1.0),
    angular_rate=0.0,
    phase=0.0,
    reference_time=0.0,
)
    axis_vector = SceneVector3(axis)
    axis_norm = scene_norm(axis_vector)
    axis_norm > 0 || throw(ArgumentError("precession axis must be nonzero"))
    all(isfinite, Tuple(axis_vector)) || throw(ArgumentError("precession axis must be finite"))
    isfinite(angular_rate) || throw(ArgumentError("angular_rate must be finite"))
    isfinite(phase) || throw(ArgumentError("phase must be finite"))
    isfinite(reference_time) || throw(ArgumentError("reference_time must be finite"))
    PrecessingMotion(
        base,
        axis_vector / axis_norm,
        angular_rate,
        phase,
        reference_time,
    )
end

function motion_pose(motion::PrecessingMotion, t)
    base_pose = motion_pose(motion.base, t)
    angle = motion.phase + motion.angular_rate * (t - motion.reference_time)
    local_rotation = axis_angle_orientation(motion.axis, angle)
    Pose3D(base_pose.position, _scene_matmul(base_pose.orientation, local_rotation))
end

motion_velocity(motion::PrecessingMotion, t) = motion_velocity(motion.base, t)

function motion_angular_velocity(motion::PrecessingMotion, t)
    base_pose = motion_pose(motion.base, t)
    motion_angular_velocity(motion.base, t) +
        motion.angular_rate * transform_direction(base_pose, motion.axis)
end

motion_state(motion::PrecessingMotion, t) =
    State3D(motion_pose(motion, t).position, motion_velocity(motion, t))
