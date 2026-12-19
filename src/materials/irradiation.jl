# Direct illumination of small isolated grains. Units are AU, solar
# luminosities and kelvin. A constant Q ratio permits grey-grain corrections.
const _GRAIN_K4 = 3.828e26 / (16pi * 5.670374419e-8 * 149_597_870_700.0^2)

"""Equilibrium grain temperature [K] for luminosity [Lsun] and distance [AU]."""
function equilibrium_temperature(luminosity::Real, distance_au::Real; q_ratio=1.0)
    _density_require_nonnegative(luminosity,"luminosity")
    _density_require_positive(distance_au,"grain distance")
    _density_require_positive(q_ratio,"absorption efficiency ratio")
    sqrt(sqrt(_GRAIN_K4 * q_ratio * luminosity / float(distance_au)^2))
end

function equilibrium_temperature(luminosities, distances_au; q_ratio=1.0)
    length(luminosities) == length(distances_au) > 0 ||
        throw(ArgumentError("each luminosity needs a distance"))
    power = sum(zip(luminosities, distances_au)) do (L,d)
        _density_require_nonnegative(L,"luminosity")
        _density_require_positive(d,"grain distance")
        L / float(d)^2
    end
    equilibrium_temperature(power,1.; q_ratio)
end

"""Single-star sublimation radius [AU] for luminosity [Lsun] and threshold [K]."""
function sublimation_radius(luminosity, temperature; q_ratio=1.0)
    _density_require_positive(temperature,"sublimation temperature")
    (equilibrium_temperature(luminosity,1.; q_ratio)/temperature)^2
end

"""
    RadiativeEquilibrium(:primary => 70000., :secondary => 10.; length_unit_au=1.)

Bolometric luminosities in solar units identified by scene body IDs. Set
length_unit_au to the number of AU per scene length. q_ratio is a constant
incident-to-emitted absorption efficiency ratio. reference_temperature [K]
sets the Planck normalization for emission_scale. Stellar distances are
floored at the source radius or minimum_distance in scene lengths.
"""
struct RadiativeEquilibrium{S,T}
    sources::S
    length_unit_au::T
    q_ratio::T
    minimum_distance::T
    reference_temperature::T
    function RadiativeEquilibrium(sources::Pair...; length_unit_au=1.0, q_ratio=1.0,
                                  minimum_distance=0.0, reference_temperature=1500.0)
        isempty(sources) && throw(ArgumentError("supply at least one illuminating body"))
        allunique(map(p -> string(first(p)), sources)) ||
            throw(ArgumentError("irradiating body IDs must be unique"))
        for (_,L) in sources
            _density_require_nonnegative(L,"luminosity")
        end
        any(p -> last(p) > 0, sources) || throw(ArgumentError("at least one luminosity must be positive"))
        _density_require_positive(length_unit_au,"length unit in AU")
        _density_require_positive(q_ratio,"absorption efficiency ratio")
        _density_require_nonnegative(minimum_distance,"minimum heating distance")
        _density_require_positive(reference_temperature,"emission reference temperature")
        params = promote(float(length_unit_au), q_ratio, minimum_distance, reference_temperature)
        new{typeof(sources),typeof(first(params))}(sources,params...)
    end
end

"""Instantaneous dust survival up to temperature [K]. A positive width [K] gives a logistic transition."""
struct DustSublimation{T}
    temperature::T
    width::T
    function DustSublimation(temperature; width=0.0)
        _density_require_positive(temperature,"sublimation temperature")
        _density_require_nonnegative(width,"sublimation width")
        T, w = promote(float(temperature),width)
        new{typeof(T)}(T,w)
    end
end

DustSublimation(;temperature, width=0.0) = DustSublimation(temperature; width)

@inline function dust_survival_fraction(temperature, law::DustSublimation)
    if iszero(law.width)
        return _scene_primal_value(temperature) < _scene_primal_value(law.temperature) ?
            one(temperature) : zero(temperature)
    end
    _logistic((law.temperature-temperature)/law.width)
end
dust_survival_fraction(temperature, ::Nothing) = 1.0

function _heating_radius(body)
    body.shape isa Sphere && return body.shape.radius
    body.shape isa OblateSpheroid && return body.shape.equatorial_radius
    body.shape isa RocheEllipsoid && return max(body.shape.companion_axis_radius,
        body.shape.tangential_radius,body.shape.polar_radius)
    body.emitter === nothing ? 0.0 : source_radius(body.emitter)
end

# Store sources in the absorber's frame once per epoch. The quadrature then
# needs only squared distances, even for a moving and precessing binary.
function _heaters(eq::RadiativeEquilibrium, bodies, poses, frame)
    map(eq.sources) do source
        id, L = source
        key = string(id)
        i = findfirst(body -> string(body.id)==key, bodies)
        i === nothing && throw(ArgumentError("unknown illuminating body $id"))
        position = inverse_transform_point(frame, poses[i].position)
        floor = max(eq.minimum_distance, _heating_radius(bodies[i]), eps(Float64))
        power = _GRAIN_K4 * eq.q_ratio * L / eq.length_unit_au^2
        (; position, power, floor2=floor^2)
    end
end

@inline function _incident_power(heaters::Tuple,x,y,z)
    sum(map(heaters) do h
        p = h.position
        r2 = (x-p.x)^2 + (y-p.y)^2 + (z-p.z)^2
        h.power/max(r2,h.floor2)
    end)
end
@inline _local_temperature(heaters::Tuple,x,y,z) = sqrt(sqrt(_incident_power(heaters,x,y,z)))
_local_temperature(T::Real,x,y,z) = T
_local_temperature(::Nothing,x,y,z) = nothing
