"""
    GrainOptics(wavelengths, radii, kappa_abs, kappa_sca; asymmetry=0)

Single-size mass opacities of one material [cm²/g of dust]. Rows correspond
to wavelengths [nm], columns to grain radii [μm]. Both axes must increase.
Build these fixed tables once, outside the scene builder. Use
`grain_efficiencies` for dimensionless Q values or `mie_grain_optics` for n,k.
"""
struct GrainOptics
    wavelengths::Vector{Float64}
    radii::Vector{Float64}
    kappa_abs::Matrix{Float64}
    kappa_sca::Matrix{Float64}
    asymmetry::Matrix{Float64}

    function GrainOptics(wavelengths, radii, kappa_abs, kappa_sca; asymmetry=0.)
        wave = _grain_axis(wavelengths, "wavelengths")
        sizes = _grain_axis(radii, "radii")
        dims = (length(wave),length(sizes))
        g = asymmetry isa Real ? fill(asymmetry,dims) : asymmetry
        for field in (kappa_abs,kappa_sca,g)
            size(field) == dims || throw(ArgumentError(
                "grain tables need one row per wavelength and one column per radius"))
        end
        ka, ks, gg = map(x -> Matrix{Float64}(x), (kappa_abs,kappa_sca,g))
        all(x -> isfinite(x) && x >= 0, ka) && all(x -> isfinite(x) && x >= 0, ks) ||
            throw(ArgumentError("grain opacities must be finite and nonnegative"))
        all(x -> -1 < x < 1, gg) || throw(ArgumentError("grain asymmetries must lie in (-1, 1)"))
        new(wave,sizes,ka,ks,gg)
    end
end

function _grain_axis(values, name)
    x = collect(Float64,values)
    x isa Vector && length(x) >= 2 && all(t -> isfinite(t) && t > 0,x) &&
        all(>(0),diff(x)) || throw(ArgumentError(
            "grain $name require at least two finite positive increasing samples"))
    x
end

"""Convert spherical-grain efficiencies Q to mass opacities. Supply density [g/cm³]."""
function grain_efficiencies(wavelengths, radii, Q_abs, Q_sca; density, asymmetry=0.)
    _material_require_positive_finite(density,"grain bulk density")
    sizes = _grain_axis(radii,"radii")
    size(Q_abs) == size(Q_sca) == (length(wavelengths),length(sizes)) ||
        throw(ArgumentError("efficiency tables must be wavelength × radius"))
    # Projected area / grain mass = 3 / (4 ρ a), with μm converted to cm.
    scale = (7500 ./ (density .* sizes))'
    GrainOptics(wavelengths,sizes,Q_abs .* scale,Q_sca .* scale;asymmetry)
end

# In log radius, mass per interval is proportional to a^4 dn/da. Integrate
# the two linear basis functions on each clipped bin. Moving bounds retain
# their derivatives, including when they fall between tabulated grain sizes.
function _grain_mass_weights(radii, a_min, a_max, q, distribution)
    first(radii) <= _scene_primal_value(a_min) < _scene_primal_value(a_max) <= last(radii) ||
        throw(ArgumentError("require $(first(radii)) ≤ a_min < a_max ≤ $(last(radii)) μm"))
    lo, hi = log(a_min), log(a_max)
    pivot = _scene_primal_value(q) <= 4 ? hi : lo
    function mass(u)
        distribution === nothing && return exp((4-q)*(u-pivot))
        count = distribution(exp(u))
        _material_require_nonnegative_finite(count,"grain number distribution")
        count * exp(4u)
    end
    weights = fill(zero(mass((lo+hi)/2) + lo + hi),length(radii))
    # Eight Gauss nodes per interval, independent of the sampled parameters.
    rule = _volume_rule(8)
    for i in 1:length(radii)-1
        l, r = log(radii[i]), log(radii[i+1])
        a = _scene_primal_value(lo) >= l ? lo : l
        b = _scene_primal_value(hi) <= r ? hi : r
        _scene_primal_value(b) > _scene_primal_value(a) || continue
        for (x,w) in rule
            u = (a+b+(b-a)*x)/2
            f = (u-l)/(r-l)
            dw = w * (b-a)/2 * mass(u)
            weights[i] += dw*(1-f)
            weights[i+1] += dw*f
        end
    end
    norm = sum(weights)
    _material_require_positive_finite(norm,"integrated grain mass")
    weights ./ norm
end

"""
    GrainPopulation(library; composition, a_min=0.005, a_max=0.25, q=3.5)
    GrainPopulation(optics::GrainOptics; a_min, a_max, distribution)

Build a `TabulatedDustMaterial` from separate grain populations. The library
and relative dust masses are named tuples, e.g. `composition=(silicate=0.7,
carbon=0.3)`. The grain number distribution is dn/da ∝ a^(-q) between the
specified radii [μm]. Alternatively pass `distribution=a -> ...` for dn/da.
Absorption and scattering use mass weights. The phase function uses the
scattering-weighted first moment. All species must share a wavelength grid.
"""
function GrainPopulation(library::NamedTuple; composition::NamedTuple,
                         a_min=0.005, a_max=0.25, q=nothing, distribution=nothing)
    isempty(composition) && throw(ArgumentError("supply at least one grain component"))
    q !== nothing && distribution !== nothing &&
        throw(ArgumentError("choose q or a custom number distribution"))
    slope = q === nothing ? 3.5 : q
    _material_require_finite(slope,"grain size slope")
    for (name,amount) in pairs(composition)
        haskey(library,name) && library[name] isa GrainOptics ||
            throw(ArgumentError("missing GrainOptics for $name"))
        _material_require_nonnegative_finite(amount,"$name mass")
    end
    total = sum(values(composition))
    _material_require_positive_finite(total,"total dust mass")
    wave = library[first(keys(composition))].wavelengths
    weights = map(keys(composition)) do name
        table = library[name]
        table.wavelengths == wave || throw(ArgumentError("grain wavelengths must match"))
        _grain_mass_weights(table.radii,a_min,a_max,slope,distribution) .* (composition[name]/total)
    end
    T = promote_type(map(eltype,weights)...)
    ka, ks, moment = zeros(T,length(wave)), zeros(T,length(wave)), zeros(T,length(wave))
    for (name,weights_i) in zip(keys(composition),weights)
        tab = library[name]
        for j in eachindex(weights_i)
            w = weights_i[j]
            iszero(w) && continue
            @inbounds for i in eachindex(wave)
                sca = w*tab.kappa_sca[i,j]
                ka[i] += w*tab.kappa_abs[i,j]
                ks[i] += sca
                moment[i] += sca*tab.asymmetry[i,j]
            end
        end
    end
    g = map((m,s) -> iszero(_scene_primal_value(s)) ? zero(m) : m/s, moment,ks)
    TabulatedDustMaterial(wave,ka,ks;asymmetry=g)
end

GrainPopulation(table::GrainOptics;kwargs...) =
    GrainPopulation((dust=table,);composition=(dust=1.,),kwargs...)
