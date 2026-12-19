_default_cooling_grid() = exp.(range(log(1.),log(1e5),length=513))

"""
    SpectralEquilibrium(:star => luminosity; spectra=(;), length_unit_au=1.,
                        minimum_distance=0., reference_temperature=1500.,
                        temperatures=..., extrapolation=:error)

Optional direct irradiation with absorption-weighted heating and cooling.
Each luminosity [Lsun] sets the intrinsic bolometric normalization. By default
each body's emitter supplies the spectral shape. Override it with e.g.
`spectra=(star=intrinsic_spectrum,)` when the observed spectrum is reddened.
Use a tabulated Fλ or a blackbody. The medium supplies its absorption opacity.

The temperature grid [K] is for inverting the cooling integral. Planck tails
use the material's usual endpoint values. For tabulated stellar spectra,
extending an opacity table requires explicit `extrapolation=:constant`.
"""
struct SpectralEquilibrium{S,T,F}
    sources::S
    length_unit_au::T
    minimum_distance::T
    reference_temperature::T
    spectra::F
    temperatures::Vector{Float64}
    extrapolation::Symbol
    function SpectralEquilibrium(sources::Pair...; spectra::NamedTuple=(;),
            length_unit_au=1., minimum_distance=0., reference_temperature=1500.,
            temperatures=_default_cooling_grid(), extrapolation=:error)
        base = RadiativeEquilibrium(sources...; length_unit_au,minimum_distance,reference_temperature)
        all(key -> any(p -> string(first(p)) == string(key),sources),keys(spectra)) ||
            throw(ArgumentError("spectrum override must name an illuminating body"))
        extrapolation in (:error,:constant) || throw(ArgumentError("unknown opacity extrapolation"))
        grid = _grain_axis(temperatures,"temperatures [K]")
        new{typeof(sources),typeof(base.length_unit_au),typeof(spectra)}(
            sources,base.length_unit_au,base.minimum_distance,base.reference_temperature,
            spectra,grid,extrapolation)
    end
end

# Two-node Gauss integration in each wavelength interval, retaining every
# material knot. Subdivide wide gaps so the Planck function is resolved.
_opacity_knots(m) = Float64[]
_opacity_knots(m::TabulatedDustMaterial) = m.wavelengths

function _spectral_panels(material, lo, hi)
    edges = Float64[lo]
    for w in _opacity_knots(material)
        lo < w < hi && push!(edges,w)
    end
    push!(edges,hi)
    wave, weights = Float64[], Float64[]
    for i in 2:length(edges)
        a,b = edges[i-1],edges[i]
        n = max(1,ceil(Int,log(b/a)/0.08))
        left = a
        for j in 1:n
            right = j == n ? b : a*(b/a)^(j/n)
            mid, half = (left+right)/2, (right-left)/2
            push!(wave,mid-half/sqrt(3),mid+half/sqrt(3))
            push!(weights,half,half)
            left = right
        end
    end
    wave,weights
end

# Planck weights per d(log λ) are proportional to x^4/(exp(x)-1).
# Integrate beyond both tails, including the exact tabulated opacity knots.
function _planck_grid(material,Tmin,Tmax,unit)
    c = SECOND_RADIATION_CONSTANT_M_K/unit
    wave, widths = _spectral_panels(material,c/(65*Tmax),c/(1e-5*Tmin))
    (; wave, inverse=c ./ wave, widths=widths ./ wave,
       absorption=[absorption_opacity(material,w) for w in wave])
end

function _planck_mean(grid,T,β=0.)
    norm = zero(T+β)
    total = zero(norm+first(grid.absorption))
    @inbounds for i in eachindex(grid.wave)
        x = grid.inverse[i]/T
        x > 80 && continue
        w = grid.widths[i]*x^4/expm1(x)
        iszero(β) || (w *= x^β)
        norm += w
        total += w*grid.absorption[i]
    end
    total/norm
end

function _incident_mean(material,spectrum::BlackbodySourceSpectrum,unit,extrapolation)
    spectrum.wavelength_unit_m == unit ||
        throw(ArgumentError("heating spectrum and scene wavelength units must agree"))
    spectrum.emissivity_index > -3 || throw(ArgumentError("nonintegrable blackbody spectrum"))
    T = spectrum.temperature
    grid = _planck_grid(material,_scene_primal_value(T),_scene_primal_value(T),unit)
    _planck_mean(grid,T,spectrum.emissivity_index)
end

function _incident_mean(material,spectrum::TabulatedSourceSpectrum,unit,extrapolation)
    λ, flux = spectrum.wavelengths, spectrum.fluxes
    knots = _opacity_knots(material)
    if extrapolation === :error && !isempty(knots) &&
        (first(λ) < first(knots) || last(λ) > last(knots))
        throw(ArgumentError("opacity grid must cover the stellar spectrum or use extrapolation=:constant"))
    end
    # A product of two linear interpolants integrates exactly on the union
    # of their knots. The source's own scale divides out below.
    if material isa Union{TabulatedDustMaterial,GrayMaterial}
        edges = sort!(unique!(vcat(λ,[w for w in knots if first(λ) < w < last(λ)])))
        f0, k0 = first(flux), absorption_opacity(material,first(edges))
        norm = zero(float(f0))
        total = zero(norm+k0)
        for i in 2:length(edges)
            w = edges[i]
            f1, k1 = spectral_radiance(spectrum,w), absorption_opacity(material,w)
            width = w-edges[i-1]
            total += width*((2*f0+f1)*k0+(f0+2*f1)*k1)/6
            norm += width*(f0+f1)/2
            f0, k0 = f1,k1
        end
    else
        norm = zero(float(first(flux)))
        total = zero(norm+absorption_opacity(material,first(λ)))
        for i in 2:length(λ)
            w, widths = _spectral_panels(material,λ[i-1],λ[i])
            for (x,dx) in zip(w,widths)
                F = spectral_radiance(spectrum,x)*dx
                norm += F
                total += F*absorption_opacity(material,x)
            end
        end
    end
    _material_require_positive_finite(norm,"integrated stellar flux")
    total/norm
end

_incident_mean(material,spectrum,unit,extrapolation) =
    throw(ArgumentError("spectral heating needs a tabulated Fλ or blackbody for each illuminator. Supply spectra=(star=...,) for a gray or dark body"))

# Precompute once per physical scene, outside the epoch and ray loops.
# With K(T) the Planck mean, invert K(T) T⁴ = Σ K_star L/(16π σ d²).
function _spectral_cooling(material,temperatures,unit)
    grid = _planck_grid(material,first(temperatures),last(temperatures),unit)
    logT = log.(temperatures)
    logpower = map(temperatures,logT) do T,t
        mean = _planck_mean(grid,T)
        _material_require_positive_finite(mean,"Planck mean absorption opacity")
        log(mean)+4t
    end
    all(>(0),diff(logpower)) || throw(ArgumentError(
        "dust cooling must be strictly increasing. Check the opacity range and temperature grid"))
    (; logT, logpower)
end

function _spectral_temperature(cooling,power)
    (; logT,logpower) = cooling
    i,f = _interpolation_interval(logpower,log(power),"log absorbed power (expand temperatures)")
    exp(logT[i]+f*(logT[i+1]-logT[i]))
end

function _single_heater(luminosity,material,spectrum,unit,extrapolation)
    _material_require_positive_finite(luminosity,"illuminating luminosity")
    _material_require_positive_finite(unit,"wavelength unit")
    extrapolation in (:error,:constant) || throw(ArgumentError("unknown opacity extrapolation"))
    mean = _incident_mean(material,spectrum,unit,extrapolation)
    _material_require_positive_finite(mean,"incident mean absorption opacity")
    _GRAIN_K4*luminosity*mean
end

"""Spectral equilibrium temperature [K] at a distance [AU] from one star [Lsun]."""
function equilibrium_temperature(luminosity::Real,distance_au::Real,
        material::AbstractMaterial,spectrum::AbstractSourceSpectrum;
        wavelength_unit_m=1e-9,temperatures=_default_cooling_grid(),extrapolation=:error)
    _material_require_positive_finite(distance_au,"grain distance")
    power = _single_heater(luminosity,material,spectrum,wavelength_unit_m,extrapolation)
    cooling = _spectral_cooling(material,_grain_axis(temperatures,"temperatures [K]"),wavelength_unit_m)
    _spectral_temperature(cooling,power/distance_au^2)
end

"""Single-star spectral sublimation radius [AU] at a threshold [K], luminosity [Lsun]."""
function sublimation_radius(luminosity::Real,temperature::Real,
        material::AbstractMaterial,spectrum::AbstractSourceSpectrum;
        wavelength_unit_m=1e-9,extrapolation=:error)
    _material_require_positive_finite(temperature,"sublimation temperature")
    power = _single_heater(luminosity,material,spectrum,wavelength_unit_m,extrapolation)
    t = _scene_primal_value(temperature)
    mean = _planck_mean(_planck_grid(material,t,t,wavelength_unit_m),temperature)
    _material_require_positive_finite(mean,"Planck mean absorption opacity")
    sqrt(power/mean)/temperature^2
end

function _spectral_cache(medium,bodies,settings)
    eq = medium.equilibrium
    eq isa SpectralEquilibrium || return nothing
    unit = settings.wavelength_unit_m
    indices = map(eq.sources) do (id,_)
        i = findfirst(body -> string(body.id) == string(id),bodies)
        i === nothing && throw(ArgumentError("unknown illuminating body $id"))
        i
    end
    powers = map(eq.sources,indices) do (id,L),i
        iszero(L) && return zero(float(L))
        body = bodies[i]
        spectrum = get(eq.spectra,Symbol(string(id))) do
            body.emitter === nothing ? nothing : source_spectrum(body.emitter)
        end
        K = _incident_mean(medium.material,spectrum,unit,eq.extrapolation)
        _material_require_nonnegative_finite(K,"incident mean absorption opacity")
        _GRAIN_K4 * K * L / eq.length_unit_au^2
    end
    any(>(0),powers) || throw(ArgumentError("spectral equilibrium requires absorbed stellar power"))
    cooling = _spectral_cooling(medium.material,eq.temperatures,unit)
    (; powers, indices, cooling)
end

struct _SpectralHeat{S,C}
    stars::S
    cooling::C
end

function _spectral_heaters(eq,cache,bodies,poses,frame)
    stars = map(cache.indices,cache.powers) do i,power
        position = inverse_transform_point(frame,poses[i].position)
        floor = max(eq.minimum_distance,_heating_radius(bodies[i]),eps(Float64))
        (; position,power,floor2=floor^2)
    end
    _SpectralHeat(stars,cache.cooling)
end

_heat_sources(heat::Tuple) = heat
_heat_sources(heat::_SpectralHeat) = heat.stars
_cooling_power(heat::Tuple,T) = T^4

function _cooling_power(heat::_SpectralHeat,T)
    (; logT,logpower) = heat.cooling
    i,f = _interpolation_interval(logT,log(T),"log dust temperature")
    exp(logpower[i]+f*(logpower[i+1]-logpower[i]))
end

@inline function _local_temperature(heat::_SpectralHeat,x,y,z)
    _spectral_temperature(heat.cooling,_incident_power(heat.stars,x,y,z))
end
