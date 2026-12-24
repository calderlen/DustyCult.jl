using LinearAlgebra: cholesky, issymmetric, logdet

"""A physically undefined response for this scene. Reject this proposal during fitting."""
struct UndefinedSpectrum <: Exception
    reason::String
end
Base.showerror(io::IO, e::UndefinedSpectrum) = print(io, e.reason)

# Factor fixed noise models once, outside the sampler. The full normalized
# density matters for comparing models and for held-out predictions.
struct _SpectralGaussian{S}
    scale::S
    lognorm::Float64
end

_whiten(scale::AbstractVector, r) = r ./ scale
_whiten(scale, r) = scale \ r
function (noise::_SpectralGaussian)(y, prediction)
    z = _whiten(noise.scale, y - prediction)
    noise.lognorm - sum(abs2, z) / 2
end

function _spectral_noise(n, uncertainty, covariance, loglikelihood)
    count(!isnothing, (uncertainty, covariance, loglikelihood)) == 1 ||
        throw(ArgumentError("supply exactly one of uncertainty, covariance or loglikelihood"))
    loglikelihood === nothing || return loglikelihood
    if uncertainty !== nothing
        sigma = Vector{Float64}(uncertainty)
        length(sigma) == n && all(s -> isfinite(s) && s > 0, sigma) ||
            throw(ArgumentError("supply one finite positive uncertainty per channel"))
        return _SpectralGaussian(sigma, -n * log(2π) / 2 - sum(log, sigma))
    end
    size(covariance) == (n,n) || throw(DimensionMismatch("covariance must be channels × channels"))
    C = Matrix{Float64}(covariance)
    all(isfinite, C) && issymmetric(C) ||
        throw(ArgumentError("spectral covariance must be finite and symmetric"))
    factor = cholesky(C)
    _SpectralGaussian(factor.L, -(n * log(2π) + logdet(factor)) / 2)
end

"""
    SpectralVisit(id, time, wavelengths, response, value;
                  uncertainty, covariance, loglikelihood, exposure_seconds=0)

One prepared visit. The increasing wavelength grid samples the *input* scene.
The response maps this spectrum into the measured channels, as a matrix
(including any integration weights) or a callable accepting the flux vector.
Signed coefficients and overlapping channels are allowed. Supply exactly one
noise model: independent standard errors, a positive definite covariance, or
a callable returning one real log density given (value, prediction).
Responses must return finite values. Throw `UndefinedSpectrum(reason)` for
proposals outside the domain of a response, e.g. a zero-flux normalization.
"""
struct SpectralVisit{R,L}
    id::String
    time::Float64
    wavelengths::Vector{Float64}
    response::R
    value::Vector{Float64}
    loglikelihood::L
    exposure_seconds::Float64

    function SpectralVisit(id, time, wavelengths, response, value; uncertainty=nothing,
        covariance=nothing, loglikelihood=nothing, exposure_seconds=0.0)
        name = strip(string(id))
        (id === nothing || ismissing(id) || isempty(name)) &&
            throw(ArgumentError("a spectral visit needs an identifier"))
        t, exposure = Float64(time), Float64(exposure_seconds)
        grid, y = Vector{Float64}(wavelengths), Vector{Float64}(value)
        _check_spectral_grid(t, grid, exposure, 1.0)
        !isempty(y) && all(isfinite, y) || throw(ArgumentError("supply finite spectral measurements"))
        if response isa AbstractMatrix
            size(response) == (length(y), length(grid)) ||
                throw(DimensionMismatch("response must be channels × input wavelengths"))
            eltype(response) <: Real && all(isfinite, response) ||
                throw(ArgumentError("spectral response must be real and finite"))
        elseif !applicable(response, grid)
            throw(ArgumentError("response must be a matrix or a function of the spectrum"))
        end
        noise = _spectral_noise(length(y), uncertainty, covariance, loglikelihood)
        applicable(noise, y, y) || throw(ArgumentError("loglikelihood must accept values and predictions"))
        new{typeof(response),typeof(noise)}(name, t, grid, response, y, noise, exposure)
    end
end

function _predict_visit(scene, visit::SpectralVisit, unit)
    flux = _scene_spectrum(scene, visit.time, visit.wavelengths, visit.exposure_seconds, unit)
    response = visit.response
    result = response isa AbstractMatrix ? response * flux : response(flux)
    result isa AbstractVector && length(result) == length(visit.value) ||
        throw(DimensionMismatch("response for $(visit.id) must return one value per channel"))
    all(x -> x isa Real && isfinite(x), result) ||
        throw(ArgumentError("response for $(visit.id) must return finite real channels"))
    result
end

"""
    JointDataset(photometry, visits; time_unit_seconds=...)

Combine a PhotometricDataset (or nothing) and an ordered vector of SpectralVisits.
Predictions are flat, photometry first, followed by the channels in each
spectral_ranges entry. Each photometric measurement and each *whole visit*
is one unit for time windows, cross-validation and likelihood reporting.
"""
struct JointDataset{P,V}
    photometry::P
    visits::V
    spectral_ranges::Vector{UnitRange{Int}}
    time_unit_seconds::Float64

    function JointDataset(photometry::Union{Nothing,PhotometricDataset}, visits;
        time_unit_seconds=photometry === nothing ? 86400.0 : photometry.calibration.time_unit_seconds)
        unit = Float64(time_unit_seconds)
        isfinite(unit) && unit > 0 || throw(ArgumentError("invalid joint time unit"))
        photometry === nothing || unit == photometry.calibration.time_unit_seconds ||
            throw(ArgumentError("use the same time unit for photometry and spectroscopy"))
        spectra = collect(visits)
        spectra isa AbstractVector && all(v -> v isa SpectralVisit, spectra) ||
            throw(ArgumentError("expected a vector of spectral visits"))
        allunique(v.id for v in spectra) || throw(ArgumentError("spectral visit IDs must be unique"))
        offset = photometry === nothing ? 0 : length(photometry)
        ranges = UnitRange{Int}[]
        for v in spectra
            push!(ranges, offset+1:offset+length(v.value))
            offset += length(v.value)
        end
        new{typeof(photometry),typeof(spectra)}(photometry, spectra, ranges, unit)
    end
end

_nphot(d::JointDataset) = d.photometry === nothing ? 0 : length(d.photometry)
Base.length(d::JointDataset) = _nphot(d) + length(d.visits)
Base.isempty(d::JointDataset) = length(d) == 0

function _prepare_joint(d, windows=nothing)
    photo = d.photometry === nothing ? nothing : _prepare_photometry(d.photometry, windows)
    events = windows === nothing ? nothing : event_membership(d, windows)
    (; photo, windows, events)
end

function _predict_joint(model, d, prepared)
    photo = d.photometry === nothing ? Float64[] :
        _predict_photometry(model, d.photometry, prepared.photo)
    isempty(d.visits) && return photo
    events = if model isa EventSceneSeries
        model.windows === prepared.windows ? prepared.events : event_membership(d, model.windows)
    end
    spectra = map(eachindex(d.visits)) do i
        scene = if model isa EventSceneSeries
            key = events[_nphot(d)+i]
            key === nothing ? model.outside_scene : model.scenes[key]
        else
            model
        end
        scene === nothing && throw(ArgumentError("outside_scene required for $(d.visits[i].id)"))
        _predict_visit(scene, d.visits[i], d.time_unit_seconds)
    end
    vcat(photo, reduce(vcat, spectra))
end

predict_observations(model::Union{PhysicalScene,EventSceneSeries}, d::JointDataset) =
    _predict_joint(model, d, _prepare_joint(d))
