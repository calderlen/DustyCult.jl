"""
Instrument throughput sampled on a wavelength grid in nanometers.

Pass wavelengths in strictly increasing order and one throughput per wavelength.
Source spectra belong to the emitters, so the same response can be used for
multiple sources. `response_mode=:energy` integrates an energy response directly.
`:photon` includes the wavelength factor for a photon-counting response.
For bin-averaged fluxes, pass the positive `bin_widths` in nm to integrate
over the supplied cells. Point samples use the trapezoid rule by default.
"""
struct Bandpass{T<:Real}
    name::String
    wavelengths::Vector{T}
    throughput::Vector{T}
    weights::Vector{T}
    response_mode::Symbol
end

function Bandpass(name, wavelengths, throughput; response_mode=:energy, bin_widths=nothing)
    wavelength_values = Float64.(collect(wavelengths))
    throughput_values = Float64.(collect(throughput))
    length(wavelength_values) == length(throughput_values) || throw(ArgumentError(
        "bandpass wavelengths and throughput must have the same length",
    ))
    isempty(wavelength_values) && throw(ArgumentError("a bandpass requires at least one wavelength"))
    all(isfinite, wavelength_values) && all(>(0), wavelength_values) || throw(ArgumentError(
        "bandpass wavelengths must be finite and positive",
    ))
    all(value -> isfinite(value) && value >= 0, throughput_values) || throw(ArgumentError(
        "bandpass throughput must be finite and non-negative",
    ))
    length(wavelength_values) == 1 || all(diff(wavelength_values) .> 0) || throw(ArgumentError(
        "bandpass wavelengths must be strictly increasing",
    ))
    response_mode = Symbol(response_mode)
    response_mode in (:energy, :photon) || throw(ArgumentError(
        "bandpass response_mode must be :energy or :photon",
    ))
    weights = _instrument_bandpass_weights(
        wavelength_values,
        throughput_values,
        response_mode,
        bin_widths,
    )
    Bandpass(string(name), wavelength_values, throughput_values, weights, response_mode)
end

Bandpass(wavelengths, throughput; name="band", response_mode=:energy, bin_widths=nothing) =
    Bandpass(name, wavelengths, throughput; response_mode, bin_widths)

effective_wavelength(bandpass::Bandpass) = sum(bandpass.wavelengths .* bandpass.weights)

function _instrument_bandpass_weights(wavelengths, throughput, response_mode, bin_widths=nothing)
    response = response_mode === :photon ? throughput .* wavelengths : throughput
    weights = if bin_widths !== nothing
        widths = collect(Float64, bin_widths)
        size(widths) == size(wavelengths) && all(w -> isfinite(w) && w > 0, widths) ||
            throw(ArgumentError("supply one finite positive bin width per wavelength"))
        response .* widths
    elseif length(wavelengths) == 1
        copy(response)
    else
        intervals = diff(wavelengths)
        response .* (vcat(0., intervals) + vcat(intervals, 0.)) ./ 2
    end
    normalization = sum(weights)
    isfinite(normalization) && normalization > 0 ||
        throw(ArgumentError("bandpass integrated throughput must be finite and positive"))
    weights ./ normalization
end
