"""
Instrument throughput sampled on a wavelength grid in nanometers.

Pass wavelengths in strictly increasing order and one throughput per wavelength.
Source spectra belong to the emitters, so the same response can be used for
multiple sources. `response_mode=:energy` integrates an energy response directly.
`:photon` includes the wavelength factor for a photon-counting response.
"""
struct Bandpass{T<:Real}
    name::String
    wavelengths::Vector{T}
    throughput::Vector{T}
    weights::Vector{T}
    response_mode::Symbol
end

function Bandpass(name, wavelengths, throughput; response_mode=:energy)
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
    )
    Bandpass(string(name), wavelength_values, throughput_values, weights, response_mode)
end

Bandpass(wavelengths, throughput; name="band", response_mode=:energy) =
    Bandpass(name, wavelengths, throughput; response_mode)

effective_wavelength(bandpass::Bandpass) = sum(bandpass.wavelengths .* bandpass.weights)

function _instrument_bandpass_weights(wavelengths, throughput, response_mode)
    response = response_mode === :photon ? throughput .* wavelengths : throughput
    if length(wavelengths) == 1
        first(response) > 0 || throw(ArgumentError("single-node bandpass throughput must be positive"))
        return [1.0]
    end

    weights = zeros(Float64, length(wavelengths))
    for index in 1:(length(wavelengths) - 1)
        interval = wavelengths[index + 1] - wavelengths[index]
        weights[index] += interval * response[index] / 2
        weights[index + 1] += interval * response[index + 1] / 2
    end
    normalization = sum(weights)
    normalization > 0 || throw(ArgumentError("bandpass integrated throughput must be positive"))
    weights ./ normalization
end
