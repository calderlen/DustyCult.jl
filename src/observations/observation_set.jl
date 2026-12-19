using DataFrames

const OBSERVATION_VALUE_KINDS = (
    :relative_flux,
    :magnitude,
    :flux_density,
    :absolute_flux,
)

const OBSERVATION_CENSORING_KINDS = (:none, :upper, :lower, :interval)

"""
    DustyCult.ObservationSet(time, value, uncertainty; band="unknown", ...)

Prepared photometry for one target. Supply one time, value and uncertainty per
measurement. Keyword arguments accept a single value or one value per row.
Apply quality cuts before construction. Every supplied row is validated.

Censoring is in the stored units. A flux upper limit becomes a magnitude lower
limit. An omitted one-sided bound defaults to the reported value.
"""
struct ObservationSet
    time::Vector{Float64}
    value::Vector{Float64}
    uncertainty::Vector{Float64}
    band::Vector{String}
    exposure_seconds::Vector{Float64}
    value_kind::Vector{Symbol}
    censoring::Vector{Symbol}
    lower_bound::Vector{Float64}
    upper_bound::Vector{Float64}

    function ObservationSet(
        time, value, uncertainty;
        band="unknown", exposure_seconds=0.0, value_kind=:relative_flux,
        censoring=:none, lower_bound=NaN, upper_bound=NaN,
    )
        n = length(time)
        length(value) == length(uncertainty) == n ||
            throw(ArgumentError("time, value and uncertainty must have the same length"))
        column(data, convert) = _observation_column(data, n, convert)
        times = column(time, _measurement_number)
        values = column(value, _measurement_number)
        errors = column(uncertainty, _measurement_number)
        exposures = column(exposure_seconds, _measurement_number)
        bands = column(band, x -> ismissing(x) || isnothing(x) ? "" : string(x))
        kinds = column(value_kind, Symbol)
        limits = column(censoring, Symbol)
        lower = column(lower_bound, _measurement_number)
        upper = column(upper_bound, _measurement_number)

        for i in eachindex(times)
            isfinite(times[i]) && isfinite(values[i]) ||
                throw(ArgumentError("row $i requires a finite time and measurement"))
            isempty(strip(bands[i])) && throw(ArgumentError("empty band at row $i"))
            isfinite(exposures[i]) && exposures[i] >= 0 ||
                throw(ArgumentError("invalid exposure at row $i"))
            kinds[i] in OBSERVATION_VALUE_KINDS ||
                throw(ArgumentError("unsupported measurement kind $(kinds[i]) at row $i"))
            kind = limits[i]
            kind in OBSERVATION_CENSORING_KINDS ||
                throw(ArgumentError("unsupported censoring kind $kind at row $i"))
            # A catalog limit may have an explicit noise scale in the calibration.
            if !(kind !== :none && isnan(errors[i]))
                isfinite(errors[i]) && errors[i] > 0 ||
                    throw(ArgumentError("row $i requires a finite positive uncertainty"))
            end
            if kind === :upper
                isnan(upper[i]) && (upper[i] = values[i])
                isfinite(upper[i]) || throw(ArgumentError("invalid upper limit at row $i"))
            elseif kind === :lower
                isnan(lower[i]) && (lower[i] = values[i])
                isfinite(lower[i]) || throw(ArgumentError("invalid lower limit at row $i"))
            elseif kind === :interval
                isfinite(lower[i]) && isfinite(upper[i]) && lower[i] < upper[i] ||
                    throw(ArgumentError("row $i requires finite lower_bound < upper_bound"))
            end
        end

        new(times, values, errors, bands, exposures, kinds, limits, lower, upper)
    end
end

_measurement_number(x::Real) = Float64(x)
_measurement_number(x) = throw(ArgumentError("expected a numeric measurement, got $x"))

function _observation_column(data, n, convert)
    if data isa Union{AbstractString,Symbol,Number}
        return fill(convert(data), n)
    end
    data isa Union{AbstractVector,Tuple} && length(data) == n ||
        throw(ArgumentError("each observation column must have $n entries"))
    [convert(value) for value in data]
end

Base.length(obs::ObservationSet) = length(obs.time)
Base.isempty(obs::ObservationSet) = isempty(obs.time)

# Use one list of row columns for tables, slicing and concatenation.
_observation_extras(o) = (; o.band, o.exposure_seconds, o.value_kind,
    o.censoring, o.lower_bound, o.upper_bound)

observation_table(o::ObservationSet) =
    DataFrame(; o.time, o.value, o.uncertainty, _observation_extras(o)...)

function subset_observations(o::ObservationSet, indices)
    rows = collect(indices)
    extras = map(column -> column[rows], _observation_extras(o))
    ObservationSet(o.time[rows], o.value[rows], o.uncertainty[rows]; extras...)
end

"""Combine prepared measurements of the same target in the supplied order."""
function concatenate_observations(sets::ObservationSet...)
    isempty(sets) && return ObservationSet(Float64[], Float64[], Float64[])
    extras = map(vcat, _observation_extras.(sets)...)
    ObservationSet(vcat((o.time for o in sets)...), vcat((o.value for o in sets)...),
        vcat((o.uncertainty for o in sets)...); extras...)
end
