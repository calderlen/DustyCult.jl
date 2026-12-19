function _rotated_coordinates(x, y, angle)
    sine, cosine = sincos(angle)
    (cosine * x + sine * y, -sine * x + cosine * y)
end

function _logistic(value)
    if value >= 0
        inv(one(value) + exp(-value))
    else
        exponential = exp(value)
        exponential / (one(value) + exponential)
    end
end

_softplus(value) = value >= 0 ? value + log1p(exp(-value)) : log1p(exp(value))

# A projected radius has no unique Cartesian derivative at the origin.  The
# scene renderer samples that origin whenever an odd-sized midpoint grid is
# used, so choose the symmetry-preserving zero tangent there rather than
# allowing ForwardDiff's derivative of `sqrt`/`hypot` at zero to become NaN.
# Unwrap nested dual values only for the branch decision; the nonzero branch
# retains the original number and therefore its complete derivative payload.
_scene_primal_value(value) = value
_scene_primal_value(value::ForwardDiff.Dual) =
    _scene_primal_value(ForwardDiff.value(value))

# Select the interval using the primal value and keep derivatives in the fraction.
function _interpolation_interval(grid, value, label)
    x = _scene_primal_value(value)
    first(grid) <= x <= last(grid) || throw(ArgumentError(
        "$label $x outside [$(first(grid)), $(last(grid))]",
    ))
    i = min(searchsortedlast(grid, x), length(grid) - 1)
    i, (value - grid[i]) / (grid[i + 1] - grid[i])
end

function _scene_radial_coordinate(x, y)
    radius_squared = x^2 + y^2
    iszero(_scene_primal_value(radius_squared)) && return zero(radius_squared)
    sqrt(radius_squared)
end

function _scene_azimuth(y, x)
    if iszero(_scene_primal_value(x)) && iszero(_scene_primal_value(y))
        return zero(x + y)
    end
    atan(y, x)
end

const SECOND_RADIATION_CONSTANT_M_K = 1.438776877e-2

"""
Return `B_lambda(lambda, temperature) / B_lambda(reference_lambda,
reference_temperature)` without forming the large absolute Planck prefactor.
"""
function normalized_planck_radiance(
    wavelength,
    temperature,
    reference_wavelength,
    reference_temperature=temperature;
    wavelength_unit_m=1e-9,
)
    wavelength > 0 || throw(ArgumentError("wavelength must be positive"))
    reference_wavelength > 0 || throw(ArgumentError("reference wavelength must be positive"))
    temperature > 0 || throw(ArgumentError("temperature must be positive"))
    reference_temperature > 0 || throw(ArgumentError("reference temperature must be positive"))
    wavelength_unit_m > 0 || throw(ArgumentError("wavelength_unit_m must be positive"))

    wavelength_m = wavelength * wavelength_unit_m
    reference_m = reference_wavelength * wavelength_unit_m
    exponent = SECOND_RADIATION_CONSTANT_M_K / (wavelength_m * temperature)
    reference_exponent = SECOND_RADIATION_CONSTANT_M_K / (reference_m * reference_temperature)
    log_ratio = 5 * log(reference_m / wavelength_m) +
        _log_expm1(reference_exponent) - _log_expm1(exponent)
    exp(log_ratio)
end

_log_expm1(value) = value > 50 ? value + log1p(-exp(-value)) : log(expm1(value))

"""Planck contrast between two temperatures at the same wavelength."""
function planck_temperature_contrast(
    wavelength, temperature, reference_temperature; wavelength_unit_m=1e-9,
)
    normalized_planck_radiance(
        wavelength, temperature, wavelength, reference_temperature; wavelength_unit_m,
    )
end
