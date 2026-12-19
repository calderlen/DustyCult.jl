# Horizontal and vertical pairs only. A pixel without data neither acquires
# an estimate nor acts as a zero-valued boundary condition on its neighbors.
function _shadow_edges(covered)
    edges = Tuple{Int,Int}[]
    linear = LinearIndices(covered)
    for i in CartesianIndices(covered)
        covered[i] || continue
        for step in (CartesianIndex(1, 0), CartesianIndex(0, 1))
            j = i + step
            checkbounds(Bool, covered, j) && covered[j] || continue
            push!(edges, (linear[i], linear[j]))
        end
    end
    edges
end

"""
    sart(design; band=nothing, kwargs...)

Reconstruct a single band's effective blocked fraction. Select `band` for
multiband data. Selected rows must be flux detections. The returned `indices`
refer to observations in the design. For broadband chromatic dust this
linear map is an approximation. Use `fit_shadow` to fit physical columns.
"""
function sart(design::ShadowDesign; band=nothing, kwargs...)
    (haskey(kwargs, :shape) || haskey(kwargs, :baseline)) &&
        throw(ArgumentError("the design fixes the map shape and flux baseline"))
    obs = design.data.observations
    band === nothing && !allequal(obs.band) &&
        throw(ArgumentError("select one band for SART with band=..."))
    label = band === nothing ? first(obs.band) : string(band)
    rows = findall(==(label), obs.band)
    isempty(rows) && throw(ArgumentError("no observations in band $label"))
    all(i -> obs.value_kind[i] !== :magnitude && obs.censoring[i] === :none, rows) ||
        throw(ArgumentError("SART requires flux detections. Use fit_shadow for magnitudes or limits."))
    result = sart(design.matrix[rows, :], obs.value[rows], obs.uncertainty[rows];
                  shape=size(design.covered), baseline=design.baseline[rows], kwargs...)
    merge(result, (; indices=rows, band=label))
end

"""
    sart(A, flux, uncertainty; shape=(1, size(A, 2)), baseline=ones(length(flux)),
         initial=nothing, maxiter=1000, tol=1e-7, relaxation=1., smoothness=0.)

Projected, inverse-variance weighted simultaneous algebraic reconstruction for
`flux ≈ baseline - A * vec(opacity)`. Each row correction is divided by its
total response and each pixel update by its weighted coverage. Inverse
variances are relative to the median error of overlapping measurements.

`smoothness` penalizes squared differences between adjacent covered pixels.
Stops at a maximum absolute pixel change of `tol` or after `maxiter` steps.
Uncovered pixels are held at zero and flagged in `covered`. Zero-response
observations still enter the reported chi-square. Convergence of the
iteration does not establish that the image is unique.
"""
function sart(A::AbstractMatrix{<:Real}, flux::AbstractVector{<:Real},
              uncertainty::AbstractVector{<:Real};
              shape=(1, size(A, 2)), baseline=ones(length(flux)), initial=nothing,
              maxiter::Integer=1000, tol=1e-7, relaxation=1., smoothness=0.)
    n, p = size(A)
    Base.require_one_based_indexing(A, flux, uncertainty, baseline)
    baseline isa AbstractVector{<:Real} && n == length(flux) == length(uncertainty) == length(baseline) ||
        throw(DimensionMismatch("one flux, error and baseline are required per matrix row"))
    shape isa Tuple{Integer,Integer} && all(>(0), shape) && prod(shape) == p ||
        throw(DimensionMismatch("shape must be (ny, nx) for $p pixels"))
    all(a -> isfinite(a) && a >= 0, A) ||
        throw(ArgumentError("SART requires finite, nonnegative coefficients"))
    all(isfinite, flux) && all(isfinite, baseline) ||
        throw(ArgumentError("fluxes and baselines must be finite"))
    all(s -> isfinite(s) && s > 0, uncertainty) ||
        throw(ArgumentError("uncertainties must be finite and positive"))
    maxiter > 0 || throw(ArgumentError("maxiter must be positive"))
    0 < relaxation < 2 || throw(ArgumentError("relaxation must lie in (0, 2)"))
    _density_require_nonnegative(tol, "SART tolerance")
    _density_require_nonnegative(smoothness, "SART smoothness")
    if initial !== nothing
        size(initial) == shape || throw(DimensionMismatch("wrong initial map shape"))
        all(x -> 0 <= x <= 1, initial) || throw(ArgumentError("initial opacity must lie in [0, 1]"))
    end

    rowsum = vec(sum(A; dims=2))
    active = rowsum .> 0
    any(active) || throw(ArgumentError("no screen pixels overlap a luminous source"))
    sigma = median(uncertainty[active])
    precision = [active[i] ? (sigma / uncertainty[i])^2 : 0. for i in 1:n]
    denominator = transpose(A) * precision
    covered = BitMatrix(reshape(denominator .> 0, shape))
    row_scale = [active[i] ? precision[i] / rowsum[i] : 0. for i in 1:n]
    all(isfinite, denominator) && all(isfinite, row_scale) ||
        throw(ArgumentError("SART weights overflowed. Rescale the inputs."))
    x = initial === nothing ? zeros(p) : Vector{Float64}(vec(initial))
    x[.!vec(covered)] .= 0.
    edges = iszero(smoothness) ? Tuple{Int,Int}[] : _shadow_edges(covered)
    # Twice the degree bounds the graph Laplacian in the diagonal step.
    for (a, b) in edges
        denominator[a] += 2smoothness
        denominator[b] += 2smoothness
    end

    decrement = baseline .- flux
    change = Inf
    iterations = 0
    for k in 1:maxiter
        residual = decrement .- A * x
        correction = transpose(A) * (row_scale .* residual)
        for (a, b) in edges
            delta = smoothness * (x[a] - x[b])
            correction[a] -= delta
            correction[b] += delta
        end
        change = 0.
        for j in eachindex(x)
            covered[j] || continue
            updated = clamp(x[j] + relaxation * correction[j] / denominator[j], 0., 1.)
            change = max(change, abs(updated - x[j]))
            x[j] = updated
        end
        iterations = k
        change <= tol && break
    end
    predicted = baseline .- A * x
    residuals = flux .- predicted
    (; opacity=reshape(x, shape), covered, predicted, residuals,
       chi2=sum(abs2, residuals ./ uncertainty), iterations, max_change=change,
       converged=change <= tol)
end
