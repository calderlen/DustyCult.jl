# julia --project=. examples/shadow_imaging.jl [--fit]
# Synthetic data only. Add --fit to sample a shared dust column map.
import DustyCult as D
using Random: MersenneTwister
using Statistics: mean

function shadow_example(; fit=false)
    star = D.SceneBody(:star; shape=D.Sphere(1.),
        emitter=D.StellarPhotosphere(D.StarParams(
            limb_darkening=D.QuadraticLimbDarkening(u1=0.35, u2=0.2))))
    material = D.PowerLawMaterial(extinction_reference=1., reference_wavelength=750.,
                                  absorption_index=1.4)
    # The track and grid extents are fixed. All six columns are unknown.
    settings = D.RenderSettings(source_grid_points=64, exposure_samples=3)
    function scene(columns; speed=1., x_extent=1.5)
        path = D.LinearMotion(position=(0., 0.32, 2.), velocity=(speed, 0., 0.))
        field = D.PixelatedDensity(columns; x_extent, y_extent=0.85)
        medium = D.SceneMedium(:screen, field, material; motion=path)
        D.PhysicalScene((star,), (medium,); settings)
    end

    red = D.Bandpass("red", [750.], [1.])
    blue = D.Bandpass("blue", [400., 465., 530.], [0.4, 1., 0.6]; response_mode=:photon)
    calibration = D.PhotometricCalibration(Dict("red"=>red, "blue"=>blue))
    epochs = collect(-2.5:0.1:2.5)
    times = repeat(epochs; inner=2)
    bands = repeat(["red","blue"], length(epochs))
    errors = repeat([0.004, 0.006], length(epochs))
    dataset(y) = D.PhotometricDataset(D.ObservationSet(times, y, errors;
        band=bands, exposure_seconds=1800.), calibration)
    truth = [0.08 0.70 0.23; 0.15 0.31 0.11]
    exact = D.predict_observations(scene(truth), dataset(ones(length(times))))
    y = exact .+ errors .* randn(MersenneTwister(39), length(times))

    # Build from a blank screen so the inversion never sees the true columns.
    data = dataset(y)
    design = D.shadow_design(scene(zero(truth)), data, :screen)
    @assert D.predict_shadow(design, truth) ≈ exact
    red_fit = D.sart(design; band="red", smoothness=0.01, maxiter=5000)
    @assert red_fit.predicted ≈ design.baseline[red_fit.indices] -
        design.matrix[red_fit.indices,:] * vec(red_fit.opacity)
    println("SART red blocked fractions, first row at negative y")
    display(red_fit.opacity)
    println("Covered pixels")
    display(red_fit.covered)
    rms(result) = sqrt(mean(abs2, result.residuals))
    println("Iterations = ", red_fit.iterations, ", converged = ", red_fit.converged,
            ", RMS residual [relative flux] = ", rms(red_fit))

    # Refit the same measurements with a 10% slower and narrower screen.
    # Similar residuals can accompany different reconstructed maps.
    slower = scene(zero(truth); speed=0.9, x_extent=1.35)
    alt_design = D.shadow_design(slower, data, :screen)
    alt = D.sart(alt_design; band="red", smoothness=0.01, maxiter=5000)
    println("Slower, narrower screen, converged = ", alt.converged,
            ", RMS residual [relative flux] = ", rms(alt))
    display(alt.opacity)
    fit || return red_fit

    # Sample in column space independently of the single-band reconstruction.
    result = D.fit_shadow(design; median_column=0.2, log_std=1., correlation_length=0.6,
        n_adapt=750, n_samples=1000, n_chains=4, n_predictive_draws=100,
        rng=MersenneTwister(75), progress=false)
    println("Injected columns")
    display(truth)
    for name in (:lower, :median, :upper)
        println("Joint column map, ", name)
        display(getproperty(result.column_intervals, name))
    end
    display(result.diagnostics)
    result
end

shadow_example(; fit="--fit" in ARGS)
