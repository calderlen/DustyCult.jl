module ShadowTests

import DustyCult as D
import ForwardDiff as FD
using Random: MersenneTwister
using Statistics: median
using Test

const star = D.SceneBody(:star; shape=D.Sphere(1.),
    emitter=D.StellarPhotosphere(D.StarParams(
        limb_darkening=D.QuadraticLimbDarkening(u1=0.4, u2=0.15))))
const blue = D.Bandpass("blue", [400., 480., 580.], [0.25, 1., 0.4]; response_mode=:photon)
const red = D.Bandpass("red", [750.], [1.])
const calibration = D.PhotometricCalibration(Dict("blue"=>blue, "red"=>red))
const settings = D.RenderSettings(source_grid_points=32, exposure_samples=5)
const dust = D.PowerLawMaterial(absorption_index=1.5, extinction_reference=1.2)
const motion = D.LinearMotion(position=(0., 0., 2.), velocity=(1., 0., 0.))
const truth = [0. 0.12 0.9; 1.1 0.6 0.08]

function scene(columns; material=dust, path=motion, bodies=(star,), others=(),
               config=settings, kwargs...)
    field = D.PixelatedDensity(columns; x_extent=1.5, y_extent=0.8)
    medium = D.SceneMedium(:screen, field, material; motion=path, kwargs...)
    D.PhysicalScene(bodies, (others..., medium); settings=config)
end

function observations(times; band="red", values=ones(length(times)), error=0.01,
                      cal=calibration, kwargs...)
    obs = D.ObservationSet(times, values, fill(error, length(times)); band, kwargs...)
    D.PhotometricDataset(obs, cal)
end

@testset "Projected pixels and map indexing" begin
    field = D.PixelatedDensity(truth; x_extent=1.5, y_extent=0.8)
    for (i, y) in enumerate((-0.4, 0.4)), (j, x) in enumerate((-1., 0., 1.))
        @test D.projected_column_density(field, x, y) == truth[i, j]
        @test D.ray_column_density(field, (x, y, -2.), (0., 0., 1.)) == truth[i, j]
    end
    @test D.projected_column_density(field, -0.5, 0.) == truth[2, 2]
    @test D.projected_column_density(field, -1.5, 0.) == truth[2, 1]
    @test D.projected_column_density(field, 1.5, 0.) == 0
    @test D.projected_column_density(field, 0., 0.8) == 0
    @test D.projected_column_density(field, -1., -1.) == 0
    @test D.ray_column_density(field, (0., 0., 2.), (0., 0., 1.)) == 0
    @test_throws ArgumentError D.PixelatedDensity(zeros(2, 0); x_extent=1.)
    @test_throws ArgumentError D.PixelatedDensity([-1. 0.]; x_extent=1.)
    @test_throws ArgumentError D.PixelatedDensity([NaN 0.]; x_extent=1.)
    @test_throws ArgumentError D.PixelatedDensity(truth; x_extent=0.)
    @test_throws ArgumentError D.PixelatedDensity(truth; x_extent=1., y_extent=Inf)
end

@testset "Design matrix, flip degeneracy and chromatic response" begin
    times = repeat([-3., -1.2, -0.17, 0., 0.5, 1.45, 3.]; inner=2)
    data = observations(times; band=repeat(["blue", "red"], 7), exposure_seconds=14000.)
    design = D.shadow_design(scene(zero(truth)), data, :screen)
    @test size(design.matrix) == (14, 6)
    @test all(design.covered) && all(design.sensitive)
    @test all(iszero, design.matrix[1, :])
    @test design.baseline ≈ ones(14)
    @test design.matrix[:, 1:2:end] ≈ design.matrix[:, 2:2:end] atol=1e-13
    # Distinct images with precisely the same signal in both filters.
    predicted = D.predict_shadow(design, truth)
    @test predicted ≈ D.predict_shadow(design, reverse(truth; dims=1)) atol=1e-13
    @test predicted ≈ D.predict_observations(scene(truth), data) atol=1e-12
    @test predicted[7] < predicted[8]
    @test D.predict_shadow(design, zero(truth)) ≈ design.baseline
    @test FD.derivative(a -> sum(D.predict_shadow(design, a .* truth)), 1.) ≈
          FD.derivative(a -> sum(D.predict_observations(scene(a .* truth), data)), 1.)
    @test_throws DimensionMismatch D.predict_shadow(design, transpose(truth))
    @test_throws ArgumentError D.predict_shadow(design, -truth)

    gray = D.GrayMaterial(extinction=1.8)
    opacity = -expm1.(-1.8 .* truth)
    @test design.baseline - design.matrix * vec(opacity) ≈
        D.predict_observations(scene(truth; material=gray), data) atol=1e-12
    for j in eachindex(truth)
        one_pixel = zero(truth)
        one_pixel[j] = 1000.
        @test design.matrix[:, j] ≈ design.baseline -
              D.predict_observations(scene(one_pixel), data) atol=1e-12
    end
    hidden = D.shadow_design(scene(truth; path=D.StaticMotion(z=-2.)), data, :screen)
    @test !any(hidden.covered)
    @test D.predict_shadow(hidden, truth) ≈ ones(14)
    @test_throws ArgumentError D.sart(hidden; band="red")
    transparent = D.shadow_design(scene(truth; material=D.GrayMaterial(extinction=0.)), data, :screen)
    @test all(transparent.covered) && !any(transparent.sensitive)
    @test D.predict_shadow(transparent, truth) ≈ transparent.baseline
    @test_throws ArgumentError D.shadow_model(transparent; median_column=1.)
    @test_throws KeyError D.shadow_design(scene(truth), data, :absent)
end

@testset "Saturated eclipse and incomplete coverage" begin
    # A completely covered star still has finite log flux at optical depth 100.
    # Subtracting the blocked fraction from unity would lose this signal.
    cal = D.PhotometricCalibration(Dict("red"=>red); baseline_values=Dict("red"=>12.))
    data = observations([0.]; value_kind=:magnitude, cal)
    field = D.PixelatedDensity(zeros(3, 1); x_extent=4., y_extent=4.)
    screen = D.SceneMedium(:screen, field, D.GrayMaterial(); motion)
    design = D.shadow_design(D.PhysicalScene((star,), (screen,)), data, :screen)
    @test design.sensitive == reshape([false,true,false],3,1)
    mag(x) = only(D.predict_shadow(design, fill(x,3,1)))
    @test mag(100.) ≈ 12. + 250. / log(10.)
    @test FD.derivative(mag, 100.) ≈ 2.5 / log(10.)
    @test isfinite(mag(1.e4))
    @test FD.derivative(mag, 1.e4) == 0.

    absolute = D.PhotometricCalibration(Dict("red"=>red);
        calibration_modes=Dict("red"=>:magnitude_zero_point),
        magnitude_zero_point_fluxes=Dict("red"=>10.), scale_values=Dict("red"=>2.))
    zero_point = observations([0.]; value_kind=:magnitude, cal=absolute)
    d = D.shadow_design(D.PhysicalScene((star,), (screen,)), zero_point, :screen)
    @test only(D.predict_shadow(d, fill(1.e4,3,1))) ≈ -2.5 * log10(floatmin(Float64) / 10.)
end

@testset "Shadow photometry with fixed foreground and variable emission" begin
    ld = D.TabulatedLimbDarkening([380., 760.], [0., 0.4, 1.], [0.2 0.6 1.; 0.6 0.9 1.])
    source = D.SceneBody(:source; shape=D.Sphere(1.),
        emitter=D.StellarPhotosphere(D.StarParams(limb_darkening=ld);
            spectrum=D.BlackbodySourceSpectrum(temperature=5000.),
            variability=D.AccretionVariability(continuum_intensity=0.1, continuum_log_amplitude=0.2)))
    body = D.SceneBody(:second; shape=D.Sphere(0.2), emitter=D.UniformEmitter(radius=0.2),
        motion=D.StaticMotion(x=0.15, z=3.))
    veil = D.SceneMedium(:veil, D.AsymmetricGaussianDensity(), D.GrayMaterial();
        motion=D.StaticMotion(z=1.5))
    tilt = D.LinearMotion(position=(0., 0.1, 2.), velocity=(1., 0., 0.),
                          orientation=D.axis_angle_orientation((1.,0.,0.), 0.32))
    build(v) = scene(v; bodies=(source,body), others=(veil,), path=tilt,
                      gravity=D.GravityConstraint(outer_radius=1.2))
    cal = D.PhotometricCalibration(Dict("blue"=>blue, "red"=>red, "zero"=>blue),
        reference_scene_fluxes=Dict("red"=>1.3), scale_values=Dict("blue"=>0.4, "zero"=>3.),
        calibration_modes=Dict("zero"=>:magnitude_zero_point), baseline_values=Dict("red"=>11.),
        magnitude_zero_point_fluxes=Dict("zero"=>10.), time_unit_seconds=3600.)
    data = observations([-0.75,-0.2,0.1,0.9,1.3]; band=["blue","red","zero","red","blue"],
        value_kind=[:relative_flux,:magnitude,:magnitude,:relative_flux,:absolute_flux],
        exposure_seconds=[0.,800.,350.,0.,500.], cal)
    design = D.shadow_design(build(truth), data, "screen")
    for v in (truth, zero(truth), 4 .* truth)
        @test D.predict_shadow(design, v) ≈ D.predict_observations(build(v), data) atol=1e-12
    end
    @test_throws ArgumentError D.sart(design; band="red")
    @test_throws ArgumentError D.shadow_design(build(truth), data, :veil)
    @test_throws ArgumentError D.shadow_design(scene(truth; temperature=300., emission_scale=1.), data, :screen)
    @test_throws ArgumentError D.shadow_design(scene(truth; temperature=300., sublimation=1200.), data, :screen)
    @test_throws ArgumentError D.shadow_design(scene(truth;
        config=D.RenderSettings(include_single_scattering=true)), data, :screen)
end

@testset "Weighted SART and neighbor penalty" begin
    # Two pixels and three overlapping samples. Row four is out of transit.
    A = [0.1 0.; 0.1 0.1; 0. 0.1; 0. 0.]
    flux = [0.9, 0.85, 0.95, 0.99]
    fit = D.sart(A, flux, fill(0.01,4); tol=1e-11)
    @test fit.converged && fit.iterations < 100
    @test fit.opacity ≈ [1. 0.5] atol=1e-9
    @test fit.predicted ≈ [0.9, 0.85, 0.95, 1.] atol=1e-10
    @test fit.chi2 ≈ 1.
    @test !D.sart(A, flux, ones(4); maxiter=1).converged
    @test D.sart(ones(2,1), [0.9,0.5], [1.,2.]).opacity[1] ≈ 0.18
    @test D.sart(ones(2,1), [0.9,0.5], [1.,1.]).opacity[1] ≈ 0.3
    @test D.sart([1. 0.; 0. 1.], [-0.2,1.2], ones(2)).opacity == [1. 0.]

    # The exact penalized solution for an identity response and one edge.
    initial = fill(0.5,1,3)
    smooth = D.sart([1. 0. 0.; 0. 1. 0.], [1.,0.], ones(2);
                    smoothness=0.5, initial, tol=1e-10)
    @test smooth.opacity ≈ [0.25 0.75 0.] atol=1e-8
    @test smooth.covered == [true true false]
    @test initial == fill(0.5,1,3)
    @test length(D._shadow_edges(trues(2,3))) == 7
    @test_throws ArgumentError D.sart(zeros(3,1), ones(3), ones(3))
    @test_throws ArgumentError D.sart(A, flux, zeros(4))
    @test_throws ArgumentError D.sart(-A, flux, ones(4))
    @test_throws ArgumentError D.sart(A, flux, ones(4); initial=[0. -1.])
    @test_throws ArgumentError D.sart(A, flux, ones(4); smoothness=-1.)
    @test_throws ArgumentError D.sart(A, flux, ones(4); relaxation=2.)
    @test_throws DimensionMismatch D.sart(A, flux, ones(4); shape=(2,3))
    @test_throws DimensionMismatch D.sart(A, flux, ones(3))
end

@testset "Synthetic recovery and band selection" begin
    times = repeat(collect(-2.4:0.2:2.4); inner=2)
    bands = repeat(["red","blue"], length(times) ÷ 2)
    columns = [0.04 0.61 0.18]
    data(y=ones(length(times))) = observations(times; band=bands, values=y)
    y = D.predict_observations(scene(columns), data())
    design = D.shadow_design(scene(zero(columns)), data(y), :screen)
    @test_throws ArgumentError D.sart(design)
    @test_throws ArgumentError D.sart(design; band="other")
    @test_throws ArgumentError D.sart(design; band="red", shape=(3,1))
    red_fit = D.sart(design; band="red", tol=1e-11)
    @test red_fit.indices == collect(1:2:length(times))
    @test red_fit.converged
    @test red_fit.opacity ≈ -expm1.(-D.extinction_opacity(dust, 750.) .* columns) atol=1e-8
    @test red_fit.predicted ≈ y[red_fit.indices] atol=1e-9
    upper = observations([0.]; censoring=:upper)
    @test_throws ArgumentError D.sart(D.shadow_design(scene(columns), upper, :screen))
end

@testset "Spatial prior, shared multiband posterior and censored data" begin
    design = D.shadow_design(scene(truth), observations([0.]), :screen)
    opts = (; median_column=0.25, log_std=0.7, correlation_length=0.6)
    spec = D._shadow_spec(design; opts...)
    logcols(v) = vec(log.(D._shadow_columns(spec, v)))
    J = FD.jacobian(logcols, zeros(6))
    covariance = J * transpose(J)
    @test logcols(zeros(6)) ≈ fill(log(0.25),6)
    @test covariance[6,6] ≈ 0.7^2
    @test covariance[1,2] ≈ 0.7^2 * exp(-0.8/0.6)
    @test covariance[1,6] ≈ 0.7^2 * exp(-2.8/0.6)
    @test_throws ArgumentError D.shadow_model(design; median_column=0.)
    @test_throws ArgumentError D.shadow_model(design; median_column=1., log_std=-1.)
    @test_throws ArgumentError D.shadow_model(design; median_column=1., correlation_length=-1.)

    times = repeat(collect(-1.5:0.5:1.5); inner=2)
    bands = repeat(["red","blue"], 7)
    cal = D.PhotometricCalibration(Dict("red"=>red, "blue"=>blue);
        baseline_values=Dict("red"=>12.), censoring_uncertainties=Dict("blue"=>0.03))
    data(y) = observations(times; band=bands, values=y, cal, error=0.03,
                           value_kind=repeat([:magnitude,:relative_flux],7))
    columns = [0.23 0.6]
    y = D.predict_observations(scene(columns), data(ones(14)))
    measured = data(y)
    measured.observations.censoring[end] = :upper
    measured.observations.upper_bound[end] = y[end]
    measured.observations.uncertainty[end] = NaN
    d = D.shadow_design(scene(zero(columns)), measured, :screen)
    fit = D.fit_shadow(d; opts..., n_samples=12, n_adapt=12, n_chains=2, max_depth=4,
                       progress=false, n_predictive_draws=4, rng=MersenneTwister(371))
    @test size(fit.column_maps) == (1,2,24)
    @test fit.column_maps[1,2,:] == fit.samples[!, Symbol("column[1,2]")]
    @test all(isfinite, fit.column_maps) && all(>(0), fit.column_maps)
    @test fit.column_intervals.median[1,1] == median(fit.column_maps[1,1,:])
    @test fit.sensitive == d.sensitive
    @test fit.render_settings === settings
    for (i, row) in enumerate(fit.predictive_draw_indices)
        physical = scene(fit.column_maps[:,:,row])
        @test fit.predictive_fluxes[i,:] ≈ D.predict_observations(physical, measured) atol=1e-11
    end
    @test fit.pointwise_loglikelihood ≈ D.scene_loglikelihood_draws(measured,fit.predictive_fluxes)
    full = D.scene_pointwise_loglikelihoods(fit)
    @test size(full) == (12,2,14)
    @test all(isfinite, full)
    @test all(full[:,:,end] .<= 0.)
    for k in CartesianIndices(fit.chain_rows)
        model = D.predict_shadow(d,fit.column_maps[:,:,fit.chain_rows[k]])
        @test full[k,:] ≈ vec(D.scene_loglikelihood_draws(measured,reshape(model,1,:)))
    end
end

end
