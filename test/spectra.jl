@testset "Spherical photosphere quadrature" begin
    D = DustyCult
    disk(R) = D.emitter_grid(D.StellarPhotosphere(D.StarParams(; R); quadrature=:polar); n=6)
    r = 1.3
    grid = disk(r)
    @test sum(grid.weights) ≈ π*r^2
    @test sum(grid.x.^2 .* grid.weights) ≈ π*r^4/4
    @test sum(grid.y.^2 .* grid.weights) ≈ π*r^4/4
    @test ForwardDiff.derivative(x -> sum(disk(x).weights), r) ≈ 2π*r
    limb = D.QuadraticLimbDarkening(u1=0.3,u2=0.2)
    e = D.StellarPhotosphere(D.StarParams(R=r,limb_darkening=limb); quadrature=:polar)
    # The quadratic limb law has unit disk mean before any renderer rescaling.
    @test sum(D.I.(grid.x, grid.y, Ref(e.star)) .* grid.weights) ≈ π*r^2
    @test size(D.emitter_grid(star.emitter; n_x=4, n_y=5).x) == (5,4)
    @test_throws ArgumentError D.StellarPhotosphere(D.StarParams(); quadrature=:unknown)
    gravity = D.GravityDarkeningParams(rotation_fraction=0.7, polar_temperature=7000.)
    @test_throws ArgumentError D.StellarPhotosphere(D.StarParams(gravity_darkening=gravity); quadrature=:polar)
end

@testset "Spectrum, detector channels and joint inference" begin
    D = DustyCult
    @test isempty(Test.detect_ambiguities(D; recursive=true))
    grid = optical.wavelengths
    center = 0.3
    build(x) = cloud_scene(x; multiple=true, scatter=true, thermal=true)
    s = build(0.7)
    f(x) = D.scene_spectrum(build(x), center, grid)
    g(x) = [D.scene_monochromatic_flux(build(x), center, w) for w in grid]
    @test f(0.7) ≈ g(0.7) rtol=1e-12
    @test ForwardDiff.derivative(f, 0.7) ≈ ForwardDiff.derivative(g, 0.7)
    @test D.scene_spectrum(s, center, [500.]) ≈ [g(0.7)[2]]
    for mode in (:energy, :photon)
        pass = D.Bandpass("sample", grid, optical.throughput; response_mode=mode)
        @test sum(f(0.7) .* pass.weights) ≈ D.scene_band_flux(s, center, pass)
        widths = [50.,0.5,20.]
        cells = D.Bandpass(grid, optical.throughput; response_mode=mode, bin_widths=widths)
        weights = widths .* optical.throughput .* (mode === :photon ? grid : 1.)
        @test D.scene_band_flux(s, center, cells) ≈ sum(f(0.7) .* weights)/sum(weights)
    end
    @test_throws ArgumentError D.Bandpass(grid, optical.throughput; bin_widths=[0.,1.,2.])
    @test_throws ArgumentError D.Bandpass(grid, optical.throughput; bin_widths=[1.])
    @test_throws ArgumentError D.scene_spectrum(s, center, [500., 400.])
    @test_throws ArgumentError D.scene_spectrum(s, center, Float64[])

    # A signed projection is not a normalized throughput.
    response = [1.2 -0.2 0.; 0. -0.1 0.9]
    C = [0.09 0.03; 0.03 0.04]
    y = response * f(0.7) .+ [0.1, -0.07]
    xp = D.SpectralVisit("xp/1", center, grid, response, y; covariance=C)
    ratio = x -> [x[1]/x[2], x[3]/x[2]]
    lines = D.SpectralVisit("lines/1", center, grid, ratio, [1.,1.]; uncertainty=[0.1,0.2])
    custom = D.SpectralVisit("custom", 0., grid, identity, [1.,2.,3.];
        loglikelihood=(y, p) -> -sum(abs, y - p))
    obs = D.ObservationSet([0.1, 0.5], [0.9,0.8], [0.05,0.02]; band="g",
        censoring=[:none,:upper])
    phot = D.PhotometricDataset(obs, D.PhotometricCalibration(Dict("g"=>optical)))
    data = D.JointDataset(phot, [xp, lines, custom])
    pred = D.predict_observations(s, data)
    @test pred ≈ vcat(D.predict_observations(s, phot), response * f(0.7),
        ratio(f(0.7)), D.scene_spectrum(s, 0., grid))
    @test data.spectral_ranges == [3:4, 5:6, 7:9]
    @test D.scene_observed(data) == vcat(obs.value, y, lines.value, custom.value)
    @test D.scene_times(data) == [0.1, 0.5, center, center, 0.]
    @test D._same_observations(data, deepcopy(data))
    altered = deepcopy(data)
    altered.visits[1].response[1,1] += 0.01
    @test !D._same_observations(data, altered)
    @test !D._same_observations(data, D.JointDataset(phot,[lines,xp,custom]))
    @test D.predict_observations(s, D.scene_subset_observations(data, [2,4])) ≈ pred[[2,5,6]]
    @test D.predict_observations(s, D.JointDataset(nothing, [xp])) ≈ pred[3:4]
    @test D.predict_observations(s, D.JointDataset(phot, D.SpectralVisit[])) ≈ pred[1:2]
    window = D.EventWindow("star","dip",0.2,0.4)
    @test D.event_window_indices(data, window) == [3,4]
    series = D.EventSceneSeries(D.EventWindowSet([window]), Dict(("star","dip")=>s);
        outside_scene=build(0.))
    event_pred = D.predict_observations(series,data)
    @test event_pred[3:6] ≈ pred[3:6]
    @test event_pred[[1,2,7,8,9]] ≈ D.predict_observations(build(0.),data)[[1,2,7,8,9]]
    score = D.scene_loglikelihood_draws(data, pred')
    @test size(score) == (1,5)
    @test score[1,1:2] ≈ vec(D.scene_loglikelihood_draws(phot, pred[1:2]'))
    @test score[1,3] ≈ logpdf(MvNormal(pred[3:4], C), y)
    @test score[1,4] ≈ sum(logpdf.(Normal.(pred[5:6], [0.1,0.2]), lines.value))
    @test score[1,5] ≈ -sum(abs, pred[7:9]-custom.value)
    @test D.scene_loglikelihood_draws(data, pred'; valid_indices=[3,2]) ≈ score[:,[3,2]]
    mask = BitVector([false,true,false,true,false])
    @test D.scene_loglikelihood_draws(data, pred'; valid_indices=mask) ≈ score[:,[2,4]]
    @test D.scene_loglikelihood_draws(phot, pred[1:2]'; valid_indices=mask[1:2]) ≈ score[:,2:2]
    @test D.predict_observations(s, D.scene_subset_observations(data, mask)) ≈ pred[[2,5,6]]
    @test_throws DimensionMismatch D.scene_subset_observations(data, [true])
    upper = D.ObservationSet([0.1], [0.9], [NaN]; band="g", censoring=:upper)
    limit = D.JointDataset(D.PhotometricDataset(upper,phot.calibration), [xp])
    @test D.scene_loglikelihood_draws(limit, pred[2:4]'; valid_indices=[2]) ≈ score[:,3:3]
    spec = D.SceneFitSpec("joint", [D.SceneParameterSpec(:x,:x, Normal())], p -> build(exp(p.x)))
    inputs = D._prepare_fit(data, spec)
    ll(x) = D._scene_score(spec, build(x), data, inputs)
    @test ll(0.7) ≈ sum(score)
    @test ForwardDiff.derivative(ll,0.7) ≈ (ll(0.700001)-ll(0.699999))/2e-6 rtol=1e-6

    @test_throws ArgumentError D.JointDataset(phot, [xp, xp])
    @test_throws ArgumentError D.SpectralVisit(nothing, center, grid, response, y; covariance=C)
    @test_throws ArgumentError D.SpectralVisit("a", center, grid, response, y; uncertainty=[0.,1.])
    @test_throws DimensionMismatch D.SpectralVisit("a", center, grid, response', y; covariance=C)
    @test_throws ArgumentError D.SpectralVisit("a", center, grid, response, y; covariance=[1. 0.; 2. 1.])
    @test_throws ArgumentError D.SpectralVisit("a", center, grid, response, y; uncertainty=y, covariance=C)
    bad = D.SpectralVisit("bad", center, grid, identity, y; covariance=C)
    @test_throws DimensionMismatch D.predict_observations(s, D.JointDataset(nothing, [bad]))
    visit_data(r, density) = D.JointDataset(nothing,
        [D.SpectralVisit("test", center, grid, r, y; loglikelihood=density)])
    typed = (a::Vector, b::Vector) -> -sum(abs2, a-b)
    @test D.scene_loglikelihood_draws(visit_data(response,typed), y') == zeros(1,1)
    for invalid in (NaN, Inf, [0.,0.])
        invalid_data = visit_data(response, (a,b) -> invalid)
        @test_throws ArgumentError D.scene_loglikelihood_draws(invalid_data, y')
    end
    dark = visit_data(x -> throw(D.UndefinedSpectrum("zero continuum")), typed)
    @test_throws D.UndefinedSpectrum D.predict_observations(s, dark)
    @test D._scene_score(spec, s, dark, D._prepare_fit(dark,spec)) == -Inf
    broken = visit_data(x -> [Inf,NaN], typed)
    @test_throws ArgumentError D._scene_score(spec, s, broken, D._prepare_fit(broken,spec))

    averaged = D.PhysicalScene(s.bodies, s.media; settings=D.RenderSettings(
        source_grid_points=9, exposure_samples=3, include_thermal_emission=false))
    expected = sum(D.scene_spectrum(averaged, t, grid) for t in [0.1,0.3,0.5])/3
    visit = D.SpectralVisit("long", center, grid, ratio, lines.value;
        uncertainty=[0.1,0.2], exposure_seconds=6.)
    @test D.predict_observations(averaged, D.JointDataset(nothing, [visit]; time_unit_seconds=10.)) ≈
        ratio(expected)

    # Short test of sampler wiring, including recomputation of uncached draws.
    sample = D.JointDataset(phot, [xp, lines])
    fit = D.fit_scene(sample, spec; n_samples=5, n_adapt=3, n_chains=1, max_depth=2,
        n_predictive_draws=2, progress=false, rng=MersenneTwister(12))
    @test size(fit.predictive_fluxes) == (2,6)
    @test size(D.scene_pointwise_loglikelihoods(fit)) == (5,1,4)
    @test size(D.scene_grouped_loglikelihoods(fit, ["g1","g2","visit","visit"]).log_likelihood) == (5,1,3)
end
