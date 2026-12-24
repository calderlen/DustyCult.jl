import DustyCult
import MCMCDiagnosticTools, PosteriorStats
using DataFrames, Distributions, ForwardDiff, Random, Test
using Statistics: mean

const star = DustyCult.SceneBody(:star; shape=DustyCult.Sphere(1.0),
    emitter=DustyCult.StellarPhotosphere(DustyCult.StarParams(
        limb_darkening=DustyCult.QuadraticLimbDarkening(u1=0.3, u2=0.2))))
const optical = DustyCult.Bandpass("g", [450., 500., 620.], [0.5, 1., 0.2])

function cloud_scene(peak; scatter=false, thermal=false, multiple=false)
    field = DustyCult.AsymmetricGaussianDensity(peak_column=peak, sigma_positive=0.4,
        sigma_negative=0.8, sigma_cross=0.35, angle=0.2)
    material = DustyCult.PowerLawMaterial(extinction_reference=2., albedo=0.25,
        absorption_index=1.2, asymmetry=0.3)
    motion = DustyCult.LinearMotion(position=(0.1, 0.2, 1.5), velocity=(0.25, 0., 0.))
    settings = DustyCult.RenderSettings(source_grid_points=9, material_grid_points=7,
        material_emission_extent=1.4, include_single_scattering=scatter,
        include_thermal_emission=thermal)
    cloud = DustyCult.SceneMedium(:dust, field, material;
        motion, temperature=1200., emission_scale=0.3)
    multiple || return DustyCult.PhysicalScene((star,), (cloud,); settings)
    front = DustyCult.SceneMedium(:front, field, DustyCult.GrayMaterial(0.3, 0.4);
        motion=DustyCult.StaticMotion(z=2.))
    back = DustyCult.SceneMedium(:back, field, DustyCult.GrayMaterial(3., 1.);
        motion=DustyCult.StaticMotion(z=-1.))
    body = DustyCult.SceneBody(:planet; shape=DustyCult.Sphere(0.3),
        motion=DustyCult.StaticMotion(x=0.5, z=3.))
    DustyCult.PhysicalScene((star, body), (front, back, cloud); settings)
end

@testset "Physics" begin
    # Reference fluxes and peak-column derivatives with disk-mean I0 = 1.
    for (multiple, scatter, thermal, flux, derivative) in (
        (false, false, false, 2.0992474933460126, -1.2228538359236596),
        (true,  true,  false, 1.7593396735910587, -1.0892614061366641),
        (true,  false, true,  1.8761466940958107, -0.975343287252276),
        (true,  true,  true,  1.9321701283489015, -0.9416036218848889),
    )
        f(x) = DustyCult.scene_band_flux(cloud_scene(x; multiple, scatter, thermal), 0.3, optical)
        @test f(0.7) ≈ flux rtol=1e-12
        @test ForwardDiff.derivative(f, 0.7) ≈ derivative rtol=1e-12
    end

    # A rotated tail and its Cartesian trajectory must give the same column.
    density(field) = DustyCult.projected_column_density(field, 0.1, 0.05, 0.5)
    s, c = sincos(0.7)
    for d in (-1, 1)
        tail = DustyCult.BallisticStream(position_angle=0.7, launch_velocity_x=0.5d,
            acceleration_x=0.5d, acceleration_y=0.3, maximum_cohort_age=2., age_samples=40)
        stream = DustyCult.BallisticStream(launch_velocity_x=0.5d*c, launch_velocity_y=0.5d*s,
            acceleration_x=0.5d*c-0.3s, acceleration_y=0.5d*s+0.3c,
            maximum_cohort_age=2., age_samples=40)
        @test density(tail) ≈ density(stream)
    end
    flow = DustyCult.BallisticStream(dust_growth_timescale=0.1, age_samples=40)
    @test DustyCult.projected_column_density(flow, 0., 0., -1.) == 0
    @test 0 < density(flow) < density(DustyCult.BallisticStream(age_samples=40))

    # Composed fields use local coordinates and time. Thermal emission can depend on the scene.
    bounded = DustyCult.BoundedDensity(flow; semi_major_axis=1.)
    field = DustyCult.CompositeDensity((bounded, flow); weights=(1., 2.))
    @test DustyCult.projected_column_density(field, 0.1, 0.05) == 0
    column = 3 * density(flow)
    @test density(field) ≈ column
    medium = DustyCult.SceneMedium(:flow, field, DustyCult.GrayMaterial(extinction=2., albedo=0.25);
        temperature=1200., emission_scale=(t, state) -> state.scale * t)
    ray = DustyCult.medium_interaction(medium, 0.1, 0.05, 550., 0.5, (; scale=4.))
    @test ray.transmission ≈ exp(-2 * column)
    @test ray.thermal_weight ≈ 2 * (1 - exp(-1.5 * column))
end

@testset "Generalized Gaussian and finite curtain" begin
    column = DustyCult.projected_column_density
    cloud(p) = DustyCult.AsymmetricGaussianDensity(3., 0.5, 1., 0.25, 0., p)
    old_cloud = DustyCult.AsymmetricGaussianDensity(3., 0.5, 1., 0.25, 0.)
    @test column(old_cloud, -0.5, 0.5) == column(cloud(2), -0.5, 0.5)
    @test column(cloud(1), -0.5, 0.5) ≈ 3exp(-0.5 * (0.5 + 2))
    @test column(cloud(3.5), 0.25, -0.5) ≈ 3exp(-0.5 * (0.5^3.5 + 2^3.5))
    @test column(cloud(4), 0.25, 0.) > column(cloud(2), 0.25, 0.)
    @test ForwardDiff.derivative(p -> column(cloud(p), 0., 0.), 1.5) == 0
    @test ForwardDiff.derivative(p -> column(cloud(p), 1., 0.), 2.) ≈ -6exp(-2) * log(2)
    @test_throws ArgumentError cloud(0)
    @test_throws ArgumentError cloud(Inf)

    curtain(angle) = DustyCult.FiniteDustCurtainDensity(column=2., ingress_position=-1.,
        egress_position=2., ingress_softness=0.1, egress_softness=0.5, angle=angle)
    for x in (-2., -1., 0., 1.5, 2., 3.)
        expected = 2 / ((1 + exp((-1 - x) / 0.1)) * (1 + exp((x - 2) / 0.5)))
        @test column(curtain(0.), x, 0.7) ≈ expected
        @test column(curtain(pi / 2), 0.7, x) ≈ expected
    end
    @test column(curtain(0.), -1e6, 0.) == column(curtain(0.), 1e6, 0.) == 0
    @test isfinite(ForwardDiff.derivative(a -> column(curtain(a), -0.8, 0.2), 0.))
    @test_throws ArgumentError DustyCult.FiniteDustCurtainDensity(ingress_position=0.5)
    @test_throws ArgumentError DustyCult.FiniteDustCurtainDensity(egress_softness=0.)
    @test_throws ArgumentError DustyCult.FiniteDustCurtainDensity(ingress_softness=-1.)
    @test_throws ArgumentError DustyCult.FiniteDustCurtainDensity(column=-1.)

    # After a quarter turn, the normal coordinate is y and the bend is x²/2.
    bend = (; curvature=0.5, rotation_rate=pi/2, reference_time=1.)
    enter = DustyCult.FiniteDustCurtainDensity(; bend..., ingress_position=0., egress_position=nothing)
    leave = DustyCult.FiniteDustCurtainDensity(; bend..., ingress_position=nothing, egress_position=0.)
    both = DustyCult.FiniteDustCurtainDensity(; bend..., ingress_position=0., egress_position=1.)
    @test column(enter, 1., 0.5, 2.) ≈ 0.5
    @test column(leave, 1., 0.6, 2.) ≈ 1 / (1 + exp(2))
    @test column(enter, 1., 0.6, 2.) + column(leave, 1., 0.6, 2.) ≈ 1
    @test column(both, 1., 1.5, 2.) ≈ 0.5 / (1 + exp(-20))
    @test_throws ArgumentError DustyCult.FiniteDustCurtainDensity(ingress_position=nothing, egress_position=nothing)
    @test_throws ArgumentError DustyCult.FiniteDustCurtainDensity(curvature=Inf)
end

@testset "Disk profiles" begin
    column = DustyCult.projected_column_density
    disk = DustyCult.FiniteDiskDensity
    geometry = (; axis_ratio=0.5, angle=pi/2, edge_softness=0.04)
    uniform = disk(; geometry..., radius=2., column=3.)
    single = disk([2.], [3.]; geometry...)
    rings = disk((0.5, 1., 2.), (3., 0., 2.); geometry...)
    core(p) = disk(; geometry..., column=3., radius=2., core_radius=0.5, slope=p)
    for r in (0., 0.5, 0.75, 1., 1.5, 2., 2.5)
        inside(R) = 1 / (1 + exp((r-R) / 0.04))
        @test column(uniform, r/2, 0.) ≈ 3inside(2.)
        @test column(single, r/2, 0.) ≈ column(uniform, r/2, 0.)
        @test column(core(2.), r/2, 0.) ≈ 3inside(2.) / (1 + (r/0.5)^2)
        @test column(rings, r/2, 0.) ≈ 3inside(0.5) + 2(1-inside(1.)) * inside(2.)
    end
    @test ForwardDiff.derivative(p -> column(core(p), 0.25, 0.), 2.) ≈ -0.5log(2) * column(core(2.), 0.25, 0.)
    @test_throws ArgumentError disk([], [])
    @test_throws ArgumentError disk(1., 2.)
    @test_throws ArgumentError disk([1.,2.], [1.])
    @test_throws ArgumentError disk([1.,1.], [1.,2.])
    @test_throws ArgumentError disk((1.,), (-1.,))
    @test_throws ArgumentError disk(radius=1., core_radius=0.2)
    @test_throws ArgumentError disk(radius=1., core_radius=1., slope=2.)
    @test_throws ArgumentError disk([1.,2.], [1.,2.]; core_radius=0.2, slope=2.)
end

@testset "Shared debris parameters" begin
    common = (; initial_column=2., initial_width=0.2, expansion_speed=0.1, formation_time=1., lifetime=2.)
    velocities = ((0.4, -0.1), (-0.1, 0.2))
    debris = DustyCult.CollisionDebris(; common..., velocities, background_column=0.1)
    clumps = [DustyCult.DebrisClump(; common..., velocity_x=vx, velocity_y=vy) for (vx,vy) in velocities]
    separate = DustyCult.CollisionDebris(clumps; background_column=0.1)
    column = DustyCult.projected_column_density
    @test column(debris, 0., 0., 0.5) == 0.1
    @test column(debris, 0., 0., 1.) ≈ 4.1
    @test column(debris, 0.4, -0.1, 2.) ≈ column(separate, 0.4, -0.1, 2.)
    @test_throws ArgumentError DustyCult.CollisionDebris(velocities=())
    @test_throws ArgumentError DustyCult.CollisionDebris(velocities=[(1., 0., 0.)])
    @test_throws ArgumentError DustyCult.CollisionDebris(; velocities, velocity_x=1.)
end

@testset "Dust injection history" begin
    column = DustyCult.projected_column_density
    @test_throws ArgumentError DustyCult.BallisticStream(dust_growth_timescale=0.)
    @test_throws ArgumentError DustyCult.BallisticStream(position_angle=NaN)
    for params in ((;), (; position_angle=0.2, launch_velocity_x=-0.5, acceleration_y=0.3),
                   (; dust_growth_timescale=0.1))
        model = (; kwargs...) -> DustyCult.BallisticStream(; params..., kwargs...)
        constant = model(column_production_rate=1.75)
        timed = model(column_production_rate=t -> 1.75)
        @test column(constant, 0.1, 0., 0.8) == column(timed, 0.1, 0., 0.8)
        # A short production window must be resolved even with only two age nodes.
        pulse = model(column_production_rate=t -> (2.0 < t < 2.001 ? 1. : error("outside window")),
            production_start_time=2., production_end_time=2.001, maximum_cohort_age=1.,
            cohort_width=1., age_samples=2)
        @test column(pulse, 0., 0., 2.) == 0
        @test column(pulse, 0., 0., 2.5) > 0
        @test column(pulse, 0., 0., 3.002) == 0
        @test_throws ArgumentError model(production_end_time=0.)
        @test_throws ArgumentError model(production_end_time=Inf)
        @test_throws ArgumentError model(column_production_rate=-0.1)
        @test_throws ArgumentError model(column_production_rate=:invalid)
        for invalid in (-1., NaN, "rate")
            @test_throws ArgumentError column(model(column_production_rate=t -> invalid), 0., 0., 0.5)
        end
    end

    # At t=4 the surviving ages span [1, 2]. The stationary source contributes
    # the integral of (4 - age) * exp(-age) times the unit Gaussian at its center.
    function injected(amplitude, stop)
        stream = DustyCult.BallisticStream(column_production_rate=t -> amplitude * t,
            launch_velocity_x=0., cohort_width=1., production_start_time=1.,
            production_end_time=stop, maximum_cohort_age=2., age_samples=1024)
        2pi * column(stream, 0., 0., 4.)
    end
    expected = 2exp(-1) - exp(-2)
    @test injected(1., 3.) ≈ expected rtol=1e-6
    @test ForwardDiff.derivative(a -> injected(a, 3.), 1.) ≈ expected rtol=1e-6
    @test ForwardDiff.derivative(t -> injected(1., t), 3.) ≈ 3exp(-1) rtol=1e-6

    # After shutoff, formation still depends on age. With both time constants
    # equal to one, integrate exp(-age) - exp(-2age) from age 1 to age 2.
    function formed(growth)
        flow = DustyCult.BallisticStream(launch_velocity_x=0., cohort_width=1.,
            production_end_time=1., maximum_cohort_age=2., age_samples=1024,
            dust_growth_timescale=growth)
        2pi * column(flow, 0., 0., 2.)
    end
    @test formed(1.) ≈ exp(-1) - 1.5exp(-2) + 0.5exp(-4) rtol=1e-6
    @test ForwardDiff.derivative(formed, 1.) ≈ 1.25exp(-4) - 0.75exp(-2) rtol=1e-6
end

@testset "Limb darkening" begin
    uniform = DustyCult.QuadraticLimbDarkening()
    quadratic = DustyCult.QuadraticLimbDarkening(u1=0.3, u2=0.2)
    @test DustyCult.StarParams().limb_darkening == uniform
    @test DustyCult.limb_darkening(uniform, 0.0) == 1
    @test DustyCult.limb_darkening(quadratic, 1.0) ≈ 1 / (1 - 0.3/3 - 0.2/6)
    @test DustyCult.limb_darkening(quadratic, 0.0, 400.) ≈
        0.5 * DustyCult.limb_darkening(quadratic, 1.0, 800.)
    for (u1, u2) in ((-0.1, 0.), (0.7, 0.4), (0.2, -0.3), (NaN, 0.))
        @test_throws ArgumentError DustyCult.QuadraticLimbDarkening(; u1, u2)
    end

    # The first profile is proportional to mu, the second is uniform.
    # The third rises linearly to mu=0.5 and stays flat (disk mean 11/12).
    wave = [400., 600., 900.]
    mu = [0., 0.25, 0.5, 1.]
    values = [0. 0.5 1. 2.; 7. 7. 7. 7.; 0. 0.5 1. 1.]
    table = DustyCult.TabulatedLimbDarkening(wave, mu, values)
    @test values[1, end] == 2.
    @test DustyCult.limb_darkening(table, 0., 400.) == 0
    @test DustyCult.limb_darkening(table, 1., 400.) ≈ 1.5
    @test DustyCult.limb_darkening(table, 0.4, 500.) ≈ (1.5 * 0.4 + 1)/2
    @test DustyCult.limb_darkening(table, 1., 900.) ≈ 12/11
    @test DustyCult.limb_darkening(table, 0.25, 900.) ≈ 6/11
    @test ForwardDiff.derivative(w -> DustyCult.limb_darkening(table, 1., w), 500.) ≈ -0.5/200
    @test ForwardDiff.derivative(m -> DustyCult.limb_darkening(table, m, 500.), 0.4) ≈ 0.75
    @test_throws ArgumentError DustyCult.limb_darkening(table, 0.5)
    @test_throws ArgumentError DustyCult.limb_darkening(table, 0.5, 399.)
    @test_throws ArgumentError DustyCult.limb_darkening(table, 0.5, 901.)
    @test_throws ArgumentError DustyCult.TabulatedLimbDarkening(wave, mu, values')
    @test_throws ArgumentError DustyCult.TabulatedLimbDarkening(reverse(wave), mu, values)
    @test_throws ArgumentError DustyCult.TabulatedLimbDarkening(wave, [0., 0.5, 0.5, 1.], values)
    @test_throws ArgumentError DustyCult.TabulatedLimbDarkening(wave, [0.1, 0.3, 0.4, 1.], values)
    for bad in (0., -1., Inf, NaN)
        invalid = copy(values)
        invalid[2, :] .= bad
        @test_throws ArgumentError DustyCult.TabulatedLimbDarkening(wave, mu, invalid)
    end

    # On this grid an opaque body covers exactly the central sample.
    spectrum = DustyCult.TabulatedSourceSpectrum(wave, [2., 1., 3.])
    settings = DustyCult.RenderSettings(source_grid_points=9, body_edge_softness=0.)
    occulter = DustyCult.SceneBody(:planet; shape=DustyCult.Sphere(0.1),
        motion=DustyCult.StaticMotion(z=2.))
    function make_scene(ld)
        emitter = DustyCult.StellarPhotosphere(DustyCult.StarParams(limb_darkening=ld); spectrum)
        source = DustyCult.SceneBody(:star; shape=DustyCult.Sphere(1.), emitter)
        DustyCult.PhysicalScene((source, occulter); settings)
    end
    scene = make_scene(table)
    flat = make_scene(uniform)
    params = scene.bodies[1].emitter.star
    @test DustyCult.I(0., 0., params, 400.) ≈ 1.5
    @test DustyCult.I(1.1, 0., params, 400.) == 0.
    @test DustyCult.limb_darkening(0., 0., params, 600.) ≈ 1.
    grid = DustyCult.emitter_grid(scene.bodies[1].emitter; n=9)
    for w in (400., 500., 600., 900.)
        ref = DustyCult.unobscured_scene_monochromatic_flux(flat, 0., w)
        @test DustyCult.unobscured_scene_monochromatic_flux(scene, 0., w) ≈ ref
        @test DustyCult.unobscured_scene_monochromatic_flux(make_scene(quadratic), 0., w) ≈ ref
        @test DustyCult.integrated_monochromatic_flux(scene.bodies[1].emitter, grid, w) ≈ ref
    end
    depth(s, w) = 1 - DustyCult.scene_monochromatic_flux(s, 0., w) /
        DustyCult.unobscured_scene_monochromatic_flux(s, 0., w)
    mu_grid = sqrt.(max.(0., 1 .- grid.x.^2 .- grid.y.^2))
    @test depth(scene, 400.) ≈ 1/sum(mu_grid)
    @test depth(scene, 600.) ≈ 1/count(>(0.), mu_grid)
    @test depth(scene, 400.) > depth(scene, 600.)
    band = DustyCult.Bandpass("test", [400., 600.], ones(2))
    @test 1 - DustyCult.scene_band_flux(scene, 0., band) /
        DustyCult.unobscured_scene_band_flux(scene, 0., band) ≈
        (2 * depth(scene, 400.) + depth(scene, 600.)) / 3
    fitted(u) = depth(make_scene(DustyCult.QuadraticLimbDarkening(u1=u)), 400.)
    @test ForwardDiff.derivative(fitted, 0.3) ≈ (fitted(0.30001) - fitted(0.29999))/2e-5 rtol=1e-6

    # The normalization must retain gravity darkening and exclude any added light.
    gravity = DustyCult.GravityDarkeningParams(rotation_fraction=0.7, polar_temperature=7000.)
    oblate(ld) = DustyCult.StellarPhotosphere(DustyCult.StarParams(
        limb_darkening=ld, gravity_darkening=gravity))
    base = DustyCult.integrated_monochromatic_flux(oblate(uniform), grid, 500.)
    @test DustyCult.integrated_monochromatic_flux(oblate(table), grid, 500.) ≈ base
    @test base < DustyCult.integrated_monochromatic_flux(DustyCult.StellarPhotosphere(params), grid, 500.)
    added = DustyCult.AccretionVariability(continuum_intensity=0.2, continuum_reference_wavelength=400.)
    bright = DustyCult.StellarPhotosphere(params; variability=added)
    @test DustyCult.integrated_monochromatic_flux(bright, grid, 400.) ≈
        1.2 * DustyCult.integrated_monochromatic_flux(DustyCult.StellarPhotosphere(params), grid, 400.)
end

@testset "Emitter grids" begin
    disk = DustyCult.DiskSurfaceEmitter(inner_radius=0.2, outer_radius=2., inner_temperature=800.)
    envelope = DustyCult.EnvelopeEmitter(outer_radius=2., core_radius=0.25, reference_temperature=800.)
    ellipse = DustyCult.UniformEmitter(axis_ratio=0.5, position_angle=0.3)
    for (emitter, n) in ((star.emitter, 101), (ellipse, 101), (DustyCult.PlanetEmitter(), 81),
                         (disk, 151), (envelope, 151))
        @test size(DustyCult.emitter_grid(emitter).x) == (n, n)
        grid = DustyCult.emitter_grid(emitter; n_x=9, n_y=7)
        @test size(grid.weights) == (7, 9)
        @test sum(grid.weights) ≈ 4 * prod(DustyCult.source_extent(emitter))
    end
end

@testset "Gray and thermal source spectra" begin
    gray = DustyCult.source_spectrum(DustyCult.StellarPhotosphere(DustyCult.StarParams()))
    @test gray isa DustyCult.GraySourceSpectrum
    @test DustyCult.spectral_radiance.(Ref(gray), [450., 850.]) == [1., 1.]

    star_spectrum = DustyCult.BlackbodySourceSpectrum(temperature=6000.)
    @test DustyCult.spectral_radiance(star_spectrum, 550.) == 1.
    @test DustyCult.spectral_radiance(star_spectrum, 450.) ≈ 1.0268339038269032
    @test DustyCult.source_temperature(DustyCult.UniformEmitter(spectrum=star_spectrum)) == 6000.
    @test DustyCult.source_temperature(DustyCult.PlanetEmitter()) === nothing

    # At twice the reference wavelength the emissivity factor is 2^(-beta).
    spectrum(beta) = DustyCult.BlackbodySourceSpectrum(
        temperature=800., reference_wavelength=4600., emissivity_index=beta)
    flux(beta) = DustyCult.spectral_radiance(spectrum(beta), 9200.)
    @test DustyCult.spectral_radiance(spectrum(1.5), 4600.) == 1.
    @test flux(1.5) ≈ flux(0.) * 2.0^(-1.5)
    @test ForwardDiff.derivative(flux, 0.) ≈ -log(2.) * flux(0.)
    @test_throws ArgumentError spectrum(NaN)
    @test_throws ArgumentError DustyCult.BlackbodySourceSpectrum(temperature=0.)

    disk = DustyCult.DiskSurfaceEmitter(inner_radius=0.2, outer_radius=1., inner_temperature=800.)
    envelope = DustyCult.EnvelopeEmitter(outer_radius=1., core_radius=0.25, reference_temperature=800.)
    for (emitter, beta) in ((disk, 0.), (envelope, 1.))
        @test DustyCult.source_spectrum(emitter) == spectrum(beta)
        @test DustyCult.source_temperature(emitter) == 800.
    end
end

@testset "Tabulated source spectrum" begin
    wavelengths = [400., 500., 700.]
    fluxes = [1., 3., 0.]
    spectrum = DustyCult.TabulatedSourceSpectrum(wavelengths, fluxes)
    radiance(x) = DustyCult.spectral_radiance(spectrum, x)
    @test radiance.(wavelengths) == fluxes
    @test radiance(450.) == 2.
    @test radiance(600.) == 1.5
    @test ForwardDiff.derivative(radiance, 450.) ≈ 0.02
    @test_throws ArgumentError radiance(399.)
    @test_throws ArgumentError radiance(701.)
    @test_throws ArgumentError DustyCult.TabulatedSourceSpectrum([500.], [1.])
    @test_throws ArgumentError DustyCult.TabulatedSourceSpectrum(wavelengths, [1., 2.])
    for grid in ([0., 500.], [400., Inf], [400., 400.], [500., 400.])
        @test_throws ArgumentError DustyCult.TabulatedSourceSpectrum(grid, ones(2))
    end
    for invalid in (-1., NaN, Inf)
        @test_throws ArgumentError DustyCult.TabulatedSourceSpectrum(wavelengths, [1., invalid, 2.])
    end

    # A uniform dust screen with tau = 500 / wavelength. Photon counts are
    # proportional to wavelength times F_lambda at each of the two filter nodes.
    source = DustyCult.SceneBody(:star; shape=DustyCult.Sphere(1.),
        emitter=DustyCult.StellarPhotosphere(DustyCult.StarParams(); spectrum))
    dust = DustyCult.PowerLawMaterial(reference_wavelength=500., absorption_index=1.)
    screen = DustyCult.SceneMedium(:dust, DustyCult.FiniteDiskDensity(radius=3.), dust;
        motion=DustyCult.StaticMotion(z=2.))
    scene = DustyCult.PhysicalScene((source,), (screen,);
        settings=DustyCult.RenderSettings(source_grid_points=9))
    band = DustyCult.Bandpass("g", [450., 500.], ones(2); response_mode=:photon)
    ratio = DustyCult.scene_band_flux(scene, 0., band) /
        DustyCult.unobscured_scene_band_flux(scene, 0., band)
    @test ratio ≈ (450*2*exp(-500/450) + 500*3*exp(-1)) / (450*2 + 500*3)
end

@testset "Photometry" begin
    red = DustyCult.Bandpass("r", [600., 650., 700.], [0.2, 1., 0.2])
    @test_throws ArgumentError DustyCult.Bandpass("bad", [500., 400.], [1., 1.])
    @test_throws ArgumentError DustyCult.Bandpass("bad", [400., 500.], [1., -0.1])

    obs = DustyCult.ObservationSet([0.3, 0.3], ones(2), fill(0.1, 2); band=["g", "r"])
    @test fieldnames(DustyCult.ObservationSet) == (:time, :value, :uncertainty, :band,
        :exposure_seconds, :value_kind, :censoring, :lower_bound, :upper_bound)
    @test_throws MethodError DustyCult.ObservationSet([0.], [1.], [0.1]; usable=false)
    @test_throws ArgumentError DustyCult.ObservationSet(1:2, [1., missing], [0.1, 0.1])
    @test_throws ArgumentError DustyCult.ObservationSet(1:2, ones(2), [0.1])
    @test_throws ArgumentError DustyCult.ObservationSet(1:2, ones(2), ones(2); band=["g"])
    @test_throws ArgumentError DustyCult.ObservationSet([0.], [1.], [0.1]; exposure_seconds=-1.)
    @test_throws ArgumentError DustyCult.ObservationSet([0.], [1.], [0.1]; censoring=:interval,
        lower_bound=1., upper_bound=1.)
    scene = cloud_scene(0.7; thermal=true)
    passes = Dict("g" => optical, "r" => red)
    expected = [
        DustyCult.scene_band_flux(scene, 0.3, pass) /
        DustyCult.unobscured_scene_band_flux(scene, 0., pass) for pass in (optical, red)
    ]
    calibration = DustyCult.PhotometricCalibration(passes)
    @test DustyCult.predict_observations(scene, obs, calibration) ≈ expected
    @test_throws ArgumentError DustyCult.PhotometricCalibration(Dict())
    @test_throws ArgumentError DustyCult.PhotometricCalibration(Dict("g" => 550.))
    g_only = DustyCult.PhotometricCalibration(Dict("g" => optical))
    @test_throws ArgumentError DustyCult.predict_observations(scene, obs, g_only)

    @test_throws MethodError DustyCult.PhotometricCalibration(passes; source_grid_points=13)
    @test_throws MethodError DustyCult.PhotometricCalibration(passes; exposure_samples=3)
    @test_throws ArgumentError DustyCult.RenderSettings(exposure_samples=0)

    # Relative flux with a separately emitting medium and finite exposures.
    multi = cloud_scene(0.7; multiple=true)
    settings = DustyCult.RenderSettings(source_grid_points=13, material_grid_points=11,
        material_emission_extent=1.6, exposure_samples=3, include_single_scattering=true,
        include_thermal_emission=true)
    resolved = DustyCult.PhysicalScene(multi.bodies, multi.media; settings)
    exposures = DustyCult.ObservationSet([0.3, 0.3, 0.5], ones(3), fill(0.1, 3);
        band="g", exposure_seconds=[0., 300., 600.])
    timed = DustyCult.PhotometricCalibration(passes; time_unit_seconds=600.)
    predictions = DustyCult.predict_observations(resolved, exposures, timed)
    @test predictions ≈ [0.5789845713988014, 0.5785600875628634, 0.577314513648142] rtol=1e-12
    reference = DustyCult.unobscured_scene_band_flux(resolved, 0., optical)
    @test predictions[1] ≈ DustyCult.scene_band_flux(resolved, 0.3, optical) / reference
    @test predictions[3] ≈ sum(DustyCult.scene_band_flux(resolved, t, optical)
        for t in (1/6, 1/2, 5/6)) / (3 * reference)

    # Distinct labels can share a response curve while using different calibrations.
    mixed = DustyCult.ObservationSet(fill(0.3, 3), ones(3), fill(0.1, 3);
        value_kind=[:absolute_flux, :magnitude, :magnitude], band=["direct", "relative", "zero"])
    calibration = DustyCult.PhotometricCalibration(Dict(b => optical for b in mixed.band);
        scale_values=Dict("direct" => 2., "zero" => 2.),
        calibration_modes=Dict("zero" => :magnitude_zero_point),
        magnitude_zero_point_fluxes=Dict("zero" => 10.), baseline_values=Dict("relative" => 9.))
    flux = DustyCult.scene_band_flux(scene, 0.3, optical)
    ref = DustyCult.unobscured_scene_band_flux(scene, 0., optical)
    @test DustyCult.predict_observations(scene, mixed, calibration) ≈
        [2flux, 9 - 2.5log10(flux / ref), -2.5log10(2flux / 10)]
end

@testset "Keplerian motion" begin
    orbit(e) = DustyCult.KeplerOrbit(semi_major_axis=1., total_mass=1., eccentricity=e, inclination=0.)
    position(e, t) = DustyCult.motion_pose(orbit(e), t).position
    # In these units M = t. The old iteration gave r = 1.534 at this phase.
    e, t = 0.995, 0.0411
    E = 0.6159261809494782  # Independent high-precision root of E - e sin(E) = M.
    r = 1 - e * cos(E)
    @test DustyCult.scene_norm(position(e, t)) ≈ r atol=1e-13
    @test position(e, t - 2pi).x ≈ cos(E) - e atol=1e-13
    @test position(e, -t).y ≈ -sqrt(1 - e^2) * sin(E) atol=1e-13
    @test position(0., t).x ≈ cos(t)
    @test ForwardDiff.derivative(x -> position(x, t).x, e) ≈ -1 - sin(E)^2 / r
    for time in (0., t, -t, t + 2pi)
        @test ForwardDiff.derivative(x -> position(e, x).y, time) ≈
            DustyCult.motion_velocity(orbit(e), time).y
    end
end

@testset "Affine parameters and absolute epochs" begin
    jd = 2_460_000.0
    epoch = DustyCult.SceneParameterSpec(:z_t0, :t0, Normal(); transform=:affine, offset=jd, scale=5)
    @test DustyCult.scene_transform_parameter(epoch, -0.25) == jd - 1.25
    @test DustyCult.scene_inverse_transform(epoch, jd - 1.25) == -0.25
    @test ForwardDiff.derivative(x -> DustyCult.scene_transform_parameter(epoch, x), 0.0) == 5
    shift = DustyCult.SceneParameterSpec(:dt, :t, Normal(); transform=:affine, offset=jd)
    @test DustyCult.scene_transform_parameter(shift, 0.5) == jd + 0.5

    # A known draw sets the motion epoch while observations keep their Julian dates.
    obs = DustyCult.ObservationSet(jd .+ [-1.25, 0.5], ones(2), ones(2))
    spec = DustyCult.SceneFitSpec("epoch", [epoch],
        p -> DustyCult.LinearMotion(reference_time=p.t0, velocity=(1., 0., 0.));
        predictor=(motion, data) -> [DustyCult.motion_pose(motion, t).position.x for t in data.time])
    chain = DataFrame("raw_parameter[1]" => [-0.25])
    @test DustyCult.scene_samples_table(chain, spec; scale=:sampled).z_t0 == [-0.25]
    @test DustyCult.scene_samples_table(chain, spec).t0 == [jd - 1.25]
    @test DustyCult.scene_posterior_predictive_fluxes(chain, spec, obs) == [0. 1.75]
    @test obs.time == jd .+ [-1.25, 0.5]

    windows = DustyCult.EventWindowSet([DustyCult.EventWindow("star", "dip", jd - 2, jd + 1)])
    event = DustyCult.HierarchicalEventParameterSpec(:z, :lag, (s, key) -> Normal();
        transform=:affine, offset=1., scale=-2.)
    series = DustyCult.HierarchicalEventSeriesSpec("timing", windows, [epoch], [event],
        (s, events) -> s.t0 + events[("star", "dip")].lag)
    @test DustyCult.build_event_series_from_parameters(series, [-0.25], [0.75]) == jd - 1.75
    draws = DataFrame("shared_raw_parameter[1]" => [-0.25], "event_raw_parameter[1]" => [0.75])
    physical = DustyCult.hierarchical_event_samples_table(draws, series)
    @test physical.shared.t0 == [jd - 1.25]
    @test physical.events.lag == [-0.5]
    @test DustyCult.hierarchical_event_samples_table(draws, series; scale=:sampled).events.z == [0.75]

    for options in ((; offset=Inf), (; offset=NaN), (; scale=0.), (; scale=-Inf), (; scale=NaN))
        @test_throws ArgumentError DustyCult.SceneParameterSpec(:x, :y, Normal();
            transform=:affine, options...)
        @test_throws ArgumentError DustyCult.HierarchicalEventParameterSpec(:x, :y,
            (s, key) -> Normal(); transform=:affine, options...)
    end
    @test_throws ArgumentError DustyCult.SceneParameterSpec(:x, :y, Normal(); offset=jd)
end

@testset "Inference" begin
    # Offset both limits from the model so reversing either inequality fails.
    obs = DustyCult.ObservationSet(1:4, [1.1, 0.8, 0.8, 1.], [0.1, NaN, 0.2, 0.2]; band="g",
        censoring=[:none, :upper, :lower, :interval],
        lower_bound=[NaN, NaN, NaN, 0.9], upper_bound=[NaN, NaN, NaN, 1.1])
    calibration = DustyCult.PhotometricCalibration(Dict("g" => optical);
        censoring_uncertainties=Dict("g" => 0.2))
    data = DustyCult.PhotometricDataset(obs, calibration)
    @test DustyCult.median_baseline_values(obs) == Dict("g" => 1.1)
    combined = DustyCult.concatenate_observations(
        DustyCult.subset_observations(obs, 1:2), DustyCult.subset_observations(obs, 3:4))
    @test isequal(DustyCult.observation_table(combined), DustyCult.observation_table(obs))
    dist = Normal(1., 0.2)
    @test vec(DustyCult.scene_loglikelihood_draws(data, ones(1, 4))) ≈ [
        logpdf(Normal(1., 0.1), 1.1), logcdf(dist, 0.8), logccdf(dist, 0.8),
        log(cdf(dist, 1.1) - cdf(dist, 0.9))]
    @test_throws ArgumentError DustyCult.scene_loglikelihood_draws(obs, ones(1, 4))
    @test_throws ArgumentError DustyCult.ObservationSet([1.], [0.5], [0.])

    for transform in (:log, :softplus, :bounded)
        p = DustyCult.SceneParameterSpec(:x, :y, Normal(); transform, lower=0, upper=2)
        physical = DustyCult.scene_transform_parameter(p, -0.7)
        @test DustyCult.scene_inverse_transform(p, physical) ≈ -0.7
    end

    # Windows select by time, including simultaneous measurements in different bands.
    rows = DustyCult.ObservationSet([0., 1., 1., 2.], [1., 0.9, 0.8, 1.], fill(0.1, 4);
        band=["g", "g", "r", "g"])
    window = DustyCult.EventWindow("a", "1", 0.5, 1.5)
    @test DustyCult.slice_event_window(rows, window).band == ["g", "r"]
    overlapping = DustyCult.EventWindow("a", "2", 1., 2.)
    other_target = DustyCult.EventWindow("b", "2", 1.6, 2.5)
    @test_throws ArgumentError DustyCult.EventWindowSet([window, overlapping])
    @test_throws ArgumentError DustyCult.EventWindowSet([window, other_target])
    windows = DustyCult.EventWindowSet([DustyCult.EventWindow("a", "2", 1.6, 2.5), window])
    @test DustyCult.event_membership(rows, windows) == [nothing, ("a", "1"), ("a", "1"), ("a", "2")]
    shared = DustyCult.SceneParameterSpec(:x, :x, Normal())
    local_params = [
        DustyCult.HierarchicalEventParameterSpec(k, k, (s, key) -> Normal()) for k in (:y, :z)
    ]
    spec = DustyCult.HierarchicalEventSeriesSpec("pair", windows, [shared], local_params,
        (p, e) -> [p.x, e[("a", "1")].y, e[("a", "1")].z, e[("a", "2")].y, e[("a", "2")].z];
        predictor=(scene, obs) -> scene)
    chain = DataFrame("shared_raw_parameter[1]" => [0.])
    for i in 1:4
        chain[!, "event_raw_parameter[$i]"] = [float(i)]
    end
    predictions = DustyCult.event_series_posterior_predictive_fluxes(chain, spec, nothing)
    @test predictions == [0. 1. 2. 3. 4.]

    series = DustyCult.ObservationSet([0., 1., 1., 2., 2.1], zeros(5), ones(5))
    fit = DustyCult.fit_event_series(series, spec; n_samples=24, n_adapt=16, n_chains=2,
        n_predictive_draws=nothing, progress=false, rng=MersenneTwister(7))
    @test fit.diagnostics.parameter == names(fit.samples)
    @test nrow(fit.diagnostics) == 5
    ll = DustyCult.scene_pointwise_loglikelihoods(fit)
    @test size(ll) == (24, 2, 5)
    @test ll[:, :, 5] ≈ logpdf.(Normal(), fit.samples[!, 5][fit.chain_rows])
end

@testset "Chain diagnostics and PSIS-LOO" begin
    # Shuffle the table so both the chain IDs and the iteration numbers matter.
    rng = MersenneTwister(64)
    x = randn(rng, 128, 4) .+ [0. 3. 0. 3.]
    order = randperm(rng, length(x))
    source = DataFrame(iter=repeat(1:128, 4), chain=repeat(1:4; inner=128))[order, :]
    samples = DataFrame(depth=vec(x)[order])
    rows = DustyCult._chain_rows(source)
    @test samples.depth[rows] == x
    d = only(eachrow(DustyCult._parameter_diagnostics(samples, rows)))
    @test d.rhat > 1.3
    @test d.rhat ≈ MCMCDiagnosticTools.rhat(x)
    @test d.ess_bulk ≈ MCMCDiagnosticTools.ess(x; kind=:bulk)
    @test d.ess_tail ≈ MCMCDiagnosticTools.ess(x; kind=:tail)
    @test d.mcse ≈ MCMCDiagnosticTools.mcse(x)

    obs = DustyCult.ObservationSet(1:6, [0.74, 0.83, 0.75, 0.72, 0.80, 0.78], fill(0.1, 6))
    level = DustyCult.SceneParameterSpec(:log_level, :level, Normal(-0.25, 0.2); transform=:log)
    spec = DustyCult.SceneFitSpec("level", [level], p -> p.level;
        predictor=(v, data) -> fill(v, length(data)))
    runfit(n) = DustyCult.fit_scene(obs, spec; n_samples=96, n_adapt=64, n_chains=2,
        n_predictive_draws=n, progress=false, rng=MersenneTwister(271))
    fit, no_plot = runfit(3), runfit(nothing)
    @test fit.samples == no_plot.samples
    @test size(fit.predictive_fluxes) == (3, 6)
    @test isnothing(no_plot.pointwise_loglikelihood)
    @test size(fit.chain_rows) == (96, 2)
    chain = DataFrame(fit.chain)
    for c in 1:2
        indices = fit.chain_rows[:, c]
        @test all(==(c), chain.chain[indices])
        @test issorted(chain.iter[indices])
    end
    values = fit.samples.level[fit.chain_rows]
    @test fit.diagnostics.parameter == ["level"]
    @test only(fit.diagnostics.mcse) ≈ MCMCDiagnosticTools.mcse(values)
    expected = [logpdf(Normal(values[i, c], obs.uncertainty[j]), obs.value[j])
        for i in 1:96, c in 1:2, j in 1:6]
    @test DustyCult.scene_pointwise_loglikelihoods(fit) ≈ expected
    @test DustyCult.scene_pointwise_loglikelihoods(no_plot) ≈ expected
    reference = PosteriorStats.loo(expected)
    scores = DustyCult.compare_scene_fits(Dict("plotted" => fit, "unplotted" => no_plot))
    @test scores.n_draws == [192, 192]
    @test scores.delta_looic == scores.delta_waic == [0., 0.]
    @test scores.elpd_loo[1] ≈ reference.estimates.elpd
    @test scores.elpd_loo_se[1] ≈ reference.estimates.se_elpd
    @test scores.p_loo[1] ≈ reference.estimates.p
    @test scores.pareto_k_max[1] ≈ maximum(reference.pointwise.pareto_shape)
    @test scores.loo_reliable[1] == all(<=(0.7), reference.pointwise.pareto_shape)

    groups = ["b", "a", "b", "a", "b", "a"]
    grouped = DustyCult.scene_grouped_information_criteria(fit, groups)
    @test grouped.labels == ["b", "a"]
    @test size(grouped.log_likelihood) == (96, 2, 2)
    @test grouped.log_likelihood[:, :, 1] ≈ dropdims(sum(expected[:, :, 1:2:end]; dims=3); dims=3)
    @test DustyCult.scene_psis_loo_input(no_plot; groups).log_likelihood == grouped.log_likelihood
    group_loo = PosteriorStats.loo(grouped.log_likelihood)
    @test grouped.per_group.elpd_loo ≈ group_loo.pointwise.elpd
    @test grouped.per_group.pareto_k ≈ group_loo.pointwise.pareto_shape
    @test grouped.summary.grouped_elpd_loo ≈ group_loo.estimates.elpd
    @test_throws ArgumentError DustyCult.scene_grouped_loglikelihoods(fit, groups[1:3])
end

@testset "Model evidence" begin
    obs = DustyCult.ObservationSet([0.], [0.], [1.])
    x = DustyCult.SceneParameterSpec(:x, :x, Normal(0., 0.25))
    centered = DustyCult.SceneFitSpec("base", [x], p -> [p.x]; predictor=(v, _) -> v)
    shifted = DustyCult.SceneFitSpec("base", [x], p -> [p.x + 4]; predictor=(v, _) -> v)
    models = Dict("shifted" => shifted, "centered" => centered)
    result = DustyCult.compare_scene_evidence(obs, models; n_prior_draws=128, rng=MersenneTwister(42))
    table = result.comparison
    @test table.model == ["centered", "shifted"]
    @test table.delta_log_evidence ≈ table.log_evidence .- maximum(table.log_evidence)
    @test sum(table.equal_prior_probability) ≈ 1
    @test table.reliable == [true, false]

    # The same seed and alphabetical evaluation order reproduce the individual estimates.
    rng = MersenneTwister(42)
    for row in eachrow(table)
        single = DustyCult.estimate_scene_log_evidence(obs, models[row.model]; n_prior_draws=128, rng)
        @test result.estimates[row.model].summary.model == row.model
        @test result.estimates[row.model].log_likelihood == single.log_likelihood
        @test row.log_evidence == single.summary.log_evidence
        @test row.log_evidence_se == single.summary.log_evidence_se
        @test row.effective_samples == single.summary.effective_samples
    end
    @test_throws ArgumentError DustyCult.compare_scene_evidence(obs, empty(models))
    @test_throws ArgumentError DustyCult.compare_scene_evidence(obs, Dict(" " => centered))
    @test_throws MethodError DustyCult.compare_scene_evidence(obs, [centered, shifted])
end

@testset "Batch fitting" begin
    # Interleaved dips with a baseline observation outside both windows.
    obs = DustyCult.ObservationSet([1.1, 0.1, 1., 0., 2.], [0.77, 0.71, 0.76, 0.70, 1.],
        fill(0.08, 5))
    first_dip = DustyCult.EventWindow("star", "a", 0., 0.2; left_censored=true)
    second_dip = DustyCult.EventWindow("star", "b", 1., 1.2)
    windows = DustyCult.EventWindowSet([second_dip, first_dip])
    options = (; n_samples=9, n_adapt=5, n_chains=1, max_depth=4, progress=false)
    level = DustyCult.SceneParameterSpec(:level, :level, Normal(0.8, 0.2))
    spec = DustyCult.SceneFitSpec("level", [level], p -> p.level;
        predictor=(value, data) -> fill(value, length(data)))
    build(w, data) = spec

    single = DustyCult.fit_event_windows(obs, windows, build; options..., rng=MersenneTwister(3))
    @test single.windows[1].left_censored
    @test single.fits[("star", "a")].observations.time == [0.1, 0.]
    @test single.fits[("star", "b")].observations.time == [1.1, 1.]

    order = Tuple{String,String}[]
    builder(label) = (w, data) -> begin
        push!(order, (w.event_id, label))
        spec
    end
    builders = Dict("y" => builder("y"), "x" => builder("x"))
    grid = DustyCult.fit_event_model_grid(obs, windows, builders; options..., compare=true,
        n_samples=64, n_adapt=48, n_predictive_draws=3,
        context_selector=obs.time .== 2., rng=MersenneTwister(4))
    @test order == [("a", "x"), ("a", "y"), ("b", "x"), ("b", "y")]
    unscored = DustyCult.fit_event_model_grid(obs, windows, builders; options...,
        n_samples=64, n_adapt=48, n_predictive_draws=nothing,
        context_selector=obs.time .== 2., rng=MersenneTwister(4))
    @test isempty(unscored.comparisons)
    for key in keys(single.fits)
        fits = grid.fits[key]
        @test fits["x"].observations === fits["y"].observations
        @test fits["x"].observations.time == [single.fits[key].observations.time; 2.]
        @test Set(grid.comparisons[key].model) == Set(keys(builders))
        @test grid.comparisons[key].n_draws == [64, 64]
        @test all(unscored.fits[key][label].samples == fits[label].samples for label in keys(builders))
    end

    # Reconstruct each held-out score directly from the indexed posterior samples.
    loo = DustyCult.leave_one_event_out_refits(obs, windows, build; options...,
        rng=MersenneTwister(5), n_predictive_draws=nothing,
        n_held_out_predictive_draws=5, held_out_predictive_rng=MersenneTwister(6))
    @test loo.scores.event_id == ["a", "b"]
    for (score, ids) in zip(eachrow(loo.scores), ([2, 4], [1, 3]))
        key = (score.candidate_id, score.event_id)
        fit = loo.fits[key]
        @test fit.observations.time == obs.time[setdiff(1:5, ids)]
        @test isnothing(fit.predictive_fluxes)
        @test loo.held_out_observation_ids[key] == ids
        draws = loo.held_out_predictive_draw_indices[key]
        @test length(unique(draws)) == 5
        ll = logpdf.(Normal.(fit.samples.level[draws], obs.uncertainty[ids]'), obs.value[ids]')
        @test loo.held_out_loglikelihoods[key] ≈ ll
        @test score.joint_event_log_predictive_density ≈ log(mean(exp.(sum(ll; dims=2))))
        pointwise = log.(mean(exp.(ll); dims=1))
        @test score.summed_pointwise_elpd ≈ sum(pointwise)
        @test score.mean_pointwise_elpd ≈ mean(pointwise)
    end

    # Propagate the original exception and stop before any subsequent model or dip.
    fail(w, data) = error("builder failed")
    empty!(order)
    @test_throws ErrorException DustyCult.fit_event_windows(obs, windows, fail)
    @test_throws ErrorException DustyCult.fit_event_model_grid(obs, windows,
        Dict("a" => fail, "b" => builder("b")))
    @test isempty(order)
    @test_throws ErrorException DustyCult.leave_one_event_out_refits(obs, windows, fail)
    outside = DustyCult.EventWindowSet([DustyCult.EventWindow("star", "empty", 3., 4.)])
    all_rows = DustyCult.EventWindowSet([DustyCult.EventWindow("star", "all", 0., 2.)])
    @test_throws ArgumentError DustyCult.fit_event_windows(obs, outside, fail)
    @test_throws ArgumentError DustyCult.leave_one_event_out_refits(obs, all_rows, fail)
    for option in (:skip, :resume_fits, :on_fit_complete, :continue_on_error)
        @test_throws ArgumentError DustyCult.fit_event_windows(obs, windows, fail; option => true)
    end
end

@testset "Integration" begin
    # One short seeded fit checks that each prediction and likelihood use the same posterior row.
    obs = DustyCult.ObservationSet([0., 0.1, 1., 1.1], [0.7, 0.71, 0.76, 0.77],
        fill(0.05, 4); band="g")
    calibration = DustyCult.PhotometricCalibration(Dict("g" => optical))
    data = DustyCult.PhotometricDataset(obs, calibration)
    peak = DustyCult.SceneParameterSpec(:log_peak, :peak, Normal(-0.5, 0.4); transform=:log)
    spec = DustyCult.SceneFitSpec("cloud", [peak], p -> cloud_scene(p.peak))
    fit = DustyCult.fit_scene(data, spec; n_samples=9, n_adapt=5, n_chains=1, n_predictive_draws=5,
        max_depth=4, progress=false, rng=MersenneTwister(76))
    @test fit.render_settings == cloud_scene(0.7).settings
    @test length(unique(fit.predictive_draw_indices)) == 5
    predictions = stack(fit.predictive_draw_indices; dims=1) do row
        DustyCult.predict_observations(cloud_scene(fit.samples.peak[row]), data)
    end
    @test fit.predictive_fluxes ≈ predictions
    @test fit.pointwise_loglikelihood ≈ logpdf.(Normal.(predictions, obs.uncertainty'), obs.value')

    # A copy should tie in WAIC. Changing a measurement or the response curve invalidates it.
    copied = deepcopy(data)
    other = merge(fit, (; observations=copied))
    @test ismissing(only(fit.diagnostics.rhat))
    @test ismissing(only(fit.diagnostics.ess_bulk))
    scores = DustyCult.compare_scene_fits([fit, other])
    @test scores.delta_waic == [0., 0.]
    @test !any(scores.loo_reliable)  # Too few draws to fit the Pareto tail.
    copied.observations.value[2] += 0.1
    @test_throws ArgumentError DustyCult.compare_scene_fits([fit, other])
    copied.observations.value[2] = obs.value[2]
    copied.calibration.bandpasses["g"].throughput[1] += 0.01
    @test_throws ArgumentError DustyCult.compare_scene_fits([fit, other])
end

include("volumes.jl")
include("dust_physics.jl")
include("grain_physics.jl")
include("shadow_imaging.jl")
include("spectra.jl")
