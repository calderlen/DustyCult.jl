module DustPhysicsTests

import DustyCult as D
import ForwardDiff as FD
using Test
using Distributions: Normal
using Random: MersenneTwister

const primary = D.SceneBody(:primary; shape=D.Sphere(0.1),
    emitter=D.StellarPhotosphere(D.StarParams(R=0.1)))
const pair = D.BarycentricKeplerPair(primary_mass=8., secondary_mass=2., semi_major_axis=16.53)
const blue = D.Bandpass("blue", [430.,490.,550.], [0.4,1.,0.6]; response_mode=:photon)
const material = D.PowerLawMaterial(extinction_reference=1.,absorption_index=1.)
const screen = D.FiniteDiskDensity(radius=2., edge_softness=0.01)
const cylinder = D.CylindricalDisk3D(radius=2.,half_height=1.,column=2.)
const heating = D.RadiativeEquilibrium(:primary=>1.)
const threshold = D.equilibrium_temperature(1.,0.5)
const opts = D.RenderSettings(source_grid_points=9, material_grid_points=7,
    material_emission_extent=1.2, volume_samples=64)

function scene(f; bodies=(primary,), settings=opts, kwargs...)
    medium = D.SceneMedium(:dust,f,material; kwargs...)
    D.PhysicalScene(bodies,(medium,);settings)
end
column(sc,x=0.,y=0.,z=-4.,t=0.) = D.scene_column_density(sc,:dust,(x,y,z),t)
flux(sc,t=0.) = D.scene_band_flux(sc,t,blue)
emission(sc) = D.material_thermal_monochromatic_flux(sc,0.,550.)

@testset "Gravity and irradiation scales" begin
    @test D.hill_radius(10.,0.003,1.) ≈ 1
    @test D.hill_radius(10.,0.003,1.; eccentricity=0.3) ≈ 0.7
    @test D.roche_lobe_radius(1.,1.,1.) ≈ 0.49/(0.6+log(2.))
    edges = D.tidal_edges(pair)
    @test edges.primary ≈ 6.694278242375768
    @test edges.secondary ≈ 2.942527755557325
    # Circular, host mass fractions 0.2 and 0.8. Pichardo et al. (2005)
    # Tables 1 and 3 give the computed radii and their ratios to the fit.
    @test 0.162/D.tidal_truncation_radius(1.,2.,8.) ≈ 0.91 atol=0.005
    @test 0.387/D.tidal_truncation_radius(1.,8.,2.) ≈ 0.96 atol=0.005
    @test edges.cavity ≈ 29.48542023371374
    @test D.tidal_edges(16.53,8.,2.,0.35).secondary ≈ edges.secondary*0.65^1.2
    @test D.circumbinary_inner_radius(16.53,2.,8.) ≈ edges.cavity
    @test D.GravityConstraint(pair,:secondary).outer_radius == edges.secondary
    @test D.GravityConstraint(pair,:primary; prescription=:roche).outer_radius ≈
        D.roche_lobe_radius(16.53,8.,2.)
    @test D.GravityConstraint(pair,:secondary; prescription=:hill).outer_radius ≈
        D.hill_radius(16.53,2.,8.)
    @test D.GravityConstraint(pair,:circumbinary).inner_radius == edges.cavity
    @test_throws ArgumentError D.GravityConstraint(pair,:circumbinary; prescription=:hill)
    @test_throws ArgumentError D.tidal_edges(16.53,8.,2.,0.95)
    @test_throws ArgumentError D.tidal_truncation_radius(1.,1e-5,1.)
    @test_throws ArgumentError D.hill_radius(1.,-1.,1.)
    @test_throws ArgumentError D.GravityConstraint(inner_radius=1.,outer_radius=0.9)
    @test_throws ArgumentError D.GravityConstraint(mode=:other)
    @test D.equilibrium_temperature(1.,1.) ≈ 278.3299094
    @test D.equilibrium_temperature([2.,8.],[1.,2.]) ≈ D.equilibrium_temperature(4.,1.)
    @test D.sublimation_radius(1.,threshold) ≈ 0.5
    @test D.sublimation_radius(1.,threshold; q_ratio=4.) ≈ 1.
    @test D.equilibrium_temperature(70000.,D.sublimation_radius(70000.,1500.)) ≈ 1500.
    @test D.dust_survival_fraction(1500.,D.DustSublimation(1500.)) == 0
    @test D.dust_survival_fraction(1500.,D.DustSublimation(1500.;width=50.)) == 0.5
    @test_throws ArgumentError D.DustSublimation(1500.;width=-1.)
    @test_throws ArgumentError D.RadiativeEquilibrium(:primary=>-1.)
    @test_throws ArgumentError D.RadiativeEquilibrium(:primary=>1.,:primary=>2.)
    @test_throws ArgumentError D.RadiativeEquilibrium(:primary=>1.; length_unit_au=0.)
    @test_throws ArgumentError scene(screen; equilibrium=D.RadiativeEquilibrium(:absent=>1.))
    @test_throws ArgumentError scene(cylinder; sublimation=1400.)
    @test_throws ArgumentError scene(cylinder; equilibrium=heating,temperature=1400.)
end

@testset "Optional gravity limits for planes and volumes" begin
    for f in (screen,cylinder)
        base = scene(f; motion=D.StaticMotion(z=2.))
        for mode in (:none,:warn,:truncate,:reject)
            g = D.GravityConstraint(outer_radius=0.5,mode=mode)
            fixture() = scene(f;gravity=g,motion=D.StaticMotion(z=2.))
            sc = mode === :warn ? (@test_logs (:warn,r"outside") fixture()) : fixture()
            report = D.gravity_report(only(sc.media))
            @test report.limits == (0.,0.5)
            @test !report.fits
            if mode === :reject
                @test_throws DomainError flux(sc)
            elseif mode === :truncate
                @test column(sc,0.6) == 0
                @test column(sc,0.2) ≈ column(base,0.2)
            else
                @test column(sc,0.6) == column(base,0.6)
            end
        end
        cavity = scene(f;gravity=D.GravityConstraint(inner_radius=0.4))
        @test column(cavity,0.1) == 0
        @test column(cavity,0.5) ≈ column(base,0.5)
    end
    ellipse = D.FiniteDiskDensity(radius=2.,axis_ratio=0.2)
    sc = scene(ellipse;gravity=D.GravityConstraint(outer_radius=1.))
    @test column(sc,0.,0.21) == 0
    @test column(sc,0.,0.19) > 0
    g = D.GravityConstraint(inner_radius=0.25,outer_radius=0.75,geometry=:spherical)
    @test column(scene(cylinder;gravity=g)) ≈ 1.
    @test column(scene(cylinder;gravity=g),0.,0.,0.) ≈ 0.5
    rotate = D.LinearMotion(orientation=D.axis_angle_orientation((1.,0.,0.),pi/2))
    edge = scene(cylinder;gravity=D.GravityConstraint(inner_radius=0.4,outer_radius=1.5),motion=rotate)
    @test column(edge) ≈ 2*(1.5-0.4)
    @test column(edge,0.,0.,0.) ≈ 1.5-0.4
    rings = D.FiniteDiskDensity([30.,50.],[0.,1.])
    cb = scene(rings; gravity=D.GravityConstraint(pair,:circumbinary;mode=:reject))
    @test D.gravity_report(only(cb.media)).fits
    cloud = D.AsymmetricGaussianDensity()
    @test_throws ArgumentError scene(cloud;gravity=D.GravityConstraint(pair,:secondary;mode=:reject))
    @test column(scene(cloud;gravity=D.GravityConstraint(pair,:secondary;mode=:reject,extent=(0.,1.)))) > 0
end

@testset "Local equilibrium and survival" begin
    for f in (screen,cylinder)
        M = D.StaticMotion(z=0.3)
        base = scene(f; motion=M)
        eq = scene(f; motion=M,equilibrium=heating)
        @test flux(base) == flux(eq)
        @test D.dust_conditions(eq,:dust,(0.4,0.,0.)).temperature ≈ threshold
        hot = scene(f; motion=M, temperature=1550.,sublimation=1500.)
        @test column(hot) == 0.
        @test flux(hot) ≈ D.unobscured_scene_band_flux(hot,0.,blue)
        phase = scene(f; motion=M,temperature=t->1400. + 200t,sublimation=1500.)
        @test column(phase) ≈ column(base)
        @test column(phase,0.,0.,-4.,1.) == 0
        soft = scene(f; motion=M,temperature=1500.,sublimation=D.DustSublimation(1500.;width=20.))
        @test column(soft) ≈ 0.5column(base)
    end
    sc = scene(screen;motion=D.StaticMotion(z=0.3),equilibrium=heating,sublimation=threshold)
    @test column(sc,0.35) == 0
    @test column(sc,0.45) ≈ 1.
    @test D.dust_conditions(sc,:dust,(0.,0.,0.)).survival == 0.
    @test D.dust_conditions(sc,:dust,(0.6,0.,0.)).survival == 1.
    for f in (cylinder,D.UniformSphere3D(radius=1.),
              D.VolumeDensity3D((x,y,z,t)->1.;half_extents=(1.,1.,1.)))
        partial = scene(f;equilibrium=heating,sublimation=threshold)
        @test column(partial) ≈ 1.
        @test column(partial,0.,0.,0.) ≈ 0.5
        @test column(partial,0.,0.,0.75) ≈ 0.25
        @test column(partial,0.,0.,1.2) == 0.
        clipped = scene(f;equilibrium=heating,sublimation=threshold,
            gravity=D.GravityConstraint(outer_radius=0.8,geometry=:spherical))
        @test column(clipped) ≈ 0.6
    end
    # A half-size scene length unit doubles the sublimation distance in scene coordinates.
    unit = D.RadiativeEquilibrium(:primary=>1.;length_unit_au=0.5)
    @test column(scene(cylinder;equilibrium=unit,sublimation=threshold)) ≈ 0. atol=1e-12
    second = D.SceneBody(:secondary;motion=D.LinearMotion(position=(0.,0.,2.),velocity=(1.,0.,0.)))
    binary = D.RadiativeEquilibrium(:primary=>1.,:secondary=>4.)
    two = scene(screen;bodies=(primary,second),equilibrium=binary,motion=D.StaticMotion(z=1.))
    @test D.dust_conditions(two,:dust,(0.,0.,0.)).temperature ≈ D.equilibrium_temperature(5.,1.)
    @test D.dust_conditions(two,:dust,(0.,0.,0.),1.).temperature ≈ D.equilibrium_temperature(3.,1.)
    @test D.dust_conditions(scene(screen;equilibrium=heating),:dust,(0.,0.,0.)).temperature ≈
        D.equilibrium_temperature(1.,0.1)
end

@testset "Shared masks and independent media" begin
    flat = D.RadiativeEquilibrium(:primary=>1.; minimum_distance=20.)
    law = D.DustSublimation(D.equilibrium_temperature(1.,20.); width=10.)
    g = D.GravityConstraint(inner_radius=0.1,outer_radius=0.6)
    mixed = D.CompositeDensity((screen,cylinder);weights=(0.25,2.))
    for field in (D.AsymmetricGaussianDensity(), mixed,
            D.FlaredDisk3D(radius=1.,scale_height=0.2),
            D.WarpedDisk3D(radius=1.,scale_height=0.2,warp_amplitude=0.2),
            D.RingedDisk3D([0.2,0.4,1.],[0.,0.5,1.];half_height=0.2),
            D.GaussianCloud3D(sigma=(0.3,0.4,0.5)),
            D.DustTail3D(length=1.,scale_length=0.3,sigma_y=0.4),
            D.Envelope3D(radius=1.,inner_radius=0.2))
        sc = scene(field;gravity=g,equilibrium=flat,sublimation=law)
        raw = column(scene(field),0.35,0.15)
        @test raw > 0
        @test column(sc,0.35,0.15) ≈ raw/2 rtol=1e-9
        @test column(sc,0.75) == 0
        @test column(sc) == 0
    end
    @test column(scene(cylinder;gravity=g),0.1) == 2.
    off = D.CompositeDensity((screen,D.AsymmetricGaussianDensity());weights=(1.,0.))
    @test D.gravity_report(only(scene(off;gravity=D.GravityConstraint(pair,:secondary;mode=:reject)).media)).fits

    scatter = D.GrayMaterial(0.4,0.6)
    settings = D.RenderSettings(source_grid_points=9,include_single_scattering=true)
    M = D.StaticMotion(z=2.)
    rear = D.SceneMedium(:rear,screen,scatter;motion=M)
    front = D.SceneMedium(:front,cylinder,scatter;motion=M,temperature=1600.,sublimation=1500.)
    both = D.PhysicalScene((primary,),(rear,front);settings)
    @test flux(both) ≈ flux(D.PhysicalScene((primary,),(rear,);settings))
    @test D.medium_column_density(front,0.,0.) ≈ 2.
    @test D.scene_column_density(both,:front,(0.,0.,0.)) == 0
end

@testset "Multiple sublimation fronts on one ray" begin
    # Two point sources at z = ±a. The four crossings solve
    # (z² - a²)² = 2R²(z² + a²), where R is the single-source radius.
    a = 0.5
    bodies = (primary, D.SceneBody(:second; motion=D.StaticMotion(z=2a)))
    eq = D.RadiativeEquilibrium(:primary=>1., :second=>1.)
    low = D.RenderSettings(source_grid_points=5, volume_samples=2)
    disk(R) = scene(cylinder;bodies,settings=low,motion=D.StaticMotion(z=a),
        equilibrium=eq,sublimation=D.equilibrium_temperature(1.,R))
    root(R,sign) = sqrt(max(0.,a^2+R^2+sign*R*sqrt(R^2+4a^2)))
    expected(R) = 2*(1-min(1.,root(R,1))+root(R,-1))
    for R in (0.11,0.2,0.36,0.6)
        @test column(disk(R)) ≈ expected(R) atol=1e-11
    end
    @test column(disk(0.2),0.,0.,a) ≈ expected(0.2)/2
    @test FD.derivative(r->column(disk(r)),0.2) ≈ FD.derivative(expected,0.2) rtol=1e-5
    floor_T = D.equilibrium_temperature(1.,0.1)
    @test column(scene(cylinder; equilibrium=heating,sublimation=floor_T)) ≈ 1.8
    @test column(scene(cylinder; equilibrium=heating,sublimation=floor_T+1)) ≈ 2.
end

@testset "Thermal emission, band integration and gradients" begin
    T = D.equilibrium_temperature(1e4,10.)
    flat = D.RadiativeEquilibrium(:primary=>1e4;minimum_distance=10.,reference_temperature=T)
    motion = D.StaticMotion(z=2.)
    for field in (screen,cylinder)
        old = scene(field;motion,temperature=T,emission_scale=0.2)
        eq = scene(field;motion,equilibrium=flat,emission_scale=0.2)
        @test emission(eq) > 0
        @test emission(eq) ≈ emission(old) rtol=1e-12
        @test flux(eq) ≈ flux(old) rtol=1e-12
        depleted = scene(field;motion,equilibrium=flat,sublimation=T-1,emission_scale=0.2)
        @test emission(depleted) == 0.
        warm(L) = scene(field;motion,equilibrium=D.RadiativeEquilibrium(:primary=>L),
            sublimation=D.DustSublimation(1450.;width=80.), emission_scale=0.2)
        sc = warm(1600.)
        @test emission(sc) > 0
        @test flux(sc) ≈ sum(w*D.scene_monochromatic_flux(sc,0.,λ)
            for (λ,w) in zip(blue.wavelengths,blue.weights)) rtol=1e-12
        gradient = FD.derivative(L -> flux(warm(L)),1600.)
        @test !iszero(gradient)
        @test gradient ≈ (flux(warm(1600.01))-flux(warm(1599.99)))/0.02 rtol=1e-6
    end

    # At zero impact parameter, changing the hot cavity changes both chords.
    col(Tsub) = column(scene(cylinder;equilibrium=heating,sublimation=Tsub))
    @test FD.derivative(col,threshold) ≈ 2/threshold
    limited(r) = column(scene(cylinder;gravity=D.GravityConstraint(outer_radius=r,geometry=:spherical)))
    @test FD.derivative(limited,0.75) ≈ 2
    # A varying temperature needs one depth quadrature per ray across the whole band.
    calls = Ref(0)
    box = D.VolumeDensity3D(; half_extents=(1.,1.,0.2)) do x,y,z,t
        calls[] += 1
        0.5
    end
    sc = scene(box;motion=D.StaticMotion(z=0.5),equilibrium=heating,
        gravity=D.GravityConstraint(outer_radius=0.8),
        sublimation=D.DustSublimation(threshold;width=15.))
    D.scene_monochromatic_flux(sc,0.,550.)
    count = calls[]
    calls[] = 0
    flux(sc)
    @test count > 0 && calls[] == count

    # The hotter side contributes more when it faces the observer.
    function illuminated(z)
        secondary = D.SceneBody(:secondary;motion=D.StaticMotion(z=z))
        scene(cylinder; motion, bodies=(primary,secondary),emission_scale=0.2,
            equilibrium=D.RadiativeEquilibrium(:secondary=>40.))
    end
    @test emission(illuminated(3.2)) > emission(illuminated(0.8)) > 0
end

@testset "Gravity rejection in photometric inference" begin
    obs = D.PhotometricDataset(D.ObservationSet([0.],[0.9],[0.1];band="blue"),
        D.PhotometricCalibration(Dict("blue"=>blue)))
    for field in (r -> D.FiniteDiskDensity(radius=r),r -> D.CylindricalDisk3D(radius=r,half_height=0.2))
        build(p) = scene(field(p.radius);motion=D.StaticMotion(z=1.),
            gravity=D.GravityConstraint(outer_radius=1.,mode=:reject),equilibrium=heating,
            sublimation=D.DustSublimation(threshold;width=20.))
        param = D.SceneParameterSpec(:log_radius,:radius,Normal();transform=:log)
        spec = D.SceneFitSpec("test gravity",[param],build)
        inputs = D._prepare_fit(obs,spec)
        @test isfinite(D._scene_score(spec,build((radius=0.9,)),obs,inputs))
        @test D._scene_score(spec,build((radius=1.1,)),obs,inputs) == -Inf
        window = D.EventWindow("star","a",-1.,1.)
        series = D.EventSceneSeries([window],Dict(("star","a")=>build((radius=1.1,))))
        @test D._scene_score(spec,series,obs,inputs) == -Inf
        evidence = D.estimate_scene_log_evidence(obs,spec; n_prior_draws=40,rng=MersenneTwister(17))
        @test 0 < evidence.summary.n_zero_likelihood < 40
        @test isfinite(evidence.summary.log_evidence)
    end
end

end # module
