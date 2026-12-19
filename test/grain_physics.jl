module GrainPhysicsTests

import DustyCult as D
import ForwardDiff as FD
using Test
using Distributions: Normal

@testset "Optical constants and spherical grains" begin
    # Wiscombe absorbing-sphere cases, m=1.5+i in the outgoing-wave convention.
    # Reference values in S. Prahl, Mie Scattering, section 205.
    wave = [1000.,2000.]
    radii = [1.,100.] ./ (2pi)
    t = D.mie_grain_optics(wave,radii,[1.5,1.5],[1.,1.];density=3.)
    area_per_mass = 7500 ./ (3 .* radii)
    @test t.kappa_sca[1,:] ./ area_per_mass ≈ [0.6634538,1.283697] atol=1e-6
    @test t.asymmetry[1,:] ≈ [0.192136,0.850252] atol=1e-6
    @test (t.kappa_abs[1,1]+t.kappa_sca[1,1])/area_per_mass[1] ≈ 2.336321 atol=1e-6
    lossless = D.mie_grain_optics(wave,radii,[1.,1.5],[0.,0.];density=2.)
    @test all(iszero,lossless.kappa_abs)
    @test all(iszero,lossless.kappa_sca[1,:])
    @test all(>(0),lossless.kappa_sca[2,:])
    @test_throws ArgumentError D.mie_grain_optics(wave,radii,[1.,1.],[-1.,0.];density=2.)
    @test_throws ArgumentError D.grain_efficiencies(wave,radii,ones(2,2),ones(2,2);density=0.)
    @test_throws ArgumentError D.GrainOptics(wave,radii,zeros(3,2),zeros(2,2))
    @test_throws ArgumentError D.GrainOptics(wave,radii,ones(2,2),zeros(2,2);asymmetry=1.)
    mktempdir() do dir
        for name in ("sil-dlee","grph1-dl","grph2-dl")
            write(joinpath(dir,name*".nk"),repeat("# header\n",7)*
                "2.0 1.5 1D0\n1.0 1.5 1D0\n")
        end
        lib = D.dusty_grain_library(dir,wave,radii;densities=(silicate=3.,graphite=3.))
        @test lib.silicate.kappa_abs ≈ t.kappa_abs
        @test lib.graphite.kappa_sca ≈ t.kappa_sca
        @test lib.graphite.asymmetry ≈ t.asymmetry
        @test_throws ArgumentError D.dusty_grain_library(dir,[900.,1000.],radii;
            densities=(silicate=3.,))
        @test D.dusty_grain_library(dir,[900.,1000.],radii;densities=(silicate=3.,),
            extrapolation=:constant).silicate.kappa_abs[2,:] ≈ t.kappa_abs[1,:]
    end
end

@testset "Grain mass and scattering weights" begin
    wave, radii = [400.,600.], [0.01,0.1,1.]
    # q=4 gives equal mass per log interval. The bounds bisect both bins.
    a = D.GrainOptics(wave,radii,[1. 2. 5.; 3. 3. 3.],ones(2,3);asymmetry=0.6)
    b = D.GrainOptics(wave,radii,fill(5.,2,3),fill(3.,2,3);asymmetry=-0.2)
    p = (a_min=sqrt(0.001),a_max=sqrt(0.1))
    pure = D.GrainPopulation(a;q=4.,p...)
    @test pure.kappa_abs ≈ [2.25,3.]
    @test D.GrainPopulation(a;distribution=r->r^(-4),p...).kappa_abs ≈ pure.kappa_abs
    @test D.GrainPopulation(a;distribution=r->r^(-3.1),p...).kappa_abs ≈
        D.GrainPopulation(a;q=3.1,p...).kappa_abs
    mix = D.GrainPopulation((a=a,b=b);composition=(b=1.,a=3.),q=4.,p...)
    @test mix.kappa_abs ≈ 0.75 .* pure.kappa_abs .+ 1.25
    @test mix.kappa_sca ≈ [1.5,1.5]
    @test mix.asymmetry ≈ [0.2,0.2]
    @test_throws ArgumentError D.GrainPopulation(a;a_min=0.005,a_max=0.4)
    @test_throws ArgumentError D.GrainPopulation(a;a_min=0.5,a_max=0.2)
    @test_throws ArgumentError D.GrainPopulation(a;q=4.,distribution=identity,p...)
    @test_throws ArgumentError D.GrainPopulation(a;distribution=r->0.,p...)
    for c in ((a=0.,),(a=-1.,),(unknown=1.,))
        @test_throws ArgumentError D.GrainPopulation((a=a,);composition=c,p...)
    end
end

const screen = D.FiniteDiskDensity(radius=2.,column=1.)
const cylinder = D.CylindricalDisk3D(radius=2.,half_height=1.,column=2.)
const blackbody = D.BlackbodySourceSpectrum(temperature=6000.)
const gray = D.GrayMaterial(2.,1.)
const powerlaw = D.PowerLawMaterial(absorption_index=1.)
const settings = D.RenderSettings(source_grid_points=7,material_grid_points=7,
    material_emission_extent=0.5,volume_samples=16,thermal_reference_wavelength=8000.)
star(s=blackbody) = D.SceneBody(:star;shape=D.Sphere(0.05),
    emitter=D.StellarPhotosphere(D.StarParams(R=0.05);spectrum=s))
function scene(field,material; bodies=(star(),),equilibrium=D.SpectralEquilibrium(:star=>1.),
               kwargs...)
    m = D.SceneMedium(:disk,field,material;equilibrium,kwargs...)
    D.PhysicalScene(bodies,(m,);settings)
end
temperature(sc,x=1.,t=0.) = D.dust_conditions(sc,:disk,(x,0.,0.),t).temperature
column(sc) = D.scene_column_density(sc,:disk,(0.,0.,-3.))
transmission(sc) = D.scene_monochromatic_flux(sc,0.,550.) /
    D.unobscured_scene_monochromatic_flux(sc,0.,550.)

@testset "Absorption-weighted equilibrium" begin
    Tbb = D.equilibrium_temperature(1.,1.)
    @test temperature(scene(screen,gray)) ≈ Tbb rtol=2e-12
    # For κ ∝ λ^(-β), the Planck mean is proportional to T^β.
    @test temperature(scene(screen,powerlaw)) ≈ (Tbb^4*6000.)^(1/5) rtol=1e-7
    T = D.equilibrium_temperature(1.,1.,powerlaw,blackbody)
    @test T ≈ temperature(scene(screen,powerlaw))
    @test D.sublimation_radius(1.,T,powerlaw,blackbody) ≈ 1. rtol=1e-7
    @test D.sublimation_radius(1.,T,gray,blackbody) ≈ D.sublimation_radius(1.,T)
    @test FD.derivative(t->D.sublimation_radius(1.,t,powerlaw,blackbody),T) ≈ -2.5/T rtol=1e-6
    @test_throws ArgumentError D.equilibrium_temperature(1.,0.,gray,blackbody)
    @test_throws ArgumentError D.equilibrium_temperature(1.,1.,gray,blackbody;temperatures=[1.,10.])
    @test temperature(scene(screen,powerlaw;equilibrium=D.RadiativeEquilibrium(:star=>1.))) ≈ Tbb
    @test temperature(scene(screen,powerlaw;equilibrium=nothing)) === nothing
    λ = [200.,400.,600.,800.,2e5]
    k = [6.,3.,1.,1.,1.]
    dust = D.TabulatedDustMaterial(λ,k,zeros(5))
    blue = D.TabulatedSourceSpectrum([200.,400.],[1.,2.])
    red = D.TabulatedSourceSpectrum([600.,800.],[1.,1.])
    # Exact integral of linear source and opacity, separately normalized.
    @test D._incident_mean(dust,blue,1e-9,:error) ≈ 13/3
    sc = scene(screen,dust;bodies=(star(blue),))
    @test temperature(sc) ≈ D.equilibrium_temperature(1.,1.,dust,blue)
    @test temperature(sc) ≈ Tbb*(13/3)^0.25 rtol=1e-8
    scaled = D.TabulatedSourceSpectrum([200.,400.],[5.,10.])
    other = D.TabulatedDustMaterial(λ,10k,100k)
    @test temperature(scene(screen,other;bodies=(star(scaled),))) ≈ temperature(sc)
    override = D.SpectralEquilibrium(:star=>1.;spectra=(star=red,))
    @test temperature(scene(screen,dust;equilibrium=override)) ≈ Tbb rtol=1e-8
    graystar = star(D.GraySourceSpectrum())
    @test_throws ArgumentError scene(screen,dust;bodies=(graystar,))
    @test_throws ArgumentError D.SpectralEquilibrium(:star=>1.;spectra=(other=red,))
    @test_throws ArgumentError scene(screen,D.GrayMaterial(0.,1.))
    @test_throws ArgumentError scene(screen,dust;bodies=(star(D.TabulatedSourceSpectrum(
        [200.,500.],[0.,0.])),))
    @test_throws ArgumentError scene(screen,dust;bodies=(star(D.TabulatedSourceSpectrum(
        [100.,300.],[1.,1.])),))
    @test_throws ArgumentError scene(screen,dust;temperature=400.)
    # An optically dark secondary can have its own illuminating spectrum.
    second = D.SceneBody(:second;motion=D.LinearMotion(position=(1.,0.,1.),velocity=(0.,0.,1.)))
    binary = D.SpectralEquilibrium(:star=>1.,:second=>2.;spectra=(second=red,))
    two = scene(screen,dust;bodies=(star(blue),second),equilibrium=binary)
    @test temperature(two,1.,0.) ≈ Tbb*(13/3+2)^0.25 rtol=1e-8
    @test temperature(two,1.,1.) ≈ Tbb*(13/3+0.5)^0.25 rtol=1e-8
end

@testset "Spectral survival and thermal rendering" begin
    Tbb = D.equilibrium_temperature(1.,0.5)
    for field in (screen,cylinder)
        pose = D.StaticMotion(z=1.6)
        plain = scene(field,powerlaw;motion=pose,equilibrium=nothing)
        heated = scene(field,powerlaw;motion=pose)
        @test transmission(plain) ≈ transmission(heated)
        law = D.DustSublimation(400.;width=25.)
        hot = scene(field,powerlaw;motion=pose,sublimation=law)
        @test transmission(heated) < transmission(hot) < 1.
        # The fixed-temperature renderer normalizes the Planck function at
        # its own temperature. Match that reference for the spectral path.
        eq = D.SpectralEquilibrium(:star=>1.;minimum_distance=5.,
                                   reference_temperature=D.equilibrium_temperature(1.,5.))
        spectral = scene(field,gray;motion=pose,equilibrium=eq,emission_scale=1.)
        fixed = scene(field,gray;motion=pose,equilibrium=nothing,emission_scale=1.,
            temperature=D.equilibrium_temperature(1.,5.))
        emission(sc) = D.material_thermal_monochromatic_flux(sc,0.,8000.)
        @test emission(spectral) > 0
        @test emission(spectral) ≈ emission(fixed) rtol=1e-10
    end
    @test column(scene(cylinder,gray;sublimation=Tbb)) ≈ 1.
    threshold = (Tbb^4*6000.)^0.2
    @test column(scene(cylinder,powerlaw;sublimation=threshold)) ≈ 1. rtol=1e-6
    @test column(scene(screen,powerlaw;motion=D.StaticMotion(z=0.4),sublimation=threshold)) == 0.
    @test column(scene(screen,powerlaw;motion=D.StaticMotion(z=0.6),sublimation=threshold)) ≈ 1.
    secondary = D.SceneBody(:second;motion=D.StaticMotion(z=1.))
    eq = D.SpectralEquilibrium(:star=>1.,:second=>1.;spectra=(second=blackbody,))
    mixed = scene(cylinder,powerlaw;bodies=(star(),secondary),equilibrium=eq,
        motion=D.StaticMotion(z=0.5),sublimation=(D.equilibrium_temperature(1.,0.2)^4*6000.)^0.2)
    roots(s) = sqrt(0.5^2+0.2^2+s*0.2*sqrt(0.2^2+4*0.5^2))
    @test column(mixed) ≈ 2*(1-roots(1)+roots(-1)) atol=1e-6
end

@testset "Fitting a grain population in 2D and 3D" begin
    wave = [100.,400.,600.,2000.,1e4,1e5]
    sizes = [0.001,0.01,0.1,1.]
    a = D.GrainOptics(wave,sizes, [1+2000r/(λ+100r) for λ in wave,r in sizes],zeros(6,4))
    b = D.GrainOptics(wave,sizes, [1+λ/(λ+1e4r) for λ in wave,r in sizes],fill(0.1,6,4))
    band = D.Bandpass("V",[450.,550.,650.],[0.25,1.,0.2])
    obs = D.PhotometricDataset(D.ObservationSet([0.],[0.82],[0.05];band="V"),
                                D.PhotometricCalibration(Dict("V"=>band)))
    params = [D.SceneParameterSpec(n,n,Normal()) for n in (:f,:amin,:amax,:q)]
    for field in (screen,cylinder)
        function builder(p)
            mat = D.GrainPopulation((a=a,b=b);composition=(a=p.f,b=1-p.f),
                                    a_min=p.amin,a_max=p.amax,q=p.q)
            scene(field,mat;motion=D.StaticMotion(z=1.5),
                  sublimation=D.DustSublimation(260.;width=50.))
        end
        spec = D.SceneFitSpec("grains",params,builder)
        inputs = D._prepare_fit(obs,spec)
        score(x) = D._scene_score(spec,D.build_scene_from_parameters(spec,x,obs),obs,inputs)
        x = [0.65,0.006,0.4,3.5]
        g = FD.gradient(score,x)
        @test all(t -> isfinite(t) && !iszero(t),g)
        for j in eachindex(x)
            dx = zeros(4)
            dx[j] = 1e-5*x[j]
            @test g[j] ≈ (score(x+dx)-score(x-dx))/(2dx[j]) rtol=1e-5
        end
    end
end

end # module
