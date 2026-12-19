module VolumeTests

import DustyCult as D
import ForwardDiff as FD
using Distributions: Normal
using Test

const ray = D.ray_column_density
const column = D.projected_column_density
const density = D.volume_density
const zhat = (0., 0., 1.)
const xhat = (1., 0., 0.)
const behind = (0., 0., -5.)

@testset "3D intersections and normalization" begin
    sphere = D.UniformSphere3D(radius=2., density=3.)
    @test ray(sphere, behind, (0,0,7)) ≈ 12
    @test ray(sphere, (0.,0.,0.), zhat) ≈ 6
    @test ray(sphere, (0.,0.,0.), zhat; minimum_distance=1.) ≈ 3
    @test ray(sphere, (1.,0.,-1e6), zhat) ≈ 6sqrt(3) atol=1e-9
    @test ray(sphere, (2.,0.,-3.), zhat) == 0
    @test ray(sphere, (0.,0.,2.), zhat) == 0
    @test density(sphere, 1.,0.,0.) == 3
    @test density(sphere, 3.,0.,0.) == 0
    axes = D.Ellipsoid3D(semi_axes=(1.,2.,3.), density=4.)
    @test ray(axes, (-5.,0.,0.), xhat) ≈ 8
    @test column(axes, 0.,0.) ≈ 24
    @test ray(axes, (-2.,-2.,0.), (1.,1.,0.)) ≈ 8sqrt(2/1.25)
    gaussian = D.GaussianCloud3D(sigma=(1.,2.,0.5), peak_density=2.)
    @test density(gaussian, 1.,2.,0.) ≈ 2/exp(1.)
    @test column(gaussian, 0.,0.) ≈ sqrt(2pi)*0.9999999980268247
    @test ray(gaussian, (0.,0.,0.), zhat) ≈ column(gaussian, 0.,0.)/2
    @test ray(gaussian, (0.,0.,4.), zhat) == 0
    @test FD.derivative(s -> column(D.GaussianCloud3D(sigma=(1.,2.,s)),0.,0.), 1.) ≈
        sqrt(2pi)*0.9999999980268247
    disk = D.CylindricalDisk3D(radius=2., half_height=0.25, column=1.5)
    @test ray(disk, behind, zhat) ≈ 1.5
    @test ray(disk, (-5.,0.,0.), xhat) ≈ 12
    @test ray(disk, (0.,0.,0.), xhat) ≈ 6
    @test ray(disk, (-5.,0.,0.3), xhat) == 0
    @test ray(disk, (-2.,0.,-2.), (1.,0.,1.)) ≈ 1.5sqrt(2.)
    rings = D.RingedDisk3D([1.,2.,2.0001], [1.,0.,3.]; inner_radius=0.5, half_height=0.5)
    @test column(rings, 0.25, 0.) == column(rings, 1.5, 0.) == 0
    @test column(rings, 0.75, 0.) == 1
    @test density(rings, 2.00005,0.,0.) == 3
    @test ray(rings, (-4.,0.,0.), xhat; volume_samples=1) ≈ 1.0006
    @test ray(rings, (0.,0.,0.), xhat) ≈ 0.5003
    @test column(rings, 0.5,0.) == 1
    mix = D.CompositeDensity((disk,sphere); weights=(2.,0.5))
    @test ray(mix, (-5.,0.,0.), xhat) ≈ 2*12 + 0.5*12
    @test_throws ArgumentError D.BoundedDensity(mix; semi_major_axis=1.)
    shell = D.Envelope3D(radius=4., inner_radius=1., slope=2., density=1.)
    @test ray(shell, behind, zhat) ≈ 24
    @test ray(shell, (0.,0.,0.), zhat) ≈ 12
    @test ray(shell, (0.,0.,2.), zhat) ≈ 4
    tail = D.DustTail3D(length=3., scale_length=1., sigma_y=0.1, peak_density=2.)
    @test ray(tail, (-2.,0.,0.), xhat) ≈ 2*(1-exp(-3))
    @test column(tail, -1.,0.) == 0
    box = D.VolumeDensity3D((x,y,z,t) -> (1+z^2)*t; half_extents=(1.,2.,3.))
    @test ray(box, behind, zhat, 2.; volume_samples=3) ≈ 48
    @test ray(box, (0.,0.,0.), zhat, 2.) ≈ 24
    @test density(box, 2.,0.,0., 1.) == 0
    @test_throws ArgumentError ray(box, behind, zhat, -1.)
    @test_throws ArgumentError ray(box, behind, (0.,0.,0.))
    @test_throws ArgumentError ray(box, behind, zhat; minimum_distance=-0.5)
    @test_throws ArgumentError D.RenderSettings(volume_samples=0)
    @test_throws ArgumentError D.RingedDisk3D([2.,1.], [1.,2.]; half_height=0.3)
    @test_throws ArgumentError D.RingedDisk3D([1. 2.], [1.,2.]; half_height=0.3)
    @test_throws ArgumentError D.GaussianCloud3D(sigma=(1.,2.,0.))
    @test_throws ArgumentError D.UniformSphere3D(radius=-1.)
    @test_throws ArgumentError D.CylindricalDisk3D(radius=1., half_height=0.)
end

@testset "Flared, hollow and warped disks" begin
    disk = D.FlaredDisk3D(radius=3., inner_radius=1., scale_height=0.45, column=0.8)
    @test column(disk, 0.,0.) == 0
    @test column(disk, 1.,0.) ≈ 2.4
    @test column(disk, 1.5,0.) ≈ 1.6
    @test density(disk, 1.5,0.,0.225)/density(disk, 1.5,0.,0.) ≈ exp(-0.5)
    @test density(disk, 1.5,0.,2.) == 0
    @test ray(disk, (-5.,0.,0.), xhat) ≈ 2ray(disk, (0.,0.,0.), xhat)
    @test ray(disk, (-5.,0.,0.), xhat) ≈
        2 * (0.8/0.45) * 9 * (1 - 1/3) / (sqrt(2pi)*0.9999999980268247)
    @test ray(disk, (0.,0.,0.), (0.,0.,1.)) == 0
    @test ray(disk, (0.,4.,0.), xhat) == 0
    f(p) = D.FlaredDisk3D(radius=3., inner_radius=1., scale_height=0.2, dust_mass=4., slope=p)
    @test f(2.).column ≈ 4 / (18pi*log(3))
    @test FD.derivative(p -> f(p).column, 2.) ≈ -log(3)*f(2.).column/2
    @test FD.derivative(p -> column(f(p), 1.5,0.), 1.) ≈
        (column(f(1.00001), 1.5,0.) - column(f(0.99999), 1.5,0.))/2e-5 rtol=1e-7
    warp = D.WarpedDisk3D(radius=3., scale_height=0.15, warp_amplitude=0.6, angular_speed=pi)
    @test density(warp, 0.,3.,0.6,0.) > density(warp, 0.,3.,0.,0.)
    @test density(warp, 0.,3.,0.6,0.) ≈ density(warp, 0.,3.,-0.6,1.)
    @test column(warp, 0.,2.,0.) ≈ column(warp, 0.,2.,1.)
    @test ray(warp, (0.,2.,0.), zhat,0.) > ray(warp, (0.,2.,0.), zhat,1.)
    # The local scale height here is 300 times smaller than the outer height.
    # A quadrature spanning the global box would miss the entire layer.
    thin = D.WarpedDisk3D(radius=10., inner_radius=0.05, scale_height=1.,
        flaring_index=1.25, warp_amplitude=0.5)
    dir = (0.,sin(1e-5),cos(1e-5))
    @test ray(thin,(0.1,-10dir[2],-10dir[3]),dir) ≈ 100 rtol=1e-7
    @test_throws ArgumentError D.FlaredDisk3D(radius=1.,inner_radius=1.,scale_height=1.)
    @test_throws ArgumentError D.FlaredDisk3D(radius=1.,scale_height=1.,column=1.,dust_mass=1.)
    @test_throws ArgumentError D.FlaredDisk3D(radius=1.,scale_height=1.,core_radius=0.)
end

const star = D.SceneBody(:star; shape=D.Sphere(1.), emitter=D.StellarPhotosphere(D.StarParams(
    limb_darkening=D.QuadraticLimbDarkening(u1=0.4,u2=0.15))))
const band = D.Bandpass("b", [450.,550.,680.], [0.4,1.,0.6]; response_mode=:photon)
const dust = D.PowerLawMaterial(extinction_reference=1.5, absorption_index=1.2, albedo=0.15)
const settings = D.RenderSettings(source_grid_points=13, volume_samples=32)

function separate(scene,t=0.)
    sum(w * D.scene_monochromatic_flux(scene,t,lambda)
        for (lambda,w) in zip(band.wavelengths,band.weights))
end

function moving_disk(p; samples=32)
    sigma, radius, height, tilt, impact = p
    disk = D.FlaredDisk3D(; radius, column=sigma, scale_height=height)
    motion = D.LinearMotion(position=(0.,impact,5.), velocity=(1.,0.,0.),
        orientation=D.axis_angle_orientation(xhat, tilt))
    medium = D.SceneMedium(:disk, disk, dust; motion)
    D.PhysicalScene((star,), (medium,); settings=D.RenderSettings(
        source_grid_points=13, volume_samples=samples, exposure_samples=3))
end

@testset "3D foreground, orientation and exposure" begin
    cyl = D.CylindricalDisk3D(radius=2.,half_height=0.4,column=0.7)
    motion(z,theta) = D.LinearMotion(position=(0.,0.,z), orientation=D.axis_angle_orientation(xhat,theta))
    function relative(z,theta)
        cloud = D.SceneMedium(:cyl,cyl,D.GrayMaterial(); motion=motion(z,theta))
        sc = D.PhysicalScene((star,), (cloud,); settings)
        D.scene_band_flux(sc,0.,band)/D.unobscured_scene_band_flux(sc,0.,band)
    end
    @test relative(4.,0.) ≈ exp(-0.7)
    @test relative(-4.,0.) ≈ 1.
    @test 0 < relative(4.,pi/2) < 1
    # Volume centered at the emitter can still obscure it. Cross each ray
    # from the true front stellar surface to the outside of a concentric shell.
    shell = D.SceneMedium(:shell, D.UniformSphere3D(radius=1.,density=3.), D.GrayMaterial())
    sc = D.PhysicalScene((star,), (shell,); settings)
    @test D.scene_band_flux(sc,0.,band) ≈ D.unobscured_scene_band_flux(sc,0.,band)
    shell2 = D.SceneMedium(:shell, D.UniformSphere3D(radius=2.,density=1.), D.GrayMaterial())
    sc2 = D.PhysicalScene((star,), (shell2,); settings)
    @test D.scene_band_flux(sc2,0.,band) < exp(-1) * D.unobscured_scene_band_flux(sc2,0.,band)
    p = [0.8,1.75,0.35,1.32,0.127]
    scene = moving_disk(p)
    @test D.scene_band_flux(scene,0.57,band) ≈ separate(scene,0.57) rtol=1e-12
    @test D.scene_band_flux(scene,0.57,band) ≈
        D.scene_band_flux(moving_disk(p; samples=128),0.57,band) rtol=2e-7
    @test D.scene_band_flux(scene,4.,band) ≈ D.unobscured_scene_band_flux(scene,4.,band)
    @test D.exposure_averaged_scene_flux(scene,0.,0.9,band; time_unit_seconds=1.) ≈
        sum(D.scene_band_flux(scene,t,band) for t in (-0.3,0.,0.3))/3
    f(x) = D.scene_band_flux(moving_disk(x),0.57,band)
    gradient = FD.gradient(f,p)
    @test gradient ≈ FD.gradient(x -> separate(moving_disk(x),0.57),p) rtol=1e-10
    for i in eachindex(p)
        step = zeros(length(p))
        step[i] = 1e-6
        @test gradient[i] ≈ (f(p+step)-f(p-step))/2e-6 rtol=2e-5 atol=2e-7
    end
end

# Counting fields verify that the filter loop never repeats geometry.
struct CountingScreen <: D.AbstractDensityField
    calls::Base.RefValue{Int}
end
function D.projected_column_density(f::CountingScreen, x, y, t)
    f.calls[] += 1
    return 0.5
end

@testset "2D and 3D column reuse, mixed media and thermal emission" begin
    n2, n3 = Ref(0), Ref(0)
    screen = D.SceneMedium(:screen, CountingScreen(n2), dust; motion=D.StaticMotion(z=3.))
    box = D.VolumeDensity3D(; half_extents=(2.,2.,0.4)) do x,y,z,t
        n3[] += 1
        0.25
    end
    volume = D.SceneMedium(:box, box, dust; motion=D.StaticMotion(z=2.))
    scene = D.PhysicalScene((star,), (screen,volume); settings)
    single = D.scene_monochromatic_flux(scene,0.,550.)
    counts = (n2[],n3[])
    @test counts[1] > 0 && counts[2] == settings.volume_samples*counts[1]
    @test single ≈ D.unobscured_scene_monochromatic_flux(scene,0.,550.)*exp(-1.5*0.7)
    n2[] = n3[] = 0
    actual = D.scene_band_flux(scene,0.,band)
    @test (n2[],n3[]) == counts
    @test actual ≈ separate(scene)
    edge = D.LinearMotion(position=(0.,0.,2.),orientation=D.axis_angle_orientation(xhat,pi/2))
    emitter = D.SceneMedium(:disk, D.CylindricalDisk3D(radius=1.1,half_height=0.2),
        dust; motion=edge, temperature=1300., emission_scale=0.4)
    settings2 = D.RenderSettings(source_grid_points=13,material_grid_points=17,
        material_emission_extent=1.5,include_single_scattering=true)
    sc = D.PhysicalScene((star,), (emitter,); settings=settings2)
    mix = D.PhysicalScene((star,), (emitter,screen); settings=settings2)
    thermal = D.material_thermal_monochromatic_flux(sc,0.,550.)
    @test thermal > 0
    @test D.material_thermal_monochromatic_flux(mix,0.,550.) ≈ thermal*exp(-0.75)
    @test D.scene_band_flux(mix,0.,band) ≈ separate(mix) rtol=1e-12
    # A second emitter has zero intensity at the first wavelength.
    body = D.SceneBody(:other; emitter=D.UniformEmitter(radius=0.5,
        spectrum=D.TabulatedSourceSpectrum([450.,550.,680.],[0.,2.,0.5])),
        motion=D.StaticMotion(z=4.))
    pair = D.PhysicalScene((star,body), (emitter,screen); settings=settings2)
    @test D.scene_band_flux(pair,0.,band) ≈ separate(pair) rtol=1e-12
end

@testset "Volumetric photometric likelihood" begin
    template = [0.8,1.75,0.35,1.32,0.127]
    build(p) = moving_disk([p.column,template[2:end]...])
    spec = D.SceneFitSpec("3d", [D.SceneParameterSpec(:raw,:column,Normal();transform=:log)], build)
    dataset(y) = D.PhotometricDataset(
        D.ObservationSet([-1.,0.,1.], y, fill(0.02,3); band="b"),
        D.PhotometricCalibration(Dict("b"=>band)))
    obs = dataset(D.predict_observations(moving_disk(template), dataset(ones(3))))
    inputs = D._prepare_fit(obs,spec)
    function loglik(x)
        model = D.build_scene_from_parameters(spec,[x],obs)
        pred = D._predict_scene(spec,model,obs,inputs.photometry)
        D._scene_total_loglikelihood(inputs.likelihood,pred)
    end
    @test loglik(log(0.8)) > loglik(log(0.5))
    @test FD.derivative(loglik,log(0.5)) > 0
end

end # module
