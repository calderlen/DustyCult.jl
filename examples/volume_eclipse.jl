# Run from the package root with julia --project=. examples/volume_eclipse.jl
# Add --fit to run a brief inference smoke test. All data are synthetic.
import DustyCult as D
using Distributions: Normal
using Random: MersenneTwister
using Statistics: median

function example(; fit=false)
    # Units use G = 1. The transparent secondary carries a flared dust disk.
    pair = D.BarycentricKeplerPair(primary_mass=2., secondary_mass=1.,
        semi_major_axis=10., inclination=pi/2)
    primary = D.SceneBody(:primary; mass=2., shape=D.Sphere(1.),
        emitter=D.StellarPhotosphere(D.StarParams(
            limb_darkening=D.QuadraticLimbDarkening(u1=0.4, u2=0.15))),
        motion=D.component_motion(pair, :primary))
    secondary = D.SceneBody(:secondary; mass=1., motion=D.component_motion(pair, :secondary))
    # The local rotation is relative to the binary's orbital plane.
    tilt = D.LinearMotion(orientation=D.axis_angle_orientation((1.,0.,0.), deg2rad(-7.)))
    motion = D.AttachedMotion(secondary.motion, tilt)
    dust = D.PowerLawMaterial(extinction_reference=1., absorption_index=1.3)
    settings = D.RenderSettings(source_grid_points=25, volume_samples=32)
    function build(p)
        disk = D.FlaredDisk3D(radius=1.9, inner_radius=0.4, column=p.column,
            scale_height=0.33, flaring_index=1.1, slope=1.)
        medium = D.SceneMedium(:disk, disk, dust; motion)
        D.PhysicalScene((primary, secondary), (medium,); settings)
    end

    blue = D.Bandpass("blue", [400.,460.,520.], [0.2,1.,0.2]; response_mode=:photon)
    red = D.Bandpass("red", [650.,710.,770.], [0.2,1.,0.2]; response_mode=:photon)
    calibration = D.PhotometricCalibration(Dict("blue"=>blue, "red"=>red))
    # Include the opposite conjunction to check foreground ordering.
    phase = [collect(range(0.20,0.30,length=11)); 0.75]
    times = repeat(phase .* D.orbital_period(pair); inner=2)
    bands = repeat(["blue","red"], length(phase))
    dataset(y) = D.PhotometricDataset(D.ObservationSet(times,y,fill(0.02,length(y)); band=bands),
        calibration)
    truth = (column=0.7,)
    y = D.predict_observations(build(truth), dataset(ones(length(times))))
    @assert minimum(y[1:2:end]) < minimum(y[2:2:end]) < 1
    @assert isapprox(y[end], 1.; atol=1e-12)
    println("Orbital phase    Blue flux ratio    Red flux ratio")
    for (i,p) in enumerate(phase)
        println(p, "             ", round(y[2i-1];digits=5),"             ",round(y[2i];digits=5))
    end
    if fit
        parameter = D.SceneParameterSpec(:log_column,:column,Normal(-0.5,0.5); transform=:log)
        spec = D.SceneFitSpec("flared disk", [parameter], build)
        chain = D.sample_scene(dataset(y), spec; n_samples=32, n_adapt=32, n_chains=1,
            max_depth=4, progress=false, rng=MersenneTwister(76))
        samples = D.scene_samples_table(chain,spec)
        @assert all(isfinite,samples.column) && length(unique(samples.column)) > 1
        println("Synthetic column ",truth.column,". Short-chain median ",median(samples.column))
    end
    y
end

example(; fit="--fit" in ARGS)
