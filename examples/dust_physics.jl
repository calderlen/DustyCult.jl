# Run with julia --project=. examples/dust_physics.jl
# This synthetic binary uses AU, solar masses and years. Add --fit to
# exercise the photometric likelihood and gradients with a short chain.
import DustyCult as D
using Distributions: Normal
using Random: MersenneTwister
using Statistics: median

function dust_example(;fit=false)
    pair = D.BarycentricKeplerPair(primary_mass=8.,secondary_mass=2.,
        semi_major_axis=16.53, inclination=pi/2, gravitational_constant=4pi^2)
    primary = D.SceneBody(:primary; mass=8., shape=D.Sphere(1.195),
        emitter=D.StellarPhotosphere(D.StarParams(R=1.195)),
        motion=D.component_motion(pair,:primary))
    # Only the primary contributes direct optical flux in this example.
    # The secondary still contributes to the bolometric heating budget.
    secondary = D.SceneBody(:secondary; mass=2.,motion=D.component_motion(pair,:secondary))
    tilt = D.LinearMotion(orientation=D.axis_angle_orientation((1.,0.,0.),deg2rad(-12.)))
    motion = D.AttachedMotion(secondary.motion,tilt)
    material = D.PowerLawMaterial(extinction_reference=1.,absorption_index=1.3)
    settings = D.RenderSettings(source_grid_points=31,volume_samples=64)
    band = D.Bandpass("V",[500.,550.,600.],[0.2,1.,0.2];response_mode=:photon)
    period = D.orbital_period(pair)
    conjunction = period/4
    screen = D.FiniteDiskDensity(radius=4.,column=0.45)
    volume = D.FlaredDisk3D(radius=4.,scale_height=0.5,column=0.45)
    gravity = D.GravityConstraint(pair,:secondary;mode=:truncate)
    heat(L) = D.RadiativeEquilibrium(:primary=>70000.,:secondary=>L;
        length_unit_au=1.,minimum_distance=0.02)
    law = D.DustSublimation(1500.;width=35.)
    function build(field;kwargs...)
        dust = D.SceneMedium(:disk,field,material;motion,kwargs...)
        D.PhysicalScene((primary,secondary),(dust,);settings)
    end
    model(field,L) = build(field;gravity,equilibrium=heat(L),sublimation=law)
    ratio(scene,t) = D.scene_band_flux(scene,t,band)/D.unobscured_scene_band_flux(scene,t,band)
    println("Tidal outer radius [AU]  ",round(gravity.outer_radius;digits=3))
    println("Geometry   Raw flux   Gravity only   Gravity and sublimation")
    for (name,field) in (("2D",screen),("3D",volume))
        full = model(field,500.)
        raw = ratio(build(field),conjunction)
        clipped = ratio(build(field;gravity),conjunction)
        survived = ratio(full,conjunction)
        @assert 0 < raw <= clipped < survived < 1
        @assert ratio(full,3conjunction) ≈ 1.
        println(name,"         ",join(round.((raw,clipped,survived);digits=5),"       "))
        @assert D.dust_conditions(full,:disk,(0.,0.,0.),conjunction).survival < 0.01
        @assert D.dust_conditions(full,:disk,(2.,0.,0.),conjunction).survival > 0.99
        @assert D.dust_conditions(full,:disk,(3.5,0.,0.),conjunction).retained == 0
    end
    if fit
        # Infer the secondary's heating luminosity with everything else fixed.
        times = period .* collect(range(0.22,0.28,length=7))
        cal = D.PhotometricCalibration(Dict("V"=>band))
        dataset(y) = D.PhotometricDataset(
            D.ObservationSet(times,y,fill(0.01,length(y));band="V"),cal)
        y = D.predict_observations(model(volume,500.),dataset(ones(length(times))))
        param = D.SceneParameterSpec(:log_L,:L,Normal(log(400.),0.5);transform=:log)
        spec = D.SceneFitSpec("heated disk",[param],p -> model(volume,p.L))
        chain = D.sample_scene(dataset(y),spec; n_samples=24,n_adapt=24,n_chains=1,
            max_depth=4,progress=false,rng=MersenneTwister(24))
        values = D.scene_samples_table(chain,spec).L
        @assert all(isfinite,values) && length(unique(values)) > 1
        println("Synthetic L [Lsun]  500.   Short-chain median [Lsun]  ",median(values))
    end
end

dust_example(;fit="--fit" in ARGS)
