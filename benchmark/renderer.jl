# julia --project=. benchmark/renderer.jl
# Pass --screen-only to measure a checkout predating volumetric occultation.
import DustyCult as D
import ForwardDiff
using Statistics: median

const star = D.SceneBody(:star; shape=D.Sphere(1.0),
    emitter=D.StellarPhotosphere(D.StarParams(
        limb_darkening=D.QuadraticLimbDarkening(u1=0.4, u2=0.15))))
const times = collect(range(-3.35, 3.35, length=11))
const band = D.Bandpass("optical", range(410.,690.,length=16), ones(16); response_mode=:photon)
const material = D.PowerLawMaterial(extinction_reference=1.6, absorption_index=1.3)
const parameters = [1.2, 2.24, 0.165, 0.132]

function build(model, p, settings)
    column, radius, aspect, impact = p
    if model === :screen
        field = D.FiniteDiskDensity(; radius, column, axis_ratio=aspect, edge_softness=0.06)
        tilt = 0.0
    elseif model === :cylinder
        field = D.CylindricalDisk3D(; radius, column, half_height=aspect*radius)
        tilt = deg2rad(83.)
    else
        field = D.FlaredDisk3D(; radius, column, scale_height=aspect*radius)
        tilt = deg2rad(83.)
    end
    pose = D.LinearMotion(position=(0.,impact,8.), velocity=(1.,0.,0.),
        orientation=D.axis_angle_orientation((1.,0.,0.), tilt))
    disk = D.SceneMedium(:dust, field, material; motion=pose)
    D.PhysicalScene((star,), (disk,); settings)
end

function curve(model, p, settings, reuse)
    scene = build(model, p, settings)
    if reuse
        return [D.scene_band_flux(scene,t,band) for t in times]
    end
    return [sum(w*D.scene_monochromatic_flux(scene,t,lambda)
        for (lambda,w) in zip(band.wavelengths,band.weights)) for t in times]
end

function measure(f)
    value = f()
    @assert all(isfinite, value)
    bytes = @allocated f()
    GC.gc(false)
    elapsed = [(@elapsed f()) * 1000 for _ in 1:7]
    (ms=round(median(elapsed),digits=3), bytes=bytes)
end

function run_case(model, n)
    opts = n == 0 ? (;) : (; volume_samples=n)
    settings = D.RenderSettings(; source_grid_points=81, include_thermal_emission=false, opts...)
    data = curve(model, parameters .* [1.1,1.02,1.1,1.02], settings, true)
    loss(p, reuse) = -0.5sum(abs2, (curve(model,p,settings,reuse) .- data) ./ 0.03)
    grad(reuse) = ForwardDiff.gradient(p -> loss(p,reuse), parameters)
    @assert curve(model,parameters,settings,true) ≈ curve(model,parameters,settings,false)
    @assert grad(true) ≈ grad(false)
    println(model," (",n,")")
    for reuse in (true,false)
        println(reuse ? "  band " : "  separate wavelengths ",
            "flux ",measure(() -> curve(model,parameters,settings,reuse)),
            "  gradient ",measure(() -> grad(reuse)))
    end
    flush(stdout)
end

println("Julia ",VERSION,", ",Sys.CPU_NAME,", ",Threads.nthreads(),
        " Julia thread(s). Medians over 7 warm runs, 11 epochs, 81×81 grid, 16 wavelengths.")
run_case(:screen,0)
if !("--screen-only" in ARGS)
    run_case(:cylinder,0)
    run_case(:flared,32)
    run_case(:flared,64)
end
