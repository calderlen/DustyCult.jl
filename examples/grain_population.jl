# julia --project=. examples/grain_population.jl [path/to/DUSTY/releaseV2/Lib_nk]
# Illustrative inputs. With no directory this uses two artificial materials.
import DustyCult as D

function library(directory)
    wavelengths = 10. .^ range(log10(50.),log10(500_000.),length=401)  # nm
    radii = 10. .^ range(-3.,1.,length=161)                            # μm
    if directory !== nothing
        return D.dusty_grain_library(directory,wavelengths,radii;
            densities=(silicate=3.5,graphite=2.24))                    # g/cm³
    end
    println("Using artificial optical constants for this demonstration.")
    function toy(n,k,ρ)
        D.mie_grain_optics(wavelengths,radii,fill(n,length(wavelengths)),
            fill(k,length(wavelengths));density=ρ)
    end
    (silicate=toy(1.6,0.02,3.5),graphite=toy(2.,0.6,2.24))
end

function grain_example(directory=nothing)
    # Reuse the single-size Mie tables for every scene and every trial.
    tables = library(directory)
    spectrum = D.BlackbodySourceSpectrum(temperature=5800.)
    star = D.SceneBody(:primary;shape=D.Sphere(1.2),
        emitter=D.StellarPhotosphere(D.StarParams(R=1.2);spectrum))
    luminosity = 70000.                            # Lsun
    distance = 15.                                 # AU
    motion = D.StaticMotion(z=distance)
    settings = D.RenderSettings(source_grid_points=15,volume_samples=32)
    heat = D.SpectralEquilibrium(:primary=>luminosity)
    law = D.DustSublimation(1500.;width=40.)
    fields = (D.FiniteDiskDensity(radius=2.,column=1e-4),
              D.CylindricalDisk3D(radius=2.,half_height=0.5,column=1e-4))
    # Both fields use a face-on column in g/cm². All scene lengths are AU.
    function build(field,p;equilibrium=heat,sublimation=law)
        dust = D.GrainPopulation(tables;composition=(silicate=p.f,graphite=1-p.f),
            a_min=p.a_min,a_max=p.a_max,q=p.q)
        disk = D.SceneMedium(:disk,field,dust;motion,equilibrium,sublimation)
        D.PhysicalScene((star,),(disk,);settings)
    end
    println("Silicate mass fraction   a_max [μm]   T [K]   R_sub [AU]   2D and 3D relative flux at 550 nm")
    for p in ((f=0.7,a_min=0.005,a_max=0.25,q=3.5),
              (f=0.7,a_min=0.005,a_max=5.,q=3.5),
              (f=0.2,a_min=0.005,a_max=5.,q=3.5))
        scenes = map(field -> build(field,p),fields)
        dust = D.scene_medium(first(scenes),:disk).material
        T = D.dust_conditions(first(scenes),:disk,(0.,0.,0.)).temperature
        R = D.sublimation_radius(luminosity,law.temperature,dust,spectrum)
        ratios = map(scenes) do scene
            D.scene_monochromatic_flux(scene,0.,550.) /
                D.unobscured_scene_monochromatic_flux(scene,0.,550.)
        end
        println(join(round.((p.f,p.a_max,T,R,ratios...);digits=5),"          "))
    end
end

grain_example(isempty(ARGS) ? nothing : only(ARGS))
