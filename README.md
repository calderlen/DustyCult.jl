# DustyCult

DustyCult is a personal Julia research package for modeling occultations and
intrinsic variability in light curves and [time-resolved spectra](#time-resolved-spectra).
It takes prepared measurements and supports forward modeling, Bayesian
inference, and model comparison.

Open [the interactive examples](examples/dust_models.html) in a browser to
explore 2D screens, rotate 3D volumes, or follow dust heating through a binary
orbit. All three examples run offline in JavaScript without Julia.
The 3D stellar scan assumes foreground dust, direct light and `κ = 1`.

Load the package with `import DustyCult`. It exports no names, so use the
`DustyCult.` prefix for functions and types throughout your analysis.

Use a target-specific analysis script to read survey files, apply quality
cuts, and save results. For a fit, create a `DustyCult.SceneFitSpec` with a
model name, parameter priors, and a function that builds a
`DustyCult.PhysicalScene`. To reconstruct an unknown screen along a supplied
track, see [Shadow imaging](#shadow-imaging).

Run the numerical regression checks with `julia --project=. test/runtests.jl`.

The positive scene z axis points toward the observer. Length, mass, and time
units are caller-consistent; wavelength arguments are nanometers by default.

## What is implemented

The renderer composes four independent layers:

- emitting sources: limb- and gravity-darkened stars, planets, projected disks,
  and optically thin projected-envelope screens;
- compact bodies: spheres, oblate spheroids, and triaxial Roche-ellipsoid
  approximations with exact projected silhouettes and foreground ordering;
- dynamics: static and linear motion, circular and physical eccentric Kepler
  orbits, barycentric two-body motion, companion locking, projected and rigid
  attached frames, and precession;
- media: projected screens and [volumetric occulters](#volumetric-occultation),
  [grain populations](#grain-populations), wavelength-dependent absorption and
  scattering, optional single scattering, thermal emission and
  [optional gravitational limits, grain heating and sublimation](#optional-dust-physics).

Build each object with `DustyCult.SceneBody` and each cloud, disk, or stream of
intervening material with `DustyCult.SceneMedium`. Pass both collections to
`DustyCult.PhysicalScene(bodies, media)`. For a scene without intervening material,
use `DustyCult.PhysicalScene(bodies)`.

Use `DustyCult.projected_column_density(field, x, y, t)` to evaluate a field
in its local sky-plane coordinates. Omitting `t` evaluates it at time zero.
DustyCult does not solve hydrodynamics, MHD, grain chemistry, Roche equipotentials, or
multiple-scattering radiative transfer. The optional single-scattering
approximation is disabled by default.

## Dust profiles and injection histories

For a first fit to an isolated dip, try a cloud and a curtain. Use the
other projected fields when the light curve or the system suggests a
specific geometry or time evolution.

| Family | Constructor | Variants |
| --- | --- | --- |
| Cloud | `AsymmetricGaussianDensity` | Asymmetric widths and a common shape exponent |
| Curtain | `FiniteDustCurtainDensity` | One or two edges, optional curvature and rotation |
| Disk | `FiniteDiskDensity` | Uniform, cored power law or concentric zones with gaps |
| Tail | `ExponentialTailDensity` | Prescribed one-sided exponential profile |
| Warp | `InnerWarpDensity` | Rotating sector of an inclined annulus |
| Stream | `BallisticStream` | Time-dependent injection, acceleration, dust growth and destruction |
| Debris | `CollisionDebris` | Drifting, expanding and fading fragments |

Two operations work across these families. `BoundedDensity` clips a field
with a tapered ellipse and `CompositeDensity` adds fields with weights.

`AsymmetricGaussianDensity` uses a common `shape_exponent` along both local
axes. Each factor is `exp(-abs(distance / scale)^shape_exponent / 2)`.
The default of 2 preserves the Gaussian profile. Try 1 for exponential wings
or 4 for a flatter core. The three `sigma_*` parameters are scale lengths.

`FiniteDustCurtainDensity` multiplies two logistic edges by default. The positions are
ordered along the local axis at `angle` (radians). A ray scanning toward
increasing coordinates crosses ingress first. Reversing the motion reverses
the order. Overlapping edges reduce the peak below `column`. Set either
position to `nothing` to omit that edge. Both boundaries shift by
`curvature * across^2` in the rotating frame. Wrap the field in
`BoundedDensity` for finite transverse extent.

```julia
import DustyCult

cloud = DustyCult.AsymmetricGaussianDensity(
    sigma_negative=1.1, sigma_positive=0.4, sigma_cross=0.5, shape_exponent=4.0,
)
curtain = DustyCult.FiniteDustCurtainDensity(
    column=1.5, ingress_position=-1.0, egress_position=1.0,
    ingress_softness=0.04, egress_softness=0.30, angle=0.2,
)
edge = DustyCult.FiniteDustCurtainDensity(
    ingress_position=0.0, egress_position=nothing, curvature=0.1, rotation_rate=0.2,
)
disk = DustyCult.FiniteDiskDensity(radius=1.2, axis_ratio=0.6)
envelope = DustyCult.FiniteDiskDensity(radius=2.0, core_radius=0.25, slope=2.0, edge_softness=0.05)
rings = DustyCult.FiniteDiskDensity([0.3, 0.7, 0.9, 1.2], [0.0, 1.0, 0.0, 0.6]; axis_ratio=0.6)

burst(t) = 2.0 * exp(-0.5 * ((t - 1.5) / 0.25)^2)
stream = DustyCult.BallisticStream(
    column_production_rate=burst, production_start_time=0.0, production_end_time=3.0,
    maximum_cohort_age=4.0, age_samples=96,
)
tail = DustyCult.BallisticStream(
    launch_velocity_x=-0.5, acceleration_x=-0.5, acceleration_y=0.3, position_angle=0.7,
    maximum_cohort_age=2.0, age_samples=40,
)
flow = DustyCult.BallisticStream(
    column_production_rate=t -> exp(-t / 2), dust_growth_timescale=0.1,
    maximum_cohort_age=2.0, age_samples=40,
)
debris = DustyCult.CollisionDebris(
    velocities=[(-0.2, 0.4), (0.5, -0.1)], initial_width=0.12, expansion_speed=0.03, lifetime=4.0,
)
```

`BallisticStream` rotates the signed velocity and acceleration vectors by
`position_angle` (radians) at construction. Their stored components are in
the local sky plane. The source position stays fixed in that plane.
When fitting both components of both vectors, fix `position_angle` to zero.
Otherwise rotating the launch frame and counter-rotating the vectors
gives the same trajectory. To fit a tail direction, set `launch_velocity_y=0`
and vary `position_angle` instead.

For delayed formation, set a positive `dust_growth_timescale`. The surviving
fraction at age `a` then includes a factor `1 - exp(-a / dust_growth_timescale)`.

Pass a constant or a callable for `column_production_rate`.
The rate is spatially integrated column per unit time and must be finite and
nonnegative. A parcel of age `a` observed at `t` gets the rate at its absolute
launch time `t - a`. Dust formation and destruction depend on parcel age.
Production continues indefinitely by default. Setting `production_end_time`
stops new launches while existing parcels continue to move and fade.
The midpoint rule uses `age_samples` over the overlap of the launch window
and the last `maximum_cohort_age` time units. For short bursts or rapid
modulation, increase `age_samples` until the predicted flux converges.

### Migrating projected fields

| Removed constructor | Equivalent call or change |
| --- | --- |
| `SoftCurvedEdgeDensity` | Use `FiniteDustCurtainDensity` with `column=inside_column`. For `inside_sign=1` set `ingress_position=offset`, `ingress_softness=softness` and `egress_position=nothing`. For −1 swap ingress and egress. |
| `RingedDiskDensity` | Pass the same outer radii and columns to `FiniteDiskDensity` as the two positional arguments. |
| `EnvelopeDensity` | Use `FiniteDiskDensity` with `radius=outer_radius`, `column=central_column`, `core_radius` and `slope`. The old defaults are shown in `envelope` above. |
| `RadiationPressureTail` | Use `BallisticStream` with `source_x=head_x`, `source_y=head_y`, `launch_velocity_x=direction * launch_speed`, `acceleration_x=direction * parallel_acceleration`, `acceleration_y=transverse_acceleration`. Keep `position_angle`. |
| `DustFormationFlow` | Use `BallisticStream` with `launch_velocity_x=flow_speed`, `destruction_timescale=dust_destruction_timescale`, `dust_growth_timescale` and `position_angle`. |
| `ExpandingEjecta` | The expanding shell has been retired. There is no equivalent profile. |

The former accelerated tail used `direction=-1`, `launch_speed=0.5` and
`parallel_acceleration=0.5` by default. Set both x components to `-0.5`
to recover that trajectory. The former formation flow used a growth
timescale of `0.1`. Both defaulted to `maximum_cohort_age=2.0` and
`age_samples=40`. Pass these explicitly to reproduce their sampling.
For a uniform disk, read `disk.outer_radii[1]` and `disk.columns[1]` in
place of `disk.radius` and `disk.column`. Existing lists of independent
`DebrisClump` values still work with `CollisionDebris`.

## Forward model

This model places an asymmetric dust cloud in front of a resolved stellar disk.

```julia
import DustyCult

star = DustyCult.SceneBody(
    :star;
    mass=1.0,
    shape=DustyCult.Sphere(1.0),
    emitter=DustyCult.StellarPhotosphere(DustyCult.StarParams(
        R=1.0, limb_darkening=DustyCult.QuadraticLimbDarkening(u1=0.3, u2=0.2),
    )),
    motion=DustyCult.StaticMotion(),
)

field = DustyCult.AsymmetricGaussianDensity(
    peak_column=1.0,
    sigma_positive=0.35,
    sigma_negative=0.8,
    sigma_cross=0.45,
    angle=0.2,
)

dust = DustyCult.PowerLawMaterial(
    extinction_reference=2.0,
    albedo=0.05,
    reference_wavelength=550.0,
    absorption_index=1.2,
)

cloud = DustyCult.SceneMedium(
    :asymmetric_gaussian_cloud, field, dust;
    motion=DustyCult.LinearMotion(
        reference_time=0.0,
        position=(-1.0, 0.1, 1.0),
        velocity=(0.25, 0.0, 0.0),
    ),
)

settings = DustyCult.RenderSettings(
    source_grid_points=81,
    exposure_samples=5,
    include_single_scattering=false,
    include_thermal_emission=false,
)
scene = DustyCult.PhysicalScene((star,), (cloud,); settings)
monochromatic_flux = DustyCult.scene_monochromatic_flux(scene, 0.0, 550.0)
```

Set the numerical resolution once in `DustyCult.RenderSettings`. The scene
uses `source_grid_points` for both the observed and unobscured source flux.
For thermal emission, set `material_grid_points` and a fixed
`material_emission_extent` here. Supply an emission scale and either a
prescribed temperature or radiative equilibrium on the medium.

## Volumetric occultation

A `SceneMedium` accepts either a projected screen or a 3D density. Each
stellar ray starts on the visible surface and travels along world +z. The
renderer transforms both its origin and direction into the medium frame.
Only the part of a volume in front of the emitting point attenuates that
ray. A disk can therefore surround its source or occult it exactly edge-on.

```julia
import DustyCult as D

star = D.SceneBody(:primary; shape=D.Sphere(1.0),
    emitter=D.StellarPhotosphere(D.StarParams()))
disk = D.FlaredDisk3D(radius=1.9, inner_radius=0.4, scale_height=0.33,
    column=0.7, slope=1.0, flaring_index=1.1)
pose = D.LinearMotion(position=(0.,0.1,5.), velocity=(1.,0.,0.),
    orientation=D.axis_angle_orientation((1.,0.,0.), deg2rad(83.)))
dust = D.PowerLawMaterial(extinction_reference=1., absorption_index=1.3)
medium = D.SceneMedium(:disk, disk, dust; motion=pose)
settings = D.RenderSettings(source_grid_points=81, volume_samples=64)
scene = D.PhysicalScene((star,), (medium,); settings)
band = D.Bandpass("blue", [400.,460.,520.], [0.2,1.,0.2]; response_mode=:photon)
relative_flux(t) = D.scene_band_flux(scene, t, band) /
    D.unobscured_scene_band_flux(scene, t, band)
```

Use `D.AttachedMotion(host.motion, local_motion)` for a disk oriented relative
to the host's orbital frame. Use `D.SkyPlaneMotion(host.motion)` as the parent
if you specify the inclination relative to the sky yourself. Apply the
inclination once. The ray integral already accounts for the path length.

| Constructor | Local model and normalization |
| --- | --- |
| `UniformSphere3D`, `Ellipsoid3D` | Constant volume `density`, with `radius` or `semi_axes=(a,b,c)` |
| `GaussianCloud3D` | Triaxial Gaussian with `sigma=(sx,sy,sz)`, `peak_density` and a finite cutoff |
| `CylindricalDisk3D` | Face-on `column`, `radius`, optional `inner_radius` and `half_height` |
| `RingedDisk3D(radii, columns; half_height)` | Increasing outer radii, face-on columns and optional inner cavity. Zero columns make gaps |
| `FlaredDisk3D` | Radial column and Gaussian vertical density, normalized by outer `column` or integrated `dust_mass` |
| `WarpedDisk3D` | Flared disk with `warp_amplitude`, `phase`, `angular_speed` and `reference_time` |
| `Envelope3D` | Cored spherical power law with `radius`, `density` at the outer edge, `slope` and optional cavity |
| `DustTail3D` | Exponential along local +x from 0 to `length`, with `scale_length`, `sigma_y`, `sigma_z` and `peak_density` |
| `VolumeDensity3D(f; half_extents=(a,b,c))` | Custom nonnegative `f(x,y,z,t)` inside a local box |

For a flared disk let `u = sqrt((r² + core_radius²)/(radius² + core_radius²))`.
The column is `column * u^(-slope)` and the vertical standard deviation is
`scale_height * u^flaring_index`. Both normalizations refer to the outer
edge. The Gaussian is normalized over six scale heights on either side
of the local midplane. A disk with a cavity defaults to a pure power law.
A disk extending to the axis defaults to `core_radius=radius/4`. For a
warp the midplane displacement is
`warp_amplitude * (r/radius)^2 * sin(azimuth - phase - angular_speed*(t-reference_time))`.

Use matching length, density and opacity units. For example, lengths in cm
and dust density in g/cm³ give columns in g/cm², suitable for dust opacities
in cm²/g. A volume with `dust_mass` uses the same length and mass units.
For a single material the direct transmission is `exp(-kappa_ext(lambda) * column)`.
You can mix screens and volumes in a scene. Give different dust mixtures
separate media. `CompositeDensity` combines comoving fields with the same
material. `BoundedDensity` clips projected screens only.

- `D.volume_density(field,x,y,z,t)` samples a 3D field in local coordinates.
- `D.ray_column_density(field,origin,direction,t)` integrates from a local
  point toward the observer along the supplied direction. Three-tuples
  are accepted. Optional keywords are `minimum_distance` and `volume_samples`.
- `D.projected_column_density(field,x,y,t)` gives the full local face-on
  column of a volume. The local `medium_*` helpers use this same convention.

The band renderer reuses each pixel's body coverage and columns across
wavelengths. It recalculates geometry for every emitter, time, exposure
sample and model evaluation. Uniform solids, rings and Gaussian clouds have
analytic ray integrals. Other volumes use fixed Gauss–Legendre quadrature
per intersected interval. Refine `volume_samples` and `source_grid_points`
independently until fluxes and likelihood gradients converge. Thin structures
and sharply changing profiles can require extra samples. Hard edges can
make gradients unreliable when a boundary crosses a pixel.

The optional single-scattering approximation uses integrated columns.
For thermal emission set `material_emission_extent` large enough to cover
the projected volume. The renderer treats each volume as centered at its
midplane when ordering its emission with other bodies and media. Within
the volume it supports both isothermal slabs and local grain temperatures.

Run `julia --project=. examples/volume_eclipse.jl` for a synthetic two-band
circumsecondary eclipse. Append `--fit` for a short sampling check.
`julia --project=. benchmark/renderer.jl` compares integrated passbands with
independent wavelength calls and checks their flux and gradient agreement.

## Grain populations

Use a fixed `GrayMaterial`, `PowerLawMaterial` or `TabulatedDustMaterial`
as before, or let `GrainPopulation` calculate a new tabulated material from
single-size grain data. It works independently of heating and sublimation.

Run `julia --project=. examples/grain_population.jl` for a [2D and 3D
example](examples/grain_population.jl) with artificial optical constants.
Pass the path to a local DUSTY v2 `Lib_nk` directory as the only argument
to use Draine & Lee silicate and graphite. DustyCult needs only the files.
It does not call DUSTY, download data or require a separate Mie package.

```julia
import DustyCult as D

# Build once, outside the scene builder. Bulk densities [g/cm³] are inputs.
wave = 10. .^ range(log10(50.),log10(500_000.),length=401)   # nm
radii = 10. .^ range(-3.,1.,length=161)                       # μm
tables = D.dusty_grain_library(lib_nk_directory,wave,radii;
    densities=(silicate=3.5,graphite=2.24))

# Recompute these mass weights when the fitted parameters change.
material(p) = D.GrainPopulation(tables;
    composition=(silicate=p.f,graphite=1-p.f),
    a_min=p.a_min,a_max=p.a_max,q=p.q)
dust = material((f=0.7,a_min=0.005,a_max=0.25,q=3.5))
disk = D.SceneMedium(:disk,D.FiniteDiskDensity(radius=2.,column=1e-4),dust)
```

For a fit, call `material(p)` inside your `SceneFitSpec` builder. Keep
`0 ≤ f ≤ 1` and `first(radii) ≤ a_min < a_max ≤ last(radii)`. For instance,
use bounded transforms with disjoint ranges for the two radii. The default
number distribution is `dn/da ∝ a^(-3.5)` over 0.005–0.25 μm. To use a
different shape, replace `q` with a callable returning `dn/da`, e.g.
`distribution=a -> exp(-0.5*(log(a/0.1)/0.4)^2)/a`.

The population uses separate spherical grains with relative **dust mass**
fractions, normalized to sum to one. DUSTY's number fractions need a
conversion. For the same size distribution multiply each number fraction
by its bulk density, then normalize. For distinct size distributions use
each component's mean grain mass. This describes a mixture of grains.
It does not calculate the refractive index of a composite grain.

* `dusty_grain_library` loads the names in `densities`. Choose from
  `silicate`, `warm_silicate`, `cold_silicate`, `graphite`, `carbon` and
  `sic`. Graphite uses 2/3 perpendicular and 1/3 parallel cross sections.
  `D.read_grain_optics(path,wave,radii; density=...)` reads other DUSTY
  files with seven header lines and columns λ [μm], n and k. Check
  wavelength coverage. The reader rejects extrapolation by default.
  Only use `extrapolation=:constant` if extending the endpoint values of
  n and k is appropriate.
* `D.mie_grain_optics(wave,radii,n,k; density=...)` takes optical constants
  on your grid. It assumes homogeneous spheres in vacuum with k ≥ 0 and
  uses the Rayleigh limit when both x and |m|x are below 0.001, where
  x = 2πa/λ. See [Wiscombe (1980)](https://doi.org/10.1364/AO.19.001505).
* For external tables use `D.GrainOptics(wave,radii,κabs,κsca; asymmetry=g)`
  for mass opacities or `D.grain_efficiencies(wave,radii,Qabs,Qsca;
  density=ρ,asymmetry=g)` for dimensionless efficiencies. Tables have
  wavelengths along rows and radii along columns. Supply a single table
  to `GrainPopulation` or a named tuple of tables on a shared wavelength grid.

The mass opacity of one size is `3Q/(4ρa)` with a in cm. DustyCult
interpolates the opacity and scattering moment linearly in log radius
and integrates over each occupied interval with mass weight
`a^4 (dn/da) d(log a)`. The effective asymmetry is weighted by scattering
opacity. The resulting opacities [cm²/g] require dust columns [g/cm²].
Check convergence by refining both grids, especially for large grains.

## Optional dust physics

Each `SceneMedium` has three independent settings. All default to `nothing`.
The same settings work on a projected screen, a 3D field or a composite.
The raw input field is never mutated or renormalized. For example, a mass
supplied to `FlaredDisk3D` describes the distribution before any dust is lost.

| Keyword | Effect |
| --- | --- |
| `gravity` | Check or clip the material against radial limits about the medium's origin. |
| `equilibrium` | Calculate local grain temperature from the current positions of one or more illuminating bodies. Heating alone leaves direct transmission unchanged. |
| `sublimation` | Multiply the local column or density by a survival fraction before computing extinction, scattering and thermal emission. Requires a temperature from `equilibrium` or `temperature`. |

Run [the two-geometry example](examples/dust_physics.jl) with
`julia --project=. examples/dust_physics.jl`. It compares the same eclipse
with each effect switched on. Add `--fit` for a short synthetic sampling check.

```julia
import DustyCult as D

pair = D.BarycentricKeplerPair(primary_mass=8., secondary_mass=2.,
    semi_major_axis=16.53, inclination=pi/2, gravitational_constant=4pi^2)
motion = D.AttachedMotion(D.component_motion(pair,:secondary),
    D.LinearMotion(orientation=D.axis_angle_orientation((1.,0.,0.), deg2rad(-12.))))
dust = D.PowerLawMaterial(extinction_reference=1., absorption_index=1.3)
gravity = D.GravityConstraint(pair, :secondary; prescription=:tidal, mode=:truncate)
equilibrium = D.RadiativeEquilibrium(:primary=>70000., :secondary=>500.;
    length_unit_au=1., minimum_distance=0.02)
sublimation = D.DustSublimation(1500.; width=35.)

# Choose one of these two media in a scene with bodies :primary and :secondary.
screen = D.SceneMedium(:disk, D.FiniteDiskDensity(radius=4., column=0.45), dust;
    motion, gravity, equilibrium, sublimation)
volume = D.SceneMedium(:disk, D.FlaredDisk3D(radius=4., scale_height=0.5, column=0.45),
    dust; motion, gravity, equilibrium, sublimation)
D.gravity_report(volume)   # proposed extent, allowable interval and whether it fits
```

### Gravitational limits

The pair sets the radii in the orbit's length units. Attach the medium
to the correct host separately. Use `:primary` or `:secondary` for an outer
limit and `:circumbinary` for a central cavity about the barycenter.
Rebuild the constraint inside the scene builder when fitting orbital parameters.

- `prescription=:tidal` uses cylindrical edges for coplanar, prograde disks.
  With semimajor axis `a`, eccentricity `e`, host-to-companion mass ratio
  `q` and host mass fraction `f = q/(1+q)`, the stellar disk edge is
  `0.733 R_L(a) (1-e)^1.20 q^0.07`. The circumbinary cavity is
  `1.93 a (1+1.01 e^0.32) [f(1-f)]^0.043`. These are empirical estimates
  for `e ≤ 0.9` with `0.01 ≤ f ≤ 0.99` and `0.1 ≤ f ≤ 0.9` respectively.
  See [Pichardo et al. 2005](https://arxiv.org/abs/astro-ph/0501244) and
  [Pichardo et al. 2008](https://arxiv.org/abs/0809.1124). The constructors
  check these ranges. Use priors within them. Large tilts, pressure and
  viscous evolution can change the edges.
- `prescription=:roche` uses the [Eggleton volume-equivalent radius](https://adsabs.harvard.edu/pdf/1983ApJ...268..368E)
  `R_L(r) = 0.49 r q^(2/3) / (0.6 q^(2/3) + log(1+q^(1/3)))`.
  `prescription=:hill` gives `r (q/3)^(1/3)` for a low-mass host.
  Both use a spherical boundary and take `r = a (1-e)` as a periastron estimate.
- For user-defined limits use `D.GravityConstraint(inner_radius=0.2,
  outer_radius=3., geometry=:cylindrical)` or `geometry=:spherical`.
  Projected `FiniteDiskDensity` and `InnerWarpDensity` use their elliptical
  radial coordinate for the mask. Other screens use local `x,y`.

`D.hill_radius(a,host,other)`, `D.roche_lobe_radius(a,host,other)`,
`D.tidal_truncation_radius(a,host,other)` and
`D.circumbinary_inner_radius(a,m1,m2)` accept an `eccentricity` keyword.
`D.tidal_edges(pair)` returns all three tidal radii for a binary.

| Mode | If the disk extends outside the allowed interval |
| --- | --- |
| `:none` | Leave it unchanged. The report remains available. |
| `:warn` | Warn at medium construction and leave the proposed density intact. |
| `:truncate` (default when enabled) | Keep only material inside the limits. A ray with no surviving dust has zero dust optical depth. |
| `:reject` | Raise `DomainError` on direct rendering. Give the proposal zero likelihood during fitting or prior Monte Carlo. |

Warning and rejection compare nominal edges, including gaps at the center
of ringed disks. Specify `extent=(inner,outer)` for unbounded or custom
fields without known edges, or to override a conservative bounding box.
Rejection counts out-of-bounds draws as zero in the original prior average.
For NUTS, a hard cutoff may cause divergences. A smoother parameterization
uses `SceneParameterSpec(...; transform=:bounded, lower=0., upper=1.)`
for a fraction and sets `radius = p.fraction * gravity.outer_radius`.
Choose its prior explicitly because this changes the distribution on radius.

### Heating and sublimation

The original `RadiativeEquilibrium` model adds incident fluxes before taking the fourth root.
In SI units, `T⁴ = q_ratio × sum(Lᵢ/dᵢ²) / (16π σ_SB)`. The default
`q_ratio=1` describes black grains. A constant incident-to-emitted
absorption efficiency ratio provides a grey correction. See
[Monnier & Millan-Gabet 2002](https://arxiv.org/abs/astro-ph/0207292).
Pass bolometric luminosities in solar units explicitly. They are independent
of the optical emitters and filter normalization. Set `length_unit_au` to
the number of AU per scene length. Distances are floored at the larger
of the source radius and `minimum_distance` in scene units.

```julia
D.equilibrium_temperature(1., 1.)               # 278.33 K at 1 AU
D.equilibrium_temperature([1.,4.], [1.,2.])    # two luminosities and distances
D.sublimation_radius(70000., 1500.)            # single source, result in AU
D.dust_survival_fraction(1500., sublimation)   # 0.5 for a smooth transition
```

Setting `sublimation=1500.` gives a sharp cutoff at and above 1500 K.
A positive `width` in kelvin gives `1/(1+exp((T-Tsub)/width))` and supports
smooth gradients. For prescribed temperatures, use e.g.
`temperature=t -> 1400 + 200sin(t)` in place of `equilibrium`.
This model responds instantaneously. It omits shielding of the heating
radiation, backwarming and destruction or reformation timescales.

A screen samples its actual plane intersection. Use a circular field and
a 3D pose for a tilted thin disk so that distances to the heaters reflect
the tilt. A pre-flattened screen alone supplies no line-of-sight depth.
Volumes integrate only surviving material. Sharp fronts use an analytic
spherical cut for one heater and numerical crossings of the summed flux
for multiple heaters. Resolve smooth transitions by increasing
`volume_samples` and check convergence of the image grid separately.

To include thermal light, set `emission_scale > 0` and a suitable
`material_emission_extent`. Equilibrium layers emit in order from far to
near, with absorption by foreground layers in that medium. Their Planck
radiances share a fixed normalization at `thermal_reference_wavelength`
and `equilibrium.reference_temperature` (default 1500 K). The overall flux
scale is a model parameter. Prescribed isothermal media retain the original
slab normalization.

Inspect the result with `D.dust_conditions(scene,:disk,(x,y,z),t)` in
**medium-local coordinates**. Its `retained` field is a multiplier on the
input density. For composite screens it gives the surviving fraction of the
weighted column. When screen and volume material share a point but have
different gravity masks, `retained` is `missing` if the fractions differ.
Use `screen_retained` and `volume_retained` at those points.
`D.scene_column_density(scene,:disk,(x,y,z),t)` integrates
the surviving column from a **world-space** point toward the observer.
The standalone field and `medium_*` helpers continue to describe the
input profile and prescribed properties outside a scene.

### Spectral heating

Select `SpectralEquilibrium` in place of `RadiativeEquilibrium` to calculate
heating from each star's intrinsic spectrum and the material's absorption
opacity. It works with existing materials and with grain populations.
Omit `equilibrium` to disable heating. Omit `sublimation` to keep all the
dust while calculating its temperature.

```julia
# Use the dust from the grain population example or any tabulated material.
sed = D.BlackbodySourceSpectrum(temperature=5800.)
# For PHOENIX, use the unreddened Fλ shape instead, e.g.
# sed = D.TabulatedSourceSpectrum(wavelength_angstrom ./ 10, surface_flux_per_angstrom .* 10)
star = D.SceneBody(:primary;shape=D.Sphere(1.2),
    emitter=D.StellarPhotosphere(D.StarParams(R=1.2);spectrum=sed))
heat = D.SpectralEquilibrium(:primary=>70000.)  # bolometric luminosity [Lsun]
law = D.DustSublimation(1500.;width=40.)        # K
field = D.CylindricalDisk3D(radius=2.,half_height=0.5,column=1e-4)
medium = D.SceneMedium(:disk,field,dust;motion=D.StaticMotion(z=15.),
    equilibrium=heat,sublimation=law)
scene = D.PhysicalScene((star,),(medium,))
D.dust_conditions(scene,:disk,(0.,0.,0.))
D.equilibrium_temperature(70000.,15.,dust,sed)   # one star at 15 AU
D.sublimation_radius(70000.,1500.,dust,sed)     # AU, one unshielded star
```

The emitter supplies the spectrum by default. If the observed spectrum
includes foreground extinction, override the heating spectrum with
`D.SpectralEquilibrium(:primary=>70000.; spectra=(primary=intrinsic_sed,))`.
The same option lets a companion heat the disk even when its optical light
is omitted. Each positive-luminosity source needs a tabulated or blackbody
spectrum. A second source can be supplied as another `id=>luminosity` pair.

The solver balances absorbed starlight against thermal emission,

```math
T^4 \langle \kappa_{\rm abs}\rangle_{B_\lambda(T)}
= \sum_i \frac{L_i \langle \kappa_{\rm abs}\rangle_{F_{\lambda,i}}}
{16\pi\sigma_{\rm SB} d_i^2}.
```

Each mean is weighted by energy per wavelength and divided by the integral
of its weighting spectrum. Scattering is excluded. Use a broad intrinsic
stellar spectrum covering the heating wavelengths. The stellar flux scale
cancels. By default the opacity table must cover the tabulated stellar
spectrum. Planck integrals use the material's usual constant endpoint
opacities outside its table, so include the infrared cooling range too.
A table limited to the observed filters is unsuitable for this calculation.

The scene stores the stellar means and an inverse cooling curve. Its
default grid has 513 logarithmically spaced temperatures from 1 to 100,000 K.
Set `temperatures` to refine or extend it. The renderer interpolates in
log power and log temperature and rejects requests outside the grid.
Rebuild the scene after changing a spectrum, luminosity or material.
The standalone radius uses the Planck integral directly at the threshold.

Each medium has one effective temperature at each point. Give populations
separate media if they need different temperatures or survival laws.
The sublimation temperature remains an explicit physical input. Both
heating models assume direct illumination, with no attenuation between
the heaters and the grains and no heating by surrounding dust.

## Orbits and bounded material

`DustyCult.CircularOrbit` provides a directly specified periodic trajectory.
`DustyCult.KeplerOrbit` derives the period from semimajor axis, total mass, and the
caller-supplied gravitational constant. It uses `AstroLib.kepler_solver` to find
the eccentric anomaly. `DustyCult.BarycentricKeplerPair` gives mutually consistent
primary and secondary motions.

```julia
pair = DustyCult.BarycentricKeplerPair(
    primary_mass=1.0,
    secondary_mass=0.2,
    semi_major_axis=5.0,
    eccentricity=0.35,
    inclination=pi / 2,
    gravitational_constant=1.0,
)

primary_motion = DustyCult.component_motion(pair, :primary)
secondary_motion = DustyCult.component_motion(pair, :secondary)
```

Use `DustyCult.BarycentricKeplerPair` when the two bodies must be dynamically coupled.
For independent `DustyCult.KeplerOrbit` objects, supply the correct total mass and
coordinate their phases yourself. `DustyCult.PhysicalScene` checks each barycentric
component's mass and the consistency of built-in emitters with their shapes.

Use `DustyCult.Sphere` for a circular stellar or planetary silhouette,
`DustyCult.OblateSpheroid` for a rotationally flattened body, and
`DustyCult.RocheEllipsoid` for a triaxial approximation.
`DustyCult.CompanionLockedMotion` keeps a Roche-distorted body's long axis
pointed toward its companion. Its angular velocity follows changes in the
orbital plane, so custom velocity functions must support time derivatives
with ForwardDiff. The `body_edge_softness` parameter in
`DustyCult.RenderSettings` controls differentiable anti-aliasing of compact
edges. Set it to zero for an exact hard raster boundary.

To make a projected density field follow a star or planet, set its motion to
`DustyCult.AttachedMotion(DustyCult.SkyPlaneMotion(host.motion), local_motion)`.
This keeps the host's translation and projected position angle without applying
its inclination twice. For circumbinary material, use `pair.barycenter_motion`
in place of `host.motion`. For a three-dimensional component that follows the
host's full orientation, use `DustyCult.AttachedMotion(host.motion, local_motion)`.

Use any profile of `DustyCult.FiniteDiskDensity` or another projected field
as the bounded material.
`DustyCult.BoundedDensity` can place a smooth, finite elliptical truncation
around any projected field. Host attachment and finite support are explicit.
Use a [gravity constraint](#gravitational-limits) to enforce a physical limit.

A projected circumprimary screen at the stellar center lies behind the front
photosphere. Give `local_motion` a positive z offset large enough to put the
screen in front of the photosphere.

## Limb darkening

The source spectrum sets the light available at each wavelength. Limb
darkening distributes that light across the star. Choose one profile with
the `limb_darkening` keyword on `DustyCult.StarParams`.

For a wavelength-independent profile, use the quadratic law. Both coefficients
default to zero, giving a uniform disk.

```julia
ld = DustyCult.QuadraticLimbDarkening(u1=0.3, u2=0.2)
params = DustyCult.StarParams(R=1.0, limb_darkening=ld)
```

For a spherical star and a smooth screen, use
`DustyCult.StellarPhotosphere(params; quadrature=:polar)`. With
`source_grid_points=n`, this gives `n` Gauss–Legendre nodes in `mu` and
`2n` equally spaced azimuths. The default remains a Cartesian grid.
Check convergence of the total log likelihood as well as individual fluxes,
especially for sharp boundaries or many correlated measurements.

For a wavelength-dependent profile, supply specific intensities from a
stellar atmosphere. Each row corresponds to a wavelength in the same units
as the bandpasses. Columns run from the limb (`mu=0`) to the center
(`mu=1`), where `mu` is the cosine of the angle between the local surface
normal and the line of sight. These numbers illustrate the table layout.

```julia
wavelengths = [400., 550., 800.]  # nm
mu = [0., 0.25, 0.5, 1.]
intensities = [
    0.20  0.45  0.70  1.00
    0.35  0.55  0.78  1.00
    0.50  0.68  0.85  1.00
]
profile = DustyCult.TabulatedLimbDarkening(wavelengths, mu, intensities)
params = DustyCult.StarParams(R=1., limb_darkening=profile)
spectrum = DustyCult.TabulatedSourceSpectrum(wavelengths, [1.2, 2.3, 1.8])
photosphere = DustyCult.StellarPhotosphere(params; spectrum)
brightness_factor = DustyCult.limb_darkening(profile, 0.4, 500.)
```

Both axes must increase strictly and contain at least two samples. Include
both endpoints of `mu` and cover every wavelength used in the filters.
Intensities must be finite and nonnegative with positive flux in every row.
DustyCult normalizes each row to unit projected mean, then interpolates
linearly in wavelength and `mu`. The source spectrum can use a different
wavelength grid. A disk-integrated spectrum alone cannot supply the angular
profiles.

`I0` sets the disk-mean intensity scale before gravity darkening. For a
quadratic profile with a known central intensity, use
`I0 = central_intensity * (1 - u1/3 - u2/6)` in the continuous disk limit.
The renderer also normalizes on the actual stellar grid at each wavelength,
so changing the limb profile preserves the unobscured stellar flux. Spots,
additional emission and occultations can still change the observed flux.

## Gravity darkening and intrinsic variability

Gravity darkening is part of the stellar surface and therefore composes with
every foreground body and medium:

```julia
gravity = DustyCult.GravityDarkeningParams(
    rotation_fraction=0.7,
    beta=0.2,
    inclination=1.2,
    position_angle=0.35,
    polar_temperature=8000.0,
)

star = DustyCult.StarParams(
    R=1.0,
    limb_darkening=DustyCult.QuadraticLimbDarkening(u1=0.3, u2=0.2),
    gravity_darkening=gravity,
)
```

For a gravity-darkened `DustyCult.StellarPhotosphere` on a matching
`DustyCult.OblateSpheroid`, `gravity.inclination` and `gravity.position_angle`
orient both the emitting surface and the opaque projected silhouette. This
keeps the luminous and occulting limbs aligned. The body motion supplies the
centroid. Spot contrast uses the stellar blackbody's `wavelength_unit_m`
or the unit from gravity darkening when it supplies the temperature.
If both are present, their wavelength units must agree.

`DustyCult.StellarPhotosphere` accepts `DustyCult.SpotMap`,
`DustyCult.PulsationMode`, `DustyCult.PulsationModes`, or
`DustyCult.AccretionVariability`. `DustyCult.DiskSurfaceEmitter` accepts
`DustyCult.DecretionVariability`. These variations are evaluated on the
resolved source surface before foreground transfer, so they can be fitted
jointly with an occulter.

## Prepared light curves

Pass one target at a time. Apply quality cuts and convert times and
measurements to consistent units before constructing the observation set.

```julia
import DustyCult

time = [0.0, 0.1, 0.2]
flux = [1.0, 0.86, 0.97]
errors = [0.02, 0.03, 0.02]
obs = DustyCult.ObservationSet(time, flux, errors; band="g")
g = DustyCult.Bandpass("g", [450., 500., 550.], [0.2, 1., 0.2])
calibration = DustyCult.PhotometricCalibration(Dict("g" => g))
dataset = DustyCult.PhotometricDataset(obs, calibration)
```

The built-in renderer uses `DustyCult.PhotometricDataset`. Custom predictors can also
use `DustyCult.ObservationSet` directly. Select table columns explicitly, for example
`DustyCult.ObservationSet(df.time, df.flux, df.flux_error; band=df.filter)`.

`DustyCult.ObservationSet` validates every row. Supply equal-length arrays for `time`,
`value` and `uncertainty`. Detections require a finite time, a finite value
and a finite positive uncertainty. The six keywords `band`, `exposure_seconds`,
`value_kind`, `censoring`, `lower_bound` and `upper_bound` each accept a single
value or one per row. Set `value_kind` to `:relative_flux` (the default),
`:magnitude`, `:flux_density` or `:absolute_flux`. Exposures default to
instantaneous with no censoring. Row numbers refer to the arrays you supplied.

For a limit, set `censoring=:upper` or `:lower` in the stored units and
supply the threshold as the measurement. Set `censoring=:interval` with
`lower_bound` and `upper_bound` for a bounded interval. A flux upper limit
is a magnitude lower limit. A limit with a `NaN` error requires an explicit
noise scale in the calibration before fitting.

## Source spectra

Pass one of three spectra to `DustyCult.StellarPhotosphere`,
`DustyCult.UniformEmitter`, or `DustyCult.PlanetEmitter` with the `spectrum` keyword.

- `DustyCult.GraySourceSpectrum()` is the default. It gives every wavelength the same brightness factor.
- `DustyCult.BlackbodySourceSpectrum` describes thermal emission at a temperature in kelvin.
- `DustyCult.TabulatedSourceSpectrum` takes a sampled spectrum such as a PHOENIX model.

```julia
stellar = DustyCult.BlackbodySourceSpectrum(temperature=6000.)
warm_dust = DustyCult.BlackbodySourceSpectrum(
    temperature=800., emissivity_index=1.5, reference_wavelength=4600.,
)
```

The blackbody spectrum equals one at `reference_wavelength` (550 nm by default).
The default `emissivity_index=0` gives an ordinary Planck spectrum. An index
of β multiplies it by `(λ / λ_ref)^(-β)`. Disk and envelope emitters both
default to a 4600 nm reference wavelength, with indices of 0 and 1 respectively.

### Using a tabulated spectrum

Read a PHOENIX spectrum in your analysis script and pass its wavelength and
flux density (`F_lambda`) arrays to the emitter. For example, convert a table
in angstroms and flux per angstrom to nanometers and flux per nanometer.

```julia
wavelength_angstrom = [4000., 5000., 7000.]
flux_per_angstrom = [1.2e-14, 2.3e-14, 1.8e-14]
spectrum = DustyCult.TabulatedSourceSpectrum(wavelength_angstrom ./ 10, flux_per_angstrom .* 10)
photosphere = DustyCult.StellarPhotosphere(DustyCult.StarParams(); spectrum)
```

Supply at least two strictly increasing, positive wavelengths and one finite,
nonnegative flux per wavelength. DustyCult linearly interpolates the spectrum
at each bandpass wavelength and raises an error outside the table. The supplied
flux scale multiplies the surface brightness. For a single star seen through
an extinguishing screen, the scale cancels in relative flux. If your spectrum
already includes foreground reddening, apply only the additional occultation
in the scene.

For a pure power law, tabulate `(wavelengths ./ reference_wavelength) .^ index`
at the wavelengths used by your filters. Use `DustyCult.PowerLawMaterial` for
the wavelength dependence of dust opacity.

## Bandpasses and calibration

Supply a response curve for each band as two equal-length arrays. Pass
strictly increasing wavelengths in nanometers and their corresponding
nonnegative throughputs. Use `response_mode=:energy` (the default) for
energy responses or `:photon` for photon-counting responses.
The default integrates point samples with trapezoids. For flux densities
averaged over wavelength bins, supply `bin_widths` in nm. This preserves
the integration widths where adjacent bins have very different sizes.

For multiple bands, match the labels on the measurements to your curves.

```julia
blue = DustyCult.Bandpass("blue", [400., 450., 500.], [0.2, 1., 0.2])
red = DustyCult.Bandpass("red", [600., 650., 700.], [0.2, 1., 0.2])
magnitudes = DustyCult.ObservationSet(
    [0.0, 0.0, 0.1], [12.0, 11.5, 12.2], [0.02, 0.03, 0.02];
    band=["blue", "red", "blue"], value_kind=:magnitude,
)
multiband_calibration = DustyCult.PhotometricCalibration(
    Dict("blue" => blue, "red" => red);
    baseline_values=Dict("blue" => 12.0, "red" => 11.5),
)
multiband = DustyCult.PhotometricDataset(magnitudes, multiband_calibration)
```

Use a dictionary of bandpasses keyed by the exact `band` labels. If two
instruments share a filter name but need different calibrations, give them
distinct labels such as `g1` and `g2`.

Supply measured durations as `exposure_seconds` on `DustyCult.ObservationSet`.
Set `time_unit_seconds` on `DustyCult.PhotometricCalibration` to the number
of seconds in one unit of observation time (86400 for days by default).
The scene's `exposure_samples` controls how many midpoints to average across
each exposure. It defaults to one. Instantaneous measurements always use
the central time.

Magnitude rows default to a baseline-plus-flux-ratio calibration. Absolute
flux-density work can select `:direct` calibration with an explicit scale;
zero-point magnitudes can select `:magnitude_zero_point` and supply
`magnitude_zero_point_fluxes`. The mapping is
`m = -2.5log10(scale * raw_scene_flux / F0)`, so `scale * raw_scene_flux` and
`F0` must have the same physical units. Use `censoring_uncertainties` to
specify a positive error scale for limits without a reported error.

## Time-resolved spectra

`DustyCult.scene_spectrum(scene, t, wavelengths)` returns the emergent flux
density in input wavelength order. It uses the same rays, stellar intensities,
foreground attenuation and optional scattered and thermal light as photometry.
At one time it computes geometry once per emitter for the wavelength grid.
With `exposure_seconds` and `time_unit_seconds` it averages the scene spectrum
over the exposure before applying any instrument response. For a bandpass
`b`, the dot product of `b.weights` and the spectrum on `b.wavelengths`
reproduces `scene_band_flux`.

Give each observation a unique ID and the wavelengths needed by its response
in nm. A matrix row already includes its quadrature and throughput weights.
It may have signed entries and DustyCult applies it as supplied. A callable
can also implement a nonlinear calibration or normalization. For example,
the following two illustrative visits use the same three model wavelengths.

```julia
import DustyCult as D
wave = [500., 501., 502.]
response = [0.8 0.2 0.; 0. 0.3 0.7]
flux_visit = D.SpectralVisit("blue/001", 0.1, wave, response, [1.2, 1.1];
    covariance=[0.04 0.01; 0.01 0.03])
normalized = D.SpectralVisit("line/002", 0.2, wave,
    f -> [2f[2] / (f[1]+f[3])], [0.96]; uncertainty=[0.03])
data = D.JointDataset(nothing, [flux_visit, normalized])
```

Replace `nothing` with a `PhotometricDataset` to fit both kinds of measurements
together. All visits use the same time system and the photometric time unit
(default days). Use `predict_observations(scene, data)`, `fit_scene(data, spec)`
and the regular posterior helpers. The likelihood sums across visits and
photometric measurements. Each visit accepts exactly one of
`uncertainty` (standard deviations), `covariance` (positive definite, factored
once) or `loglikelihood = (observed, predicted) -> ...` returning a scalar
log density, including its normalization. For smooth models keep responses
and log densities compatible with ForwardDiff.

If a response is physically undefined for a proposal, such as normalization
at zero continuum flux, throw `D.UndefinedSpectrum("zero continuum")` in
that response. The sampler rejects the proposal. Direct prediction reports
the error. Response channels must be finite, and log densities must return
a real scalar that is finite or `-Inf`.

Predictions and `scene_observed(data)` are flat, with photometric rows first.
Use `prediction[data.spectral_ranges[i]]` for the channels of `data.visits[i]`.
`length(data)`, `scene_times(data)`, time windows, group labels and pointwise
log likelihoods count one unit per photometric measurement and one per
complete spectrum. This keeps correlated channels together in cross-validation.
Use the same group label for instruments you want to hold out together.

Supply the instrument model in the target analysis. The default photosphere
does not Doppler shift individual surface elements. Apply the appropriate
velocity shift, resolution, continuum treatment and channel mask to the
model before comparing it with measurements. A normalized spectrum alone
cannot constrain a wavelength-independent loss of light. Avoid counting a
spectrum and synthetic photometry derived from it as independent data.

## Shadow imaging

Use this when you know the star and have a candidate track across its disk,
but want to fit a map instead of prescribing a cloud or ring profile. Run
`julia --project=. examples/shadow_imaging.jl` for a synthetic two-filter
example. Add `--fit` to sample the joint posterior. The [example](examples/shadow_imaging.jl)
generates the input with the full scene renderer and starts from a blank map.
It repeats the single-band fit with a 10% slower and narrower screen to show
how the inferred map depends on the assumed geometry.

### From a screen to a design matrix

Given a luminous `star` and a prepared `PhotometricDataset` called `dataset`,
put the grid in a `SceneMedium` like any other projected field. Here the
star has unit radius. The screen moves one stellar radius per time unit.

```julia
import DustyCult

grid = DustyCult.PixelatedDensity(zeros(2, 3); x_extent=1.5, y_extent=0.85)
material = DustyCult.PowerLawMaterial(extinction_reference=1.,
    reference_wavelength=750., absorption_index=1.4)
path = DustyCult.LinearMotion(position=(0., 0.32, 2.), velocity=(1., 0., 0.))
screen = DustyCult.SceneMedium(:screen, grid, material; motion=path)
settings = DustyCult.RenderSettings(source_grid_points=64, exposure_samples=3)
scene = DustyCult.PhysicalScene((star,), (screen,); settings)
design = DustyCult.shadow_design(scene, dataset, :screen)
```

Each entry of `grid.columns[iy, ix]` is a nonnegative line-of-sight dust
column. The first row lies at negative local y. Columns increase toward
positive x. The extents are half-widths. Each rectangular cell contains its
lower edges and excludes its upper edges. The column vanishes outside the grid.
The renderer uses these values. The design uses only the grid geometry and
computes the light reaching the observer with the target transparent.

Row `i` of `design.matrix` corresponds to observation `i`. Column `j` gives the
flux that cell `vec(grid.columns)[j]` would block if opaque. The matrix uses
the same stellar grid, limb darkening, variability, other foreground bodies
and media, exposure averaging and filter weights as the renderer. For a
wavelength-independent blocked fraction map `opacity` in [0, 1], the predicted
linear flux is

```julia
linear_flux = design.baseline - design.matrix * vec(opacity)
```

Here `baseline` can vary with time. Magnitude rows give a flux ratio for
baseline magnitudes or calibrated flux for zero-point magnitudes, before
applying the logarithm. For physical dust columns,
use `DustyCult.predict_shadow(design, columns)`. This applies
`exp(-κ(λ) * column)` at every sampled wavelength, then combines the light
and returns each measurement in its original units.

### Single-band reconstruction with SART

```julia
image = DustyCult.sart(design; band="red", smoothness=0.01, maxiter=5000)
image.opacity
image.covered
image.converged, image.iterations, image.max_change, image.chi2
```

This implementation of the simultaneous algebraic reconstruction technique
uses the rectangular response directly. It follows the shadow imaging problem
of [Sandford & Kipping (2019)](https://doi.org/10.3847/1538-3881/aaf565).
Each iteration divides the residual by the row's total response, weights by
inverse measurement variance, and averages corrections according to each
cell's weighted coverage. Values are projected onto [0, 1]. A positive
`smoothness` penalizes differences between horizontal and vertical neighbors
with coverage. The default is zero. No reflection symmetry is imposed.

SART needs flux detections in one filter. Omit `band` for single-band data.
`image.predicted` and `image.residuals` follow `image.indices` in the original
dataset. Cells with no coverage are flagged and stored as zero. A
broadband reconstruction gives an effective blocked fraction. Where the dust
law and stellar colors vary across the band, a single fraction per cell can
only approximate the full wavelength integral. You can also call
`DustyCult.sart(A, flux, errors; shape=(ny, nx), baseline=baseline)` with a
custom response matrix. The default baseline for this form is unity.

### One Bayesian column map across filters

```julia
fit = DustyCult.fit_shadow(design; median_column=0.2, log_std=1.,
    correlation_length=0.6, n_chains=4, n_adapt=750, n_samples=1000)
fit.column_intervals.median
fit.column_intervals.lower, fit.column_intervals.upper
fit.diagnostics
draw = first(fit.predictive_draw_indices)
prediction = DustyCult.predict_shadow(design, fit.column_maps[:, :, draw])

# Can the upper cell trade dust with the lower one in the same grid column?
using Statistics: cor
cor(fit.column_maps[1, 1, :], fit.column_maps[2, 1, :])
```

This fits the original observations, including magnitudes and limits. No
SART result is required. Set `median_column` in the units paired with your
material opacity. The log columns have a Gaussian prior with natural-log
standard deviation `log_std` and correlation
`exp(-(|Δx| + |Δy|) / correlation_length)` in the grid's local coordinates.
Zero correlation length gives independent cells. The length is in scene
units. Both prior settings are fixed during sampling.

`fit.column_maps[iy, ix, draw]` retains every draw in posterior table order.
Intervals are marginal 16th, 50th and 84th percentiles. Inspect individual
draws alongside the median. The same curve may admit very different maps.
`fit.sensitive` flags pixels that can directly change the data. Other pixels
can still be correlated with measured ones through the prior. Use
`DustyCult.shadow_model(design; median_column=...)` for the underlying Turing model.

### Interpretation and checks

- A design holds the trajectory, material and scene fixed. Rebuild it when
  changing them or the dataset. A faster, wider cloud can produce a similar
  dip to a slower, narrower one. Try several plausible speeds, impact
  parameters, resolutions and prior lengths before interpreting gaps.
- For a central crossing of a radially symmetric star, reflecting the grid
  across the track can leave every flux unchanged. Check correlations between
  pixels in `fit.column_maps`. A correlation close to −1 means that adding
  dust to one cell tends to require removing it from the other. Even well-mixed
  chains and a close fit to the light curve can leave the shape ambiguous.
- The matrix samples cell boundaries by source quadrature. Increase
  `source_grid_points` and `exposure_samples` until predictions stabilize.
  An even source grid avoids placing a central ray exactly on the dividing
  line of two reflected rows. Hard cell boundaries make position gradients
  unsuitable for fitting a moving grid with NUTS.
- The cached calculation supports direct extinction. Disable single
  scattering, thermal light from media and sublimation of the target screen.
  The regular scene renderer can still use a pixel field with those effects.

## Explicit dip windows

Build a `DustyCult.EventWindow` for each dip using the same time units as the
observations. The candidate ID labels the target in the event results.
Rows are selected by time alone. For the single-band `dataset` above, use
one window spanning the three measurements.

```julia
window = DustyCult.EventWindow("star1", "dip1", 0.0, 0.2; t_peak=0.1)
windows = DustyCult.EventWindowSet([window])
```

All windows in a `DustyCult.EventWindowSet` must have the same candidate ID
and distinct event IDs. Windows cannot overlap or share a boundary. You can
supply boundary flags, recovery status, a vector of `(start, stop)` pairs as
`gap_intervals`, and a `metadata` dictionary.

Define a function in your analysis script for each model you want to fit.
Each function accepts `(window, event_data)` and returns a
`DustyCult.SceneFitSpec` with the scene constructor and priors for that target.

```julia
import Random

result = DustyCult.fit_event_windows(
    dataset,
    windows,
    make_gaussian_fit_spec;
    n_samples=1000,
    n_adapt=1000,
    n_chains=4,
    rng=Random.MersenneTwister(42),
)
fit = result.fits[("star1", "dip1")]
```

To fit several models on every dip, pass a dictionary of builder functions to
`DustyCult.fit_event_model_grid`. The grid visits windows in time order.
For each window, it selects the data once and fits each model in alphabetical
order by label. Set `compare=true` to compute WAIC and PSIS-LOO for each dip.

```julia
builders = Dict(
    "gaussian" => make_gaussian_fit_spec,
    "curtain" => make_curtain_fit_spec,
)
grid_result = DustyCult.fit_event_model_grid(dataset, windows, builders; compare=true)
curtain_fit = grid_result.fits[("star1", "dip1")]["curtain"]
comparison = grid_result.comparisons[("star1", "dip1")]
```

Both functions retain the original windows in `result.windows`. When fitting
one model, use `result.fits` directly. The grid leaves `comparisons` empty
unless you request comparisons and supply at least two models. Pass `context_selector` to
either function to include extra rows, such as a quiescent baseline.

Batch fits stop at the first error, including an empty selection. Choose
which dips to fit when constructing the `DustyCult.EventWindowSet`. To save
each fit as it finishes or restart a long run, loop over the desired windows
in your analysis script and call `DustyCult.slice_event_window` followed by
`DustyCult.fit_scene`.

`DustyCult.leave_one_event_out_refits` trains on all measurements outside
each held-out window, including any baseline rows. Its builder receives
`(held_out_window, training_data)`. For each posterior draw, a two-argument
scene builder also receives the training data. Custom predictors receive the
held-out rows and should use only prediction inputs such as time, band and
exposure. Leave measured fluxes and magnitudes to the scoring step.
The returned `scores` table reports
the joint predictive log density of each dip and the sum and mean of the
pointwise log densities. Each `held_out_loglikelihoods` matrix is keyed by
the same `(candidate_id, event_id)` as the training fit.

`DustyCult.fit_event_series` implements conditional partial pooling with shared
hyperparameters and event parameters keyed by `(candidate_id, event_id)`.
`DustyCult.HierarchicalEventSeriesSpec` takes the complete
`DustyCult.EventWindowSet` so the joint fit retains the exact windows used.
Both shared and event parameters reserve `draw_index` for posterior metadata.
Event parameters also reserve `candidate_id` and `event_id`. These restrictions
apply to sampled and physical names.
Each window provides its boundary flags, recovery status, and gap intervals
to your function. Every row in the selected window enters the built-in likelihood.
DustyCult never invents unobserved recovery measurements.

## Inference and comparison

`DustyCult.SceneFitSpec` maps sampled values into a complete
`DustyCult.PhysicalScene`. This makes the same Turing/NUTS likelihood
usable for compact bodies, dust fields, extended emitters, intrinsic
variability, and joint scenes. It supports normal measurements plus upper,
lower, and interval censoring.

ForwardDiff NUTS is the default. For this sampler, `n_adapt` sets the adaptation
length and the number of initial draws discarded per chain. Custom samplers
control their own adaptation. Midpoint source quadrature, softened compact
body edges, and softly feathered spot defaults keep the standard paths
differentiable. Exact body edges (`body_edge_softness=0`), exact spot edges
(`edge_width=0`), or other hard support changes require an explicit
non-gradient sampler. In particular, sampled stream/ejecta/debris launch times
cross hard temporal onsets at observation epochs; constrain those priors away
from an epoch, soften the physical onset in a custom field, or use a
non-gradient sampler.

### Fitting an epoch relative to a reference date

Use `transform=:affine` to sample near zero while keeping the scene on
the same time axis as the photometry. This example gives the eclipse
midpoint a Gaussian prior centered on JD 2,460,000 with a standard
deviation of five days.

```julia
import DustyCult
using Distributions: Normal

epoch = DustyCult.SceneParameterSpec(
    :z_t0, :t0, Normal(); transform=:affine, offset=2_460_000.0, scale=5.0,
)
```

Include `epoch` in the parameter list for `SceneFitSpec`. DustyCult samples
`z_t0` from a standard normal prior and computes `t0 = 2_460_000 + 5 * z_t0`.
The scene builder receives the Julian date as `p.t0`, which you can use in
`DustyCult.LinearMotion(reference_time=p.t0, ...)`.
The fit stores the draws in `fit.sampled_samples.z_t0` and the dates in
`fit.samples.t0`. Observation times, event windows and calibration epochs
stay unchanged.

In general, `physical = offset + scale * sampled`. The defaults are
`offset=0.0` and `scale=1.0`. Both must be finite and the scale must be
nonzero. For offsets sampled directly in days, use `Normal(0, 5)` and omit
`scale`. A `HierarchicalEventParameterSpec` uses the same offset and scale
for all events, with each conditional prior defined on the sampled value.

### Diagnostics and model comparison

`fit.diagnostics` gives one row per physical parameter. DustyCult uses
MCMCDiagnosticTools.jl to compute rank-normalized R̂ (`rhat`), bulk and tail
effective sample sizes (`ess_bulk`, `ess_tail`), and the Monte Carlo standard
error of the posterior mean (`mcse`). R̂ is missing for a single chain or
fewer than four draws per chain. ESS and MCSE are missing for fewer than ten
draws per chain. `fit.chain_rows[draw, chain]` indexes the posterior tables.

Model comparison uses every retained draw. A fit with four chains of 1,000
draws uses all 4,000 even when `n_predictive_draws=200` or `nothing`. The
comparison reuses any likelihoods saved for plotting and evaluates the remaining
draws on demand. The full log likelihood array has dimensions
`(draw, chain, observation)`.

```julia
fit.diagnostics
scores = DustyCult.scene_information_criteria(fit)
comparison = DustyCult.compare_scene_fits(grid_result.fits[("star1", "dip1")])
```

`compare_scene_fits` ranks by WAIC and reports a separate `loo_rank`.
PosteriorStats.jl computes PSIS-LOO, including the estimated predictive
log density (`elpd_loo`), its standard error (`elpd_loo_se`), and the
effective parameter count (`p_loo`). Check `loo_reliable` before using
the scores. A Pareto shape above 0.7 or an undefined diagnostic flags the fit.
Use `DustyCult.scene_grouped_information_criteria(fit, event_ids)` to score
whole events together. For repeated dips, prefer
`DustyCult.leave_one_event_out_refits` when the approximation is unreliable.

For marginal likelihoods, pass `DustyCult.compare_scene_evidence` a dictionary
mapping string labels to `DustyCult.SceneFitSpec` values. For a single dip,
use the same observations and builder functions as above.

```julia
event_data = DustyCult.slice_event_window(dataset, window)
models = Dict(
    "gaussian" => make_gaussian_fit_spec(window, event_data),
    "curtain" => make_curtain_fit_spec(window, event_data),
)
evidence = DustyCult.compare_scene_evidence(
    event_data, models; n_prior_draws=10_000, rng=Random.MersenneTwister(42),
)
evidence.comparison
```

Models draw from the random number generator in alphabetical order by label.
`evidence.comparison` ranks the models by log evidence and reports Monte Carlo
uncertainties, effective sample counts and fractions, and reliability flags.
`evidence.estimates["gaussian"]` retains the individual log likelihoods.
Low effective sample fractions make Bayes factors from prior sampling uncertain.

The built-in noise model is conditionally independent Normal or censored
Normal. Correlated visit noise, survey jitter, outlier mixtures, and Gaussian
processes are not silently assumed. Model-grid comparisons are per event;
grouped criteria and conditional hierarchical comparisons are available, but
an exact population-level new-event cross-validation model is not built in.

Fits stay in memory. Row `i` of `fit.predictive_fluxes` and
`fit.pointwise_loglikelihood` comes from posterior row
`fit.predictive_draw_indices[i]` in both `fit.samples` and `fit.sampled_samples`.
Predictions cover the prepared rows in order. Likelihood column `j` corresponds
to prepared observation `fit.valid_indices[j]`. Held-out refits provide the same mapping
per event in `held_out_predictive_draw_indices` and `held_out_observation_ids`.

`fit.render_settings` records the settings used for predictions. For a joint
fit, look up `fit.render_settings.events[(candidate_id, event_id)]`. If settings
vary by draw, the field holds one entry per predictive row. With
`n_predictive_draws=nothing` there are no predictive rows or render settings.
The fit retains its specification, observations, and sampling configuration.
