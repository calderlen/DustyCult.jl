module DustyCult

using Statistics
import ForwardDiff

include("numerics.jl")
include("star/limb_darkening.jl")
include("star/parameters.jl")
include("star/intensity.jl")

include("sources/interfaces.jl")
include("sources/emitters.jl")
include("sources/variability.jl")

include("dynamics/motion.jl")
include("bodies/bodies.jl")

include("materials/materials.jl")
include("materials/grains.jl")
include("materials/mie.jl")
include("media/density_fields.jl")
include("media/volume_density.jl")
include("media/pixels.jl")
include("dynamics/stability.jl")
include("materials/irradiation.jl")
include("materials/spectral_equilibrium.jl")
include("media/scene_medium.jl")

include("observations/bandpass.jl")
include("observations/observation_set.jl")
include("observations/photometry.jl")

include("scene/system.jl")
include("scene/ray_integration.jl")
include("scene/dust.jl")
include("scene/transfer.jl")
include("scene/render.jl")
include("observations/spectra.jl")

include("inference/spec.jl")
include("inference/observations.jl")
include("inference/model.jl")
include("inference/posterior.jl")
include("inference/joint.jl")
include("inference/comparison.jl")
include("inference/windows.jl")
include("inference/hierarchical.jl")
include("inference/batch.jl")

include("imaging/design.jl")
include("imaging/sart.jl")
include("imaging/bayesian.jl")

end
