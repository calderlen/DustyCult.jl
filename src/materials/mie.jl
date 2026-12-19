# Homogeneous, nonmagnetic spheres in vacuum. Use m=n+ik with k>=0 and
# outgoing Riccati-Hankel functions. See Wiscombe (1980), Appl. Opt. 19, 1505.
# This calculation is only needed when building a fixed single-size library.
function _sphere_efficiencies(x, m, work)
    m == 1 && return (0.,0.,0.)
    z = x*m
    if max(x,abs(z)) < 1e-3
        # Rayleigh limit avoids cancellation in the first Riccati-Bessel term.
        dipole = (m^2-1)/(m^2+2)
        return (4x*imag(dipole), (8/3)*x^4*abs2(dipole), 0.)
    end
    order = x+4.05*cbrt(x)+2
    start = max(order,abs(z))
    start <= 1e6 || throw(ArgumentError("Mie size parameter or refractive index is too large"))
    nstop = ceil(Int,order)
    resize!(work,nstop)
    # Downward recurrence for D_j(z) = ψ'_j(z) / ψ_j(z).
    D = zero(z)
    for j in ceil(Int,start+6*cbrt(start)+32):-1:2
        u = j/z
        D = u - inv(D+u)
        j-1 <= nstop && (work[j-1] = D)
    end

    s, c = sincos(x)
    prev = complex(s,-c)
    ψ1 = x < 0.05 ? x^2*(1/3 - x^2*(1/30 - x^2/840)) : s/x-c
    curr = complex(ψ1,-c/x-s)
    a0 = b0 = zero(z)
    ext = sca = moment = 0.
    for j in 1:nstop
        A, B = work[j]/m+j/x, work[j]*m+j/x
        a = (A*real(curr)-real(prev))/(A*curr-prev)
        b = (B*real(curr)-real(prev))/(B*curr-prev)
        ext += (2j+1)*real(a+b)
        sca += (2j+1)*(abs2(a)+abs2(b))
        moment += (j-1/j)*real(a0*conj(a)+b0*conj(b)) +
                  (2j+1)/(j*(j+1))*real(a*conj(b))
        prev, curr = curr, ((2j+1)/x)*curr-prev
        a0, b0 = a, b
    end
    absorb = iszero(imag(m)) ? 0. : ext-sca
    absorb >= -1e-10*max(sca,1.) || throw(ArgumentError("unstable Mie absorption at x=$x, m=$m"))
    (2max(absorb,0.)/x^2, 2sca/x^2, iszero(sca) ? 0. : 2moment/sca)
end

"""
    mie_grain_optics(wavelengths, radii, n, k; density)

Calculate a fixed `GrainOptics` table for homogeneous spheres in vacuum.
Give wavelengths [nm], radii [μm], the real and absorptive parts of the
refractive index at each wavelength (k ≥ 0), and bulk density [g/cm³].
"""
function mie_grain_optics(wavelengths, radii, n, k; density)
    wave = _grain_axis(wavelengths,"wavelengths")
    sizes = _grain_axis(radii,"radii")
    _material_require_positive_finite(density,"grain bulk density")
    length(n) == length(k) == length(wave) ||
        throw(ArgumentError("supply one n and k per wavelength"))
    all(y -> isfinite(y) && y > 0,n) && all(y -> isfinite(y) && y >= 0,k) ||
        throw(ArgumentError("refractive indices require finite n > 0 and k ≥ 0"))
    index = complex.(Float64.(n),Float64.(k))
    ka = Matrix{Float64}(undef,length(wave),length(sizes))
    ks, g = similar(ka), similar(ka)
    work = ComplexF64[]
    for j in eachindex(sizes), i in eachindex(wave)
        x = 2pi*1000*sizes[j]/wave[i]
        ka[i,j],ks[i,j],g[i,j] = _sphere_efficiencies(x,index[i],work)
    end
    grain_efficiencies(wave,sizes,ka,ks;density,asymmetry=g)
end

"""
    read_grain_optics(path, wavelengths, radii; density, skip=7, extrapolation=:error)

Read a DUSTY .nk file (λ [μm], n, k) and compute a Mie table on the requested
grid [nm, μm]. Linear interpolation is confined to the file's wavelength
range unless `extrapolation=:constant` explicitly permits endpoint extension.
"""
function read_grain_optics(path, wavelengths, radii; density, skip=7, extrapolation=:error)
    extrapolation in (:error,:constant) || throw(ArgumentError("unknown n,k extrapolation"))
    skip isa Integer && skip >= 0 || throw(ArgumentError("skip must be a nonnegative integer"))
    λ, n, k = Float64[], Float64[], Float64[]
    for (i,line) in enumerate(eachline(path))
        (i <= skip || isempty(strip(line)) || startswith(strip(line),'#')) && continue
        fields = split(replace(line,'D'=>'E','d'=>'e'))
        length(fields) == 3 || throw(ArgumentError("expected λ, n, k in $path at line $i"))
        w, nr, ki = parse.(Float64,fields)
        isfinite(nr) && nr > 0 && isfinite(ki) && ki >= 0 ||
            throw(ArgumentError("invalid refractive index in $path at line $i"))
        push!(λ,1000w)
        push!(n,nr)
        push!(k,ki)
    end
    if !isempty(λ) && first(λ) > last(λ)
        reverse!(λ)
        reverse!(n)
        reverse!(k)
    end
    _grain_axis(λ,"wavelengths in $path")
    wave = _grain_axis(wavelengths,"wavelengths")
    if extrapolation === :error && !(first(λ) <= first(wave) && last(wave) <= last(λ))
        throw(ArgumentError("$path covers $(first(λ))–$(last(λ)) nm. Restrict the grid or set extrapolation=:constant"))
    end
    sample(v) = [_material_linear_interpolate(λ,v,w) for w in wave]
    mie_grain_optics(wave,radii,sample(n),sample(k);density)
end

# Draine & Lee graphite has two optical axes. Average *cross sections*
# in the usual random-orientation 2:1 approximation, not refractive indices.
function _graphite(perp,parallel)
    ka = (2 .* perp.kappa_abs .+ parallel.kappa_abs) ./ 3
    ks = (2 .* perp.kappa_sca .+ parallel.kappa_sca) ./ 3
    moment = (2 .* perp.kappa_sca .* perp.asymmetry .+
              parallel.kappa_sca .* parallel.asymmetry) ./ 3
    g = map((m,s) -> iszero(s) ? 0. : m/s, moment,ks)
    GrainOptics(perp.wavelengths,perp.radii,ka,ks;asymmetry=g)
end

"""
    dusty_grain_library(directory, wavelengths, radii; densities, extrapolation=:error)

Read selected species from a local DUSTY v2 Lib_nk directory. Supply a named
tuple of bulk densities [g/cm³] for the desired species. Supported names are
`silicate` (Draine & Lee), `warm_silicate`, `cold_silicate` (Ossenkopf),
`graphite`, `carbon` (Hanner) and `sic`. No DUSTY executable is needed.
"""
function dusty_grain_library(directory, wavelengths, radii; densities::NamedTuple,
                             extrapolation=:error)
    files = (silicate="sil-dlee",warm_silicate="sil-oss1",cold_silicate="sil-oss2",
             carbon="amC-hann",sic="SiC-peg")
    isempty(densities) && throw(ArgumentError("supply bulk densities for at least one species"))
    tables = map(keys(densities)) do key
        load_table(name) = read_grain_optics(joinpath(directory,name*".nk"),wavelengths,radii;
                                             density=densities[key],extrapolation)
        key === :graphite && return _graphite(load_table("grph1-dl"),load_table("grph2-dl"))
        haskey(files,key) || throw(ArgumentError("unknown grain species $key"))
        load_table(files[key])
    end
    NamedTuple{keys(densities)}(tables)
end
