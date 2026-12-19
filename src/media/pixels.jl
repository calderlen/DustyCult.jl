"""
    PixelatedDensity(columns; x_extent, y_extent=x_extent)

A rectangular, piecewise constant projected column density. Entry `[iy, ix]`
is measured from the lower left in the medium's local frame, with rows
increasing toward +y. The extents are half-widths. Each cell includes its
lower edges and excludes its upper edges. Outside the grid the column is zero.
Cell values are differentiable parameters. Motion across cell edges is not.
"""
struct PixelatedDensity{M<:AbstractMatrix,T<:Real} <: AbstractDensityField
    columns::M
    x_extent::T
    y_extent::T

    function PixelatedDensity(columns::AbstractMatrix{<:Real}; x_extent::Real,
                              y_extent::Real=x_extent)
        Base.require_one_based_indexing(columns)
        isempty(columns) && throw(ArgumentError("a pixel map cannot be empty"))
        all(c -> isfinite(c) && c >= 0, columns) ||
            throw(ArgumentError("pixel columns must be finite and nonnegative"))
        _density_require_positive(x_extent, "pixel grid x half-width")
        _density_require_positive(y_extent, "pixel grid y half-width")
        x, y = promote(float(x_extent), float(y_extent))
        new{typeof(columns),typeof(x)}(columns, x, y)
    end
end

# The same indexing is used for rendering, matrix columns and posterior maps.
@inline function _shadow_pixel(field::PixelatedDensity, x, y)
    X, Y = field.x_extent, field.y_extent
    -X <= x < X && -Y <= y < Y || return 0
    ny, nx = size(field.columns)
    ix = min(nx - 1, floor(Int, _scene_primal_value((x + X) * nx / (2X))))
    iy = min(ny - 1, floor(Int, _scene_primal_value((y + Y) * ny / (2Y))))
    1 + iy + ny * ix
end

@inline function projected_column_density(field::PixelatedDensity, x, y, t)
    pixel = _shadow_pixel(field, x, y)
    pixel == 0 ? zero(first(field.columns)) : field.columns[pixel]
end

_nominal_extent(f::PixelatedDensity, geometry) = (0., hypot(f.x_extent, f.y_extent))
