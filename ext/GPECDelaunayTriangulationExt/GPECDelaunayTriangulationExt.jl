module GPECDelaunayTriangulationExt

using DelaunayTriangulation: triangulate, each_solid_triangle
using Random: Xoshiro
import GeneralizedPerturbedEquilibrium.Tearing.Dispersion as Dispersion

Dispersion._amr_triangulation_ready() = true

function Dispersion._foreach_amr_triangle(f::F, pts::Vector{Tuple{Float64,Float64}}) where {F}
    # AMR grids are full of cocircular points, where the Delaunay triangulation is not unique and
    # the randomized insertion order picks the diagonals; a fixed seed makes the contours reproducible.
    tri = triangulate(pts; rng=Xoshiro(0))
    for T in each_solid_triangle(tri)
        i1, i2, i3 = T
        f(Int(i1), Int(i2), Int(i3))
    end
    return nothing
end

end
