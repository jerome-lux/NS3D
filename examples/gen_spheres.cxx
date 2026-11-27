/*
 * gen_spheres.cxx
 *
 * Test-image generator for the NS3D solver.
 *
 * Produces a binary 3D image of a regular lattice of NON-overlapping
 * spheres. The image is written as a VTK ASCII/XML image (.vti) with
 * 8-bit unsigned-char scalars:
 *
 *   0 = fluid (the inter-sphere matrix)
 *   1 = solid (the spheres)
 *
 * The lattice spacing is chosen so that 2*radius < spacing, which
 * guarantees that no two spheres overlap.
 *
 * SYMMETRY. The solver drives the flow with a fixed-pressure inlet /
 * outlet pair along x (it is NOT periodic). If the sphere lattice were
 * left-aligned against one face, the fluid gap at that face would differ
 * from the gap at the opposite face, creating a single wide "privileged"
 * channel through which most of the flow escapes and local velocities are
 * much larger than elsewhere. To avoid this, the lattice is CENTERED in
 * the domain and placed with exact mirror symmetry about x = (N-1)/2:
 * every sphere center c has a partner at N-1-c, so the inlet gap equals
 * the outlet gap exactly and the resulting velocity field is balanced.
 * This gives a well-connected, symmetric porous matrix that is a clean,
 * reproducible benchmark for the Darcy permeability solver.
 *
 * Usage:
 *   gen_spheres [output.vti] [N] [spacing] [radius]
 *
 * If no output path is given, "spheres_128.vti" is written in the
 * current directory.
 */

// std headers
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

// Blitz++ for 3D arrays
#include <blitz/array.h>

// project headers
#include "vtkio.h"

/* ------------------------------------------------------------------------ */
/* Geometry parameters                                                      */
/* ------------------------------------------------------------------------ */

/**
 * @brief Compute the integer center positions of a centered, mirror-symmetric
 *        cubic lattice of spheres.
 *
 * The ideal (real-valued) centers are evenly spaced by @p spacing and centered
 * on the domain midpoint:  c_m* = (N-1)/2 + (m - (nper-1)/2)*spacing .
 * Because N is often even, (N-1)/2 is a half-integer and no set of integer
 * centers can be exactly symmetric about it by simple rounding. We therefore
 * round only the first half of the centers to integers and MIRROR the second
 * half as  c_{nper-1-m} = N-1 - c_m . This guarantees exact mirror symmetry:
 * every center has a partner at equal distance from the opposite face, so the
 * fluid gap at the inlet equals the gap at the outlet. The only side effect is
 * that one interior spacing may shrink by a single voxel (the two rounded
 * centers nearest the mid-plane), which never causes overlap as long as
 * 2*radius < spacing - 1.
 *
 * @param N       image size (N^3).
 * @param spacing lattice spacing between sphere centers (voxels).
 * @return vector of nper = N/spacing integer center positions, sorted and
 *         mirror-symmetric about x = (N-1)/2.
 */
static std::vector<int> ComputeSymmetricCenters(int N, int spacing)
{
    const int nper = N / spacing; // spheres per axis
    std::vector<int> centers(nper);

    const int half = (nper + 1) / 2; // centers placed directly
    for (int m = 0; m < half; ++m)
    {
        const double cstar = 0.5 * static_cast<double>(N - 1) + static_cast<double>(m - 0.5 * (nper - 1)) * spacing;
        centers[m] = static_cast<int>(std::floor(cstar + 0.5)); // round to nearest
    }
    for (int m = half; m < nper; ++m)
        centers[m] = N - 1 - centers[nper - 1 - m]; // mirror partner

    return centers;
}

/**
 * @brief Fill a N^3 binary array with a centered, symmetric lattice of
 *        non-overlapping spheres.
 *
 * Spheres of radius @p radius (voxels) are placed on the cubic lattice whose
 * integer center positions are given by ComputeSymmetricCenters(). The
 * constraint 2*radius < spacing guarantees that adjacent spheres do not
 * overlap, and the centered placement keeps every sphere at least one voxel
 * away from any domain face while making the inlet and outlet gaps equal.
 *
 * @param image    [in,out] array to fill; must already be sized to (N,N,N).
 *                 It is first reset to 0 (fluid) and the sphere voxels are
 *                 then set to 1 (solid).
 * @param N        image size (N^3).
 * @param spacing  lattice spacing between sphere centers (voxels).
 * @param radius   sphere radius (voxels).
 * @param nspheres [out] number of spheres placed.
 */
static void MakeSphereLattice(blitz::Array<unsigned char, 3> &image,
                              int N, int spacing, int radius,
                              int &nspheres)
{
    image = 0; // start with an all-fluid matrix
    nspheres = 0;

    const std::vector<int> centers = ComputeSymmetricCenters(N, spacing);
    const int nper = static_cast<int>(centers.size());
    const double r2 = static_cast<double>(radius) * radius;

    for (int m = 0; m < nper; ++m)
        for (int n = 0; n < nper; ++n)
            for (int p = 0; p < nper; ++p)
            {
                const int cx = centers[m];
                const int cy = centers[n];
                const int cz = centers[p];

                // bounding box of the sphere, clamped to the domain
                int lo_x = cx - radius;
                if (lo_x < 0)
                    lo_x = 0;
                int hi_x = cx + radius;
                if (hi_x > N - 1)
                    hi_x = N - 1;
                int lo_y = cy - radius;
                if (lo_y < 0)
                    lo_y = 0;
                int hi_y = cy + radius;
                if (hi_y > N - 1)
                    hi_y = N - 1;
                int lo_z = cz - radius;
                if (lo_z < 0)
                    lo_z = 0;
                int hi_z = cz + radius;
                if (hi_z > N - 1)
                    hi_z = N - 1;

                for (int i = lo_x; i <= hi_x; ++i)
                    for (int j = lo_y; j <= hi_y; ++j)
                        for (int k = lo_z; k <= hi_z; ++k)
                        {
                            const double d2 =
                                static_cast<double>(i - cx) * (i - cx) + static_cast<double>(j - cy) * (j - cy) + static_cast<double>(k - cz) * (k - cz);
                            if (d2 <= r2)
                                image(i, j, k) = 1; // solid
                        }
                ++nspheres;
            }
}

/**
 * @brief Print the symmetry / packing diagnostics of a generated lattice.
 *
 * Reports the number of spheres per axis, the fluid gap at the inlet face
 * (x=0) and at the outlet face (x=N-1), and the smallest surface-to-surface
 * gap between two adjacent sphere centers along an axis. For a correct image
 * the inlet and outlet gaps must be equal; this is what removes the single
 * privileged channel that a left-aligned lattice would create.
 *
 * @param N       image size (N^3).
 * @param spacing lattice spacing between sphere centers (voxels).
 * @param radius  sphere radius (voxels).
 */
static void PrintLatticeDiagnostics(int N, int spacing, int radius)
{
    const std::vector<int> c = ComputeSymmetricCenters(N, spacing);
    if (c.empty())
        return;

    const int nper = static_cast<int>(c.size());
    const int inlet_gap = c.front() - radius;         // fluid voxels at x=0
    const int outlet_gap = N - 1 - c.back() - radius; // fluid voxels at x=N-1

    int min_center_gap = spacing; // smallest center-to-center gap
    for (int m = 1; m < nper; ++m)
        min_center_gap = std::min(min_center_gap, c[m] - c[m - 1]);
    const int min_surface_gap = min_center_gap - 2 * radius; // fluid voxels between spheres

    std::printf("  symmetry    : inlet gap %d voxel(s), outlet gap %d voxel(s)%s\n",
                inlet_gap, outlet_gap, (inlet_gap == outlet_gap) ? "  [symmetric]" : "  [ASYMMETRIC!]");
    std::printf("  min channel : %d voxel(s) between adjacent spheres along an axis\n",
                min_surface_gap);
}

/* ------------------------------------------------------------------------ */
/* Main                                                                     */
/* ------------------------------------------------------------------------ */

/**
 * @brief Program entry point: generate and write the test image.
 *
 * Usage:
 *   gen_spheres [output.vti] [N] [spacing] [radius]
 *
 * All arguments are optional. Defaults produce the 128^3 benchmark image.
 * Examples:
 *   gen_spheres examples/data/spheres_128.vti              # 128^3, radius 5, spacing 12
 *   gen_spheres examples/data/spheres_64.vti  64 8 3       #  64^3, radius 3, spacing 8
 *
 * @param argc argument count.
 * @param argv argv[1]=output, argv[2]=N, argv[3]=spacing, argv[4]=radius.
 * @return 0 on success, 1 on a parameter error.
 */
int main(int argc, char *argv[])
{
    // Parse the (optional) command-line arguments.
    std::string out = (argc > 1) ? std::string(argv[1])
                                 : std::string("spheres_128.vti");
    int N = (argc > 2) ? std::atoi(argv[2]) : 128;
    int spacing = (argc > 3) ? std::atoi(argv[3]) : 12;
    int radius = (argc > 4) ? std::atoi(argv[4]) : 5;

    if (N <= 0 || spacing <= 0 || radius <= 0)
    {
        std::fprintf(stderr, "error: N, spacing and radius must all be > 0\n");
        return 1;
    }

    // Validate against the ACTUAL integer centers. Rounding can shrink one
    // interior spacing by a voxel, so we check the real minimum center gap
    // (not just 'spacing') to guarantee that adjacent spheres keep at least
    // one fluid voxel between them and that no sphere is cut by a face.
    const std::vector<int> centers = ComputeSymmetricCenters(N, spacing);
    if (centers.empty())
    {
        std::fprintf(stderr, "error: N (%d) too small for spacing (%d)\n", N, spacing);
        return 1;
    }
    const int nper = static_cast<int>(centers.size());
    int min_center_gap = spacing;
    for (int m = 1; m < nper; ++m)
        min_center_gap = std::min(min_center_gap, centers[m] - centers[m - 1]);
    if (2 * radius >= min_center_gap)
    {
        std::fprintf(stderr,
                     "error: spheres would overlap or touch (need 2*radius (%d) < min center gap %d)\n",
                     2 * radius, min_center_gap);
        return 1;
    }
    if (centers.front() - radius < 0 || N - 1 - centers.back() - radius < 0)
    {
        std::fprintf(stderr, "error: a sphere would be cut by the domain boundary\n");
        return 1;
    }

    blitz::Array<unsigned char, 3> image(N, N, N);
    int nspheres = 0;
    MakeSphereLattice(image, N, spacing, radius, nspheres);

    // statistics
    const long total = static_cast<long>(N) * N * N;
    long solid = 0;
    for (int i = 0; i < N; ++i)
        for (int j = 0; j < N; ++j)
            for (int k = 0; k < N; ++k)
                if (image(i, j, k) == 1)
                    ++solid;

    const double solid_frac = static_cast<double>(solid) / static_cast<double>(total);

    std::printf("Generated sphere lattice image\n");
    std::printf("  size        : %d^3 (%ld voxels)\n", N, total);
    std::printf("  spheres     : %d (radius %d, spacing %d)\n", nspheres, radius, spacing);
    PrintLatticeDiagnostics(N, spacing, radius);
    std::printf("  solid       : %ld voxels (%.4f)\n", solid, solid_frac);
    std::printf("  porosity    : %.4f\n", 1.0 - solid_frac);

    writeBinaryImage(out, image);

    std::printf("Done: %s\n", out.c_str());
    return 0;
}
