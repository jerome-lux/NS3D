/*
 * gen_random_spheres.cxx
 *
 * Test-image generator for the NS3D solver.
 *
 * Produces a binary 3D image of SPARSE, randomly placed, NON-overlapping
 * spheres of VARYING radius. The image is written as a VTK XML image (.vti)
 * with 8-bit unsigned-char scalars:
 *
 *   0 = fluid (the inter-sphere matrix)
 *   1 = solid (the spheres)
 *
 * Unlike gen_spheres.cxx (a dense, regular lattice), this generator scatters
 * a small number of well-separated spheres so that the resulting velocity /
 * pressure fields are easy to visualise: individual flow channels around each
 * sphere are clearly visible instead of being hidden in a tight pack.
 *
 * Placement is done by rejection sampling with a fixed RNG seed, which makes
 * the image fully reproducible (the same command always yields the same file).
 * Every sphere is kept at least `gap` voxels away from every other sphere and
 * from all six domain faces, so no sphere touches a boundary and there is no
 * single privileged channel along any face.
 *
 * Usage:
 *   gen_random_spheres <output.vti> [N] [nspheres] [rmin] [rmax] [seed] [gap]
 *
 * All arguments after the output path are optional; defaults produce a 128^3
 * image with 25 spheres of radius in [4, 13], seed 42 and a 3-voxel gap.
 */

// std headers
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

// Blitz++ for 3D arrays
#include <blitz/array.h>

// project headers
#include "vtkio.h"

/* ------------------------------------------------------------------------ */
/* Geometry                                                                 */
/* ------------------------------------------------------------------------ */

/**
 * @brief One placed sphere: integer center and radius (all in voxels).
 */
struct Sphere
{
    int cx;   ///< center x index.
    int cy;   ///< center y index.
    int cz;   ///< center z index.
    int r;    ///< radius.
};

/**
 * @brief Test whether a candidate sphere overlaps any already-placed sphere or
 *        crosses the domain boundary.
 *
 * Two spheres are considered to collide if the distance between their centers
 * is smaller than the sum of their radii plus the inter-sphere clearance
 * (@p gap). The boundary test keeps every sphere at least @p face_gap voxels
 * from each face so that a uniform fluid layer remains along all six faces (no
 * privileged channel) — this is independent of the inter-sphere clearance, which
 * can be kept small to allow dense packing.
 *
 * @param cand     candidate sphere to test.
 * @param placed   spheres already accepted.
 * @param N        image size (N^3), valid indices 0..N-1.
 * @param gap      minimum surface-to-surface clearance between spheres (>= 0).
 * @param face_gap minimum clearance from every domain face (>= 0).
 * @return true if the candidate is a valid placement, false otherwise.
 */
static bool IsPlacementValid(const Sphere &cand, const std::vector<Sphere> &placed,
                             int N, int gap, int face_gap)
{
    // boundary: keep the whole sphere (plus `face_gap`) inside the domain
    if (cand.cx - cand.r < face_gap || cand.cx + cand.r > N - 1 - face_gap) return false;
    if (cand.cy - cand.r < face_gap || cand.cy + cand.r > N - 1 - face_gap) return false;
    if (cand.cz - cand.r < face_gap || cand.cz + cand.r > N - 1 - face_gap) return false;

    // overlap with existing spheres (with the required surface clearance)
    for (const Sphere &s : placed)
    {
        const double dx = static_cast<double>(cand.cx - s.cx);
        const double dy = static_cast<double>(cand.cy - s.cy);
        const double dz = static_cast<double>(cand.cz - s.cz);
        const double min_dist = static_cast<double>(cand.r + s.r) + gap;
        if (dx * dx + dy * dy + dz * dz < min_dist * min_dist)
            return false;
    }
    return true;
}

/**
 * @brief Fill a N^3 binary array with randomly placed, non-overlapping spheres
 *        until a target solid volume fraction is reached.
 *
 * Spheres are added one by one using rejection sampling: each candidate gets a
 * radius and a center drawn uniformly from the region that keeps it `gap` voxels
 * clear of every face; it is accepted only if it also stays `gap` voxels clear of
 * all previously placed spheres. Placement stops as soon as the solid volume
 * fraction reaches @p target_solid_frac (i.e. porosity <= 1 - target_solid_frac),
 * or when no further sphere can be placed, or when @p max_spheres is reached.
 *
 * As the domain fills up, large spheres increasingly fail to find room while small
 * ones still fit; to keep the approach to the target gradual (so that a single
 * large sphere does not overshoot it), the maximum allowed radius shrinks linearly
 * with the current solid fraction and the last spheres placed are therefore small.
 *
 * The RNG is seeded with @p seed, so a given argument set always produces the same
 * image (reproducible benchmark / visualisation input).
 *
 * @param image             [in,out] array to fill; must already be sized to (N,N,N).
 *                          It is first reset to 0 (fluid) and sphere voxels are then
 *                          set to 1 (solid).
 * @param N                 image size (N^3).
 * @param target_solid_frac solid volume fraction to reach, in (0,1); the resulting
 *                          porosity is approximately 1 - target_solid_frac.
 * @param rmin              minimum sphere radius (voxels, >= 1).
 * @param rmax              maximum sphere radius (voxels, >= rmin), used at low fill.
 * @param seed              RNG seed for reproducible placement.
 * @param gap               minimum surface-to-surface clearance between spheres
 *                          (voxels, >= 0); kept small to allow dense packing.
 * @param face_gap          minimum clearance from every domain face (voxels, >= 0),
 *                          so no sphere touches a boundary and there is no privileged
 *                          channel along any face.
 * @param max_spheres       safety cap on the number of spheres placed.
 * @return the number of spheres actually placed.
 */
static int MakeRandomSpheres(blitz::Array<unsigned char, 3> &image,
                             int N, double target_solid_frac, int rmin, int rmax,
                             unsigned seed, int gap, int face_gap, int max_spheres)
{
    image = 0;    // start with an all-fluid matrix

    const long total = static_cast<long>(N) * N * N;
    const double target_solid_voxels = target_solid_frac * static_cast<double>(total);

    std::mt19937 rng(seed);
    std::vector<Sphere> placed;
    placed.reserve(max_spheres);

    long solid_count = 0;
    int placed_count = 0;
    // Near the target, valid spots become sparse; a large attempt budget is needed
    // so that rejection sampling does not give up (and stop early) before reaching
    // the geometric jamming limit.
    const int max_attempts_per_sphere = 25000;

    while (solid_count < target_solid_voxels && placed_count < max_spheres)
    {
        // Shrink the allowed radius as we approach the target so that the final
        // spheres are small: they fill the gaps between larger ones (packing denser)
        // and do not overshoot the solid-fraction target.
        const double fill = std::min(1.0, static_cast<double>(solid_count) / target_solid_voxels);
        const int rmax_eff = rmin + static_cast<int>((rmax - rmin) * (1.0 - 0.9 * fill));

        std::uniform_int_distribution<int> radius_dist(rmin, rmax_eff);
        bool done = false;
        for (int attempt = 0; attempt < max_attempts_per_sphere && !done; ++attempt)
        {
            const int r = radius_dist(rng);
            // center range that keeps the sphere `face_gap` voxels from every face
            const int lo = r + face_gap;
            const int hi = N - 1 - r - face_gap;
            if (hi < lo)
                break;    // even the smallest allowed sphere no longer fits

            std::uniform_int_distribution<int> center_dist(lo, hi);
            Sphere cand{center_dist(rng), center_dist(rng), center_dist(rng), r};

            if (!IsPlacementValid(cand, placed, N, gap, face_gap))
                continue;

            // accept: rasterise the sphere, counting only newly-set voxels
            const double r2 = static_cast<double>(r) * r;
            long added = 0;
            for (int i = cand.cx - r; i <= cand.cx + r; ++i)
                for (int j = cand.cy - r; j <= cand.cy + r; ++j)
                    for (int k = cand.cz - r; k <= cand.cz + r; ++k)
                    {
                        const double d2 =
                            static_cast<double>(i - cand.cx) * (i - cand.cx)
                          + static_cast<double>(j - cand.cy) * (j - cand.cy)
                          + static_cast<double>(k - cand.cz) * (k - cand.cz);
                        if (d2 <= r2 && image(i, j, k) == 0)
                        {
                            image(i, j, k) = 1;    // solid
                            ++added;
                        }
                    }
            solid_count += added;
            placed.push_back(cand);
            ++placed_count;
            done = true;
        }

        if (!done)
        {
            std::fprintf(stderr,
                         "warning: domain crowded before reaching the target solid fraction, stopping\n");
            break;
        }
    }

    return placed_count;
}

/* ------------------------------------------------------------------------ */
/* Main                                                                     */
/* ------------------------------------------------------------------------ */

/**
 * @brief Program entry point: generate and write the random-sphere image.
 *
  * Usage:
  *   gen_random_spheres <output.vti> [N] [target_porosity] [rmin] [rmax] [seed] [gap] [face_gap] [max_spheres]
  *
  * Spheres are placed (rejection sampling, fixed seed) until the solid volume
  * fraction reaches 1 - target_porosity. `gap` is the inter-sphere clearance and
  * `face_gap` the clearance from every domain face; keeping `gap` small allows the
  * dense packing needed to reach a low porosity while `face_gap` keeps the boundary
  * clean. Defaults produce a 128^3 image with ~62.5% porosity, radii in [3, 9],
  * seed 42, no inter-sphere gap and a 3-voxel face clearance.
  *
  * Examples:
  *   gen_random_spheres examples/data/spheres_random_128.vti     # 128^3, ~62.5% porosity
  *   gen_random_spheres out.vti 128 0.62 3 9 7 0 3               # custom parameters
  *
  * @param argc argument count.
  * @param argv argv[1]=output, argv[2]=N, argv[3]=target_porosity, argv[4]=rmin,
  *             argv[5]=rmax, argv[6]=seed, argv[7]=gap, argv[8]=face_gap,
  *             argv[9]=max_spheres.
  * @return 0 on success, 1 on a parameter error.
  */
int main(int argc, char *argv[])
{
    if (argc < 2)
    {
        std::fprintf(stderr,
                     "usage: gen_random_spheres <output.vti> [N] [target_porosity] [rmin] [rmax] [seed] [gap] [face_gap] [max_spheres]\n");
        return 1;
    }

    std::string out = argv[1];
    int N               = (argc > 2) ? std::atoi(argv[2]) : 128;
    double target_porosity = (argc > 3) ? std::atof(argv[3]) : 0.625;
    int rmin            = (argc > 4) ? std::atoi(argv[4]) : 3;
    int rmax            = (argc > 5) ? std::atoi(argv[5]) : 9;
    unsigned seed       = (argc > 6) ? static_cast<unsigned>(std::strtoul(argv[6], nullptr, 10)) : 42u;
    int gap             = (argc > 7) ? std::atoi(argv[7]) : 0;
    int face_gap        = (argc > 8) ? std::atoi(argv[8]) : 3;
    int max_spheres     = (argc > 9) ? std::atoi(argv[9]) : 60000;

    if (N <= 0 || max_spheres <= 0)
    {
        std::fprintf(stderr, "error: N and max_spheres must be > 0\n");
        return 1;
    }
    if (!(target_porosity > 0.0 && target_porosity < 1.0))
    {
        std::fprintf(stderr, "error: target_porosity must be in (0,1), got %g\n", target_porosity);
        return 1;
    }
    if (rmin < 1 || rmax < rmin)
    {
        std::fprintf(stderr, "error: need 1 <= rmin (%d) <= rmax (%d)\n", rmin, rmax);
        return 1;
    }
    if (gap < 0 || face_gap < 0)
    {
        std::fprintf(stderr, "error: gap and face_gap must be >= 0\n");
        return 1;
    }

    const double target_solid_frac = 1.0 - target_porosity;
    blitz::Array<unsigned char, 3> image(N, N, N);
    const int placed = MakeRandomSpheres(image, N, target_solid_frac, rmin, rmax, seed, gap, face_gap, max_spheres);

    // statistics
    const long total = static_cast<long>(N) * N * N;
    long solid = 0;
    for (int i = 0; i < N; ++i)
        for (int j = 0; j < N; ++j)
            for (int k = 0; k < N; ++k)
                if (image(i, j, k) == 1)
                    ++solid;

    const double solid_frac = static_cast<double>(solid) / static_cast<double>(total);

    std::printf("Generated random sphere image\n");
    std::printf("  size        : %d^3 (%ld voxels)\n", N, total);
    std::printf("  spheres     : %d placed, radius in [%d, %d]\n", placed, rmin, rmax);
    std::printf("  target poro : %.4f (target solid fraction %.4f)\n", target_porosity, target_solid_frac);
    std::printf("  seed        : %u\n", seed);
    std::printf("  gaps        : inter-sphere %d, face %d voxel(s)\n", gap, face_gap);
    std::printf("  solid       : %ld voxels (%.4f)\n", solid, solid_frac);
    std::printf("  porosity    : %.4f\n", 1.0 - solid_frac);

    writeBinaryImage(out, image);

    std::printf("Done: %s\n", out.c_str());
    return 0;
}
