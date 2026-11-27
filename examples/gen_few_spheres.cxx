/*
 * gen_few_spheres.cxx
 *
 * Test-image generator for the NS3D solver.
 *
 * Produces a small binary 3D image made of only a FEW large, randomly placed,
 * NON-overlapping spheres at a target porosity band. The image is written as a
 * VTK XML image (.vti) with 8-bit unsigned-char scalars:
 *
 *   0 = fluid (the inter-sphere matrix)
 *   1 = solid (the spheres)
 *
 * Unlike gen_random_spheres.cxx (a dense packing of many small spheres kept clear
 * of the walls), this generator scatters a handful of LARGE spheres and ALLOWS them
 * to straddle the domain boundary: each sphere's center is drawn uniformly from the
 * whole [0, N-1]^3 box, so a sphere near a face is clipped by it. The result is a few
 * big obstacles with wide fluid channels between them -- ideal for visualising flow
 * through a porous medium at low cost (small grid).
 *
 * Placement is rejection sampling with a fixed RNG seed, fully reproducible. Spheres
 * are added until the solid volume fraction reaches the lower edge of the porosity
 * band; a candidate is only accepted if it keeps the solid fraction below the upper
 * edge, so the final porosity always lands inside [min_porosity, max_porosity].
 *
 * Usage:
 *   gen_few_spheres <output.vti> [N] [min_porosity] [max_porosity] [rmin] [rmax] [seed] [gap] [max_spheres]
 *
 * All arguments after the output path are optional; defaults produce a 64^3 image
 * with porosity in [0.60, 0.65] (about seven large spheres), radii in [14, 24],
 * seed 3 and a 1-voxel gap.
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
 * @brief Test whether a candidate sphere overlaps any already-placed sphere.
 *
 * Two spheres collide if the distance between their centers is smaller than the
 * sum of their radii plus the inter-sphere clearance (@p gap). There is NO boundary
 * containment test on purpose: spheres are allowed to straddle the domain faces, so a
 * center may lie anywhere in [0, N-1]^3 and the sphere is simply clipped when it is
 * rasterised.
 *
 * @param cand   candidate sphere to test.
 * @param placed spheres already accepted.
 * @param gap    minimum surface-to-surface clearance between spheres (>= 0).
 * @return true if the placement does not overlap any existing sphere.
 */
static bool IsPlacementValid(const Sphere &cand, const std::vector<Sphere> &placed, int gap)
{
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
 * @brief Rasterise a sphere into the image, clipping to the domain bounds.
 *
 * Only voxels inside [0, N-1]^3 and within radius r of the center are affected, so a
 * sphere whose center is near (or past) a face contributes only its in-domain part --
 * this is what makes boundary straddling possible. When @p write is false the function
 * performs a dry run: it counts the voxels that would be set without modifying the
 * image, which lets the caller reject candidates that would overshoot the porosity band.
 *
 * @param image  [in,out] binary array (0 = fluid, 1 = solid); modified only if @p write.
 * @param s      sphere to rasterise.
 * @param N      image size (N^3), valid indices 0..N-1.
 * @param write  true to set the voxels, false for a count-only dry run.
 * @return the number of fluid voxels that are (or would be) turned solid.
 */
static long ApplySphere(blitz::Array<unsigned char, 3> &image, const Sphere &s, int N, bool write)
{
    const double r2 = static_cast<double>(s.r) * s.r;
    const int i0 = std::max(0, s.cx - s.r), i1 = std::min(N - 1, s.cx + s.r);
    const int j0 = std::max(0, s.cy - s.r), j1 = std::min(N - 1, s.cy + s.r);
    const int k0 = std::max(0, s.cz - s.r), k1 = std::min(N - 1, s.cz + s.r);

    long added = 0;
    for (int i = i0; i <= i1; ++i)
        for (int j = j0; j <= j1; ++j)
            for (int k = k0; k <= k1; ++k)
            {
                const double d2 =
                    static_cast<double>(i - s.cx) * (i - s.cx)
                  + static_cast<double>(j - s.cy) * (j - s.cy)
                  + static_cast<double>(k - s.cz) * (k - s.cz);
                if (d2 <= r2 && image(i, j, k) == 0)
                {
                    if (write)
                        image(i, j, k) = 1;    // solid
                    ++added;
                }
            }
    return added;
}

/**
 * @brief Report whether a sphere's full extent crosses any domain face.
 *
 * A sphere straddles the boundary when its bounding box [c-r, c+r] extends past 0 or
 * N-1 along at least one axis; such a sphere is clipped and only part of it is visible.
 *
 * @param s sphere to test.
 * @param N image size (N^3).
 * @return true if the sphere crosses at least one face.
 */
static bool StraddlesBoundary(const Sphere &s, int N)
{
    return s.cx - s.r < 0 || s.cx + s.r > N - 1
        || s.cy - s.r < 0 || s.cy + s.r > N - 1
        || s.cz - s.r < 0 || s.cz + s.r > N - 1;
}

/**
 * @brief Fill a N^3 binary array with a few large, non-overlapping spheres until the
 *        solid volume fraction reaches the lower edge of the porosity band.
 *
 * Spheres are added one by one using rejection sampling: each candidate gets a radius
 * drawn from [rmin, rmax_eff] and a center drawn uniformly from the whole box (so it may
 * straddle a face). It is accepted only if it does not overlap an existing sphere AND its
 * in-domain volume keeps the solid fraction at or below the upper edge of the band. The
 * maximum allowed radius shrinks gently as we approach the target so that the final, small
 * spheres fine-tune the fill instead of overshooting it. Placement stops once the solid
 * fraction reaches (1 - max_porosity), when no further sphere fits within the band, or when
 * @p max_spheres is reached. Because radii are kept large throughout, only a handful of
 * spheres is needed to reach the target -- in contrast with dense packing.
 *
 * The RNG is seeded with @p seed, so a given argument set always produces the same image.
 *
 * @param image         [in,out] array to fill; must already be sized to (N,N,N). It is first
 *                      reset to 0 (fluid) and sphere voxels are then set to 1 (solid).
 * @param N             image size (N^3).
 * @param min_porosity  lower edge of the target porosity band, in (0,1); the final porosity
 *                      is never below this.
 * @param max_porosity  upper edge of the target porosity band, in [min_porosity, 1); placement
 *                      stops once the porosity drops to this value.
 * @param rmin          minimum sphere radius (voxels, >= 1).
 * @param rmax          maximum sphere radius (voxels, >= rmin), used at low fill.
 * @param seed          RNG seed for reproducible placement.
 * @param gap           minimum surface-to-surface clearance between spheres (voxels, >= 0).
 * @param max_spheres   safety cap on the number of spheres placed.
 * @param placed        [out] list of accepted spheres (centers + radii), in placement order.
 * @return the number of spheres actually placed.
 */
static int MakeFewSpheres(blitz::Array<unsigned char, 3> &image, int N,
                          double min_porosity, double max_porosity,
                          int rmin, int rmax, unsigned seed, int gap, int max_spheres,
                          std::vector<Sphere> &placed)
{
    image = 0;    // start with an all-fluid matrix

    const long total = static_cast<long>(N) * N * N;
    // Solid-fraction bounds that keep the porosity inside [min_porosity, max_porosity].
    const double lower_solid = 1.0 - max_porosity;   // stop placing once this is reached
    const double upper_solid = 1.0 - min_porosity;   // never let the solid fraction exceed this
    const long lower_voxels = static_cast<long>(lower_solid * static_cast<double>(total));
    const long upper_voxels = static_cast<long>(upper_solid * static_cast<double>(total));

    std::mt19937 rng(seed);
    placed.clear();
    placed.reserve(max_spheres);

    long solid_count = 0;
    int placed_count = 0;
    // Valid spots for large spheres are sparse; a generous attempt budget keeps the search
    // from giving up before it finds a placement that fits within the porosity band.
    const int max_attempts_per_sphere = 20000;

    while (solid_count < lower_voxels && placed_count < max_spheres)
    {
        // Keep radii large throughout so only a few spheres are needed; shrink gently near
        // the target so that the last, smaller spheres fine-tune the fill without overshooting.
        const double denom = std::max(1L, lower_voxels);
        const double fill = std::min(1.0, static_cast<double>(solid_count) / static_cast<double>(denom));
        const int rmax_eff = rmin + static_cast<int>((rmax - rmin) * (1.0 - 0.5 * fill));

        bool done = false;
        for (int attempt = 0; attempt < max_attempts_per_sphere && !done; ++attempt)
        {
            std::uniform_int_distribution<int> radius_dist(rmin, rmax_eff);
            const int r = radius_dist(rng);
            // Center anywhere in the box: this is what allows spheres to straddle a face.
            std::uniform_int_distribution<int> center_dist(0, N - 1);
            Sphere cand{center_dist(rng), center_dist(rng), center_dist(rng), r};

            if (!IsPlacementValid(cand, placed, gap))
                continue;

            const long would_add = ApplySphere(image, cand, N, false);   // dry run
            if (would_add == 0)
                continue;                                               // fully overlapped / degenerate
            if (solid_count + would_add > upper_voxels)
                continue;                                               // would drop porosity below min

            ApplySphere(image, cand, N, true);                          // commit
            solid_count += would_add;
            placed.push_back(cand);
            ++placed_count;
            done = true;
        }

        if (!done)
        {
            std::fprintf(stderr,
                         "warning: no further sphere fits within the porosity band, stopping early\n");
            break;
        }
    }

    return placed_count;
}

/* ------------------------------------------------------------------------ */
/* Main                                                                     */
/* ------------------------------------------------------------------------ */

/**
 * @brief Program entry point: generate and write the few-large-spheres image.
 *
 * Usage:
 *   gen_few_spheres <output.vti> [N] [min_porosity] [max_porosity] [rmin] [rmax] [seed] [gap] [max_spheres]
 *
 * A handful of large, non-overlapping spheres (allowed to straddle the boundary) are placed
 * by rejection sampling until the porosity falls inside [min_porosity, max_porosity]. Defaults
 * produce a 64^3 image with porosity in [0.60, 0.65] (about seven large spheres), radii in
 * [14, 24], seed 3 and a 1-voxel inter-sphere gap -- a small, fast-to-compute visualisation of
 * flow through a porous medium.
 *
 * Examples:
 *   gen_few_spheres examples/data/spheres_few_64.vti        # 64^3, porosity in [0.60, 0.65]
 *   gen_few_spheres out.vti 64 0.60 0.65 14 24 3 1 40       # custom parameters
 *
 * @param argc argument count.
 * @param argv argv[1]=output, argv[2]=N, argv[3]=min_porosity, argv[4]=max_porosity,
 *             argv[5]=rmin, argv[6]=rmax, argv[7]=seed, argv[8]=gap, argv[9]=max_spheres.
 * @return 0 on success, 1 on a parameter error.
 */
int main(int argc, char *argv[])
{
    if (argc < 2)
    {
        std::fprintf(stderr,
                     "usage: gen_few_spheres <output.vti> [N] [min_porosity] [max_porosity] [rmin] [rmax] [seed] [gap] [max_spheres]\n");
        return 1;
    }

    std::string out          = argv[1];
    int N                    = (argc > 2) ? std::atoi(argv[2]) : 64;
    double min_porosity      = (argc > 3) ? std::atof(argv[3]) : 0.60;
    double max_porosity      = (argc > 4) ? std::atof(argv[4]) : 0.65;
    int rmin                 = (argc > 5) ? std::atoi(argv[5]) : 14;
    int rmax                 = (argc > 6) ? std::atoi(argv[6]) : 24;
    unsigned seed            = (argc > 7) ? static_cast<unsigned>(std::strtoul(argv[7], nullptr, 10)) : 3u;
    int gap                  = (argc > 8) ? std::atoi(argv[8]) : 1;
    int max_spheres          = (argc > 9) ? std::atoi(argv[9]) : 40;

    if (N <= 0 || max_spheres <= 0)
    {
        std::fprintf(stderr, "error: N and max_spheres must be > 0\n");
        return 1;
    }
    if (!(min_porosity > 0.0 && min_porosity < 1.0 && max_porosity >= min_porosity && max_porosity < 1.0))
    {
        std::fprintf(stderr, "error: need 0 < min_porosity (%g) <= max_porosity (%g) < 1\n", min_porosity, max_porosity);
        return 1;
    }
    if (rmin < 1 || rmax < rmin)
    {
        std::fprintf(stderr, "error: need 1 <= rmin (%d) <= rmax (%d)\n", rmin, rmax);
        return 1;
    }
    if (gap < 0)
    {
        std::fprintf(stderr, "error: gap must be >= 0\n");
        return 1;
    }

    blitz::Array<unsigned char, 3> image(N, N, N);
    std::vector<Sphere> placed;
    MakeFewSpheres(image, N, min_porosity, max_porosity, rmin, rmax, seed, gap, max_spheres, placed);

    // statistics
    const long total = static_cast<long>(N) * N * N;
    long solid = 0;
    for (int i = 0; i < N; ++i)
        for (int j = 0; j < N; ++j)
            for (int k = 0; k < N; ++k)
                if (image(i, j, k) == 1)
                    ++solid;

    const double solid_frac = static_cast<double>(solid) / static_cast<double>(total);
    int straddling = 0;
    for (const Sphere &s : placed)
        if (StraddlesBoundary(s, N))
            ++straddling;

    std::printf("Generated few-large-spheres image\n");
    std::printf("  size         : %d^3 (%ld voxels)\n", N, total);
    std::printf("  spheres      : %d placed (radius in [%d, %d]), %d straddling a boundary\n",
                static_cast<int>(placed.size()), rmin, rmax, straddling);
    std::printf("  porosity band: [%.4f, %.4f]\n", min_porosity, max_porosity);
    std::printf("  seed         : %u\n", seed);
    std::printf("  gap          : inter-sphere %d voxel(s)\n", gap);
    std::printf("  solid        : %ld voxels (%.4f)\n", solid, solid_frac);
    std::printf("  porosity     : %.4f\n", 1.0 - solid_frac);

    writeBinaryImage(out, image);

    std::printf("Done: %s\n", out.c_str());
    return 0;
}
