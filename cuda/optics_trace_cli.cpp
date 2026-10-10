// Plain-C++ driver for optics_trace.h: the host reference build of the exact
// code the GPU kernel runs. Used by python/tests/test_gpu_port.py to verify
// the C/CUDA port against the NumPy tracer without needing a GPU.
//
//   g++ -O2 -std=c++11 -o optics_trace_cli optics_trace_cli.cpp
//   optics_trace_cli <input.bin> <output.bin>
//
// input.bin : int32 nsurf, int32 nrays, double n0,
//             nsurf*OPT_SURF_STRIDE doubles (surface table),
//             nrays*3 doubles (origins), nrays*3 doubles (directions)
// output.bin: nrays*3 doubles final points, nrays*3 doubles final dirs,
//             nrays doubles opl, nrays int32 lost_at, nrays int32 tir
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "optics_trace.h"

static bool read_all(FILE *f, void *dst, size_t bytes) { return fread(dst, 1, bytes, f) == bytes; }

int main(int argc, char **argv) {
    if (argc != 3) {
        fprintf(stderr, "usage: %s input.bin output.bin\n", argv[0]);
        return 2;
    }
    FILE *in = fopen(argv[1], "rb");
    if (!in) { perror("open input"); return 1; }
    int nsurf = 0, nrays = 0;
    double n0 = 1.0;
    if (!read_all(in, &nsurf, 4) || !read_all(in, &nrays, 4) || !read_all(in, &n0, 8)) return 1;
    std::vector<double> surf((size_t)nsurf * OPT_SURF_STRIDE), org((size_t)nrays * 3), dir((size_t)nrays * 3);
    if (!read_all(in, surf.data(), surf.size() * 8) || !read_all(in, org.data(), org.size() * 8) ||
        !read_all(in, dir.data(), dir.size() * 8))
        return 1;
    fclose(in);

    std::vector<real> sr(surf.begin(), surf.end()), o(org.begin(), org.end()), d(dir.begin(), dir.end());
    std::vector<real> pt((size_t)nrays * 3), od((size_t)nrays * 3), opl((size_t)nrays);
    std::vector<int> lost(nrays), tir(nrays);
    for (int i = 0; i < nrays; ++i)
        optics_trace_ray(sr.data(), nsurf, (real)n0, &o[3 * (size_t)i], &d[3 * (size_t)i], &pt[3 * (size_t)i],
                         &od[3 * (size_t)i], &opl[i], &lost[i], &tir[i]);

    std::vector<double> pt64(pt.begin(), pt.end()), od64(od.begin(), od.end()), opl64(opl.begin(), opl.end());
    FILE *out = fopen(argv[2], "wb");
    if (!out) { perror("open output"); return 1; }
    fwrite(pt64.data(), 8, pt64.size(), out);
    fwrite(od64.data(), 8, od64.size(), out);
    fwrite(opl64.data(), 8, opl64.size(), out);
    fwrite(lost.data(), 4, lost.size(), out);
    fwrite(tir.data(), 4, tir.size(), out);
    fclose(out);
    return 0;
}
