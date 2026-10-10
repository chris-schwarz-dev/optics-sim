// nvcc build of the ray-trace kernel (optics_trace.h defines
// optics_trace_kernel when compiled as CUDA). Produces a module/fatbin you
// can load from any CUDA host program:
//
//   nvcc -O3 -arch=sm_86 -ptx optics_trace.cu -o optics_trace.ptx            (double)
//   nvcc -O3 -arch=sm_86 -DOPT_REAL=float -ptx optics_trace.cu -o optics_trace_f32.ptx
//
// The Python wrapper (python/optics/gpu.py) compiles the identical header at
// run time through NVRTC (CuPy), so no nvcc/MSVC install is needed to use or
// test it; this file exists for building standalone CUDA applications.
#include "optics_trace.h"
