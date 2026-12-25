// Optional offline evaluation. Reproduce the original per-life NumPy sums on large 38x4 inputs.
#include <cstddef>
#include <cstring>
#include <cuda_runtime.h>
#include <new>
constexpr int K = 776, N = 512, M = 152, B = 8;
constexpr size_t W = N * K, P = B * M * K, O = B * M * N;
struct Slot {
    float *a;
    cudaStream_t stream;
};

template <int Rows, bool Dual>
__device__ __forceinline__ void panel(const float *__restrict__ x, const float *__restrict__ w, int first,
                                      int end, float (&tot)[Rows]) {
    float a[Rows] = {}, b[Rows] = {};
#pragma unroll 4
    for (int k = first; k < end; k += 2) {
        const float u = w[k * N], v = w[(k + 1) * N];
#pragma unroll
        for (int i = 0; i < Rows; ++i) {
            const float2 pair = *reinterpret_cast<const float2 *>(x + i * K + k);
            a[i] = __fmaf_rn(pair.x, u, a[i]);
            if (Dual)
                b[i] = __fmaf_rn(pair.y, v, b[i]);
            else
                a[i] = __fmaf_rn(pair.y, v, a[i]);
        }
    }
#pragma unroll
    for (int i = 0; i < Rows; ++i) {
        float s = Dual ? __fadd_rn(a[i], b[i]) : a[i];
        tot[i] = __fadd_rn(tot[i], s);
    }
}

template <int Rows, bool Dual>
__device__ __forceinline__ void solve(const float *x, const float *w, float *y) {
    float z[Rows] = {};
    panel<Rows, Dual>(x, w, 0, 320, z);
    panel<Rows, Dual>(x, w, 320, 552, z);
    panel<Rows, Dual>(x, w, 552, K, z);
#pragma unroll
    for (int i = 0; i < Rows; ++i)
        y[i * N] = z[i];
}

// 24 six-row tiles, then eight rows. Remap the four disjoint pieces of
// the alternate-order output band to a single warp. No sharing across lives.
__global__ void project(const float *__restrict__ x, const float *__restrict__ w, float *__restrict__ y) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    int tile = blockIdx.y, row = blockIdx.z * M + tile * 6;
    int col;
    if (tile == 24)
        col = t;
    else if (t < 32)
        col = (t < 8 ? t : t < 24 ? 240 + t : 480 + t);
    else
        col = t - 24 + (t >= 272 ? 16 : 0);
    x += row * K;
    w += col;
    y += row * N + col;
    if (tile == 24) {
        if (t < 256)
            solve<8, true>(x, w, y);
        else
            solve<8, false>(x, w, y);
    } else {
        if (!(tile & 1) && t < 32)
            solve<6, true>(x, w, y);
        else
            solve<6, false>(x, w, y);
    }
}
extern "C" const char *projection_error(int err) { return cudaGetErrorString(static_cast<cudaError_t>(err)); }
extern "C" int projection_create(const float *transposed, Slot **out) {
    cudaError_t e = cudaSetDeviceFlags(cudaDeviceScheduleBlockingSync);
    if (e != cudaSuccess)
        return e;
    if (!transposed || !out)
        return cudaErrorInvalidValue;
    Slot *p = new (std::nothrow) Slot{};
    if (!p)
        return cudaErrorMemoryAllocation;
    e = cudaStreamCreateWithFlags(&p->stream, cudaStreamNonBlocking);
    if (!e)
        e = cudaMalloc(&p->a, (W + P + O) * sizeof(float));
    if (!e)
        e = cudaMemcpyAsync(p->a, transposed, W * sizeof(float), cudaMemcpyHostToDevice, p->stream);
    if (!e)
        e = cudaStreamSynchronize(p->stream);
    if (e) {
        if (p->a)
            cudaFree(p->a);
        if (p->stream)
            cudaStreamDestroy(p->stream);
        delete p;
        return e;
    }
    *out = p;
    return 0;
}
extern "C" int projection_close(Slot *p) {
    if (!p)
        return cudaErrorInvalidValue;
    cudaError_t e = cudaStreamDestroy(p->stream);
    cudaError_t f = cudaFree(p->a);
    delete p;
    return e ? e : f;
}
extern "C" int projection_run(Slot *p, const float *src, float *dst, int lives) {
    if (!p || !src || !dst || lives < 1 || lives > B)
        return cudaErrorInvalidValue;
    float *x = p->a + W, *y = x + P;
    cudaError_t e =
        cudaMemcpyAsync(x, src, size_t(lives) * M * K * sizeof(float), cudaMemcpyHostToDevice, p->stream);
    if (!e) {
        project<<<dim3(4, 25, lives), 128, 0, p->stream>>>(x, p->a, y);
        e = cudaGetLastError();
    }
    if (!e)
        e = cudaMemcpyAsync(dst, y, size_t(lives) * M * N * sizeof(float), cudaMemcpyDeviceToHost, p->stream);
    cudaError_t f = cudaStreamSynchronize(p->stream);
    return e ? e : f;
}
