/*
 * Optional local evaluation kernel, FP32 776 -> 512, original per-life tile order.
 *
 * The Python caller supplies contiguous float32 inputs, packed immutable weights,
 * a private scratch buffer, padded gather indices and a validated plan.
 * This only targets one CPU arithmetic path. Every experiment compares the actual
 * width-256 weights at all permitted active batch sizes with the original NumPy
 * projection first. Do not enable contraction, reassociation or fast-math.
 *
 * Each vector carries eight independent output channels. Mode 0 advances six
 * input rows with one accumulator per channel. Mode 1 advances three rows with
 * separate even and odd accumulators. The two are added at the end of the K
 * panel, never at the boundary between a common prefix and a private suffix.
 */
#include <immintrin.h>
#include <stdint.h>
#include <stdlib.h>
typedef __m256 vec;
#define V(x) _mm256_loadu_ps((x))
#define Z _mm256_setzero_ps()
#define R(i) vec a##i = Z, b##i = Z
#define X(i) const float *x##i = x + ix[i] * k
#define M(i, j)                                                                                              \
    do {                                                                                                     \
        vec z = _mm256_broadcast_ss(x##j + h);                                                               \
        a##i = _mm256_fmadd_ps(z, u, a##i);                                                                  \
        b##i = _mm256_fmadd_ps(z, v, b##i);                                                                  \
    } while (0)
#define S(i)                                                                                                 \
    do {                                                                                                     \
        float *p = dst + ix[i] * n;                                                                          \
        vec z0 = (!begin ? Z : V(p + o0)), z1 = (!begin ? Z : V(p + o1));                                    \
        _mm256_storeu_ps(p + o0, _mm256_add_ps(z0, a##i));                                                   \
        _mm256_storeu_ps(p + o1, _mm256_add_ps(z1, b##i));                                                   \
    } while (0)
#define ADD(i, j)                                                                                            \
    do {                                                                                                     \
        a##i = _mm256_add_ps(a##i, a##j);                                                                    \
        b##i = _mm256_add_ps(b##i, b##j);                                                                    \
    } while (0)
static inline void six(const float *restrict w, const float *restrict x, float *restrict dst,
                       const int *restrict ix, int n, int k, int begin, int end, int o0, int o1, int count) {
    R(0);
    R(1);
    R(2);
    R(3);
    R(4);
    R(5);
    X(0);
    X(1);
    X(2);
    X(3);
    X(4);
    X(5);
    for (int h = begin; h < end; h++) {
        vec u = V(w + 16 * h), v = V(w + 16 * h + 8);
        M(0, 0);
        M(1, 1);
        M(2, 2);
        M(3, 3);
        M(4, 4);
        M(5, 5);
    }
    S(0);
    if (count > 1)
        S(1);
    if (count > 2)
        S(2);
    if (count > 3)
        S(3);
    if (count > 4)
        S(4);
    if (count > 5)
        S(5);
}
static inline void three(const float *restrict w, const float *restrict x, float *restrict dst,
                         const int *restrict ix, int n, int k, int begin, int end, int o0, int o1,
                         int count) {
    R(0);
    R(1);
    R(2);
    R(3);
    R(4);
    R(5);
    X(0);
    X(1);
    X(2);
    for (int h = begin; h < end;) {
        vec u = V(w + 16 * h), v = V(w + 16 * h + 8);
        M(0, 0);
        M(1, 1);
        M(2, 2);
        ++h;
        u = V(w + 16 * h);
        v = V(w + 16 * h + 8);
        M(3, 0);
        M(4, 1);
        M(5, 2);
        ++h;
    }
    ADD(0, 3);
    ADD(1, 4);
    ADD(2, 5);
    S(0);
    if (count > 1)
        S(1);
    if (count > 2)
        S(2);
}
#define AX(i) vec a##i = (reuse ? V(mem + back[i] * 16) : Z), b##i = (reuse ? V(mem + back[i] * 16 + 8) : Z)
#define BX(i, j)                                                                                             \
    vec a##i = (reuse ? V(mem + back[j] * 32) : Z), b##i = (reuse ? V(mem + back[j] * 32 + 8) : Z)
#define TX(i, j)                                                                                             \
    vec a##i = (reuse ? V(mem + back[j] * 32 + 16) : Z), b##i = (reuse ? V(mem + back[j] * 32 + 24) : Z)
#define SAVE(i, j, off, stride)                                                                              \
    do {                                                                                                     \
        _mm256_storeu_ps(mem + (stride) * (j) + (off), a##i);                                                \
        _mm256_storeu_ps(mem + (stride) * (j) + (off) + 8, b##i);                                            \
    } while (0)
static inline __attribute__((always_inline)) void share6(const float *restrict w, const float *restrict x,
                                                         float *restrict dst, const int *restrict ix, int n,
                                                         int k, int begin, int end, int o0, int o1, int count,
                                                         float *mem, const int *back, int keep, int reuse) {
    AX(0);
    AX(1);
    AX(2);
    AX(3);
    AX(4);
    AX(5);
    X(0);
    X(1);
    X(2);
    X(3);
    X(4);
    X(5);
    for (int h = begin; h < end; h++) {
        vec u = V(w + 16 * h), v = V(w + 16 * h + 8);
        M(0, 0);
        M(1, 1);
        M(2, 2);
        M(3, 3);
        M(4, 4);
        M(5, 5);
    }
    if (keep) {
        SAVE(0, 0, 0, 16);
        SAVE(1, 1, 0, 16);
        SAVE(2, 2, 0, 16);
        SAVE(3, 3, 0, 16);
        SAVE(4, 4, 0, 16);
        SAVE(5, 5, 0, 16);
    } else {
        S(0);
        if (count > 1)
            S(1);
        if (count > 2)
            S(2);
        if (count > 3)
            S(3);
        if (count > 4)
            S(4);
        if (count > 5)
            S(5);
    }
}
static inline __attribute__((always_inline)) void share3(const float *restrict w, const float *restrict x,
                                                         float *restrict dst, const int *restrict ix, int n,
                                                         int k, int begin, int end, int o0, int o1, int count,
                                                         float *mem, const int *back, int keep, int reuse) {
    BX(0, 0);
    BX(1, 1);
    BX(2, 2);
    TX(3, 0);
    TX(4, 1);
    TX(5, 2);
    X(0);
    X(1);
    X(2);
    for (int h = begin; h < end;) {
        vec u = V(w + 16 * h), v = V(w + 16 * h + 8);
        M(0, 0);
        M(1, 1);
        M(2, 2);
        ++h;
        u = V(w + 16 * h);
        v = V(w + 16 * h + 8);
        M(3, 0);
        M(4, 1);
        M(5, 2);
        ++h;
    }
    if (keep) {
        SAVE(0, 0, 0, 32);
        SAVE(1, 1, 0, 32);
        SAVE(2, 2, 0, 32);
        SAVE(3, 0, 16, 32);
        SAVE(4, 1, 16, 32);
        SAVE(5, 2, 16, 32);
    } else {
        ADD(0, 3);
        ADD(1, 4);
        ADD(2, 5);
        S(0);
        if (count > 1)
            S(1);
        if (count > 2)
            S(2);
    }
}
void project_shared_v1(const float *restrict weights, const float *restrict x, float *restrict dst,
                       const int *restrict plan, const int *restrict rows, float *restrict mem, int tasks) {
    const int n = 512, k = 776;
    for (int t = 0; t < tasks; t++, plan += 11) {
        const int o0 = plan[0], o1 = plan[1];
        const float *w = weights + plan[2] * k * 16;
        const int *order = rows + plan[3];
        int count = plan[4], mode = plan[5], begin = plan[6], mid = plan[7], end = plan[8], groups = plan[10];
        const int *prefix = rows + plan[9], *back = prefix + groups + 6;
        if (!groups) {
            if (!mode) {
                for (int j = 0; j < count; j += 6)
                    six(w, x, dst, order + j, n, k, begin, end, o0, o1, count - j);
            } else {
                for (int j = 0; j < count; j += 3)
                    three(w, x, dst, order + j, n, k, begin, end, o0, o1, count - j);
            }
        } else if (!mode) {
            for (int j = 0; j < groups; j += 6)
                share6(w, x, dst, prefix + j, n, k, begin, mid, o0, o1, groups - j, mem + 16 * j, NULL, 1, 0);
            for (int j = 0; j < count; j += 6)
                share6(w, x, dst, order + j, n, k, mid, end, o0, o1, count - j, mem, back + j, 0, 1);
        } else {
            for (int j = 0; j < groups; j += 3)
                share3(w, x, dst, prefix + j, n, k, begin, mid, o0, o1, groups - j, mem + 32 * j, NULL, 1, 0);
            for (int j = 0; j < count; j += 3)
                share3(w, x, dst, order + j, n, k, mid, end, o0, o1, count - j, mem, back + j, 0, 1);
        }
    }
}
