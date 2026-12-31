// The programs that run on an NVIDIA GPU.
//
// Clang turns this file into PTX, which NVIDIA's driver compiles for the card it finds. The same file is also compiled for the
// processor by fake_cuda.c, so everything but the driver can be tested on a computer without such a card.
//
// Most kernels say what one thread does alone. Others have several parts that begin with THREADS: all 256 threads of a block finish
// one part before the next begins, and what they leave in SHARED memory is there for all of them. No variable lives from one part
// to the next, because the stand-in goes through the threads one by one in each part.
//
// All arguments are 64 bits wide. A kernel gets the number of its thread and uses as many as it needs.

typedef unsigned char u8;
typedef unsigned short u16;
typedef unsigned int u32;
typedef unsigned long long u64;
typedef long long i64;

#ifdef __NVPTX__
#define G __attribute__((address_space(1)))
#define KERNEL(name, ...) __attribute__((nvptx_kernel)) void name(__VA_ARGS__)
#define BLOCK 256
#define LANE ((u64)__nvvm_read_ptx_sreg_tid_x())
#define THREAD ((u64)__nvvm_read_ptx_sreg_ctaid_x() * BLOCK + LANE)
#define JOB ((u64)__nvvm_read_ptx_sreg_ctaid_y())
#define BLOCK_X ((u64)__nvvm_read_ptx_sreg_ctaid_x())
#define SHARED(type, name, n) static __attribute__((address_space(3))) type name[n]
#define THREADS for (int once_ = 1; once_; once_ = 0, __nvvm_barrier_sync(0))
#define INLINE static inline __attribute__((always_inline))
// Clang has no 16-bit numbers for this target.
INLINE float wide(u16 x) { float y; __asm__("cvt.f32.f16 %0, %1;" : "=f"(y) : "h"(x)); return y; }
INLINE u16 narrow(float x) { u16 y; __asm__("cvt.rn.f16.f32 %0, %1;" : "=h"(y) : "f"(x)); return y; }
#endif

INLINE float fma1(float a, float b, float c) { return __builtin_fmaf(a, b, c); }
INLINE float bits(u32 x) { union { u32 i; float f; } v; v.i = x; return v.f; }
INLINE u32 unbits(float x) { union { u32 i; float f; } v; v.f = x; return v.i; }
INLINE float at_f16(const G u8 *p) { return wide(*(const G u16 *)p); }
INLINE u32 at_u32(const G u8 *p) { return *(const G u32 *)p; }

// e^x like llmlab.math.exp8.
INLINE float exp1(float v) {
    if (!(v >= -87.0f)) return 0.0f;
    if (v > 88.0f) v = 88.0f;
    float t = v * 1.44269504f;
    int n = (int)(t + (t < 0.0f ? -0.5f : 0.5f));
    float f = (float)n;
    float r = fma1(f, -0.693145752f, v);
    r = fma1(f, -0.00000142860677f, r);
    float p = 0.00138888889f;
    p = fma1(p, r, 0.00833333333f);
    p = fma1(p, r, 0.0416666667f);
    p = fma1(p, r, 0.166666667f);
    p = fma1(p, r, 0.5f);
    p = fma1(p, r, 1.0f);
    p = fma1(p, r, 1.0f);
    return p * bits((u32)(n + 127) << 23);
}

// The natural logarithm of a positive number.
INLINE float log1(float x) {
    u32 i = unbits(x) - 0x3F3504F3u;  // The square root of a half.
    int n = (int)i >> 23;
    float m = bits((i & 0x007FFFFFu) + 0x3F3504F3u);
    float f = (m - 1.0f) / (m + 1.0f), q = f * f;
    float p = fma1(fma1(fma1(fma1(0.111111111f, q, 0.142857143f), q, 0.2f), q, 0.333333333f), q, 1.0f);
    return fma1((float)n, 0.693147181f, 2.0f * f * p);
}

INLINE float sigmoid(float x) { return 1.0f / (1.0f + exp1(-x)); }
INLINE float silu(float x) { return x / (1.0f + exp1(-x)); }

SHARED(float, tmp, BLOCK);
SHARED(float, few, 64);

// Adds up what the threads of a block left in tmp, in two parts: afterwards the sum of few[0..16] is the result.
#define ADD_UP                                                                                                              \
    THREADS {                                                                                                              \
        if (LANE >= 16) continue;                                                                                          \
        float s = 0.0f;                                                                                                    \
        for (int k = 0; k < 16; k++) s += tmp[LANE + k * 16];                                                              \
        few[LANE] = s;                                                                                                     \
    }
INLINE float added(void) {
    float s = 0.0f;
#pragma clang loop unroll(full)
    for (int k = 0; k < 16; k++) s += few[k];
    return s;
}

// ---- Products of a packed matrix and vectors. See src/kern.blood for the formats.
//
// `cut` threads make one row of one result, each from its share of the columns. The block says which vector: with `jobs`, four
// numbers for each job (the addresses of the matrix, the vector and the result, and how many rows), else vector `job` of `x` and
// result `job` of `y`, `step` and `stride` numbers apart. A job without a matrix is skipped.
//
// `then` says what happens to a result: 0 stores it, 1 adds it to what is there. 2 is for the mixers of Qwen4 with `a` streams: the
// first `b` rows are what the second matrix of a mixer gets, the others are how much each stream gets of a step's result. 3 adds it
// to all `a` streams, times that much, which for vector `job` is at `give + job * b`.
//
// Blocks with the same rows and different vectors run side by side, so that they can share what they read.

#ifdef __NVPTX__
#define PART ((u64)__nvvm_read_ptx_sreg_ctaid_y() * BLOCK + LANE)
#define VECTOR ((u64)__nvvm_read_ptx_sreg_ctaid_x())
#endif

typedef struct { const G u8 *w; const G float *x; G float *y; u64 row, part; } Place;

INLINE int find(Place *p, const G u64 *jobs, const G u8 *w, const G float *x, G float *y, u64 rows, u64 step, u64 stride, u64 cut) {
    u64 job = VECTOR;
    p->row = PART / cut;
    p->part = PART % cut;
    if (jobs) {
        p->w = (const G u8 *)jobs[job * 4];
        p->x = (const G float *)jobs[job * 4 + 1];
        p->y = (G float *)jobs[job * 4 + 2];
        return p->w && p->row < jobs[job * 4 + 3];
    }
    p->w = w;
    p->x = x + job * step;
    p->y = y + job * stride;
    return p->row < rows;
}

INLINE void finish(G float *y, u64 row, u64 rows, float v, u64 then, const G float *give, u64 a, u64 b) {
    if (then == 0) y[row] = v;
    else if (then == 1) y[row] += v;
    else if (then == 2) y[row] = row < b ? silu(v / (float)a) : 2.0f * sigmoid(v / (float)a);
    else for (u64 s = 0; s < a; s++) y[s * rows + row] += v * give[VECTOR * b + s];
}

#define PRODUCT(name)                                                                                                       \
    KERNEL(name, const G u64 *jobs, const G u8 *w_, const G float *x_, G float *y_, u64 rows, u64 cols_, u64 stride, u64 then, u64 cut,   \
           const G float *give, u64 a, u64 b_, u64 step) {                                                                                         \
        THREADS {                                                                                                          \
            Place p;                                                                                                       \
            if (!find(&p, jobs, w_, x_, y_, rows, step, stride, cut)) continue;                                           \
            const u64 cols = cols_ / cut, r = p.row % 8, g = p.row / 8 * cut + p.part;                                     \
            const G u8 *w = p.w;                                                                                           \
            const G float *x = p.x + p.part * cols;                                                                        \
            float tot = 0.0f;
#define END                                                                                                                \
            tmp[LANE] = tot;                                                                                               \
        }                                                                                                                  \
        THREADS {                                                                                                          \
            Place p;                                                                                                       \
            if (!find(&p, jobs, w_, x_, y_, rows, step, stride, cut) || p.part) continue;                                 \
            float v = tmp[LANE];                                                                                           \
            for (u64 i = 1; i < cut; i++) v += tmp[LANE + i];                                                              \
            finish(p.y, p.row, rows, v, then, give, a, b_);                                                                \
        }                                                                                                                  \
    }

// The 8 weights that a row has in one 32-bit word, times their numbers.
INLINE float nib8(u32 v, const G float *x) {
    float s = (float)(v & 15) * x[0];
    s = fma1((float)(v >> 16 & 15), x[1], s);
    s = fma1((float)(v >> 4 & 15), x[2], s);
    s = fma1((float)(v >> 20 & 15), x[3], s);
    s = fma1((float)(v >> 8 & 15), x[4], s);
    s = fma1((float)(v >> 24 & 15), x[5], s);
    s = fma1((float)(v >> 12 & 15), x[6], s);
    return fma1((float)(v >> 28), x[7], s);
}

INLINE float sum32(const G float *x) {
    float s = 0.0f;
#pragma clang loop unroll(full)
    for (int i = 0; i < 32; i++) s += x[i];
    return s;
}

INLINE float byte4(u32 v, const G float *x) {
    float s = (float)(signed char)v * x[0];
    s = fma1((float)(signed char)(v >> 16), x[1], s);
    s = fma1((float)(signed char)(v >> 8), x[2], s);
    return fma1((float)(signed char)(v >> 24), x[3], s);
}

PRODUCT(mul_full)
    const G float *m = (const G float *)(w + g * cols * 32) + r;
    for (u64 c = 0; c < cols; c++) tot = fma1(m[c * 8], x[c], tot);
END

PRODUCT(mul_short)
    const G u16 *m = (const G u16 *)(w + g * cols * 16) + r;
    for (u64 c = 0; c < cols; c++) tot = fma1(wide(m[c * 8]), x[c], tot);
END

PRODUCT(mul_brain)
    const G u16 *m = (const G u16 *)(w + g * cols * 16) + r;
    for (u64 c = 0; c < cols; c++) tot = fma1(bits((u32)m[c * 8] << 16), x[c], tot);
END

// Goes through the blocks of 32 columns eight at a time. All their words are asked for before the first is needed, because the
// memory takes long to answer. What is left over goes one by one.
#define BLOCKS(size, words, type, load, use)                                                                                \
    w += g * (cols / 32 * size);                                                                                           \
    u64 b = cols / 32;                                                                                                     \
    for (; b >= 8; b -= 8, w += 8 * size, x += 256) {                                                                      \
        type v[8 * words];                                                                                                 \
        float d[16];                                                                                                       \
        _Pragma("clang loop unroll(full)") for (int k = 0; k < 8; k++) load(w + k * size, r, v + k * words, d + k * 2);     \
        _Pragma("clang loop unroll(full)") for (int k = 0; k < 8; k++) tot = use(v + k * words, d + k * 2, x + k * 32, tot); \
    }                                                                                                                      \
    for (; b > 0; b--, w += size, x += 32) {                                                                               \
        type v[words];                                                                                                     \
        float d[2];                                                                                                        \
        load(w, r, v, d);                                                                                                  \
        tot = use(v, d, x, tot);                                                                                           \
    }

#define WORDS(n, at, step)                                                                                                  \
    _Pragma("clang loop unroll(full)") for (int i = 0; i < n; i++) v[i] = at_u32(w + at + i * step + r * 4);

INLINE void nib_load(const G u8 *w, u64 r, u32 *v, float *d) {
    d[0] = at_f16(w + r * 2);
    WORDS(4, 16, 32)
}
INLINE float nib_use(const u32 *v, const float *d, const G float *x, float tot) {
    float i = nib8(v[0], x) + nib8(v[1], x + 8) + nib8(v[2], x + 16) + nib8(v[3], x + 24);
    return fma1(d[0], i - 8.0f * sum32(x), tot);
}
PRODUCT(mul_nib)
    BLOCKS(144, 4, u32, nib_load, nib_use)
END

PRODUCT(mul_knib)
    w += g * (cols / 256 * 1184);
    for (u64 b = 0; b < cols / 256; b++, w += 1184) {
        // All words of 256 columns are asked for before the first is needed, because the memory takes long to answer.
        u32 v[32];
        float d = at_f16(w + r * 2);
        float low = at_f16(w + 16 + r * 2);
#pragma clang loop unroll(full)
        for (int i = 0; i < 32; i++) v[i] = at_u32(w + 48 + i / 4 * 144 + i % 4 * 32 + r * 4);
        float pos = 0.0f;
        float neg = 0.0f;
#pragma clang loop unroll(full)
        for (int j = 0; j < 8; j++, x += 32) {
            const G u8 *h = w + 32 + j * 144;
            float i = nib8(v[j * 4], x) + nib8(v[j * 4 + 1], x + 8) + nib8(v[j * 4 + 2], x + 16) + nib8(v[j * 4 + 3], x + 24);
            pos = fma1((float)h[r], i, pos);
            neg = fma1((float)h[8 + r], sum32(x), neg);
        }
        tot = tot + d * pos - low * neg;
    }
END

// Q5_K, like Q4_K, with the fifth bits of 32 columns in one word more. `h` starts at the bits for the pairs in `v`.
INLINE float five8(u32 v, u32 h, const G float *x) {
    float s = 0.0f;
#pragma clang loop unroll(full)
    for (int k = 0; k < 4; k++) {
        s = fma1((float)((v >> (k * 4) & 15) | (h >> k & 1) << 4), x[k * 2], s);
        s = fma1((float)((v >> (k * 4 + 16) & 15) | (h >> (k + 16) & 1) << 4), x[k * 2 + 1], s);
    }
    return s;
}
PRODUCT(mul_five)
    w += g * (cols / 256 * 1440);
    for (u64 b = 0; b < cols / 256; b++, w += 1440) {
        u32 v[40];
        float d = at_f16(w + r * 2);
        float low = at_f16(w + 16 + r * 2);
#pragma clang loop unroll(full)
        for (int i = 0; i < 40; i++) v[i] = at_u32(w + 48 + i / 5 * 176 + i % 5 * 32 + r * 4);
        float pos = 0.0f;
        float neg = 0.0f;
#pragma clang loop unroll(full)
        for (int j = 0; j < 8; j++, x += 32) {
            const G u8 *f = w + 32 + j * 176;
            const u32 *p = v + j * 5;
            float i = five8(p[0], p[4], x) + five8(p[1], p[4] >> 4, x + 8) + five8(p[2], p[4] >> 8, x + 16) + five8(p[3], p[4] >> 12, x + 24);
            pos = fma1((float)f[r], i, pos);
            neg = fma1((float)f[8 + r], sum32(x), neg);
        }
        tot = tot + d * pos - low * neg;
    }
END

INLINE float sum16(const G float *x) {
    float s = 0.0f;
#pragma clang loop unroll(full)
    for (int i = 0; i < 16; i++) s += x[i];
    return s;
}

// 16 weights of two bits, and of a third one in `h` if there are any. The third bit stands for 4, and `less` is taken off each.
INLINE float two16(u32 v, u32 h, float less, const G float *x) {
    float s = 0.0f;
#pragma clang loop unroll(full)
    for (int k = 0; k < 8; k++) {
        s = fma1((float)((v >> (k * 2) & 3) | (h >> k & 1) << 2) - less, x[k * 2], s);
        s = fma1((float)((v >> (k * 2 + 16) & 3) | (h >> (k + 16) & 1) << 2) - less, x[k * 2 + 1], s);
    }
    return s;
}

PRODUCT(mul_three)
    w += g * (cols / 256 * 912);
    for (u64 b = 0; b < cols / 256; b++, w += 912) {
        u32 v[24];
        float d = at_f16(w + r * 2);
#pragma clang loop unroll(full)
        for (int i = 0; i < 24; i++) v[i] = at_u32(w + 32 + i / 3 * 112 + i % 3 * 32 + r * 4);
        float pos = 0.0f;
#pragma clang loop unroll(full)
        for (int j = 0; j < 8; j++, x += 32) {
            const G u8 *f = w + 16 + j * 112;
            pos = fma1((float)(signed char)f[r], two16(v[j * 3 + 1], v[j * 3], 4.0f, x), pos);
            pos = fma1((float)(signed char)f[8 + r], two16(v[j * 3 + 2], v[j * 3] >> 8, 4.0f, x + 16), pos);
        }
        tot = fma1(d, pos, tot);
    }
END

PRODUCT(mul_two)
    w += g * (cols / 256 * 672);
    for (u64 b = 0; b < cols / 256; b++, w += 672) {
        u32 v[16];
        float d = at_f16(w + r * 2);
        float low = at_f16(w + 16 + r * 2);
#pragma clang loop unroll(full)
        for (int i = 0; i < 16; i++) v[i] = at_u32(w + 48 + i / 2 * 80 + i % 2 * 32 + r * 4);
        float pos = 0.0f;
        float neg = 0.0f;
#pragma clang loop unroll(full)
        for (int j = 0; j < 8; j++, x += 32) {
            u32 a = w[32 + j * 80 + r], c = w[40 + j * 80 + r];
            pos = fma1((float)(a & 15), two16(v[j * 2], 0, 0.0f, x), pos);
            pos = fma1((float)(c & 15), two16(v[j * 2 + 1], 0, 0.0f, x + 16), pos);
            neg = fma1((float)(a >> 4), sum16(x), neg);
            neg = fma1((float)(c >> 4), sum16(x + 16), neg);
        }
        tot = tot + d * pos - low * neg;
    }
END

// The sizes 0, 1, 2, 3, 4, 6, 8, 12 of MXFP4, doubled values of the format, with the sign in the fourth bit.
INLINE float mx1(u32 v) {
    float m = (float)(u32)(0x0C08060403020100ull >> ((v & 7) * 8) & 255);
    return v & 8 ? -m : m;
}

INLINE float mx4(u32 v, const G float *x) {
    float s = mx1(v) * x[0];
    s = fma1(mx1(v >> 8), x[1], s);
    s = fma1(mx1(v >> 4), x[2], s);
    return fma1(mx1(v >> 12), x[3], s);
}

INLINE void mx_load(const G u8 *w, u64 r, u32 *v, float *d) {
    u32 e = w[r];
    d[0] = e < 2 ? 0.0f : bits((e - 1) << 23);
#pragma clang loop unroll(full)
    for (int i = 0; i < 8; i++) v[i] = *(const G u16 *)(w + 8 + i * 16 + r * 2);
}
INLINE float mx_use(const u32 *v, const float *d, const G float *x, float tot) {
    float s = 0.0f;
#pragma clang loop unroll(full)
    for (int i = 0; i < 8; i++) s += mx4(v[i], x + i * 4);
    return fma1(d[0], s, tot);
}
PRODUCT(mul_mx)
    BLOCKS(136, 8, u32, mx_load, mx_use)
END

// The 16 steps of the IQ4 formats, from -127 to 113.
INLINE float step1(u32 v) {
    u64 t = v & 8 ? 0x7159453526190D01ull : 0xF6EADDCFBFAD9881ull;
    return (float)(signed char)(t >> ((v & 7) * 8));
}
INLINE float step4(u32 v, const G float *x) {
    float s = step1(v) * x[0];
    s = fma1(step1(v >> 8), x[1], s);
    s = fma1(step1(v >> 4), x[2], s);
    return fma1(step1(v >> 12), x[3], s);
}
INLINE float steps(const u32 *v, const G float *x) {
    float s = 0.0f;
#pragma clang loop unroll(full)
    for (int i = 0; i < 8; i++) s += step4(v[i], x + i * 4);
    return s;
}
INLINE void bent_load(const G u8 *w, u64 r, u32 *v, float *d) {
    d[0] = at_f16(w + r * 2);
#pragma clang loop unroll(full)
    for (int i = 0; i < 8; i++) v[i] = *(const G u16 *)(w + 16 + i * 16 + r * 2);
}
INLINE float bent_use(const u32 *v, const float *d, const G float *x, float tot) { return fma1(d[0], steps(v, x), tot); }
PRODUCT(mul_bent)
    BLOCKS(144, 8, u32, bent_load, bent_use)
END

PRODUCT(mul_curve)
    w += g * (cols / 256 * 1104);
    for (u64 b = 0; b < cols / 256; b++, w += 1104) {
        u32 v[64];
        float d = at_f16(w + r * 2);
#pragma clang loop unroll(full)
        for (int i = 0; i < 64; i++) v[i] = *(const G u16 *)(w + 24 + i / 8 * 136 + i % 8 * 16 + r * 2);
        float s = 0.0f;
#pragma clang loop unroll(full)
        for (int j = 0; j < 8; j++, x += 32) s = fma1((float)(signed char)w[16 + j * 136 + r], steps(v + j * 8, x), s);
        tot = fma1(d, s, tot);
    }
END

// The levels of the IQ2 formats, half of those of IQ3_XXS, and those of IQ3_S, with the sign in the fourth bit.
#define DOTS 0x2B1908ull
#define GRID 0x1F1A16120E0A0602ull
#define ODDS 0x0F0D0B0907050301ull
INLINE float level1(u64 levels, u32 v) {
    float m = (float)(u32)(levels >> ((v & 7) * 8) & 255);
    return v & 8 ? -m : m;
}
INLINE float levels16(u64 levels, const u32 *v, const G float *x) {
    float s = 0.0f;
#pragma clang loop unroll(full)
    for (int i = 0; i < 4; i++, x += 4) {
        float t = level1(levels, v[i]) * x[0];
        t = fma1(level1(levels, v[i] >> 8), x[1], t);
        t = fma1(level1(levels, v[i] >> 4), x[2], t);
        s += fma1(level1(levels, v[i] >> 12), x[3], t);
    }
    return s;
}
#define UNEVEN(levels, by) \
    w += g * (cols / 256 * 1104); \
    for (u64 b = 0; b < cols / 256; b++, w += 1104) { \
        u32 v[64]; \
        float d = at_f16(w + r * 2) * by; \
        _Pragma("clang loop unroll(full)") for (int i = 0; i < 64; i++) v[i] = *(const G u16 *)(w + 24 + i / 8 * 136 + i % 8 * 16 + r * 2); \
        float s = 0.0f; \
        _Pragma("clang loop unroll(full)") for (int j = 0; j < 8; j++, x += 32) { \
            u32 f = w[16 + j * 136 + r]; \
            s = fma1((float)(f & 15) + 0.5f, levels16(levels, v + j * 8, x), s); \
            s = fma1((float)(f >> 4) + 0.5f, levels16(levels, v + j * 8 + 4, x + 16), s); \
        } \
        tot = fma1(d, s, tot); \
    }
PRODUCT(mul_dots)
    UNEVEN(DOTS, 0.25f)
END
PRODUCT(mul_grid)
    UNEVEN(GRID, 1.0f)
END
PRODUCT(mul_odds)
    UNEVEN(ODDS, 2.0f)
END

INLINE float bytes(const u32 *v, const G float *x, int words) {
    float s = 0.0f;
#pragma clang loop unroll(full)
    for (int i = 0; i < words; i++) s += byte4(v[i], x + i * 4);
    return s;
}

INLINE void byte_load(const G u8 *w, u64 r, u32 *v, float *d) {
    d[0] = at_f16(w + r * 2);
    WORDS(8, 16, 32)
}
INLINE float byte_use(const u32 *v, const float *d, const G float *x, float tot) { return fma1(d[0], bytes(v, x, 8), tot); }
PRODUCT(mul_byte)
    BLOCKS(272, 8, u32, byte_load, byte_use)
END

INLINE void half_load(const G u8 *w, u64 r, u32 *v, float *d) {
    d[0] = at_f16(w + r * 2);
    d[1] = at_f16(w + 16 + r * 2);
    WORDS(8, 32, 32)
}
INLINE float half_use(const u32 *v, const float *d, const G float *x, float tot) {
    return fma1(d[1], bytes(v + 4, x + 16, 4), fma1(d[0], bytes(v, x, 4), tot));
}
PRODUCT(mul_half)
    BLOCKS(288, 8, u32, half_load, half_use)
END

// ---- Vectors.

// y[i] += x[i % period], for `count` numbers. Nothing if there is no x.
KERNEL(add, G float *y, const G float *x, u64 count, u64 period) {
    u64 i = THREAD;
    if (i < count) y[i] += x[period == count ? i : i % period];
}

// Each row of x divided by its root mean square and multiplied by w, which has `period` rows. One block for each row.
KERNEL(norm, const G float *x, const G float *w, G float *y, u64 rows, u64 cols, u64 period, double eps) {
    u64 row = BLOCK_X;
    if (row >= rows) return;
    x += row * cols;
    y += row * cols;
    w += row % period * cols;
    THREADS {
        float s = 0.0f;
        for (u64 c = LANE; c < cols; c += BLOCK) s = fma1(x[c], x[c], s);
        tmp[LANE] = s;
    }
    ADD_UP
    THREADS {
        float by = 1.0f / __builtin_sqrtf(added() / (float)cols + (float)eps);
        for (u64 c = LANE; c < cols; c += BLOCK) y[c] = x[c] * by * w[c];
    }
}

// The same for short rows, where each thread can afford to add up the squares itself.
KERNEL(short_norm, const G float *x, const G float *w, G float *y, u64 rows, u64 cols, double eps) {
    u64 i = THREAD, row = i / cols;
    if (row >= rows) return;
    float s = 0.0f;
    for (u64 c = 0; c < cols; c++) s = fma1(x[row * cols + c], x[row * cols + c], s);
    y[i] = x[i] * (1.0f / __builtin_sqrtf(s / (float)cols + (float)eps)) * w[i % cols];
}

// ---- Attention.

// Turns pair `j` of `half` at x by the angle whose cosine and sine are in cs.
#define TURN(x, cs, j, half, side)                                                                                          \
    u64 p = side ? j * 2 : j, q = side ? j * 2 + 1 : j + half;                                                             \
    float c = cs[j], s = cs[half + j];                                                                                     \
    float a = (x)[p], b = (x)[q];                                                                                          \
    float na = a * c - b * s, nb = a * s + b * c;

// Turns the queries, one pair for each thread.
KERNEL(turn, G float *x, const G float *cs, u64 n, u64 heads, u64 dim, u64 side) {
    u64 i = THREAD, half = dim / 2, j = i % half, h = i / half;
    if (h >= n * heads) return;
    x += h * dim;
    cs += h / heads * dim;
    TURN(x, cs, j, half, side)
    x[p] = na;
    x[q] = nb;
}

// Turns the keys and stores keys and values with 16 bits. The store has one row of `room` tokens for each head.
KERNEL(keep, const G float *k, const G float *v, const G float *cs, G u16 *ks, G u16 *vs, u64 first, u64 n, u64 heads, u64 dim, u64 side, u64 room) {
    u64 i = THREAD, half = dim / 2, j = i % half, h = i / half;
    if (h >= n * heads) return;
    u64 t = h / heads, to = ((h % heads) * room + first + t) * dim;
    k += h * dim;
    v += h * dim;
    cs += t * dim;
    TURN(k, cs, j, half, side)
    ks[to + p] = narrow(na);
    ks[to + q] = narrow(nb);
    vs[to + p] = narrow(v[p]);
    vs[to + q] = narrow(v[q]);
}

#define NEVER (-1.0e30f)
#define SPAN 64

// How well each query matches each earlier token. `all` is that many tokens, rounded up to a whole span.
// With `cells`, those are the tokens to look at: `all` numbers for each token, where one behind the newest token is none.
KERNEL(match, const G float *q, const G u16 *ks, G float *out, u64 first, u64 n, u64 heads, u64 share, u64 dim, u64 all, u64 window, double scale, u64 room, const G u32 *cells) {
    u64 i = THREAD, c = i % all, h = i / all;
    if (h >= n * heads) return;
    u64 pos = first + h / heads;
    if (cells) c = cells[h / heads * all + c];
    if (c > pos || (window && c + window <= pos)) {
        out[i] = NEVER;
        return;
    }
    ks += ((h % heads) / share * room + c) * dim;
    q += h * dim;
    float s = 0.0f;
    for (u64 j = 0; j < dim; j++) s = fma1(wide(ks[j]), q[j], s);
    out[i] = s * (float)scale;
}

// For a span of tokens and a query: the best match, the sum of e^(match - best), and the values weighted alike.
// One thread for each of these dim + 2 numbers.
KERNEL(mix, const G float *match, const G u16 *vs, G float *part, u64 n, u64 heads, u64 share, u64 dim, u64 all, u64 room, const G u32 *cells) {
    u64 i = THREAD, j = i % (dim + 2), job = i / (dim + 2);
    u64 span = job % (all / SPAN), h = job / (all / SPAN);
    if (h >= n * heads) return;
    match += h * all + span * SPAN;
    float best = NEVER;
    for (int c = 0; c < SPAN; c++) best = match[c] > best ? match[c] : best;
    if (j == 0 || best == NEVER) {
        part[i] = j == 0 ? best : 0.0f;
        return;
    }
    vs += (h % heads) / share * room * dim;
    if (cells) cells += h / heads * all;
    float s = 0.0f;
    for (int c = 0; c < SPAN; c++) {
        // Behind the newest token nothing was ever stored, and 0 times whatever is there may not be 0.
        if (match[c] == NEVER) continue;
        float e = exp1(match[c] - best);
        s = j == 1 ? s + e : fma1(e, wide(vs[(cells ? cells[span * SPAN + c] : span * SPAN + c) * dim + j - 2]), s);
    }
    part[i] = s;
}

// Puts the spans together. A head may also have a sink, which counts as a match without a value.
// With `gates`, the result is multiplied by the sigmoid of what is there, which has twice as many numbers for each head.
KERNEL(blend, const G float *part, const G float *sinks, G float *out, u64 n, u64 heads, u64 dim, u64 spans, const G float *gates) {
    u64 i = THREAD, j = i % dim, h = i / dim;
    if (h >= n * heads) return;
    part += h * spans * (dim + 2);
    float best = sinks ? sinks[h % heads] : NEVER;
    for (u64 c = 0; c < spans; c++) best = part[c * (dim + 2)] > best ? part[c * (dim + 2)] : best;
    float all = sinks ? exp1(sinks[h % heads] - best) : 0.0f;
    float s = 0.0f;
    for (u64 c = 0; c < spans; c++) {
        const G float *p = part + c * (dim + 2);
        float e = exp1(p[0] - best);
        all = fma1(e, p[1], all);
        s = fma1(e, p[2 + j], s);
    }
    out[i] = s / all * (gates ? sigmoid(gates[h * 2 * dim + j]) : 1.0f);
}

// ---- Experts.

// The best `used` experts of each token, best first, and their weights. One block for each token. Then the jobs of both products
// of each of them. `table` has the address of each expert, or 0 if it isn't on the card.
SHARED(u32, who, 256);
KERNEL(pick, const G float *route, G u32 *ids, G float *by, u64 n, u64 experts, u64 used, const G u64 *table, const G float *x, const G float *both,
       const G float *mid, const G float *parts, G u64 *in, G u64 *down, u64 embd, u64 ff, u64 half) {
    u64 t = BLOCK_X;
    if (t >= n) return;
    route += t * experts;
    THREADS {
        // An expert's rank is how many are better, or as good and earlier.
        for (u64 i = LANE; i < experts; i += BLOCK) {
            float r = route[i];
            u32 rank = 0;
            for (u64 j = 0; j < i; j++) rank += route[j] >= r;
            for (u64 j = i + 1; j < experts; j++) rank += route[j] > r;
            if (rank < used) { who[rank] = (u32)i; tmp[rank] = r; }
        }
    }
    THREADS {
        u64 k = LANE, i = t * used + k;
        if (k >= used) continue;
        float sum = 0.0f;
        for (u64 j = 0; j < used; j++) sum += exp1(tmp[j] - tmp[0]);
        ids[i] = who[k];
        by[i] = exp1(tmp[k] - tmp[0]) / sum;
        u64 w = table[who[k]];
        in[i * 4] = w;
        in[i * 4 + 1] = (u64)(x + t * embd);
        in[i * 4 + 2] = (u64)(both + i * ff * 2);
        in[i * 4 + 3] = ff * 2;
        down[i * 4] = w ? w + half : 0;
        down[i * 4 + 1] = (u64)(mid + i * ff);
        down[i * 4 + 2] = (u64)(parts + i * embd);
        down[i * 4 + 3] = embd;
    }
}

// The gate times the other branch, for `rows` rows of `both`, each of which has the gate first.
KERNEL(gate, const G float *both, G float *mid, const G u32 *ids, const G float *gate_bias, const G float *up_bias, u64 rows, u64 ff, u64 capped) {
    u64 i = THREAD, j = i % ff, row = i / ff;
    if (row >= rows) return;
    float g = both[row * 2 * ff + j], u = both[(row * 2 + 1) * ff + j];
    if (gate_bias) g += gate_bias[ids[row] * ff + j];
    if (up_bias) u += up_bias[ids[row] * ff + j];
    if (capped) {
        g = g < 7.0f ? g : 7.0f;
        u = u < -7.0f ? -7.0f : u > 7.0f ? 7.0f : u;
        mid[i] = g / (1.0f + exp1(g * -1.702f)) * (u + 1.0f);
    } else {
        mid[i] = g / (1.0f + exp1(-g)) * u;
    }
}

// Adds what the experts of each token said to it, except those that had no matrix in `jobs`, and what is in `more` if that isn't 0.
// With `give`, all `streams` get it, each times its number there; those of the next token are `stride` further.
KERNEL(gather, const G float *parts, const G float *by, const G u32 *ids, const G u64 *jobs, const G float *bias, G float *h, u64 n, u64 used, u64 embd,
       const G float *more, const G float *give, u64 streams, u64 stride) {
    u64 i = THREAD, t = i / embd, j = i % embd;
    if (t >= n) return;
    float s = more ? more[i] : 0.0f;
    for (u64 k = 0; k < used; k++) {
        if (!jobs[(t * used + k) * 4]) continue;
        float v = parts[(t * used + k) * embd + j];
        if (bias) v += bias[ids[t * used + k] * embd + j];
        s = fma1(by[t * used + k], v, s);
    }
    if (!give) h[i] += s;
    else for (u64 k = 0; k < streams; k++) h[(t * streams + k) * embd + j] += s * give[t * stride + k];
}

// ---- Qwen4. See src/qwen4.blood for what it is about.

// One vector out of the streams: their mean, after each number was multiplied by the sigmoid of its gate.
KERNEL(take, const G float *x, const G float *gates, G float *y, u64 n, u64 embd, u64 streams) {
    u64 i = THREAD, t = i / embd, j = i % embd;
    if (t >= n) return;
    float s = 0.0f;
    for (u64 k = 0; k < streams; k++) {
        u64 at = (t * streams + k) * embd + j;
        s += x[at] * sigmoid(gates[at]);
    }
    y[i] = s / (float)streams;
}

// A convolution of each channel with its own past, then silu. The last inputs are in `ring`, which has the token at `pos` in row
// `pos % size`. With `save` they are put there, which is only right when no row is still needed. With `more` the result is added.
KERNEL(conv, const G float *x, const G float *w, G float *ring, G float *y, u64 first, u64 n, u64 wide_, u64 stride, u64 kernel, u64 gap, u64 size, u64 save, u64 more) {
    u64 i = THREAD, t = i / wide_, c = i % wide_;
    if (t >= n) return;
    float s = 0.0f;
    for (u64 k = 0; k < kernel; k++) {
        u64 back = (kernel - 1 - k) * gap;
        if (back > first + t) continue;
        float v = back <= t ? x[(t - back) * stride + c] : ring[(first + t - back) % size * wide_ + c];
        s = fma1(w[k * wide_ + c], v, s);
    }
    s = silu(s);
    y[i] = more ? y[i] + s : s;
    if (save) ring[(first + t) % size * wide_ + c] = x[t * stride + c];
}

// Puts the last `size` inputs of a convolution into its ring.
KERNEL(save, const G float *x, G float *ring, u64 first, u64 n, u64 wide_, u64 stride, u64 size) {
    u64 i = THREAD, t = i / wide_, c = i % wide_;
    u64 count = n < size ? n : size;
    if (t >= count) return;
    t += n - count;
    ring[(first + t) % size * wide_ + c] = x[t * stride + c];
}

// Runs tokens through a delta net: each thread has one row of the matrix of one head. `x` has the queries, keys and values of each
// token, and `gates` how much each head learns and forgets. The matrices are kept `slots` times. Those from slot `from` are read.
// If there are fewer tokens than slots, those after each token go to the slots that follow, so that tokens can be taken back.
// Otherwise only the last ones are kept, in the next slot.
INLINE void net_row(int dim, const G float *x, const G float *gates, G float *net, const G float *bias, const G float *decay, G float *y,
                    u64 n, u64 keys, u64 values, u64 slots, u64 from, float eps) {
    u64 i = THREAD, j = i % dim, h = i / dim, each = values * dim * dim, wide_ = (keys * 2 + values) * dim;
    if (h >= values) return;
    net += (h * dim + j) * dim;
    const G float *old = net + from * each;
    float s[128];
#pragma clang loop unroll(full)
    for (int c = 0; c < dim; c++) s[c] = old[c];
    for (u64 t = 0; t < n; t++, x += wide_, gates += values * 2) {
        const G float *q = x + h % keys * dim, *k = q + keys * dim;
        float kk = eps, qq = eps, sk = 0.0f;
#pragma clang loop unroll(full)
        for (int c = 0; c < dim; c++) {
            kk = fma1(k[c], k[c], kk);
            qq = fma1(q[c], q[c], qq);
            sk = fma1(s[c], k[c], sk);
        }
        float by = 1.0f / __builtin_sqrtf(kk), a = gates[values + h] + bias[h];
        float forget = exp1((a > 20.0f ? a : log1(1.0f + exp1(a))) * decay[h]);
        float d = (x[(keys * 2 + h) * dim + j] - sk * by * forget) * sigmoid(gates[h]) * by, o = 0.0f;
#pragma clang loop unroll(full)
        for (int c = 0; c < dim; c++) {
            s[c] = fma1(k[c], d, s[c] * forget);
            o = fma1(s[c], q[c], o);
        }
        y[t * values * dim + i] = o / __builtin_sqrtf(qq * (float)dim);
        if (n < slots || t + 1 == n) {
            G float *to = net + (from + (n < slots ? t + 1 : 1)) % slots * each;
#pragma clang loop unroll(full)
            for (int c = 0; c < dim; c++) to[c] = s[c];
        }
    }
}
KERNEL(learn, const G float *x, const G float *gates, G float *net, const G float *bias, const G float *decay, G float *y, u64 n, u64 keys, u64 values,
       u64 dim, u64 slots, u64 from, double eps) {
    if (dim == 128) net_row(128, x, gates, net, bias, decay, y, n, keys, values, slots, from, (float)eps);
    else if (dim == 64) net_row(64, x, gates, net, bias, decay, y, n, keys, values, slots, from, (float)eps);
    else net_row(32, x, gates, net, bias, decay, y, n, keys, values, slots, from, (float)eps);
}

// The norm of each head's result, times the sigmoid of `gates`, whose tokens are `stride` apart.
KERNEL(close, const G float *x, const G float *w, const G float *gates, G float *y, u64 n, u64 heads, u64 dim, u64 stride, double eps) {
    u64 i = THREAD, h = i / dim, j = i % dim, t = h / heads;
    if (t >= n) return;
    x += h * dim;
    float s = 0.0f;
    for (u64 c = 0; c < dim; c++) s = fma1(x[c], x[c], s);
    y[i] = x[j] * (1.0f / __builtin_sqrtf(s / (float)dim + (float)eps)) * w[j] * sigmoid(gates[t * stride + h % heads * dim + j]);
}

// Makes heads ready: divides each by its root mean square, multiplies it by w, and turns its first `rot` numbers. Each thread has
// two numbers. The heads of x are `step` apart.
#define READY(x, w, cs, dim, rot, eps)                                                                                      \
    u64 half = rot / 2, turns = j < half, p = turns ? j : rot + (j - half) * 2, q = turns ? j + half : p + 1;               \
    float s = 0.0f;                                                                                                        \
    for (u64 c = 0; c < dim; c++) s = fma1((x)[c], (x)[c], s);                                                             \
    float by = 1.0f / __builtin_sqrtf(s / (float)dim + (float)eps);                                                        \
    float a = (x)[p] * by * w[p], b = (x)[q] * by * w[q];                                                                  \
    float na = turns ? a * (cs)[j] - b * (cs)[half + j] : a, nb = turns ? a * (cs)[half + j] + b * (cs)[j] : b;

KERNEL(ready, const G float *x, const G float *w, const G float *cs, G float *y, u64 n, u64 heads, u64 dim, u64 rot, u64 step, double eps) {
    u64 i = THREAD, j = i % (dim / 2), h = i / (dim / 2);
    if (h >= n * heads) return;
    x += h * step;
    y += h * dim;
    cs += h / heads * rot;
    READY(x, w, cs, dim, rot, eps)
    y[p] = na;
    y[q] = nb;
}

// The same for keys, which go to the context with their values.
KERNEL(keep_ready, const G float *x, const G float *v, const G float *w, const G float *cs, G u16 *ks, G u16 *vs, u64 first, u64 n, u64 heads, u64 dim, u64 rot,
       u64 room, double eps) {
    u64 i = THREAD, j = i % (dim / 2), h = i / (dim / 2);
    if (h >= n * heads) return;
    u64 t = h / heads, to = ((h % heads) * room + first + t) * dim;
    x += h * dim;
    v += h * dim;
    cs += t * rot;
    READY(x, w, cs, dim, rot, eps)
    ks[to + p] = narrow(na);
    ks[to + q] = narrow(nb);
    vs[to + p] = narrow(v[p]);
    vs[to + q] = narrow(v[q]);
}

// Keeps the index keys of the last tokens in a ring, and makes one key for each block of `each` tokens that is now full: their mean,
// with a norm, turned by the position of the first. `cs` starts `each - 1` tokens before the first of these. One block for each token.
KERNEL(pool, const G float *raw, G float *ring, const G float *w, const G float *cs, G float *keys, u64 first, u64 n, u64 dim, u64 rot, u64 each, u64 size, double eps) {
    u64 t = BLOCK_X, pos = first + t;
    if (t >= n) return;
    THREADS {
        for (u64 j = LANE; j < dim; j += BLOCK) ring[pos % size * dim + j] = raw[t * dim + j];
    }
    if ((pos + 1) % each) return;
    cs += t * rot;
    THREADS {
        float s = 0.0f;
        for (u64 j = LANE; j < dim; j += BLOCK) {
            float m = 0.0f;
            for (u64 k = 0; k < each; k++) m += k <= t ? raw[(t - k) * dim + j] : ring[(pos - k) % size * dim + j];
            s = fma1(m, m, s);
        }
        tmp[LANE] = s;
    }
    ADD_UP
    THREADS {
        u64 half = rot / 2;
        float by = 1.0f / __builtin_sqrtf(added() / (float)dim + (float)(eps * (double)(each * each)));
        G float *to = keys + pos / each * dim;
        for (u64 j = LANE; j < dim; j += BLOCK) {
            u64 other = j < half ? j + half : j - half;
            float a = 0.0f, b = 0.0f;
            for (u64 k = 0; k < each; k++) {
                a += k <= t ? raw[(t - k) * dim + j] : ring[(pos - k) % size * dim + j];
                if (j < rot) b += k <= t ? raw[(t - k) * dim + other] : ring[(pos - k) % size * dim + other];
            }
            a *= by * w[j];
            if (j < rot) {
                b *= by * w[other];
                a = j < half ? a * cs[j] - b * cs[half + j] : b * cs[j] + a * cs[j - half];
            }
            to[j] = a;
        }
    }
}

// How well each full block before a token fits its index queries.
KERNEL(score, const G float *q, const G float *keys, G float *out, u64 first, u64 n, u64 heads, u64 dim, u64 each, u64 blocks) {
    u64 i = THREAD, t = i / blocks, b = i % blocks;
    if (t >= n) return;
    if ((b + 1) * each > first + t + 1) {
        out[i] = -1.0f;
        return;
    }
    q += t * heads * dim;
    keys += b * dim;
    float all = 0.0f;
    for (u64 h = 0; h < heads; h++, q += dim) {
        float s = 0.0f;
        for (u64 j = 0; j < dim; j++) s = fma1(q[j], keys[j], s);
        all += s > 0.0f ? s : 0.0f;
    }
    out[i] = all;
}

// The tokens that each token looks at: those of the best blocks, `budget` at most, and those after the last full block. While there
// are no more blocks than that, all tokens. `cells` has `room` numbers for each token. One block for each token.
SHARED(u32, counts, BLOCK);
SHARED(u32, limits, 4);
KERNEL(choose, const G float *scores, G u32 *cells, u64 first, u64 n, u64 each, u64 budget, u64 blocks, u64 room) {
    u64 t = BLOCK_X, pos = first + t, full = (pos + 1) / each, want = budget / each;
    if (t >= n) return;
    cells += t * room;
    if (full <= want) {
        THREADS {
            for (u64 c = LANE; c < room; c += BLOCK) cells[c] = c <= pos ? (u32)c : 0xFFFFFFFFu;
        }
        return;
    }
    scores += t * blocks;
    // The score of the last block to take, bit by bit: the largest number that at least `want` scores reach.
    THREADS { if (LANE == 0) limits[0] = 0; }
    for (int bit = 30; bit >= 0; bit--) {
        THREADS {
            u32 least = limits[0] | 1u << bit, k = 0;
            for (u64 b = LANE; b < full; b += BLOCK) k += unbits(scores[b]) >= least;
            counts[LANE] = k;
        }
        THREADS {
            if (LANE >= 16) continue;
            u32 k = 0;
            for (int i = 0; i < 16; i++) k += counts[LANE + i * 16];
            who[LANE] = k;
        }
        THREADS {
            if (LANE) continue;
            u32 k = 0;
            for (int i = 0; i < 16; i++) k += who[i];
            if (k >= want) limits[0] |= 1u << bit;
        }
    }
    // Every thread has a stretch of blocks, and has to know how many of those before it are better and as good as the last one.
    u64 stretch = (full + BLOCK - 1) / BLOCK;
    THREADS {
        u32 better = 0, equal = 0, least = limits[0];
        for (u64 b = LANE * stretch; b < (LANE + 1) * stretch && b < full; b++) {
            u32 s = unbits(scores[b]);
            better += s > least;
            equal += s == least;
        }
        counts[LANE] = better;
        who[LANE] = equal;
    }
    THREADS {
        u32 better = 0, equal = 0, all = 0, least = limits[0];
        for (u64 i = 0; i < BLOCK; i++) all += counts[i];
        for (u64 i = 0; i < LANE; i++) { better += counts[i]; equal += who[i]; }
        u32 spare = (u32)want - all;
        for (u64 b = LANE * stretch; b < (LANE + 1) * stretch && b < full; b++) {
            u32 s = unbits(scores[b]);
            int take = s > least || (s == least && equal < spare);
            u64 at = better + (equal < spare ? equal : spare);
            if (take) for (u64 k = 0; k < each; k++) cells[at * each + k] = (u32)(b * each + k);
            better += s > least;
            equal += s == least;
        }
        for (u64 c = want * each + LANE; c < room; c += BLOCK) {
            u64 p = full * each + c - want * each;
            cells[c] = p <= pos ? (u32)p : 0xFFFFFFFFu;
        }
    }
}

// The gate times the other branch of the expert that all tokens use, which is multiplied by the sigmoid of x times w. One block for
// 256 numbers of a token.
KERNEL(shared_gate, const G float *both, const G float *x, const G float *w, G float *mid, u64 n, u64 ff, u64 embd) {
    u64 parts = (ff + BLOCK - 1) / BLOCK, t = BLOCK_X / parts, part = BLOCK_X % parts;
    if (t >= n) return;
    x += t * embd;
    both += t * ff * 2;
    THREADS {
        float s = 0.0f;
        for (u64 c = LANE; c < embd; c += BLOCK) s = fma1(x[c], w[c], s);
        tmp[LANE] = s;
    }
    ADD_UP
    THREADS {
        u64 j = part * BLOCK + LANE;
        if (j >= ff) continue;
        mid[t * ff + j] = silu(both[j]) * both[ff + j] * sigmoid(added());
    }
}

// What the table of word pairs says to each stream: how much of it depends on how well its key fits the stream. That is added to the
// stream, and the same with a norm goes to `even` for the convolution. One block for each stream.
KERNEL(say, const G float *key, const G float *value, G float *h, const G float *norm_key, const G float *norm_query, const G float *norm_conv, G float *even,
       u64 n, u64 embd, u64 streams, double eps) {
    u64 row = BLOCK_X, at = row % streams * embd;
    if (row >= n * streams) return;
    key += row * embd;
    h += row * embd;
    even += row * embd;
    value += row / streams * embd;
    THREADS {
        float s = 0.0f;
        for (u64 c = LANE; c < embd; c += BLOCK) s = fma1(key[c], key[c], s);
        tmp[LANE] = s;
    }
    ADD_UP
    THREADS { if (LANE == 0) few[16] = 1.0f / __builtin_sqrtf(added() / (float)embd + (float)eps); }
    THREADS {
        float s = 0.0f;
        for (u64 c = LANE; c < embd; c += BLOCK) s = fma1(h[c], h[c], s);
        tmp[LANE] = s;
    }
    ADD_UP
    THREADS { if (LANE == 0) few[17] = 1.0f / __builtin_sqrtf(added() / (float)embd + (float)eps); }
    THREADS {
        float s = 0.0f;
        for (u64 c = LANE; c < embd; c += BLOCK) s = fma1(key[c] * norm_key[at + c], h[c] * norm_query[at + c], s);
        tmp[LANE] = s;
    }
    ADD_UP
    THREADS {
        if (LANE) continue;
        float s = added() * few[16] * few[17] / __builtin_sqrtf((float)embd), m = s < 0.0f ? -s : s;
        float r = __builtin_sqrtf(m > 0.000001f ? m : 0.000001f);
        few[18] = sigmoid(s > 0.0f ? r : s < 0.0f ? -r : 0.0f);
    }
    THREADS {
        float s = 0.0f;
        for (u64 c = LANE; c < embd; c += BLOCK) s = fma1(value[c] * few[18], value[c] * few[18], s);
        tmp[LANE] = s;
    }
    ADD_UP
    THREADS {
        float by = 1.0f / __builtin_sqrtf(added() / (float)embd + (float)eps);
        for (u64 c = LANE; c < embd; c += BLOCK) {
            float v = value[c] * few[18];
            even[c] = v * by * norm_conv[at + c];
            h[c] += v;
        }
    }
}

KERNEL(copy, G float *y, const G float *x, u64 count) {
    u64 i = THREAD;
    if (i < count) y[i] = x[i];
}

// What the layer that guesses ahead starts with: for each stream of each token, the token's own vector and then the stream.
KERNEL(join, const G float *own, const G float *streams_, G float *y, u64 n, u64 embd, u64 streams) {
    u64 i = THREAD, row = i / (embd * 2), j = i % (embd * 2);
    if (row >= n * streams) return;
    y[i] = j < embd ? own[row / streams * embd + j] : streams_[row * embd + j - embd];
}

// The place of the largest of `count` numbers for each of `n` tokens, the first one if there are several. Goes in two steps: blocks
// look at 2048 numbers each and leave their best, and then one block for each token looks at those.
KERNEL(best, const G float *x, G float *part, G u32 *ids, u64 n, u64 count, u64 stride, u64 second) {
    u64 groups = (count + 2047) / 2048, t = second ? BLOCK_X : BLOCK_X / groups, g = second ? 0 : BLOCK_X % groups;
    if (t >= n) return;
    const G float *from = x + t * stride + g * 2048;
    if (second) from = part + t * groups * 2;
    u64 size = second ? groups : count - g * 2048 < 2048 ? count - g * 2048 : 2048;
    THREADS {
        float v = -1.0e38f;
        u32 at = 0xFFFFFFFFu;
        for (u64 i = LANE; i < size; i += BLOCK) {
            float a = second ? from[i * 2] : from[i];
            if (a > v) { v = a; at = (u32)i; }
        }
        tmp[LANE] = v;
        who[LANE] = at;
    }
    THREADS {
        if (LANE >= 16) continue;
        float v = tmp[LANE];
        u32 at = who[LANE];
        for (int k = 1; k < 16; k++) {
            float a = tmp[LANE + k * 16];
            u32 b = who[LANE + k * 16];
            if (a > v || (a == v && b < at)) { v = a; at = b; }
        }
        few[LANE] = v;
        counts[LANE] = at;
    }
    THREADS {
        if (LANE) continue;
        float v = few[0];
        u32 at = counts[0];
        for (int k = 1; k < 16; k++) if (few[k] > v || (few[k] == v && counts[k] < at)) { v = few[k]; at = counts[k]; }
        if (second) ids[t] = unbits(part[(t * groups + at) * 2 + 1]);
        else {
            part[(t * groups + g) * 2] = v;
            part[(t * groups + g) * 2 + 1] = bits((u32)(g * 2048) + at);
        }
    }
}
