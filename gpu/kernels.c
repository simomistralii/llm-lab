// The programs that run on an NVIDIA GPU.
//
// Clang turns this file into PTX, which NVIDIA's driver compiles for the card it finds. The same file is also compiled for the
// processor by fake_cuda.c, so everything but the driver can be tested on a computer without such a card. That is why every
// thread works alone here: no barriers, no shared memory, no atomics.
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

// ---- Products of a packed matrix and vectors. See src/kern.blood for the formats.
//
// One thread makes one row of one result. `job` says which vector: with `jobs`, four numbers for each job (the addresses of the
// matrix, the vector and the result, and how many rows), else vector `job` of `x` and result `job` of `y`, `stride` numbers apart.
// A job without a matrix is skipped. With `more`, the result is added to what is there.

#define PRODUCT(name)                                                                                                       \
    KERNEL(name, const G u64 *jobs, const G u8 *w, const G float *x, G float *y, u64 rows, u64 cols, u64 stride, u64 more) { \
        u64 row = THREAD, job = JOB;                                                                                       \
        if (jobs) {                                                                                                        \
            w = (const G u8 *)jobs[job * 4];                                                                               \
            x = (const G float *)jobs[job * 4 + 1];                                                                        \
            y = (G float *)jobs[job * 4 + 2];                                                                              \
            rows = jobs[job * 4 + 3];                                                                                      \
            if (!w) return;                                                                                                \
        } else {                                                                                                           \
            x += job * cols;                                                                                               \
            y += job * stride;                                                                                             \
        }                                                                                                                  \
        if (row >= rows) return;                                                                                           \
        u64 r = row % 8, g = row / 8;                                                                                      \
        float tot = 0.0f;
#define END                                                                                                                \
        y[row] = more ? y[row] + tot : tot;                                                                                \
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

// The squares of each row of x in 32 sums, one for each thread.
KERNEL(squares, const G float *x, G float *part, u64 rows, u64 cols) {
    u64 i = THREAD, row = i / 32;
    if (row >= rows) return;
    float s = 0.0f;
    x += row * cols;
    for (u64 c = i % 32; c < cols; c += 32) s = fma1(x[c], x[c], s);
    part[i] = s;
}

// Each row of x divided by its root mean square and multiplied by w.
KERNEL(norm, const G float *x, const G float *part, const G float *w, G float *y, u64 rows, u64 cols, double eps) {
    u64 i = THREAD, row = i / cols;
    if (row >= rows) return;
    float s = sum32(part + row * 32);
    y[i] = x[i] * (1.0f / __builtin_sqrtf(s / (float)cols + (float)eps)) * w[i % cols];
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
KERNEL(match, const G float *q, const G u16 *ks, G float *out, u64 first, u64 n, u64 heads, u64 share, u64 dim, u64 all, u64 window, double scale, u64 room) {
    u64 i = THREAD, c = i % all, h = i / all;
    if (h >= n * heads) return;
    u64 pos = first + h / heads;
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
KERNEL(mix, const G float *match, const G u16 *vs, G float *part, u64 n, u64 heads, u64 share, u64 dim, u64 all, u64 room) {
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
    vs += ((h % heads) / share * room + span * SPAN) * dim;
    float s = 0.0f;
    for (int c = 0; c < SPAN; c++) {
        // Behind the newest token nothing was ever stored, and 0 times whatever is there may not be 0.
        if (match[c] == NEVER) continue;
        float e = exp1(match[c] - best);
        s = j == 1 ? s + e : fma1(e, wide(vs[c * dim + j - 2]), s);
    }
    part[i] = s;
}

// Puts the spans together. A head may also have a sink, which counts as a match without a value.
KERNEL(blend, const G float *part, const G float *sinks, G float *out, u64 n, u64 heads, u64 dim, u64 spans) {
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
    out[i] = s / all;
}

// ---- Experts.

// The best `used` experts of each token, best first, and their weights. One thread for each token.
KERNEL(pick, const G float *route, G u32 *ids, G float *by, u64 n, u64 experts, u64 used) {
    u64 t = THREAD;
    if (t >= n) return;
    route += t * experts;
    ids += t * used;
    by += t * used;
    u64 have = 0;
    for (u64 i = 0; i < experts; i++) {
        float r = route[i];
        if (have == used && !(r > by[used - 1])) continue;
        u64 at = have < used ? have++ : used - 1;
        while (at > 0 && r > by[at - 1]) {
            by[at] = by[at - 1];
            ids[at] = ids[at - 1];
            at--;
        }
        by[at] = r;
        ids[at] = (u32)i;
    }
    float top = by[0], sum = 0.0f;
    for (u64 i = 0; i < used; i++) sum += (by[i] = exp1(by[i] - top));
    for (u64 i = 0; i < used; i++) by[i] = by[i] / sum;
}

// Writes the jobs of both products of each token and expert. `table` has the address of each expert, or 0 if it isn't on the card.
KERNEL(plan, const G u32 *ids, const G u64 *table, const G float *x, const G float *both, const G float *mid, const G float *parts, G u64 *in, G u64 *down,
       u64 n, u64 used, u64 embd, u64 ff, u64 half) {
    u64 i = THREAD;
    if (i >= n * used) return;
    u64 w = table[ids[i]];
    in[i * 4] = w;
    in[i * 4 + 1] = (u64)(x + i / used * embd);
    in[i * 4 + 2] = (u64)(both + i * ff * 2);
    in[i * 4 + 3] = ff * 2;
    down[i * 4] = w ? w + half : 0;
    down[i * 4 + 1] = (u64)(mid + i * ff);
    down[i * 4 + 2] = (u64)(parts + i * embd);
    down[i * 4 + 3] = embd;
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

// Adds what the experts of each token said to it, except those that had no matrix in `jobs`.
KERNEL(gather, const G float *parts, const G float *by, const G u32 *ids, const G u64 *jobs, const G float *bias, G float *h, u64 n, u64 used, u64 embd) {
    u64 i = THREAD, t = i / embd, j = i % embd;
    if (t >= n) return;
    float s = 0.0f;
    for (u64 k = 0; k < used; k++) {
        if (!jobs[(t * used + k) * 4]) continue;
        float v = parts[(t * used + k) * embd + j];
        if (bias) v += bias[ids[t * used + k] * embd + j];
        s = fma1(by[t * used + k], v, s);
    }
    h[i] += s;
}
