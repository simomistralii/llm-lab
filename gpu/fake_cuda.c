// A stand-in for NVIDIA's driver that runs the same kernels on the processor, to test everything around them without a GPU.
//
// It has the few functions that src/cuda.blood uses. A thread that touches memory beyond the end of what was reserved ends the
// program, because an unmapped page follows each piece. New memory is full of numbers that aren't any, so what reads it before
// something was written there spoils the result.
//
//   cc -O2 -mavx2 -mfma -mf16c -fopenmp -shared -fPIC -o libcuda.so.1 gpu/fake_cuda.c -lm
//   LD_LIBRARY_PATH=. ./llm-lab run model.llm -p "..." --gpu
//
// FAKE_CUDA_MB sets how much memory the pretended card has. FAKE_CUDA_BACKWARD=1 runs the threads in the opposite order: the
// numbers must stay the same, because a real card has no order. On Windows, make nvcuda.dll with Clang; there, only copies are checked.

#include <immintrin.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifndef _WIN32
#include <sys/mman.h>
#endif

#define G
#define BLOCK 256
static __thread unsigned long long lane_, block_x, block_y;
static int backward;
#define LANE lane_
#define THREAD (block_x * BLOCK + lane_)
#define JOB block_y
#define BLOCK_X block_x
#define PART (block_y * BLOCK + lane_)
#define VECTOR block_x
#define SHARED(type, name, n) static __thread type name[n]
#define THREADS for (int k_ = 0; k_ < BLOCK && (lane_ = backward ? BLOCK - 1 - k_ : k_, 1); k_++)
#define INLINE static inline __attribute__((always_inline))
#define KERNEL(name, ...) static void name(__VA_ARGS__)
INLINE float wide(unsigned short x) { return _cvtsh_ss(x); }
INLINE unsigned short narrow(float x) { return _cvtss_sh(x, 0); }
#include "kernels.c"

#ifdef _WIN32
#define EXPORT __declspec(dllexport)
#else
#define EXPORT __attribute__((visibility("default")))
#endif
typedef int R;
static size_t used, total = 4096ull << 20;
static struct { u64 at, size; void *base; size_t whole; } pieces[4096];
static int count;

EXPORT R cuInit(unsigned f) {
    const char *mb = getenv("FAKE_CUDA_MB");
    backward = getenv("FAKE_CUDA_BACKWARD") != 0;
    if (mb) total = strtoull(mb, 0, 10) << 20;
    return 0;
}
EXPORT R cuDeviceGet(int *d, int i) { return *d = 0, i ? 101 : 0; }
EXPORT R cuDeviceGetName(char *s, int n, int d) { return snprintf(s, n, "a pretended GPU (the processor)"), 0; }
EXPORT R cuDevicePrimaryCtxRetain(void **c, int d) { return *c = (void *)1, 0; }
EXPORT R cuCtxSetCurrent(void *c) { return 0; }
EXPORT R cuCtxSynchronize(void) { return 0; }
EXPORT R cuMemGetInfo_v2(size_t *free_, size_t *all) { return *free_ = total - used, *all = total, 0; }
EXPORT R cuMemAllocHost_v2(void **p, size_t n) { return *p = memset(malloc(n), 0xff, n), 0; }

EXPORT R cuMemAlloc_v2(u64 *at, size_t n) {
    if (used + n > total || count == 4096) return 2;
#ifdef _WIN32
    *at = (u64)_aligned_malloc(n, 64);
#else
    size_t page = 4096, whole = (n + page - 1) / page * page;
    char *b = mmap(0, whole + page, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (b == MAP_FAILED) return 2;
    mprotect(b + whole, page, PROT_NONE);
    *at = (u64)b + (whole - n) / 16 * 16;  // The end of the piece is next to the page that can't be touched.
#endif
    memset((void *)*at, 0xff, n);  // A real card's memory holds anything. Read as a number, this is none.
    pieces[count].at = *at, pieces[count].size = n, count++;
    used += n;
    return 0;
}

static int inside(u64 at, size_t n) {
    for (int i = 0; i < count; i++) if (at >= pieces[i].at && at + n <= pieces[i].at + pieces[i].size) return 1;
    fprintf(stderr, "fake_cuda: %zu bytes at %llx aren't reserved\n", n, at);
    return 0;
}
EXPORT R cuMemcpyHtoD_v2(u64 to, const void *from, size_t n) { return inside(to, n) ? memcpy((void *)to, from, n), 0 : 1; }
EXPORT R cuMemcpyDtoH_v2(void *to, u64 from, size_t n) { return inside(from, n) ? memcpy(to, (void *)from, n), 0 : 1; }
EXPORT R cuModuleLoadData(void **m, const char *text) { return *m = (void *)1, strncmp(text, ".version", 8) ? 218 : 0; }

#define P(i) ((void *)*(u64 *)a[i])
#define N(i) (*(u64 *)a[i])
#define F(i) (*(double *)a[i])
#define MUL(name) static void run_##name(void **a) { name(P(0), P(1), P(2), P(3), N(4), N(5), N(6), N(7), N(8), P(9), N(10), N(11), N(12)); }
MUL(mul_full) MUL(mul_nib) MUL(mul_knib) MUL(mul_mx) MUL(mul_byte) MUL(mul_half) MUL(mul_five) MUL(mul_three) MUL(mul_two)
MUL(mul_short) MUL(mul_brain) MUL(mul_curve) MUL(mul_bent) MUL(mul_dots) MUL(mul_grid) MUL(mul_odds)
static void run_add(void **a) { add(P(0), P(1), N(2), N(3)); }
static void run_norm(void **a) { norm(P(0), P(1), P(2), N(3), N(4), N(5), F(6)); }
static void run_short_norm(void **a) { short_norm(P(0), P(1), P(2), N(3), N(4), F(5)); }
static void run_turn(void **a) { turn(P(0), P(1), N(2), N(3), N(4), N(5)); }
static void run_keep(void **a) { keep(P(0), P(1), P(2), P(3), P(4), N(5), N(6), N(7), N(8), N(9), N(10)); }
static void run_match(void **a) { match(P(0), P(1), P(2), N(3), N(4), N(5), N(6), N(7), N(8), N(9), F(10), N(11), P(12)); }
static void run_mix(void **a) { mix(P(0), P(1), P(2), N(3), N(4), N(5), N(6), N(7), N(8), P(9)); }
static void run_blend(void **a) { blend(P(0), P(1), P(2), N(3), N(4), N(5), N(6), P(7)); }
static void run_pick(void **a) { pick(P(0), P(1), P(2), N(3), N(4), N(5), P(6), P(7), P(8), P(9), P(10), P(11), P(12), N(13), N(14), N(15)); }
static void run_gate(void **a) { gate(P(0), P(1), P(2), P(3), P(4), N(5), N(6), N(7)); }
static void run_gather(void **a) { gather(P(0), P(1), P(2), P(3), P(4), P(5), N(6), N(7), N(8), P(9), P(10), N(11), N(12)); }
static void run_take(void **a) { take(P(0), P(1), P(2), N(3), N(4), N(5)); }
static void run_conv(void **a) { conv(P(0), P(1), P(2), P(3), N(4), N(5), N(6), N(7), N(8), N(9), N(10), N(11), N(12)); }
static void run_save(void **a) { save(P(0), P(1), N(2), N(3), N(4), N(5), N(6)); }
static void run_learn(void **a) { learn(P(0), P(1), P(2), P(3), P(4), P(5), N(6), N(7), N(8), N(9), N(10), N(11), F(12)); }
static void run_close(void **a) { close(P(0), P(1), P(2), P(3), N(4), N(5), N(6), N(7), F(8)); }
static void run_ready(void **a) { ready(P(0), P(1), P(2), P(3), N(4), N(5), N(6), N(7), N(8), F(9)); }
static void run_keep_ready(void **a) { keep_ready(P(0), P(1), P(2), P(3), P(4), P(5), N(6), N(7), N(8), N(9), N(10), N(11), F(12)); }
static void run_pool(void **a) { pool(P(0), P(1), P(2), P(3), P(4), N(5), N(6), N(7), N(8), N(9), N(10), F(11)); }
static void run_score(void **a) { score(P(0), P(1), P(2), N(3), N(4), N(5), N(6), N(7), N(8)); }
static void run_choose(void **a) { choose(P(0), P(1), N(2), N(3), N(4), N(5), N(6), N(7)); }
static void run_shared_gate(void **a) { shared_gate(P(0), P(1), P(2), P(3), N(4), N(5), N(6)); }
static void run_say(void **a) { say(P(0), P(1), P(2), P(3), P(4), P(5), P(6), N(7), N(8), N(9), F(10)); }

static void run_copy(void **a) { copy(P(0), P(1), N(2)); }
static void run_join(void **a) { join(P(0), P(1), P(2), N(3), N(4), N(5)); }
static void run_best(void **a) { best(P(0), P(1), P(2), N(3), N(4), N(5), N(6)); }

// Kernels with parts go through the threads of a block themselves.
#define K(name) { #name, run_##name, 0 }
#define W(name) { #name, run_##name, 1 }
typedef struct { const char *name; void (*run)(void **); int whole; } Kernel;
static Kernel kernels[] = {
    W(mul_full), W(mul_nib), W(mul_knib), W(mul_mx), W(mul_byte), W(mul_half), W(mul_five), W(mul_three), W(mul_two), W(mul_short), W(mul_brain), W(mul_curve), W(mul_bent), W(mul_dots), W(mul_grid), W(mul_odds),
    K(add), W(norm), K(short_norm), K(turn), K(keep), K(match), K(mix), K(blend), W(pick), K(gate), K(gather),
    K(take), K(conv), K(save), K(learn), K(close), K(ready), K(keep_ready), W(pool), K(score), W(choose), W(shared_gate), W(say),
    K(copy), K(join), W(best),
};

EXPORT R cuModuleGetFunction(void **f, void *m, const char *name) {
    for (size_t i = 0; i < sizeof kernels / sizeof *kernels; i++)
        if (!strcmp(kernels[i].name, name)) return *f = &kernels[i], 0;
    return 500;
}

EXPORT R cuLaunchKernel(void *f, unsigned gx, unsigned gy, unsigned gz, unsigned bx, unsigned by, unsigned bz, unsigned shared, void *stream, void **a, void **extra) {
    if (bx != BLOCK || by != 1 || bz != 1 || gz != 1 || !gx || !gy) return 1;
    Kernel *k = f;
#pragma omp parallel for schedule(static)
    for (long long i = 0; i < (long long)gx * gy; i++) {
        long long at = backward ? (long long)gx * gy - 1 - i : i;
        block_x = at % gx;
        block_y = at / gx;
        if (k->whole) k->run(a);
        else THREADS k->run(a);
    }
    return 0;
}
