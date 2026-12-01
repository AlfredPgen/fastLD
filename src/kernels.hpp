// Exact integer kernels on panels of 16 SNPs, where one 64-byte line holds
// the int16 values of the 16 SNPs for a pair of samples.
#pragma once
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <string>
#include <immintrin.h>

#include "cpu.hpp"

namespace ldk {

constexpr int PANEL = 16;

// Adds 16 int32 lanes into 16 int64 sums.
__attribute__((target("avx512f,avx512bw,avx512vnni"), always_inline)) inline
void vnni_acc(__m512i c, int64_t* d) {
    __m512i lo = _mm512_cvtepi32_epi64(_mm512_castsi512_si256(c));
    __m512i hi = _mm512_cvtepi32_epi64(_mm512_extracti64x4_epi64(c, 1));
    _mm512_storeu_si512((void*)d, _mm512_add_epi64(_mm512_loadu_si512((const void*)d), lo));
    _mm512_storeu_si512((void*)(d + 8), _mm512_add_epi64(_mm512_loadu_si512((const void*)(d + 8)), hi));
}

// AVX-512 VNNI dense kernel: IP panels by 8 SNPs, where each 32-bit lane of an accumulator is one pair of SNPs.
template <int IP>
__attribute__((target("avx512f,avx512bw,avx512vnni"), always_inline)) inline
void vnni_body(const int16_t* A, size_t pstride, const int16_t* B, size_t nq, int64_t* L, size_t ldL) {
    __m512i c00, c01, c02, c03, c04, c05, c06, c07;
    __m512i c10, c11, c12, c13, c14, c15, c16, c17;
    __m512i c20, c21, c22, c23, c24, c25, c26, c27;
    c00 = c01 = c02 = c03 = c04 = c05 = c06 = c07 = _mm512_setzero_si512();
    c10 = c11 = c12 = c13 = c14 = c15 = c16 = c17 = _mm512_setzero_si512();
    c20 = c21 = c22 = c23 = c24 = c25 = c26 = c27 = _mm512_setzero_si512();
    const int16_t* A0 = A;
    const int16_t* A1 = A + pstride;
    const int16_t* A2 = A + 2 * pstride;
    for (size_t q = 0; q < nq; q++) {
        const size_t o = q * 32;
        const int32_t* b = reinterpret_cast<const int32_t*>(B + o);
        __m512i a0 = _mm512_load_si512((const void*)(A0 + o)), a1, a2;
        if (IP > 1) a1 = _mm512_load_si512((const void*)(A1 + o));
        if (IP > 2) a2 = _mm512_load_si512((const void*)(A2 + o));
// Inline assembly updates the accumulators in place, because GCC otherwise copies them around every vpdpwssd.
#define LDK_DP(acc, a, mem) asm("vpdpwssd %2%{1to16%}, %1, %0" : "+v"(acc) : "v"(a), "m"(mem))
#define LDK_STEP(jj)                                                              \
        {                                                                         \
            LDK_DP(c0##jj, a0, b[jj]);                                            \
            if (IP > 1) LDK_DP(c1##jj, a1, b[jj]);                                \
            if (IP > 2) LDK_DP(c2##jj, a2, b[jj]);                                \
        }
        LDK_STEP(0) LDK_STEP(1) LDK_STEP(2) LDK_STEP(3) LDK_STEP(4) LDK_STEP(5) LDK_STEP(6) LDK_STEP(7)
#undef LDK_STEP
#undef LDK_DP
    }
#define acc(c, jj, ip) vnni_acc(c, L + (jj) * ldL + (ip) * 16)
    acc(c00, 0, 0); acc(c01, 1, 0); acc(c02, 2, 0); acc(c03, 3, 0); acc(c04, 4, 0); acc(c05, 5, 0); acc(c06, 6, 0); acc(c07, 7, 0);
    if (IP > 1) { acc(c10, 0, 1); acc(c11, 1, 1); acc(c12, 2, 1); acc(c13, 3, 1); acc(c14, 4, 1); acc(c15, 5, 1); acc(c16, 6, 1); acc(c17, 7, 1); }
    if (IP > 2) { acc(c20, 0, 2); acc(c21, 1, 2); acc(c22, 2, 2); acc(c23, 3, 2); acc(c24, 4, 2); acc(c25, 5, 2); acc(c26, 6, 2); acc(c27, 7, 2); }
#undef acc
}

__attribute__((target("avx512f,avx512bw,avx512vnni")))
static void dense_vnni(int IP, const int16_t* A, size_t pstride, const int16_t* B, size_t nq, int64_t* L, size_t ldL) {
    if (IP == 3) vnni_body<3>(A, pstride, B, nq, L, ldL);
    else if (IP == 2) vnni_body<2>(A, pstride, B, nq, L, ldL);
    else vnni_body<1>(A, pstride, B, nq, L, ldL);
}

__attribute__((target("avx512f,avx512bw"), always_inline)) inline
void bw_acc(__m512i c, int64_t* d) {
    __m512i lo = _mm512_cvtepi32_epi64(_mm512_castsi512_si256(c));
    __m512i hi = _mm512_cvtepi32_epi64(_mm512_extracti64x4_epi64(c, 1));
    _mm512_storeu_si512((void*)d, _mm512_add_epi64(_mm512_loadu_si512((const void*)d), lo));
    _mm512_storeu_si512((void*)(d + 8), _mm512_add_epi64(_mm512_loadu_si512((const void*)(d + 8)), hi));
}

// AVX-512BW dense kernel for CPUs without VNNI: vpmaddwd and vpaddd in place of vpdpwssd.
template <int IP>
__attribute__((target("avx512f,avx512bw"), always_inline)) inline
void bw_body(const int16_t* A, size_t pstride, const int16_t* B, size_t nq, int64_t* L, size_t ldL) {
    __m512i c00, c01, c02, c03, c04, c05, c06, c07;
    __m512i c10, c11, c12, c13, c14, c15, c16, c17;
    __m512i c20, c21, c22, c23, c24, c25, c26, c27;
    c00 = c01 = c02 = c03 = c04 = c05 = c06 = c07 = _mm512_setzero_si512();
    c10 = c11 = c12 = c13 = c14 = c15 = c16 = c17 = _mm512_setzero_si512();
    c20 = c21 = c22 = c23 = c24 = c25 = c26 = c27 = _mm512_setzero_si512();
    const int16_t* A0 = A;
    const int16_t* A1 = A + pstride;
    const int16_t* A2 = A + 2 * pstride;
    for (size_t q = 0; q < nq; q++) {
        const size_t o = q * 32;
        const int32_t* b = reinterpret_cast<const int32_t*>(B + o);
        __m512i a0 = _mm512_load_si512((const void*)(A0 + o)), a1, a2;
        if (IP > 1) a1 = _mm512_load_si512((const void*)(A1 + o));
        if (IP > 2) a2 = _mm512_load_si512((const void*)(A2 + o));
#define LDK_MA(acc, a, bb) { const __m512i t = _mm512_madd_epi16(a, bb); asm("vpaddd %1, %0, %0" : "+v"(acc) : "v"(t)); }
#define LDK_STEP(jj)                                                              \
        {                                                                         \
            const __m512i bb = _mm512_set1_epi32(b[jj]);                          \
            LDK_MA(c0##jj, a0, bb);                                               \
            if (IP > 1) LDK_MA(c1##jj, a1, bb);                                   \
            if (IP > 2) LDK_MA(c2##jj, a2, bb);                                   \
        }
        LDK_STEP(0) LDK_STEP(1) LDK_STEP(2) LDK_STEP(3) LDK_STEP(4) LDK_STEP(5) LDK_STEP(6) LDK_STEP(7)
#undef LDK_STEP
#undef LDK_MA
    }
#define acc(c, jj, ip) bw_acc(c, L + (jj) * ldL + (ip) * 16)
    acc(c00, 0, 0); acc(c01, 1, 0); acc(c02, 2, 0); acc(c03, 3, 0); acc(c04, 4, 0); acc(c05, 5, 0); acc(c06, 6, 0); acc(c07, 7, 0);
    if (IP > 1) { acc(c10, 0, 1); acc(c11, 1, 1); acc(c12, 2, 1); acc(c13, 3, 1); acc(c14, 4, 1); acc(c15, 5, 1); acc(c16, 6, 1); acc(c17, 7, 1); }
    if (IP > 2) { acc(c20, 0, 2); acc(c21, 1, 2); acc(c22, 2, 2); acc(c23, 3, 2); acc(c24, 4, 2); acc(c25, 5, 2); acc(c26, 6, 2); acc(c27, 7, 2); }
#undef acc
}

__attribute__((target("avx512f,avx512bw")))
static void dense_bw(int IP, const int16_t* A, size_t pstride, const int16_t* B, size_t nq, int64_t* L, size_t ldL) {
    if (IP == 3) bw_body<3>(A, pstride, B, nq, L, ldL);
    else if (IP == 2) bw_body<2>(A, pstride, B, nq, L, ldL);
    else bw_body<1>(A, pstride, B, nq, L, ldL);
}

// Adds 8 int32 lanes into 8 int64 sums.
__attribute__((target("avx2"), always_inline)) inline
void avx2_acc(__m256i c, int64_t* d) {
    __m256i lo = _mm256_cvtepi32_epi64(_mm256_castsi256_si128(c));
    __m256i hi = _mm256_cvtepi32_epi64(_mm256_extracti128_si256(c, 1));
    _mm256_storeu_si256((__m256i*)d, _mm256_add_epi64(_mm256_loadu_si256((const __m256i*)d), lo));
    _mm256_storeu_si256((__m256i*)(d + 4), _mm256_add_epi64(_mm256_loadu_si256((const __m256i*)(d + 4)), hi));
}

// AVX2 dense kernel: one panel by 4 SNPs, four sample pairs per loop pass.
__attribute__((target("avx2"), always_inline)) inline
void avx2_body(const int16_t* A, const int16_t* B, size_t nq, int64_t* L, size_t ldL) {
    __m256i c00, c01, c02, c03, c10, c11, c12, c13;
    c00 = c01 = c02 = c03 = c10 = c11 = c12 = c13 = _mm256_setzero_si256();
#define LDK_ADD2(acc, t) asm("vpaddd %1, %0, %0" : "+x"(acc) : "x"(t))
#define LDK_STEP2(jj)                                                             \
        {                                                                         \
            __m256i bb = _mm256_set1_epi32(b[jj]);                                \
            __m256i t0 = _mm256_madd_epi16(a0, bb), t1 = _mm256_madd_epi16(a1, bb); \
            LDK_ADD2(c0##jj, t0); LDK_ADD2(c1##jj, t1);                           \
        }
#define LDK_PAIR(qq)                                                              \
        {                                                                         \
            const size_t o = (qq) * 32;                                           \
            const int32_t* b = reinterpret_cast<const int32_t*>(B + o);           \
            __m256i a0 = _mm256_load_si256((const __m256i*)(A + o));              \
            __m256i a1 = _mm256_load_si256((const __m256i*)(A + o + 16));         \
            LDK_STEP2(0) LDK_STEP2(1) LDK_STEP2(2) LDK_STEP2(3)                   \
        }
    size_t q = 0;
    for (; q + 4 <= nq; q += 4) { LDK_PAIR(q) LDK_PAIR(q + 1) LDK_PAIR(q + 2) LDK_PAIR(q + 3) }
    for (; q < nq; q++) LDK_PAIR(q)
#undef LDK_PAIR
#undef LDK_STEP2
#undef LDK_ADD2
#define acc(c, jj, half) avx2_acc(c, L + (jj) * ldL + (half) * 8)
    acc(c00, 0, 0); acc(c01, 1, 0); acc(c02, 2, 0); acc(c03, 3, 0);
    acc(c10, 0, 1); acc(c11, 1, 1); acc(c12, 2, 1); acc(c13, 3, 1);
#undef acc
}

__attribute__((target("avx2")))
static void dense_avx2(int IP, const int16_t* A, size_t pstride, const int16_t* B, size_t nq, int64_t* L, size_t ldL) {
    for (int ip = 0; ip < IP; ip++)
        for (int jh = 0; jh < 2; jh++)
            avx2_body(A + ip * pstride, B + jh * 8, nq, L + jh * 4 * ldL + ip * 16, ldL);
}

// AVX-VNNI dense kernel: H half-panels by 4 SNPs with 256-bit vpdpwssd,
// three halves at a time to cover its latency of 5 cycles.
template <int H>
__attribute__((target("avx2,avxvnni"), always_inline)) inline
void avxvnni_body(const int16_t* A, size_t pstride, int h0, const int16_t* B, size_t nq, int64_t* L, size_t ldL) {
    __m256i c[4 * H];
#pragma GCC unroll 12
    for (int t = 0; t < 4 * H; t++) c[t] = _mm256_setzero_si256();
    const int16_t* Ah[H];
#pragma GCC unroll 3
    for (int h = 0; h < H; h++) Ah[h] = A + size_t((h0 + h) >> 1) * pstride + ((h0 + h) & 1) * 16;
    for (size_t q = 0; q < nq; q++) {
        const size_t o = q * 32;
        const int32_t* b = reinterpret_cast<const int32_t*>(B + o);
        __m256i a[H];
#pragma GCC unroll 3
        for (int h = 0; h < H; h++) a[h] = _mm256_load_si256((const __m256i*)(Ah[h] + o));
#pragma GCC unroll 4
        for (int jj = 0; jj < 4; jj++) {
            const __m256i bb = _mm256_set1_epi32(b[jj]);
#pragma GCC unroll 3
            for (int h = 0; h < H; h++) { asm("%{vex%} vpdpwssd %2, %1, %0" : "+x"(c[4 * h + jj]) : "x"(a[h]), "x"(bb)); }
        }
    }
#pragma GCC unroll 12
    for (int t = 0; t < 4 * H; t++) avx2_acc(c[t], L + (t & 3) * ldL + (h0 + (t >> 2)) * 8);
}

__attribute__((target("avx2,avxvnni")))
static void dense_avxvnni(int IP, const int16_t* A, size_t pstride, const int16_t* B, size_t nq, int64_t* L, size_t ldL) {
    for (int jh = 0; jh < 2; jh++) {
        const int16_t* Bj = B + jh * 8;
        int64_t* Lj = L + jh * 4 * ldL;
        if (IP == 3) { avxvnni_body<3>(A, pstride, 0, Bj, nq, Lj, ldL); avxvnni_body<3>(A, pstride, 3, Bj, nq, Lj, ldL); }
        else for (int ip = 0; ip < IP; ip++) avxvnni_body<2>(A, pstride, 2 * ip, Bj, nq, Lj, ldL);
    }
}

// Scalar dense kernel, the reference for the self-checks.
static void dense_scalar(int IP, const int16_t* A, size_t pstride, const int16_t* B, size_t nq, int64_t* L, size_t ldL) {
    for (int ip = 0; ip < IP; ip++)
        for (int jj = 0; jj < 8; jj++) {
            int32_t c[16] = {0};
            const int16_t* a = A + ip * pstride;
            for (size_t q = 0; q < nq; q++) {
                const int16_t b0 = B[q * 32 + 2 * jj], b1 = B[q * 32 + 2 * jj + 1];
                for (int l = 0; l < 16; l++) c[l] += int32_t(a[q * 32 + 2 * l]) * b0 + int32_t(a[q * 32 + 2 * l + 1]) * b1;
            }
            for (int l = 0; l < 16; l++) L[jj * ldL + ip * 16 + l] += c[l];
        }
}

// A dense kernel adds the dot products of IP panels at A with the 8 SNPs
// at B over nq sample pairs into L[jj*ldL + ip*16 + lane].
using DenseFn = void (*)(int, const int16_t*, size_t, const int16_t*, size_t, int64_t*, size_t);

// Puts a sparse value in the 16-bit half of its sample within the
// pair, so that one multiply-add covers 16 dense SNPs.
static inline uint32_t ds_word(uint32_t s, int16_t v) {
    return (s & 1) ? (uint32_t(uint16_t(v)) << 16) : uint32_t(uint16_t(v));
}

// AVX-512 VNNI dense x sparse kernel for NP panels.
template <int NP>
__attribute__((target("avx512f,avx512bw,avx512vnni"), always_inline)) inline
void ds_vnni_body(const int16_t* G, size_t pstride, const uint32_t* idx, const int16_t* val, size_t cnt, int32_t* D) {
    __m512i c[NP];
#pragma GCC unroll 32
    for (int p = 0; p < NP; p++) c[p] = _mm512_loadu_si512((const void*)(D + 16 * p));
    for (size_t t = 0; t < cnt; t++) {
        const uint32_t s = idx[t];
        const __m512i b = _mm512_set1_epi32((int)ds_word(s, val[t]));
        const int16_t* line = G + size_t(s >> 1) * 32;
#pragma GCC unroll 32
        for (int p = 0; p < NP; p++)
            asm("vpdpwssd %2, %1, %0" : "+v"(c[p]) : "v"(b), "m"(*(const __m512i*)(line + p * pstride)));
    }
#pragma GCC unroll 32
    for (int p = 0; p < NP; p++) _mm512_storeu_si512((void*)(D + 16 * p), c[p]);
}

__attribute__((target("avx512f,avx512bw,avx512vnni")))
static void ds_vnni(int np, const int16_t* G, size_t pstride, const uint32_t* idx, const int16_t* val, size_t cnt, int32_t* D) {
    int p = 0;
    for (; p + 24 <= np; p += 24) ds_vnni_body<24>(G + p * pstride, pstride, idx, val, cnt, D + 16 * p);
    for (; p + 8 <= np; p += 8) ds_vnni_body<8>(G + p * pstride, pstride, idx, val, cnt, D + 16 * p);
    for (; p < np; p++) ds_vnni_body<1>(G + p * pstride, pstride, idx, val, cnt, D + 16 * p);
}

// AVX2 dense x sparse kernel for NP panels.
template <int NP>
__attribute__((target("avx2"), always_inline)) inline
void ds_avx2_body(const int16_t* G, size_t pstride, const uint32_t* idx, const int16_t* val, size_t cnt, int32_t* D) {
    __m256i c[2 * NP];
#pragma GCC unroll 16
    for (int h = 0; h < 2 * NP; h++) c[h] = _mm256_loadu_si256((const __m256i*)(D + 8 * h));
    for (size_t t = 0; t < cnt; t++) {
        const uint32_t s = idx[t];
        const __m256i b = _mm256_set1_epi32((int)ds_word(s, val[t]));
        const int16_t* line = G + size_t(s >> 1) * 32;
#pragma GCC unroll 16
        for (int h = 0; h < 2 * NP; h++) {
            __m256i m = _mm256_madd_epi16(_mm256_load_si256((const __m256i*)(line + (h >> 1) * pstride + (h & 1) * 16)), b);
            asm("vpaddd %1, %0, %0" : "+x"(c[h]) : "x"(m));
        }
    }
#pragma GCC unroll 16
    for (int h = 0; h < 2 * NP; h++) _mm256_storeu_si256((__m256i*)(D + 8 * h), c[h]);
}

__attribute__((target("avx2")))
static void ds_avx2(int np, const int16_t* G, size_t pstride, const uint32_t* idx, const int16_t* val, size_t cnt, int32_t* D) {
    int p = 0;
    for (; p + 6 <= np; p += 6) ds_avx2_body<6>(G + p * pstride, pstride, idx, val, cnt, D + 16 * p);
    for (; p < np; p++) ds_avx2_body<1>(G + p * pstride, pstride, idx, val, cnt, D + 16 * p);
}

// Scalar dense x sparse kernel, the reference for the self-checks.
static void ds_scalar(int np, const int16_t* G, size_t pstride, const uint32_t* idx, const int16_t* val, size_t cnt, int32_t* D) {
    for (int p = 0; p < np; p++)
        for (size_t t = 0; t < cnt; t++) {
            const uint32_t s = idx[t];
            const int16_t* line = G + p * pstride + size_t(s >> 1) * 32 + (s & 1);
            for (int l = 0; l < 16; l++) D[16 * p + l] += int32_t(line[2 * l]) * val[t];
        }
}

// A dense x sparse kernel adds the products of one sparse SNP with the
// 16 SNPs of each of np panels into the int32 sums D.
using SparseFn = void (*)(int, const int16_t*, size_t, const uint32_t*, const int16_t*, size_t, int32_t*);

// Bit planes of one SNP j and up to 8 SNPs i (p1 for g >= 1, p2 for g == 2, o
// for observed samples) and the output of four sums per pair.
struct BitArgs {
    const uint64_t* p1i[8]; const uint64_t* p2i[8]; const uint64_t* oi[8];
    const uint64_t *p1j, *p2j, *oj;
    int NI; size_t nw;
    int64_t* out;
};

// AVX-512 VPOPCNTDQ bit-plane kernel: the sum of g_i g_j and, with missing data,
// each SNP's sum over the other's observed samples and their count.
template <bool MISS>
__attribute__((target("avx512f,avx512vpopcntdq"))) inline
void bits_vpopcnt_body(const BitArgs& g) {
    __m512i c1[8], c2[8], c3[8], ai[8], aj[8], nij[8];
    for (int i = 0; i < 8; i++) c1[i] = c2[i] = c3[i] = ai[i] = aj[i] = nij[i] = _mm512_setzero_si512();
    for (size_t w = 0; w < g.nw; w += 8) {
        const __m512i a1 = _mm512_load_si512((const void*)(g.p1j + w)), a2 = _mm512_load_si512((const void*)(g.p2j + w));
        __m512i oj = MISS ? _mm512_load_si512((const void*)(g.oj + w)) : _mm512_setzero_si512();
        for (int i = 0; i < g.NI; i++) {
            const __m512i b1 = _mm512_load_si512((const void*)(g.p1i[i] + w)), b2 = _mm512_load_si512((const void*)(g.p2i[i] + w));
            const __m512i x = _mm512_and_si512(a1, b1);
            const __m512i t1 = _mm512_ternarylogic_epi64(x, a2, b2, 0x60);
            const __m512i t2 = _mm512_ternarylogic_epi64(x, a2, b2, 0x80);
            c1[i] = _mm512_add_epi64(c1[i], _mm512_popcnt_epi64(x));
            c2[i] = _mm512_add_epi64(c2[i], _mm512_popcnt_epi64(t1));
            c3[i] = _mm512_add_epi64(c3[i], _mm512_popcnt_epi64(t2));
            if (MISS) {
                const __m512i oi = _mm512_load_si512((const void*)(g.oi[i] + w));
                ai[i] = _mm512_add_epi64(ai[i], _mm512_add_epi64(_mm512_popcnt_epi64(_mm512_and_si512(b1, oj)), _mm512_popcnt_epi64(_mm512_and_si512(b2, oj))));
                aj[i] = _mm512_add_epi64(aj[i], _mm512_add_epi64(_mm512_popcnt_epi64(_mm512_and_si512(a1, oi)), _mm512_popcnt_epi64(_mm512_and_si512(a2, oi))));
                nij[i] = _mm512_add_epi64(nij[i], _mm512_popcnt_epi64(_mm512_and_si512(oi, oj)));
            }
        }
    }
    for (int i = 0; i < g.NI; i++) {
        g.out[4 * i] += _mm512_reduce_add_epi64(c1[i]) + _mm512_reduce_add_epi64(c2[i]) + 3 * _mm512_reduce_add_epi64(c3[i]);
        if (MISS) {
            g.out[4 * i + 1] += _mm512_reduce_add_epi64(ai[i]);
            g.out[4 * i + 2] += _mm512_reduce_add_epi64(aj[i]);
            g.out[4 * i + 3] += _mm512_reduce_add_epi64(nij[i]);
        }
    }
}
__attribute__((target("avx512f,avx512vpopcntdq")))
static void bits_vpopcnt(const BitArgs& g, bool miss) { if (miss) bits_vpopcnt_body<true>(g); else bits_vpopcnt_body<false>(g); }

// Counts the bits of each byte with a 4-bit lookup table.
__attribute__((target("avx2"), always_inline)) inline __m256i popcnt256(__m256i v) {
    const __m256i lut = _mm256_setr_epi8(0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4, 0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4);
    const __m256i low = _mm256_set1_epi8(0x0f);
    const __m256i lo = _mm256_and_si256(v, low), hi = _mm256_and_si256(_mm256_srli_epi16(v, 4), low);
    return _mm256_add_epi8(_mm256_shuffle_epi8(lut, lo), _mm256_shuffle_epi8(lut, hi));
}
__attribute__((target("avx2"), always_inline)) inline int64_t hsum64_256(__m256i v) {
    alignas(32) int64_t t[4]; _mm256_store_si256((__m256i*)t, v); return t[0] + t[1] + t[2] + t[3];
}
// AVX2 bit-plane kernel.
template <bool MISS>
__attribute__((target("avx2"))) inline
void bits_avx2_body(const BitArgs& g) {
    const __m256i zero = _mm256_setzero_si256();
    int64_t acc[8][6] = {};
    for (int i = 0; i < g.NI; i++) {
        __m256i s1 = zero, s2 = zero, s3 = zero, sa = zero, sb = zero, sn = zero;
        for (size_t w = 0; w < g.nw; w += 4) {
            const __m256i a1 = _mm256_load_si256((const __m256i*)(g.p1j + w)), a2 = _mm256_load_si256((const __m256i*)(g.p2j + w));
            const __m256i b1 = _mm256_load_si256((const __m256i*)(g.p1i[i] + w)), b2 = _mm256_load_si256((const __m256i*)(g.p2i[i] + w));
            const __m256i x = _mm256_and_si256(a1, b1);
            const __m256i t1 = _mm256_and_si256(x, _mm256_xor_si256(a2, b2));
            const __m256i t2 = _mm256_and_si256(x, _mm256_and_si256(a2, b2));
            s1 = _mm256_add_epi64(s1, _mm256_sad_epu8(popcnt256(x), zero));
            s2 = _mm256_add_epi64(s2, _mm256_sad_epu8(popcnt256(t1), zero));
            s3 = _mm256_add_epi64(s3, _mm256_sad_epu8(popcnt256(t2), zero));
            if (MISS) {
                const __m256i oj = _mm256_load_si256((const __m256i*)(g.oj + w)), oi = _mm256_load_si256((const __m256i*)(g.oi[i] + w));
                sa = _mm256_add_epi64(sa, _mm256_sad_epu8(_mm256_add_epi8(popcnt256(_mm256_and_si256(b1, oj)), popcnt256(_mm256_and_si256(b2, oj))), zero));
                sb = _mm256_add_epi64(sb, _mm256_sad_epu8(_mm256_add_epi8(popcnt256(_mm256_and_si256(a1, oi)), popcnt256(_mm256_and_si256(a2, oi))), zero));
                sn = _mm256_add_epi64(sn, _mm256_sad_epu8(popcnt256(_mm256_and_si256(oi, oj)), zero));
            }
        }
#define h hsum64_256
        acc[i][0] = h(s1) + h(s2) + 3 * h(s3);
        if (MISS) { acc[i][1] = h(sa); acc[i][2] = h(sb); acc[i][3] = h(sn); }
#undef h
    }
    for (int i = 0; i < g.NI; i++) {
        g.out[4 * i] += acc[i][0];
        if (MISS) { g.out[4 * i + 1] += acc[i][1]; g.out[4 * i + 2] += acc[i][2]; g.out[4 * i + 3] += acc[i][3]; }
    }
}
__attribute__((target("avx2")))
static void bits_avx2(const BitArgs& g, bool miss) { if (miss) bits_avx2_body<true>(g); else bits_avx2_body<false>(g); }

// Scalar bit-plane kernel, the reference for the self-checks.
static void bits_scalar(const BitArgs& g, bool miss) {
    for (int i = 0; i < g.NI; i++) {
        int64_t c = 0, a = 0, b = 0, nn = 0;
        for (size_t w = 0; w < g.nw; w++) {
            const uint64_t a1 = g.p1j[w], a2 = g.p2j[w], b1 = g.p1i[i][w], b2 = g.p2i[i][w];
            const uint64_t x = a1 & b1;
            c += __builtin_popcountll(x) + __builtin_popcountll(x & (a2 ^ b2)) + 3 * __builtin_popcountll(x & a2 & b2);
            if (miss) {
                const uint64_t oj = g.oj[w], oi = g.oi[i][w];
                a += __builtin_popcountll(b1 & oj) + __builtin_popcountll(b2 & oj);
                b += __builtin_popcountll(a1 & oi) + __builtin_popcountll(a2 & oi);
                nn += __builtin_popcountll(oi & oj);
            }
        }
        g.out[4 * i] += c;
        if (miss) { g.out[4 * i + 1] += a; g.out[4 * i + 2] += b; g.out[4 * i + 3] += nn; }
    }
}

// VPOPCNTDQ tile without missing data: 4 SNPs i by 2 SNPs j, with all planes and sums in registers.
__attribute__((target("avx512f,avx512vpopcntdq")))
static void bits_tile42_vpopcnt(const uint64_t* const p1i[4], const uint64_t* const p2i[4], const uint64_t* const p1j[2],
                                const uint64_t* const p2j[2], size_t nw, int64_t* out, size_t ldo) {
    __m512i u00 = _mm512_setzero_si512(), u01 = u00, u10 = u00, u11 = u00, u20 = u00, u21 = u00, u30 = u00, u31 = u00;
    __m512i v00 = u00, v01 = u00, v10 = u00, v11 = u00, v20 = u00, v21 = u00, v30 = u00, v31 = u00;
    for (size_t w = 0; w < nw; w += 8) {
        const __m512i a10 = _mm512_load_si512((const void*)(p1j[0] + w)), a20 = _mm512_load_si512((const void*)(p2j[0] + w));
        const __m512i a11 = _mm512_load_si512((const void*)(p1j[1] + w)), a21 = _mm512_load_si512((const void*)(p2j[1] + w));
#define LDK_BP(ii)                                                                                          \
        {                                                                                                   \
            const __m512i b1 = _mm512_load_si512((const void*)(p1i[ii] + w));                               \
            const __m512i b2 = _mm512_load_si512((const void*)(p2i[ii] + w));                               \
            __m512i x = _mm512_and_si512(a10, b1);                                                          \
            u##ii##0 = _mm512_add_epi64(u##ii##0, _mm512_add_epi64(_mm512_popcnt_epi64(x),                  \
                         _mm512_popcnt_epi64(_mm512_ternarylogic_epi64(x, a20, b2, 0x60))));                \
            v##ii##0 = _mm512_add_epi64(v##ii##0, _mm512_popcnt_epi64(_mm512_ternarylogic_epi64(x, a20, b2, 0x80))); \
            x = _mm512_and_si512(a11, b1);                                                                  \
            u##ii##1 = _mm512_add_epi64(u##ii##1, _mm512_add_epi64(_mm512_popcnt_epi64(x),                  \
                         _mm512_popcnt_epi64(_mm512_ternarylogic_epi64(x, a21, b2, 0x60))));                \
            v##ii##1 = _mm512_add_epi64(v##ii##1, _mm512_popcnt_epi64(_mm512_ternarylogic_epi64(x, a21, b2, 0x80))); \
        }
        LDK_BP(0) LDK_BP(1) LDK_BP(2) LDK_BP(3)
#undef LDK_BP
    }
#define LDK_BO(ii, jj) out[jj * ldo + ii] += _mm512_reduce_add_epi64(u##ii##jj) + 3 * _mm512_reduce_add_epi64(v##ii##jj);
    LDK_BO(0, 0) LDK_BO(1, 0) LDK_BO(2, 0) LDK_BO(3, 0) LDK_BO(0, 1) LDK_BO(1, 1) LDK_BO(2, 1) LDK_BO(3, 1)
#undef LDK_BO
}

// VPOPCNTDQ tile with missing data: 2 SNPs i by 2 SNPs j, four sums per pair.
__attribute__((target("avx512f,avx512vpopcntdq")))
static void bits_tile22m_vpopcnt(const uint64_t* const p1i[2], const uint64_t* const p2i[2], const uint64_t* const oi[2],
                                 const uint64_t* const p1j[2], const uint64_t* const p2j[2], const uint64_t* const oj[2],
                                 size_t nw, int64_t* out, size_t ldo) {
    __m512i c00 = _mm512_setzero_si512(), c01 = c00, c10 = c00, c11 = c00;
    __m512i a00 = c00, a01 = c00, a10 = c00, a11 = c00;
    __m512i b00 = c00, b01 = c00, b10 = c00, b11 = c00;
    __m512i n00 = c00, n01 = c00, n10 = c00, n11 = c00;
    for (size_t w = 0; w < nw; w += 8) {
        const __m512i j10 = _mm512_load_si512((const void*)(p1j[0] + w)), j20 = _mm512_load_si512((const void*)(p2j[0] + w)), jo0 = _mm512_load_si512((const void*)(oj[0] + w));
        const __m512i j11 = _mm512_load_si512((const void*)(p1j[1] + w)), j21 = _mm512_load_si512((const void*)(p2j[1] + w)), jo1 = _mm512_load_si512((const void*)(oj[1] + w));
#define LDK_MP(ii, jj)                                                                                       \
        {                                                                                                    \
            const __m512i x = _mm512_and_si512(j1##jj, i1);                                                  \
            const __m512i t2 = _mm512_popcnt_epi64(_mm512_ternarylogic_epi64(x, j2##jj, i2, 0x80));          \
            c##ii##jj = _mm512_add_epi64(c##ii##jj, _mm512_add_epi64(                                        \
                _mm512_add_epi64(_mm512_popcnt_epi64(x), _mm512_popcnt_epi64(_mm512_ternarylogic_epi64(x, j2##jj, i2, 0x60))), \
                _mm512_add_epi64(t2, _mm512_slli_epi64(t2, 1))));                                            \
            a##ii##jj = _mm512_add_epi64(a##ii##jj, _mm512_add_epi64(_mm512_popcnt_epi64(_mm512_and_si512(i1, jo##jj)), \
                                                                     _mm512_popcnt_epi64(_mm512_and_si512(i2, jo##jj)))); \
            b##ii##jj = _mm512_add_epi64(b##ii##jj, _mm512_add_epi64(_mm512_popcnt_epi64(_mm512_and_si512(j1##jj, io)), \
                                                                     _mm512_popcnt_epi64(_mm512_and_si512(j2##jj, io)))); \
            n##ii##jj = _mm512_add_epi64(n##ii##jj, _mm512_popcnt_epi64(_mm512_and_si512(io, jo##jj)));    \
        }
        {
            const __m512i i1 = _mm512_load_si512((const void*)(p1i[0] + w)), i2 = _mm512_load_si512((const void*)(p2i[0] + w)), io = _mm512_load_si512((const void*)(oi[0] + w));
            LDK_MP(0, 0) LDK_MP(0, 1)
        }
        {
            const __m512i i1 = _mm512_load_si512((const void*)(p1i[1] + w)), i2 = _mm512_load_si512((const void*)(p2i[1] + w)), io = _mm512_load_si512((const void*)(oi[1] + w));
            LDK_MP(1, 0) LDK_MP(1, 1)
        }
#undef LDK_MP
    }
#define LDK_MO(ii, jj)                                                       \
    {                                                                        \
        int64_t* o = out + ((jj) * ldo + (ii)) * 4;                          \
        o[0] += _mm512_reduce_add_epi64(c##ii##jj);                          \
        o[1] += _mm512_reduce_add_epi64(a##ii##jj);                          \
        o[2] += _mm512_reduce_add_epi64(b##ii##jj);                          \
        o[3] += _mm512_reduce_add_epi64(n##ii##jj);                          \
    }
    LDK_MO(0, 0) LDK_MO(1, 0) LDK_MO(0, 1) LDK_MO(1, 1)
#undef LDK_MO
}

using BitsFn = void (*)(const BitArgs&, bool);

// Packs numerators into bit planes: p1 where k is not 0, p2 where k equals two, o where the sample is observed.
__attribute__((target("avx512f,avx512bw")))
static void pack_planes_avx512(const int32_t* k, const uint8_t* miss, size_t n, int32_t two, uint64_t* p1, uint64_t* p2, uint64_t* o) {
    const __m512i z = _mm512_setzero_si512(), t = _mm512_set1_epi32(two);
    size_t w = 0;
    for (; (w + 1) * 64 <= n; w++) {
        uint64_t a = 0, b = 0;
        for (int q = 0; q < 4; q++) {
            const __m512i v = _mm512_loadu_si512((const void*)(k + w * 64 + q * 16));
            a |= uint64_t(_mm512_cmpneq_epi32_mask(v, z)) << (16 * q);
            b |= uint64_t(_mm512_cmpeq_epi32_mask(v, t)) << (16 * q);
        }
        p1[w] = a; p2[w] = b;
        if (o) o[w] = ~uint64_t(_mm512_test_epi8_mask(_mm512_loadu_si512((const void*)(miss + w * 64)), _mm512_set1_epi8(1)));
    }
    for (size_t i = w * 64; i < n; i++) {
        p1[i >> 6] |= uint64_t(k[i] != 0) << (i & 63); p2[i >> 6] |= uint64_t(k[i] == two) << (i & 63);
        if (o && !miss[i]) o[i >> 6] |= uint64_t(1) << (i & 63);
    }
}
// The same packing with AVX2.
__attribute__((target("avx2")))
static void pack_planes_avx2(const int32_t* k, const uint8_t* miss, size_t n, int32_t two, uint64_t* p1, uint64_t* p2, uint64_t* o) {
    const __m256i z = _mm256_setzero_si256(), t = _mm256_set1_epi32(two);
    size_t w = 0;
    for (; (w + 1) * 64 <= n; w++) {
        uint64_t a = 0, b = 0;
        for (int q = 0; q < 8; q++) {
            const __m256i v = _mm256_loadu_si256((const __m256i*)(k + w * 64 + q * 8));
            a |= uint64_t(uint8_t(~_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(v, z))))) << (8 * q);
            b |= uint64_t(uint8_t(_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(v, t))))) << (8 * q);
        }
        p1[w] = a; p2[w] = b;
        if (o) {
            uint64_t m = 0;
            for (int q = 0; q < 2; q++) {
                const __m256i v = _mm256_loadu_si256((const __m256i*)(miss + w * 64 + q * 32));
                m |= uint64_t(uint32_t(_mm256_movemask_epi8(_mm256_cmpeq_epi8(v, _mm256_setzero_si256())))) << (32 * q);
            }
            o[w] = m;
        }
    }
    for (size_t i = w * 64; i < n; i++) {
        p1[i >> 6] |= uint64_t(k[i] != 0) << (i & 63); p2[i >> 6] |= uint64_t(k[i] == two) << (i & 63);
        if (o && !miss[i]) o[i >> 6] |= uint64_t(1) << (i & 63);
    }
}
// The same packing one sample at a time, the reference for the self-checks.
static void pack_planes_scalar(const int32_t* k, const uint8_t* miss, size_t n, int32_t two, uint64_t* p1, uint64_t* p2, uint64_t* o) {
    for (size_t w = 0; w * 64 < n; w++) {
        uint64_t a = 0, b = 0, c = 0;
        const size_t e = std::min<size_t>(64, n - w * 64);
        for (size_t t = 0; t < e; t++) {
            const int32_t x = k[w * 64 + t];
            a |= uint64_t(x != 0) << t; b |= uint64_t(x == two) << t; c |= uint64_t(miss[w * 64 + t] == 0) << t;
        }
        p1[w] = a; p2[w] = b; if (o) o[w] = c;
    }
}
using PackFn = void (*)(const int32_t*, const uint8_t*, size_t, int32_t, uint64_t*, uint64_t*, uint64_t*);

// Random numbers for the self-checks.
static inline uint32_t chk_rand(uint64_t& s) { s = s * 6364136223846793005ull + 1442695040888963407ull; return uint32_t(s >> 33); }

// Compares a dense kernel with the scalar one for 1 to 3 panels, both
// halves of the j-panel and ten sample-pair counts.
static inline bool dense_ok(DenseFn f) {
    enum { NQ = 37, LD = 56 };
    alignas(64) int16_t P[4 * NQ * 32];
    uint64_t s = 0x9e3779b97f4a7c15ull;
    for (int16_t& x : P) x = int16_t(chk_rand(s) % 2047);
    static const int nqs[] = {1, 2, 3, 4, 5, 7, 8, 9, 36, 37};
    for (int IP = 1; IP <= 3; IP++)
        for (int nq : nqs)
            for (int off = 0; off <= 8; off += 8) {
                int64_t L0[8 * LD], L1[8 * LD];
                for (int t = 0; t < 8 * LD; t++) L0[t] = L1[t] = int64_t(chk_rand(s)) - 1000000;
                const int16_t* B = P + 3 * NQ * 32 + off * 2;
                dense_scalar(IP, P, NQ * 32, B, (size_t)nq, L0, LD);
                f(IP, P, NQ * 32, B, (size_t)nq, L1, LD);
                if (memcmp(L0, L1, sizeof L0)) return false;
            }
    return true;
}
// Compares a dense x sparse kernel with the scalar one for twelve panel counts.
static inline bool sparse_ok(SparseFn f) {
    enum { NPAIR = 8, NPMAX = 31, CNT = 11 };
    alignas(64) int16_t G[NPMAX * NPAIR * 32];
    uint64_t s = 0xd1b54a32d192ed03ull;
    for (int16_t& x : G) x = int16_t(chk_rand(s) % 2047);
    static const uint32_t idx[CNT] = {0, 1, 2, 5, 6, 7, 9, 10, 12, 14, 15};
    int16_t val[CNT];
    for (int16_t& v : val) v = int16_t(1 + chk_rand(s) % 2046);
    static const int nps[] = {1, 2, 5, 6, 7, 8, 9, 13, 23, 24, 25, 31};
    for (int np : nps) {
        int32_t D0[NPMAX * 16], D1[NPMAX * 16];
        for (int t = 0; t < NPMAX * 16; t++) D0[t] = D1[t] = int32_t(chk_rand(s) % 100000) - 50000;
        ds_scalar(np, G, NPAIR * 32, idx, val, CNT, D0);
        f(np, G, NPAIR * 32, idx, val, CNT, D1);
        if (memcmp(D0, D1, sizeof D0)) return false;
    }
    return true;
}
// Compares a bit-plane kernel, and with tiles the two VPOPCNTDQ tiles, with the scalar one on 1,024 samples.
static inline bool bits_ok(BitsFn f, bool tiles) {
    enum { NW = 16, NS = 10 };
    alignas(64) uint64_t p1[NS][NW], p2[NS][NW], ob[NS][NW];
    uint64_t s = 0x94d049bb133111ebull;
    for (int v = 0; v < NS; v++)
        for (int w = 0; w < NW; w++) {
            uint64_t a = 0, b = 0, o = 0;
            for (int t = 0; t < 64; t++) {
                const uint32_t g = chk_rand(s) % 16;
                if (g == 15) continue;
                o |= uint64_t(1) << t;
                if (g % 3 >= 1) a |= uint64_t(1) << t;
                if (g % 3 == 2) b |= uint64_t(1) << t;
            }
            p1[v][w] = a; p2[v][w] = b; ob[v][w] = o;
        }
    BitArgs g;
    for (int i = 0; i < 8; i++) { g.p1i[i] = p1[i]; g.p2i[i] = p2[i]; g.oi[i] = ob[i]; }
    g.nw = NW;
    int64_t ref[2][8][4];
    for (int j = 0; j < 2; j++) {
        memset(ref[j], 0, sizeof ref[j]);
        g.p1j = p1[8 + j]; g.p2j = p2[8 + j]; g.oj = ob[8 + j]; g.NI = 8; g.out = &ref[j][0][0];
        bits_scalar(g, true);
    }
    for (int miss = 0; miss <= 1; miss++)
        for (int NI = 1; NI <= 8; NI++) {
            int64_t o[8][4];
            memset(o, 0, sizeof o);
            g.p1j = p1[8]; g.p2j = p2[8]; g.oj = ob[8]; g.NI = NI; g.out = &o[0][0];
            f(g, miss != 0);
            for (int i = 0; i < NI; i++)
                for (int t = 0; t < (miss ? 4 : 1); t++) if (o[i][t] != ref[0][i][t]) return false;
        }
    if (tiles) {
        const uint64_t* a1[4] = {p1[0], p1[1], p1[2], p1[3]}; const uint64_t* a2[4] = {p2[0], p2[1], p2[2], p2[3]};
        const uint64_t* ao[2] = {ob[0], ob[1]};
        const uint64_t* j1[2] = {p1[8], p1[9]}; const uint64_t* j2[2] = {p2[8], p2[9]}; const uint64_t* jo[2] = {ob[8], ob[9]};
        int64_t t4[2 * 4], t2[2 * 2 * 4];
        memset(t4, 0, sizeof t4); memset(t2, 0, sizeof t2);
        bits_tile42_vpopcnt(a1, a2, j1, j2, NW, t4, 4);
        bits_tile22m_vpopcnt(a1, a2, ao, j1, j2, jo, NW, t2, 2);
        for (int j = 0; j < 2; j++) {
            for (int i = 0; i < 4; i++) if (t4[j * 4 + i] != ref[j][i][0]) return false;
            for (int i = 0; i < 2; i++)
                for (int t = 0; t < 4; t++) if (t2[(j * 2 + i) * 4 + t] != ref[j][i][t]) return false;
        }
    }
    return true;
}
// Compares a packing kernel with the scalar one on 203 samples.
static inline bool pack_ok(PackFn f) {
    enum { N = 203, NWD = 4 };
    int32_t k[N]; uint8_t m[N];
    uint64_t s = 0xbf58476d1ce4e5b9ull;
    for (int i = 0; i < N; i++) { const uint32_t g = chk_rand(s) % 16; m[i] = g == 15; k[i] = m[i] ? 0 : 255 * int32_t(g % 3); }
    for (int with_o = 0; with_o <= 1; with_o++) {
        uint64_t a[3][NWD], b[3][NWD];
        memset(a, 0, sizeof a); memset(b, 0, sizeof b);
        pack_planes_scalar(k, m, N, 510, a[0], a[1], with_o ? a[2] : nullptr);
        f(k, m, N, 510, b[0], b[1], with_o ? b[2] : nullptr);
        if (memcmp(a, b, sizeof a)) return false;
    }
    return true;
}

// A dense kernel that is wrong on purpose, for testing the self-check
// (FASTLD_FAULT=1) and the spot check (FASTLD_FAULT=2).
static void dense_faulty(int IP, const int16_t* A, size_t pstride, const int16_t* B, size_t nq, int64_t* L, size_t ldL) {
    dense_scalar(IP, A, pstride, B, nq, L, ldL);
    for (int jj = 0; jj < 8; jj++) for (int l = 0; l < IP * 16; l++) L[jj * ldL + l] += 1;
}

// A kernel candidate: its FASTLD_KERNEL key, its name, whether the CPU runs it and whether it passed its check.
struct KCand { const char* key; const char* name; bool have; bool ok; };
// The kernels in use and the state of every candidate.
struct Kernels {
    DenseFn dense = dense_scalar; SparseFn sparse = ds_scalar; BitsFn bits = bits_scalar; PackFn pack = pack_planes_scalar;
    const char *dense_name = "scalar", *sparse_name = "scalar", *bits_name = "scalar popcnt";
    KCand d[4], s[2], b[2], p[2];
};
// Checks every kernel the CPU runs against the scalar one and keeps, per family, the fastest that passes.
static inline const Kernels& kernels() {
    static const Kernels K = [] {
        Kernels k;
        const Cpu& c = cpu();
        const char* force = getenv("FASTLD_KERNEL");
        const bool scalar = force && !strcmp(force, "scalar");
        // Returns the first candidate that passes, trying the one named by FASTLD_KERNEL first.
        auto choose = [&](KCand* cand, int n, const char* family, auto ok) {
            for (int t = 0; t < n; t++) {
                cand[t].ok = cand[t].have && ok(t);
                if (cand[t].have && !cand[t].ok)
                    fprintf(stderr, "Warning : the %s %s kernel failed its self-check on this CPU and is not used; please report this\n",
                            cand[t].name, family);
            }
            if (scalar) return -1;
            for (int t = 0; t < n; t++) if (force && !strcmp(force, cand[t].key) && cand[t].ok) return t;
            for (int t = 0; t < n; t++) if (cand[t].ok) return t;
            return -1;
        };
        const DenseFn df[4] = {dense_vnni, dense_bw, dense_avxvnni, dense_avx2};
        const KCand dc[4] = {{"avx512vnni", "AVX-512 VNNI", c.avx512bw && c.avx512vnni, false}, {"avx512bw", "AVX-512BW", c.avx512bw, false},
                             {"avxvnni", "AVX-VNNI", c.avxvnni, false}, {"avx2", "AVX2", c.avx2, false}};
        memcpy(k.d, dc, sizeof dc);
        int t = choose(k.d, 4, "dense", [&](int i) { return dense_ok(df[i]); });
        if (t >= 0) { k.dense = df[t]; k.dense_name = k.d[t].name; }
        if (const char* fault = getenv("FASTLD_FAULT")) {
            if (*fault == '2' || dense_ok(dense_faulty)) { k.dense = dense_faulty; k.dense_name = "faulty (test)"; }
            else fprintf(stderr, "Warning : the faulty (test) dense kernel failed its self-check on this CPU and is not used\n");
        }
        const SparseFn sf[2] = {ds_vnni, ds_avx2};
        const KCand sc[2] = {dc[0], dc[3]};
        memcpy(k.s, sc, sizeof sc);
        t = choose(k.s, 2, "dense x sparse", [&](int i) { return sparse_ok(sf[i]); });
        if (t >= 0) { k.sparse = sf[t]; k.sparse_name = k.s[t].name; }
        const BitsFn bf[2] = {bits_vpopcnt, bits_avx2};
        const KCand bc[2] = {{"avx512vpopcntdq", "AVX-512 VPOPCNTDQ", c.avx512vpopcntdq, false}, {"avx2", "AVX2 popcount", c.avx2, false}};
        memcpy(k.b, bc, sizeof bc);
        t = choose(k.b, 2, "bit-plane", [&](int i) { return bits_ok(bf[i], i == 0); });
        if (t >= 0) { k.bits = bf[t]; k.bits_name = k.b[t].name; }
        const PackFn pf[2] = {pack_planes_avx512, pack_planes_avx2};
        const KCand pc[2] = {{"avx512bw", "AVX-512BW", c.avx512bw, false}, {"avx2", "AVX2", c.avx2, false}};
        memcpy(k.p, pc, sizeof pc);
        t = choose(k.p, 2, "bit-plane packing", [&](int i) { return pack_ok(pf[i]); });
        if (t >= 0) k.pack = pf[t];
        return k;
    }();
    return K;
}
static inline DenseFn pick_dense(const char** name) { *name = kernels().dense_name; return kernels().dense; }
static inline SparseFn pick_sparse() { return kernels().sparse; }
static inline BitsFn pick_bits(const char** name) { *name = kernels().bits_name; return kernels().bits; }
static inline PackFn pick_pack() { return kernels().pack; }

// Lists every kernel and its state for --version.
static inline std::string compiled_kernels() {
    const Kernels& k = kernels();
    auto list = [](const KCand* c, int n, const char* last) {
        std::string s;
        for (int t = 0; t < n; t++)
            s += std::string(c[t].name) + (c[t].ok ? " (usable), " : c[t].have ? " (failed its self-check), " : " (not usable), ");
        return s + last;
    };
    return "dense int16: " + list(k.d, 4, "scalar") + "; dense x sparse: " + list(k.s, 2, "scalar") +
           "; hard-call bit planes: " + list(k.b, 2, "scalar popcnt");
}

}
