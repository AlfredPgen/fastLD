// BGEN v1.2 and v1.3 (layout 2) reader: finds the SNPs in the bgenix index and decodes exact dosage numerators.
#include <fcntl.h>
#include <immintrin.h>
#include <libdeflate.h>
#include <sqlite3.h>
#include <sys/stat.h>
#include <unistd.h>
#include <zstd.h>

#include <cerrno>
#include <unordered_map>

#include "common.hpp"
#include "cpu.hpp"

// Seconds per decode stage summed over threads, for FASTLD_PROFILE.
double g_prof_inflate = 0, g_prof_emit = 0, g_prof_finish = 0;
static const bool g_prof = getenv("FASTLD_PROFILE") != nullptr;
static inline double now_s() { return std::chrono::duration<double>(Clock::now().time_since_epoch()).count(); }

// Reads exactly n bytes at an offset or stops the run.
static void pread_all(int fd, void* buf, size_t n, uint64_t off, const string& fn) {
    uint8_t* p = (uint8_t*)buf;
    while (n) {
        ssize_t r = pread(fd, p, n, (off_t)off);
        if (r < 0 && errno == EINTR) continue;
        if (r <= 0) die("short read in file '" + fn + "' (truncated or unreadable at byte " + std::to_string(off) + ")");
        p += r; n -= r; off += r;
    }
}

// What an 8-bit decoder returns over the observed samples: the sums of k, k^2 and
// posterior variance, and the counts of missing, 0, 2den and non-hard-call values.
struct Emit8 { int64_t sx, sxx, pv; uint32_t nm, c0, c2, bad; };

// Decodes the 8-bit samples i0 to i1-1 one at a time: the numerator k
// = twice - ca*a - b, the missing flag and the sums.
static inline void emit8_range(const uint8_t* pr, const uint8_t* ploidy, size_t i0, size_t i1, int32_t twice, int32_t ca,
                               int32_t den, int32_t* k, uint8_t* m, Emit8& r) {
    const bool ph = ca == 1;
    for (size_t i = i0; i < i1; i++) {
        const int32_t a = pr[2 * i], b = pr[2 * i + 1], mi = ploidy[i] >> 7, keep = mi - 1;
        const int32_t x = (twice - ca * a - b) & keep;
        k[i] = x; m[i] = (uint8_t)mi;
        r.nm += (uint32_t)mi; r.sx += x; r.sxx += x * x;
        r.pv += (ph ? a * (den - a) + b * (den - b) : den * (2 * twice - 4 * a - 3 * b) - x * x) & keep;
        r.c0 += (uint32_t)((x == 0) & (mi == 0)); r.c2 += (uint32_t)(x == twice);
        r.bad += (uint32_t)((((a != 0) & (a != den)) | ((b != 0) & (b != den))) & (mi == 0));
    }
}
#define EMIT8_ARGS const uint8_t* pr, const uint8_t* ploidy, size_t n, int32_t twice, int32_t ca, int32_t den, int32_t* k, uint8_t* m
// Decodes all samples with the one-at-a-time loop, the reference for the faster decoders.
static Emit8 emit8_scalar(EMIT8_ARGS) {
    Emit8 r{0, 0, 0, 0, 0, 0, 0};
    emit8_range(pr, ploidy, 0, n, twice, ca, den, k, m, r);
    return r;
}

// Adds the eight signed 32-bit lanes of a vector.
__attribute__((target("avx2"), always_inline)) static inline int64_t sum32_256(__m256i v) {
    const __m256i s = _mm256_add_epi64(_mm256_cvtepi32_epi64(_mm256_castsi256_si128(v)), _mm256_cvtepi32_epi64(_mm256_extracti128_si256(v, 1)));
    return _mm256_extract_epi64(s, 0) + _mm256_extract_epi64(s, 1) + _mm256_extract_epi64(s, 2) + _mm256_extract_epi64(s, 3);
}
// AVX2 decoder: 16 samples per step in 16-bit lanes, with 32-bit partial sums added up every 2,048 steps.
__attribute__((target("avx2")))
static Emit8 emit8_avx2(EMIT8_ARGS) {
    Emit8 r{0, 0, 0, 0, 0, 0, 0};
    const __m256i zero = _mm256_setzero_si256(), lo8 = _mm256_set1_epi16(0x00ff), one16 = _mm256_set1_epi16(1);
    const __m256i tw = _mm256_set1_epi16((short)twice), dn = _mm256_set1_epi16((short)den), cav = _mm256_set1_epi16((short)ca);
    const __m256i c4d = _mm256_set1_epi16((short)(2 * twice));
    const __m128i one8 = _mm_set1_epi8(1);
    const bool ph = ca == 1;
    size_t i = 0;
    while (i + 16 <= n) {
        const size_t stop = i + 16 * std::min<size_t>((n - i) / 16, 2048);
        __m256i s1 = zero, s2 = zero, sp = zero, n0 = zero, n2 = zero, nb = zero;
        __m128i nm = _mm_setzero_si128();
        for (; i < stop; i += 16) {
            const __m256i pab = _mm256_loadu_si256((const __m256i*)(pr + 2 * i));
            const __m256i a = _mm256_and_si256(pab, lo8), b = _mm256_srli_epi16(pab, 8);
            const __m128i mi = _mm_and_si128(_mm_srli_epi16(_mm_loadu_si128((const __m128i*)(ploidy + i)), 7), one8);
            _mm_storeu_si128((__m128i*)(m + i), mi);
            const __m256i keep = _mm256_cmpeq_epi16(_mm256_cvtepu8_epi16(mi), zero);
            const __m256i x = _mm256_and_si256(_mm256_sub_epi16(_mm256_sub_epi16(tw, _mm256_mullo_epi16(a, cav)), b), keep);
            _mm256_storeu_si256((__m256i*)(k + i), _mm256_cvtepi16_epi32(_mm256_castsi256_si128(x)));
            _mm256_storeu_si256((__m256i*)(k + i + 8), _mm256_cvtepi16_epi32(_mm256_extracti128_si256(x, 1)));
            const __m256i xx = _mm256_madd_epi16(x, x);
            s1 = _mm256_add_epi32(s1, _mm256_madd_epi16(x, one16));
            s2 = _mm256_add_epi32(s2, xx);
            if (ph) {
                const __m256i am = _mm256_and_si256(a, keep), bm = _mm256_and_si256(b, keep);
                sp = _mm256_add_epi32(sp, _mm256_add_epi32(_mm256_madd_epi16(am, _mm256_sub_epi16(dn, am)),
                                                           _mm256_madd_epi16(bm, _mm256_sub_epi16(dn, bm))));
            } else {
                const __m256i t = _mm256_and_si256(_mm256_sub_epi16(_mm256_sub_epi16(c4d, _mm256_slli_epi16(a, 2)),
                                                                    _mm256_add_epi16(b, _mm256_add_epi16(b, b))), keep);
                sp = _mm256_add_epi32(sp, _mm256_sub_epi32(_mm256_madd_epi16(t, dn), xx));
            }
            n0 = _mm256_sub_epi16(n0, _mm256_and_si256(_mm256_cmpeq_epi16(x, zero), keep));
            n2 = _mm256_sub_epi16(n2, _mm256_cmpeq_epi16(x, tw));
            const __m256i ha = _mm256_or_si256(_mm256_cmpeq_epi16(a, zero), _mm256_cmpeq_epi16(a, dn));
            const __m256i hb = _mm256_or_si256(_mm256_cmpeq_epi16(b, zero), _mm256_cmpeq_epi16(b, dn));
            nb = _mm256_sub_epi16(nb, _mm256_andnot_si256(_mm256_and_si256(ha, hb), keep));
            nm = _mm_add_epi64(nm, _mm_sad_epu8(mi, _mm_setzero_si128()));
        }
        r.sx += sum32_256(s1); r.sxx += sum32_256(s2); r.pv += sum32_256(sp);
        r.c0 += (uint32_t)sum32_256(_mm256_madd_epi16(n0, one16)); r.c2 += (uint32_t)sum32_256(_mm256_madd_epi16(n2, one16));
        r.bad += (uint32_t)sum32_256(_mm256_madd_epi16(nb, one16));
        r.nm += (uint32_t)(_mm_extract_epi64(nm, 0) + _mm_extract_epi64(nm, 1));
    }
    emit8_range(pr, ploidy, i, n, twice, ca, den, k, m, r);
    return r;
}

// Adds the sixteen signed 32-bit lanes of a vector.
__attribute__((target("avx512f,avx512bw,avx512vl,avx512dq,popcnt"), always_inline)) static inline int64_t sum32_512(__m512i v) {
    return _mm512_reduce_add_epi64(_mm512_add_epi64(_mm512_cvtepi32_epi64(_mm512_castsi512_si256(v)),
                                                    _mm512_cvtepi32_epi64(_mm512_extracti64x4_epi64(v, 1))));
}
// AVX-512 decoder: the same with 32 samples per step.
__attribute__((target("avx512f,avx512bw,avx512vl,avx512dq,popcnt")))
static Emit8 emit8_v4(EMIT8_ARGS) {
    Emit8 r{0, 0, 0, 0, 0, 0, 0};
    const __m512i zero = _mm512_setzero_si512(), lo8 = _mm512_set1_epi16(0x00ff), one16 = _mm512_set1_epi16(1);
    const __m512i tw = _mm512_set1_epi16((short)twice), dn = _mm512_set1_epi16((short)den), cav = _mm512_set1_epi16((short)ca);
    const __m512i c4d = _mm512_set1_epi16((short)(2 * twice));
    const __m256i one8 = _mm256_set1_epi8(1);
    const bool ph = ca == 1;
    size_t i = 0;
    while (i + 32 <= n) {
        const size_t stop = i + 32 * std::min<size_t>((n - i) / 32, 2048);
        __m512i s1 = zero, s2 = zero, sp = zero;
        uint32_t q0 = 0, q2 = 0, qb = 0, qm = 0;
        for (; i < stop; i += 32) {
            const __m512i pab = _mm512_loadu_si512((const void*)(pr + 2 * i));
            const __m512i a = _mm512_and_si512(pab, lo8), b = _mm512_srli_epi16(pab, 8);
            const __m256i pl = _mm256_loadu_si256((const __m256i*)(ploidy + i));
            _mm256_storeu_si256((__m256i*)(m + i), _mm256_and_si256(_mm256_srli_epi16(pl, 7), one8));
            const __mmask32 miss = _mm256_movepi8_mask(pl), keep = ~miss;
            const __m512i x = _mm512_maskz_sub_epi16(keep, _mm512_sub_epi16(tw, _mm512_mullo_epi16(a, cav)), b);
            _mm512_storeu_si512((void*)(k + i), _mm512_cvtepi16_epi32(_mm512_castsi512_si256(x)));
            _mm512_storeu_si512((void*)(k + i + 16), _mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(x, 1)));
            const __m512i xx = _mm512_madd_epi16(x, x);
            s1 = _mm512_add_epi32(s1, _mm512_madd_epi16(x, one16));
            s2 = _mm512_add_epi32(s2, xx);
            if (ph) {
                const __m512i am = _mm512_maskz_mov_epi16(keep, a), bm = _mm512_maskz_mov_epi16(keep, b);
                sp = _mm512_add_epi32(sp, _mm512_add_epi32(_mm512_madd_epi16(am, _mm512_sub_epi16(dn, am)),
                                                           _mm512_madd_epi16(bm, _mm512_sub_epi16(dn, bm))));
            } else {
                const __m512i t = _mm512_maskz_sub_epi16(keep, _mm512_sub_epi16(c4d, _mm512_slli_epi16(a, 2)),
                                                         _mm512_add_epi16(b, _mm512_add_epi16(b, b)));
                sp = _mm512_add_epi32(sp, _mm512_sub_epi32(_mm512_madd_epi16(t, dn), xx));
            }
            q0 += (uint32_t)_mm_popcnt_u32(_mm512_mask_cmpeq_epi16_mask(keep, x, zero));
            q2 += (uint32_t)_mm_popcnt_u32(_mm512_cmpeq_epi16_mask(x, tw));
            const __mmask32 ha = _mm512_cmpeq_epi16_mask(a, zero) | _mm512_cmpeq_epi16_mask(a, dn);
            const __mmask32 hb = _mm512_cmpeq_epi16_mask(b, zero) | _mm512_cmpeq_epi16_mask(b, dn);
            qb += (uint32_t)_mm_popcnt_u32(keep & ~(ha & hb));
            qm += (uint32_t)_mm_popcnt_u32(miss);
        }
        r.sx += sum32_512(s1); r.sxx += sum32_512(s2); r.pv += sum32_512(sp);
        r.c0 += q0; r.c2 += q2; r.bad += qb; r.nm += qm;
    }
    emit8_range(pr, ploidy, i, n, twice, ca, den, k, m, r);
    return r;
}

// Decoders of the numerators only, for SNPs decoded a second time.
#define EMIT8K_ARGS const uint8_t* pr, const uint8_t* ploidy, size_t n, int32_t twice, int32_t ca, int32_t* k
static inline void emit8_k_range(const uint8_t* pr, const uint8_t* ploidy, size_t i0, size_t i1, int32_t twice, int32_t ca, int32_t* k) {
    for (size_t i = i0; i < i1; i++) k[i] = (twice - ca * int32_t(pr[2 * i]) - int32_t(pr[2 * i + 1])) & (int32_t(ploidy[i] >> 7) - 1);
}
static void emit8_k_scalar(EMIT8K_ARGS) { emit8_k_range(pr, ploidy, 0, n, twice, ca, k); }
__attribute__((target("avx2")))
static void emit8_k_avx2(EMIT8K_ARGS) {
    const __m256i zero = _mm256_setzero_si256(), lo8 = _mm256_set1_epi16(0x00ff);
    const __m256i tw = _mm256_set1_epi16((short)twice), cav = _mm256_set1_epi16((short)ca);
    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        const __m256i pab = _mm256_loadu_si256((const __m256i*)(pr + 2 * i));
        const __m256i a = _mm256_and_si256(pab, lo8), b = _mm256_srli_epi16(pab, 8);
        const __m256i keep = _mm256_cmpeq_epi16(_mm256_srli_epi16(_mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(ploidy + i))), 7), zero);
        const __m256i x = _mm256_and_si256(_mm256_sub_epi16(_mm256_sub_epi16(tw, _mm256_mullo_epi16(a, cav)), b), keep);
        _mm256_storeu_si256((__m256i*)(k + i), _mm256_cvtepi16_epi32(_mm256_castsi256_si128(x)));
        _mm256_storeu_si256((__m256i*)(k + i + 8), _mm256_cvtepi16_epi32(_mm256_extracti128_si256(x, 1)));
    }
    emit8_k_range(pr, ploidy, i, n, twice, ca, k);
}
__attribute__((target("avx512f,avx512bw,avx512vl,avx512dq,popcnt")))
static void emit8_k_v4(EMIT8K_ARGS) {
    const __m512i lo8 = _mm512_set1_epi16(0x00ff), tw = _mm512_set1_epi16((short)twice), cav = _mm512_set1_epi16((short)ca);
    size_t i = 0;
    for (; i + 32 <= n; i += 32) {
        const __m512i pab = _mm512_loadu_si512((const void*)(pr + 2 * i));
        const __m512i a = _mm512_and_si512(pab, lo8), b = _mm512_srli_epi16(pab, 8);
        const __mmask32 keep = ~_mm256_movepi8_mask(_mm256_loadu_si256((const __m256i*)(ploidy + i)));
        const __m512i x = _mm512_maskz_sub_epi16(keep, _mm512_sub_epi16(tw, _mm512_mullo_epi16(a, cav)), b);
        _mm512_storeu_si512((void*)(k + i), _mm512_cvtepi16_epi32(_mm512_castsi512_si256(x)));
        _mm512_storeu_si512((void*)(k + i + 16), _mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(x, 1)));
    }
    emit8_k_range(pr, ploidy, i, n, twice, ca, k);
}

using Emit8Fn = Emit8 (*)(EMIT8_ARGS);
using Emit8kFn = void (*)(EMIT8K_ARGS);
#undef EMIT8_ARGS
#undef EMIT8K_ARGS
// The decoder pair in use and its name.
struct Emit8Pick { Emit8Fn full; Emit8kFn konly; const char* name; };
// Checks a decoder pair against the one-at-a-time loop on 66,001 random samples (more
// than one block of partial sums), phased and unphased, 6% of them missing.
static bool emit8_ok(Emit8Fn f, Emit8kFn fk) {
    const size_t n = 66001;
    vector<uint8_t> pr(2 * n), pl(n), m0(n), m1(n);
    vector<int32_t> k0(n), k1(n), k2(n);
    uint64_t s = 0x243f6a8885a308d3ull;
    auto rnd = [&]() { s = s * 6364136223846793005ull + 1442695040888963407ull; return uint32_t(s >> 33); };
    for (int ca = 1; ca <= 2; ca++) {
        for (size_t i = 0; i < n; i++) {
            const uint32_t t = rnd() % 8, a = t == 0 ? 0 : t == 1 ? 255 : rnd() % 256;
            pr[2 * i] = (uint8_t)a;
            pr[2 * i + 1] = (uint8_t)(ca == 1 ? (t == 2 ? 255 : rnd() % 256) : (t == 2 ? 255 - a : rnd() % (256 - a)));
            pl[i] = (uint8_t)(2 | (rnd() % 16 == 0 ? 0x80 : 0));
        }
        const Emit8 a = emit8_scalar(pr.data(), pl.data(), n, 510, ca, 255, k0.data(), m0.data());
        const Emit8 b = f(pr.data(), pl.data(), n, 510, ca, 255, k1.data(), m1.data());
        fk(pr.data(), pl.data(), n, 510, ca, k2.data());
        if (a.sx != b.sx || a.sxx != b.sxx || a.pv != b.pv || a.nm != b.nm || a.c0 != b.c0 || a.c2 != b.c2 || a.bad != b.bad ||
            k0 != k1 || k0 != k2 || m0 != m1) return false;
    }
    return true;
}
// Picks the fastest decoder pair that this CPU runs and that passes the check, or a lower one named by FASTLD_KERNEL.
static const Emit8Pick& emit8_pick() {
    static const Emit8Pick p = [] {
        const char* force = getenv("FASTLD_KERNEL");
        const bool sc = force && !strcmp(force, "scalar"), a2 = force && !strcmp(force, "avx2");
        if (!sc && !a2 && ldk::cpu().v4) {
            if (emit8_ok(emit8_v4, emit8_k_v4)) return Emit8Pick{emit8_v4, emit8_k_v4, "AVX-512"};
            warn("the AVX-512 BGEN decoder failed its self-check on this CPU and is not used; please report this");
        }
        if (!sc && ldk::cpu().avx2) {
            if (emit8_ok(emit8_avx2, emit8_k_avx2)) return Emit8Pick{emit8_avx2, emit8_k_avx2, "AVX2"};
            warn("the AVX2 BGEN decoder failed its self-check on this CPU and is not used; please report this");
        }
        return Emit8Pick{emit8_scalar, emit8_k_scalar, "scalar"};
    }();
    return p;
}
const char* bgen_decoder_name() { return emit8_pick().name; }

// Removes the entries at the ascending positions excl from a[0..N-1] in place.
template <class T> static void drop_excluded(T* a, const vector<uint32_t>& excl, size_t N) {
    size_t w = excl[0];
    for (size_t t = 0; t < excl.size(); t++) {
        const size_t from = size_t(excl[t]) + 1, to = t + 1 < excl.size() ? excl[t + 1] : N;
        memmove(a + w, a + from, (to - from) * sizeof(T));
        w += to - from;
    }
}

// Buffers and decompressor of one thread.
struct BgenCtx {
    vector<uint8_t> raw, unz;
    libdeflate_decompressor* dz = nullptr;
    ~BgenCtx() { if (dz) libdeflate_free_decompressor(dz); }
};

// An open BGEN file with its header fields, sample identifiers and sample selection.
class BgenSource : public Source {
public:
    string fn;
    int fd = -1;
    uint64_t fsize = 0;
    uint32_t N = 0, M = 0, flags = 0, first_off = 0;
    vector<string> ids;
    vector<uint32_t> incl;
    vector<uint32_t> excl;
    size_t n_incl = 0;
    const vector<Snp>* snps = nullptr;

    ~BgenSource() { if (fd >= 0) close(fd); }
    size_t n_samples() const override { return n_incl; }
    size_t n_file_samples() const override { return N; }
    string describe() const override { return "BGEN"; }
    std::unique_ptr<ThreadCtx, void (*)(ThreadCtx*)> make_ctx() const override {
        BgenCtx* c = new BgenCtx; c->dz = libdeflate_alloc_decompressor();
        return {reinterpret_cast<ThreadCtx*>(c), [](ThreadCtx* p) { delete reinterpret_cast<BgenCtx*>(p); }};
    }
    void read_header();
    void decode(size_t j, Var& v, ThreadCtx* ctx) const override { decode_impl(j, v, ctx, false, false); }
    void decode_k(size_t j, Var& v, ThreadCtx* ctx) const override { decode_impl(j, v, ctx, true, false); }
    void decode_plain(size_t j, Var& v, ThreadCtx* ctx) const override { decode_impl(j, v, ctx, false, true); }
    void decode_impl(size_t j, Var& v, ThreadCtx* ctx, bool k_only, bool plain) const;
};

// Reads and checks the header, the flags and the sample identifiers stored in the file.
void BgenSource::read_header() {
    struct stat sb;
    if (fstat(fd, &sb) != 0) die("cannot stat BGEN file '" + fn + "'");
    fsize = (uint64_t)sb.st_size;
    if (fsize < 24) die("This is not a BGEN file: '" + fn + "' (file too short)");
    uint8_t b[24];
    pread_all(fd, b, 24, 0, fn);
    uint32_t LH;
    memcpy(&first_off, b, 4); memcpy(&LH, b + 4, 4); memcpy(&M, b + 8, 4); memcpy(&N, b + 12, 4);
    if (memcmp(b + 16, "bgen", 4) != 0 && memcmp(b + 16, "\0\0\0\0", 4) != 0) die("This is not a BGEN file: '" + fn + "'");
    if (LH < 20 || uint64_t(4) + LH > fsize || LH > first_off) die("BGEN file '" + fn + "' has an invalid header length " + std::to_string(LH));
    if (uint64_t(first_off) + 4 > fsize) die("BGEN file '" + fn + "' has an invalid first-variant offset");
    pread_all(fd, &flags, 4, 4 + LH - 4, fn);
    if (((flags >> 2) & 0xF) != 2) die("BGEN file '" + fn + "' must use layout 2 (BGEN v1.2/v1.3)");
    if ((flags & 3) == 3) die("BGEN file '" + fn + "' has an unknown compression type");
    if (flags >> 31) {
        uint32_t LS, NS;
        if (uint64_t(4) + LH + 8 > uint64_t(first_off) + 4) die("BGEN file '" + fn + "': sample block outside header area");
        pread_all(fd, &LS, 4, 4 + LH, fn);
        pread_all(fd, &NS, 4, 4 + LH + 4, fn);
        if (LS < 8 || uint64_t(LH) + LS > first_off) die("BGEN file '" + fn + "' has an invalid sample block length");
        if (NS != N) die("BGEN file '" + fn + "': sample block lists " + std::to_string(NS) + " samples, header " + std::to_string(N));
        vector<char> s(LS);
        pread_all(fd, s.data(), LS, 4 + LH, fn);
        size_t p = 8;
        for (uint32_t i = 0; i < N; i++) {
            if (p + 2 > LS) die("BGEN file '" + fn + "': truncated sample identifier block");
            uint16_t L; memcpy(&L, &s[p], 2);
            if (p + 2 + L > LS) die("BGEN file '" + fn + "': truncated sample identifier block");
            ids.emplace_back(&s[p + 2], L); p += 2 + L;
        }
    }
}

// A read position inside one buffer that stops the run when it would pass the end.
struct Cur {
    const uint8_t* p; const uint8_t* e; const char* what; const string* rs;
    void need(size_t n) const { if ((size_t)(e - p) < n) die(string("corrupt BGEN variant block (") + what + ") for SNP '" + *rs + "'"); }
    uint16_t u16() { need(2); uint16_t v; memcpy(&v, p, 2); p += 2; return v; }
    uint32_t u32() { need(4); uint32_t v; memcpy(&v, p, 4); p += 4; return v; }
    void skip(size_t n) { need(n); p += n; }
};

// Decodes one SNP: reads its block, decompresses the genotypes and converts the probabilities to numerators.
void BgenSource::decode_impl(size_t j, Var& v, ThreadCtx* tctx, bool k_only, bool plain) const {
    BgenCtx& c = *reinterpret_cast<BgenCtx*>(tctx);
    const Snp& s = (*snps)[j];
    if (s.off < 0 || s.size <= 0 || uint64_t(s.off) + uint64_t(s.size) > fsize)
        die("variant block of SNP '" + s.rsid + "' lies outside BGEN file '" + fn + "' (truncated file or stale .bgi index)");
    const double tp0 = g_prof ? now_s() : 0;
    c.raw.resize(s.size);
    pread_all(fd, c.raw.data(), s.size, s.off, fn);
    // Skip the identifiers and check that the SNP has two alleles.
    Cur q{c.raw.data(), c.raw.data() + c.raw.size(), "header", &s.rsid};
    q.skip(q.u16()); q.skip(q.u16()); q.skip(q.u16()); q.skip(4);
    uint16_t K = q.u16();
    if (K != 2) die("SNP '" + s.rsid + "' is not biallelic");
    for (int a = 0; a < K; a++) q.skip(q.u32());
    uint32_t C = q.u32();
    q.what = "genotype block";
    // Decompress the genotype block when the file uses zlib or zstd.
    const uint8_t* d; size_t D;
    if ((flags & 3) == 0) { q.need(C); d = q.p; D = C; }
    else {
        if (C < 4) die("corrupt BGEN variant block for SNP '" + s.rsid + "'");
        D = q.u32(); q.need(C - 4);
        if (D > (size_t(1) << 34)) die("corrupt BGEN variant block for SNP '" + s.rsid + "'");
        c.unz.resize(D);
        if ((flags & 3) == 1) {
            size_t got;
            if (libdeflate_zlib_decompress(c.dz, q.p, C - 4, c.unz.data(), D, &got) != LIBDEFLATE_SUCCESS || got != D)
                die("zlib error for SNP '" + s.rsid + "' in BGEN file '" + fn + "'");
        } else {
            size_t r = ZSTD_decompress(c.unz.data(), D, q.p, C - 4);
            if (ZSTD_isError(r) || r != D) die("zstd error for SNP '" + s.rsid + "' in BGEN file '" + fn + "'");
        }
        d = c.unz.data();
    }
    const double tp1 = g_prof ? now_s() : 0;
    // Check the genotype block's own header: sample count, alleles, ploidy and bit depth.
    if (D < 10 + size_t(N)) die("corrupt BGEN genotype block for SNP '" + s.rsid + "'");
    uint32_t n32; memcpy(&n32, d, 4);
    uint16_t k2; memcpy(&k2, d + 4, 2);
    if (n32 != N) die("sample count mismatch in SNP '" + s.rsid + "'");
    if (k2 != 2) die("SNP '" + s.rsid + "' is not biallelic");
    if (d[6] != 2 || d[7] != 2) die("SNP '" + s.rsid + "': only diploid samples are supported");
    const uint8_t* ploidy = d + 8;
    const uint8_t phased = d[8 + N], B = d[9 + N];
    const uint8_t* pr = d + 10 + N;
    if (B == 0 || B > 32) die("SNP '" + s.rsid + "': invalid probability bit depth");
    if (B > 23) die("SNP '" + s.rsid + "': probability bit depth > 23 not supported");
    const size_t nbytes = (2 * size_t(N) * B + 7) / 8;
    if (D < 10 + size_t(N) + nbytes) die("corrupt BGEN genotype block for SNP '" + s.rsid + "' (probabilities truncated)");
    const uint32_t den = (uint32_t(1) << B) - 1;
    const int32_t twice = int32_t(2 * den);
    const int32_t ca = phased ? 1 : 2;

    const size_t n = n_incl;
    const bool all = incl.empty();
    // 8-bit data is decoded for every file sample at once, and a few excluded samples are dropped afterwards.
    const bool whole = B == 8 && (all || (!excl.empty() && !plain));
    v.k.resize(whole ? N : n); v.miss.resize(whole ? N : n);
    int32_t* kk = v.k.data(); uint8_t* mm = v.miss.data();
    const uint32_t* inc = incl.data();
    // A second decode needs only the numerators.
    if (k_only && (B == 8 || B == 16)) {
        if (whole) {
            emit8_pick().konly(pr, ploidy, N, twice, ca, kk);
            if (!all) { drop_excluded(kk, excl, N); v.k.resize(n); }
        } else if (B == 8)
            for (size_t o = 0; o < n; o++) {
                const size_t i = inc[o];
                kk[o] = (ploidy[i] >> 7) ? 0 : twice - ca * int32_t(pr[2 * i]) - int32_t(pr[2 * i + 1]);
            }
        else
            for (size_t o = 0; o < n; o++) {
                const size_t i = all ? o : inc[o];
                uint16_t a16, b16; memcpy(&a16, pr + 4 * i, 2); memcpy(&b16, pr + 4 * i + 2, 2);
                kk[o] = (ploidy[i] >> 7) ? 0 : twice - ca * int32_t(a16) - int32_t(b16);
            }
        v.den = den; v.bits = B;
        if (g_prof) {
#pragma omp atomic
            g_prof_inflate += tp1 - tp0;
        }
        return;
    }
    uint32_t bad = 0;
    // Posterior genotype variance of one sample in den^2 units, the input of IMPUTE's info score.
    const int64_t D64 = (int64_t)den;
    auto post_var = [&](int64_t a, int64_t b, int64_t x) {
        return ca == 1 ? a * (D64 - a) + b * (D64 - b) : D64 * (4 * D64 - 4 * a - 3 * b) - x * x;
    };
    double pv = 0;
    if (B == 8) {
        const int32_t dd = (int32_t)den;
        if (whole) {
            Emit8 r = (plain ? emit8_scalar : emit8_pick().full)(pr, ploidy, N, twice, ca, dd, kk, mm);
            // Take the excluded samples out of the sums, then out of k and miss.
            if (!all) {
                Emit8 x{0, 0, 0, 0, 0, 0, 0};
                for (uint32_t e : excl) emit8_range(pr, ploidy, e, size_t(e) + 1, twice, ca, dd, kk, mm, x);
                r.sx -= x.sx; r.sxx -= x.sxx; r.pv -= x.pv; r.nm -= x.nm; r.c0 -= x.c0; r.c2 -= x.c2; r.bad -= x.bad;
                drop_excluded(kk, excl, N); drop_excluded(mm, excl, N);
                v.k.resize(n); v.miss.resize(n);
            }
            bad = r.bad;
            v.sx = r.sx; v.sxx = r.sxx; v.n_miss = r.nm; v.c0 = r.c0; v.c2 = r.c2; v.sums_done = true;
            pv = double(r.pv);
        } else {
            int64_t pv8 = 0;
            for (size_t o = 0; o < n; o++) {
                size_t i = inc[o];
                int32_t a = pr[2 * i], b = pr[2 * i + 1];
                uint8_t mi = ploidy[i] >> 7;
                kk[o] = mi ? 0 : twice - ca * a - b;
                mm[o] = mi;
                if (!mi) pv8 += post_var(a, b, kk[o]);
                bad |= mi ? 0u : (uint32_t)(((a != 0) & (a != dd)) | ((b != 0) & (b != dd)));
            }
            pv = double(pv8);
        }
    } else if (B == 16) {
        const int32_t dd = (int32_t)den;
        int64_t pv16 = 0;
        for (size_t o = 0; o < n; o++) {
            size_t i = all ? o : inc[o];
            uint16_t a16, b16; memcpy(&a16, pr + 4 * i, 2); memcpy(&b16, pr + 4 * i + 2, 2);
            int32_t a = a16, b = b16;
            uint8_t mi = ploidy[i] >> 7;
            kk[o] = mi ? 0 : twice - ca * a - b;
            mm[o] = mi;
            if (!mi) pv16 += post_var(a, b, kk[o]);
            bad |= mi ? 0u : (uint32_t)(((a != 0) & (a != dd)) | ((b != 0) & (b != dd)));
        }
        pv = double(pv16);
    } else {
        // Other bit depths are read value by value from the bit stream.
        const uint64_t mask = (uint64_t(1) << B) - 1;
        auto rd = [&](uint64_t bit) {
            uint64_t w = 0; size_t by = bit / 8;
            memcpy(&w, pr + by, std::min<size_t>(8, nbytes - by));
            return int32_t((w >> (bit % 8)) & mask);
        };
        for (size_t o = 0; o < n; o++) {
            size_t i = all ? o : inc[o];
            int32_t a = rd(uint64_t(2 * i) * B), b = rd(uint64_t(2 * i + 1) * B);
            uint8_t mi = ploidy[i] >> 7;
            kk[o] = mi ? 0 : twice - ca * a - b;
            mm[o] = mi;
            if (!mi) pv += double(post_var(a, b, kk[o]));
            bad |= mi ? 0u : (uint32_t)(((a != 0) & (a != (int32_t)den)) | ((b != 0) & (b != (int32_t)den)));
        }
    }
    v.pv = pv; v.pv_known = true;
    if (!whole) v.sums_done = false;
    v.den = den; v.bits = B; v.hard = (bad == 0);
    const double tp2 = g_prof ? now_s() : 0;
    finish_var(v);
    if (g_prof) {
        const double tp3 = now_s();
#pragma omp atomic
        g_prof_inflate += tp1 - tp0;
#pragma omp atomic
        g_prof_emit += tp2 - tp1;
#pragma omp atomic
        g_prof_finish += tp3 - tp2;
    }
}

// Looks up every Z-file SNP in the bgenix index and stores its block's offset and size.
static void match_bgi(const string& bgi, const string& bgen, const string& zfn, vector<Snp>& snps) {
    sqlite3* db = nullptr;
    sqlite3_stmt* st = nullptr;
    const char* q = "SELECT file_start_position, size_in_bytes FROM Variant WHERE chromosome=?1 AND position=?2 AND rsid=?3 AND allele1=?4 AND allele2=?5";
    // Open the index without file locks where that works, since locks fail on some cluster file systems.
    for (const char* vfs : {"unix-none", (const char*)nullptr}) {
        if (sqlite3_open_v2(bgi.c_str(), &db, SQLITE_OPEN_READONLY, vfs) == SQLITE_OK && sqlite3_prepare_v2(db, q, -1, &st, nullptr) == SQLITE_OK) break;
        const string why = db ? sqlite3_errmsg(db) : "out of memory";
        sqlite3_close(db); db = nullptr; st = nullptr;
        if (!vfs) die("cannot read BGI file '" + bgi + "' as a bgenix index (" + why + ")");
    }
    bool bad = false;
    for (auto& s : snps) {
        sqlite3_reset(st);
        sqlite3_bind_text(st, 1, s.chrom.c_str(), -1, SQLITE_STATIC);
        sqlite3_bind_int64(st, 2, s.pos);
        sqlite3_bind_text(st, 3, s.rsid.c_str(), -1, SQLITE_STATIC);
        sqlite3_bind_text(st, 4, s.a1.c_str(), -1, SQLITE_STATIC);
        sqlite3_bind_text(st, 5, s.a2.c_str(), -1, SQLITE_STATIC);
        const int rc = sqlite3_step(st);
        if (rc == SQLITE_ROW) { s.off = sqlite3_column_int64(st, 0); s.size = sqlite3_column_int64(st, 1); }
        else if (rc != SQLITE_DONE) die("error reading BGI file '" + bgi + "': " + sqlite3_errmsg(db));
        else { fprintf(stderr, "Error : SNP with rsID '%s' in file '%s' could not be matched with SNP in BGEN file '%s'!\n", s.rsid.c_str(), zfn.c_str(), bgen.c_str()); bad = true; }
    }
    sqlite3_finalize(st); sqlite3_close(db);
    if (bad) { fputc('\n', stderr); exit(1); }
}

// Opens the BGEN file, selects the samples and matches the SNPs.
std::unique_ptr<Source> open_bgen(const std::map<string, string>& c, const string& master, int line,
                                  vector<Snp>& snps, size_t n_samples) {
    auto get = [&](const string& k) -> string { auto it = c.find(k); return it == c.end() ? "" : it->second; };
    auto src = std::make_unique<BgenSource>();
    src->fn = get("bgen");
    string bgi = get("bgi").empty() ? src->fn + ".bgi" : get("bgi");
    info("BGEN file", src->fn); info("BGEN BGI file", bgi);
    src->fd = open(src->fn.c_str(), O_RDONLY);
    if (src->fd < 0) die("cannot open BGEN file '" + src->fn + "'");
    src->read_header();
    src->n_incl = src->N;
    if (!get("incl").empty()) {
        vector<string> ids = !get("sample").empty() ? read_id_file_first_col(get("sample"), 2) : src->ids;
        if (ids.size() != src->N) die("sample identifiers do not match number of samples in BGEN file '" + src->fn + "'");
        std::unordered_map<string, int> want;
        for (auto& s : read_id_file_first_col(get("incl"), 0)) want[s] = 1;
        for (uint32_t i = 0; i < src->N; i++) if (want.count(ids[i])) src->incl.push_back(i);
        src->n_incl = src->incl.size();
        if (src->n_incl != n_samples) die("Master file '" + master + "': " + std::to_string(n_samples) + " samples specified in column 'n_samples' but " + std::to_string(src->n_incl) + " samples included via file '" + get("incl") + "'");
        if (src->n_incl == src->N) src->incl.clear();
        else if ((src->N - src->n_incl) * 8 <= src->N) {
            // List the excluded samples when they are at most an eighth of the file.
            size_t t = 0;
            for (uint32_t i = 0; i < src->N; i++) {
                if (t < src->incl.size() && src->incl[t] == i) t++;
                else src->excl.push_back(i);
            }
        }
    } else if (n_samples != src->N) {
        die("Master file '" + master + "' is missing an entry in line " + std::to_string(line) + " column 'incl', because " + std::to_string(n_samples) +
            " samples are specified in the master file but BGEN file includes " + std::to_string(src->N) + " samples!");
    }
    match_bgi(bgi, src->fn, get("z"), snps);
    src->snps = &snps;
    return src;
}
