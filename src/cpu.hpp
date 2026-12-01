// CPU features and L2 cache size read with CPUID and XGETBV, because
// Zig's runtime leaves the compiler's own CPU table empty.
#pragma once
#include <cpuid.h>
#include <cstddef>

namespace ldk {

// What both the CPU and the operating system support, and the core's L2 cache size in bytes.
struct Cpu {
    bool avx2 = false;
    bool avxvnni = false;
    bool avx512f = false, avx512bw = false, avx512vnni = false, avx512vpopcntdq = false;
    bool v4 = false;
    size_t l2 = size_t(1) << 20;
};

// Returns the features, read on the first call.
static inline const Cpu& cpu() {
    static const Cpu c = [] {
        Cpu r;
        unsigned a = 0, b = 0, cx = 0, d = 0;
        if (__get_cpuid(0x80000006, &a, &b, &cx, &d) && (cx >> 16) >= 128 && (cx >> 16) <= 65536) r.l2 = size_t(cx >> 16) << 10;
        if (!__get_cpuid(1, &a, &b, &cx, &d)) return r;
        const bool fma = cx & (1u << 12), movbe = cx & (1u << 22), osxsave = cx & (1u << 27), avx = cx & (1u << 28),
                   f16c = cx & (1u << 29);
        if (!(osxsave && avx)) return r;
        unsigned lo = 0, hi = 0;
        __asm__ volatile("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
        const bool ymm = (lo & 0x6) == 0x6;
        const bool zmm = ymm && (lo & 0xe0) == 0xe0;
        if (!ymm || !__get_cpuid_count(7, 0, &a, &b, &cx, &d)) return r;
        const bool bmi1 = b & (1u << 3), bmi2 = b & (1u << 8);
        r.avx2 = b & (1u << 5);
        if (zmm) {
            r.avx512f = b & (1u << 16);
            const bool dq = b & (1u << 17), cd = b & (1u << 28), vl = b & (1u << 31);
            r.avx512bw = r.avx512f && (b & (1u << 30));
            r.avx512vnni = r.avx512f && (cx & (1u << 11));
            r.avx512vpopcntdq = r.avx512f && (cx & (1u << 14));
            unsigned a8 = 0, b8 = 0, c8 = 0, d8 = 0;
            const bool lzcnt = __get_cpuid(0x80000001, &a8, &b8, &c8, &d8) && (c8 & (1u << 5));
            r.v4 = r.avx512bw && dq && cd && vl && r.avx2 && bmi1 && bmi2 && f16c && fma && lzcnt && movbe;
        }
        unsigned a1 = 0, b1 = 0, c1 = 0, d1 = 0;
        if (r.avx2 && a >= 1 && __get_cpuid_count(7, 1, &a1, &b1, &c1, &d1)) r.avxvnni = a1 & (1u << 4);
        return r;
    }();
    return c;
}

}
