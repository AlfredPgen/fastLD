// The CPU's features, read with CPUID directly (and XGETBV: the OS must save the AVX / AVX-512 registers).
// __builtin_cpu_supports and target_clones rely on the runtime library's CPU table: Zig's compiler-rt leaves it empty
// (__cpu_indicator_init is a stub), so a Zig/clang build saw no AVX2 or AVX-512 anywhere and ran the scalar kernels.
#pragma once
#include <cpuid.h>

namespace ldk {

struct Cpu {
    bool avx2 = false;        // AVX2 with the YMM state saved by the OS
    bool avx512f = false, avx512bw = false, avx512vnni = false, avx512vpopcntdq = false;   // with the ZMM state saved
    bool v4 = false;          // x86-64-v4: AVX-512 F/BW/CD/DQ/VL and the x86-64-v3 set (AVX2, BMI1/2, F16C, FMA, LZCNT, MOVBE)
};

static inline const Cpu& cpu() {
    static const Cpu c = [] {
        Cpu r;
        unsigned a = 0, b = 0, cx = 0, d = 0;
        if (!__get_cpuid(1, &a, &b, &cx, &d)) return r;
        const bool fma = cx & (1u << 12), movbe = cx & (1u << 22), osxsave = cx & (1u << 27), avx = cx & (1u << 28),
                   f16c = cx & (1u << 29);
        if (!(osxsave && avx)) return r;
        unsigned lo = 0, hi = 0;
        __asm__ volatile("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
        const bool ymm = (lo & 0x6) == 0x6;                 // XMM and YMM state
        const bool zmm = ymm && (lo & 0xe0) == 0xe0;        // and the opmask, ZMM_Hi256 and Hi16_ZMM state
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
        return r;
    }();
    return c;
}

}  // namespace ldk
