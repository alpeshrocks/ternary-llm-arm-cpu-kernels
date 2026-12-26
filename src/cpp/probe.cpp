// Instruction-count probes. This file is compiled on its own to an object file and never
// linked: it includes the kernel sources so each probe wraps exactly the block function the
// benchmark uses, and `ternkern icount` counts the instructions in its disassembly.

#include "kernels_avx2.cpp"
#include "kernels_neon.cpp"

namespace tern {

#if defined(TERN_HAVE_NEON)
extern "C" __attribute__((noinline, used)) int32_t tern_probe_tq2_neon(const uint8_t* b, const int8_t* x) {
    return tq2_block(b, x);
}
extern "C" __attribute__((noinline, used)) int32_t tern_probe_tq1_neon(const uint8_t* b, const int8_t* x) {
    return tq1_block(b, x);
}
extern "C" __attribute__((noinline, used)) int32_t tern_probe_bitcos_neon(const uint8_t* bm, const uint8_t* s,
                                                                         size_t* cur, const int8_t* x) {
    return bitcos_block<false>(bm, s, *cur, x, scatter_tables());
}
extern "C" __attribute__((noinline, used)) int32_t tern_probe_bitcos_neon_pdeplut(const uint8_t* bm,
                                                                                 const uint8_t* s,
                                                                                 size_t* cur,
                                                                                 const int8_t* x) {
    return bitcos_block<true>(bm, s, *cur, x, scatter_tables());
}
extern "C" __attribute__((noinline, used)) int32_t tern_probe_bitcos_neon_gather(const uint8_t* bm,
                                                                                const uint8_t* s,
                                                                                size_t* cur,
                                                                                const int8_t* x) {
    return bitcos_gather_block(bm, s, *cur, x, scatter_tables());
}
#endif

#if defined(TERN_HAVE_AVX2)
extern "C" __attribute__((noinline, used)) int32_t tern_probe_tq2_avx2(const uint8_t* b, const int8_t* x) {
    return tq2_block(b, x);
}
extern "C" __attribute__((noinline, used)) int32_t tern_probe_tq1_avx2(const uint8_t* b, const int8_t* x) {
    return tq1_block(b, x);
}
extern "C" __attribute__((noinline, used)) int32_t tern_probe_bitcos_avx2(const uint8_t* bm, const uint8_t* s,
                                                                         size_t* cur, const int8_t* x) {
    return bitcos_block(bm, s, *cur, x);
}
#endif

}  // namespace tern
