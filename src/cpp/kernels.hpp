#pragma once

// Matrix-vector kernels: y[r] = sum_b scale_w(r, b) * scale_x(b) * dot(codes, int8 activations)
// for rows r in [r0, r1). Each kernel writes only its own rows, so callers may split rows
// across threads freely.

#include "formats.hpp"

#include <cstddef>
#include <string>
#include <vector>

namespace tern {

void gemv_tq2_scalar(const Tq2Matrix& m, const ActQ8K& x, float* y, size_t r0, size_t r1);
void gemv_tq1_scalar(const Tq1Matrix& m, const ActQ8K& x, float* y, size_t r0, size_t r1);
void gemv_bitcos_scalar(const BitcosMatrix& m, const ActQ8K& x, float* y, size_t r0, size_t r1);
void gemv_q4_0_scalar(const Q40Matrix& m, const ActQ8_0& x, float* y, size_t r0, size_t r1);

bool have_neon();
bool have_avx2();

#if defined(__ARM_NEON) && defined(__ARM_FEATURE_DOTPROD)
#define TERN_HAVE_NEON 1
void gemv_tq2_neon(const Tq2Matrix& m, const ActQ8K& x, float* y, size_t r0, size_t r1);
void gemv_tq1_neon(const Tq1Matrix& m, const ActQ8K& x, float* y, size_t r0, size_t r1);
// Sign scatter by per-lane rank: a 2 KB rank table plus a two-register TBL.
void gemv_bitcos_neon(const BitcosMatrix& m, const ActQ8K& x, float* y, size_t r0, size_t r1);
// Sign scatter by a software bit-deposit table (64 KB, one lookup per presence byte).
void gemv_bitcos_neon_pdeplut(const BitcosMatrix& m, const ActQ8K& x, float* y, size_t r0,
                              size_t r1);
// No scatter at all: gather the activations of present weights next to their compacted signs.
void gemv_bitcos_neon_gather(const BitcosMatrix& m, const ActQ8K& x, float* y, size_t r0,
                             size_t r1);
void gemv_q4_0_neon(const Q40Matrix& m, const ActQ8_0& x, float* y, size_t r0, size_t r1);
#endif

#if defined(__AVX2__) && defined(__BMI2__)
#define TERN_HAVE_AVX2 1
void gemv_tq2_avx2(const Tq2Matrix& m, const ActQ8K& x, float* y, size_t r0, size_t r1);
void gemv_tq1_avx2(const Tq1Matrix& m, const ActQ8K& x, float* y, size_t r0, size_t r1);
// Uses the hardware pdep instruction, as the paper's AVX2 kernel does.
void gemv_bitcos_avx2(const BitcosMatrix& m, const ActQ8K& x, float* y, size_t r0, size_t r1);
void gemv_q4_0_avx2(const Q40Matrix& m, const ActQ8_0& x, float* y, size_t r0, size_t r1);
#endif

// Tables shared by the bit-scatter kernels (built once, tested directly).
struct ScatterTables {
    uint8_t rank[256][8];       // rank[p][i] = popcount(p & ((1 << i) - 1))
    uint8_t pdep[256][256];     // pdep[p][s] = bit deposit of s into the set bits of p
    uint8_t pos[256][8];        // pos[p][k] = index of the k-th set bit of p, 0x80 if none
};
const ScatterTables& scatter_tables();

}  // namespace tern
