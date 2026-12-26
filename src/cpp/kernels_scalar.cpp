// Scalar reference kernels. They decode one weight at a time from the stored bytes, so they
// also check the layouts. SIMD kernels must match them bit for bit (ternary formats).

#include "kernels.hpp"

namespace tern {

bool have_neon() {
#if defined(TERN_HAVE_NEON)
    return true;
#else
    return false;
#endif
}

bool have_avx2() {
#if defined(TERN_HAVE_AVX2)
    return true;
#else
    return false;
#endif
}

static ScatterTables build_tables() {
    ScatterTables t{};
    for (unsigned p = 0; p < 256; ++p) {
        for (unsigned i = 0; i < 8; ++i) {
            t.rank[p][i] = static_cast<uint8_t>(__builtin_popcount(p & ((1u << i) - 1u)));
        }
        unsigned k = 0;
        for (unsigned i = 0; i < 8; ++i) {
            t.pos[p][i] = 0x80;
        }
        for (unsigned i = 0; i < 8; ++i) {
            if ((p >> i) & 1u) {
                t.pos[p][k++] = static_cast<uint8_t>(i);
            }
        }
        for (unsigned s = 0; s < 256; ++s) {
            unsigned out = 0;
            unsigned k = 0;
            for (unsigned i = 0; i < 8; ++i) {
                if ((p >> i) & 1u) {
                    out |= ((s >> k) & 1u) << i;
                    ++k;
                }
            }
            t.pdep[p][s] = static_cast<uint8_t>(out);
        }
    }
    return t;
}

const ScatterTables& scatter_tables() {
    static const ScatterTables tables = build_tables();
    return tables;
}

void gemv_tq2_scalar(const Tq2Matrix& m, const ActQ8K& x, float* y, size_t r0, size_t r1) {
    const size_t nb = m.cols / kQK;
    for (size_t r = r0; r < r1; ++r) {
        float sum = 0.0f;
        for (size_t b = 0; b < nb; ++b) {
            const uint8_t* blk = m.data.data() + (r * nb + b) * kTq2Bytes;
            const int8_t* xq = x.q.data() + b * kQK;
            int32_t isum = 0;
            for (size_t h = 0; h < 2; ++h) {
                for (size_t n = 0; n < 4; ++n) {
                    for (size_t j = 0; j < 32; ++j) {
                        const int w = ((blk[h * 32 + j] >> (2 * n)) & 3) - 1;
                        isum += w * xq[h * 128 + n * 32 + j];
                    }
                }
            }
            sum += block_term(fp16_to_fp32(load_u16(blk + 64)), x.d[b], isum);
        }
        y[r] = sum;
    }
}

void gemv_tq1_scalar(const Tq1Matrix& m, const ActQ8K& x, float* y, size_t r0, size_t r1) {
    const size_t nb = m.cols / kQK;
    for (size_t r = r0; r < r1; ++r) {
        float sum = 0.0f;
        for (size_t b = 0; b < nb; ++b) {
            const uint8_t* blk = m.data.data() + (r * nb + b) * kTq1Bytes;
            const int8_t* xq = x.q.data() + b * kQK;
            int32_t isum = 0;
            for (size_t j = 0; j < 32; ++j) {
                for (int k = 0; k < 5; ++k) {
                    isum += (tq1_trit(blk[j], k) - 1) * xq[static_cast<size_t>(k) * 32 + j];
                }
            }
            for (size_t j = 0; j < 16; ++j) {
                for (int k = 0; k < 5; ++k) {
                    isum += (tq1_trit(blk[32 + j], k) - 1) *
                            xq[160 + static_cast<size_t>(k) * 16 + j];
                }
            }
            for (size_t j = 0; j < 4; ++j) {
                for (int k = 0; k < 4; ++k) {
                    isum += (tq1_trit(blk[48 + j], k) - 1) *
                            xq[240 + static_cast<size_t>(k) * 4 + j];
                }
            }
            sum += block_term(fp16_to_fp32(load_u16(blk + 52)), x.d[b], isum);
        }
        y[r] = sum;
    }
}

void gemv_bitcos_scalar(const BitcosMatrix& m, const ActQ8K& x, float* y, size_t r0, size_t r1) {
    const size_t nb = m.cols / kQK;
    for (size_t r = r0; r < r1; ++r) {
        const uint8_t* row = m.data.data() + m.row_offset[r];
        const uint8_t* bitmap = row + nb * 2;
        const uint8_t* signs = bitmap + nb * kBitmapBytes;
        size_t cursor = 0;
        float sum = 0.0f;
        for (size_t b = 0; b < nb; ++b) {
            const uint8_t* bm = bitmap + b * kBitmapBytes;
            const int8_t* xq = x.q.data() + b * kQK;
            int32_t isum = 0;
            for (size_t i = 0; i < kQK; ++i) {
                if ((bm[i / 8] >> (i % 8)) & 1u) {
                    const bool neg = (signs[cursor / 8] >> (cursor % 8)) & 1u;
                    isum += neg ? -xq[i] : xq[i];
                    ++cursor;
                }
            }
            sum += block_term(fp16_to_fp32(load_u16(row + b * 2)), x.d[b], isum);
        }
        y[r] = sum;
    }
}

void gemv_q4_0_scalar(const Q40Matrix& m, const ActQ8_0& x, float* y, size_t r0, size_t r1) {
    const size_t nb = m.cols / kQ40;
    for (size_t r = r0; r < r1; ++r) {
        float sum = 0.0f;
        for (size_t b = 0; b < nb; ++b) {
            const uint8_t* blk = m.data.data() + (r * nb + b) * kQ40Bytes;
            const int8_t* xq = x.q.data() + b * kQ40;
            int32_t isum = 0;
            for (size_t j = 0; j < 16; ++j) {
                isum += ((blk[2 + j] & 0x0F) - 8) * xq[j];
                isum += ((blk[2 + j] >> 4) - 8) * xq[j + 16];
            }
            sum += block_term(fp16_to_fp32(load_u16(blk)), x.d[b], isum);
        }
        y[r] = sum;
    }
}

}  // namespace tern
