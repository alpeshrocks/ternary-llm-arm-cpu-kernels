#include "formats.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <stdexcept>

namespace tern {

size_t TernaryMatrix::nnz() const {
    size_t n = 0;
    for (int8_t v : w) {
        n += (v != 0) ? 1 : 0;
    }
    return n;
}

double TernaryMatrix::zero_density() const {
    if (w.empty()) {
        return 0.0;
    }
    return 1.0 - static_cast<double>(nnz()) / static_cast<double>(w.size());
}

static void check_shape(size_t rows, size_t cols) {
    if (rows == 0 || cols == 0 || cols % kQK != 0) {
        throw std::invalid_argument("cols must be a positive multiple of 256 and rows positive");
    }
}

TernaryMatrix random_ternary(size_t rows, size_t cols, double density, uint64_t seed) {
    check_shape(rows, cols);
    if (density < 0.0 || density > 1.0) {
        throw std::invalid_argument("density must be in [0, 1]");
    }
    TernaryMatrix m;
    m.rows = rows;
    m.cols = cols;
    m.w.resize(rows * cols);
    m.scale.resize(rows * (cols / kQK));
    Rng rng(seed);
    for (auto& v : m.w) {
        const double u = rng.uniform();
        if (u < density) {
            v = 0;
        } else {
            v = (rng.next() & 1u) ? int8_t{1} : int8_t{-1};
        }
    }
    for (auto& s : m.scale) {
        s = static_cast<float>(0.01 + 0.04 * rng.uniform());
    }
    return m;
}

std::vector<float> random_activations(size_t n, uint64_t seed) {
    std::vector<float> x(n);
    Rng rng(seed);
    for (auto& v : x) {
        // Sum of uniforms: roughly normal, bounded, deterministic.
        double s = 0.0;
        for (int i = 0; i < 4; ++i) {
            s += rng.uniform();
        }
        v = static_cast<float>((s - 2.0) * 1.7);
    }
    return x;
}

template <size_t B, typename Act>
static void quantize_blocks(const std::vector<float>& x, Act& a) {
    if (x.size() % B != 0) {
        throw std::invalid_argument("activation length must be a multiple of the block size");
    }
    a.n = x.size();
    a.q.resize(x.size());
    a.d.resize(x.size() / B);
    for (size_t b = 0; b < x.size() / B; ++b) {
        float amax = 0.0f;
        for (size_t j = 0; j < B; ++j) {
            amax = std::max(amax, std::fabs(x[b * B + j]));
        }
        const float d = amax / 127.0f;
        const float id = (d != 0.0f) ? 1.0f / d : 0.0f;
        a.d[b] = d;
        for (size_t j = 0; j < B; ++j) {
            const long q = std::lround(x[b * B + j] * id);
            a.q[b * B + j] = static_cast<int8_t>(std::clamp<long>(q, -127, 127));
        }
    }
}

ActQ8K quantize_act_q8k(const std::vector<float>& x) {
    ActQ8K a;
    quantize_blocks<kQK>(x, a);
    a.bsum.resize(a.d.size());
    for (size_t b = 0; b < a.d.size(); ++b) {
        int32_t s = 0;
        for (size_t j = 0; j < kQK; ++j) {
            s += a.q[b * kQK + j];
        }
        a.bsum[b] = s;
    }
    return a;
}

ActQ8_0 quantize_act_q8_0(const std::vector<float>& x) {
    ActQ8_0 a;
    quantize_blocks<kQ40>(x, a);
    return a;
}

// ---------------------------------------------------------------- TQ2

Tq2Matrix encode_tq2(const TernaryMatrix& m) {
    check_shape(m.rows, m.cols);
    const size_t nb = m.cols / kQK;
    Tq2Matrix out;
    out.rows = m.rows;
    out.cols = m.cols;
    out.data.resize(m.rows * nb * kTq2Bytes);
    for (size_t r = 0; r < m.rows; ++r) {
        for (size_t b = 0; b < nb; ++b) {
            uint8_t* blk = out.data.data() + (r * nb + b) * kTq2Bytes;
            const int8_t* w = m.w.data() + r * m.cols + b * kQK;
            for (size_t h = 0; h < 2; ++h) {
                for (size_t j = 0; j < 32; ++j) {
                    uint8_t byte = 0;
                    for (size_t n = 0; n < 4; ++n) {
                        const auto q = static_cast<uint8_t>(w[h * 128 + n * 32 + j] + 1);
                        byte = static_cast<uint8_t>(byte | (q << (2 * n)));
                    }
                    blk[h * 32 + j] = byte;
                }
            }
            const uint16_t d = fp32_to_fp16(m.scale[r * nb + b]);
            std::memcpy(blk + 64, &d, 2);
        }
    }
    return out;
}

std::vector<int8_t> decode_tq2(const Tq2Matrix& m) {
    const size_t nb = m.cols / kQK;
    std::vector<int8_t> w(m.rows * m.cols);
    for (size_t r = 0; r < m.rows; ++r) {
        for (size_t b = 0; b < nb; ++b) {
            const uint8_t* blk = m.data.data() + (r * nb + b) * kTq2Bytes;
            for (size_t h = 0; h < 2; ++h) {
                for (size_t n = 0; n < 4; ++n) {
                    for (size_t j = 0; j < 32; ++j) {
                        const int q = (blk[h * 32 + j] >> (2 * n)) & 3;
                        w[r * m.cols + b * kQK + h * 128 + n * 32 + j] = static_cast<int8_t>(q - 1);
                    }
                }
            }
        }
    }
    return w;
}

// ---------------------------------------------------------------- TQ1

uint8_t tq1_pack5(const int8_t* trits, int count) {
    // Trits are in {0, 1, 2}; the first is the most significant. A 4-trit byte is padded
    // with a zero trit so all bytes decode the same way.
    unsigned v = 0;
    for (int i = 0; i < 5; ++i) {
        v = v * 3 + (i < count ? static_cast<unsigned>(trits[i]) : 0u);
    }
    return static_cast<uint8_t>((v * 256 + 242) / 243);
}

int tq1_trit(uint8_t q, int k) {
    static constexpr uint8_t kPow3[5] = {1, 3, 9, 27, 81};
    const auto m = static_cast<uint8_t>(q * kPow3[k]);
    return (static_cast<int>(m) * 3) >> 8;
}

// Element index for trit k of byte j in a TQ1 block.
static size_t tq1_index(size_t j, size_t k) {
    if (j < 32) {
        return k * 32 + j;
    }
    if (j < 48) {
        return 160 + k * 16 + (j - 32);
    }
    return 240 + k * 4 + (j - 48);
}

Tq1Matrix encode_tq1(const TernaryMatrix& m) {
    check_shape(m.rows, m.cols);
    const size_t nb = m.cols / kQK;
    Tq1Matrix out;
    out.rows = m.rows;
    out.cols = m.cols;
    out.data.resize(m.rows * nb * kTq1Bytes);
    for (size_t r = 0; r < m.rows; ++r) {
        for (size_t b = 0; b < nb; ++b) {
            uint8_t* blk = out.data.data() + (r * nb + b) * kTq1Bytes;
            const int8_t* w = m.w.data() + r * m.cols + b * kQK;
            for (size_t j = 0; j < 52; ++j) {
                const int count = (j < 48) ? 5 : 4;
                int8_t t[5] = {0, 0, 0, 0, 0};
                for (int k = 0; k < count; ++k) {
                    t[k] = static_cast<int8_t>(w[tq1_index(j, static_cast<size_t>(k))] + 1);
                }
                blk[j] = tq1_pack5(t, count);
            }
            const uint16_t d = fp32_to_fp16(m.scale[r * nb + b]);
            std::memcpy(blk + 52, &d, 2);
        }
    }
    return out;
}

std::vector<int8_t> decode_tq1(const Tq1Matrix& m) {
    const size_t nb = m.cols / kQK;
    std::vector<int8_t> w(m.rows * m.cols);
    for (size_t r = 0; r < m.rows; ++r) {
        for (size_t b = 0; b < nb; ++b) {
            const uint8_t* blk = m.data.data() + (r * nb + b) * kTq1Bytes;
            for (size_t j = 0; j < 52; ++j) {
                const int count = (j < 48) ? 5 : 4;
                for (int k = 0; k < count; ++k) {
                    w[r * m.cols + b * kQK + tq1_index(j, static_cast<size_t>(k))] =
                        static_cast<int8_t>(tq1_trit(blk[j], k) - 1);
                }
            }
        }
    }
    return w;
}

// ---------------------------------------------------------------- BITCOS

BitcosMatrix encode_bitcos(const TernaryMatrix& m) {
    check_shape(m.rows, m.cols);
    const size_t nb = m.cols / kQK;
    BitcosMatrix out;
    out.rows = m.rows;
    out.cols = m.cols;
    out.row_offset.resize(m.rows);
    std::vector<size_t> row_nnz(m.rows, 0);
    size_t total = 0;
    for (size_t r = 0; r < m.rows; ++r) {
        for (size_t c = 0; c < m.cols; ++c) {
            row_nnz[r] += (m.w[r * m.cols + c] != 0) ? 1 : 0;
        }
        if (total > 0xFFFFFFFFull) {
            throw std::invalid_argument("matrix too large for 32-bit row offsets");
        }
        out.row_offset[r] = static_cast<uint32_t>(total);
        const size_t sign_bytes = (row_nnz[r] + 7) / 8;
        total += nb * 2 + nb * kBitmapBytes + sign_bytes;
        out.sign_bytes += sign_bytes;
        out.nnz += row_nnz[r];
    }
    out.data.resize(total + kGuardBytes);
    for (size_t r = 0; r < m.rows; ++r) {
        uint8_t* row = out.data.data() + out.row_offset[r];
        uint8_t* bitmap = row + nb * 2;
        uint8_t* signs = bitmap + nb * kBitmapBytes;
        size_t cursor = 0;
        for (size_t b = 0; b < nb; ++b) {
            const uint16_t d = fp32_to_fp16(m.scale[r * nb + b]);
            std::memcpy(row + b * 2, &d, 2);
        }
        for (size_t c = 0; c < m.cols; ++c) {
            const int8_t v = m.w[r * m.cols + c];
            if (v != 0) {
                bitmap[c / 8] = static_cast<uint8_t>(bitmap[c / 8] | (1u << (c % 8)));
                if (v < 0) {
                    signs[cursor / 8] = static_cast<uint8_t>(signs[cursor / 8] | (1u << (cursor % 8)));
                }
                ++cursor;
            }
        }
    }
    return out;
}

std::vector<int8_t> decode_bitcos(const BitcosMatrix& m) {
    const size_t nb = m.cols / kQK;
    std::vector<int8_t> w(m.rows * m.cols);
    for (size_t r = 0; r < m.rows; ++r) {
        const uint8_t* bitmap = m.data.data() + m.row_offset[r] + nb * 2;
        const uint8_t* signs = bitmap + nb * kBitmapBytes;
        size_t cursor = 0;
        for (size_t c = 0; c < m.cols; ++c) {
            if ((bitmap[c / 8] >> (c % 8)) & 1u) {
                const bool neg = (signs[cursor / 8] >> (cursor % 8)) & 1u;
                w[r * m.cols + c] = neg ? int8_t{-1} : int8_t{1};
                ++cursor;
            }
        }
    }
    return w;
}

// ---------------------------------------------------------------- Q4_0

Q40Matrix encode_q4_0(const TernaryMatrix& m) {
    check_shape(m.rows, m.cols);
    const size_t nb = m.cols / kQK;
    const size_t n40 = m.cols / kQ40;
    Q40Matrix out;
    out.rows = m.rows;
    out.cols = m.cols;
    out.data.resize(m.rows * n40 * kQ40Bytes);
    float x[kQ40];
    for (size_t r = 0; r < m.rows; ++r) {
        for (size_t b = 0; b < n40; ++b) {
            const size_t c0 = b * kQ40;
            const float s = m.scale[r * nb + c0 / kQK];
            float amax = 0.0f;
            float vmax = 0.0f;
            for (size_t j = 0; j < kQ40; ++j) {
                x[j] = s * static_cast<float>(m.w[r * m.cols + c0 + j]);
                if (std::fabs(x[j]) > amax) {
                    amax = std::fabs(x[j]);
                    vmax = x[j];
                }
            }
            const float d = vmax / -8.0f;
            const float id = (d != 0.0f) ? 1.0f / d : 0.0f;
            uint8_t* blk = out.data.data() + (r * n40 + b) * kQ40Bytes;
            const uint16_t dh = fp32_to_fp16(d);
            std::memcpy(blk, &dh, 2);
            for (size_t j = 0; j < 16; ++j) {
                const int a = std::clamp(static_cast<int>(std::trunc(x[j] * id + 8.5f)), 0, 15);
                const int c = std::clamp(static_cast<int>(std::trunc(x[j + 16] * id + 8.5f)), 0, 15);
                blk[2 + j] = static_cast<uint8_t>(a | (c << 4));
            }
        }
    }
    return out;
}

// ---------------------------------------------------------------- accounting

static Accounting finish(Accounting a, size_t weights) {
    a.bpw_total = static_cast<double>(a.total_bytes) * 8.0 / static_cast<double>(weights);
    a.bpw_symbols = static_cast<double>(a.symbol_bits) / static_cast<double>(weights);
    return a;
}

std::vector<Accounting> account_all(const TernaryMatrix& m) {
    const size_t weights = m.rows * m.cols;
    const size_t nb_total = weights / kQK;
    std::vector<Accounting> out;

    Accounting tq2{"tq2", encode_tq2(m).bytes(), weights * 2, nb_total * 2, 0, 0, 0, 0};
    out.push_back(finish(tq2, weights));

    // 52 bytes hold 256 trits; 4 of those trits are padding inside the last four bytes'
    // base-3 code, which we count as symbol bits because the format cannot use them.
    Accounting tq1{"tq1", encode_tq1(m).bytes(), nb_total * 52 * 8, nb_total * 2, 0, 0, 0, 0};
    out.push_back(finish(tq1, weights));

    const BitcosMatrix bc = encode_bitcos(m);
    Accounting b{"bitcos", bc.bytes(), weights + bc.nnz, nb_total * 2,
                 bc.row_offset.size() * sizeof(uint32_t), 0, 0, 0};
    b.pad_bits = (bc.sign_bytes * 8 - bc.nnz) + kGuardBytes * 8;
    out.push_back(finish(b, weights));

    const size_t n40 = weights / kQ40;
    Accounting q4{"q4_0", encode_q4_0(m).bytes(), weights * 4, n40 * 2, 0, 0, 0, 0};
    out.push_back(finish(q4, weights));
    return out;
}

}  // namespace tern
