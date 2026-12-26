#pragma once

// Weight and activation formats. Every format stores the same ternary matrix W (rows x cols,
// values in {-1, 0, +1}) with one fp16 scale per 256 weights along a row, except Q4_0, which
// stores a 4-bit approximation of the same real-valued matrix.
//
// Layouts:
//   TQ2    66 bytes per 256: 64 bytes of 2-bit codes (w + 1), then fp16 scale.
//          Byte m of half h holds elements h*128 + n*32 + m in bits 2n (llama.cpp TQ2_0 order).
//   TQ1    54 bytes per 256: 48 bytes of five trits each, 4 bytes of four trits, fp16 scale.
//          Same trit order and byte code as llama.cpp TQ1_0.
//   BITCOS per row: nb fp16 scales, nb 32-byte presence bitmaps, then the row's sign bits
//          (one bit per non-zero weight, 1 = negative, in element order), packed to bytes.
//          Rows are contiguous; a uint32 offset per row allows any row split across threads.
//          8 guard bytes follow the last row so 64-bit sign loads never leave the buffer.
//   Q4_0   18 bytes per 32: fp16 scale and 16 bytes of nibbles (llama.cpp Q4_0).

#include "common.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace tern {

constexpr size_t kQK = 256;      // ternary block length
constexpr size_t kQ40 = 32;      // Q4_0 block length
constexpr size_t kTq2Bytes = 66;
constexpr size_t kTq1Bytes = 54;
constexpr size_t kQ40Bytes = 18;
constexpr size_t kBitmapBytes = kQK / 8;
constexpr size_t kGuardBytes = 8;

// Source matrix: ternary codes plus a positive scale for each 256-weight block of a row.
struct TernaryMatrix {
    size_t rows = 0;
    size_t cols = 0;
    std::vector<int8_t> w;        // rows * cols, row-major
    std::vector<float> scale;     // rows * (cols / kQK)
    size_t nnz() const;
    double zero_density() const;
};

// Random ternary matrix with zero density `density` (each weight is zero with that
// probability; non-zeros are +1 or -1 with equal chance) and scales in [0.01, 0.05).
TernaryMatrix random_ternary(size_t rows, size_t cols, double density, uint64_t seed);

// Activations for the ternary formats: int8 per 256 block (llama.cpp Q8_K style) with the
// block sum, which lets the 2-bit and five-trit kernels work on unsigned codes.
struct ActQ8K {
    size_t n = 0;
    std::vector<int8_t> q;
    std::vector<float> d;
    std::vector<int32_t> bsum;
};

// Activations for Q4_0: int8 per 32 block (llama.cpp Q8_0 style).
struct ActQ8_0 {
    size_t n = 0;
    std::vector<int8_t> q;
    std::vector<float> d;
};

ActQ8K quantize_act_q8k(const std::vector<float>& x);
ActQ8_0 quantize_act_q8_0(const std::vector<float>& x);
std::vector<float> random_activations(size_t n, uint64_t seed);

struct Tq2Matrix {
    size_t rows = 0;
    size_t cols = 0;
    Bytes data;
    size_t bytes() const { return data.size(); }
};

struct Tq1Matrix {
    size_t rows = 0;
    size_t cols = 0;
    Bytes data;
    size_t bytes() const { return data.size(); }
};

struct BitcosMatrix {
    size_t rows = 0;
    size_t cols = 0;
    Bytes data;                       // all rows, then guard bytes
    std::vector<uint32_t> row_offset; // byte offset of each row; counted as metadata
    size_t sign_bytes = 0;            // total packed sign bytes over all rows
    size_t nnz = 0;
    size_t bytes() const { return data.size() + row_offset.size() * sizeof(uint32_t); }
};

struct Q40Matrix {
    size_t rows = 0;
    size_t cols = 0;
    Bytes data;
    size_t bytes() const { return data.size(); }
};

Tq2Matrix encode_tq2(const TernaryMatrix& m);
Tq1Matrix encode_tq1(const TernaryMatrix& m);
BitcosMatrix encode_bitcos(const TernaryMatrix& m);
// Q4_0 of the dequantized ternary matrix (scale * code), the format a non-ternary model uses.
Q40Matrix encode_q4_0(const TernaryMatrix& m);

// Decoders used by tests: back to codes (and scales for Q4_0 values).
std::vector<int8_t> decode_tq2(const Tq2Matrix& m);
std::vector<int8_t> decode_tq1(const Tq1Matrix& m);
std::vector<int8_t> decode_bitcos(const BitcosMatrix& m);

// TQ1 byte code helpers (exposed for exhaustive tests).
uint8_t tq1_pack5(const int8_t* trits_0_to_2, int count);
int tq1_trit(uint8_t q, int k);

// Exact storage accounting for one format on one matrix.
struct Accounting {
    std::string format;
    size_t total_bytes = 0;
    size_t symbol_bits = 0;   // bits that encode the weights themselves
    size_t scale_bytes = 0;
    size_t index_bytes = 0;   // row offsets
    size_t pad_bits = 0;      // byte rounding and guard bytes
    double bpw_total = 0.0;
    double bpw_symbols = 0.0;
};

std::vector<Accounting> account_all(const TernaryMatrix& m);

}  // namespace tern
