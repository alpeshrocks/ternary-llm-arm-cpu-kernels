// Unit tests for the formats, tables and kernels. Exits non-zero on the first summary failure.

#include "formats.hpp"
#include "kernels.hpp"

#include <bit>
#include <cmath>
#include <cstdio>
#include <functional>
#include <string>
#include <vector>

using namespace tern;

namespace {

int g_checks = 0;
int g_failures = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) {
        ++g_failures;
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    }
}

void test_tq1_code() {
    // Every 5-trit and 4-trit pattern must survive pack and unpack, and the NEON
    // shift-and-add digit extraction must agree with the multiply form for every code.
    for (int v = 0; v < 243; ++v) {
        int8_t t[5];
        int rest = v;
        for (int i = 4; i >= 0; --i) {
            t[i] = static_cast<int8_t>(rest % 3);
            rest /= 3;
        }
        for (int count : {5, 4}) {
            if (count == 4 && t[4] != 0) {
                continue;
            }
            const uint8_t q = tq1_pack5(t, count);
            for (int k = 0; k < count; ++k) {
                check(tq1_trit(q, k) == t[k], "tq1 trit round trip v=" + std::to_string(v));
                static constexpr uint8_t kPow3[5] = {1, 3, 9, 27, 81};
                const unsigned m = static_cast<uint8_t>(q * kPow3[k]);
                const unsigned neon = ((m + (m >> 1)) >> 1) >> 6;
                check(static_cast<int>(neon) == t[k], "tq1 neon digit v=" + std::to_string(v));
            }
        }
    }
}

void test_tables() {
    const ScatterTables& t = scatter_tables();
    for (unsigned p = 0; p < 256; ++p) {
        for (unsigned i = 0; i < 8; ++i) {
            check(t.rank[p][i] == std::popcount(p & ((1u << i) - 1u)), "rank table");
        }
        const unsigned n = static_cast<unsigned>(std::popcount(p));
        for (unsigned s = 0; s < 256; ++s) {
            const unsigned d = t.pdep[p][s];
            check((d & ~p) == 0, "pdep stays inside the mask");
            // Compressing the deposit again must give back the low n bits of s.
            unsigned back = 0;
            unsigned k = 0;
            for (unsigned i = 0; i < 8; ++i) {
                if ((p >> i) & 1u) {
                    back |= ((d >> i) & 1u) << k;
                    ++k;
                }
            }
            const unsigned low = (n == 8) ? s : (s & ((1u << n) - 1u));
            check(back == low, "pdep inverts compress");
        }
        unsigned k = 0;
        for (unsigned i = 0; i < 8; ++i) {
            if ((p >> i) & 1u) {
                check(t.pos[p][k++] == i, "pos table lists set bits in order");
            }
        }
        for (; k < 8; ++k) {
            check(t.pos[p][k] == 0x80, "pos table pads with 0x80");
        }
    }
}

void test_round_trips() {
    for (double density : {0.0, 0.3, 0.5, 0.9, 1.0}) {
        for (size_t cols : {size_t{256}, size_t{768}}) {
            const TernaryMatrix m = random_ternary(9, cols, density, 11 + cols);
            check(decode_tq2(encode_tq2(m)) == m.w, "tq2 round trip");
            check(decode_tq1(encode_tq1(m)) == m.w, "tq1 round trip");
            const BitcosMatrix b = encode_bitcos(m);
            check(decode_bitcos(b) == m.w, "bitcos round trip");
            const size_t nb = cols / kQK;
            check(b.nnz == m.nnz(), "bitcos nnz");
            check(b.bytes() == m.rows * nb * (2 + kBitmapBytes) + b.sign_bytes + kGuardBytes +
                                   m.rows * sizeof(uint32_t),
                  "bitcos byte count");
        }
    }
    const TernaryMatrix z = random_ternary(3, 256, 1.0, 5);
    check(z.nnz() == 0 && encode_bitcos(z).sign_bytes == 0, "all-zero matrix has no sign bytes");
}

void test_accounting() {
    const TernaryMatrix m = random_ternary(64, 1024, 0.4, 3);
    for (const Accounting& a : account_all(m)) {
        if (a.format == "tq2") {
            check(a.bpw_total == 2.0625 && a.bpw_symbols == 2.0, "tq2 bpw");
        } else if (a.format == "tq1") {
            check(a.bpw_total == 1.6875 && a.bpw_symbols == 1.625, "tq1 bpw");
        } else if (a.format == "q4_0") {
            check(a.bpw_total == 4.5, "q4_0 bpw");
        } else {
            const double ideal = 2.0 - m.zero_density();
            check(std::fabs(a.bpw_symbols - ideal) < 1e-12, "bitcos symbol bits are 2 - z");
            const size_t bits = a.symbol_bits + a.scale_bytes * 8 + a.index_bytes * 8 + a.pad_bits;
            check(bits == a.total_bytes * 8, "bitcos bits add up to bytes");
        }
    }
}

using Fn = std::function<void(const TernaryMatrix&, const ActQ8K&, const ActQ8_0&, float*)>;

void test_kernels_against_float() {
    // Reference in double precision from the source codes and quantized activations.
    std::vector<std::pair<std::string, Fn>> ks = {
        {"tq2_scalar", [](auto& m, auto& xk, auto&, float* y) { gemv_tq2_scalar(encode_tq2(m), xk, y, 0, m.rows); }},
        {"tq1_scalar", [](auto& m, auto& xk, auto&, float* y) { gemv_tq1_scalar(encode_tq1(m), xk, y, 0, m.rows); }},
        {"bitcos_scalar", [](auto& m, auto& xk, auto&, float* y) { gemv_bitcos_scalar(encode_bitcos(m), xk, y, 0, m.rows); }},
#if defined(TERN_HAVE_NEON)
        {"tq2_neon", [](auto& m, auto& xk, auto&, float* y) { gemv_tq2_neon(encode_tq2(m), xk, y, 0, m.rows); }},
        {"tq1_neon", [](auto& m, auto& xk, auto&, float* y) { gemv_tq1_neon(encode_tq1(m), xk, y, 0, m.rows); }},
        {"bitcos_neon", [](auto& m, auto& xk, auto&, float* y) { gemv_bitcos_neon(encode_bitcos(m), xk, y, 0, m.rows); }},
        {"bitcos_neon_pdeplut", [](auto& m, auto& xk, auto&, float* y) { gemv_bitcos_neon_pdeplut(encode_bitcos(m), xk, y, 0, m.rows); }},
        {"bitcos_neon_gather", [](auto& m, auto& xk, auto&, float* y) { gemv_bitcos_neon_gather(encode_bitcos(m), xk, y, 0, m.rows); }},
#endif
#if defined(TERN_HAVE_AVX2)
        {"tq2_avx2", [](auto& m, auto& xk, auto&, float* y) { gemv_tq2_avx2(encode_tq2(m), xk, y, 0, m.rows); }},
        {"tq1_avx2", [](auto& m, auto& xk, auto&, float* y) { gemv_tq1_avx2(encode_tq1(m), xk, y, 0, m.rows); }},
        {"bitcos_avx2", [](auto& m, auto& xk, auto&, float* y) { gemv_bitcos_avx2(encode_bitcos(m), xk, y, 0, m.rows); }},
#endif
    };
    for (double density : {0.0, 0.35, 0.6, 1.0}) {
        const TernaryMatrix m = random_ternary(37, 1280, density, 99);
        const auto xf = random_activations(m.cols, 1234);
        const ActQ8K xk = quantize_act_q8k(xf);
        const ActQ8_0 x0 = quantize_act_q8_0(xf);
        std::vector<double> ref(m.rows, 0.0);
        const size_t nb = m.cols / kQK;
        for (size_t r = 0; r < m.rows; ++r) {
            for (size_t c = 0; c < m.cols; ++c) {
                const double s = fp16_to_fp32(fp32_to_fp16(m.scale[r * nb + c / kQK]));
                ref[r] += s * m.w[r * m.cols + c] * xk.d[c / kQK] * xk.q[c];
            }
        }
        for (const auto& [name, fn] : ks) {
            std::vector<float> y(m.rows, 123.0f);
            fn(m, xk, x0, y.data());
            double worst = 0.0;
            for (size_t r = 0; r < m.rows; ++r) {
                worst = std::max(worst, std::fabs(y[r] - ref[r]));
            }
            check(worst < 1e-4, name + " matches double reference");
        }
    }
}

void test_row_ranges() {
    // Splitting rows across calls must give the same answer as one call.
    const TernaryMatrix m = random_ternary(50, 512, 0.45, 8);
    const auto xf = random_activations(m.cols, 4);
    const ActQ8K xk = quantize_act_q8k(xf);
    const BitcosMatrix b = encode_bitcos(m);
    std::vector<float> whole(m.rows);
    std::vector<float> parts(m.rows);
    gemv_bitcos_scalar(b, xk, whole.data(), 0, m.rows);
#if defined(TERN_HAVE_NEON)
    gemv_bitcos_neon(b, xk, parts.data(), 0, 17);
    gemv_bitcos_neon(b, xk, parts.data(), 17, 50);
#elif defined(TERN_HAVE_AVX2)
    gemv_bitcos_avx2(b, xk, parts.data(), 0, 17);
    gemv_bitcos_avx2(b, xk, parts.data(), 17, 50);
#else
    gemv_bitcos_scalar(b, xk, parts.data(), 0, 17);
    gemv_bitcos_scalar(b, xk, parts.data(), 17, 50);
#endif
    check(whole == parts, "row ranges compose");
}

void test_q4_0() {
    const TernaryMatrix m = random_ternary(8, 512, 0.4, 21);
    const auto xf = random_activations(m.cols, 2);
    const ActQ8_0 x0 = quantize_act_q8_0(xf);
    const Q40Matrix q = encode_q4_0(m);
    check(q.bytes() == 8 * 16 * kQ40Bytes, "q4_0 byte count");
    std::vector<float> a(m.rows);
    gemv_q4_0_scalar(q, x0, a.data(), 0, m.rows);
#if defined(TERN_HAVE_NEON)
    std::vector<float> b(m.rows);
    gemv_q4_0_neon(q, x0, b.data(), 0, m.rows);
    for (size_t r = 0; r < m.rows; ++r) {
        check(std::fabs(a[r] - b[r]) <= 1e-5f * (1.0f + std::fabs(a[r])), "q4_0 neon vs scalar");
    }
#endif
#if defined(TERN_HAVE_AVX2)
    std::vector<float> c(m.rows);
    gemv_q4_0_avx2(q, x0, c.data(), 0, m.rows);
    for (size_t r = 0; r < m.rows; ++r) {
        check(std::fabs(a[r] - c[r]) <= 1e-5f * (1.0f + std::fabs(a[r])), "q4_0 avx2 vs scalar");
    }
#endif
}

}  // namespace

int main() {
    test_tq1_code();
    test_tables();
    test_round_trips();
    test_accounting();
    test_kernels_against_float();
    test_row_ranges();
    test_q4_0();
    std::printf("{\"checks\":%d,\"failures\":%d,\"neon\":%s,\"avx2\":%s}\n", g_checks, g_failures,
                have_neon() ? "true" : "false", have_avx2() ? "true" : "false");
    return g_failures == 0 ? 0 : 1;
}
