// ternbench: storage accounting, correctness checks, GEMV timing and memory bandwidth.
// Every subcommand prints one JSON object per line so the Python harness can append rows.

#include "formats.hpp"
#include "kernels.hpp"
#include "threadpool.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(__APPLE__)
#include <pthread.h>
#include <sys/qos.h>
#endif

#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif

using namespace tern;

namespace {

using Clock = std::chrono::steady_clock;

struct Args {
    std::map<std::string, std::string> kv;
    std::string get(const std::string& k, const std::string& def) const {
        auto it = kv.find(k);
        return it == kv.end() ? def : it->second;
    }
    size_t num(const std::string& k, size_t def) const {
        auto it = kv.find(k);
        return it == kv.end() ? def : static_cast<size_t>(std::stoull(it->second));
    }
    double real(const std::string& k, double def) const {
        auto it = kv.find(k);
        return it == kv.end() ? def : std::stod(it->second);
    }
};

Args parse(int argc, char** argv, int start) {
    Args a;
    for (int i = start; i < argc; ++i) {
        std::string key = argv[i];
        if (key.rfind("--", 0) != 0 || i + 1 >= argc) {
            throw std::invalid_argument("expected --key value pairs, got " + key);
        }
        a.kv[key.substr(2)] = argv[++i];
    }
    return a;
}

std::vector<std::string> split(const std::string& s) {
    std::vector<std::string> out;
    size_t start = 0;
    while (start <= s.size()) {
        const size_t pos = s.find(',', start);
        const std::string part = s.substr(start, pos == std::string::npos ? std::string::npos : pos - start);
        if (!part.empty()) {
            out.push_back(part);
        }
        if (pos == std::string::npos) {
            break;
        }
        start = pos + 1;
    }
    return out;
}

double load_avg_1m() {
    double l[3] = {0, 0, 0};
    if (getloadavg(l, 3) < 1) {
        return -1.0;
    }
    return l[0];
}

const char* arch_name() {
#if defined(__aarch64__)
    return "arm64";
#elif defined(__x86_64__)
    return "x86_64";
#else
    return "other";
#endif
}

// -------------------------------------------------------------- matrices from files

// File layout written by the Python harness: magic "TERN1\0\0\0", uint64 rows, uint64 cols,
// rows*cols int8 codes, rows*(cols/256) float32 scales.
TernaryMatrix read_matrix(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        throw std::runtime_error("cannot open " + path);
    }
    char magic[8];
    uint64_t rows = 0;
    uint64_t cols = 0;
    f.read(magic, 8);
    f.read(reinterpret_cast<char*>(&rows), 8);
    f.read(reinterpret_cast<char*>(&cols), 8);
    if (!f || std::string(magic, 5) != "TERN1" || cols % kQK != 0 || rows == 0) {
        throw std::runtime_error("bad matrix file " + path);
    }
    TernaryMatrix m;
    m.rows = rows;
    m.cols = cols;
    m.w.resize(rows * cols);
    m.scale.resize(rows * (cols / kQK));
    f.read(reinterpret_cast<char*>(m.w.data()), static_cast<std::streamsize>(m.w.size()));
    f.read(reinterpret_cast<char*>(m.scale.data()),
           static_cast<std::streamsize>(m.scale.size() * sizeof(float)));
    if (!f) {
        throw std::runtime_error("truncated matrix file " + path);
    }
    for (int8_t v : m.w) {
        if (v < -1 || v > 1) {
            throw std::runtime_error("matrix file holds a non-ternary code");
        }
    }
    return m;
}

// -------------------------------------------------------------- kernel registry

struct Encoded {
    Tq2Matrix tq2;
    Tq1Matrix tq1;
    BitcosMatrix bitcos;
    Q40Matrix q40;
};

struct Kernel {
    std::string name;
    std::string format;
    std::string impl;
    bool bitwise;  // must equal the scalar kernel of its format bit for bit
};

std::vector<Kernel> all_kernels() {
    std::vector<Kernel> k = {
        {"tq2_scalar", "tq2", "scalar", true},
        {"tq1_scalar", "tq1", "scalar", true},
        {"bitcos_scalar", "bitcos", "scalar", true},
        {"q4_0_scalar", "q4_0", "scalar", true},
    };
#if defined(TERN_HAVE_NEON)
    k.push_back({"tq2_neon", "tq2", "neon", true});
    k.push_back({"tq1_neon", "tq1", "neon", true});
    k.push_back({"bitcos_neon", "bitcos", "neon", true});
    k.push_back({"bitcos_neon_pdeplut", "bitcos", "neon", true});
    k.push_back({"bitcos_neon_gather", "bitcos", "neon", true});
    k.push_back({"q4_0_neon", "q4_0", "neon", false});
#endif
#if defined(TERN_HAVE_AVX2)
    k.push_back({"tq2_avx2", "tq2", "avx2", true});
    k.push_back({"tq1_avx2", "tq1", "avx2", true});
    k.push_back({"bitcos_avx2", "bitcos", "avx2", true});
    k.push_back({"q4_0_avx2", "q4_0", "avx2", false});
#endif
    return k;
}

void run_kernel(const std::string& name, const Encoded& e, const ActQ8K& xk, const ActQ8_0& x0,
                float* y, size_t r0, size_t r1) {
    if (name == "tq2_scalar") return gemv_tq2_scalar(e.tq2, xk, y, r0, r1);
    if (name == "tq1_scalar") return gemv_tq1_scalar(e.tq1, xk, y, r0, r1);
    if (name == "bitcos_scalar") return gemv_bitcos_scalar(e.bitcos, xk, y, r0, r1);
    if (name == "q4_0_scalar") return gemv_q4_0_scalar(e.q40, x0, y, r0, r1);
#if defined(TERN_HAVE_NEON)
    if (name == "tq2_neon") return gemv_tq2_neon(e.tq2, xk, y, r0, r1);
    if (name == "tq1_neon") return gemv_tq1_neon(e.tq1, xk, y, r0, r1);
    if (name == "bitcos_neon") return gemv_bitcos_neon(e.bitcos, xk, y, r0, r1);
    if (name == "bitcos_neon_pdeplut") return gemv_bitcos_neon_pdeplut(e.bitcos, xk, y, r0, r1);
    if (name == "bitcos_neon_gather") return gemv_bitcos_neon_gather(e.bitcos, xk, y, r0, r1);
    if (name == "q4_0_neon") return gemv_q4_0_neon(e.q40, x0, y, r0, r1);
#endif
#if defined(TERN_HAVE_AVX2)
    if (name == "tq2_avx2") return gemv_tq2_avx2(e.tq2, xk, y, r0, r1);
    if (name == "tq1_avx2") return gemv_tq1_avx2(e.tq1, xk, y, r0, r1);
    if (name == "bitcos_avx2") return gemv_bitcos_avx2(e.bitcos, xk, y, r0, r1);
    if (name == "q4_0_avx2") return gemv_q4_0_avx2(e.q40, x0, y, r0, r1);
#endif
    throw std::invalid_argument("unknown or unavailable kernel " + name);
}

const Kernel& find_kernel(const std::vector<Kernel>& ks, const std::string& name) {
    for (const auto& k : ks) {
        if (k.name == name) {
            return k;
        }
    }
    throw std::invalid_argument("unknown or unavailable kernel " + name);
}

Encoded encode_all(const TernaryMatrix& m) {
    return {encode_tq2(m), encode_tq1(m), encode_bitcos(m), encode_q4_0(m)};
}

Bytes clone(const Bytes& b) {
    Bytes out(b.size());
    std::memcpy(out.data(), b.data(), b.size());
    return out;
}

// A copy holding only one format, used to build the streaming pools.
Encoded copy_of(const Encoded& e, const std::string& format) {
    Encoded c;
    if (format == "tq2") {
        c.tq2.rows = e.tq2.rows;
        c.tq2.cols = e.tq2.cols;
        c.tq2.data = clone(e.tq2.data);
    } else if (format == "tq1") {
        c.tq1.rows = e.tq1.rows;
        c.tq1.cols = e.tq1.cols;
        c.tq1.data = clone(e.tq1.data);
    } else if (format == "bitcos") {
        c.bitcos.rows = e.bitcos.rows;
        c.bitcos.cols = e.bitcos.cols;
        c.bitcos.data = clone(e.bitcos.data);
        c.bitcos.row_offset = e.bitcos.row_offset;
        c.bitcos.sign_bytes = e.bitcos.sign_bytes;
        c.bitcos.nnz = e.bitcos.nnz;
    } else {
        c.q40.rows = e.q40.rows;
        c.q40.cols = e.q40.cols;
        c.q40.data = clone(e.q40.data);
    }
    return c;
}

size_t format_bytes(const Encoded& e, const std::string& format) {
    if (format == "tq2") return e.tq2.bytes();
    if (format == "tq1") return e.tq1.bytes();
    if (format == "bitcos") return e.bitcos.bytes();
    return e.q40.bytes();
}

struct Diff {
    double max_abs = 0.0;
    double max_rel = 0.0;
    bool bitwise = true;
};

Diff compare(const std::vector<float>& a, const std::vector<float>& b) {
    Diff d;
    double scale = 1e-30;
    for (float v : b) {
        scale = std::max(scale, static_cast<double>(std::fabs(v)));
    }
    for (size_t i = 0; i < a.size(); ++i) {
        const double diff = std::fabs(static_cast<double>(a[i]) - static_cast<double>(b[i]));
        d.max_abs = std::max(d.max_abs, diff);
        d.max_rel = std::max(d.max_rel, diff / scale);
        if (std::memcmp(&a[i], &b[i], sizeof(float)) != 0) {
            d.bitwise = false;
        }
    }
    return d;
}

std::string scalar_of(const std::string& format) { return format + "_scalar"; }

// -------------------------------------------------------------- subcommands

int cmd_info(const Args& a) {
    const TernaryMatrix m = random_ternary(a.num("rows", 2560), a.num("cols", 2560),
                                           a.real("density", 0.4), a.num("seed", 1));
    for (const auto& acc : account_all(m)) {
        std::printf(
            "{\"format\":\"%s\",\"rows\":%zu,\"cols\":%zu,\"target_density\":%.4f,"
            "\"zero_density\":%.6f,\"total_bytes\":%zu,\"symbol_bits\":%zu,\"scale_bytes\":%zu,"
            "\"index_bytes\":%zu,\"pad_bits\":%zu,\"bpw_total\":%.6f,\"bpw_symbols\":%.6f}\n",
            acc.format.c_str(), m.rows, m.cols, a.real("density", 0.4), m.zero_density(),
            acc.total_bytes, acc.symbol_bits, acc.scale_bytes, acc.index_bytes, acc.pad_bits,
            acc.bpw_total, acc.bpw_symbols);
    }
    return 0;
}

int cmd_verify(const Args& a) {
    const size_t cases = a.num("cases", 40);
    Rng rng(a.num("seed", 7));
    const auto kernels = all_kernels();
    int failures = 0;
    for (size_t c = 0; c < cases; ++c) {
        const size_t rows = 1 + rng.next() % 70;
        const size_t cols = kQK * (1 + rng.next() % 6);
        double density = rng.uniform();
        if (c == 0) density = 0.0;
        if (c == 1) density = 1.0;
        const uint64_t seed = rng.next();
        const TernaryMatrix m = random_ternary(rows, cols, density, seed);
        const Encoded e = encode_all(m);
        const auto xf = random_activations(cols, seed ^ 0xABCDEFull);
        const ActQ8K xk = quantize_act_q8k(xf);
        const ActQ8_0 x0 = quantize_act_q8_0(xf);
        std::map<std::string, std::vector<float>> ref;
        for (const auto& k : kernels) {
            if (k.impl == "scalar") {
                std::vector<float> y(rows, -1.0f);
                run_kernel(k.name, e, xk, x0, y.data(), 0, rows);
                ref[k.format] = y;
            }
        }
        // The three ternary formats encode the same matrix, so their scalar outputs agree exactly.
        const bool same_ternary = compare(ref["tq1"], ref["tq2"]).bitwise &&
                                  compare(ref["bitcos"], ref["tq2"]).bitwise;
        failures += same_ternary ? 0 : 1;
        for (const auto& k : kernels) {
            std::vector<float> y(rows, -1.0f);
            run_kernel(k.name, e, xk, x0, y.data(), 0, rows);
            const Diff d = compare(y, ref[k.format]);
            const bool ok = k.bitwise ? d.bitwise : d.max_rel <= 1e-5;
            failures += ok ? 0 : 1;
            std::printf(
                "{\"case\":%zu,\"rows\":%zu,\"cols\":%zu,\"density\":%.4f,\"kernel\":\"%s\","
                "\"format\":\"%s\",\"impl\":\"%s\",\"bitwise_required\":%s,\"bitwise\":%s,"
                "\"max_abs\":%.3e,\"max_rel\":%.3e,\"same_ternary_outputs\":%s,\"ok\":%s}\n",
                c, rows, cols, density, k.name.c_str(), k.format.c_str(), k.impl.c_str(),
                k.bitwise ? "true" : "false", d.bitwise ? "true" : "false", d.max_abs, d.max_rel,
                same_ternary ? "true" : "false", ok ? "true" : "false");
        }
    }
    std::fflush(stdout);
    return failures == 0 ? 0 : 1;
}

struct Timing {
    double median_ns = 0;
    double min_ns = 0;
    double p90_ns = 0;
};

Timing summarize(std::vector<double> ns) {
    std::sort(ns.begin(), ns.end());
    Timing t;
    t.min_ns = ns.front();
    t.median_ns = ns[ns.size() / 2];
    t.p90_ns = ns[std::min(ns.size() - 1, (ns.size() * 9) / 10)];
    return t;
}

int cmd_gemv(const Args& a) {
    const std::string input = a.get("input", "");
    const double target = a.real("density", 0.4);
    const uint64_t seed = a.num("seed", 1);
    const TernaryMatrix src = input.empty()
                                  ? random_ternary(a.num("rows", 2560), a.num("cols", 2560), target, seed)
                                  : read_matrix(input);
    const auto all = all_kernels();
    std::vector<std::string> names = split(a.get("kernels", ""));
    if (names.empty()) {
        for (const auto& k : all) {
            if (k.impl != "scalar") names.push_back(k.name);
        }
    }
    std::vector<size_t> thread_counts;
    for (const auto& t : split(a.get("threads", "1,4"))) thread_counts.push_back(std::stoul(t));
    const std::vector<std::string> modes = split(a.get("modes", "hot,stream"));
    const size_t rounds = a.num("rounds", 5);
    const size_t iters = a.num("iters", 30);
    const size_t warmup = a.num("warmup", 5);
    const size_t pool_bytes = a.num("pool-mb", 64) * 1024 * 1024;
    const std::string tag = a.get("tag", "");
    const std::string shape = a.get("shape", "custom");

    const auto xf = random_activations(src.cols, seed ^ 0x5EEDull);
    const ActQ8K xk = quantize_act_q8k(xf);
    const ActQ8_0 x0 = quantize_act_q8_0(xf);

    // Stream mode cycles through enough copies of each format to exceed the caches, as a
    // decode step does when it walks every layer of a model once per token.
    std::map<std::string, std::vector<Encoded>> pools;
    std::map<std::string, size_t> copies;
    const Encoded base = encode_all(src);
    std::map<std::string, std::vector<float>> ref;
    for (const auto& n : names) {
        const Kernel& k = find_kernel(all, n);
        if (!ref.count(k.format)) {
            std::vector<float> y(src.rows);
            run_kernel(scalar_of(k.format), base, xk, x0, y.data(), 0, src.rows);
            ref[k.format] = y;
        }
        if (!copies.count(k.format)) {
            const size_t per = format_bytes(base, k.format);
            const bool stream = std::find(modes.begin(), modes.end(), "stream") != modes.end();
            copies[k.format] = stream ? std::max<size_t>(1, (pool_bytes + per - 1) / per) : 1;
        }
    }
    for (const auto& [format, n] : copies) {
        auto& pool = pools[format];
        for (size_t i = 0; i < n; ++i) {
            pool.push_back(copy_of(base, format));
        }
    }
    std::map<size_t, std::unique_ptr<ThreadPool>> tps;
    for (size_t t : thread_counts) tps[t] = std::make_unique<ThreadPool>(t);

    std::vector<float> y(src.rows);
    const double density = src.zero_density();
    for (size_t round = 0; round < rounds; ++round) {
        for (size_t ki = 0; ki < names.size(); ++ki) {
            const std::string& name = names[(ki + round) % names.size()];
            const Kernel& k = find_kernel(all, name);
            const auto& pool = pools[k.format];
            const size_t bytes = format_bytes(base, k.format);
            for (const std::string& mode : modes) {
                for (size_t t : thread_counts) {
                    ThreadPool& tp = *tps[t];
                    const size_t ncopy = (mode == "stream") ? pool.size() : 1;
                    const double load = load_avg_1m();
                    std::vector<double> ns;
                    ns.reserve(iters);
                    double checksum = 0.0;
                    for (size_t it = 0; it < warmup + iters; ++it) {
                        const Encoded& e = pool[it % ncopy];
                        const auto t0 = Clock::now();
                        tp.parallel_for(src.rows, [&](size_t r0, size_t r1) {
                            run_kernel(name, e, xk, x0, y.data(), r0, r1);
                        });
                        const auto t1 = Clock::now();
                        if (it >= warmup) {
                            ns.push_back(std::chrono::duration<double, std::nano>(t1 - t0).count());
                        }
                    }
                    for (float v : y) checksum += v;
                    const Diff d = compare(y, ref[k.format]);
                    const Timing tm = summarize(ns);
                    const double weights = static_cast<double>(src.rows * src.cols);
                    std::printf(
                        "{\"tag\":\"%s\",\"shape\":\"%s\",\"rows\":%zu,\"cols\":%zu,"
                        "\"target_density\":%.4f,\"zero_density\":%.6f,\"kernel\":\"%s\","
                        "\"format\":\"%s\",\"impl\":\"%s\",\"threads\":%zu,\"mode\":\"%s\","
                        "\"round\":%zu,\"iters\":%zu,\"warmup\":%zu,\"copies\":%zu,"
                        "\"weight_bytes\":%zu,\"bpw_total\":%.6f,\"median_ns\":%.1f,\"min_ns\":%.1f,"
                        "\"p90_ns\":%.1f,\"gbps\":%.4f,\"ns_per_kweight\":%.4f,"
                        "\"max_rel_vs_scalar\":%.3e,\"checksum\":%.6e,\"loadavg_1m\":%.2f,"
                        "\"arch\":\"%s\",\"seed\":%llu,\"input\":\"%s\"}\n",
                        tag.c_str(), shape.c_str(), src.rows, src.cols, target, density,
                        name.c_str(), k.format.c_str(), k.impl.c_str(), t, mode.c_str(), round,
                        iters, warmup, ncopy, bytes, static_cast<double>(bytes) * 8.0 / weights,
                        tm.median_ns, tm.min_ns, tm.p90_ns,
                        static_cast<double>(bytes) / tm.median_ns, tm.median_ns * 1000.0 / weights,
                        d.max_rel, checksum, load, arch_name(),
                        static_cast<unsigned long long>(seed), input.c_str());
                    std::fflush(stdout);
                }
            }
        }
    }
    return 0;
}

int cmd_bandwidth(const Args& a) {
    const size_t bytes = a.num("mb", 256) * 1024 * 1024;
    const size_t rounds = a.num("rounds", 5);
    const size_t passes = a.num("passes", 4);
    Bytes buf(bytes);
    for (size_t i = 0; i < bytes; ++i) buf.data()[i] = static_cast<uint8_t>(i * 131u);
    std::vector<size_t> thread_counts;
    for (const auto& t : split(a.get("threads", "1,4"))) thread_counts.push_back(std::stoul(t));
    for (size_t t : thread_counts) {
        ThreadPool tp(t);
        const size_t lines = bytes / 64;
        const size_t chunk = (lines + t - 1) / t;  // same split as ThreadPool::parallel_for
        for (size_t round = 0; round < rounds; ++round) {
            const double load = load_avg_1m();
            std::vector<uint64_t> partial(t * 8, 0);
            const auto t0 = Clock::now();
            for (size_t p = 0; p < passes; ++p) {
                tp.parallel_for(lines, [&](size_t l0, size_t l1) {
                    const uint8_t* base = buf.data();
#if defined(__ARM_NEON)
                    uint64x2_t s0 = vdupq_n_u64(0), s1 = vdupq_n_u64(0);
                    uint64x2_t s2 = vdupq_n_u64(0), s3 = vdupq_n_u64(0);
                    for (size_t l = l0; l < l1; ++l) {
                        const uint64_t* q = reinterpret_cast<const uint64_t*>(base + l * 64);
                        s0 = vaddq_u64(s0, vld1q_u64(q));
                        s1 = vaddq_u64(s1, vld1q_u64(q + 2));
                        s2 = vaddq_u64(s2, vld1q_u64(q + 4));
                        s3 = vaddq_u64(s3, vld1q_u64(q + 6));
                    }
                    const uint64_t s = vaddvq_u64(vaddq_u64(vaddq_u64(s0, s1), vaddq_u64(s2, s3)));
#else
                    uint64_t s = 0;
                    for (size_t l = l0; l < l1; ++l) {
                        const uint8_t* q = base + l * 64;
                        for (size_t j = 0; j < 8; ++j) s += load_u64(q + j * 8);
                    }
#endif
                    partial[(l0 / chunk) * 8] += s;
                });
            }
            const auto t1 = Clock::now();
            uint64_t total = 0;
            for (uint64_t v : partial) total += v;
            const double sec = std::chrono::duration<double>(t1 - t0).count();
            std::printf(
                "{\"threads\":%zu,\"round\":%zu,\"mb\":%zu,\"passes\":%zu,\"seconds\":%.6f,"
                "\"gbps\":%.4f,\"loadavg_1m\":%.2f,\"arch\":\"%s\",\"sink\":%llu}\n",
                t, round, bytes / (1024 * 1024), passes, sec,
                static_cast<double>(bytes) * static_cast<double>(passes) / sec / 1e9, load,
                arch_name(), static_cast<unsigned long long>(total & 0xFFFF));
            std::fflush(stdout);
        }
    }
    return 0;
}

int cmd_kernels() {
    for (const auto& k : all_kernels()) {
        std::printf("{\"kernel\":\"%s\",\"format\":\"%s\",\"impl\":\"%s\"}\n", k.name.c_str(),
                    k.format.c_str(), k.impl.c_str());
    }
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
#if defined(__APPLE__)
    // Ask the scheduler for performance cores; worker threads inherit this class.
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
#endif
    if (argc < 2) {
        std::fprintf(stderr, "usage: ternbench info|verify|gemv|bandwidth|kernels [--key value]...\n");
        return 2;
    }
    try {
        const std::string cmd = argv[1];
        const Args a = parse(argc, argv, 2);
        if (cmd == "info") return cmd_info(a);
        if (cmd == "verify") return cmd_verify(a);
        if (cmd == "gemv") return cmd_gemv(a);
        if (cmd == "bandwidth") return cmd_bandwidth(a);
        if (cmd == "kernels") return cmd_kernels();
        std::fprintf(stderr, "unknown command %s\n", cmd.c_str());
        return 2;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 2;
    }
}
