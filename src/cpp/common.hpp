#pragma once

// Shared helpers: fp16 conversion, aligned buffers and a seeded random source.
// fp16 conversion is copied from ../llm-inference-engine-cpp/src/quant.hpp (same author, MIT).

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <new>

namespace tern {

inline float fp16_to_fp32(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h >> 15) << 31;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x3FFu;
    uint32_t out = 0;
    if (exp == 0) {
        if (mant == 0) {
            out = sign;
        } else {
            uint32_t m = mant;
            int e = -14;
            while ((m & 0x400u) == 0) {
                m <<= 1;
                --e;
            }
            m &= 0x3FFu;
            out = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31) {
        out = sign | 0x7F800000u | (mant << 13);
    } else {
        out = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &out, sizeof(f));
    return f;
}

inline uint16_t fp32_to_fp16(float f) {
    uint32_t x = 0;
    std::memcpy(&x, &f, sizeof(x));
    const uint16_t sign = static_cast<uint16_t>((x >> 16) & 0x8000u);
    const int32_t exp = static_cast<int32_t>((x >> 23) & 0xFFu) - 127;
    uint32_t mant = x & 0x7FFFFFu;
    if (exp == 128) {
        if (mant == 0) {
            return static_cast<uint16_t>(sign | 0x7C00u);
        }
        return static_cast<uint16_t>(sign | 0x7C00u | (mant >> 13) | 1u);
    }
    if (exp > 15) {
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    if (exp >= -14) {
        const uint32_t round_bit = mant & 0x1000u;
        const uint32_t sticky = mant & 0x0FFFu;
        uint32_t h_exp = static_cast<uint32_t>(exp + 15);
        uint32_t h_mant = mant >> 13;
        if (round_bit && (sticky || (h_mant & 1u))) {
            ++h_mant;
            if (h_mant == 0x400u) {
                h_mant = 0;
                ++h_exp;
                if (h_exp >= 31u) {
                    return static_cast<uint16_t>(sign | 0x7C00u);
                }
            }
        }
        return static_cast<uint16_t>(sign | (h_exp << 10) | h_mant);
    }
    if (exp >= -24) {
        mant |= 0x800000u;
        const uint32_t shift = static_cast<uint32_t>(-14 - exp + 13);
        const uint32_t mask = (1u << shift) - 1u;
        const uint32_t halfway = 1u << (shift - 1u);
        const uint32_t rem = mant & mask;
        uint32_t h_mant = mant >> shift;
        if (rem > halfway || (rem == halfway && (h_mant & 1u))) {
            ++h_mant;
        }
        return static_cast<uint16_t>(sign | h_mant);
    }
    return sign;
}

inline uint16_t load_u16(const uint8_t* p) {
    uint16_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

inline uint32_t load_u32(const uint8_t* p) {
    uint32_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

inline uint64_t load_u64(const uint8_t* p) {
    uint64_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

// The contribution of one block to an output. Every kernel goes through this function so
// scalar and SIMD kernels round identically and can be compared bit for bit.
inline float block_term(float dw, float dx, int32_t isum) {
    const float s = dw * dx;
    return s * static_cast<float>(isum);
}

// 64-byte aligned byte buffer, so weight copies start on a cache line.
class Bytes {
public:
    Bytes() = default;
    explicit Bytes(size_t n) { resize(n); }
    void resize(size_t n) {
        const size_t padded = ((n + 63) / 64) * 64 + 64;
        void* p = std::aligned_alloc(64, padded);
        if (p == nullptr) {
            throw std::bad_alloc();
        }
        std::memset(p, 0, padded);
        ptr_.reset(static_cast<uint8_t*>(p));
        size_ = n;
    }
    uint8_t* data() { return ptr_.get(); }
    const uint8_t* data() const { return ptr_.get(); }
    size_t size() const { return size_; }

private:
    struct Free {
        void operator()(uint8_t* p) const { std::free(p); }
    };
    std::unique_ptr<uint8_t, Free> ptr_;
    size_t size_ = 0;
};

// splitmix64: small, fast and fully determined by its seed.
class Rng {
public:
    explicit Rng(uint64_t seed) : s_(seed) {}
    uint64_t next() {
        uint64_t z = (s_ += 0x9E3779B97F4A7C15ull);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31);
    }
    double uniform() { return static_cast<double>(next() >> 11) * (1.0 / 9007199254740992.0); }

private:
    uint64_t s_;
};

}  // namespace tern
