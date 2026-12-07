/// @file
/// Portable deterministic randomness. std::mt19937_64's output sequence is fixed by the C++
/// standard, but std::uniform_int_distribution and std::shuffle are not, so we implement the
/// bounded draw and the shuffle ourselves: the same seed gives the same samples on every platform.
#pragma once

#include <cmath>
#include <cstdint>
#include <numbers>
#include <random>
#include <utility>
#include <vector>

namespace simopt {

class PortableRng {
public:
    explicit PortableRng(std::uint64_t seed) : eng_(seed) {}

    /// Uniform integer in [0, n) by rejection (no modulo bias).
    std::uint64_t below(std::uint64_t n) {
        const std::uint64_t limit = UINT64_MAX - (UINT64_MAX % n);
        std::uint64_t r;
        do r = eng_();
        while (r >= limit);
        return r % n;
    }

    template <class T>
    void shuffle(std::vector<T>& v) {  // Fisher-Yates
        for (std::size_t i = v.size(); i > 1; --i) std::swap(v[i - 1], v[below(i)]);
    }

private:
    std::mt19937_64 eng_;
};

/// n independent standard normal samples, the same for a seed on every platform (up to the last
/// bit of std::log / std::cos): splitmix64 uniforms and the Box-Muller transform.
inline std::vector<double> gaussianSamples(std::size_t n, std::uint64_t seed) {
    std::uint64_t x = seed;
    auto uniform = [&x] {  // (0, 1]
        x += 0x9E3779B97F4A7C15ull;
        std::uint64_t r = x;
        r = (r ^ (r >> 30)) * 0xBF58476D1CE4E5B9ull;
        r = (r ^ (r >> 27)) * 0x94D049BB133111EBull;
        r ^= r >> 31;
        return (static_cast<double>(r >> 11) + 1.0) * 0x1.0p-53;
    };
    std::vector<double> out(n);
    for (std::size_t i = 0; i < n; i += 2) {
        const double rho = std::sqrt(-2.0 * std::log(uniform())), th = 2.0 * std::numbers::pi * uniform();
        out[i] = rho * std::cos(th);
        if (i + 1 < n) out[i + 1] = rho * std::sin(th);
    }
    return out;
}

}  // namespace simopt
