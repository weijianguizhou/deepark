#include "repack.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <dlfcn.h>
#include <limits>
#include <random>
#include <vector>

using Scalar = void (*)(const float *, void *, int64_t);
using Candidate = bool (*)(const float *, void *, int64_t);

int main(int argc, char **argv) {
    if (argc != 3) return 2;
    if (!dlopen("libggml-cpu.so.0", RTLD_NOW | RTLD_GLOBAL)) return 3;
    const auto base = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    const auto rvv = dlopen(argv[2], RTLD_NOW | RTLD_LOCAL);
    if (!base || !rvv) {
        std::fprintf(stderr, "%s\n", dlerror());
        return 3;
    }
    const auto compare = reinterpret_cast<Scalar>(dlsym(base, "ggml_quantize_mat_q8_0_4x1"));
    const auto candidate = reinterpret_cast<Candidate>(dlsym(rvv, "qwen_quantize_four_q8_rvv"));
    if (!compare || !candidate) return 4;
    std::mt19937 rng(20261129);
    int cases = 0;
    for (int k : {32, 128, 1024, 2048, 6144, 9728}) {
        std::vector<float> input(4 * k);
        std::vector<block_q8_0x4> original(k / 32 + 2), tested(k / 32 + 2);
        for (int trial = 0; trial < 32; ++trial) {
            for (float &value : input) value = (int(rng() % 131071) - 65535) * (1.0f / 256.0f);
            if (trial == 0) std::fill(input.begin(), input.end(), -0.f);
            if (trial == 1) {
                for (int at = 0; at < 4 * k; at += 32) {
                    input[at] = 127.f;
                    for (int lane = 1; lane < 32; ++lane) {
                        auto half = (lane - 16) + .5f;
                        if (lane % 3 == 0) half = std::nextafter(half, -std::numeric_limits<float>::infinity());
                        if (lane % 3 == 1) half = std::nextafter(half, std::numeric_limits<float>::infinity());
                        input[at + lane] = half;
                    }
                }
            }
            if (trial == 2) for (float &value : input) value *= 1.0e-30f;
            if (trial == 3) for (float &value : input) value *= 1.0e6f;
            std::memset(original.data(), 0x95, original.size() * sizeof(original[0]));
            tested = original;
            compare(input.data(), original.data() + 1, k);
            if (!candidate(input.data(), tested.data() + 1, k) ||
                std::memcmp(original.data(), tested.data(), tested.size() * sizeof(tested[0])) != 0) {
                std::fprintf(stderr, "Q8 packing mismatch at k=%d trial=%d\n", k, trial);
                return 5;
            }
            ++cases;
        }
    }
    std::vector<float> invalid(128, 0.f);
    block_q8_0x4 dest;
    for (float value : {std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity(),
                        std::numeric_limits<float>::denorm_min() * 127}) {
        invalid[0] = value;
        if (candidate(invalid.data(), &dest, 32)) return 6;
    }
    std::printf("{\"pack_cases\":%d,\"distinct_fallbacks\":3,\"mismatches\":0}\n", cases);
}
