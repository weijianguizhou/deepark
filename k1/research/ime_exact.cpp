#include "ime_layout.h"

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <riscv_vector.h>
#include <vector>

namespace {
using namespace qwen_ime;

alignas(32) constexpr uint32_t result_order[16] = {
    0,4,8,12, 64,68,72,76, 128,132,136,140, 192,196,200,204,
};

// Four independent 4x4 accumulators consume all 32 K elements before the
// original block scales are applied. Only verified and pinned workers call it.
inline void dot_tile(const PackedActivation &activation, const PackedWeight &weight, int32_t *result) {
    const int8_t *a = activation.slice[0];
    const int8_t *b = weight.slice[0][0];
    asm volatile(
        "vsetivli zero, 16, e32, m2, ta, ma\n\t"
        "vxor.vv v16, v16, v16\n\t"
        "vxor.vv v18, v18, v18\n\t"
        "vxor.vv v20, v20, v20\n\t"
        "vxor.vv v22, v22, v22\n\t"
        "vsetvli t0, zero, e8, m1, ta, ma\n\t"
        "li t1, 4\n\t"
        "1:\n\t"
        "vle8.v v0, (%[a])\n\t"
        "vle8.v v1, (%[b])\n\t"
        "addi t2, %[b], 32\n\t"
        "vle8.v v2, (t2)\n\t"
        "addi t2, %[b], 64\n\t"
        "vle8.v v3, (t2)\n\t"
        "addi t2, %[b], 96\n\t"
        "vle8.v v4, (t2)\n\t"
        "vmadot v16, v0, v1\n\t"
        "vmadot v18, v0, v2\n\t"
        "vmadot v20, v0, v3\n\t"
        "vmadot v22, v0, v4\n\t"
        "addi %[a], %[a], 32\n\t"
        "addi %[b], %[b], 128\n\t"
        "addi t1, t1, -1\n\t"
        "bnez t1, 1b\n\t"
        "vsetivli zero, 16, e32, m2, ta, ma\n\t"
        "vse32.v v16, (%[out])\n\t"
        "addi t2, %[out], 64\n\t"
        "vse32.v v18, (t2)\n\t"
        "addi t2, %[out], 128\n\t"
        "vse32.v v20, (t2)\n\t"
        "addi t2, %[out], 192\n\t"
        "vse32.v v22, (t2)"
        : [a] "+&r" (a), [b] "+&r" (b)
        : [out] "r" (result)
        : "t0", "t1", "t2", "v0", "v1", "v2", "v3", "v4", "v16", "v17",
          "v18", "v19", "v20", "v21", "v22", "v23", "memory");
}

inline vfloat32m2_t add_block(vfloat32m2_t sum, const int32_t *dot, vuint32m2_t order,
                              vfloat16m1_t weight_scale, ggml_half raw_activation_scale) {
    _Float16 activation_scale;
    std::memcpy(&activation_scale, &raw_activation_scale, sizeof(activation_scale));
    const auto scale = __riscv_vfwmul_vf_f32m2(weight_scale, activation_scale, out_tile);
    const auto product = __riscv_vluxei32_v_i32m2(dot, order, out_tile);
    return __riscv_vfmacc_vv_f32m2(sum, __riscv_vfcvt_f_x_v_f32m2(product, out_tile), scale, out_tile);
}
}

extern "C" void qwen_ime_q4_q8_gemm(int k, float *out, size_t stride, const void *weights,
                                     const void *activations, int rows, int columns) {
    assert(k % 32 == 0 && rows % 4 == 0 && columns % 32 == 0);
    const int blocks = k / 32;
    const auto *weight = static_cast<const block<4,32> *>(weights);
    const auto *activation = static_cast<const block_q8_0x4 *>(activations);
    thread_local std::vector<PackedWeight> weight_storage;
    thread_local std::vector<PackedActivation> activation_storage;
    weight_storage.resize(blocks);
    activation_storage.resize(static_cast<size_t>(rows / 4) * blocks);
    pack_activation(activation, activation_storage.data(), activation_storage.size());

    const auto order = __riscv_vle32_v_u32m2(result_order, out_tile);
    alignas(32) int32_t dot[64];
    for (int column = 0; column < columns; column += out_tile) {
        const auto *source = weight + (column / 32) * blocks;
        const int within_block = column % 32;
        pack_weight(source, weight_storage.data(), blocks, within_block);
        for (int row = 0; row < rows; row += 4) {
            const int activation_offset = (row / 4) * blocks;
            auto sum0 = __riscv_vfmv_v_f_f32m2(0.f, out_tile);
            auto sum1 = sum0;
            auto sum2 = sum0;
            auto sum3 = sum0;
            for (int b = 0; b < blocks; ++b) {
                dot_tile(activation_storage[activation_offset + b], weight_storage[b], dot);
                const auto scale = __riscv_vle16_v_f16m1(
                    reinterpret_cast<const _Float16 *>(source[b].d + within_block), out_tile);
                const auto *d = activation[activation_offset + b].d;
                sum0 = add_block(sum0, dot,      order, scale, d[0]);
                sum1 = add_block(sum1, dot + 4,  order, scale, d[1]);
                sum2 = add_block(sum2, dot + 8,  order, scale, d[2]);
                sum3 = add_block(sum3, dot + 12, order, scale, d[3]);
            }
            float *dest = out + static_cast<size_t>(row) * stride + column;
            __riscv_vse32_v_f32m2(dest,              sum0, out_tile);
            __riscv_vse32_v_f32m2(dest + stride,     sum1, out_tile);
            __riscv_vse32_v_f32m2(dest + stride * 2, sum2, out_tile);
            __riscv_vse32_v_f32m2(dest + stride * 3, sum3, out_tile);
        }
    }
}
