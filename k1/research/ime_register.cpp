#include "ime_layout.h"

#include <cassert>
#include <vector>

namespace {
using namespace qwen_ime;

alignas(32) constexpr uint16_t activation_scale_order[16] = {
    0,0,0,0, 1,1,1,1, 2,2,2,2, 3,3,3,3,
};

alignas(32) constexpr uint16_t weight_scale_order[16] = {
    0,1,2,3, 0,1,2,3, 0,1,2,3, 0,1,2,3,
};

inline void dot_tile(const PackedActivation &activation, const PackedWeight &weight,
                     vint32m2_t &d0, vint32m2_t &d1, vint32m2_t &d2, vint32m2_t &d3) {
    const int8_t *a = activation.slice[0];
    const int8_t *b = weight.slice[0][0];
    asm volatile(
        "vsetivli zero, 16, e32, m2, ta, ma\n\t"
        "vmv.v.i %[d0], 0\n\t"
        "vmv.v.i %[d1], 0\n\t"
        "vmv.v.i %[d2], 0\n\t"
        "vmv.v.i %[d3], 0\n\t"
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
        "vmadot %[d0], v0, v1\n\t"
        "vmadot %[d1], v0, v2\n\t"
        "vmadot %[d2], v0, v3\n\t"
        "vmadot %[d3], v0, v4\n\t"
        "addi %[a], %[a], 32\n\t"
        "addi %[b], %[b], 128\n\t"
        "addi t1, t1, -1\n\t"
        "bnez t1, 1b\n\t"
        "vsetivli zero, 16, e32, m2, ta, ma"
        : [a] "+&r"(a), [b] "+&r"(b), [d0] "=&vr"(d0), [d1] "=&vr"(d1),
          [d2] "=&vr"(d2), [d3] "=&vr"(d3)
        :
        : "t0", "t1", "t2", "v0", "v1", "v2", "v3", "v4", "memory");
}

inline vfloat16m1_t broadcast_scales(const ggml_half *scales, vuint16m1_t order) {
    const auto values = __riscv_vle16_v_f16m1(reinterpret_cast<const _Float16 *>(scales), 4);
    return __riscv_vrgather_vv_f16m1(values, order, out_tile);
}

inline vfloat32m2_t add_block(vfloat32m2_t sum, vint32m2_t dot, const ggml_half *weight,
                              vfloat16m1_t activation, vuint16m1_t order) {
    const auto scale = __riscv_vfwmul_vv_f32m2(broadcast_scales(weight, order), activation, out_tile);
    return __riscv_vfmacc_vv_f32m2(sum, __riscv_vfcvt_f_x_v_f32m2(dot, out_tile), scale, out_tile);
}
}

extern "C" void qwen_ime_q4_q8_gemm(int k, float *out, size_t stride, const void *weights,
                                     const void *activations, int rows, int columns) {
    assert(k % 32 == 0 && rows % 4 == 0 && columns % 32 == 0);
    assert(stride <= UINT32_MAX / (4 * sizeof(float)));
    const int blocks = k / 32;
    const auto *weight = static_cast<const block<4,32> *>(weights);
    const auto *activation = static_cast<const block_q8_0x4 *>(activations);
    thread_local std::vector<PackedWeight> weight_storage;
    thread_local std::vector<PackedActivation> activation_storage;
    weight_storage.resize(blocks);
    activation_storage.resize(static_cast<size_t>(rows / 4) * blocks);
    pack_activation(activation, activation_storage.data(), activation_storage.size());

    const auto a_order = __riscv_vle16_v_u16m1(activation_scale_order, out_tile);
    const auto w_order = __riscv_vle16_v_u16m1(weight_scale_order, out_tile);
    alignas(32) uint32_t offsets[out_tile];
    for (int r = 0; r < 4; ++r) {
        for (int c = 0; c < 4; ++c) offsets[r * 4 + c] = (r * stride + c) * sizeof(float);
    }
    const auto store_order = __riscv_vle32_v_u32m2(offsets, out_tile);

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
                vint32m2_t d0, d1, d2, d3;
                dot_tile(activation_storage[activation_offset + b], weight_storage[b], d0, d1, d2, d3);
                const auto qa = broadcast_scales(activation[activation_offset + b].d, a_order);
                const auto *d = source[b].d + within_block;
                sum0 = add_block(sum0, d0, d,      qa, w_order);
                sum1 = add_block(sum1, d1, d + 4,  qa, w_order);
                sum2 = add_block(sum2, d2, d + 8,  qa, w_order);
                sum3 = add_block(sum3, d3, d + 12, qa, w_order);
            }
            float *dest = out + static_cast<size_t>(row) * stride + column;
            __riscv_vsuxei32_v_f32m2(dest,      store_order, sum0, out_tile);
            __riscv_vsuxei32_v_f32m2(dest + 4,  store_order, sum1, out_tile);
            __riscv_vsuxei32_v_f32m2(dest + 8,  store_order, sum2, out_tile);
            __riscv_vsuxei32_v_f32m2(dest + 12, store_order, sum3, out_tile);
        }
    }
}
