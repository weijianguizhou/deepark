#pragma once

#include "repack.h"

#include <cstddef>
#include <cstdint>
#include <riscv_vector.h>

namespace qwen_ime {
constexpr int lanes = 32;
constexpr int out_tile = 16;

struct alignas(32) PackedActivation {
    int8_t slice[4][32];
};

struct alignas(32) PackedWeight {
    int8_t slice[4][4][32];
};

alignas(32) constexpr uint8_t activation_order[32] = {
    0,4,8,12,16,20,24,28, 1,5,9,13,17,21,25,29,
    2,6,10,14,18,22,26,30, 3,7,11,15,19,23,27,31,
};

alignas(32) constexpr uint16_t weight_order[32] = {
    0,32,64,96,128,160,192,224, 1,33,65,97,129,161,193,225,
    2,34,66,98,130,162,194,226, 3,35,67,99,131,163,195,227,
};

inline void pack_activation(const block_q8_0x4 *source, PackedActivation *dest, size_t count) {
    const auto order = __riscv_vle8_v_u8m1(activation_order, lanes);
    for (size_t i = 0; i < count; ++i) {
        for (int slice = 0; slice < 4; ++slice) {
            const auto interleaved = __riscv_vle8_v_i8m1(source[i].qs + 32 * slice, lanes);
            const auto rows = __riscv_vrgather_vv_i8m1(interleaved, order, lanes);
            __riscv_vse8_v_i8m1(dest[i].slice[slice], rows, lanes);
        }
    }
}

inline void pack_weight(const block<4,32> *source, PackedWeight *dest, int count, int column) {
    const auto order = __riscv_vle16_v_u16m2(weight_order, lanes);
    for (int block_index = 0; block_index < count; ++block_index) {
        for (int slice = 0; slice < 2; ++slice) {
            for (int group = 0; group < 4; ++group) {
                const auto *data = source[block_index].qs + 256 * slice + column + 4 * group;
                const auto nibbles = __riscv_vluxei16_v_i8m1(data, order, lanes);
                const auto lower = __riscv_vsra_vx_i8m1(__riscv_vsll_vx_i8m1(nibbles, 4, lanes), 4, lanes);
                const auto upper = __riscv_vsra_vx_i8m1(nibbles, 4, lanes);
                __riscv_vse8_v_i8m1(dest[block_index].slice[slice][group], lower, lanes);
                __riscv_vse8_v_i8m1(dest[block_index].slice[slice + 2][group], upper, lanes);
            }
        }
    }
}
}
