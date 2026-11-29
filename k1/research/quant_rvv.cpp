#include "repack.h"

#include <cmath>
#include <cstring>
#include <riscv_vector.h>

// Returns false for inputs that require the original scalar implementation.
extern "C" bool qwen_quantize_four_q8_rvv(const float *input, void *output, int64_t k) {
    if (k <= 0 || k % 32 != 0 || __riscv_vsetvlmax_e32m4() != 32) return false;
    auto *dest = static_cast<block_q8_0x4 *>(output);
    constexpr size_t vl = 32;
    const auto zero = __riscv_vfmv_v_f_f32m1(0.f, 1);
    for (int64_t block = 0; block < k / 32; ++block) {
        for (int row = 0; row < 4; ++row) {
            const auto values = __riscv_vle32_v_f32m4(input + row * k + block * 32, vl);
            const auto nan = __riscv_vmfne_vv_f32m4_b8(values, values, vl);
            const auto absolute = __riscv_vfsgnjx_vv_f32m4(values, values, vl);
            const auto max_value = __riscv_vfredmax_vs_f32m4_f32m1(absolute, zero, vl);
            const float amax = __riscv_vfmv_f_s_f32m1_f32(max_value);
            const float scale = amax / 127.f;
            const float inverse = scale ? 1.f / scale : 0.f;
            if (__riscv_vcpop_m_b8(nan, vl) || !std::isfinite(scale) || !std::isfinite(inverse)) return false;

            const _Float16 stored_scale = static_cast<_Float16>(scale);
            std::memcpy(&dest[block].d[row], &stored_scale, sizeof(stored_scale));
            const auto scaled = __riscv_vfmul_vf_f32m4(values, inverse, vl);
            // RMM is rounding to nearest with ties to maximum magnitude, as in roundf.
            const auto rounded = __riscv_vfncvt_x_f_w_i16m2_rm(scaled, __RISCV_FRM_RMM, vl);
            const auto codes = __riscv_vnsra_wx_i8m1(rounded, 0, vl);
            __riscv_vsse8_v_i8m1(dest[block].qs + row, 4, codes, vl);
        }
    }
    return true;
}
