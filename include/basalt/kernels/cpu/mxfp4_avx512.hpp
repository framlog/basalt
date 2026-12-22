// include/basalt/kernels/cpu/mxfp4_avx512.hpp - AVX-512 VNNI multi-token dot products for MXFP4 expert rows against
// Q8_0 activations, bitwise equal per token to ggml's single-token MXFP4 dot.
#pragma once

#include <cstddef>
#include <cstdint>

#include "basalt/kernels/cpu/swiglu.hpp"

namespace basalt::kernels::cpu {

/// Whether a layer's geometry fits these kernels (rows a multiple of 64 values, at most 16384).
bool mxfp4_512_fits(int n_embd, int n_ff) noexcept;

/// ff[t][r] = swiglu(glu, gate_r . a[t], up_r . a[t]) for rows [r0, r1); gate rows at blob, up at blob + up_off.
void mxfp4_512_gu_rows(const uint8_t* blob, size_t gu_row, size_t up_off, int n, const SwiGlu& glu,
                       const void* const* act, int nt, float* const* ff, int r0, int r1);

/// out[t][r] = w_r . a[t] for rows [r0, r1).
void mxfp4_512_down_rows(const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt, float* const* out,
                         int r0, int r1);

/// Whether a W_down [n_embd][n_ff] can take the column-major layout below (n_embd a multiple of 64, n_ff of 32, both at
/// most 16384). Plain C++ (expert_layout.cpp): every build has it, AVX-512 or not.
bool mxfp4_sparse_down_fits(int n_embd, int n_ff) noexcept;

/// Permutes a row-major MXFP4 W_down [n_embd][n_ff] (block_mxfp4 rows) in place into the column-major layout of
/// mxfp4_512_sparse_down_rows: groups of 32 columns, each the n_embd rows' E8M0 scales then 32 columns of n_embd / 2
/// bytes (column j's byte ch * 32 + k: row ch * 64 + k's code low, row ch * 64 + 32 + k's high). The same
/// n_embd * (n_ff / 32) * 17 bytes; a thread-local copy of one matrix is the only extra memory. Nothing happens unless
/// mxfp4_sparse_down_fits. The CPU sparse rows, the decode kernels (NativeExpertLayout::colmajor_down) and the prompt
/// expert GEMM (Product::colmajor_w4) all read this one layout, so a permuted matrix needs no copy back. Plain C++
/// (expert_layout.cpp): every build has it, AVX-512 or not.
void mxfp4_permute_down_colmajor(uint8_t* down_blob, int n_embd, int n_ff);

/// out[t][r] = sum_c w[r][c] * ff[t][c] in FP32 for rows [r0, r1) (multiples of 64) of a column-major W_down
/// (mxfp4_permute_down_colmajor), reading only the columns where some token's ff[t][c] != 0. AVX-512 only
/// (cpu_avx512_ok); at most 16384 columns.
void mxfp4_512_sparse_down_rows(const uint8_t* w_colmajor, int n_embd, int n_ff, const float* const* ff, int nt,
                                float* const* out, int r0, int r1);

/// The same sparse product with the card's Q8_1 hidden activation. Each `hq[t]` holds n_ff int8 codes followed by
/// n_ff / 32 FP32 scales (rounded through FP16) and n_ff / 32 uint32_t nonzero bitmasks. The group integer dots and
/// eight-warp reduction order are the decode kernel's, making this path bitwise against it rather than merely close in FP32.
void mxfp4_512_sparse_down_rows_q8_1(const uint8_t* w_colmajor, int n_embd, int n_ff, const uint8_t* const* hq, int nt,
                                     float* const* out, int r0, int r1);

/// Quantize `n_ff` (multiple of 32) FP32 hidden activations directly into the sparse Q8_1 layout above (AVX-512 + F16C),
/// bitwise equal to act_quant_q8_1 + FP16-rounded scales + nonzero bitmasks.
void mxfp4_512_sparse_quant_q8_1(const float* src, int n_ff, uint8_t* dst);

}  // namespace basalt::kernels::cpu
