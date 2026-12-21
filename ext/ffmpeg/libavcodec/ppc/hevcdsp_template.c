/*
 * Copyright (c) Alexandra Hajkova
 * Copyright (c) 2026 HEVC-PS3 Project
 *
 * This file is part of FFmpeg.
 *
 * FFmpeg is free software; you can redistribute it and/or
 * modify it under the terms of the GNU Lesser General Public
 * License as published by the Free Software Foundation; either
 * version 2.1 of the License, or (at your option) any later version.
 *
 * FFmpeg is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
 * Lesser General Public License for more details.
 */

static void HEVC_PPC_FN(ff_hevc_idct_4x4)(int16_t *coeffs, int col_limit)
{
    const int shift = 7;
    const int shift2 = 20 - BIT_DEPTH;
    vec_s32 res[4];
    vec_s16 res_packed[2];
    vec_s16 src_01 = vec_ld(0, coeffs);
    vec_s16 src_23 = vec_ld(16, coeffs);

    (void)col_limit;

    transform4x4(src_01, src_23, res, shift, coeffs);
    scale(res, res_packed, shift);
    src_01 = vec_perm(res_packed[0], res_packed[1], mask[0]);
    src_23 = vec_perm(res_packed[0], res_packed[1], mask[1]);

    transform4x4(src_01, src_23, res, shift2, coeffs);
    scale(res, res_packed, shift2);
    src_01 = vec_perm(res_packed[0], res_packed[1], mask[0]);
    src_23 = vec_perm(res_packed[0], res_packed[1], mask[1]);

    vec_st(src_01, 0, coeffs);
    vec_st(src_23, 16, coeffs);
}

static void HEVC_PPC_FN(ff_hevc_transform_4x4_luma)(int16_t *coeffs)
{
    const int shift1 = 7;
    const int shift2 = 20 - BIT_DEPTH;
    vec_s32 res[4];
    vec_s16 res_packed[2];
    vec_s16 src_01 = vec_ld(0, coeffs);
    vec_s16 src_23 = vec_ld(16, coeffs);

    transform4x4_dst(src_01, src_23, res, shift1);
    res_packed[0] = vec_packs(res[0], res[1]);
    res_packed[1] = vec_packs(res[2], res[3]);
    src_01 = vec_perm(res_packed[0], res_packed[1], mask[0]);
    src_23 = vec_perm(res_packed[0], res_packed[1], mask[1]);

    transform4x4_dst(src_01, src_23, res, shift2);
    res_packed[0] = vec_packs(res[0], res[1]);
    res_packed[1] = vec_packs(res[2], res[3]);
    src_01 = vec_perm(res_packed[0], res_packed[1], mask[0]);
    src_23 = vec_perm(res_packed[0], res_packed[1], mask[1]);

    vec_st(src_01, 0, coeffs);
    vec_st(src_23, 16, coeffs);
}

static void HEVC_PPC_FN(ff_hevc_idct_8x8)(int16_t *coeffs, int col_limit)
{
    (void)col_limit;
    vec_s16 r[8];
    vec_s32 hi[8], lo[8], sh_hi[8], sh_lo[8];

    for (int i = 0; i < 8; i++)
        r[i] = vec_ld(i * 16, coeffs);

    /* Column pass (shift = 7) */
    idct8_8cols(r, hi, lo);
    vec_s32_shift_pair(hi, lo, sh_hi, sh_lo, 8, 7);
    for (int i = 0; i < 8; i++)
        r[i] = vec_packs(sh_hi[i], sh_lo[i]);

    TRANSPOSE8(r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7]);

    /* Row pass (shift = 20 - BIT_DEPTH) */
    idct8_8cols(r, hi, lo);
    vec_s32_shift_pair(hi, lo, sh_hi, sh_lo, 8, 20 - BIT_DEPTH);
    for (int i = 0; i < 8; i++)
        r[i] = vec_packs(sh_hi[i], sh_lo[i]);

    TRANSPOSE8(r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7]);

    for (int i = 0; i < 8; i++)
        vec_st(r[i], i * 16, coeffs);
}

static void HEVC_PPC_FN(ff_hevc_idct_16x16)(int16_t *coeffs, int col_limit)
{
    int limit  = FFMIN(col_limit, 16);
    int limit2 = FFMIN(col_limit + 4, 16);
    vec_s16 col[16], out[16];

    /* Pass 1: Columns in 2 chunks of 8 */
    for (int c = 0; c < 16; c += 8) {
        if (c >= limit)
            break;
        int end = limit2 - (c > 0 ? ((c - 1) >> 2) * 4 : 0);
        if (end < 4) end = 4;
        if (limit2 == 16) end = 16;
        for (int i = 0; i < 16; i++)
            col[i] = vec_ld(0, coeffs + i * 16 + c);
        idct16_8cols(col, end, 7, out);
        for (int i = 0; i < 16; i++)
            vec_st(out[i], 0, coeffs + i * 16 + c);
    }

    transpose_square_16_32(coeffs, 16);

    /* Pass 2: Rows (transposed into columns) */
    for (int c = 0; c < 16; c += 8) {
        for (int i = 0; i < 16; i++)
            col[i] = vec_ld(0, coeffs + i * 16 + c);
        idct16_8cols(col, limit, 20 - BIT_DEPTH, out);
        for (int i = 0; i < 16; i++)
            vec_st(out[i], 0, coeffs + i * 16 + c);
    }

    transpose_square_16_32(coeffs, 16);
}

static void HEVC_PPC_FN(ff_hevc_idct_32x32)(int16_t *coeffs, int col_limit)
{
    int limit  = FFMIN(col_limit, 32);
    int limit2 = FFMIN(col_limit + 4, 32);
    vec_s16 col[32], out[32];

    for (int c = 0; c < 32; c += 8) {
        if (c >= limit)
            break;
        int end = limit2 - (c > 0 ? ((c - 1) >> 2) * 4 : 0);
        if (end < 4) end = 4;
        if (limit2 == 32) end = 32;
        for (int i = 0; i < 32; i++)
            col[i] = vec_ld(0, coeffs + i * 32 + c);
        idct32_8cols(col, end, 7, out);
        for (int i = 0; i < 32; i++)
            vec_st(out[i], 0, coeffs + i * 32 + c);
    }

    transpose_square_16_32(coeffs, 32);

    for (int c = 0; c < 32; c += 8) {
        for (int i = 0; i < 32; i++)
            col[i] = vec_ld(0, coeffs + i * 32 + c);
        idct32_8cols(col, limit, 20 - BIT_DEPTH, out);
        for (int i = 0; i < 32; i++)
            vec_st(out[i], 0, coeffs + i * 32 + c);
    }

    transpose_square_16_32(coeffs, 32);
}

#define IDCT_DC_ALTIVEC(H) \
static void HEVC_PPC_FN(ff_hevc_idct_ ## H ## x ## H ## _dc)(int16_t *coeffs) \
{ \
    const int shift = 14 - BIT_DEPTH; \
    const int add   = 1 << (shift - 1); \
    const int16_t val = (int16_t)((((coeffs[0] + 1) >> 1) + add) >> shift); \
    const vec_s16 vc  = splat_s16_const(val); \
    const int vecs    = (H * H) >> 3; \
    for (int i = 0; i < vecs; i++) \
        vec_st(vc, i * 16, coeffs); \
}

IDCT_DC_ALTIVEC(4)
IDCT_DC_ALTIVEC(8)
IDCT_DC_ALTIVEC(16)
IDCT_DC_ALTIVEC(32)
#undef IDCT_DC_ALTIVEC

static void HEVC_PPC_FN(ff_hevc_dequant)(int16_t *coeffs, int16_t log2_size)
{
    int shift = 15 - BIT_DEPTH - log2_size;
    if (shift <= 0)
        return;

    int total = 1 << (2 * log2_size);
    vec_u32 v_sh  = hevc_v_sh[shift];
    vec_s32 v_off = hevc_v_add[shift];

    for (int i = 0; i < total; i += 8) {
        vec_s16 v  = vec_ld(0, coeffs + i);
        vec_s32 hi = vec_sra(vec_add(vec_unpackh(v), v_off), v_sh);
        vec_s32 lo = vec_sra(vec_add(vec_unpackl(v), v_off), v_sh);
        vec_st(vec_packs(hi, lo), 0, coeffs + i);
    }
}

static void HEVC_PPC_FN(ff_hevc_add_residual4x4)(uint8_t *dst8, const int16_t *res, ptrdiff_t stride)
{
    const int max_pix = (1 << BIT_DEPTH) - 1;
#if BIT_DEPTH == 8
    for (int y = 0; y < 4; y++) {
        for (int x = 0; x < 4; x++) {
            int v = dst8[x] + res[x];
            dst8[x] = (uint8_t)(v < 0 ? 0 : (v > max_pix ? max_pix : v));
        }
        dst8 += stride;
        res  += 4;
    }
#else
    for (int y = 0; y < 4; y++) {
        uint16_t *d = (uint16_t *)dst8;
        for (int x = 0; x < 4; x++) {
            int v = d[x] + res[x];
            d[x] = (uint16_t)(v < 0 ? 0 : (v > max_pix ? max_pix : v));
        }
        dst8 += stride;
        res  += 4;
    }
#endif
}

static void HEVC_PPC_FN(ff_hevc_add_residual8x8)(uint8_t *dst8, const int16_t *res, ptrdiff_t stride)
{
#if BIT_DEPTH == 8
    LOAD_ZERO;
    for (int y = 0; y < 8; y++) {
        vec_u8 d8  = unaligned_load(0, dst8);
        vec_s16 d0 = (vec_s16)vec_mergeh(zero_u8v, d8);
        vec_s16 r0 = vec_ld(0, res);
        vec_u8 out = vec_packsu(vec_adds(d0, r0), zero_s16v);
        uint8_t tmp[16] __attribute__((aligned(16)));
        vec_st(out, 0, tmp);
        memcpy(dst8, tmp, 8);
        dst8 += stride;
        res  += 8;
    }
#else
    const vec_s16 v_zero = vec_splat_s16(0);
    static const vec_s16 v_max = { 1023, 1023, 1023, 1023, 1023, 1023, 1023, 1023 };
    for (int y = 0; y < 8; y++) {
        vec_s16 d = (vec_s16)unaligned_load(0, dst8);
        vec_s16 r = vec_ld(0, res);
        vec_s16 s = vec_max(v_zero, vec_min(v_max, vec_adds(d, r)));
        if (((uintptr_t)dst8 & 15) == 0)
            vec_st(s, 0, (int16_t *)dst8);
        else {
            int16_t tmp[8] __attribute__((aligned(16)));
            vec_st(s, 0, tmp);
            memcpy(dst8, tmp, 16);
        }
        dst8 += stride;
        res  += 8;
    }
#endif
}

static av_always_inline void HEVC_PPC_FN(add_res_wide)(uint8_t *dst8, const int16_t *res,
                                                ptrdiff_t stride, int size)
{
#if BIT_DEPTH == 8
    LOAD_ZERO;
    for (int y = 0; y < size; y++) {
        for (int x = 0; x < size; x += 16) {
            vec_u8  d8  = unaligned_load(0, dst8 + x);
            vec_s16 dhi = (vec_s16)vec_mergeh(zero_u8v, d8);
            vec_s16 dlo = (vec_s16)vec_mergel(zero_u8v, d8);
            vec_s16 rhi = vec_ld(0, res + x);
            vec_s16 rlo = vec_ld(16, res + x);
            vec_u8  out = vec_packsu(vec_adds(dhi, rhi), vec_adds(dlo, rlo));
            if (((uintptr_t)(dst8 + x) & 15) == 0)
                vec_st(out, 0, dst8 + x);
            else {
                uint8_t tmp[16] __attribute__((aligned(16)));
                vec_st(out, 0, tmp);
                memcpy(dst8 + x, tmp, 16);
            }
        }
        dst8 += stride;
        res  += size;
    }
#else
    const vec_s16 v_zero = vec_splat_s16(0);
    static const vec_s16 v_max = { 1023, 1023, 1023, 1023, 1023, 1023, 1023, 1023 };
    for (int y = 0; y < size; y++) {
        for (int x = 0; x < size; x += 8) {
            vec_s16 d = (vec_s16)unaligned_load(0, dst8 + (x << 1));
            vec_s16 r = vec_ld(0, res + x);
            vec_s16 s = vec_max(v_zero, vec_min(v_max, vec_adds(d, r)));
            if (((uintptr_t)(dst8 + (x << 1)) & 15) == 0)
                vec_st(s, 0, (int16_t *)(dst8 + (x << 1)));
            else {
                int16_t tmp[8] __attribute__((aligned(16)));
                vec_st(s, 0, tmp);
                memcpy(dst8 + (x << 1), tmp, 16);
            }
        }
        dst8 += stride;
        res  += size;
    }
#endif
}

static void HEVC_PPC_FN(ff_hevc_add_residual16x16)(uint8_t *dst8, const int16_t *res, ptrdiff_t stride)
{
    HEVC_PPC_FN(add_res_wide)(dst8, res, stride, 16);
}

static void HEVC_PPC_FN(ff_hevc_add_residual32x32)(uint8_t *dst8, const int16_t *res, ptrdiff_t stride)
{
    HEVC_PPC_FN(add_res_wide)(dst8, res, stride, 32);
}
