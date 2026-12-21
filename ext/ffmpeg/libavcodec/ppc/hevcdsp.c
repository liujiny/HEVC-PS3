/*
 * SIMD-optimized IDCT, DST, dequant & residual functions for HEVC decoding
 * (Cell Broadband Engine / PowerPC AltiVec VMX)
 *
 * Copyright (c) Alexandra Hajkova
 * Copyright (c) 2026 HEVC-PS3 Project (8x8/16x16/32x32/DC/DST/dequant/residual)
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

#include <stdlib.h>
#include <string.h>

#include "config.h"

#include "libavutil/attributes.h"
#include "libavutil/cpu.h"
#include "libavutil/macros.h"
#include "libavutil/ppc/cpu.h"
#include "libavutil/ppc/util_altivec.h"

#include "libavcodec/hevc/dsp.h"

void ff_hevc_mc_init_ppc(HEVCDSPContext *c, const int bit_depth);
uint32_t ff_hevc_ppc_skip_mask = 0;

#if HAVE_ALTIVEC
static const vec_s16 trans4[4] = {
    { 64,  64, 64,  64, 64,  64, 64,  64 },
    { 83,  36, 83,  36, 83,  36, 83,  36 },
    { 64, -64, 64, -64, 64, -64, 64, -64 },
    { 36, -83, 36, -83, 36, -83, 36, -83 },
};

/* Transposed 4x4 HEVC Luma DST-VII weights paired for vec_msums(s02, ...) / vec_msums(s13, ...) */
static const vec_s16 dst4_even[4] = {
    { 29,  84, 29,  84, 29,  84, 29,  84 }, /* d0: 29*s0 + 84*s2 */
    { 55, -29, 55, -29, 55, -29, 55, -29 }, /* d1: 55*s0 - 29*s2 */
    { 74, -74, 74, -74, 74, -74, 74, -74 }, /* d2: 74*s0 - 74*s2 */
    { 84,  55, 84,  55, 84,  55, 84,  55 }, /* d3: 84*s0 + 55*s2 */
};
static const vec_s16 dst4_odd[4] = {
    {  74,  55,  74,  55,  74,  55,  74,  55 }, /* d0: +74*s1 + 55*s3 */
    {  74, -84,  74, -84,  74, -84,  74, -84 }, /* d1: +74*s1 - 84*s3 */
    {   0,  74,   0,  74,   0,  74,   0,  74 }, /* d2:  +0*s1 + 74*s3 */
    { -74, -29, -74, -29, -74, -29, -74, -29 }, /* d3: -74*s1 - 29*s3 */
};

static const vec_s16 idct_odd8[4][2] = {
    { { 89,  75, 89,  75, 89,  75, 89,  75 }, {  50,  18,  50,  18,  50,  18,  50,  18 } },
    { { 75, -18, 75, -18, 75, -18, 75, -18 }, { -89, -50, -89, -50, -89, -50, -89, -50 } },
    { { 50, -89, 50, -89, 50, -89, 50, -89 }, {  18,  75,  18,  75,  18,  75,  18,  75 } },
    { { 18, -50, 18, -50, 18, -50, 18, -50 }, {  75, -89,  75, -89,  75, -89,  75, -89 } },
};

/* Odd rows of HEVC transform[32][32] for H=16 (transform[2*j][i]) and H=32 (transform[j][i]) */
static const int8_t hevc_idct_mat[32][32] = {
    { 64,  64,  64,  64,  64,  64,  64,  64,  64,  64,  64,  64,  64,  64,  64,  64,
      64,  64,  64,  64,  64,  64,  64,  64,  64,  64,  64,  64,  64,  64,  64,  64 },
    { 90,  90,  88,  85,  82,  78,  73,  67,  61,  54,  46,  38,  31,  22,  13,   4,
      -4, -13, -22, -31, -38, -46, -54, -61, -67, -73, -78, -82, -85, -88, -90, -90 },
    { 90,  87,  80,  70,  57,  43,  25,   9,  -9, -25, -43, -57, -70, -80, -87, -90,
     -90, -87, -80, -70, -57, -43, -25,  -9,   9,  25,  43,  57,  70,  80,  87,  90 },
    { 90,  82,  67,  46,  22,  -4, -31, -54, -73, -85, -90, -88, -78, -61, -38, -13,
      13,  38,  61,  78,  88,  90,  85,  73,  54,  31,   4, -22, -46, -67, -82, -90 },
    { 89,  75,  50,  18, -18, -50, -75, -89, -89, -75, -50, -18,  18,  50,  75,  89,
      89,  75,  50,  18, -18, -50, -75, -89, -89, -75, -50, -18,  18,  50,  75,  89 },
    { 88,  67,  31, -13, -54, -82, -90, -78, -46,  -4,  38,  73,  90,  85,  61,  22,
     -22, -61, -85, -90, -73, -38,   4,  46,  78,  90,  82,  54,  13, -31, -67, -88 },
    { 87,  57,   9, -43, -80, -90, -70, -25,  25,  70,  90,  80,  43,  -9, -57, -87,
     -87, -57,  -9,  43,  80,  90,  70,  25, -25, -70, -90, -80, -43,   9,  57,  87 },
    { 85,  46, -13, -67, -90, -73, -22,  38,  82,  88,  54,  -4, -61, -90, -78, -31,
      31,  78,  90,  61,   4, -54, -88, -82, -38,  22,  73,  90,  67,  13, -46, -85 },
    { 83,  36, -36, -83, -83, -36,  36,  83,  83,  36, -36, -83, -83, -36,  36,  83,
      83,  36, -36, -83, -83, -36,  36,  83,  83,  36, -36, -83, -83, -36,  36,  83 },
    { 82,  22, -54, -90, -61,  13,  78,  85,  31, -46, -90, -67,   4,  73,  88,  38,
     -38, -88, -73,  -4,  67,  90,  46, -31, -85, -78, -13,  61,  90,  54, -22, -82 },
    { 80,   9, -70, -87, -25,  57,  90,  43, -43, -90, -57,  25,  87,  70,  -9, -80,
     -80,  -9,  70,  87,  25, -57, -90, -43,  43,  90,  57, -25, -87, -70,   9,  80 },
    { 78,  -4, -82, -73,  13,  85,  67, -22, -88, -61,  31,  90,  54, -38, -90, -46,
      46,  90,  38, -54, -90, -31,  61,  88,  22, -67, -85, -13,  73,  82,   4, -78 },
    { 75, -18, -89, -50,  50,  89,  18, -75, -75,  18,  89,  50, -50, -89, -18,  75,
      75, -18, -89, -50,  50,  89,  18, -75, -75,  18,  89,  50, -50, -89, -18,  75 },
    { 73, -31, -90, -22,  78,  67, -38, -90, -13,  82,  61, -46, -88,  -4,  85,  54,
     -54, -85,   4,  88,  46, -61, -82,  13,  90,  38, -67, -78,  22,  90,  31, -73 },
    { 70, -43, -87,   9,  90,  25, -80, -57,  57,  80, -25, -90,  -9,  87,  43, -70,
     -70,  43,  87,  -9, -90, -25,  80,  57, -57, -80,  25,  90,   9, -87, -43,  70 },
    { 67, -54, -78,  38,  85, -22, -90,   4,  90,  13, -88, -31,  82,  46, -73, -61,
      61,  73, -46, -82,  31,  88, -13, -90,  -4,  90,  22, -85, -38,  78,  54, -67 },
    { 64, -64, -64,  64,  64, -64, -64,  64,  64, -64, -64,  64,  64, -64, -64,  64,
      64, -64, -64,  64,  64, -64, -64,  64,  64, -64, -64,  64,  64, -64, -64,  64 },
    { 61, -73, -46,  82,  31, -88, -13,  90,  -4, -90,  22,  85, -38, -78,  54,  67,
     -67, -54,  78,  38, -85, -22,  90,   4, -90,  13,  88, -31, -82,  46,  73, -61 },
    { 57, -80, -25,  90,  -9, -87,  43,  70, -70, -43,  87,   9, -90,  25,  80, -57,
     -57,  80,  25, -90,   9,  87, -43, -70,  70,  43, -87,  -9,  90, -25, -80,  57 },
    { 54, -85,  -4,  88, -46, -61,  82,  13, -90,  38,  67, -78, -22,  90, -31, -73,
      73,  31, -90,  22,  78, -67, -38,  90, -13, -82,  61,  46, -88,   4,  85, -54 },
    { 50, -89,  18,  75, -75, -18,  89, -50, -50,  89, -18, -75,  75,  18, -89,  50,
      50, -89,  18,  75, -75, -18,  89, -50, -50,  89, -18, -75,  75,  18, -89,  50 },
    { 46, -90,  38,  54, -90,  31,  61, -88,  22,  67, -85,  13,  73, -82,   4,  78,
     -78,  -4,  82, -73, -13,  85, -67, -22,  88, -61, -31,  90, -54, -38,  90, -46 },
    { 43, -90,  57,  25, -87,  70,   9, -80,  80,  -9, -70,  87, -25, -57,  90, -43,
     -43,  90, -57, -25,  87, -70,  -9,  80, -80,   9,  70, -87,  25,  57, -90,  43 },
    { 38, -88,  73,  -4, -67,  90, -46, -31,  85, -78,  13,  61, -90,  54,  22, -82,
      82, -22, -54,  90, -61, -13,  78, -85,  31,  46, -90,  67,   4, -73,  88, -38 },
    { 36, -83,  83, -36, -36,  83, -83,  36,  36, -83,  83, -36, -36,  83, -83,  36,
      36, -83,  83, -36, -36,  83, -83,  36,  36, -83,  83, -36, -36,  83, -83,  36 },
    { 31, -78,  90, -61,   4,  54, -88,  82, -38, -22,  73, -90,  67, -13, -46,  85,
     -85,  46,  13, -67,  90, -73,  22,  38, -82,  88, -54,  -4,  61, -90,  78, -31 },
    { 25, -70,  90, -80,  43,   9, -57,  87, -87,  57,  -9, -43,  80, -90,  70, -25,
     -25,  70, -90,  80, -43,  -9,  57, -87,  87, -57,   9,  43, -80,  90, -70,  25 },
    { 22, -61,  85, -90,  73, -38,  -4,  46, -78,  90, -82,  54, -13, -31,  67, -88,
      88, -67,  31,  13, -54,  82, -90,  78, -46,   4,  38, -73,  90, -85,  61, -22 },
    { 18, -50,  75, -89,  89, -75,  50, -18, -18,  50, -75,  89, -89,  75, -50,  18,
      18, -50,  75, -89,  89, -75,  50, -18, -18,  50, -75,  89, -89,  75, -50,  18 },
    { 13, -38,  61, -78,  88, -90,  85, -73,  54, -31,   4,  22, -46,  67, -82,  90,
     -90,  82, -67,  46, -22,  -4,  31, -54,  73, -85,  90, -88,  78, -61,  38, -13 },
    {  9, -25,  43, -57,  70, -80,  87, -90,  90, -87,  80, -70,  57, -43,  25,  -9,
      -9,  25, -43,  57, -70,  80, -87,  90, -90,  87, -80,  70, -57,  43, -25,   9 },
    {  4, -13,  22, -31,  38, -46,  54, -61,  67, -73,  78, -82,  85, -88,  90, -90,
      90, -90,  88, -85,  82, -78,  73, -67,  61, -54,  46, -38,  31, -22,  13,  -4 },
};

static const vec_u8 mask[2] = {
    { 0x00, 0x01, 0x08, 0x09, 0x10, 0x11, 0x18, 0x19, 0x02, 0x03, 0x0A, 0x0B, 0x12, 0x13, 0x1A, 0x1B },
    { 0x04, 0x05, 0x0C, 0x0D, 0x14, 0x15, 0x1C, 0x1D, 0x06, 0x07, 0x0E, 0x0F, 0x16, 0x17, 0x1E, 0x1F },
};

static const vec_u32 hevc_v_sh[16] = {
    { 0, 0, 0, 0 },     { 1, 1, 1, 1 },     { 2, 2, 2, 2 },     { 3, 3, 3, 3 },
    { 4, 4, 4, 4 },     { 5, 5, 5, 5 },     { 6, 6, 6, 6 },     { 7, 7, 7, 7 },
    { 8, 8, 8, 8 },     { 9, 9, 9, 9 },     { 10, 10, 10, 10 }, { 11, 11, 11, 11 },
    { 12, 12, 12, 12 }, { 13, 13, 13, 13 }, { 14, 14, 14, 14 }, { 15, 15, 15, 15 },
};

static const vec_s32 hevc_v_add[16] = {
    { 0, 0, 0, 0 },       { 1, 1, 1, 1 },       { 2, 2, 2, 2 },       { 4, 4, 4, 4 },
    { 8, 8, 8, 8 },       { 16, 16, 16, 16 },   { 32, 32, 32, 32 },   { 64, 64, 64, 64 },
    { 128, 128, 128, 128 },   { 256, 256, 256, 256 },   { 512, 512, 512, 512 },   { 1024, 1024, 1024, 1024 },
    { 2048, 2048, 2048, 2048 }, { 4096, 4096, 4096, 4096 }, { 8192, 8192, 8192, 8192 }, { 16384, 16384, 16384, 16384 },
};

static vec_s16 hevc_idct_vec[32][16];
static int hevc_idct_vec_ready = 0;

static av_always_inline void vec_s32_shift_pair(vec_s32 out_hi[4], vec_s32 out_lo[4],
                                                vec_s32 *hi, vec_s32 *lo,
                                                int n, int shift)
{
    const vec_u32 v_sh  = hevc_v_sh[shift];
    const vec_s32 v_add = hevc_v_add[shift];
    for (int i = 0; i < n; i++) {
        hi[i] = vec_sra(vec_add(out_hi[i], v_add), v_sh);
        lo[i] = vec_sra(vec_add(out_lo[i], v_add), v_sh);
    }
}

static av_always_inline void transform4x4(vec_s16 src_01, vec_s16 src_23,
                                          vec_s32 res[4], const int shift,
                                          int16_t *coeffs)
{
    (void)coeffs;
    vec_s16 src_02, src_13;
    vec_s32 zero = vec_splat_s32(0);
    vec_s32 e0, o0, e1, o1;
    vec_s32 add;

    src_13 = vec_mergel(src_01, src_23);
    src_02 = vec_mergeh(src_01, src_23);

    e0 = vec_msums(src_02, trans4[0], zero);
    o0 = vec_msums(src_13, trans4[1], zero);
    e1 = vec_msums(src_02, trans4[2], zero);
    o1 = vec_msums(src_13, trans4[3], zero);

    switch(shift) {
    case  7: add = vec_sl(vec_splat_s32(1), vec_splat_u32( 7 - 1)); break;
    case 10: add = vec_sl(vec_splat_s32(1), vec_splat_u32(10 - 1)); break;
    case 12: add = vec_sl(vec_splat_s32(1), vec_splat_u32(12 - 1)); break;
    default: abort();
    }

    e0 = vec_add(e0, add);
    e1 = vec_add(e1, add);

    res[0] = vec_add(e0, o0);
    res[1] = vec_add(e1, o1);
    res[2] = vec_sub(e1, o1);
    res[3] = vec_sub(e0, o0);
}

static av_always_inline void transform4x4_dst(vec_s16 src_01, vec_s16 src_23,
                                              vec_s32 res[4], const int shift)
{
    vec_s16 src_02 = vec_mergeh(src_01, src_23);
    vec_s16 src_13 = vec_mergel(src_01, src_23);
    const vec_u32 v_sh  = hevc_v_sh[shift];
    const vec_s32 v_add = hevc_v_add[shift];

    for (int r = 0; r < 4; r++) {
        vec_s32 s = vec_msums(src_02, dst4_even[r], v_add);
        s = vec_msums(src_13, dst4_odd[r], s);
        res[r] = vec_sra(s, v_sh);
    }
}

static av_always_inline void scale(vec_s32 res[4], vec_s16 res_packed[2],
                                   const int shift)
{
    int i;
    vec_u32 v_shift;

    switch(shift) {
    case  7: v_shift = vec_splat_u32(7) ; break;
    case 10: v_shift = vec_splat_u32(10); break;
    case 12: v_shift = vec_splat_u32(12); break;
    default: abort();
    }

    for (i = 0; i < 4; i++)
        res[i] = vec_sra(res[i], v_shift);

    res_packed[0] = vec_packs(res[0], res[1]);
    res_packed[1] = vec_packs(res[2], res[3]);
}

/* Computes 4-point unscaled IDCT in 32-bit for 4 columns (`hi` or `lo` merge) */
static av_always_inline void idct4_cols(vec_s16 p02, vec_s16 p13,
                                        vec_s32 out[4])
{
    const vec_s32 zero = vec_splat_s32(0);
    vec_s32 e0 = vec_msums(p02, trans4[0], zero);
    vec_s32 e1 = vec_msums(p02, trans4[2], zero);
    vec_s32 o0 = vec_msums(p13, trans4[1], zero);
    vec_s32 o1 = vec_msums(p13, trans4[3], zero);
    out[0] = vec_add(e0, o0);
    out[1] = vec_add(e1, o1);
    out[2] = vec_sub(e1, o1);
    out[3] = vec_sub(e0, o0);
}

/* Computes 8-point unscaled IDCT in 32-bit for 8 columns */
static av_always_inline void idct8_8cols(const vec_s16 s[8],
                                         vec_s32 out_hi[8], vec_s32 out_lo[8])
{
    const vec_s32 zero = vec_splat_s32(0);
    vec_s32 e_hi[4], e_lo[4];
    vec_s16 o13_h = vec_mergeh(s[1], s[3]), o57_h = vec_mergeh(s[5], s[7]);
    vec_s16 o13_l = vec_mergel(s[1], s[3]), o57_l = vec_mergel(s[5], s[7]);

    idct4_cols(vec_mergeh(s[0], s[4]), vec_mergeh(s[2], s[6]), e_hi);
    idct4_cols(vec_mergel(s[0], s[4]), vec_mergel(s[2], s[6]), e_lo);

    for (int i = 0; i < 4; i++) {
        vec_s32 oh = vec_msums(o13_h, idct_odd8[i][0], zero);
        oh = vec_msums(o57_h, idct_odd8[i][1], oh);
        vec_s32 ol = vec_msums(o13_l, idct_odd8[i][0], zero);
        ol = vec_msums(o57_l, idct_odd8[i][1], ol);

        out_hi[i]     = vec_add(e_hi[i], oh);
        out_hi[7 - i] = vec_sub(e_hi[i], oh);
        out_lo[i]     = vec_add(e_lo[i], ol);
        out_lo[7 - i] = vec_sub(e_lo[i], ol);
    }
}

static av_always_inline vec_s16 splat_s16_const(int16_t v)
{
    vec_s16 r;
    int16_t tmp[8] __attribute__((aligned(16))) = { v, v, v, v, v, v, v, v };
    r = vec_ld(0, tmp);
    return r;
}

static av_always_inline void transpose_8x8_block(int16_t *p, int stride)
{
    vec_s16 r0 = vec_ld(0, p + 0 * stride);
    vec_s16 r1 = vec_ld(0, p + 1 * stride);
    vec_s16 r2 = vec_ld(0, p + 2 * stride);
    vec_s16 r3 = vec_ld(0, p + 3 * stride);
    vec_s16 r4 = vec_ld(0, p + 4 * stride);
    vec_s16 r5 = vec_ld(0, p + 5 * stride);
    vec_s16 r6 = vec_ld(0, p + 6 * stride);
    vec_s16 r7 = vec_ld(0, p + 7 * stride);
    TRANSPOSE8(r0, r1, r2, r3, r4, r5, r6, r7);
    vec_st(r0, 0, p + 0 * stride);
    vec_st(r1, 0, p + 1 * stride);
    vec_st(r2, 0, p + 2 * stride);
    vec_st(r3, 0, p + 3 * stride);
    vec_st(r4, 0, p + 4 * stride);
    vec_st(r5, 0, p + 5 * stride);
    vec_st(r6, 0, p + 6 * stride);
    vec_st(r7, 0, p + 7 * stride);
}

static av_always_inline void swap_transpose_8x8_blocks(int16_t *a, int16_t *b, int stride)
{
    vec_s16 a0 = vec_ld(0, a + 0 * stride), a1 = vec_ld(0, a + 1 * stride);
    vec_s16 a2 = vec_ld(0, a + 2 * stride), a3 = vec_ld(0, a + 3 * stride);
    vec_s16 a4 = vec_ld(0, a + 4 * stride), a5 = vec_ld(0, a + 5 * stride);
    vec_s16 a6 = vec_ld(0, a + 6 * stride), a7 = vec_ld(0, a + 7 * stride);
    vec_s16 b0 = vec_ld(0, b + 0 * stride), b1 = vec_ld(0, b + 1 * stride);
    vec_s16 b2 = vec_ld(0, b + 2 * stride), b3 = vec_ld(0, b + 3 * stride);
    vec_s16 b4 = vec_ld(0, b + 4 * stride), b5 = vec_ld(0, b + 5 * stride);
    vec_s16 b6 = vec_ld(0, b + 6 * stride), b7 = vec_ld(0, b + 7 * stride);
    TRANSPOSE8(a0, a1, a2, a3, a4, a5, a6, a7);
    TRANSPOSE8(b0, b1, b2, b3, b4, b5, b6, b7);
    vec_st(b0, 0, a + 0 * stride); vec_st(b1, 0, a + 1 * stride);
    vec_st(b2, 0, a + 2 * stride); vec_st(b3, 0, a + 3 * stride);
    vec_st(b4, 0, a + 4 * stride); vec_st(b5, 0, a + 5 * stride);
    vec_st(b6, 0, a + 6 * stride); vec_st(b7, 0, a + 7 * stride);
    vec_st(a0, 0, b + 0 * stride); vec_st(a1, 0, b + 1 * stride);
    vec_st(a2, 0, b + 2 * stride); vec_st(a3, 0, b + 3 * stride);
    vec_st(a4, 0, b + 4 * stride); vec_st(a5, 0, b + 5 * stride);
    vec_st(a6, 0, b + 6 * stride); vec_st(a7, 0, b + 7 * stride);
}

static av_always_inline void transpose_square_16_32(int16_t *p, int N)
{
    for (int by = 0; by < N; by += 8) {
        transpose_8x8_block(p + by * N + by, N);
        for (int bx = by + 8; bx < N; bx += 8)
            swap_transpose_8x8_blocks(p + by * N + bx, p + bx * N + by, N);
    }
}

/* 16-point 1D IDCT across 8 columns using 32-bit accumulators + zero-row skip */
static av_always_inline void idct16_8cols(const vec_s16 s[16], int end, int shift,
                                          vec_s16 out[16])
{
    const vec_s32 zero = vec_splat_s32(0);
    vec_s32 e_hi[8], e_lo[8];
    const vec_s16 even_rows[8] = { s[0], s[2], s[4], s[6], s[8], s[10], s[12], s[14] };
    idct8_8cols(even_rows, e_hi, e_lo);

    vec_s32 o_hi[8], o_lo[8];
    for (int i = 0; i < 8; i++) {
        o_hi[i] = zero;
        o_lo[i] = zero;
    }

    for (int j = 1; j < end; j += 2) {
        vec_s16 s_j = s[j];
        if (vec_all_eq(s_j, (vec_s16)zero))
            continue;
        vec_s16 p0 = vec_mergeh(s_j, (vec_s16)zero);
        vec_s16 p1 = vec_mergel(s_j, (vec_s16)zero);
        const vec_s16 *vrow = hevc_idct_vec[2 * j];
        for (int i = 0; i < 8; i++) {
            vec_s16 vw = vrow[i];
            o_hi[i] = vec_msums(p0, vw, o_hi[i]);
            o_lo[i] = vec_msums(p1, vw, o_lo[i]);
        }
    }

    const vec_u32 v_sh  = hevc_v_sh[shift];
    const vec_s32 v_add = hevc_v_add[shift];
    for (int i = 0; i < 8; i++) {
        vec_s32 a_hi = vec_sra(vec_add(vec_add(e_hi[i], o_hi[i]), v_add), v_sh);
        vec_s32 a_lo = vec_sra(vec_add(vec_add(e_lo[i], o_lo[i]), v_add), v_sh);
        vec_s32 b_hi = vec_sra(vec_add(vec_sub(e_hi[i], o_hi[i]), v_add), v_sh);
        vec_s32 b_lo = vec_sra(vec_add(vec_sub(e_lo[i], o_lo[i]), v_add), v_sh);
        out[i]      = vec_packs(a_hi, a_lo);
        out[15 - i] = vec_packs(b_hi, b_lo);
    }
}

/* 32-point 1D IDCT across 8 columns using 32-bit accumulators + zero-row skip */
static av_always_inline void idct32_8cols(const vec_s16 s[32], int end, int shift,
                                          vec_s16 out[32])
{
    const vec_s32 zero = vec_splat_s32(0);
    vec_s32 e8_hi[8], e8_lo[8], e16_hi[16], e16_lo[16];
    const vec_s16 e_even[8] = { s[0], s[4], s[8], s[12], s[16], s[20], s[24], s[28] };
    idct8_8cols(e_even, e8_hi, e8_lo);

    /* Complete 16-pt even subtransform in 32-bit (register-accumulated over non-zero rows) */
    const int e_end = end / 2;
    vec_s32 o16_hi[8], o16_lo[8];
    for (int i = 0; i < 8; i++) {
        o16_hi[i] = zero;
        o16_lo[i] = zero;
    }
    for (int j = 1; j < e_end; j += 2) {
        vec_s16 s_j = s[2 * j];
        if (vec_all_eq(s_j, (vec_s16)zero))
            continue;
        vec_s16 p0 = vec_mergeh(s_j, (vec_s16)zero);
        vec_s16 p1 = vec_mergel(s_j, (vec_s16)zero);
        const vec_s16 *vrow = hevc_idct_vec[2 * j];
        for (int i = 0; i < 8; i++) {
            vec_s16 vw = vrow[i];
            o16_hi[i] = vec_msums(p0, vw, o16_hi[i]);
            o16_lo[i] = vec_msums(p1, vw, o16_lo[i]);
        }
    }
    for (int i = 0; i < 8; i++) {
        e16_hi[i]      = vec_add(e8_hi[i], o16_hi[i]);
        e16_hi[15 - i] = vec_sub(e8_hi[i], o16_hi[i]);
        e16_lo[i]      = vec_add(e8_lo[i], o16_lo[i]);
        e16_lo[15 - i] = vec_sub(e8_lo[i], o16_lo[i]);
    }

    uint8_t nz_j[16];
    vec_s16 nz_p0[16], nz_p1[16];
    int nnz = 0;
    for (int j = 1; j < end; j += 2) {
        vec_s16 s_j = s[j];
        if (vec_all_eq(s_j, (vec_s16)zero))
            continue;
        nz_j[nnz]  = (uint8_t)j;
        nz_p0[nnz] = vec_mergeh(s_j, (vec_s16)zero);
        nz_p1[nnz] = vec_mergel(s_j, (vec_s16)zero);
        nnz++;
    }

    const vec_u32 v_sh  = hevc_v_sh[shift];
    const vec_s32 v_add = hevc_v_add[shift];

    for (int base_i = 0; base_i < 16; base_i += 8) {
        vec_s32 o_hi[8], o_lo[8];
        for (int i = 0; i < 8; i++) {
            o_hi[i] = zero;
            o_lo[i] = zero;
        }
        for (int k = 0; k < nnz; k++) {
            const vec_s16 p0 = nz_p0[k];
            const vec_s16 p1 = nz_p1[k];
            const vec_s16 *vrow = &hevc_idct_vec[nz_j[k]][base_i];
            for (int i = 0; i < 8; i++) {
                vec_s16 vw = vrow[i];
                o_hi[i] = vec_msums(p0, vw, o_hi[i]);
                o_lo[i] = vec_msums(p1, vw, o_lo[i]);
            }
        }
        for (int i = 0; i < 8; i++) {
            int idx = base_i + i;
            vec_s32 a_hi = vec_sra(vec_add(vec_add(e16_hi[idx], o_hi[i]), v_add), v_sh);
            vec_s32 a_lo = vec_sra(vec_add(vec_add(e16_lo[idx], o_lo[i]), v_add), v_sh);
            vec_s32 b_hi = vec_sra(vec_add(vec_sub(e16_hi[idx], o_hi[i]), v_add), v_sh);
            vec_s32 b_lo = vec_sra(vec_add(vec_sub(e16_lo[idx], o_lo[i]), v_add), v_sh);
            out[idx]      = vec_packs(a_hi, a_lo);
            out[31 - idx] = vec_packs(b_hi, b_lo);
        }
    }
}

#define FUNCDECL(a, depth) a ## _ ## depth ## _altivec
#define FUNC(a, b) FUNCDECL(a, b)
#define HEVC_PPC_FN(a) FUNC(a, BIT_DEPTH)

#define BIT_DEPTH 8
#include "hevcdsp_template.c"
#undef BIT_DEPTH

#define BIT_DEPTH 10
#include "hevcdsp_template.c"
#undef BIT_DEPTH
#endif /* HAVE_ALTIVEC */

av_cold void ff_hevc_dsp_init_ppc(HEVCDSPContext *c, const int bit_depth)
{
#if HAVE_ALTIVEC
    if (!PPC_ALTIVEC(av_get_cpu_flags()) || (ff_hevc_ppc_skip_mask & 0x80000000u))
        return;

    if (!hevc_idct_vec_ready) {
        for (int r = 0; r < 32; r++)
            for (int col = 0; col < 16; col++)
                hevc_idct_vec[r][col] = splat_s16_const(hevc_idct_mat[r][col]);
        hevc_idct_vec_ready = 1;
    }

    const uint32_t m = ff_hevc_ppc_skip_mask;
    if (bit_depth == 8) {
        if (!(m & 0x01u)) {
            c->dequant            = ff_hevc_dequant_8_altivec;
            c->transform_4x4_luma = ff_hevc_transform_4x4_luma_8_altivec;
            c->idct_dc[0]         = ff_hevc_idct_4x4_dc_8_altivec;
            c->idct_dc[1]         = ff_hevc_idct_8x8_dc_8_altivec;
            c->idct_dc[2]         = ff_hevc_idct_16x16_dc_8_altivec;
            c->idct_dc[3]         = ff_hevc_idct_32x32_dc_8_altivec;
            c->add_residual[0]    = ff_hevc_add_residual4x4_8_altivec;
            c->add_residual[1]    = ff_hevc_add_residual8x8_8_altivec;
            c->add_residual[2]    = ff_hevc_add_residual16x16_8_altivec;
            c->add_residual[3]    = ff_hevc_add_residual32x32_8_altivec;
        }
        if (!(m & 0x02u)) {
            c->idct[0]            = ff_hevc_idct_4x4_8_altivec;
            c->idct[1]            = ff_hevc_idct_8x8_8_altivec;
        }
        if (!(m & 0x04u))
            c->idct[2]            = ff_hevc_idct_16x16_8_altivec;
        if (!(m & 0x08u))
            c->idct[3]            = ff_hevc_idct_32x32_8_altivec;
        ff_hevc_mc_init_ppc(c, bit_depth);
    } else if (bit_depth == 10) {
        if (!(m & 0x01u)) {
            c->dequant            = ff_hevc_dequant_10_altivec;
            c->transform_4x4_luma = ff_hevc_transform_4x4_luma_10_altivec;
            c->idct_dc[0]         = ff_hevc_idct_4x4_dc_10_altivec;
            c->idct_dc[1]         = ff_hevc_idct_8x8_dc_10_altivec;
            c->idct_dc[2]         = ff_hevc_idct_16x16_dc_10_altivec;
            c->idct_dc[3]         = ff_hevc_idct_32x32_dc_10_altivec;
            c->add_residual[0]    = ff_hevc_add_residual4x4_10_altivec;
            c->add_residual[1]    = ff_hevc_add_residual8x8_10_altivec;
            c->add_residual[2]    = ff_hevc_add_residual16x16_10_altivec;
            c->add_residual[3]    = ff_hevc_add_residual32x32_10_altivec;
        }
        if (!(m & 0x02u)) {
            c->idct[0]            = ff_hevc_idct_4x4_10_altivec;
            c->idct[1]            = ff_hevc_idct_8x8_10_altivec;
        }
        if (!(m & 0x04u))
            c->idct[2]            = ff_hevc_idct_16x16_10_altivec;
        if (!(m & 0x08u))
            c->idct[3]            = ff_hevc_idct_32x32_10_altivec;
        ff_hevc_mc_init_ppc(c, bit_depth);
    }
#endif /* HAVE_ALTIVEC */
}
