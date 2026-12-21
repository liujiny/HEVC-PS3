/*
 * Cell Broadband Engine / PowerPC AltiVec VMX Intra Prediction for HEVC
 *
 * Accelerates HEVC Planar, DC (including 4x4..16x16 luma boundary filter), and
 * vertical/near-vertical Angular prediction modes (modes 18..34) for 8-bit
 * and 10-bit pixels.
 *
 * Copyright (c) 2026 HEVC-PS3 Project
 *
 * This file is part of FFmpeg.
 *
 * FFmpeg is free software; you can redistribute it and/or
 * modify it under the terms of the GNU Lesser General Public
 * License as published by the Free Software Foundation; either
 * version 2.1 of the License, or (at your option) any later version.
 */

#include <stdint.h>
#include <string.h>

#include "config.h"

#include "libavutil/attributes.h"
#include "libavutil/common.h"
#include "libavutil/cpu.h"
#include "libavutil/ppc/cpu.h"
#include "libavutil/ppc/util_altivec.h"

#include "libavcodec/hevc/hevc.h"
#include "libavcodec/hevc/pred.h"

extern uint32_t ff_hevc_ppc_skip_mask;

#if HAVE_ALTIVEC

static const int8_t ppc_intra_pred_angle[33] = {
     32,  26,  21,  17, 13,  9,  5, 2, 0, -2, -5, -9, -13, -17, -21, -26, -32,
    -26, -21, -17, -13, -9, -5, -2, 0, 2,  5,  9, 13,  17,  21,  26,  32
};

static const int16_t ppc_inv_angle[15] = {
    -4096, -1638, -910, -630, -482, -390, -315, -256,
     -315,  -390, -482, -630, -910, -1638, -4096
};

/* Precomputed planar x-weight pairs { size-1-x, x+1 } for x in [0..31] */
static const vec_s16 planar_wx_8[2] = {
    { 7, 1, 6, 2, 5, 3, 4, 4 },
    { 3, 5, 2, 6, 1, 7, 0, 8 },
};
static const vec_s16 planar_wx_16[4] = {
    { 15,  1, 14,  2, 13,  3, 12,  4 },
    { 11,  5, 10,  6,  9,  7,  8,  8 },
    {  7,  9,  6, 10,  5, 11,  4, 12 },
    {  3, 13,  2, 14,  1, 15,  0, 16 },
};
static const vec_s16 planar_wx_32[8] = {
    { 31,  1, 30,  2, 29,  3, 28,  4 },
    { 27,  5, 26,  6, 25,  7, 24,  8 },
    { 23,  9, 22, 10, 21, 11, 20, 12 },
    { 19, 13, 18, 14, 17, 15, 16, 16 },
    { 15, 17, 14, 18, 13, 19, 12, 20 },
    { 11, 21, 10, 22,  9, 23,  8, 24 },
    {  7, 25,  6, 26,  5, 27,  4, 28 },
    {  3, 29,  2, 30,  1, 31,  0, 32 },
};

static vec_s16 pred_s16_table[33];
static vec_s16 pred_ang_w01[33];
static int pred_vec_tables_ready = 0;

static const vec_s32 pred_v16_s32 = { 16, 16, 16, 16 };
static const vec_u32 pred_planar_sh[6] = {
    { 1, 1, 1, 1 }, { 2, 2, 2, 2 }, { 3, 3, 3, 3 },
    { 4, 4, 4, 4 }, { 5, 5, 5, 5 }, { 6, 6, 6, 6 },
};

static av_cold void init_pred_vec_tables(void)
{
    if (pred_vec_tables_ready)
        return;
    for (int i = 0; i <= 32; i++) {
        int16_t t0[8] __attribute__((aligned(16)));
        int16_t t1[8] __attribute__((aligned(16)));
        for (int k = 0; k < 8; k++)
            t0[k] = (int16_t)i;
        for (int k = 0; k < 4; k++) {
            t1[2 * k + 0] = (int16_t)(32 - i);
            t1[2 * k + 1] = (int16_t)i;
        }
        pred_s16_table[i] = vec_ld(0, t0);
        pred_ang_w01[i]   = vec_ld(0, t1);
    }
    pred_vec_tables_ready = 1;
}

static av_always_inline vec_s16 pred_splat_s16(int16_t v)
{
    int16_t tmp[8] __attribute__((aligned(16))) = { v, v, v, v, v, v, v, v };
    return vec_ld(0, tmp);
}

static av_always_inline vec_s32 pred_splat_s32(int32_t v)
{
    int32_t tmp[4] __attribute__((aligned(16))) = { v, v, v, v };
    return vec_ld(0, tmp);
}

static av_always_inline void pred_store_u8(uint8_t *dst, vec_u8 v, int count)
{
    if (count == 16 && ((uintptr_t)dst & 15) == 0) {
        vec_st(v, 0, dst);
        return;
    }
    uint8_t tmp[16] __attribute__((aligned(16)));
    vec_st(v, 0, tmp);
    memcpy(dst, tmp, (size_t)count);
}

static av_always_inline void pred_store_u16(uint16_t *dst, vec_s16 v, int elems)
{
    if (elems == 8 && ((uintptr_t)dst & 15) == 0) {
        vec_st(v, 0, (int16_t *)dst);
        return;
    }
    int16_t tmp[8] __attribute__((aligned(16)));
    vec_st(v, 0, tmp);
    memcpy(dst, tmp, (size_t)elems * sizeof(uint16_t));
}

/* ---------- Planar Prediction (8-bit & 10-bit) ---------- */

static void pred_planar_4_8_altivec(uint8_t *src, const uint8_t *top,
                                    const uint8_t *left, ptrdiff_t stride)
{
    for (int y = 0; y < 4; y++) {
        int row_c = (y + 1) * left[4] + 4;
        int ly = left[y], tr = top[4], ym = 3 - y;
        src[0] = (uint8_t)((3 * ly + 1 * tr + ym * top[0] + row_c) >> 3);
        src[1] = (uint8_t)((2 * ly + 2 * tr + ym * top[1] + row_c) >> 3);
        src[2] = (uint8_t)((1 * ly + 3 * tr + ym * top[2] + row_c) >> 3);
        src[3] = (uint8_t)((0 * ly + 4 * tr + ym * top[3] + row_c) >> 3);
        src += stride;
    }
}

static void pred_planar_4_10_altivec(uint8_t *_src, const uint8_t *_top,
                                     const uint8_t *_left, ptrdiff_t stride)
{
    uint16_t *src        = (uint16_t *)_src;
    const uint16_t *top  = (const uint16_t *)_top;
    const uint16_t *left = (const uint16_t *)_left;
    ptrdiff_t s = stride;

    for (int y = 0; y < 4; y++) {
        int row_c = (y + 1) * left[4] + 4;
        int ly = left[y], tr = top[4], ym = 3 - y;
        src[0] = (uint16_t)((3 * ly + 1 * tr + ym * top[0] + row_c) >> 3);
        src[1] = (uint16_t)((2 * ly + 2 * tr + ym * top[1] + row_c) >> 3);
        src[2] = (uint16_t)((1 * ly + 3 * tr + ym * top[2] + row_c) >> 3);
        src[3] = (uint16_t)((0 * ly + 4 * tr + ym * top[3] + row_c) >> 3);
        src += s;
    }
}

static av_always_inline void pred_planar_8bit_vec(uint8_t *src, const uint8_t *top,
                                                  const uint8_t *left, ptrdiff_t stride,
                                                  int trafo_size, const vec_s16 *wx)
{
    const vec_u8 zero_u8   = vec_splat_u8(0);
    const vec_s16 zero_s16 = vec_splat_s16(0);
    const int size = 1 << trafo_size;
    const vec_u32 v_sh = pred_planar_sh[trafo_size];
    const int16_t tr = (int16_t)top[size];
    const int32_t ls = (int32_t)left[size];
    const vec_s16 v_tr = pred_splat_s16(tr);
    const vec_s32 v_ls = pred_splat_s32(ls);
    vec_s32 v_rowc = pred_splat_s32(ls + size);

    vec_s16 top16[4];
    for (int g = 0; g < size / 8; g++) {
        vec_u8 t8 = unaligned_load(0, top + g * 8);
        top16[g] = (vec_s16)vec_mergeh(zero_u8, t8);
    }

    for (int y0 = 0; y0 < size; y0 += 8) {
        vec_s16 v_l8 = (vec_s16)vec_mergeh(zero_u8, unaligned_load(0, left + y0));
        for (int r = 0; r < 8; r++) {
            const int y = y0 + r;
            const vec_s16 v_ltr = (vec_s16)vec_splat((vec_s32)vec_mergeh(v_l8, v_tr), 0);
            const vec_s16 v_ym  = pred_s16_table[size - 1 - y];

            for (int g = 0; g < size / 8; g++) {
                vec_s32 h0 = vec_msums(wx[2 * g + 0], v_ltr, v_rowc);
                vec_s32 h1 = vec_msums(wx[2 * g + 1], v_ltr, v_rowc);
                vec_s16 vt = vec_mladd(top16[g], v_ym, zero_s16);
                vec_s32 r0 = vec_sra(vec_add(h0, vec_unpackh(vt)), v_sh);
                vec_s32 r1 = vec_sra(vec_add(h1, vec_unpackl(vt)), v_sh);
                pred_store_u8(src + g * 8, vec_packsu(vec_packs(r0, r1), zero_s16), 8);
            }
            v_l8   = vec_sld(v_l8, v_l8, 2);
            v_rowc = vec_add(v_rowc, v_ls);
            src   += stride;
        }
    }
}

static av_always_inline void pred_planar_10bit_vec(uint8_t *_src, const uint8_t *_top,
                                                   const uint8_t *_left, ptrdiff_t _stride,
                                                   int trafo_size, const vec_s16 *wx)
{
    const vec_s16 zero16 = vec_splat_s16(0);
    uint16_t *src        = (uint16_t *)_src;
    const uint16_t *top  = (const uint16_t *)_top;
    const uint16_t *left = (const uint16_t *)_left;
    ptrdiff_t stride     = _stride;
    const int size       = 1 << trafo_size;
    const vec_u32 v_sh   = pred_planar_sh[trafo_size];
    const int16_t tr     = (int16_t)top[size];
    const int32_t ls     = (int32_t)left[size];
    const vec_s16 v_tr   = pred_splat_s16(tr);
    const vec_s32 v_ls   = pred_splat_s32(ls);
    vec_s32 v_rowc       = pred_splat_s32(ls + size);

    vec_s16 top16[4];
    for (int g = 0; g < size / 8; g++)
        top16[g] = (vec_s16)unaligned_load(0, (const uint8_t *)(top + g * 8));

    for (int y0 = 0; y0 < size; y0 += 8) {
        vec_s16 v_l8 = (vec_s16)unaligned_load(0, (const uint8_t *)(left + y0));
        for (int r = 0; r < 8; r++) {
            const int y = y0 + r;
            const vec_s16 v_ltr = (vec_s16)vec_splat((vec_s32)vec_mergeh(v_l8, v_tr), 0);
            const vec_s16 v_ym  = pred_s16_table[size - 1 - y];

            for (int g = 0; g < size / 8; g++) {
                vec_s32 h0 = vec_msums(wx[2 * g + 0], v_ltr, v_rowc);
                vec_s32 h1 = vec_msums(wx[2 * g + 1], v_ltr, v_rowc);
                vec_s16 vt = vec_mladd(top16[g], v_ym, zero16);
                vec_s32 r0 = vec_sra(vec_add(h0, vec_unpackh(vt)), v_sh);
                vec_s32 r1 = vec_sra(vec_add(h1, vec_unpackl(vt)), v_sh);
                pred_store_u16(src + g * 8, vec_packs(r0, r1), 8);
            }
            v_l8   = vec_sld(v_l8, v_l8, 2);
            v_rowc = vec_add(v_rowc, v_ls);
            src   += stride;
        }
    }
}

static void pred_planar_8_8_altivec(uint8_t *s, const uint8_t *t, const uint8_t *l, ptrdiff_t st)
{
    pred_planar_8bit_vec(s, t, l, st, 3, planar_wx_8);
}
static void pred_planar_16_8_altivec(uint8_t *s, const uint8_t *t, const uint8_t *l, ptrdiff_t st)
{
    pred_planar_8bit_vec(s, t, l, st, 4, planar_wx_16);
}
static void pred_planar_32_8_altivec(uint8_t *s, const uint8_t *t, const uint8_t *l, ptrdiff_t st)
{
    pred_planar_8bit_vec(s, t, l, st, 5, planar_wx_32);
}

static void pred_planar_8_10_altivec(uint8_t *s, const uint8_t *t, const uint8_t *l, ptrdiff_t st)
{
    pred_planar_10bit_vec(s, t, l, st, 3, planar_wx_8);
}
static void pred_planar_16_10_altivec(uint8_t *s, const uint8_t *t, const uint8_t *l, ptrdiff_t st)
{
    pred_planar_10bit_vec(s, t, l, st, 4, planar_wx_16);
}
static void pred_planar_32_10_altivec(uint8_t *s, const uint8_t *t, const uint8_t *l, ptrdiff_t st)
{
    pred_planar_10bit_vec(s, t, l, st, 5, planar_wx_32);
}

/* ---------- DC Prediction (8-bit & 10-bit) ---------- */

static void pred_dc_8_altivec(uint8_t *src, const uint8_t *top, const uint8_t *left,
                              ptrdiff_t stride, int log2_size, int c_idx)
{
    const int size = 1 << log2_size;
    int dc = size;
    for (int i = 0; i < size; i++)
        dc += left[i] + top[i];
    dc >>= log2_size + 1;

    if (size >= 16) {
        uint8_t dc_tmp[16] __attribute__((aligned(16)));
        memset(dc_tmp, dc, sizeof(dc_tmp));
        const vec_u8 v_dc = vec_ld(0, dc_tmp);
        uint8_t *dst = src;
        for (int i = 0; i < size; i++) {
            for (int x = 0; x < size; x += 16)
                pred_store_u8(dst + x, v_dc, 16);
            dst += stride;
        }
    } else {
        uint8_t *dst = src;
        for (int i = 0; i < size; i++) {
            memset(dst, dc, (size_t)size);
            dst += stride;
        }
    }

    if (c_idx == 0 && size < 32) {
        src[0] = (uint8_t)((left[0] + 2 * dc + top[0] + 2) >> 2);
        const int dc3_2 = 3 * dc + 2;
        if (size >= 8) {
            const vec_u8 zero_u8   = vec_splat_u8(0);
            const vec_s16 zero_s16 = vec_splat_s16(0);
            const vec_u16 v_dc3 = (vec_u16)pred_splat_s16((int16_t)dc3_2);
            const vec_u16 v_sh2 = vec_splat_u16(2);
            for (int x = 0; x < size; x += 8) {
                vec_u16 vt = (vec_u16)vec_mergeh(zero_u8, unaligned_load(0, top + x));
                vec_u16 vr = vec_sr(vec_add(vt, v_dc3), v_sh2);
                uint8_t save0 = src[0];
                pred_store_u8(src + x, vec_packsu((vec_s16)vr, zero_s16), 8);
                if (x == 0)
                    src[0] = save0;
            }
        } else {
            for (int x = 1; x < size; x++)
                src[x] = (uint8_t)((top[x] + dc3_2) >> 2);
        }
        for (int y = 1; y < size; y++)
            src[y * stride] = (uint8_t)((left[y] + dc3_2) >> 2);
    }
}

static void pred_dc_10_altivec(uint8_t *_src, const uint8_t *_top, const uint8_t *_left,
                               ptrdiff_t _stride, int log2_size, int c_idx)
{
    uint16_t *src        = (uint16_t *)_src;
    const uint16_t *top  = (const uint16_t *)_top;
    const uint16_t *left = (const uint16_t *)_left;
    ptrdiff_t stride     = _stride;
    const int size       = 1 << log2_size;
    int dc = size;
    for (int i = 0; i < size; i++)
        dc += left[i] + top[i];
    dc >>= log2_size + 1;

    const vec_s16 v_dc = pred_splat_s16((int16_t)dc);
    uint16_t *dst = src;
    for (int i = 0; i < size; i++) {
        if (size >= 8) {
            for (int x = 0; x < size; x += 8)
                pred_store_u16(dst + x, v_dc, 8);
        } else {
            for (int x = 0; x < size; x++)
                dst[x] = (uint16_t)dc;
        }
        dst += stride;
    }

    if (c_idx == 0 && size < 32) {
        src[0] = (uint16_t)((left[0] + 2 * dc + top[0] + 2) >> 2);
        const int dc3_2 = 3 * dc + 2;
        for (int x = 1; x < size; x++)
            src[x] = (uint16_t)((top[x] + dc3_2) >> 2);
        for (int y = 1; y < size; y++)
            src[y * stride] = (uint16_t)((left[y] + dc3_2) >> 2);
    }
}

/* ---------- Angular Prediction Vertical / Near-Vertical (modes >= 18) ---------- */

static av_always_inline void pred_ang_v_8bit(uint8_t *src, const uint8_t *top,
                                             const uint8_t *left, ptrdiff_t stride,
                                             int c_idx, int mode, int size)
{
    const vec_u8 zero_u8   = vec_splat_u8(0);
    const vec_s16 zero_s16 = vec_splat_s16(0);
    const int angle = ppc_intra_pred_angle[mode - 2];
    uint8_t ref_array[3 * 32 + 16];
    uint8_t *ref_tmp = ref_array + size;
    const uint8_t *ref = top - 1;
    const int last = (size * angle) >> 5;

    if (angle < 0 && last < -1) {
        memcpy(ref_tmp, top - 1, (size_t)(size + 1));
        for (int x = last; x <= -1; x++)
            ref_tmp[x] = left[-1 + ((x * ppc_inv_angle[mode - 11] + 128) >> 8)];
        ref = ref_tmp;
    }

    const vec_s16 v_16  = pred_s16_table[16];
    const vec_u16 v_sh5 = vec_splat_u16(5);

    for (int y = 0; y < size; y++) {
        const int idx  = ((y + 1) * angle) >> 5;
        const int fact = ((y + 1) * angle) & 31;
        const uint8_t *rptr = &ref[idx + 1];
        uint8_t *drow = src + y * stride;

        if (fact) {
            const vec_s16 w0 = pred_s16_table[32 - fact];
            const vec_s16 w1 = pred_s16_table[fact];
            int x = 0;
            for (; x + 8 <= size; x += 8) {
                vec_s16 r0 = (vec_s16)vec_mergeh(zero_u8, unaligned_load(0, rptr + x));
                vec_s16 r1 = (vec_s16)vec_mergeh(zero_u8, unaligned_load(0, rptr + x + 1));
                vec_s16 sum = vec_add(vec_mladd(r0, w0, v_16), vec_mladd(r1, w1, zero_s16));
                vec_u8 out  = vec_packsu((vec_s16)vec_sr((vec_u16)sum, v_sh5), zero_s16);
                pred_store_u8(drow + x, out, 8);
            }
            for (; x < size; x++)
                drow[x] = (uint8_t)(((32 - fact) * rptr[x] + fact * rptr[x + 1] + 16) >> 5);
        } else {
            memcpy(drow, rptr, (size_t)size);
        }
    }

    if (mode == 26 && c_idx == 0 && size < 32) {
        for (int y = 0; y < size; y++)
            src[y * stride] = av_clip_uint8(top[0] + ((left[y] - left[-1]) >> 1));
    }
}

static av_always_inline void pred_ang_v_10bit(uint8_t *_src, const uint8_t *_top,
                                              const uint8_t *_left, ptrdiff_t _stride,
                                              int c_idx, int mode, int size)
{
    uint16_t *src        = (uint16_t *)_src;
    const uint16_t *top  = (const uint16_t *)_top;
    const uint16_t *left = (const uint16_t *)_left;
    ptrdiff_t stride     = _stride;

    const int angle = ppc_intra_pred_angle[mode - 2];
    uint16_t ref_array[3 * 32 + 16];
    uint16_t *ref_tmp = ref_array + size;
    const uint16_t *ref = top - 1;
    const int last = (size * angle) >> 5;

    if (angle < 0 && last < -1) {
        memcpy(ref_tmp, top - 1, (size_t)(size + 1) * sizeof(uint16_t));
        for (int x = last; x <= -1; x++)
            ref_tmp[x] = left[-1 + ((x * ppc_inv_angle[mode - 11] + 128) >> 8)];
        ref = ref_tmp;
    }

    const vec_s32 v_16  = pred_v16_s32;
    const vec_u32 v_sh5 = vec_splat_u32(5);

    for (int y = 0; y < size; y++) {
        const int idx  = ((y + 1) * angle) >> 5;
        const int fact = ((y + 1) * angle) & 31;
        const uint16_t *rptr = &ref[idx + 1];
        uint16_t *drow = src + y * stride;

        if (fact) {
            const vec_s16 w01 = pred_ang_w01[fact];
            int x = 0;
            for (; x + 8 <= size; x += 8) {
                vec_s16 r0 = (vec_s16)unaligned_load(0, (const uint8_t *)(rptr + x));
                vec_s16 r1 = (vec_s16)unaligned_load(0, (const uint8_t *)(rptr + x + 1));
                vec_s32 s0 = vec_sra(vec_msums(vec_mergeh(r0, r1), w01, v_16), v_sh5);
                vec_s32 s1 = vec_sra(vec_msums(vec_mergel(r0, r1), w01, v_16), v_sh5);
                pred_store_u16(drow + x, vec_packs(s0, s1), 8);
            }
            for (; x < size; x++)
                drow[x] = (uint16_t)(((32 - fact) * rptr[x] + fact * rptr[x + 1] + 16) >> 5);
        } else {
            memcpy(drow, rptr, (size_t)size * sizeof(uint16_t));
        }
    }

    if (mode == 26 && c_idx == 0 && size < 32) {
        for (int y = 0; y < size; y++)
            src[y * stride] = av_clip_uintp2(top[0] + ((left[y] - left[-1]) >> 1), 10);
    }
}

static av_always_inline void pred_ang_h_8bit(uint8_t *src, const uint8_t *top,
                                             const uint8_t *left, ptrdiff_t stride,
                                             int c_idx, int mode, int size)
{
    const vec_u8 zero_u8   = vec_splat_u8(0);
    const vec_s16 zero_s16 = vec_splat_s16(0);
    const int angle = ppc_intra_pred_angle[mode - 2];
    uint8_t ref_array[3 * 32 + 16];
    uint8_t *ref_tmp = ref_array + size;
    const uint8_t *ref = left - 1;
    const int last = (size * angle) >> 5;

    if (angle < 0 && last < -1) {
        memcpy(ref_tmp, left - 1, (size_t)(size + 1));
        for (int x = last; x <= -1; x++)
            ref_tmp[x] = top[-1 + ((x * ppc_inv_angle[mode - 11] + 128) >> 8)];
        ref = ref_tmp;
    }

    const vec_s16 v_16  = pred_s16_table[16];
    const vec_u16 v_sh5 = vec_splat_u16(5);

    for (int x0 = 0; x0 < size; x0 += 8) {
        int idx_v[8], fact_v[8];
        for (int k = 0; k < 8; k++) {
            int x = x0 + k;
            idx_v[k]  = ((x + 1) * angle) >> 5;
            fact_v[k] = ((x + 1) * angle) & 31;
        }
        for (int y0 = 0; y0 < size; y0 += 8) {
            vec_s16 cols[8];
            for (int k = 0; k < 8; k++) {
                const uint8_t *rptr = &ref[y0 + idx_v[k] + 1];
                int fact = fact_v[k];
                vec_s16 r0 = (vec_s16)vec_mergeh(zero_u8, unaligned_load(0, rptr));
                if (fact) {
                    vec_s16 r1  = (vec_s16)vec_mergeh(zero_u8, unaligned_load(0, rptr + 1));
                    vec_s16 sum = vec_add(vec_mladd(r0, pred_s16_table[32 - fact], v_16),
                                          vec_mladd(r1, pred_s16_table[fact], zero_s16));
                    cols[k] = (vec_s16)vec_sr((vec_u16)sum, v_sh5);
                } else {
                    cols[k] = r0;
                }
            }
            TRANSPOSE8(cols[0], cols[1], cols[2], cols[3], cols[4], cols[5], cols[6], cols[7]);
            for (int r = 0; r < 8; r++) {
                vec_u8 out = vec_packsu(cols[r], zero_s16);
                pred_store_u8(src + (y0 + r) * stride + x0, out, 8);
            }
        }
    }

    if (mode == 10 && c_idx == 0 && size < 32) {
        for (int x = 0; x < size; x++)
            src[x] = av_clip_uint8(left[0] + ((top[x] - top[-1]) >> 1));
    }
}

static av_always_inline void pred_ang_h_10bit(uint8_t *_src, const uint8_t *_top,
                                              const uint8_t *_left, ptrdiff_t _stride,
                                              int c_idx, int mode, int size)
{
    uint16_t *src        = (uint16_t *)_src;
    const uint16_t *top  = (const uint16_t *)_top;
    const uint16_t *left = (const uint16_t *)_left;
    ptrdiff_t stride     = _stride;

    const int angle = ppc_intra_pred_angle[mode - 2];
    uint16_t ref_array[3 * 32 + 16];
    uint16_t *ref_tmp = ref_array + size;
    const uint16_t *ref = left - 1;
    const int last = (size * angle) >> 5;

    if (angle < 0 && last < -1) {
        memcpy(ref_tmp, left - 1, (size_t)(size + 1) * sizeof(uint16_t));
        for (int x = last; x <= -1; x++)
            ref_tmp[x] = top[-1 + ((x * ppc_inv_angle[mode - 11] + 128) >> 8)];
        ref = ref_tmp;
    }

    const vec_s32 v_16  = pred_v16_s32;
    const vec_u32 v_sh5 = vec_splat_u32(5);

    for (int x0 = 0; x0 < size; x0 += 8) {
        int idx_v[8], fact_v[8];
        for (int k = 0; k < 8; k++) {
            int x = x0 + k;
            idx_v[k]  = ((x + 1) * angle) >> 5;
            fact_v[k] = ((x + 1) * angle) & 31;
        }
        for (int y0 = 0; y0 < size; y0 += 8) {
            vec_s16 cols[8];
            for (int k = 0; k < 8; k++) {
                const uint16_t *rptr = &ref[y0 + idx_v[k] + 1];
                int fact = fact_v[k];
                vec_s16 r0 = (vec_s16)unaligned_load(0, (const uint8_t *)rptr);
                if (fact) {
                    vec_s16 r1  = (vec_s16)unaligned_load(0, (const uint8_t *)(rptr + 1));
                    vec_s16 w01 = pred_ang_w01[fact];
                    vec_s32 s0  = vec_sra(vec_msums(vec_mergeh(r0, r1), w01, v_16), v_sh5);
                    vec_s32 s1  = vec_sra(vec_msums(vec_mergel(r0, r1), w01, v_16), v_sh5);
                    cols[k] = vec_packs(s0, s1);
                } else {
                    cols[k] = r0;
                }
            }
            TRANSPOSE8(cols[0], cols[1], cols[2], cols[3], cols[4], cols[5], cols[6], cols[7]);
            for (int r = 0; r < 8; r++)
                pred_store_u16(src + (y0 + r) * stride + x0, cols[r], 8);
        }
    }

    if (mode == 10 && c_idx == 0 && size < 32) {
        for (int x = 0; x < size; x++)
            src[x] = av_clip_uintp2(left[0] + ((top[x] - top[-1]) >> 1), 10);
    }
}

#define PRED_ANG_WRAPPER(idx, size, depth, fallback)                                      \
static void pred_angular_ ## idx ## _ ## depth ## _altivec(uint8_t *src,                  \
    const uint8_t *top, const uint8_t *left, ptrdiff_t stride, int c_idx, int mode)       \
{                                                                                         \
    (void)fallback;                                                                       \
    if (mode >= 18)                                                                       \
        pred_ang_v_ ## depth ## bit(src, top, left, stride, c_idx, mode, size);           \
    else                                                                                  \
        pred_ang_h_ ## depth ## bit(src, top, left, stride, c_idx, mode, size);           \
}

PRED_ANG_WRAPPER(1,  8,  8, ff_hevc_pred_angular_1_8)
PRED_ANG_WRAPPER(2, 16,  8, ff_hevc_pred_angular_2_8)
PRED_ANG_WRAPPER(3, 32,  8, ff_hevc_pred_angular_3_8)
PRED_ANG_WRAPPER(1,  8, 10, ff_hevc_pred_angular_1_10)
PRED_ANG_WRAPPER(2, 16, 10, ff_hevc_pred_angular_2_10)
PRED_ANG_WRAPPER(3, 32, 10, ff_hevc_pred_angular_3_10)

#endif /* HAVE_ALTIVEC */

av_cold void ff_hevc_pred_init_ppc(HEVCPredContext *hpc, int bit_depth)
{
#if HAVE_ALTIVEC
    if (!PPC_ALTIVEC(av_get_cpu_flags()) || (ff_hevc_ppc_skip_mask & 0x80000000u))
        return;

    init_pred_vec_tables();

    if (bit_depth == 8 && !(ff_hevc_ppc_skip_mask & 0x40u)) {
        hpc->pred_planar[0]  = pred_planar_4_8_altivec;
        hpc->pred_planar[1]  = pred_planar_8_8_altivec;
        hpc->pred_planar[2]  = pred_planar_16_8_altivec;
        hpc->pred_planar[3]  = pred_planar_32_8_altivec;
        hpc->pred_dc         = pred_dc_8_altivec;
        hpc->pred_angular[1] = pred_angular_1_8_altivec;
        hpc->pred_angular[2] = pred_angular_2_8_altivec;
        hpc->pred_angular[3] = pred_angular_3_8_altivec;
    } else if (bit_depth == 10 && !(ff_hevc_ppc_skip_mask & 0x80u)) {
        hpc->pred_planar[0]  = pred_planar_4_10_altivec;
        hpc->pred_planar[1]  = pred_planar_8_10_altivec;
        hpc->pred_planar[2]  = pred_planar_16_10_altivec;
        hpc->pred_planar[3]  = pred_planar_32_10_altivec;
        hpc->pred_dc         = pred_dc_10_altivec;
        hpc->pred_angular[1] = pred_angular_1_10_altivec;
        hpc->pred_angular[2] = pred_angular_2_10_altivec;
        hpc->pred_angular[3] = pred_angular_3_10_altivec;
    }
#else
    (void)hpc;
    (void)bit_depth;
#endif
}
