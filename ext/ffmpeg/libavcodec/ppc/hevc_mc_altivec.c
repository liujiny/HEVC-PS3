/*
 * Cell Broadband Engine / PowerPC AltiVec VMX Motion Compensation for HEVC
 *
 * Accelerates 8-bit and 10-bit integer pel copy/bi-avg, 8-tap QPel, and
 * 4-tap Chroma EPel (uni & bi) using 128-bit AltiVec `vec_msum` / `vec_msums`.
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

#include "libavcodec/hevc/dsp.h"
#include "libavcodec/hevc/hevc.h"

#ifndef QPEL_EXTRA_BEFORE
#define QPEL_EXTRA_BEFORE 3
#define QPEL_EXTRA        7
#endif
#ifndef EPEL_EXTRA_BEFORE
#define EPEL_EXTRA_BEFORE 1
#define EPEL_EXTRA        3
#endif

void ff_hevc_mc_init_ppc(HEVCDSPContext *c, const int bit_depth);
extern uint32_t ff_hevc_ppc_skip_mask;

#if HAVE_ALTIVEC

static const vec_u8 qpel_perm_a = {
    0, 1, 2, 3,   1, 2, 3, 4,   2, 3, 4, 5,   3, 4, 5, 6
};
static const vec_u8 qpel_perm_b = {
    4, 5, 6, 7,   5, 6, 7, 8,   6, 7, 8, 9,   7, 8, 9, 10
};

static vec_s8  qpel_fa_vec[4], qpel_fb_vec[4];
static vec_s16 qpel_w_vec[4][4];
static vec_s8  epel_fa_vec[8];
static vec_s16 epel_w_vec[8][2];
static int mc_vec_tables_ready = 0;

static const vec_s16 mc_max10_vec = { 1023, 1023, 1023, 1023, 1023, 1023, 1023, 1023 };

static av_cold void init_mc_vec_tables(void)
{
    if (mc_vec_tables_ready)
        return;
    for (int m = 0; m < 4; m++) {
        const int8_t *f = ff_hevc_qpel_filters[m];
        int8_t  va[16] __attribute__((aligned(16)));
        int8_t  vb[16] __attribute__((aligned(16)));
        int16_t vw[4][8] __attribute__((aligned(16)));
        for (int k = 0; k < 4; k++) {
            va[k] = va[k + 4] = va[k + 8]  = va[k + 12] = f[k];
            vb[k] = vb[k + 4] = vb[k + 8]  = vb[k + 12] = f[k + 4];
            for (int q = 0; q < 4; q++) {
                vw[q][2 * k + 0] = f[2 * q + 0];
                vw[q][2 * k + 1] = f[2 * q + 1];
            }
        }
        qpel_fa_vec[m] = vec_ld(0, va);
        qpel_fb_vec[m] = vec_ld(0, vb);
        for (int q = 0; q < 4; q++)
            qpel_w_vec[m][q] = vec_ld(0, vw[q]);
    }
    for (int m = 0; m < 8; m++) {
        const int8_t *f = ff_hevc_epel_filters[m];
        int8_t  va[16] __attribute__((aligned(16)));
        int16_t vw[2][8] __attribute__((aligned(16)));
        for (int k = 0; k < 4; k++) {
            va[k] = va[k + 4] = va[k + 8] = va[k + 12] = f[k];
            for (int q = 0; q < 2; q++) {
                vw[q][2 * k + 0] = f[2 * q + 0];
                vw[q][2 * k + 1] = f[2 * q + 1];
            }
        }
        epel_fa_vec[m] = vec_ld(0, va);
        epel_w_vec[m][0] = vec_ld(0, vw[0]);
        epel_w_vec[m][1] = vec_ld(0, vw[1]);
    }
    mc_vec_tables_ready = 1;
}


static av_always_inline void store_u8_safe(uint8_t *dst, vec_u8 v, int count)
{
    if (count == 16 && ((uintptr_t)dst & 15) == 0) {
        vec_st(v, 0, dst);
        return;
    }
    uint8_t tmp[16] __attribute__((aligned(16)));
    vec_st(v, 0, tmp);
    memcpy(dst, tmp, (size_t)count);
}

static av_always_inline void store_s16_safe(int16_t *dst, vec_s16 v, int elems)
{
    if (elems == 8 && ((uintptr_t)dst & 15) == 0) {
        vec_st(v, 0, dst);
        return;
    }
    int16_t tmp[8] __attribute__((aligned(16)));
    vec_st(v, 0, tmp);
    memcpy(dst, tmp, (size_t)elems * sizeof(int16_t));
}

/* ---------- 8-bit Vector MC Primitives ---------- */

static av_always_inline vec_s32 qpel_h4_u8(const uint8_t *src, vec_s8 fa, vec_s8 fb)
{
    const vec_s32 zero = vec_splat_s32(0);
    vec_u8 v = unaligned_load(0, src - 3);
    vec_s32 s = vec_msum(fa, vec_perm(v, v, qpel_perm_a), zero);
    return vec_msum(fb, vec_perm(v, v, qpel_perm_b), s);
}

static av_always_inline vec_s32 epel_h4_u8(const uint8_t *src, vec_s8 fa)
{
    const vec_s32 zero = vec_splat_s32(0);
    vec_u8 v = unaligned_load(0, src - 1);
    return vec_msum(fa, vec_perm(v, v, qpel_perm_a), zero);
}

static av_always_inline void load_8x_u8_pairs(const uint8_t *src, ptrdiff_t stride,
                                              int rows, vec_s16 *hi, vec_s16 *lo)
{
    LOAD_ZERO;
    for (int k = 0; k < rows; k++) {
        vec_u8 r0 = unaligned_load(0, src + (2 * k + 0) * stride);
        vec_u8 r1 = unaligned_load(0, src + (2 * k + 1) * stride);
        vec_s16 s0 = (vec_s16)vec_mergeh(zero_u8v, r0);
        vec_s16 s1 = (vec_s16)vec_mergeh(zero_u8v, r1);
        hi[k] = vec_mergeh(s0, s1);
        lo[k] = vec_mergel(s0, s1);
    }
}

static av_always_inline void load_8x_u16_pairs(const uint16_t *src, ptrdiff_t stride,
                                               int rows, vec_s16 *hi, vec_s16 *lo)
{
    for (int k = 0; k < rows; k++) {
        vec_s16 s0 = (vec_s16)unaligned_load(0, (const uint8_t *)(src + (2 * k + 0) * stride));
        vec_s16 s1 = (vec_s16)unaligned_load(0, (const uint8_t *)(src + (2 * k + 1) * stride));
        hi[k] = vec_mergeh(s0, s1);
        lo[k] = vec_mergel(s0, s1);
    }
}

static av_always_inline void load_8x_s16_pairs(const int16_t *src, ptrdiff_t stride,
                                               int rows, vec_s16 *hi, vec_s16 *lo)
{
    for (int k = 0; k < rows; k++) {
        vec_s16 s0 = vec_ld(0, src + (2 * k + 0) * stride);
        vec_s16 s1 = vec_ld(0, src + (2 * k + 1) * stride);
        hi[k] = vec_mergeh(s0, s1);
        lo[k] = vec_mergel(s0, s1);
    }
}

typedef struct {
    vec_s16 v_wx;
    vec_s32 v_off;
    vec_u32 v_sh;
    vec_s32 v_ox;
} McUniWParams;

typedef struct {
    vec_s16 v_wx;
    vec_s32 v_rnd;
    vec_u32 v_sh;
} McBiWParams;

static av_always_inline void init_mc_uni_w_params(McUniWParams *p, int bd,
                                                  int denom, int wx, int ox)
{
    int shift  = denom + 14 - bd;
    int offset = 1 << (shift - 1);
    int ox_s   = ox * (1 << (bd - 8));
    int16_t  wx_a[8] __attribute__((aligned(16))) = {
        (int16_t)wx, (int16_t)wx, (int16_t)wx, (int16_t)wx,
        (int16_t)wx, (int16_t)wx, (int16_t)wx, (int16_t)wx
    };
    int32_t  of_a[4] __attribute__((aligned(16))) = { offset, offset, offset, offset };
    uint32_t sh_a[4] __attribute__((aligned(16))) = {
        (uint32_t)shift, (uint32_t)shift, (uint32_t)shift, (uint32_t)shift
    };
    int32_t  ox_a[4] __attribute__((aligned(16))) = { ox_s, ox_s, ox_s, ox_s };
    p->v_wx  = vec_ld(0, wx_a);
    p->v_off = vec_ld(0, of_a);
    p->v_sh  = vec_ld(0, sh_a);
    p->v_ox  = vec_ld(0, ox_a);
}

static av_always_inline void init_mc_bi_w_params(McBiWParams *p, int bd,
                                                 int denom, int wx0, int wx1,
                                                 int ox0, int ox1)
{
    int shift     = 14 + 1 - bd;
    int log2Wd    = denom + shift - 1;
    int ox0_s     = ox0 * (1 << (bd - 8));
    int ox1_s     = ox1 * (1 << (bd - 8));
    int round_add = (ox0_s + ox1_s + 1) * (1 << log2Wd);
    int16_t  wx_a[8] __attribute__((aligned(16))) = {
        (int16_t)wx1, (int16_t)wx0, (int16_t)wx1, (int16_t)wx0,
        (int16_t)wx1, (int16_t)wx0, (int16_t)wx1, (int16_t)wx0
    };
    int32_t  rn_a[4] __attribute__((aligned(16))) = { round_add, round_add, round_add, round_add };
    uint32_t sh_a[4] __attribute__((aligned(16))) = {
        (uint32_t)(log2Wd + 1), (uint32_t)(log2Wd + 1),
        (uint32_t)(log2Wd + 1), (uint32_t)(log2Wd + 1)
    };
    p->v_wx  = vec_ld(0, wx_a);
    p->v_rnd = vec_ld(0, rn_a);
    p->v_sh  = vec_ld(0, sh_a);
}

static av_always_inline void uni_w_apply_s16(vec_s16 v_pred, const McUniWParams *p,
                                             vec_s32 *d0, vec_s32 *d1)
{
    vec_s32 e = vec_mule(v_pred, p->v_wx);
    vec_s32 o = vec_mulo(v_pred, p->v_wx);
    *d0 = vec_add(vec_sra(vec_add(vec_mergeh(e, o), p->v_off), p->v_sh), p->v_ox);
    *d1 = vec_add(vec_sra(vec_add(vec_mergel(e, o), p->v_off), p->v_sh), p->v_ox);
}

static av_always_inline void bi_w_apply_s16(vec_s16 v_pred, vec_s16 s2, const McBiWParams *p,
                                            vec_s32 *d0, vec_s32 *d1)
{
    vec_s32 s0 = vec_msums(vec_mergeh(v_pred, s2), p->v_wx, p->v_rnd);
    vec_s32 s1 = vec_msums(vec_mergel(v_pred, s2), p->v_wx, p->v_rnd);
    *d0 = vec_sra(s0, p->v_sh);
    *d1 = vec_sra(s1, p->v_sh);
}

static av_always_inline vec_s16 load_s16_4or8(const int16_t *p, int x)
{
    if ((x & 7) == 0)
        return vec_ld(0, p + x);
    return (vec_s16)unaligned_load(0, (const uint8_t *)(p + x));
}

/* ---------- 8-bit Pel / QPel / EPel Implementation ---------- */

static void put_hevc_pel_pixels_8_altivec(int16_t *dst, const uint8_t *src, ptrdiff_t srcstride,
                                          int height, intptr_t mx, intptr_t my, int width)
{
    LOAD_ZERO;
    const vec_u16 v_sh6 = vec_splat_u16(6);
    (void)mx; (void)my;

    for (int y = 0; y < height; y++) {
        int x = 0;
        for (; x + 8 <= width; x += 8) {
            vec_u8  s8  = unaligned_load(0, src + x);
            vec_s16 s16 = (vec_s16)vec_mergeh(zero_u8v, s8);
            store_s16_safe(dst + x, vec_sl(s16, v_sh6), 8);
        }
        for (; x < width; x++)
            dst[x] = (int16_t)(src[x] << 6);
        src += srcstride;
        dst += MAX_PB_SIZE;
    }
}

static void put_hevc_pel_uni_pixels_8_altivec(uint8_t *dst, ptrdiff_t dststride,
                                              const uint8_t *src, ptrdiff_t srcstride,
                                              int height, intptr_t mx, intptr_t my, int width)
{
    (void)mx; (void)my;
    for (int y = 0; y < height; y++) {
        int x = 0;
        for (; x + 16 <= width; x += 16)
            store_u8_safe(dst + x, unaligned_load(0, src + x), 16);
        if (x < width)
            memcpy(dst + x, src + x, (size_t)(width - x));
        src += srcstride;
        dst += dststride;
    }
}

static void put_hevc_pel_bi_pixels_8_altivec(uint8_t *dst, ptrdiff_t dststride,
                                             const uint8_t *_src, ptrdiff_t _srcstride,
                                             const int16_t *src2, int height,
                                             intptr_t mx, intptr_t my, int width)
{
    LOAD_ZERO;
    const vec_u16 v_sh6 = vec_splat_u16(6);
    const vec_s32 v_off = vec_sl(vec_splat_s32(1), vec_splat_u32(6));
    const vec_u32 v_sh7 = vec_splat_u32(7);
    (void)mx; (void)my;

    for (int y = 0; y < height; y++) {
        int x = 0;
        for (; x + 8 <= width; x += 8) {
            vec_u8  s8  = unaligned_load(0, _src + x);
            vec_s16 s16 = vec_sl((vec_s16)vec_mergeh(zero_u8v, s8), v_sh6);
            vec_s16 s2  = vec_ld(0, src2 + x);
            vec_s32 hi  = vec_sra(vec_add(vec_add(vec_unpackh(s16), vec_unpackh(s2)), v_off), v_sh7);
            vec_s32 lo  = vec_sra(vec_add(vec_add(vec_unpackl(s16), vec_unpackl(s2)), v_off), v_sh7);
            vec_u8  out = vec_packsu(vec_packs(hi, lo), zero_s16v);
            store_u8_safe(dst + x, out, 8);
        }
        for (; x < width; x++)
            dst[x] = av_clip_uint8((((_src[x] << 6) + src2[x]) + 64) >> 7);
        _src += _srcstride;
        dst  += dststride;
        src2 += MAX_PB_SIZE;
    }
}

static void put_hevc_qpel_h_8_altivec(int16_t *dst, const uint8_t *src, ptrdiff_t srcstride,
                                      int height, intptr_t mx, intptr_t my, int width)
{
    const int8_t *f = ff_hevc_qpel_filters[mx];
    const vec_s8 fa = qpel_fa_vec[mx];
    const vec_s8 fb = qpel_fb_vec[mx];
    (void)my;

    for (int y = 0; y < height; y++) {
        int x = 0;
        for (; x + 8 <= width; x += 8) {
            vec_s32 s0 = qpel_h4_u8(src + x, fa, fb);
            vec_s32 s1 = qpel_h4_u8(src + x + 4, fa, fb);
            store_s16_safe(dst + x, vec_packs(s0, s1), 8);
        }
        for (; x + 4 <= width; x += 4) {
            vec_s32 s0 = qpel_h4_u8(src + x, fa, fb);
            store_s16_safe(dst + x, vec_packs(s0, s0), 4);
        }
        for (; x < width; x++) {
            const uint8_t *p = src + x;
            dst[x] = (int16_t)(f[0]*p[-3] + f[1]*p[-2] + f[2]*p[-1] + f[3]*p[0] +
                               f[4]*p[1]  + f[5]*p[2]  + f[6]*p[3]  + f[7]*p[4]);
        }
        src += srcstride;
        dst += MAX_PB_SIZE;
    }
}

static void put_hevc_qpel_uni_h_8_altivec(uint8_t *dst, ptrdiff_t dststride,
                                          const uint8_t *src, ptrdiff_t srcstride,
                                          int height, intptr_t mx, intptr_t my, int width)
{
    const int8_t *f = ff_hevc_qpel_filters[mx];
    const vec_s8 fa = qpel_fa_vec[mx];
    const vec_s8 fb = qpel_fb_vec[mx];
    const vec_s32 v_off = vec_sl(vec_splat_s32(1), vec_splat_u32(5));
    const vec_u32 v_sh6 = vec_splat_u32(6);
    const vec_s16 zero16 = vec_splat_s16(0);
    (void)my;

    for (int y = 0; y < height; y++) {
        int x = 0;
        for (; x + 8 <= width; x += 8) {
            vec_s32 s0 = vec_sra(vec_add(qpel_h4_u8(src + x, fa, fb), v_off), v_sh6);
            vec_s32 s1 = vec_sra(vec_add(qpel_h4_u8(src + x + 4, fa, fb), v_off), v_sh6);
            store_u8_safe(dst + x, vec_packsu(vec_packs(s0, s1), zero16), 8);
        }
        for (; x < width; x++) {
            const uint8_t *p = src + x;
            int sum = f[0]*p[-3] + f[1]*p[-2] + f[2]*p[-1] + f[3]*p[0] +
                      f[4]*p[1]  + f[5]*p[2]  + f[6]*p[3]  + f[7]*p[4];
            dst[x] = av_clip_uint8((sum + 32) >> 6);
        }
        src += srcstride;
        dst += dststride;
    }
}

static void put_hevc_qpel_bi_h_8_altivec(uint8_t *dst, ptrdiff_t dststride,
                                         const uint8_t *src, ptrdiff_t srcstride,
                                         const int16_t *src2, int height,
                                         intptr_t mx, intptr_t my, int width)
{
    const int8_t *f = ff_hevc_qpel_filters[mx];
    const vec_s8 fa = qpel_fa_vec[mx];
    const vec_s8 fb = qpel_fb_vec[mx];
    const vec_s32 v_off = vec_sl(vec_splat_s32(1), vec_splat_u32(6));
    const vec_u32 v_sh7 = vec_splat_u32(7);
    const vec_s16 zero16 = vec_splat_s16(0);
    (void)my;

    for (int y = 0; y < height; y++) {
        int x = 0;
        for (; x + 8 <= width; x += 8) {
            vec_s16 s2 = vec_ld(0, src2 + x);
            vec_s32 s0 = vec_sra(vec_add(vec_add(qpel_h4_u8(src + x, fa, fb), vec_unpackh(s2)), v_off), v_sh7);
            vec_s32 s1 = vec_sra(vec_add(vec_add(qpel_h4_u8(src + x + 4, fa, fb), vec_unpackl(s2)), v_off), v_sh7);
            store_u8_safe(dst + x, vec_packsu(vec_packs(s0, s1), zero16), 8);
        }
        for (; x < width; x++) {
            const uint8_t *p = src + x;
            int sum = f[0]*p[-3] + f[1]*p[-2] + f[2]*p[-1] + f[3]*p[0] +
                      f[4]*p[1]  + f[5]*p[2]  + f[6]*p[3]  + f[7]*p[4];
            dst[x] = av_clip_uint8((sum + src2[x] + 64) >> 7);
        }
        src  += srcstride;
        dst  += dststride;
        src2 += MAX_PB_SIZE;
    }
}

static void put_hevc_qpel_v_8_altivec(int16_t *dst, const uint8_t *src, ptrdiff_t srcstride,
                                      int height, intptr_t mx, intptr_t my, int width)
{
    const int8_t *f = ff_hevc_qpel_filters[my];
    const vec_s16 w0 = qpel_w_vec[my][0], w1 = qpel_w_vec[my][1];
    const vec_s16 w2 = qpel_w_vec[my][2], w3 = qpel_w_vec[my][3];
    const vec_s32 zero = vec_splat_s32(0);
    const uint8_t *base = src - 3 * srcstride;
    (void)mx;

    for (int y = 0; y < height; y++) {
        int x = 0;
        for (; x + 8 <= width; x += 8) {
            vec_s16 hi[4], lo[4];
            load_8x_u8_pairs(base + x, srcstride, 4, hi, lo);
            vec_s32 s0 = vec_msums(hi[0], w0, zero);
            s0 = vec_msums(hi[1], w1, s0);
            s0 = vec_msums(hi[2], w2, s0);
            s0 = vec_msums(hi[3], w3, s0);
            vec_s32 s1 = vec_msums(lo[0], w0, zero);
            s1 = vec_msums(lo[1], w1, s1);
            s1 = vec_msums(lo[2], w2, s1);
            s1 = vec_msums(lo[3], w3, s1);
            store_s16_safe(dst + x, vec_packs(s0, s1), 8);
        }
        for (; x < width; x++) {
            const uint8_t *p = src + x;
            dst[x] = (int16_t)(f[0]*p[-3*srcstride] + f[1]*p[-2*srcstride] +
                               f[2]*p[-1*srcstride] + f[3]*p[ 0*srcstride] +
                               f[4]*p[ 1*srcstride] + f[5]*p[ 2*srcstride] +
                               f[6]*p[ 3*srcstride] + f[7]*p[ 4*srcstride]);
        }
        base += srcstride;
        src  += srcstride;
        dst  += MAX_PB_SIZE;
    }
}

static void put_hevc_qpel_uni_v_8_altivec(uint8_t *dst, ptrdiff_t dststride,
                                          const uint8_t *src, ptrdiff_t srcstride,
                                          int height, intptr_t mx, intptr_t my, int width)
{
    const int8_t *f = ff_hevc_qpel_filters[my];
    const vec_s16 w0 = qpel_w_vec[my][0], w1 = qpel_w_vec[my][1];
    const vec_s16 w2 = qpel_w_vec[my][2], w3 = qpel_w_vec[my][3];
    const vec_s32 v_off = vec_sl(vec_splat_s32(1), vec_splat_u32(5));
    const vec_u32 v_sh6 = vec_splat_u32(6);
    const vec_s16 zero16 = vec_splat_s16(0);
    const uint8_t *base = src - 3 * srcstride;
    (void)mx;

    for (int y = 0; y < height; y++) {
        int x = 0;
        for (; x + 8 <= width; x += 8) {
            vec_s16 hi[4], lo[4];
            load_8x_u8_pairs(base + x, srcstride, 4, hi, lo);
            vec_s32 s0 = vec_msums(hi[0], w0, v_off);
            s0 = vec_msums(hi[1], w1, s0); s0 = vec_msums(hi[2], w2, s0); s0 = vec_msums(hi[3], w3, s0);
            vec_s32 s1 = vec_msums(lo[0], w0, v_off);
            s1 = vec_msums(lo[1], w1, s1); s1 = vec_msums(lo[2], w2, s1); s1 = vec_msums(lo[3], w3, s1);
            store_u8_safe(dst + x, vec_packsu(vec_packs(vec_sra(s0, v_sh6), vec_sra(s1, v_sh6)), zero16), 8);
        }
        for (; x < width; x++) {
            const uint8_t *p = src + x;
            int sum = f[0]*p[-3*srcstride] + f[1]*p[-2*srcstride] +
                      f[2]*p[-1*srcstride] + f[3]*p[ 0*srcstride] +
                      f[4]*p[ 1*srcstride] + f[5]*p[ 2*srcstride] +
                      f[6]*p[ 3*srcstride] + f[7]*p[ 4*srcstride];
            dst[x] = av_clip_uint8((sum + 32) >> 6);
        }
        base += srcstride;
        src  += srcstride;
        dst  += dststride;
    }
}

static void put_hevc_qpel_bi_v_8_altivec(uint8_t *dst, ptrdiff_t dststride,
                                         const uint8_t *src, ptrdiff_t srcstride,
                                         const int16_t *src2, int height,
                                         intptr_t mx, intptr_t my, int width)
{
    const int8_t *f = ff_hevc_qpel_filters[my];
    const vec_s16 w0 = qpel_w_vec[my][0], w1 = qpel_w_vec[my][1];
    const vec_s16 w2 = qpel_w_vec[my][2], w3 = qpel_w_vec[my][3];
    const vec_s32 v_off = vec_sl(vec_splat_s32(1), vec_splat_u32(6));
    const vec_u32 v_sh7 = vec_splat_u32(7);
    const vec_s16 zero16 = vec_splat_s16(0);
    const uint8_t *base = src - 3 * srcstride;
    (void)mx;

    for (int y = 0; y < height; y++) {
        int x = 0;
        for (; x + 8 <= width; x += 8) {
            vec_s16 hi[4], lo[4], s2 = vec_ld(0, src2 + x);
            load_8x_u8_pairs(base + x, srcstride, 4, hi, lo);
            vec_s32 s0 = vec_msums(hi[0], w0, vec_add(vec_unpackh(s2), v_off));
            s0 = vec_msums(hi[1], w1, s0); s0 = vec_msums(hi[2], w2, s0); s0 = vec_msums(hi[3], w3, s0);
            vec_s32 s1 = vec_msums(lo[0], w0, vec_add(vec_unpackl(s2), v_off));
            s1 = vec_msums(lo[1], w1, s1); s1 = vec_msums(lo[2], w2, s1); s1 = vec_msums(lo[3], w3, s1);
            store_u8_safe(dst + x, vec_packsu(vec_packs(vec_sra(s0, v_sh7), vec_sra(s1, v_sh7)), zero16), 8);
        }
        for (; x < width; x++) {
            const uint8_t *p = src + x;
            int sum = f[0]*p[-3*srcstride] + f[1]*p[-2*srcstride] +
                      f[2]*p[-1*srcstride] + f[3]*p[ 0*srcstride] +
                      f[4]*p[ 1*srcstride] + f[5]*p[ 2*srcstride] +
                      f[6]*p[ 3*srcstride] + f[7]*p[ 4*srcstride];
            dst[x] = av_clip_uint8((sum + src2[x] + 64) >> 7);
        }
        base += srcstride;
        src  += srcstride;
        dst  += dststride;
        src2 += MAX_PB_SIZE;
    }
}

static void put_hevc_qpel_hv_8_altivec(int16_t *dst, const uint8_t *src, ptrdiff_t srcstride,
                                       int height, intptr_t mx, intptr_t my, int width)
{
    int16_t tmp_arr[(MAX_PB_SIZE + QPEL_EXTRA) * MAX_PB_SIZE] __attribute__((aligned(16)));
    put_hevc_qpel_h_8_altivec(tmp_arr, src - QPEL_EXTRA_BEFORE * srcstride, srcstride,
                              height + QPEL_EXTRA, mx, my, width);

    const int8_t *f = ff_hevc_qpel_filters[my];
    const vec_s16 w0 = qpel_w_vec[my][0], w1 = qpel_w_vec[my][1];
    const vec_s16 w2 = qpel_w_vec[my][2], w3 = qpel_w_vec[my][3];
    const vec_s32 zero = vec_splat_s32(0);
    const vec_u32 v_sh6 = vec_splat_u32(6);
    const int16_t *base = tmp_arr;

    for (int y = 0; y < height; y++) {
        int x = 0;
        for (; x + 8 <= width; x += 8) {
            vec_s16 hi[4], lo[4];
            load_8x_s16_pairs(base + x, MAX_PB_SIZE, 4, hi, lo);
            vec_s32 s0 = vec_msums(hi[0], w0, zero);
            s0 = vec_msums(hi[1], w1, s0); s0 = vec_msums(hi[2], w2, s0); s0 = vec_msums(hi[3], w3, s0);
            vec_s32 s1 = vec_msums(lo[0], w0, zero);
            s1 = vec_msums(lo[1], w1, s1); s1 = vec_msums(lo[2], w2, s1); s1 = vec_msums(lo[3], w3, s1);
            store_s16_safe(dst + x, vec_packs(vec_sra(s0, v_sh6), vec_sra(s1, v_sh6)), 8);
        }
        for (; x < width; x++) {
            const int16_t *p = base + 3 * MAX_PB_SIZE + x;
            int sum = f[0]*p[-3*MAX_PB_SIZE] + f[1]*p[-2*MAX_PB_SIZE] +
                      f[2]*p[-1*MAX_PB_SIZE] + f[3]*p[ 0*MAX_PB_SIZE] +
                      f[4]*p[ 1*MAX_PB_SIZE] + f[5]*p[ 2*MAX_PB_SIZE] +
                      f[6]*p[ 3*MAX_PB_SIZE] + f[7]*p[ 4*MAX_PB_SIZE];
            dst[x] = (int16_t)(sum >> 6);
        }
        base += MAX_PB_SIZE;
        dst  += MAX_PB_SIZE;
    }
}

static void put_hevc_qpel_uni_hv_8_altivec(uint8_t *dst, ptrdiff_t dststride,
                                           const uint8_t *src, ptrdiff_t srcstride,
                                           int height, intptr_t mx, intptr_t my, int width)
{
    int16_t tmp_arr[(MAX_PB_SIZE + QPEL_EXTRA) * MAX_PB_SIZE] __attribute__((aligned(16)));
    put_hevc_qpel_h_8_altivec(tmp_arr, src - QPEL_EXTRA_BEFORE * srcstride, srcstride,
                              height + QPEL_EXTRA, mx, my, width);

    const int8_t *f = ff_hevc_qpel_filters[my];
    const vec_s16 w0 = qpel_w_vec[my][0], w1 = qpel_w_vec[my][1];
    const vec_s16 w2 = qpel_w_vec[my][2], w3 = qpel_w_vec[my][3];
    const vec_s32 v_off  = vec_sl(vec_splat_s32(1), vec_splat_u32(11));
    const vec_u32 v_sh12 = vec_splat_u32(12);
    const vec_s16 zero16 = vec_splat_s16(0);
    const int16_t *base  = tmp_arr;

    for (int y = 0; y < height; y++) {
        int x = 0;
        for (; x + 8 <= width; x += 8) {
            vec_s16 hi[4], lo[4];
            load_8x_s16_pairs(base + x, MAX_PB_SIZE, 4, hi, lo);
            vec_s32 s0 = vec_msums(hi[0], w0, v_off);
            s0 = vec_msums(hi[1], w1, s0); s0 = vec_msums(hi[2], w2, s0); s0 = vec_msums(hi[3], w3, s0);
            vec_s32 s1 = vec_msums(lo[0], w0, v_off);
            s1 = vec_msums(lo[1], w1, s1); s1 = vec_msums(lo[2], w2, s1); s1 = vec_msums(lo[3], w3, s1);
            store_u8_safe(dst + x, vec_packsu(vec_packs(vec_sra(s0, v_sh12), vec_sra(s1, v_sh12)), zero16), 8);
        }
        for (; x < width; x++) {
            const int16_t *p = base + 3 * MAX_PB_SIZE + x;
            int sum = f[0]*p[-3*MAX_PB_SIZE] + f[1]*p[-2*MAX_PB_SIZE] +
                      f[2]*p[-1*MAX_PB_SIZE] + f[3]*p[ 0*MAX_PB_SIZE] +
                      f[4]*p[ 1*MAX_PB_SIZE] + f[5]*p[ 2*MAX_PB_SIZE] +
                      f[6]*p[ 3*MAX_PB_SIZE] + f[7]*p[ 4*MAX_PB_SIZE];
            dst[x] = av_clip_uint8((sum + 2048) >> 12);
        }
        base += MAX_PB_SIZE;
        dst  += dststride;
    }
}

static void put_hevc_qpel_bi_hv_8_altivec(uint8_t *dst, ptrdiff_t dststride,
                                          const uint8_t *src, ptrdiff_t srcstride,
                                          const int16_t *src2, int height,
                                          intptr_t mx, intptr_t my, int width)
{
    int16_t tmp_arr[(MAX_PB_SIZE + QPEL_EXTRA) * MAX_PB_SIZE] __attribute__((aligned(16)));
    put_hevc_qpel_h_8_altivec(tmp_arr, src - QPEL_EXTRA_BEFORE * srcstride, srcstride,
                              height + QPEL_EXTRA, mx, my, width);

    const int8_t *f = ff_hevc_qpel_filters[my];
    const vec_s16 w0 = qpel_w_vec[my][0], w1 = qpel_w_vec[my][1];
    const vec_s16 w2 = qpel_w_vec[my][2], w3 = qpel_w_vec[my][3];
    const vec_u32 v_sh6  = vec_splat_u32(6);
    const vec_s32 v_off  = vec_sl(vec_splat_s32(1), vec_splat_u32(6));
    const vec_u32 v_sh7  = vec_splat_u32(7);
    const vec_s16 zero16 = vec_splat_s16(0);
    const vec_s32 zero   = vec_splat_s32(0);
    const int16_t *base  = tmp_arr;

    for (int y = 0; y < height; y++) {
        int x = 0;
        for (; x + 8 <= width; x += 8) {
            vec_s16 hi[4], lo[4], s2 = vec_ld(0, src2 + x);
            load_8x_s16_pairs(base + x, MAX_PB_SIZE, 4, hi, lo);
            vec_s32 s0 = vec_msums(hi[0], w0, zero);
            s0 = vec_msums(hi[1], w1, s0); s0 = vec_msums(hi[2], w2, s0); s0 = vec_msums(hi[3], w3, s0);
            vec_s32 s1 = vec_msums(lo[0], w0, zero);
            s1 = vec_msums(lo[1], w1, s1); s1 = vec_msums(lo[2], w2, s1); s1 = vec_msums(lo[3], w3, s1);
            s0 = vec_sra(vec_add(vec_add(vec_sra(s0, v_sh6), vec_unpackh(s2)), v_off), v_sh7);
            s1 = vec_sra(vec_add(vec_add(vec_sra(s1, v_sh6), vec_unpackl(s2)), v_off), v_sh7);
            store_u8_safe(dst + x, vec_packsu(vec_packs(s0, s1), zero16), 8);
        }
        for (; x < width; x++) {
            const int16_t *p = base + 3 * MAX_PB_SIZE + x;
            int sum = f[0]*p[-3*MAX_PB_SIZE] + f[1]*p[-2*MAX_PB_SIZE] +
                      f[2]*p[-1*MAX_PB_SIZE] + f[3]*p[ 0*MAX_PB_SIZE] +
                      f[4]*p[ 1*MAX_PB_SIZE] + f[5]*p[ 2*MAX_PB_SIZE] +
                      f[6]*p[ 3*MAX_PB_SIZE] + f[7]*p[ 4*MAX_PB_SIZE];
            dst[x] = av_clip_uint8(((sum >> 6) + src2[x] + 64) >> 7);
        }
        base += MAX_PB_SIZE;
        dst  += dststride;
        src2 += MAX_PB_SIZE;
    }
}

/* ---------- 8-bit 4-tap Chroma EPel Implementation ---------- */

static void put_hevc_epel_h_8_altivec(int16_t *dst, const uint8_t *src, ptrdiff_t srcstride,
                                      int height, intptr_t mx, intptr_t my, int width)
{
    const int8_t *f = ff_hevc_epel_filters[mx];
    const vec_s8 fa = epel_fa_vec[mx];
    (void)my;

    for (int y = 0; y < height; y++) {
        int x = 0;
        for (; x + 8 <= width; x += 8) {
            vec_s32 s0 = epel_h4_u8(src + x, fa);
            vec_s32 s1 = epel_h4_u8(src + x + 4, fa);
            store_s16_safe(dst + x, vec_packs(s0, s1), 8);
        }
        for (; x + 4 <= width; x += 4)
            store_s16_safe(dst + x, vec_packs(epel_h4_u8(src + x, fa), vec_splat_s32(0)), 4);
        for (; x < width; x++) {
            const uint8_t *p = src + x;
            dst[x] = (int16_t)(f[0]*p[-1] + f[1]*p[0] + f[2]*p[1] + f[3]*p[2]);
        }
        src += srcstride;
        dst += MAX_PB_SIZE;
    }
}

static void put_hevc_epel_uni_h_8_altivec(uint8_t *dst, ptrdiff_t dststride,
                                          const uint8_t *src, ptrdiff_t srcstride,
                                          int height, intptr_t mx, intptr_t my, int width)
{
    const int8_t *f = ff_hevc_epel_filters[mx];
    const vec_s8 fa = epel_fa_vec[mx];
    const vec_s32 v_off = vec_sl(vec_splat_s32(1), vec_splat_u32(5));
    const vec_u32 v_sh6 = vec_splat_u32(6);
    const vec_s16 zero16 = vec_splat_s16(0);
    (void)my;

    for (int y = 0; y < height; y++) {
        int x = 0;
        for (; x + 8 <= width; x += 8) {
            vec_s32 s0 = vec_sra(vec_add(epel_h4_u8(src + x, fa), v_off), v_sh6);
            vec_s32 s1 = vec_sra(vec_add(epel_h4_u8(src + x + 4, fa), v_off), v_sh6);
            store_u8_safe(dst + x, vec_packsu(vec_packs(s0, s1), zero16), 8);
        }
        for (; x + 4 <= width; x += 4) {
            vec_s32 s0 = vec_sra(vec_add(epel_h4_u8(src + x, fa), v_off), v_sh6);
            store_u8_safe(dst + x, vec_packsu(vec_packs(s0, s0), zero16), 4);
        }
        for (; x < width; x++) {
            const uint8_t *p = src + x;
            dst[x] = av_clip_uint8((f[0]*p[-1] + f[1]*p[0] + f[2]*p[1] + f[3]*p[2] + 32) >> 6);
        }
        src += srcstride;
        dst += dststride;
    }
}

static void put_hevc_epel_bi_h_8_altivec(uint8_t *dst, ptrdiff_t dststride,
                                         const uint8_t *src, ptrdiff_t srcstride,
                                         const int16_t *src2, int height,
                                         intptr_t mx, intptr_t my, int width)
{
    const int8_t *f = ff_hevc_epel_filters[mx];
    const vec_s8 fa = epel_fa_vec[mx];
    const vec_s32 v_off = vec_sl(vec_splat_s32(1), vec_splat_u32(6));
    const vec_u32 v_sh7 = vec_splat_u32(7);
    const vec_s16 zero16 = vec_splat_s16(0);
    (void)my;

    for (int y = 0; y < height; y++) {
        int x = 0;
        for (; x + 8 <= width; x += 8) {
            vec_s16 s2 = vec_ld(0, src2 + x);
            vec_s32 s0 = vec_sra(vec_add(vec_add(epel_h4_u8(src + x, fa), vec_unpackh(s2)), v_off), v_sh7);
            vec_s32 s1 = vec_sra(vec_add(vec_add(epel_h4_u8(src + x + 4, fa), vec_unpackl(s2)), v_off), v_sh7);
            store_u8_safe(dst + x, vec_packsu(vec_packs(s0, s1), zero16), 8);
        }
        for (; x < width; x++) {
            const uint8_t *p = src + x;
            int sum = f[0]*p[-1] + f[1]*p[0] + f[2]*p[1] + f[3]*p[2];
            dst[x] = av_clip_uint8((sum + src2[x] + 64) >> 7);
        }
        src  += srcstride;
        dst  += dststride;
        src2 += MAX_PB_SIZE;
    }
}

static void put_hevc_epel_v_8_altivec(int16_t *dst, const uint8_t *src, ptrdiff_t srcstride,
                                      int height, intptr_t mx, intptr_t my, int width)
{
    const int8_t *f = ff_hevc_epel_filters[my];
    const vec_s16 w0 = epel_w_vec[my][0], w1 = epel_w_vec[my][1];
    const vec_s32 zero = vec_splat_s32(0);
    const uint8_t *base = src - srcstride;
    (void)mx;

    for (int y = 0; y < height; y++) {
        int x = 0;
        for (; x + 8 <= width; x += 8) {
            vec_s16 hi[2], lo[2];
            load_8x_u8_pairs(base + x, srcstride, 2, hi, lo);
            vec_s32 s0 = vec_msums(hi[1], w1, vec_msums(hi[0], w0, zero));
            vec_s32 s1 = vec_msums(lo[1], w1, vec_msums(lo[0], w0, zero));
            store_s16_safe(dst + x, vec_packs(s0, s1), 8);
        }
        for (; x < width; x++) {
            const uint8_t *p = src + x;
            dst[x] = (int16_t)(f[0]*p[-srcstride] + f[1]*p[0] + f[2]*p[srcstride] + f[3]*p[2*srcstride]);
        }
        base += srcstride;
        src  += srcstride;
        dst  += MAX_PB_SIZE;
    }
}

static void put_hevc_epel_uni_v_8_altivec(uint8_t *dst, ptrdiff_t dststride,
                                          const uint8_t *src, ptrdiff_t srcstride,
                                          int height, intptr_t mx, intptr_t my, int width)
{
    const int8_t *f = ff_hevc_epel_filters[my];
    const vec_s16 w0 = epel_w_vec[my][0], w1 = epel_w_vec[my][1];
    const vec_s32 v_off = vec_sl(vec_splat_s32(1), vec_splat_u32(5));
    const vec_u32 v_sh6 = vec_splat_u32(6);
    const vec_s16 zero16 = vec_splat_s16(0);
    const uint8_t *base = src - srcstride;
    (void)mx;

    for (int y = 0; y < height; y++) {
        int x = 0;
        for (; x + 8 <= width; x += 8) {
            vec_s16 hi[2], lo[2];
            load_8x_u8_pairs(base + x, srcstride, 2, hi, lo);
            vec_s32 s0 = vec_msums(hi[1], w1, vec_msums(hi[0], w0, v_off));
            vec_s32 s1 = vec_msums(lo[1], w1, vec_msums(lo[0], w0, v_off));
            store_u8_safe(dst + x, vec_packsu(vec_packs(vec_sra(s0, v_sh6), vec_sra(s1, v_sh6)), zero16), 8);
        }
        for (; x < width; x++) {
            const uint8_t *p = src + x;
            dst[x] = av_clip_uint8((f[0]*p[-srcstride] + f[1]*p[0] + f[2]*p[srcstride] + f[3]*p[2*srcstride] + 32) >> 6);
        }
        base += srcstride;
        src  += srcstride;
        dst  += dststride;
    }
}

static void put_hevc_epel_bi_v_8_altivec(uint8_t *dst, ptrdiff_t dststride,
                                         const uint8_t *src, ptrdiff_t srcstride,
                                         const int16_t *src2, int height,
                                         intptr_t mx, intptr_t my, int width)
{
    const int8_t *f = ff_hevc_epel_filters[my];
    const vec_s16 w0 = epel_w_vec[my][0], w1 = epel_w_vec[my][1];
    const vec_s32 v_off = vec_sl(vec_splat_s32(1), vec_splat_u32(6));
    const vec_u32 v_sh7 = vec_splat_u32(7);
    const vec_s16 zero16 = vec_splat_s16(0);
    const uint8_t *base = src - srcstride;
    (void)mx;

    for (int y = 0; y < height; y++) {
        int x = 0;
        for (; x + 8 <= width; x += 8) {
            vec_s16 hi[2], lo[2], s2 = vec_ld(0, src2 + x);
            load_8x_u8_pairs(base + x, srcstride, 2, hi, lo);
            vec_s32 s0 = vec_msums(hi[1], w1, vec_msums(hi[0], w0, vec_add(vec_unpackh(s2), v_off)));
            vec_s32 s1 = vec_msums(lo[1], w1, vec_msums(lo[0], w0, vec_add(vec_unpackl(s2), v_off)));
            store_u8_safe(dst + x, vec_packsu(vec_packs(vec_sra(s0, v_sh7), vec_sra(s1, v_sh7)), zero16), 8);
        }
        for (; x < width; x++) {
            const uint8_t *p = src + x;
            int sum = f[0]*p[-srcstride] + f[1]*p[0] + f[2]*p[srcstride] + f[3]*p[2*srcstride];
            dst[x] = av_clip_uint8((sum + src2[x] + 64) >> 7);
        }
        base += srcstride;
        src  += srcstride;
        dst  += dststride;
        src2 += MAX_PB_SIZE;
    }
}

static void put_hevc_epel_hv_8_altivec(int16_t *dst, const uint8_t *src, ptrdiff_t srcstride,
                                       int height, intptr_t mx, intptr_t my, int width)
{
    int16_t tmp_arr[(MAX_PB_SIZE + EPEL_EXTRA) * MAX_PB_SIZE] __attribute__((aligned(16)));
    put_hevc_epel_h_8_altivec(tmp_arr, src - EPEL_EXTRA_BEFORE * srcstride, srcstride,
                              height + EPEL_EXTRA, mx, my, width);

    const int8_t *f = ff_hevc_epel_filters[my];
    const vec_s16 w0 = epel_w_vec[my][0], w1 = epel_w_vec[my][1];
    const vec_s32 zero = vec_splat_s32(0);
    const vec_u32 v_sh6 = vec_splat_u32(6);
    const int16_t *base = tmp_arr;

    for (int y = 0; y < height; y++) {
        int x = 0;
        for (; x + 8 <= width; x += 8) {
            vec_s16 hi[2], lo[2];
            load_8x_s16_pairs(base + x, MAX_PB_SIZE, 2, hi, lo);
            vec_s32 s0 = vec_msums(hi[1], w1, vec_msums(hi[0], w0, zero));
            vec_s32 s1 = vec_msums(lo[1], w1, vec_msums(lo[0], w0, zero));
            store_s16_safe(dst + x, vec_packs(vec_sra(s0, v_sh6), vec_sra(s1, v_sh6)), 8);
        }
        for (; x < width; x++) {
            const int16_t *p = base + MAX_PB_SIZE + x;
            dst[x] = (int16_t)((f[0]*p[-MAX_PB_SIZE] + f[1]*p[0] + f[2]*p[MAX_PB_SIZE] + f[3]*p[2*MAX_PB_SIZE]) >> 6);
        }
        base += MAX_PB_SIZE;
        dst  += MAX_PB_SIZE;
    }
}

static void put_hevc_epel_uni_hv_8_altivec(uint8_t *dst, ptrdiff_t dststride,
                                           const uint8_t *src, ptrdiff_t srcstride,
                                           int height, intptr_t mx, intptr_t my, int width)
{
    int16_t tmp_arr[(MAX_PB_SIZE + EPEL_EXTRA) * MAX_PB_SIZE] __attribute__((aligned(16)));
    put_hevc_epel_h_8_altivec(tmp_arr, src - EPEL_EXTRA_BEFORE * srcstride, srcstride,
                              height + EPEL_EXTRA, mx, my, width);

    const int8_t *f = ff_hevc_epel_filters[my];
    const vec_s16 w0 = epel_w_vec[my][0], w1 = epel_w_vec[my][1];
    const vec_s32 v_off  = vec_sl(vec_splat_s32(1), vec_splat_u32(11));
    const vec_u32 v_sh12 = vec_splat_u32(12);
    const vec_s16 zero16 = vec_splat_s16(0);
    const int16_t *base  = tmp_arr;

    for (int y = 0; y < height; y++) {
        int x = 0;
        for (; x + 8 <= width; x += 8) {
            vec_s16 hi[2], lo[2];
            load_8x_s16_pairs(base + x, MAX_PB_SIZE, 2, hi, lo);
            vec_s32 s0 = vec_msums(hi[1], w1, vec_msums(hi[0], w0, v_off));
            vec_s32 s1 = vec_msums(lo[1], w1, vec_msums(lo[0], w0, v_off));
            store_u8_safe(dst + x, vec_packsu(vec_packs(vec_sra(s0, v_sh12), vec_sra(s1, v_sh12)), zero16), 8);
        }
        for (; x < width; x++) {
            const int16_t *p = base + MAX_PB_SIZE + x;
            int sum = f[0]*p[-MAX_PB_SIZE] + f[1]*p[0] + f[2]*p[MAX_PB_SIZE] + f[3]*p[2*MAX_PB_SIZE];
            dst[x] = av_clip_uint8((sum + 2048) >> 12);
        }
        base += MAX_PB_SIZE;
        dst  += dststride;
    }
}

static void put_hevc_epel_bi_hv_8_altivec(uint8_t *dst, ptrdiff_t dststride,
                                          const uint8_t *src, ptrdiff_t srcstride,
                                          const int16_t *src2, int height,
                                          intptr_t mx, intptr_t my, int width)
{
    int16_t tmp_arr[(MAX_PB_SIZE + EPEL_EXTRA) * MAX_PB_SIZE] __attribute__((aligned(16)));
    put_hevc_epel_h_8_altivec(tmp_arr, src - EPEL_EXTRA_BEFORE * srcstride, srcstride,
                              height + EPEL_EXTRA, mx, my, width);

    const int8_t *f = ff_hevc_epel_filters[my];
    const vec_s16 w0 = epel_w_vec[my][0], w1 = epel_w_vec[my][1];
    const vec_u32 v_sh6  = vec_splat_u32(6);
    const vec_s32 v_off  = vec_sl(vec_splat_s32(1), vec_splat_u32(6));
    const vec_u32 v_sh7  = vec_splat_u32(7);
    const vec_s16 zero16 = vec_splat_s16(0);
    const vec_s32 zero   = vec_splat_s32(0);
    const int16_t *base  = tmp_arr;

    for (int y = 0; y < height; y++) {
        int x = 0;
        for (; x + 8 <= width; x += 8) {
            vec_s16 hi[2], lo[2], s2 = vec_ld(0, src2 + x);
            load_8x_s16_pairs(base + x, MAX_PB_SIZE, 2, hi, lo);
            vec_s32 s0 = vec_msums(hi[1], w1, vec_msums(hi[0], w0, zero));
            vec_s32 s1 = vec_msums(lo[1], w1, vec_msums(lo[0], w0, zero));
            s0 = vec_sra(vec_add(vec_add(vec_sra(s0, v_sh6), vec_unpackh(s2)), v_off), v_sh7);
            s1 = vec_sra(vec_add(vec_add(vec_sra(s1, v_sh6), vec_unpackl(s2)), v_off), v_sh7);
            store_u8_safe(dst + x, vec_packsu(vec_packs(s0, s1), zero16), 8);
        }
        for (; x < width; x++) {
            const int16_t *p = base + MAX_PB_SIZE + x;
            int sum = f[0]*p[-MAX_PB_SIZE] + f[1]*p[0] + f[2]*p[MAX_PB_SIZE] + f[3]*p[2*MAX_PB_SIZE];
            dst[x] = av_clip_uint8(((sum >> 6) + src2[x] + 64) >> 7);
        }
        base += MAX_PB_SIZE;
        dst  += dststride;
        src2 += MAX_PB_SIZE;
    }
}

/* ---------- 8-bit Weighted MC Implementation ---------- */

static void put_hevc_pel_uni_w_pixels_8_altivec(uint8_t *dst, ptrdiff_t dststride,
                                                  const uint8_t *src, ptrdiff_t srcstride,
                                                  int height, int denom, int wx, int ox,
                                                  intptr_t mx, intptr_t my, int width)
{
    LOAD_ZERO;
    const vec_u16 v_sh6 = vec_splat_u16(6);
    const vec_s16 zero16 = vec_splat_s16(0);
    McUniWParams wp;
    init_mc_uni_w_params(&wp, 8, denom, wx, ox);
    const int shift  = denom + 6;
    const int offset = 1 << (shift - 1);
    (void)mx; (void)my;

    for (int y = 0; y < height; y++) {
        int x = 0;
        for (; x + 8 <= width; x += 8) {
            vec_s16 vp = vec_sl((vec_s16)vec_mergeh(zero_u8v, unaligned_load(0, src + x)), v_sh6);
            vec_s32 d0, d1;
            uni_w_apply_s16(vp, &wp, &d0, &d1);
            store_u8_safe(dst + x, vec_packsu(vec_packs(d0, d1), zero16), 8);
        }
        if (x + 4 <= width) {
            vec_s16 vp = vec_sl((vec_s16)vec_mergeh(zero_u8v, unaligned_load(0, src + x)), v_sh6);
            vec_s32 d0, d1;
            uni_w_apply_s16(vp, &wp, &d0, &d1);
            store_u8_safe(dst + x, vec_packsu(vec_packs(d0, d0), zero16), 4);
            x += 4;
        }
        for (; x < width; x++)
            dst[x] = av_clip_uint8((((src[x] << 6) * wx + offset) >> shift) + ox);
        src += srcstride;
        dst += dststride;
    }
}

static void put_hevc_pel_bi_w_pixels_8_altivec(uint8_t *dst, ptrdiff_t dststride,
                                                 const uint8_t *src, ptrdiff_t srcstride,
                                                 const int16_t *src2, int height,
                                                 int denom, int wx0, int wx1,
                                                 int ox0, int ox1,
                                                 intptr_t mx, intptr_t my, int width)
{
    LOAD_ZERO;
    const vec_u16 v_sh6 = vec_splat_u16(6);
    const vec_s16 zero16 = vec_splat_s16(0);
    McBiWParams bp;
    init_mc_bi_w_params(&bp, 8, denom, wx0, wx1, ox0, ox1);
    const int log2Wd    = denom + 6;
    const int round_add = (ox0 + ox1 + 1) * (1 << log2Wd);
    (void)mx; (void)my;

    for (int y = 0; y < height; y++) {
        int x = 0;
        for (; x + 8 <= width; x += 8) {
            vec_s16 vp = vec_sl((vec_s16)vec_mergeh(zero_u8v, unaligned_load(0, src + x)), v_sh6);
            vec_s32 d0, d1;
            bi_w_apply_s16(vp, vec_ld(0, src2 + x), &bp, &d0, &d1);
            store_u8_safe(dst + x, vec_packsu(vec_packs(d0, d1), zero16), 8);
        }
        if (x + 4 <= width) {
            vec_s16 vp = vec_sl((vec_s16)vec_mergeh(zero_u8v, unaligned_load(0, src + x)), v_sh6);
            vec_s32 d0, d1;
            bi_w_apply_s16(vp, load_s16_4or8(src2, x), &bp, &d0, &d1);
            store_u8_safe(dst + x, vec_packsu(vec_packs(d0, d0), zero16), 4);
            x += 4;
        }
        for (; x < width; x++)
            dst[x] = av_clip_uint8(((src[x] << 6) * wx1 + src2[x] * wx0 + round_add) >> (log2Wd + 1));
        src  += srcstride;
        dst  += dststride;
        src2 += MAX_PB_SIZE;
    }
}

static void put_hevc_qpel_uni_w_h_8_altivec(uint8_t *dst, ptrdiff_t dststride,
                                            const uint8_t *src, ptrdiff_t srcstride,
                                            int height, int denom, int wx, int ox,
                                            intptr_t mx, intptr_t my, int width)
{
    const int8_t *f = ff_hevc_qpel_filters[mx];
    const vec_s8 fa = qpel_fa_vec[mx], fb = qpel_fb_vec[mx];
    const vec_s16 zero16 = vec_splat_s16(0);
    McUniWParams wp;
    init_mc_uni_w_params(&wp, 8, denom, wx, ox);
    const int shift  = denom + 6;
    const int offset = 1 << (shift - 1);
    (void)my;

    for (int y = 0; y < height; y++) {
        int x = 0;
        for (; x + 8 <= width; x += 8) {
            vec_s16 vp = vec_packs(qpel_h4_u8(src + x, fa, fb), qpel_h4_u8(src + x + 4, fa, fb));
            vec_s32 d0, d1;
            uni_w_apply_s16(vp, &wp, &d0, &d1);
            store_u8_safe(dst + x, vec_packsu(vec_packs(d0, d1), zero16), 8);
        }
        if (x + 4 <= width) {
            vec_s16 vp = vec_packs(qpel_h4_u8(src + x, fa, fb), vec_splat_s32(0));
            vec_s32 d0, d1;
            uni_w_apply_s16(vp, &wp, &d0, &d1);
            store_u8_safe(dst + x, vec_packsu(vec_packs(d0, d0), zero16), 4);
            x += 4;
        }
        for (; x < width; x++) {
            const uint8_t *p = src + x;
            int val = f[0]*p[-3] + f[1]*p[-2] + f[2]*p[-1] + f[3]*p[0] +
                      f[4]*p[1]  + f[5]*p[2]  + f[6]*p[3]  + f[7]*p[4];
            dst[x] = av_clip_uint8(((val * wx + offset) >> shift) + ox);
        }
        src += srcstride;
        dst += dststride;
    }
}

static void put_hevc_qpel_bi_w_h_8_altivec(uint8_t *dst, ptrdiff_t dststride,
                                           const uint8_t *src, ptrdiff_t srcstride,
                                           const int16_t *src2, int height,
                                           int denom, int wx0, int wx1,
                                           int ox0, int ox1,
                                           intptr_t mx, intptr_t my, int width)
{
    const int8_t *f = ff_hevc_qpel_filters[mx];
    const vec_s8 fa = qpel_fa_vec[mx], fb = qpel_fb_vec[mx];
    const vec_s16 zero16 = vec_splat_s16(0);
    McBiWParams bp;
    init_mc_bi_w_params(&bp, 8, denom, wx0, wx1, ox0, ox1);
    const int log2Wd    = denom + 6;
    const int round_add = (ox0 + ox1 + 1) * (1 << log2Wd);
    (void)my;

    for (int y = 0; y < height; y++) {
        int x = 0;
        for (; x + 8 <= width; x += 8) {
            vec_s16 vp = vec_packs(qpel_h4_u8(src + x, fa, fb), qpel_h4_u8(src + x + 4, fa, fb));
            vec_s32 d0, d1;
            bi_w_apply_s16(vp, vec_ld(0, src2 + x), &bp, &d0, &d1);
            store_u8_safe(dst + x, vec_packsu(vec_packs(d0, d1), zero16), 8);
        }
        if (x + 4 <= width) {
            vec_s16 vp = vec_packs(qpel_h4_u8(src + x, fa, fb), vec_splat_s32(0));
            vec_s32 d0, d1;
            bi_w_apply_s16(vp, load_s16_4or8(src2, x), &bp, &d0, &d1);
            store_u8_safe(dst + x, vec_packsu(vec_packs(d0, d0), zero16), 4);
            x += 4;
        }
        for (; x < width; x++) {
            const uint8_t *p = src + x;
            int val = f[0]*p[-3] + f[1]*p[-2] + f[2]*p[-1] + f[3]*p[0] +
                      f[4]*p[1]  + f[5]*p[2]  + f[6]*p[3]  + f[7]*p[4];
            dst[x] = av_clip_uint8((val * wx1 + src2[x] * wx0 + round_add) >> (log2Wd + 1));
        }
        src  += srcstride;
        dst  += dststride;
        src2 += MAX_PB_SIZE;
    }
}

static void put_hevc_qpel_uni_w_v_8_altivec(uint8_t *dst, ptrdiff_t dststride,
                                            const uint8_t *src, ptrdiff_t srcstride,
                                            int height, int denom, int wx, int ox,
                                            intptr_t mx, intptr_t my, int width)
{
    const int8_t *f = ff_hevc_qpel_filters[my];
    const vec_s16 w0 = qpel_w_vec[my][0], w1 = qpel_w_vec[my][1];
    const vec_s16 w2 = qpel_w_vec[my][2], w3 = qpel_w_vec[my][3];
    const vec_s16 zero16 = vec_splat_s16(0);
    const vec_s32 zero   = vec_splat_s32(0);
    const uint8_t *base  = src - 3 * srcstride;
    McUniWParams wp;
    init_mc_uni_w_params(&wp, 8, denom, wx, ox);
    const int shift  = denom + 6;
    const int offset = 1 << (shift - 1);
    (void)mx;

    for (int y = 0; y < height; y++) {
        int x = 0;
        for (; x + 8 <= width; x += 8) {
            vec_s16 hi[4], lo[4];
            load_8x_u8_pairs(base + x, srcstride, 4, hi, lo);
            vec_s32 s0 = vec_msums(hi[0], w0, zero);
            s0 = vec_msums(hi[1], w1, s0); s0 = vec_msums(hi[2], w2, s0); s0 = vec_msums(hi[3], w3, s0);
            vec_s32 s1 = vec_msums(lo[0], w0, zero);
            s1 = vec_msums(lo[1], w1, s1); s1 = vec_msums(lo[2], w2, s1); s1 = vec_msums(lo[3], w3, s1);
            vec_s32 d0, d1;
            uni_w_apply_s16(vec_packs(s0, s1), &wp, &d0, &d1);
            store_u8_safe(dst + x, vec_packsu(vec_packs(d0, d1), zero16), 8);
        }
        if (x + 4 <= width) {
            vec_s16 hi[4], lo[4];
            load_8x_u8_pairs(base + x, srcstride, 4, hi, lo);
            vec_s32 s0 = vec_msums(hi[0], w0, zero);
            s0 = vec_msums(hi[1], w1, s0); s0 = vec_msums(hi[2], w2, s0); s0 = vec_msums(hi[3], w3, s0);
            vec_s32 d0, d1;
            uni_w_apply_s16(vec_packs(s0, zero), &wp, &d0, &d1);
            store_u8_safe(dst + x, vec_packsu(vec_packs(d0, d0), zero16), 4);
            x += 4;
        }
        for (; x < width; x++) {
            const uint8_t *p = src + x;
            int val = f[0]*p[-3*srcstride] + f[1]*p[-2*srcstride] +
                      f[2]*p[-1*srcstride] + f[3]*p[ 0*srcstride] +
                      f[4]*p[ 1*srcstride] + f[5]*p[ 2*srcstride] +
                      f[6]*p[ 3*srcstride] + f[7]*p[ 4*srcstride];
            dst[x] = av_clip_uint8(((val * wx + offset) >> shift) + ox);
        }
        base += srcstride;
        src  += srcstride;
        dst  += dststride;
    }
}

static void put_hevc_qpel_bi_w_v_8_altivec(uint8_t *dst, ptrdiff_t dststride,
                                           const uint8_t *src, ptrdiff_t srcstride,
                                           const int16_t *src2, int height,
                                           int denom, int wx0, int wx1,
                                           int ox0, int ox1,
                                           intptr_t mx, intptr_t my, int width)
{
    const int8_t *f = ff_hevc_qpel_filters[my];
    const vec_s16 w0 = qpel_w_vec[my][0], w1 = qpel_w_vec[my][1];
    const vec_s16 w2 = qpel_w_vec[my][2], w3 = qpel_w_vec[my][3];
    const vec_s16 zero16 = vec_splat_s16(0);
    const vec_s32 zero   = vec_splat_s32(0);
    const uint8_t *base  = src - 3 * srcstride;
    McBiWParams bp;
    init_mc_bi_w_params(&bp, 8, denom, wx0, wx1, ox0, ox1);
    const int log2Wd    = denom + 6;
    const int round_add = (ox0 + ox1 + 1) * (1 << log2Wd);
    (void)mx;

    for (int y = 0; y < height; y++) {
        int x = 0;
        for (; x + 8 <= width; x += 8) {
            vec_s16 hi[4], lo[4];
            load_8x_u8_pairs(base + x, srcstride, 4, hi, lo);
            vec_s32 s0 = vec_msums(hi[0], w0, zero);
            s0 = vec_msums(hi[1], w1, s0); s0 = vec_msums(hi[2], w2, s0); s0 = vec_msums(hi[3], w3, s0);
            vec_s32 s1 = vec_msums(lo[0], w0, zero);
            s1 = vec_msums(lo[1], w1, s1); s1 = vec_msums(lo[2], w2, s1); s1 = vec_msums(lo[3], w3, s1);
            vec_s32 d0, d1;
            bi_w_apply_s16(vec_packs(s0, s1), vec_ld(0, src2 + x), &bp, &d0, &d1);
            store_u8_safe(dst + x, vec_packsu(vec_packs(d0, d1), zero16), 8);
        }
        if (x + 4 <= width) {
            vec_s16 hi[4], lo[4];
            load_8x_u8_pairs(base + x, srcstride, 4, hi, lo);
            vec_s32 s0 = vec_msums(hi[0], w0, zero);
            s0 = vec_msums(hi[1], w1, s0); s0 = vec_msums(hi[2], w2, s0); s0 = vec_msums(hi[3], w3, s0);
            vec_s32 d0, d1;
            bi_w_apply_s16(vec_packs(s0, zero), load_s16_4or8(src2, x), &bp, &d0, &d1);
            store_u8_safe(dst + x, vec_packsu(vec_packs(d0, d0), zero16), 4);
            x += 4;
        }
        for (; x < width; x++) {
            const uint8_t *p = src + x;
            int val = f[0]*p[-3*srcstride] + f[1]*p[-2*srcstride] +
                      f[2]*p[-1*srcstride] + f[3]*p[ 0*srcstride] +
                      f[4]*p[ 1*srcstride] + f[5]*p[ 2*srcstride] +
                      f[6]*p[ 3*srcstride] + f[7]*p[ 4*srcstride];
            dst[x] = av_clip_uint8((val * wx1 + src2[x] * wx0 + round_add) >> (log2Wd + 1));
        }
        base += srcstride;
        src  += srcstride;
        dst  += dststride;
        src2 += MAX_PB_SIZE;
    }
}

static void put_hevc_qpel_uni_w_hv_8_altivec(uint8_t *dst, ptrdiff_t dststride,
                                             const uint8_t *src, ptrdiff_t srcstride,
                                             int height, int denom, int wx, int ox,
                                             intptr_t mx, intptr_t my, int width)
{
    int16_t tmp_arr[(MAX_PB_SIZE + QPEL_EXTRA) * MAX_PB_SIZE] __attribute__((aligned(16)));
    put_hevc_qpel_h_8_altivec(tmp_arr, src - QPEL_EXTRA_BEFORE * srcstride, srcstride,
                              height + QPEL_EXTRA, mx, my, width);

    const int8_t *f = ff_hevc_qpel_filters[my];
    const vec_s16 w0 = qpel_w_vec[my][0], w1 = qpel_w_vec[my][1];
    const vec_s16 w2 = qpel_w_vec[my][2], w3 = qpel_w_vec[my][3];
    const vec_u32 v_sh6  = vec_splat_u32(6);
    const vec_s16 zero16 = vec_splat_s16(0);
    const vec_s32 zero   = vec_splat_s32(0);
    const int16_t *base  = tmp_arr;
    McUniWParams wp;
    init_mc_uni_w_params(&wp, 8, denom, wx, ox);
    const int shift  = denom + 6;
    const int offset = 1 << (shift - 1);

    for (int y = 0; y < height; y++) {
        int x = 0;
        for (; x + 8 <= width; x += 8) {
            vec_s16 hi[4], lo[4];
            load_8x_s16_pairs(base + x, MAX_PB_SIZE, 4, hi, lo);
            vec_s32 s0 = vec_msums(hi[0], w0, zero);
            s0 = vec_msums(hi[1], w1, s0); s0 = vec_msums(hi[2], w2, s0); s0 = vec_msums(hi[3], w3, s0);
            vec_s32 s1 = vec_msums(lo[0], w0, zero);
            s1 = vec_msums(lo[1], w1, s1); s1 = vec_msums(lo[2], w2, s1); s1 = vec_msums(lo[3], w3, s1);
            vec_s32 d0, d1;
            uni_w_apply_s16(vec_packs(vec_sra(s0, v_sh6), vec_sra(s1, v_sh6)), &wp, &d0, &d1);
            store_u8_safe(dst + x, vec_packsu(vec_packs(d0, d1), zero16), 8);
        }
        if (x + 4 <= width) {
            vec_s16 hi[4], lo[4];
            load_8x_s16_pairs(base + x, MAX_PB_SIZE, 4, hi, lo);
            vec_s32 s0 = vec_msums(hi[0], w0, zero);
            s0 = vec_msums(hi[1], w1, s0); s0 = vec_msums(hi[2], w2, s0); s0 = vec_msums(hi[3], w3, s0);
            vec_s32 d0, d1;
            uni_w_apply_s16(vec_packs(vec_sra(s0, v_sh6), zero), &wp, &d0, &d1);
            store_u8_safe(dst + x, vec_packsu(vec_packs(d0, d0), zero16), 4);
            x += 4;
        }
        for (; x < width; x++) {
            const int16_t *p = base + 3 * MAX_PB_SIZE + x;
            int sum = f[0]*p[-3*MAX_PB_SIZE] + f[1]*p[-2*MAX_PB_SIZE] +
                      f[2]*p[-1*MAX_PB_SIZE] + f[3]*p[ 0*MAX_PB_SIZE] +
                      f[4]*p[ 1*MAX_PB_SIZE] + f[5]*p[ 2*MAX_PB_SIZE] +
                      f[6]*p[ 3*MAX_PB_SIZE] + f[7]*p[ 4*MAX_PB_SIZE];
            dst[x] = av_clip_uint8((((sum >> 6) * wx + offset) >> shift) + ox);
        }
        base += MAX_PB_SIZE;
        dst  += dststride;
    }
}

static void put_hevc_qpel_bi_w_hv_8_altivec(uint8_t *dst, ptrdiff_t dststride,
                                            const uint8_t *src, ptrdiff_t srcstride,
                                            const int16_t *src2, int height,
                                            int denom, int wx0, int wx1,
                                            int ox0, int ox1,
                                            intptr_t mx, intptr_t my, int width)
{
    int16_t tmp_arr[(MAX_PB_SIZE + QPEL_EXTRA) * MAX_PB_SIZE] __attribute__((aligned(16)));
    put_hevc_qpel_h_8_altivec(tmp_arr, src - QPEL_EXTRA_BEFORE * srcstride, srcstride,
                              height + QPEL_EXTRA, mx, my, width);

    const int8_t *f = ff_hevc_qpel_filters[my];
    const vec_s16 w0 = qpel_w_vec[my][0], w1 = qpel_w_vec[my][1];
    const vec_s16 w2 = qpel_w_vec[my][2], w3 = qpel_w_vec[my][3];
    const vec_u32 v_sh6  = vec_splat_u32(6);
    const vec_s16 zero16 = vec_splat_s16(0);
    const vec_s32 zero   = vec_splat_s32(0);
    const int16_t *base  = tmp_arr;
    McBiWParams bp;
    init_mc_bi_w_params(&bp, 8, denom, wx0, wx1, ox0, ox1);
    const int log2Wd    = denom + 6;
    const int round_add = (ox0 + ox1 + 1) * (1 << log2Wd);

    for (int y = 0; y < height; y++) {
        int x = 0;
        for (; x + 8 <= width; x += 8) {
            vec_s16 hi[4], lo[4];
            load_8x_s16_pairs(base + x, MAX_PB_SIZE, 4, hi, lo);
            vec_s32 s0 = vec_msums(hi[0], w0, zero);
            s0 = vec_msums(hi[1], w1, s0); s0 = vec_msums(hi[2], w2, s0); s0 = vec_msums(hi[3], w3, s0);
            vec_s32 s1 = vec_msums(lo[0], w0, zero);
            s1 = vec_msums(lo[1], w1, s1); s1 = vec_msums(lo[2], w2, s1); s1 = vec_msums(lo[3], w3, s1);
            vec_s32 d0, d1;
            bi_w_apply_s16(vec_packs(vec_sra(s0, v_sh6), vec_sra(s1, v_sh6)),
                           vec_ld(0, src2 + x), &bp, &d0, &d1);
            store_u8_safe(dst + x, vec_packsu(vec_packs(d0, d1), zero16), 8);
        }
        if (x + 4 <= width) {
            vec_s16 hi[4], lo[4];
            load_8x_s16_pairs(base + x, MAX_PB_SIZE, 4, hi, lo);
            vec_s32 s0 = vec_msums(hi[0], w0, zero);
            s0 = vec_msums(hi[1], w1, s0); s0 = vec_msums(hi[2], w2, s0); s0 = vec_msums(hi[3], w3, s0);
            vec_s32 d0, d1;
            bi_w_apply_s16(vec_packs(vec_sra(s0, v_sh6), zero),
                           load_s16_4or8(src2, x), &bp, &d0, &d1);
            store_u8_safe(dst + x, vec_packsu(vec_packs(d0, d0), zero16), 4);
            x += 4;
        }
        for (; x < width; x++) {
            const int16_t *p = base + 3 * MAX_PB_SIZE + x;
            int sum = f[0]*p[-3*MAX_PB_SIZE] + f[1]*p[-2*MAX_PB_SIZE] +
                      f[2]*p[-1*MAX_PB_SIZE] + f[3]*p[ 0*MAX_PB_SIZE] +
                      f[4]*p[ 1*MAX_PB_SIZE] + f[5]*p[ 2*MAX_PB_SIZE] +
                      f[6]*p[ 3*MAX_PB_SIZE] + f[7]*p[ 4*MAX_PB_SIZE];
            dst[x] = av_clip_uint8(((sum >> 6) * wx1 + src2[x] * wx0 + round_add) >> (log2Wd + 1));
        }
        base += MAX_PB_SIZE;
        dst  += dststride;
        src2 += MAX_PB_SIZE;
    }
}

static void put_hevc_epel_uni_w_h_8_altivec(uint8_t *dst, ptrdiff_t dststride,
                                            const uint8_t *src, ptrdiff_t srcstride,
                                            int height, int denom, int wx, int ox,
                                            intptr_t mx, intptr_t my, int width)
{
    const int8_t *f = ff_hevc_epel_filters[mx];
    const vec_s8 fa = epel_fa_vec[mx];
    const vec_s16 zero16 = vec_splat_s16(0);
    McUniWParams wp;
    init_mc_uni_w_params(&wp, 8, denom, wx, ox);
    const int shift  = denom + 6;
    const int offset = 1 << (shift - 1);
    (void)my;

    for (int y = 0; y < height; y++) {
        int x = 0;
        for (; x + 8 <= width; x += 8) {
            vec_s16 vp = vec_packs(epel_h4_u8(src + x, fa), epel_h4_u8(src + x + 4, fa));
            vec_s32 d0, d1;
            uni_w_apply_s16(vp, &wp, &d0, &d1);
            store_u8_safe(dst + x, vec_packsu(vec_packs(d0, d1), zero16), 8);
        }
        if (x + 4 <= width) {
            vec_s16 vp = vec_packs(epel_h4_u8(src + x, fa), vec_splat_s32(0));
            vec_s32 d0, d1;
            uni_w_apply_s16(vp, &wp, &d0, &d1);
            store_u8_safe(dst + x, vec_packsu(vec_packs(d0, d0), zero16), 4);
            x += 4;
        }
        for (; x < width; x++) {
            const uint8_t *p = src + x;
            int val = f[0]*p[-1] + f[1]*p[0] + f[2]*p[1] + f[3]*p[2];
            dst[x] = av_clip_uint8(((val * wx + offset) >> shift) + ox);
        }
        src += srcstride;
        dst += dststride;
    }
}

static void put_hevc_epel_bi_w_h_8_altivec(uint8_t *dst, ptrdiff_t dststride,
                                           const uint8_t *src, ptrdiff_t srcstride,
                                           const int16_t *src2, int height,
                                           int denom, int wx0, int wx1,
                                           int ox0, int ox1,
                                           intptr_t mx, intptr_t my, int width)
{
    const int8_t *f = ff_hevc_epel_filters[mx];
    const vec_s8 fa = epel_fa_vec[mx];
    const vec_s16 zero16 = vec_splat_s16(0);
    McBiWParams bp;
    init_mc_bi_w_params(&bp, 8, denom, wx0, wx1, ox0, ox1);
    const int log2Wd    = denom + 6;
    const int round_add = (ox0 + ox1 + 1) * (1 << log2Wd);
    (void)my;

    for (int y = 0; y < height; y++) {
        int x = 0;
        for (; x + 8 <= width; x += 8) {
            vec_s16 vp = vec_packs(epel_h4_u8(src + x, fa), epel_h4_u8(src + x + 4, fa));
            vec_s32 d0, d1;
            bi_w_apply_s16(vp, vec_ld(0, src2 + x), &bp, &d0, &d1);
            store_u8_safe(dst + x, vec_packsu(vec_packs(d0, d1), zero16), 8);
        }
        if (x + 4 <= width) {
            vec_s16 vp = vec_packs(epel_h4_u8(src + x, fa), vec_splat_s32(0));
            vec_s32 d0, d1;
            bi_w_apply_s16(vp, load_s16_4or8(src2, x), &bp, &d0, &d1);
            store_u8_safe(dst + x, vec_packsu(vec_packs(d0, d0), zero16), 4);
            x += 4;
        }
        for (; x < width; x++) {
            const uint8_t *p = src + x;
            int val = f[0]*p[-1] + f[1]*p[0] + f[2]*p[1] + f[3]*p[2];
            dst[x] = av_clip_uint8((val * wx1 + src2[x] * wx0 + round_add) >> (log2Wd + 1));
        }
        src  += srcstride;
        dst  += dststride;
        src2 += MAX_PB_SIZE;
    }
}

static void put_hevc_epel_uni_w_v_8_altivec(uint8_t *dst, ptrdiff_t dststride,
                                            const uint8_t *src, ptrdiff_t srcstride,
                                            int height, int denom, int wx, int ox,
                                            intptr_t mx, intptr_t my, int width)
{
    const int8_t *f = ff_hevc_epel_filters[my];
    const vec_s16 w0 = epel_w_vec[my][0], w1 = epel_w_vec[my][1];
    const vec_s16 zero16 = vec_splat_s16(0);
    const vec_s32 zero   = vec_splat_s32(0);
    const uint8_t *base  = src - srcstride;
    McUniWParams wp;
    init_mc_uni_w_params(&wp, 8, denom, wx, ox);
    const int shift  = denom + 6;
    const int offset = 1 << (shift - 1);
    (void)mx;

    for (int y = 0; y < height; y++) {
        int x = 0;
        for (; x + 8 <= width; x += 8) {
            vec_s16 hi[2], lo[2];
            load_8x_u8_pairs(base + x, srcstride, 2, hi, lo);
            vec_s32 s0 = vec_msums(hi[1], w1, vec_msums(hi[0], w0, zero));
            vec_s32 s1 = vec_msums(lo[1], w1, vec_msums(lo[0], w0, zero));
            vec_s32 d0, d1;
            uni_w_apply_s16(vec_packs(s0, s1), &wp, &d0, &d1);
            store_u8_safe(dst + x, vec_packsu(vec_packs(d0, d1), zero16), 8);
        }
        if (x + 4 <= width) {
            vec_s16 hi[2], lo[2];
            load_8x_u8_pairs(base + x, srcstride, 2, hi, lo);
            vec_s32 s0 = vec_msums(hi[1], w1, vec_msums(hi[0], w0, zero));
            vec_s32 d0, d1;
            uni_w_apply_s16(vec_packs(s0, zero), &wp, &d0, &d1);
            store_u8_safe(dst + x, vec_packsu(vec_packs(d0, d0), zero16), 4);
            x += 4;
        }
        for (; x < width; x++) {
            const uint8_t *p = src + x;
            int val = f[0]*p[-srcstride] + f[1]*p[0] + f[2]*p[srcstride] + f[3]*p[2*srcstride];
            dst[x] = av_clip_uint8(((val * wx + offset) >> shift) + ox);
        }
        base += srcstride;
        src  += srcstride;
        dst  += dststride;
    }
}

static void put_hevc_epel_bi_w_v_8_altivec(uint8_t *dst, ptrdiff_t dststride,
                                           const uint8_t *src, ptrdiff_t srcstride,
                                           const int16_t *src2, int height,
                                           int denom, int wx0, int wx1,
                                           int ox0, int ox1,
                                           intptr_t mx, intptr_t my, int width)
{
    const int8_t *f = ff_hevc_epel_filters[my];
    const vec_s16 w0 = epel_w_vec[my][0], w1 = epel_w_vec[my][1];
    const vec_s16 zero16 = vec_splat_s16(0);
    const vec_s32 zero   = vec_splat_s32(0);
    const uint8_t *base  = src - srcstride;
    McBiWParams bp;
    init_mc_bi_w_params(&bp, 8, denom, wx0, wx1, ox0, ox1);
    const int log2Wd    = denom + 6;
    const int round_add = (ox0 + ox1 + 1) * (1 << log2Wd);
    (void)mx;

    for (int y = 0; y < height; y++) {
        int x = 0;
        for (; x + 8 <= width; x += 8) {
            vec_s16 hi[2], lo[2];
            load_8x_u8_pairs(base + x, srcstride, 2, hi, lo);
            vec_s32 s0 = vec_msums(hi[1], w1, vec_msums(hi[0], w0, zero));
            vec_s32 s1 = vec_msums(lo[1], w1, vec_msums(lo[0], w0, zero));
            vec_s32 d0, d1;
            bi_w_apply_s16(vec_packs(s0, s1), vec_ld(0, src2 + x), &bp, &d0, &d1);
            store_u8_safe(dst + x, vec_packsu(vec_packs(d0, d1), zero16), 8);
        }
        if (x + 4 <= width) {
            vec_s16 hi[2], lo[2];
            load_8x_u8_pairs(base + x, srcstride, 2, hi, lo);
            vec_s32 s0 = vec_msums(hi[1], w1, vec_msums(hi[0], w0, zero));
            vec_s32 d0, d1;
            bi_w_apply_s16(vec_packs(s0, zero), load_s16_4or8(src2, x), &bp, &d0, &d1);
            store_u8_safe(dst + x, vec_packsu(vec_packs(d0, d0), zero16), 4);
            x += 4;
        }
        for (; x < width; x++) {
            const uint8_t *p = src + x;
            int val = f[0]*p[-srcstride] + f[1]*p[0] + f[2]*p[srcstride] + f[3]*p[2*srcstride];
            dst[x] = av_clip_uint8((val * wx1 + src2[x] * wx0 + round_add) >> (log2Wd + 1));
        }
        base += srcstride;
        src  += srcstride;
        dst  += dststride;
        src2 += MAX_PB_SIZE;
    }
}

static void put_hevc_epel_uni_w_hv_8_altivec(uint8_t *dst, ptrdiff_t dststride,
                                             const uint8_t *src, ptrdiff_t srcstride,
                                             int height, int denom, int wx, int ox,
                                             intptr_t mx, intptr_t my, int width)
{
    int16_t tmp_arr[(MAX_PB_SIZE + EPEL_EXTRA) * MAX_PB_SIZE] __attribute__((aligned(16)));
    put_hevc_epel_h_8_altivec(tmp_arr, src - EPEL_EXTRA_BEFORE * srcstride, srcstride,
                              height + EPEL_EXTRA, mx, my, width);

    const int8_t *f = ff_hevc_epel_filters[my];
    const vec_s16 w0 = epel_w_vec[my][0], w1 = epel_w_vec[my][1];
    const vec_u32 v_sh6  = vec_splat_u32(6);
    const vec_s16 zero16 = vec_splat_s16(0);
    const vec_s32 zero   = vec_splat_s32(0);
    const int16_t *base  = tmp_arr;
    McUniWParams wp;
    init_mc_uni_w_params(&wp, 8, denom, wx, ox);
    const int shift  = denom + 6;
    const int offset = 1 << (shift - 1);

    for (int y = 0; y < height; y++) {
        int x = 0;
        for (; x + 8 <= width; x += 8) {
            vec_s16 hi[2], lo[2];
            load_8x_s16_pairs(base + x, MAX_PB_SIZE, 2, hi, lo);
            vec_s32 s0 = vec_msums(hi[1], w1, vec_msums(hi[0], w0, zero));
            vec_s32 s1 = vec_msums(lo[1], w1, vec_msums(lo[0], w0, zero));
            vec_s32 d0, d1;
            uni_w_apply_s16(vec_packs(vec_sra(s0, v_sh6), vec_sra(s1, v_sh6)), &wp, &d0, &d1);
            store_u8_safe(dst + x, vec_packsu(vec_packs(d0, d1), zero16), 8);
        }
        if (x + 4 <= width) {
            vec_s16 hi[2], lo[2];
            load_8x_s16_pairs(base + x, MAX_PB_SIZE, 2, hi, lo);
            vec_s32 s0 = vec_msums(hi[1], w1, vec_msums(hi[0], w0, zero));
            vec_s32 d0, d1;
            uni_w_apply_s16(vec_packs(vec_sra(s0, v_sh6), zero), &wp, &d0, &d1);
            store_u8_safe(dst + x, vec_packsu(vec_packs(d0, d0), zero16), 4);
            x += 4;
        }
        for (; x < width; x++) {
            const int16_t *p = base + MAX_PB_SIZE + x;
            int sum = f[0]*p[-MAX_PB_SIZE] + f[1]*p[0] + f[2]*p[MAX_PB_SIZE] + f[3]*p[2*MAX_PB_SIZE];
            dst[x] = av_clip_uint8((((sum >> 6) * wx + offset) >> shift) + ox);
        }
        base += MAX_PB_SIZE;
        dst  += dststride;
    }
}

static void put_hevc_epel_bi_w_hv_8_altivec(uint8_t *dst, ptrdiff_t dststride,
                                            const uint8_t *src, ptrdiff_t srcstride,
                                            const int16_t *src2, int height,
                                            int denom, int wx0, int wx1,
                                            int ox0, int ox1,
                                            intptr_t mx, intptr_t my, int width)
{
    int16_t tmp_arr[(MAX_PB_SIZE + EPEL_EXTRA) * MAX_PB_SIZE] __attribute__((aligned(16)));
    put_hevc_epel_h_8_altivec(tmp_arr, src - EPEL_EXTRA_BEFORE * srcstride, srcstride,
                              height + EPEL_EXTRA, mx, my, width);

    const int8_t *f = ff_hevc_epel_filters[my];
    const vec_s16 w0 = epel_w_vec[my][0], w1 = epel_w_vec[my][1];
    const vec_u32 v_sh6  = vec_splat_u32(6);
    const vec_s16 zero16 = vec_splat_s16(0);
    const vec_s32 zero   = vec_splat_s32(0);
    const int16_t *base  = tmp_arr;
    McBiWParams bp;
    init_mc_bi_w_params(&bp, 8, denom, wx0, wx1, ox0, ox1);
    const int log2Wd    = denom + 6;
    const int round_add = (ox0 + ox1 + 1) * (1 << log2Wd);

    for (int y = 0; y < height; y++) {
        int x = 0;
        for (; x + 8 <= width; x += 8) {
            vec_s16 hi[2], lo[2];
            load_8x_s16_pairs(base + x, MAX_PB_SIZE, 2, hi, lo);
            vec_s32 s0 = vec_msums(hi[1], w1, vec_msums(hi[0], w0, zero));
            vec_s32 s1 = vec_msums(lo[1], w1, vec_msums(lo[0], w0, zero));
            vec_s32 d0, d1;
            bi_w_apply_s16(vec_packs(vec_sra(s0, v_sh6), vec_sra(s1, v_sh6)),
                           vec_ld(0, src2 + x), &bp, &d0, &d1);
            store_u8_safe(dst + x, vec_packsu(vec_packs(d0, d1), zero16), 8);
        }
        if (x + 4 <= width) {
            vec_s16 hi[2], lo[2];
            load_8x_s16_pairs(base + x, MAX_PB_SIZE, 2, hi, lo);
            vec_s32 s0 = vec_msums(hi[1], w1, vec_msums(hi[0], w0, zero));
            vec_s32 d0, d1;
            bi_w_apply_s16(vec_packs(vec_sra(s0, v_sh6), zero),
                           load_s16_4or8(src2, x), &bp, &d0, &d1);
            store_u8_safe(dst + x, vec_packsu(vec_packs(d0, d0), zero16), 4);
            x += 4;
        }
        for (; x < width; x++) {
            const int16_t *p = base + MAX_PB_SIZE + x;
            int sum = f[0]*p[-MAX_PB_SIZE] + f[1]*p[0] + f[2]*p[MAX_PB_SIZE] + f[3]*p[2*MAX_PB_SIZE];
            dst[x] = av_clip_uint8(((sum >> 6) * wx1 + src2[x] * wx0 + round_add) >> (log2Wd + 1));
        }
        base += MAX_PB_SIZE;
        dst  += dststride;
        src2 += MAX_PB_SIZE;
    }
}

/* ---------- 10-bit Vector MC Primitives ---------- */

static av_always_inline vec_s16 clip_u10_vec(vec_s32 hi, vec_s32 lo)
{
    const vec_s16 zero16 = vec_splat_s16(0);
    const vec_s16 max10  = mc_max10_vec;
    vec_s16 p = vec_packs(hi, lo);
    return vec_max(zero16, vec_min(max10, p));
}

static void put_hevc_pel_pixels_10_altivec(int16_t *dst, const uint8_t *_src, ptrdiff_t _srcstride,
                                           int height, intptr_t mx, intptr_t my, int width)
{
    const uint16_t *src = (const uint16_t *)_src;
    ptrdiff_t srcstride = _srcstride >> 1;
    const vec_u16 v_sh4 = vec_splat_u16(4);
    (void)mx; (void)my;

    for (int y = 0; y < height; y++) {
        if (y + 2 < height)
            __builtin_prefetch(src + 2 * srcstride, 0, 3);
        int x = 0;
        for (; x + 8 <= width; x += 8) {
            vec_s16 s = (vec_s16)unaligned_load(0, (const uint8_t *)(src + x));
            store_s16_safe(dst + x, vec_sl(s, v_sh4), 8);
        }
        for (; x < width; x++)
            dst[x] = (int16_t)(src[x] << 4);
        src += srcstride;
        dst += MAX_PB_SIZE;
    }
}

static void put_hevc_pel_uni_pixels_10_altivec(uint8_t *_dst, ptrdiff_t _dststride,
                                               const uint8_t *_src, ptrdiff_t _srcstride,
                                               int height, intptr_t mx, intptr_t my, int width)
{
    (void)mx; (void)my;
    size_t bytes = (size_t)width << 1;
    for (int y = 0; y < height; y++) {
        memcpy(_dst, _src, bytes);
        _src += _srcstride;
        _dst += _dststride;
    }
}

static void put_hevc_pel_bi_pixels_10_altivec(uint8_t *_dst, ptrdiff_t _dststride,
                                              const uint8_t *_src, ptrdiff_t _srcstride,
                                              const int16_t *src2, int height,
                                              intptr_t mx, intptr_t my, int width)
{
    const uint16_t *src = (const uint16_t *)_src;
    uint16_t *dst       = (uint16_t *)_dst;
    ptrdiff_t srcstride = _srcstride >> 1;
    ptrdiff_t dststride = _dststride >> 1;
    const vec_u16 v_sh4 = vec_splat_u16(4);
    const vec_s32 v_off = vec_sl(vec_splat_s32(1), vec_splat_u32(4));
    const vec_u32 v_sh5 = vec_splat_u32(5);
    (void)mx; (void)my;

    for (int y = 0; y < height; y++) {
        if (y + 2 < height)
            __builtin_prefetch(src + 2 * srcstride, 0, 3);
        int x = 0;
        for (; x + 8 <= width; x += 8) {
            vec_s16 s  = vec_sl((vec_s16)unaligned_load(0, (const uint8_t *)(src + x)), v_sh4);
            vec_s16 s2 = vec_ld(0, src2 + x);
            vec_s32 hi = vec_sra(vec_add(vec_add(vec_unpackh(s), vec_unpackh(s2)), v_off), v_sh5);
            vec_s32 lo = vec_sra(vec_add(vec_add(vec_unpackl(s), vec_unpackl(s2)), v_off), v_sh5);
            store_s16_safe((int16_t *)(dst + x), clip_u10_vec(hi, lo), 8);
        }
        for (; x < width; x++)
            dst[x] = av_clip_uintp2(((src[x] << 4) + src2[x] + 16) >> 5, 10);
        src  += srcstride;
        dst  += dststride;
        src2 += MAX_PB_SIZE;
    }
}

static av_always_inline void qpel_h8_u16(const uint16_t *p,
                                       vec_s16 w0, vec_s16 w1, vec_s16 w2, vec_s16 w3,
                                       vec_s32 *out_hi, vec_s32 *out_lo)
{
    const vec_s32 zero = vec_splat_s32(0);
    vec_s16 a = (vec_s16)unaligned_load(0, (const uint8_t *)(p - 3));
    vec_s16 b = (vec_s16)unaligned_load(0, (const uint8_t *)(p + 5));
    vec_s16 s0 = a;
    vec_s16 s1 = vec_sld(a, b, 2);
    vec_s16 s2 = vec_sld(a, b, 4);
    vec_s16 s3 = vec_sld(a, b, 6);
    vec_s16 s4 = vec_sld(a, b, 8);
    vec_s16 s5 = vec_sld(a, b, 10);
    vec_s16 s6 = vec_sld(a, b, 12);
    vec_s16 s7 = vec_sld(a, b, 14);

    vec_s32 hi = vec_msums(vec_mergeh(s0, s1), w0, zero);
    hi = vec_msums(vec_mergeh(s2, s3), w1, hi);
    hi = vec_msums(vec_mergeh(s4, s5), w2, hi);
    *out_hi = vec_msums(vec_mergeh(s6, s7), w3, hi);

    vec_s32 lo = vec_msums(vec_mergel(s0, s1), w0, zero);
    lo = vec_msums(vec_mergel(s2, s3), w1, lo);
    lo = vec_msums(vec_mergel(s4, s5), w2, lo);
    *out_lo = vec_msums(vec_mergel(s6, s7), w3, lo);
}

static av_always_inline vec_s32 qpel_h4_u16(const uint16_t *p,
                                          vec_s16 w0, vec_s16 w1, vec_s16 w2, vec_s16 w3)
{
    const vec_s32 zero = vec_splat_s32(0);
    vec_s16 a = (vec_s16)unaligned_load(0, (const uint8_t *)(p - 3));
    vec_s16 b = (vec_s16)unaligned_load(0, (const uint8_t *)(p + 5));
    vec_s16 s0 = a;
    vec_s16 s1 = vec_sld(a, b, 2);
    vec_s16 s2 = vec_sld(a, b, 4);
    vec_s16 s3 = vec_sld(a, b, 6);
    vec_s16 s4 = vec_sld(a, b, 8);
    vec_s16 s5 = vec_sld(a, b, 10);
    vec_s16 s6 = vec_sld(a, b, 12);
    vec_s16 s7 = vec_sld(a, b, 14);

    vec_s32 hi = vec_msums(vec_mergeh(s0, s1), w0, zero);
    hi = vec_msums(vec_mergeh(s2, s3), w1, hi);
    hi = vec_msums(vec_mergeh(s4, s5), w2, hi);
    return vec_msums(vec_mergeh(s6, s7), w3, hi);
}

static av_always_inline void epel_h8_u16(const uint16_t *p,
                                       vec_s16 w0, vec_s16 w1,
                                       vec_s32 *out_hi, vec_s32 *out_lo)
{
    const vec_s32 zero = vec_splat_s32(0);
    vec_s16 a = (vec_s16)unaligned_load(0, (const uint8_t *)(p - 1));
    vec_s16 b = (vec_s16)unaligned_load(0, (const uint8_t *)(p + 7));
    vec_s16 s0 = a;
    vec_s16 s1 = vec_sld(a, b, 2);
    vec_s16 s2 = vec_sld(a, b, 4);
    vec_s16 s3 = vec_sld(a, b, 6);

    *out_hi = vec_msums(vec_mergeh(s2, s3), w1, vec_msums(vec_mergeh(s0, s1), w0, zero));
    *out_lo = vec_msums(vec_mergel(s2, s3), w1, vec_msums(vec_mergel(s0, s1), w0, zero));
}

static av_always_inline vec_s32 epel_h4_u16(const uint16_t *p, vec_s16 w0, vec_s16 w1)
{
    const vec_s32 zero = vec_splat_s32(0);
    vec_s16 a = (vec_s16)unaligned_load(0, (const uint8_t *)(p - 1));
    vec_s16 s0 = a;
    vec_s16 s1 = vec_sld(a, a, 2);
    vec_s16 s2 = vec_sld(a, a, 4);
    vec_s16 s3 = vec_sld(a, a, 6);

    return vec_msums(vec_mergeh(s2, s3), w1, vec_msums(vec_mergeh(s0, s1), w0, zero));
}

static void put_hevc_qpel_h_10_altivec(int16_t *dst, const uint8_t *_src, ptrdiff_t _srcstride,
                                       int height, intptr_t mx, intptr_t my, int width)
{
    const uint16_t *src = (const uint16_t *)_src;
    ptrdiff_t srcstride = _srcstride >> 1;
    const int8_t *f = ff_hevc_qpel_filters[mx];
    const vec_s16 w0 = qpel_w_vec[mx][0], w1 = qpel_w_vec[mx][1];
    const vec_s16 w2 = qpel_w_vec[mx][2], w3 = qpel_w_vec[mx][3];
    const vec_u32 v_sh2 = vec_splat_u32(2);
    (void)my;

    for (int y = 0; y < height; y++) {
        if (y + 2 < height)
            __builtin_prefetch(src + 2 * srcstride, 0, 3);
        int x = 0;
        for (; x + 8 <= width; x += 8) {
            vec_s32 s0, s1;
            qpel_h8_u16(src + x, w0, w1, w2, w3, &s0, &s1);
            store_s16_safe(dst + x, vec_packs(vec_sra(s0, v_sh2), vec_sra(s1, v_sh2)), 8);
        }
        for (; x + 4 <= width; x += 4) {
            vec_s32 s0 = vec_sra(qpel_h4_u16(src + x, w0, w1, w2, w3), v_sh2);
            store_s16_safe(dst + x, vec_packs(s0, s0), 4);
        }
        for (; x < width; x++) {
            const uint16_t *p = src + x;
            int sum = f[0]*p[-3] + f[1]*p[-2] + f[2]*p[-1] + f[3]*p[0] +
                      f[4]*p[1]  + f[5]*p[2]  + f[6]*p[3]  + f[7]*p[4];
            dst[x] = (int16_t)(sum >> 2);
        }
        src += srcstride;
        dst += MAX_PB_SIZE;
    }
}

static void put_hevc_qpel_uni_h_10_altivec(uint8_t *_dst, ptrdiff_t _dststride,
                                           const uint8_t *_src, ptrdiff_t _srcstride,
                                           int height, intptr_t mx, intptr_t my, int width)
{
    const uint16_t *src = (const uint16_t *)_src;
    uint16_t *dst       = (uint16_t *)_dst;
    ptrdiff_t srcstride = _srcstride >> 1;
    ptrdiff_t dststride = _dststride >> 1;
    const int8_t *f = ff_hevc_qpel_filters[mx];
    const vec_s16 w0 = qpel_w_vec[mx][0], w1 = qpel_w_vec[mx][1];
    const vec_s16 w2 = qpel_w_vec[mx][2], w3 = qpel_w_vec[mx][3];
    const vec_u32 v_sh2 = vec_splat_u32(2);
    const vec_s32 v_off = vec_sl(vec_splat_s32(1), vec_splat_u32(3));
    const vec_u32 v_sh4 = vec_splat_u32(4);
    (void)my;

    for (int y = 0; y < height; y++) {
        if (y + 2 < height)
            __builtin_prefetch(src + 2 * srcstride, 0, 3);
        int x = 0;
        for (; x + 8 <= width; x += 8) {
            vec_s32 s0, s1;
            qpel_h8_u16(src + x, w0, w1, w2, w3, &s0, &s1);
            s0 = vec_sra(vec_add(vec_sra(s0, v_sh2), v_off), v_sh4);
            s1 = vec_sra(vec_add(vec_sra(s1, v_sh2), v_off), v_sh4);
            store_s16_safe((int16_t *)(dst + x), clip_u10_vec(s0, s1), 8);
        }
        for (; x + 4 <= width; x += 4) {
            vec_s32 s0 = vec_sra(vec_add(vec_sra(qpel_h4_u16(src + x, w0, w1, w2, w3), v_sh2), v_off), v_sh4);
            store_s16_safe((int16_t *)(dst + x), clip_u10_vec(s0, s0), 4);
        }
        for (; x < width; x++) {
            const uint16_t *p = src + x;
            int sum = f[0]*p[-3] + f[1]*p[-2] + f[2]*p[-1] + f[3]*p[0] +
                      f[4]*p[1]  + f[5]*p[2]  + f[6]*p[3]  + f[7]*p[4];
            dst[x] = av_clip_uintp2(((sum >> 2) + 8) >> 4, 10);
        }
        src += srcstride;
        dst += dststride;
    }
}

static void put_hevc_qpel_bi_h_10_altivec(uint8_t *_dst, ptrdiff_t _dststride,
                                          const uint8_t *_src, ptrdiff_t _srcstride,
                                          const int16_t *src2, int height,
                                          intptr_t mx, intptr_t my, int width)
{
    const uint16_t *src = (const uint16_t *)_src;
    uint16_t *dst       = (uint16_t *)_dst;
    ptrdiff_t srcstride = _srcstride >> 1;
    ptrdiff_t dststride = _dststride >> 1;
    const int8_t *f = ff_hevc_qpel_filters[mx];
    const vec_s16 w0 = qpel_w_vec[mx][0], w1 = qpel_w_vec[mx][1];
    const vec_s16 w2 = qpel_w_vec[mx][2], w3 = qpel_w_vec[mx][3];
    const vec_u32 v_sh2 = vec_splat_u32(2);
    const vec_s32 v_off = vec_sl(vec_splat_s32(1), vec_splat_u32(4));
    const vec_u32 v_sh5 = vec_splat_u32(5);
    (void)my;

    for (int y = 0; y < height; y++) {
        if (y + 2 < height)
            __builtin_prefetch(src + 2 * srcstride, 0, 3);
        int x = 0;
        for (; x + 8 <= width; x += 8) {
            vec_s32 s0, s1;
            vec_s16 s2 = vec_ld(0, src2 + x);
            qpel_h8_u16(src + x, w0, w1, w2, w3, &s0, &s1);
            s0 = vec_sra(vec_add(vec_add(vec_sra(s0, v_sh2), vec_unpackh(s2)), v_off), v_sh5);
            s1 = vec_sra(vec_add(vec_add(vec_sra(s1, v_sh2), vec_unpackl(s2)), v_off), v_sh5);
            store_s16_safe((int16_t *)(dst + x), clip_u10_vec(s0, s1), 8);
        }
        for (; x < width; x++) {
            const uint16_t *p = src + x;
            int sum = f[0]*p[-3] + f[1]*p[-2] + f[2]*p[-1] + f[3]*p[0] +
                      f[4]*p[1]  + f[5]*p[2]  + f[6]*p[3]  + f[7]*p[4];
            dst[x] = av_clip_uintp2(((sum >> 2) + src2[x] + 16) >> 5, 10);
        }
        src  += srcstride;
        dst  += dststride;
        src2 += MAX_PB_SIZE;
    }
}

static void put_hevc_qpel_v_10_altivec(int16_t *dst, const uint8_t *_src, ptrdiff_t _srcstride,
                                       int height, intptr_t mx, intptr_t my, int width)
{
    const uint16_t *src = (const uint16_t *)_src;
    ptrdiff_t srcstride = _srcstride >> 1;
    const int8_t *f = ff_hevc_qpel_filters[my];
    const vec_s16 w0 = qpel_w_vec[my][0], w1 = qpel_w_vec[my][1];
    const vec_s16 w2 = qpel_w_vec[my][2], w3 = qpel_w_vec[my][3];
    const vec_s32 zero = vec_splat_s32(0);
    const vec_u32 v_sh2 = vec_splat_u32(2);
    const uint16_t *base = src - 3 * srcstride;
    (void)mx;

    for (int y = 0; y < height; y++) {
        if (y + 2 < height)
            __builtin_prefetch(src + 2 * srcstride, 0, 3);
        int x = 0;
        for (; x + 8 <= width; x += 8) {
            vec_s16 hi[4], lo[4];
            load_8x_u16_pairs(base + x, srcstride, 4, hi, lo);
            vec_s32 s0 = vec_msums(hi[0], w0, zero);
            s0 = vec_msums(hi[1], w1, s0); s0 = vec_msums(hi[2], w2, s0); s0 = vec_msums(hi[3], w3, s0);
            vec_s32 s1 = vec_msums(lo[0], w0, zero);
            s1 = vec_msums(lo[1], w1, s1); s1 = vec_msums(lo[2], w2, s1); s1 = vec_msums(lo[3], w3, s1);
            store_s16_safe(dst + x, vec_packs(vec_sra(s0, v_sh2), vec_sra(s1, v_sh2)), 8);
        }
        for (; x < width; x++) {
            const uint16_t *p = src + x;
            int sum = f[0]*p[-3*srcstride] + f[1]*p[-2*srcstride] +
                      f[2]*p[-1*srcstride] + f[3]*p[ 0*srcstride] +
                      f[4]*p[ 1*srcstride] + f[5]*p[ 2*srcstride] +
                      f[6]*p[ 3*srcstride] + f[7]*p[ 4*srcstride];
            dst[x] = (int16_t)(sum >> 2);
        }
        base += srcstride;
        src  += srcstride;
        dst  += MAX_PB_SIZE;
    }
}

static void put_hevc_qpel_uni_v_10_altivec(uint8_t *_dst, ptrdiff_t _dststride,
                                           const uint8_t *_src, ptrdiff_t _srcstride,
                                           int height, intptr_t mx, intptr_t my, int width)
{
    const uint16_t *src = (const uint16_t *)_src;
    uint16_t *dst       = (uint16_t *)_dst;
    ptrdiff_t srcstride = _srcstride >> 1;
    ptrdiff_t dststride = _dststride >> 1;
    const int8_t *f = ff_hevc_qpel_filters[my];
    const vec_s16 w0 = qpel_w_vec[my][0], w1 = qpel_w_vec[my][1];
    const vec_s16 w2 = qpel_w_vec[my][2], w3 = qpel_w_vec[my][3];
    const vec_s32 zero = vec_splat_s32(0);
    const vec_u32 v_sh2 = vec_splat_u32(2);
    const vec_s32 v_off = vec_sl(vec_splat_s32(1), vec_splat_u32(3));
    const vec_u32 v_sh4 = vec_splat_u32(4);
    const uint16_t *base = src - 3 * srcstride;
    (void)mx;

    for (int y = 0; y < height; y++) {
        if (y + 2 < height)
            __builtin_prefetch(src + 2 * srcstride, 0, 3);
        int x = 0;
        for (; x + 8 <= width; x += 8) {
            vec_s16 hi[4], lo[4];
            load_8x_u16_pairs(base + x, srcstride, 4, hi, lo);
            vec_s32 s0 = vec_msums(hi[0], w0, zero);
            s0 = vec_msums(hi[1], w1, s0); s0 = vec_msums(hi[2], w2, s0); s0 = vec_msums(hi[3], w3, s0);
            vec_s32 s1 = vec_msums(lo[0], w0, zero);
            s1 = vec_msums(lo[1], w1, s1); s1 = vec_msums(lo[2], w2, s1); s1 = vec_msums(lo[3], w3, s1);
            s0 = vec_sra(vec_add(vec_sra(s0, v_sh2), v_off), v_sh4);
            s1 = vec_sra(vec_add(vec_sra(s1, v_sh2), v_off), v_sh4);
            store_s16_safe((int16_t *)(dst + x), clip_u10_vec(s0, s1), 8);
        }
        for (; x < width; x++) {
            const uint16_t *p = src + x;
            int sum = f[0]*p[-3*srcstride] + f[1]*p[-2*srcstride] +
                      f[2]*p[-1*srcstride] + f[3]*p[ 0*srcstride] +
                      f[4]*p[ 1*srcstride] + f[5]*p[ 2*srcstride] +
                      f[6]*p[ 3*srcstride] + f[7]*p[ 4*srcstride];
            dst[x] = av_clip_uintp2(((sum >> 2) + 8) >> 4, 10);
        }
        base += srcstride;
        src  += srcstride;
        dst  += dststride;
    }
}

static void put_hevc_qpel_bi_v_10_altivec(uint8_t *_dst, ptrdiff_t _dststride,
                                          const uint8_t *_src, ptrdiff_t _srcstride,
                                          const int16_t *src2, int height,
                                          intptr_t mx, intptr_t my, int width)
{
    const uint16_t *src = (const uint16_t *)_src;
    uint16_t *dst       = (uint16_t *)_dst;
    ptrdiff_t srcstride = _srcstride >> 1;
    ptrdiff_t dststride = _dststride >> 1;
    const int8_t *f = ff_hevc_qpel_filters[my];
    const vec_s16 w0 = qpel_w_vec[my][0], w1 = qpel_w_vec[my][1];
    const vec_s16 w2 = qpel_w_vec[my][2], w3 = qpel_w_vec[my][3];
    const vec_s32 zero = vec_splat_s32(0);
    const vec_u32 v_sh2 = vec_splat_u32(2);
    const vec_s32 v_off = vec_sl(vec_splat_s32(1), vec_splat_u32(4));
    const vec_u32 v_sh5 = vec_splat_u32(5);
    const uint16_t *base = src - 3 * srcstride;
    (void)mx;

    for (int y = 0; y < height; y++) {
        if (y + 2 < height)
            __builtin_prefetch(src + 2 * srcstride, 0, 3);
        int x = 0;
        for (; x + 8 <= width; x += 8) {
            vec_s16 hi[4], lo[4], s2 = vec_ld(0, src2 + x);
            load_8x_u16_pairs(base + x, srcstride, 4, hi, lo);
            vec_s32 s0 = vec_msums(hi[0], w0, zero);
            s0 = vec_msums(hi[1], w1, s0); s0 = vec_msums(hi[2], w2, s0); s0 = vec_msums(hi[3], w3, s0);
            vec_s32 s1 = vec_msums(lo[0], w0, zero);
            s1 = vec_msums(lo[1], w1, s1); s1 = vec_msums(lo[2], w2, s1); s1 = vec_msums(lo[3], w3, s1);
            s0 = vec_sra(vec_add(vec_add(vec_sra(s0, v_sh2), vec_unpackh(s2)), v_off), v_sh5);
            s1 = vec_sra(vec_add(vec_add(vec_sra(s1, v_sh2), vec_unpackl(s2)), v_off), v_sh5);
            store_s16_safe((int16_t *)(dst + x), clip_u10_vec(s0, s1), 8);
        }
        for (; x < width; x++) {
            const uint16_t *p = src + x;
            int sum = f[0]*p[-3*srcstride] + f[1]*p[-2*srcstride] +
                      f[2]*p[-1*srcstride] + f[3]*p[ 0*srcstride] +
                      f[4]*p[ 1*srcstride] + f[5]*p[ 2*srcstride] +
                      f[6]*p[ 3*srcstride] + f[7]*p[ 4*srcstride];
            dst[x] = av_clip_uintp2(((sum >> 2) + src2[x] + 16) >> 5, 10);
        }
        base += srcstride;
        src  += srcstride;
        dst  += dststride;
        src2 += MAX_PB_SIZE;
    }
}

static void put_hevc_qpel_hv_10_altivec(int16_t *dst, const uint8_t *_src, ptrdiff_t _srcstride,
                                        int height, intptr_t mx, intptr_t my, int width)
{
    int16_t tmp_arr[(MAX_PB_SIZE + QPEL_EXTRA) * MAX_PB_SIZE] __attribute__((aligned(16)));
    put_hevc_qpel_h_10_altivec(tmp_arr, _src - QPEL_EXTRA_BEFORE * _srcstride, _srcstride,
                               height + QPEL_EXTRA, mx, my, width);

    const int8_t *f = ff_hevc_qpel_filters[my];
    const vec_s16 w0 = qpel_w_vec[my][0], w1 = qpel_w_vec[my][1];
    const vec_s16 w2 = qpel_w_vec[my][2], w3 = qpel_w_vec[my][3];
    const vec_s32 zero = vec_splat_s32(0);
    const vec_u32 v_sh6 = vec_splat_u32(6);
    const int16_t *base = tmp_arr;

    for (int y = 0; y < height; y++) {
        int x = 0;
        for (; x + 8 <= width; x += 8) {
            vec_s16 hi[4], lo[4];
            load_8x_s16_pairs(base + x, MAX_PB_SIZE, 4, hi, lo);
            vec_s32 s0 = vec_msums(hi[0], w0, zero);
            s0 = vec_msums(hi[1], w1, s0); s0 = vec_msums(hi[2], w2, s0); s0 = vec_msums(hi[3], w3, s0);
            vec_s32 s1 = vec_msums(lo[0], w0, zero);
            s1 = vec_msums(lo[1], w1, s1); s1 = vec_msums(lo[2], w2, s1); s1 = vec_msums(lo[3], w3, s1);
            store_s16_safe(dst + x, vec_packs(vec_sra(s0, v_sh6), vec_sra(s1, v_sh6)), 8);
        }
        for (; x < width; x++) {
            const int16_t *p = base + 3 * MAX_PB_SIZE + x;
            int sum = f[0]*p[-3*MAX_PB_SIZE] + f[1]*p[-2*MAX_PB_SIZE] +
                      f[2]*p[-1*MAX_PB_SIZE] + f[3]*p[ 0*MAX_PB_SIZE] +
                      f[4]*p[ 1*MAX_PB_SIZE] + f[5]*p[ 2*MAX_PB_SIZE] +
                      f[6]*p[ 3*MAX_PB_SIZE] + f[7]*p[ 4*MAX_PB_SIZE];
            dst[x] = (int16_t)(sum >> 6);
        }
        base += MAX_PB_SIZE;
        dst  += MAX_PB_SIZE;
    }
}

static void put_hevc_qpel_uni_hv_10_altivec(uint8_t *_dst, ptrdiff_t _dststride,
                                            const uint8_t *_src, ptrdiff_t _srcstride,
                                            int height, intptr_t mx, intptr_t my, int width)
{
    int16_t tmp_arr[(MAX_PB_SIZE + QPEL_EXTRA) * MAX_PB_SIZE] __attribute__((aligned(16)));
    put_hevc_qpel_h_10_altivec(tmp_arr, _src - QPEL_EXTRA_BEFORE * _srcstride, _srcstride,
                               height + QPEL_EXTRA, mx, my, width);

    uint16_t *dst = (uint16_t *)_dst;
    ptrdiff_t dststride = _dststride >> 1;
    const int8_t *f = ff_hevc_qpel_filters[my];
    const vec_s16 w0 = qpel_w_vec[my][0], w1 = qpel_w_vec[my][1];
    const vec_s16 w2 = qpel_w_vec[my][2], w3 = qpel_w_vec[my][3];
    const vec_s32 v_off  = vec_sl(vec_splat_s32(1), vec_splat_u32(9));
    const vec_u32 v_sh10 = vec_splat_u32(10);
    const int16_t *base  = tmp_arr;

    for (int y = 0; y < height; y++) {
        int x = 0;
        for (; x + 8 <= width; x += 8) {
            vec_s16 hi[4], lo[4];
            load_8x_s16_pairs(base + x, MAX_PB_SIZE, 4, hi, lo);
            vec_s32 s0 = vec_msums(hi[0], w0, v_off);
            s0 = vec_msums(hi[1], w1, s0); s0 = vec_msums(hi[2], w2, s0); s0 = vec_msums(hi[3], w3, s0);
            vec_s32 s1 = vec_msums(lo[0], w0, v_off);
            s1 = vec_msums(lo[1], w1, s1); s1 = vec_msums(lo[2], w2, s1); s1 = vec_msums(lo[3], w3, s1);
            store_s16_safe((int16_t *)(dst + x),
                           clip_u10_vec(vec_sra(s0, v_sh10), vec_sra(s1, v_sh10)), 8);
        }
        for (; x < width; x++) {
            const int16_t *p = base + 3 * MAX_PB_SIZE + x;
            int sum = f[0]*p[-3*MAX_PB_SIZE] + f[1]*p[-2*MAX_PB_SIZE] +
                      f[2]*p[-1*MAX_PB_SIZE] + f[3]*p[ 0*MAX_PB_SIZE] +
                      f[4]*p[ 1*MAX_PB_SIZE] + f[5]*p[ 2*MAX_PB_SIZE] +
                      f[6]*p[ 3*MAX_PB_SIZE] + f[7]*p[ 4*MAX_PB_SIZE];
            dst[x] = av_clip_uintp2(((sum >> 6) + 8) >> 4, 10);
        }
        base += MAX_PB_SIZE;
        dst  += dststride;
    }
}

static void put_hevc_qpel_bi_hv_10_altivec(uint8_t *_dst, ptrdiff_t _dststride,
                                           const uint8_t *_src, ptrdiff_t _srcstride,
                                           const int16_t *src2, int height,
                                           intptr_t mx, intptr_t my, int width)
{
    int16_t tmp_arr[(MAX_PB_SIZE + QPEL_EXTRA) * MAX_PB_SIZE] __attribute__((aligned(16)));
    put_hevc_qpel_h_10_altivec(tmp_arr, _src - QPEL_EXTRA_BEFORE * _srcstride, _srcstride,
                               height + QPEL_EXTRA, mx, my, width);

    uint16_t *dst = (uint16_t *)_dst;
    ptrdiff_t dststride = _dststride >> 1;
    const int8_t *f = ff_hevc_qpel_filters[my];
    const vec_s16 w0 = qpel_w_vec[my][0], w1 = qpel_w_vec[my][1];
    const vec_s16 w2 = qpel_w_vec[my][2], w3 = qpel_w_vec[my][3];
    const vec_u32 v_sh6 = vec_splat_u32(6);
    const vec_s32 v_off = vec_sl(vec_splat_s32(1), vec_splat_u32(4));
    const vec_u32 v_sh5 = vec_splat_u32(5);
    const vec_s32 zero  = vec_splat_s32(0);
    const int16_t *base = tmp_arr;

    for (int y = 0; y < height; y++) {
        int x = 0;
        for (; x + 8 <= width; x += 8) {
            vec_s16 hi[4], lo[4], s2 = vec_ld(0, src2 + x);
            load_8x_s16_pairs(base + x, MAX_PB_SIZE, 4, hi, lo);
            vec_s32 s0 = vec_msums(hi[0], w0, zero);
            s0 = vec_msums(hi[1], w1, s0); s0 = vec_msums(hi[2], w2, s0); s0 = vec_msums(hi[3], w3, s0);
            vec_s32 s1 = vec_msums(lo[0], w0, zero);
            s1 = vec_msums(lo[1], w1, s1); s1 = vec_msums(lo[2], w2, s1); s1 = vec_msums(lo[3], w3, s1);
            s0 = vec_sra(vec_add(vec_add(vec_sra(s0, v_sh6), vec_unpackh(s2)), v_off), v_sh5);
            s1 = vec_sra(vec_add(vec_add(vec_sra(s1, v_sh6), vec_unpackl(s2)), v_off), v_sh5);
            store_s16_safe((int16_t *)(dst + x), clip_u10_vec(s0, s1), 8);
        }
        for (; x < width; x++) {
            const int16_t *p = base + 3 * MAX_PB_SIZE + x;
            int sum = f[0]*p[-3*MAX_PB_SIZE] + f[1]*p[-2*MAX_PB_SIZE] +
                      f[2]*p[-1*MAX_PB_SIZE] + f[3]*p[ 0*MAX_PB_SIZE] +
                      f[4]*p[ 1*MAX_PB_SIZE] + f[5]*p[ 2*MAX_PB_SIZE] +
                      f[6]*p[ 3*MAX_PB_SIZE] + f[7]*p[ 4*MAX_PB_SIZE];
            dst[x] = av_clip_uintp2(((sum >> 6) + src2[x] + 16) >> 5, 10);
        }
        base += MAX_PB_SIZE;
        dst  += dststride;
        src2 += MAX_PB_SIZE;
    }
}

static void put_hevc_epel_h_10_altivec(int16_t *dst, const uint8_t *_src, ptrdiff_t _srcstride,
                                       int height, intptr_t mx, intptr_t my, int width)
{
    const uint16_t *src = (const uint16_t *)_src;
    ptrdiff_t srcstride = _srcstride >> 1;
    const int8_t *f = ff_hevc_epel_filters[mx];
    const vec_s16 w0 = epel_w_vec[mx][0], w1 = epel_w_vec[mx][1];
    const vec_u32 v_sh2 = vec_splat_u32(2);
    (void)my;

    for (int y = 0; y < height; y++) {
        if (y + 2 < height)
            __builtin_prefetch(src + 2 * srcstride, 0, 3);
        int x = 0;
        for (; x + 8 <= width; x += 8) {
            vec_s32 s0, s1;
            epel_h8_u16(src + x, w0, w1, &s0, &s1);
            store_s16_safe(dst + x, vec_packs(vec_sra(s0, v_sh2), vec_sra(s1, v_sh2)), 8);
        }
        for (; x + 4 <= width; x += 4) {
            vec_s32 s0 = vec_sra(epel_h4_u16(src + x, w0, w1), v_sh2);
            store_s16_safe(dst + x, vec_packs(s0, s0), 4);
        }
        for (; x < width; x++) {
            const uint16_t *p = src + x;
            dst[x] = (int16_t)((f[0]*p[-1] + f[1]*p[0] + f[2]*p[1] + f[3]*p[2]) >> 2);
        }
        src += srcstride;
        dst += MAX_PB_SIZE;
    }
}

static void put_hevc_epel_uni_h_10_altivec(uint8_t *_dst, ptrdiff_t _dststride,
                                           const uint8_t *_src, ptrdiff_t _srcstride,
                                           int height, intptr_t mx, intptr_t my, int width)
{
    const uint16_t *src = (const uint16_t *)_src;
    uint16_t *dst       = (uint16_t *)_dst;
    ptrdiff_t srcstride = _srcstride >> 1;
    ptrdiff_t dststride = _dststride >> 1;
    const int8_t *f = ff_hevc_epel_filters[mx];
    const vec_s16 w0 = epel_w_vec[mx][0], w1 = epel_w_vec[mx][1];
    const vec_u32 v_sh2 = vec_splat_u32(2);
    const vec_s32 v_off = vec_sl(vec_splat_s32(1), vec_splat_u32(3));
    const vec_u32 v_sh4 = vec_splat_u32(4);
    (void)my;

    for (int y = 0; y < height; y++) {
        if (y + 2 < height)
            __builtin_prefetch(src + 2 * srcstride, 0, 3);
        int x = 0;
        for (; x + 8 <= width; x += 8) {
            vec_s32 s0, s1;
            epel_h8_u16(src + x, w0, w1, &s0, &s1);
            s0 = vec_sra(vec_add(vec_sra(s0, v_sh2), v_off), v_sh4);
            s1 = vec_sra(vec_add(vec_sra(s1, v_sh2), v_off), v_sh4);
            store_s16_safe((int16_t *)(dst + x), clip_u10_vec(s0, s1), 8);
        }
        for (; x + 4 <= width; x += 4) {
            vec_s32 s0 = vec_sra(vec_add(vec_sra(epel_h4_u16(src + x, w0, w1), v_sh2), v_off), v_sh4);
            store_s16_safe((int16_t *)(dst + x), clip_u10_vec(s0, s0), 4);
        }
        for (; x < width; x++) {
            const uint16_t *p = src + x;
            int sum = f[0]*p[-1] + f[1]*p[0] + f[2]*p[1] + f[3]*p[2];
            dst[x] = av_clip_uintp2(((sum >> 2) + 8) >> 4, 10);
        }
        src += srcstride;
        dst += dststride;
    }
}

static void put_hevc_epel_bi_h_10_altivec(uint8_t *_dst, ptrdiff_t _dststride,
                                          const uint8_t *_src, ptrdiff_t _srcstride,
                                          const int16_t *src2, int height,
                                          intptr_t mx, intptr_t my, int width)
{
    const uint16_t *src = (const uint16_t *)_src;
    uint16_t *dst       = (uint16_t *)_dst;
    ptrdiff_t srcstride = _srcstride >> 1;
    ptrdiff_t dststride = _dststride >> 1;
    const int8_t *f = ff_hevc_epel_filters[mx];
    const vec_s16 w0 = epel_w_vec[mx][0], w1 = epel_w_vec[mx][1];
    const vec_u32 v_sh2 = vec_splat_u32(2);
    const vec_s32 v_off = vec_sl(vec_splat_s32(1), vec_splat_u32(4));
    const vec_u32 v_sh5 = vec_splat_u32(5);
    (void)my;

    for (int y = 0; y < height; y++) {
        if (y + 2 < height)
            __builtin_prefetch(src + 2 * srcstride, 0, 3);
        int x = 0;
        for (; x + 8 <= width; x += 8) {
            vec_s32 s0, s1;
            vec_s16 s2 = vec_ld(0, src2 + x);
            epel_h8_u16(src + x, w0, w1, &s0, &s1);
            s0 = vec_sra(vec_add(vec_add(vec_sra(s0, v_sh2), vec_unpackh(s2)), v_off), v_sh5);
            s1 = vec_sra(vec_add(vec_add(vec_sra(s1, v_sh2), vec_unpackl(s2)), v_off), v_sh5);
            store_s16_safe((int16_t *)(dst + x), clip_u10_vec(s0, s1), 8);
        }
        for (; x < width; x++) {
            const uint16_t *p = src + x;
            int sum = f[0]*p[-1] + f[1]*p[0] + f[2]*p[1] + f[3]*p[2];
            dst[x] = av_clip_uintp2(((sum >> 2) + src2[x] + 16) >> 5, 10);
        }
        src  += srcstride;
        dst  += dststride;
        src2 += MAX_PB_SIZE;
    }
}

static void put_hevc_epel_v_10_altivec(int16_t *dst, const uint8_t *_src, ptrdiff_t _srcstride,
                                       int height, intptr_t mx, intptr_t my, int width)
{
    const uint16_t *src = (const uint16_t *)_src;
    ptrdiff_t srcstride = _srcstride >> 1;
    const int8_t *f = ff_hevc_epel_filters[my];
    const vec_s16 w0 = epel_w_vec[my][0], w1 = epel_w_vec[my][1];
    const vec_s32 zero = vec_splat_s32(0);
    const vec_u32 v_sh2 = vec_splat_u32(2);
    const uint16_t *base = src - srcstride;
    (void)mx;

    for (int y = 0; y < height; y++) {
        if (y + 2 < height)
            __builtin_prefetch(src + 2 * srcstride, 0, 3);
        int x = 0;
        for (; x + 8 <= width; x += 8) {
            vec_s16 hi[2], lo[2];
            load_8x_u16_pairs(base + x, srcstride, 2, hi, lo);
            vec_s32 s0 = vec_msums(hi[1], w1, vec_msums(hi[0], w0, zero));
            vec_s32 s1 = vec_msums(lo[1], w1, vec_msums(lo[0], w0, zero));
            store_s16_safe(dst + x, vec_packs(vec_sra(s0, v_sh2), vec_sra(s1, v_sh2)), 8);
        }
        for (; x < width; x++) {
            const uint16_t *p = src + x;
            dst[x] = (int16_t)((f[0]*p[-srcstride] + f[1]*p[0] + f[2]*p[srcstride] + f[3]*p[2*srcstride]) >> 2);
        }
        base += srcstride;
        src  += srcstride;
        dst  += MAX_PB_SIZE;
    }
}

static void put_hevc_epel_uni_v_10_altivec(uint8_t *_dst, ptrdiff_t _dststride,
                                           const uint8_t *_src, ptrdiff_t _srcstride,
                                           int height, intptr_t mx, intptr_t my, int width)
{
    const uint16_t *src = (const uint16_t *)_src;
    uint16_t *dst       = (uint16_t *)_dst;
    ptrdiff_t srcstride = _srcstride >> 1;
    ptrdiff_t dststride = _dststride >> 1;
    const int8_t *f = ff_hevc_epel_filters[my];
    const vec_s16 w0 = epel_w_vec[my][0], w1 = epel_w_vec[my][1];
    const vec_s32 zero = vec_splat_s32(0);
    const vec_u32 v_sh2 = vec_splat_u32(2);
    const vec_s32 v_off = vec_sl(vec_splat_s32(1), vec_splat_u32(3));
    const vec_u32 v_sh4 = vec_splat_u32(4);
    const uint16_t *base = src - srcstride;
    (void)mx;

    for (int y = 0; y < height; y++) {
        if (y + 2 < height)
            __builtin_prefetch(src + 2 * srcstride, 0, 3);
        int x = 0;
        for (; x + 8 <= width; x += 8) {
            vec_s16 hi[2], lo[2];
            load_8x_u16_pairs(base + x, srcstride, 2, hi, lo);
            vec_s32 s0 = vec_msums(hi[1], w1, vec_msums(hi[0], w0, zero));
            vec_s32 s1 = vec_msums(lo[1], w1, vec_msums(lo[0], w0, zero));
            s0 = vec_sra(vec_add(vec_sra(s0, v_sh2), v_off), v_sh4);
            s1 = vec_sra(vec_add(vec_sra(s1, v_sh2), v_off), v_sh4);
            store_s16_safe((int16_t *)(dst + x), clip_u10_vec(s0, s1), 8);
        }
        for (; x < width; x++) {
            const uint16_t *p = src + x;
            int sum = f[0]*p[-srcstride] + f[1]*p[0] + f[2]*p[srcstride] + f[3]*p[2*srcstride];
            dst[x] = av_clip_uintp2(((sum >> 2) + 8) >> 4, 10);
        }
        base += srcstride;
        src  += srcstride;
        dst  += dststride;
    }
}

static void put_hevc_epel_bi_v_10_altivec(uint8_t *_dst, ptrdiff_t _dststride,
                                          const uint8_t *_src, ptrdiff_t _srcstride,
                                          const int16_t *src2, int height,
                                          intptr_t mx, intptr_t my, int width)
{
    const uint16_t *src = (const uint16_t *)_src;
    uint16_t *dst       = (uint16_t *)_dst;
    ptrdiff_t srcstride = _srcstride >> 1;
    ptrdiff_t dststride = _dststride >> 1;
    const int8_t *f = ff_hevc_epel_filters[my];
    const vec_s16 w0 = epel_w_vec[my][0], w1 = epel_w_vec[my][1];
    const vec_s32 zero = vec_splat_s32(0);
    const vec_u32 v_sh2 = vec_splat_u32(2);
    const vec_s32 v_off = vec_sl(vec_splat_s32(1), vec_splat_u32(4));
    const vec_u32 v_sh5 = vec_splat_u32(5);
    const uint16_t *base = src - srcstride;
    (void)mx;

    for (int y = 0; y < height; y++) {
        if (y + 2 < height)
            __builtin_prefetch(src + 2 * srcstride, 0, 3);
        int x = 0;
        for (; x + 8 <= width; x += 8) {
            vec_s16 hi[2], lo[2], s2 = vec_ld(0, src2 + x);
            load_8x_u16_pairs(base + x, srcstride, 2, hi, lo);
            vec_s32 s0 = vec_msums(hi[1], w1, vec_msums(hi[0], w0, zero));
            vec_s32 s1 = vec_msums(lo[1], w1, vec_msums(lo[0], w0, zero));
            s0 = vec_sra(vec_add(vec_add(vec_sra(s0, v_sh2), vec_unpackh(s2)), v_off), v_sh5);
            s1 = vec_sra(vec_add(vec_add(vec_sra(s1, v_sh2), vec_unpackl(s2)), v_off), v_sh5);
            store_s16_safe((int16_t *)(dst + x), clip_u10_vec(s0, s1), 8);
        }
        for (; x < width; x++) {
            const uint16_t *p = src + x;
            int sum = f[0]*p[-srcstride] + f[1]*p[0] + f[2]*p[srcstride] + f[3]*p[2*srcstride];
            dst[x] = av_clip_uintp2(((sum >> 2) + src2[x] + 16) >> 5, 10);
        }
        base += srcstride;
        src  += srcstride;
        dst  += dststride;
        src2 += MAX_PB_SIZE;
    }
}

static void put_hevc_epel_hv_10_altivec(int16_t *dst, const uint8_t *_src, ptrdiff_t _srcstride,
                                        int height, intptr_t mx, intptr_t my, int width)
{
    int16_t tmp_arr[(MAX_PB_SIZE + EPEL_EXTRA) * MAX_PB_SIZE] __attribute__((aligned(16)));
    put_hevc_epel_h_10_altivec(tmp_arr, _src - EPEL_EXTRA_BEFORE * _srcstride, _srcstride,
                               height + EPEL_EXTRA, mx, my, width);

    const int8_t *f = ff_hevc_epel_filters[my];
    const vec_s16 w0 = epel_w_vec[my][0], w1 = epel_w_vec[my][1];
    const vec_s32 zero = vec_splat_s32(0);
    const vec_u32 v_sh6 = vec_splat_u32(6);
    const int16_t *base = tmp_arr;

    for (int y = 0; y < height; y++) {
        int x = 0;
        for (; x + 8 <= width; x += 8) {
            vec_s16 hi[2], lo[2];
            load_8x_s16_pairs(base + x, MAX_PB_SIZE, 2, hi, lo);
            vec_s32 s0 = vec_msums(hi[1], w1, vec_msums(hi[0], w0, zero));
            vec_s32 s1 = vec_msums(lo[1], w1, vec_msums(lo[0], w0, zero));
            store_s16_safe(dst + x, vec_packs(vec_sra(s0, v_sh6), vec_sra(s1, v_sh6)), 8);
        }
        for (; x < width; x++) {
            const int16_t *p = base + MAX_PB_SIZE + x;
            int sum = f[0]*p[-MAX_PB_SIZE] + f[1]*p[0] + f[2]*p[MAX_PB_SIZE] + f[3]*p[2*MAX_PB_SIZE];
            dst[x] = (int16_t)(sum >> 6);
        }
        base += MAX_PB_SIZE;
        dst  += MAX_PB_SIZE;
    }
}

static void put_hevc_epel_uni_hv_10_altivec(uint8_t *_dst, ptrdiff_t _dststride,
                                            const uint8_t *_src, ptrdiff_t _srcstride,
                                            int height, intptr_t mx, intptr_t my, int width)
{
    int16_t tmp_arr[(MAX_PB_SIZE + EPEL_EXTRA) * MAX_PB_SIZE] __attribute__((aligned(16)));
    put_hevc_epel_h_10_altivec(tmp_arr, _src - EPEL_EXTRA_BEFORE * _srcstride, _srcstride,
                               height + EPEL_EXTRA, mx, my, width);

    uint16_t *dst = (uint16_t *)_dst;
    ptrdiff_t dststride = _dststride >> 1;
    const int8_t *f = ff_hevc_epel_filters[my];
    const vec_s16 w0 = epel_w_vec[my][0], w1 = epel_w_vec[my][1];
    const vec_s32 v_off  = vec_sl(vec_splat_s32(1), vec_splat_u32(9));
    const vec_u32 v_sh10 = vec_splat_u32(10);
    const int16_t *base  = tmp_arr;

    for (int y = 0; y < height; y++) {
        int x = 0;
        for (; x + 8 <= width; x += 8) {
            vec_s16 hi[2], lo[2];
            load_8x_s16_pairs(base + x, MAX_PB_SIZE, 2, hi, lo);
            vec_s32 s0 = vec_msums(hi[1], w1, vec_msums(hi[0], w0, v_off));
            vec_s32 s1 = vec_msums(lo[1], w1, vec_msums(lo[0], w0, v_off));
            store_s16_safe((int16_t *)(dst + x),
                           clip_u10_vec(vec_sra(s0, v_sh10), vec_sra(s1, v_sh10)), 8);
        }
        for (; x < width; x++) {
            const int16_t *p = base + MAX_PB_SIZE + x;
            int sum = f[0]*p[-MAX_PB_SIZE] + f[1]*p[0] + f[2]*p[MAX_PB_SIZE] + f[3]*p[2*MAX_PB_SIZE];
            dst[x] = av_clip_uintp2(((sum >> 6) + 8) >> 4, 10);
        }
        base += MAX_PB_SIZE;
        dst  += dststride;
    }
}

static void put_hevc_epel_bi_hv_10_altivec(uint8_t *_dst, ptrdiff_t _dststride,
                                           const uint8_t *_src, ptrdiff_t _srcstride,
                                           const int16_t *src2, int height,
                                           intptr_t mx, intptr_t my, int width)
{
    int16_t tmp_arr[(MAX_PB_SIZE + EPEL_EXTRA) * MAX_PB_SIZE] __attribute__((aligned(16)));
    put_hevc_epel_h_10_altivec(tmp_arr, _src - EPEL_EXTRA_BEFORE * _srcstride, _srcstride,
                               height + EPEL_EXTRA, mx, my, width);

    uint16_t *dst = (uint16_t *)_dst;
    ptrdiff_t dststride = _dststride >> 1;
    const int8_t *f = ff_hevc_epel_filters[my];
    const vec_s16 w0 = epel_w_vec[my][0], w1 = epel_w_vec[my][1];
    const vec_u32 v_sh6 = vec_splat_u32(6);
    const vec_s32 v_off = vec_sl(vec_splat_s32(1), vec_splat_u32(4));
    const vec_u32 v_sh5 = vec_splat_u32(5);
    const vec_s32 zero  = vec_splat_s32(0);
    const int16_t *base = tmp_arr;

    for (int y = 0; y < height; y++) {
        int x = 0;
        for (; x + 8 <= width; x += 8) {
            vec_s16 hi[2], lo[2], s2 = vec_ld(0, src2 + x);
            load_8x_s16_pairs(base + x, MAX_PB_SIZE, 2, hi, lo);
            vec_s32 s0 = vec_msums(hi[1], w1, vec_msums(hi[0], w0, zero));
            vec_s32 s1 = vec_msums(lo[1], w1, vec_msums(lo[0], w0, zero));
            s0 = vec_sra(vec_add(vec_add(vec_sra(s0, v_sh6), vec_unpackh(s2)), v_off), v_sh5);
            s1 = vec_sra(vec_add(vec_add(vec_sra(s1, v_sh6), vec_unpackl(s2)), v_off), v_sh5);
            store_s16_safe((int16_t *)(dst + x), clip_u10_vec(s0, s1), 8);
        }
        for (; x < width; x++) {
            const int16_t *p = base + MAX_PB_SIZE + x;
            int sum = f[0]*p[-MAX_PB_SIZE] + f[1]*p[0] + f[2]*p[MAX_PB_SIZE] + f[3]*p[2*MAX_PB_SIZE];
            dst[x] = av_clip_uintp2(((sum >> 6) + src2[x] + 16) >> 5, 10);
        }
        base += MAX_PB_SIZE;
        dst  += dststride;
        src2 += MAX_PB_SIZE;
    }
}

/* ---------- 10-bit Weighted MC Implementation ---------- */

static void put_hevc_pel_uni_w_pixels_10_altivec(uint8_t *_dst, ptrdiff_t _dststride,
                                                   const uint8_t *_src, ptrdiff_t _srcstride,
                                                   int height, int denom, int wx, int ox,
                                                   intptr_t mx, intptr_t my, int width)
{
    const uint16_t *src = (const uint16_t *)_src;
    uint16_t *dst       = (uint16_t *)_dst;
    ptrdiff_t srcstride = _srcstride >> 1;
    ptrdiff_t dststride = _dststride >> 1;
    const vec_u16 v_sh4 = vec_splat_u16(4);
    McUniWParams wp;
    init_mc_uni_w_params(&wp, 10, denom, wx, ox);
    const int ox_s   = ox << 2;
    const int shift  = denom + 4;
    const int offset = 1 << (shift - 1);
    (void)mx; (void)my;

    for (int y = 0; y < height; y++) {
        if (y + 2 < height)
            __builtin_prefetch(src + 2 * srcstride, 0, 3);
        int x = 0;
        for (; x + 8 <= width; x += 8) {
            vec_s16 vp = vec_sl((vec_s16)unaligned_load(0, (const uint8_t *)(src + x)), v_sh4);
            vec_s32 d0, d1;
            uni_w_apply_s16(vp, &wp, &d0, &d1);
            store_s16_safe((int16_t *)(dst + x), clip_u10_vec(d0, d1), 8);
        }
        if (x + 4 <= width) {
            vec_s16 vp = vec_sl((vec_s16)unaligned_load(0, (const uint8_t *)(src + x)), v_sh4);
            vec_s32 d0, d1;
            uni_w_apply_s16(vp, &wp, &d0, &d1);
            store_s16_safe((int16_t *)(dst + x), clip_u10_vec(d0, d0), 4);
            x += 4;
        }
        for (; x < width; x++)
            dst[x] = av_clip_uintp2((((src[x] << 4) * wx + offset) >> shift) + ox_s, 10);
        src += srcstride;
        dst += dststride;
    }
}

static void put_hevc_pel_bi_w_pixels_10_altivec(uint8_t *_dst, ptrdiff_t _dststride,
                                                  const uint8_t *_src, ptrdiff_t _srcstride,
                                                  const int16_t *src2, int height,
                                                  int denom, int wx0, int wx1,
                                                  int ox0, int ox1,
                                                  intptr_t mx, intptr_t my, int width)
{
    const uint16_t *src = (const uint16_t *)_src;
    uint16_t *dst       = (uint16_t *)_dst;
    ptrdiff_t srcstride = _srcstride >> 1;
    ptrdiff_t dststride = _dststride >> 1;
    const vec_u16 v_sh4 = vec_splat_u16(4);
    McBiWParams bp;
    init_mc_bi_w_params(&bp, 10, denom, wx0, wx1, ox0, ox1);
    const int log2Wd    = denom + 4;
    const int round_add = ((ox0 << 2) + (ox1 << 2) + 1) * (1 << log2Wd);
    (void)mx; (void)my;

    for (int y = 0; y < height; y++) {
        if (y + 2 < height)
            __builtin_prefetch(src + 2 * srcstride, 0, 3);
        int x = 0;
        for (; x + 8 <= width; x += 8) {
            vec_s16 vp = vec_sl((vec_s16)unaligned_load(0, (const uint8_t *)(src + x)), v_sh4);
            vec_s32 d0, d1;
            bi_w_apply_s16(vp, vec_ld(0, src2 + x), &bp, &d0, &d1);
            store_s16_safe((int16_t *)(dst + x), clip_u10_vec(d0, d1), 8);
        }
        if (x + 4 <= width) {
            vec_s16 vp = vec_sl((vec_s16)unaligned_load(0, (const uint8_t *)(src + x)), v_sh4);
            vec_s32 d0, d1;
            bi_w_apply_s16(vp, load_s16_4or8(src2, x), &bp, &d0, &d1);
            store_s16_safe((int16_t *)(dst + x), clip_u10_vec(d0, d0), 4);
            x += 4;
        }
        for (; x < width; x++)
            dst[x] = av_clip_uintp2(((src[x] << 4) * wx1 + src2[x] * wx0 + round_add) >> (log2Wd + 1), 10);
        src  += srcstride;
        dst  += dststride;
        src2 += MAX_PB_SIZE;
    }
}

static void put_hevc_qpel_uni_w_h_10_altivec(uint8_t *_dst, ptrdiff_t _dststride,
                                             const uint8_t *_src, ptrdiff_t _srcstride,
                                             int height, int denom, int wx, int ox,
                                             intptr_t mx, intptr_t my, int width)
{
    const uint16_t *src = (const uint16_t *)_src;
    uint16_t *dst       = (uint16_t *)_dst;
    ptrdiff_t srcstride = _srcstride >> 1;
    ptrdiff_t dststride = _dststride >> 1;
    const int8_t *f = ff_hevc_qpel_filters[mx];
    const vec_s16 w0 = qpel_w_vec[mx][0], w1 = qpel_w_vec[mx][1];
    const vec_s16 w2 = qpel_w_vec[mx][2], w3 = qpel_w_vec[mx][3];
    const vec_u32 v_sh2 = vec_splat_u32(2);
    const vec_s32 zero  = vec_splat_s32(0);
    McUniWParams wp;
    init_mc_uni_w_params(&wp, 10, denom, wx, ox);
    const int ox_s   = ox << 2;
    const int shift  = denom + 4;
    const int offset = 1 << (shift - 1);
    (void)my;

    for (int y = 0; y < height; y++) {
        if (y + 2 < height)
            __builtin_prefetch(src + 2 * srcstride, 0, 3);
        int x = 0;
        for (; x + 8 <= width; x += 8) {
            vec_s32 s0, s1, d0, d1;
            qpel_h8_u16(src + x, w0, w1, w2, w3, &s0, &s1);
            vec_s16 vp = vec_packs(vec_sra(s0, v_sh2), vec_sra(s1, v_sh2));
            uni_w_apply_s16(vp, &wp, &d0, &d1);
            store_s16_safe((int16_t *)(dst + x), clip_u10_vec(d0, d1), 8);
        }
        if (x + 4 <= width) {
            vec_s32 d0, d1;
            vec_s16 vp = vec_packs(vec_sra(qpel_h4_u16(src + x, w0, w1, w2, w3), v_sh2), zero);
            uni_w_apply_s16(vp, &wp, &d0, &d1);
            store_s16_safe((int16_t *)(dst + x), clip_u10_vec(d0, d0), 4);
            x += 4;
        }
        for (; x < width; x++) {
            const uint16_t *p = src + x;
            int sum = f[0]*p[-3] + f[1]*p[-2] + f[2]*p[-1] + f[3]*p[0] +
                      f[4]*p[1]  + f[5]*p[2]  + f[6]*p[3]  + f[7]*p[4];
            dst[x] = av_clip_uintp2((((sum >> 2) * wx + offset) >> shift) + ox_s, 10);
        }
        src += srcstride;
        dst += dststride;
    }
}

static void put_hevc_qpel_bi_w_h_10_altivec(uint8_t *_dst, ptrdiff_t _dststride,
                                            const uint8_t *_src, ptrdiff_t _srcstride,
                                            const int16_t *src2, int height,
                                            int denom, int wx0, int wx1,
                                            int ox0, int ox1,
                                            intptr_t mx, intptr_t my, int width)
{
    const uint16_t *src = (const uint16_t *)_src;
    uint16_t *dst       = (uint16_t *)_dst;
    ptrdiff_t srcstride = _srcstride >> 1;
    ptrdiff_t dststride = _dststride >> 1;
    const int8_t *f = ff_hevc_qpel_filters[mx];
    const vec_s16 w0 = qpel_w_vec[mx][0], w1 = qpel_w_vec[mx][1];
    const vec_s16 w2 = qpel_w_vec[mx][2], w3 = qpel_w_vec[mx][3];
    const vec_u32 v_sh2 = vec_splat_u32(2);
    const vec_s32 zero  = vec_splat_s32(0);
    McBiWParams bp;
    init_mc_bi_w_params(&bp, 10, denom, wx0, wx1, ox0, ox1);
    const int log2Wd    = denom + 4;
    const int round_add = ((ox0 << 2) + (ox1 << 2) + 1) * (1 << log2Wd);
    (void)my;

    for (int y = 0; y < height; y++) {
        if (y + 2 < height)
            __builtin_prefetch(src + 2 * srcstride, 0, 3);
        int x = 0;
        for (; x + 8 <= width; x += 8) {
            vec_s32 s0, s1, d0, d1;
            qpel_h8_u16(src + x, w0, w1, w2, w3, &s0, &s1);
            vec_s16 vp = vec_packs(vec_sra(s0, v_sh2), vec_sra(s1, v_sh2));
            bi_w_apply_s16(vp, vec_ld(0, src2 + x), &bp, &d0, &d1);
            store_s16_safe((int16_t *)(dst + x), clip_u10_vec(d0, d1), 8);
        }
        if (x + 4 <= width) {
            vec_s32 d0, d1;
            vec_s16 vp = vec_packs(vec_sra(qpel_h4_u16(src + x, w0, w1, w2, w3), v_sh2), zero);
            bi_w_apply_s16(vp, load_s16_4or8(src2, x), &bp, &d0, &d1);
            store_s16_safe((int16_t *)(dst + x), clip_u10_vec(d0, d0), 4);
            x += 4;
        }
        for (; x < width; x++) {
            const uint16_t *p = src + x;
            int sum = f[0]*p[-3] + f[1]*p[-2] + f[2]*p[-1] + f[3]*p[0] +
                      f[4]*p[1]  + f[5]*p[2]  + f[6]*p[3]  + f[7]*p[4];
            dst[x] = av_clip_uintp2(((sum >> 2) * wx1 + src2[x] * wx0 + round_add) >> (log2Wd + 1), 10);
        }
        src  += srcstride;
        dst  += dststride;
        src2 += MAX_PB_SIZE;
    }
}

static void put_hevc_qpel_uni_w_v_10_altivec(uint8_t *_dst, ptrdiff_t _dststride,
                                             const uint8_t *_src, ptrdiff_t _srcstride,
                                             int height, int denom, int wx, int ox,
                                             intptr_t mx, intptr_t my, int width)
{
    const uint16_t *src = (const uint16_t *)_src;
    uint16_t *dst       = (uint16_t *)_dst;
    ptrdiff_t srcstride = _srcstride >> 1;
    ptrdiff_t dststride = _dststride >> 1;
    const int8_t *f = ff_hevc_qpel_filters[my];
    const vec_s16 w0 = qpel_w_vec[my][0], w1 = qpel_w_vec[my][1];
    const vec_s16 w2 = qpel_w_vec[my][2], w3 = qpel_w_vec[my][3];
    const vec_u32 v_sh2 = vec_splat_u32(2);
    const vec_s32 zero  = vec_splat_s32(0);
    const uint16_t *base = src - 3 * srcstride;
    McUniWParams wp;
    init_mc_uni_w_params(&wp, 10, denom, wx, ox);
    const int ox_s   = ox << 2;
    const int shift  = denom + 4;
    const int offset = 1 << (shift - 1);
    (void)mx;

    for (int y = 0; y < height; y++) {
        if (y + 2 < height)
            __builtin_prefetch(src + 2 * srcstride, 0, 3);
        int x = 0;
        for (; x + 8 <= width; x += 8) {
            vec_s16 hi[4], lo[4];
            load_8x_u16_pairs(base + x, srcstride, 4, hi, lo);
            vec_s32 s0 = vec_msums(hi[0], w0, zero);
            s0 = vec_msums(hi[1], w1, s0); s0 = vec_msums(hi[2], w2, s0); s0 = vec_msums(hi[3], w3, s0);
            vec_s32 s1 = vec_msums(lo[0], w0, zero);
            s1 = vec_msums(lo[1], w1, s1); s1 = vec_msums(lo[2], w2, s1); s1 = vec_msums(lo[3], w3, s1);
            vec_s32 d0, d1;
            uni_w_apply_s16(vec_packs(vec_sra(s0, v_sh2), vec_sra(s1, v_sh2)), &wp, &d0, &d1);
            store_s16_safe((int16_t *)(dst + x), clip_u10_vec(d0, d1), 8);
        }
        if (x + 4 <= width) {
            vec_s16 hi[4], lo[4];
            load_8x_u16_pairs(base + x, srcstride, 4, hi, lo);
            vec_s32 s0 = vec_msums(hi[0], w0, zero);
            s0 = vec_msums(hi[1], w1, s0); s0 = vec_msums(hi[2], w2, s0); s0 = vec_msums(hi[3], w3, s0);
            vec_s32 d0, d1;
            uni_w_apply_s16(vec_packs(vec_sra(s0, v_sh2), zero), &wp, &d0, &d1);
            store_s16_safe((int16_t *)(dst + x), clip_u10_vec(d0, d0), 4);
            x += 4;
        }
        for (; x < width; x++) {
            const uint16_t *p = src + x;
            int sum = f[0]*p[-3*srcstride] + f[1]*p[-2*srcstride] +
                      f[2]*p[-1*srcstride] + f[3]*p[ 0*srcstride] +
                      f[4]*p[ 1*srcstride] + f[5]*p[ 2*srcstride] +
                      f[6]*p[ 3*srcstride] + f[7]*p[ 4*srcstride];
            dst[x] = av_clip_uintp2((((sum >> 2) * wx + offset) >> shift) + ox_s, 10);
        }
        base += srcstride;
        src  += srcstride;
        dst  += dststride;
    }
}

static void put_hevc_qpel_bi_w_v_10_altivec(uint8_t *_dst, ptrdiff_t _dststride,
                                            const uint8_t *_src, ptrdiff_t _srcstride,
                                            const int16_t *src2, int height,
                                            int denom, int wx0, int wx1,
                                            int ox0, int ox1,
                                            intptr_t mx, intptr_t my, int width)
{
    const uint16_t *src = (const uint16_t *)_src;
    uint16_t *dst       = (uint16_t *)_dst;
    ptrdiff_t srcstride = _srcstride >> 1;
    ptrdiff_t dststride = _dststride >> 1;
    const int8_t *f = ff_hevc_qpel_filters[my];
    const vec_s16 w0 = qpel_w_vec[my][0], w1 = qpel_w_vec[my][1];
    const vec_s16 w2 = qpel_w_vec[my][2], w3 = qpel_w_vec[my][3];
    const vec_u32 v_sh2 = vec_splat_u32(2);
    const vec_s32 zero  = vec_splat_s32(0);
    const uint16_t *base = src - 3 * srcstride;
    McBiWParams bp;
    init_mc_bi_w_params(&bp, 10, denom, wx0, wx1, ox0, ox1);
    const int log2Wd    = denom + 4;
    const int round_add = ((ox0 << 2) + (ox1 << 2) + 1) * (1 << log2Wd);
    (void)mx;

    for (int y = 0; y < height; y++) {
        if (y + 2 < height)
            __builtin_prefetch(src + 2 * srcstride, 0, 3);
        int x = 0;
        for (; x + 8 <= width; x += 8) {
            vec_s16 hi[4], lo[4];
            load_8x_u16_pairs(base + x, srcstride, 4, hi, lo);
            vec_s32 s0 = vec_msums(hi[0], w0, zero);
            s0 = vec_msums(hi[1], w1, s0); s0 = vec_msums(hi[2], w2, s0); s0 = vec_msums(hi[3], w3, s0);
            vec_s32 s1 = vec_msums(lo[0], w0, zero);
            s1 = vec_msums(lo[1], w1, s1); s1 = vec_msums(lo[2], w2, s1); s1 = vec_msums(lo[3], w3, s1);
            vec_s32 d0, d1;
            bi_w_apply_s16(vec_packs(vec_sra(s0, v_sh2), vec_sra(s1, v_sh2)),
                           vec_ld(0, src2 + x), &bp, &d0, &d1);
            store_s16_safe((int16_t *)(dst + x), clip_u10_vec(d0, d1), 8);
        }
        if (x + 4 <= width) {
            vec_s16 hi[4], lo[4];
            load_8x_u16_pairs(base + x, srcstride, 4, hi, lo);
            vec_s32 s0 = vec_msums(hi[0], w0, zero);
            s0 = vec_msums(hi[1], w1, s0); s0 = vec_msums(hi[2], w2, s0); s0 = vec_msums(hi[3], w3, s0);
            vec_s32 d0, d1;
            bi_w_apply_s16(vec_packs(vec_sra(s0, v_sh2), zero),
                           load_s16_4or8(src2, x), &bp, &d0, &d1);
            store_s16_safe((int16_t *)(dst + x), clip_u10_vec(d0, d0), 4);
            x += 4;
        }
        for (; x < width; x++) {
            const uint16_t *p = src + x;
            int sum = f[0]*p[-3*srcstride] + f[1]*p[-2*srcstride] +
                      f[2]*p[-1*srcstride] + f[3]*p[ 0*srcstride] +
                      f[4]*p[ 1*srcstride] + f[5]*p[ 2*srcstride] +
                      f[6]*p[ 3*srcstride] + f[7]*p[ 4*srcstride];
            dst[x] = av_clip_uintp2(((sum >> 2) * wx1 + src2[x] * wx0 + round_add) >> (log2Wd + 1), 10);
        }
        base += srcstride;
        src  += srcstride;
        dst  += dststride;
        src2 += MAX_PB_SIZE;
    }
}

static void put_hevc_qpel_uni_w_hv_10_altivec(uint8_t *_dst, ptrdiff_t _dststride,
                                              const uint8_t *_src, ptrdiff_t _srcstride,
                                              int height, int denom, int wx, int ox,
                                              intptr_t mx, intptr_t my, int width)
{
    int16_t tmp_arr[(MAX_PB_SIZE + QPEL_EXTRA) * MAX_PB_SIZE] __attribute__((aligned(16)));
    put_hevc_qpel_h_10_altivec(tmp_arr, _src - QPEL_EXTRA_BEFORE * _srcstride, _srcstride,
                               height + QPEL_EXTRA, mx, my, width);

    uint16_t *dst       = (uint16_t *)_dst;
    ptrdiff_t dststride = _dststride >> 1;
    const int8_t *f = ff_hevc_qpel_filters[my];
    const vec_s16 w0 = qpel_w_vec[my][0], w1 = qpel_w_vec[my][1];
    const vec_s16 w2 = qpel_w_vec[my][2], w3 = qpel_w_vec[my][3];
    const vec_u32 v_sh6 = vec_splat_u32(6);
    const vec_s32 zero  = vec_splat_s32(0);
    const int16_t *base = tmp_arr;
    McUniWParams wp;
    init_mc_uni_w_params(&wp, 10, denom, wx, ox);
    const int ox_s   = ox << 2;
    const int shift  = denom + 4;
    const int offset = 1 << (shift - 1);

    for (int y = 0; y < height; y++) {
        int x = 0;
        for (; x + 8 <= width; x += 8) {
            vec_s16 hi[4], lo[4];
            load_8x_s16_pairs(base + x, MAX_PB_SIZE, 4, hi, lo);
            vec_s32 s0 = vec_msums(hi[0], w0, zero);
            s0 = vec_msums(hi[1], w1, s0); s0 = vec_msums(hi[2], w2, s0); s0 = vec_msums(hi[3], w3, s0);
            vec_s32 s1 = vec_msums(lo[0], w0, zero);
            s1 = vec_msums(lo[1], w1, s1); s1 = vec_msums(lo[2], w2, s1); s1 = vec_msums(lo[3], w3, s1);
            vec_s32 d0, d1;
            uni_w_apply_s16(vec_packs(vec_sra(s0, v_sh6), vec_sra(s1, v_sh6)), &wp, &d0, &d1);
            store_s16_safe((int16_t *)(dst + x), clip_u10_vec(d0, d1), 8);
        }
        if (x + 4 <= width) {
            vec_s16 hi[4], lo[4];
            load_8x_s16_pairs(base + x, MAX_PB_SIZE, 4, hi, lo);
            vec_s32 s0 = vec_msums(hi[0], w0, zero);
            s0 = vec_msums(hi[1], w1, s0); s0 = vec_msums(hi[2], w2, s0); s0 = vec_msums(hi[3], w3, s0);
            vec_s32 d0, d1;
            uni_w_apply_s16(vec_packs(vec_sra(s0, v_sh6), zero), &wp, &d0, &d1);
            store_s16_safe((int16_t *)(dst + x), clip_u10_vec(d0, d0), 4);
            x += 4;
        }
        for (; x < width; x++) {
            const int16_t *p = base + 3 * MAX_PB_SIZE + x;
            int sum = f[0]*p[-3*MAX_PB_SIZE] + f[1]*p[-2*MAX_PB_SIZE] +
                      f[2]*p[-1*MAX_PB_SIZE] + f[3]*p[ 0*MAX_PB_SIZE] +
                      f[4]*p[ 1*MAX_PB_SIZE] + f[5]*p[ 2*MAX_PB_SIZE] +
                      f[6]*p[ 3*MAX_PB_SIZE] + f[7]*p[ 4*MAX_PB_SIZE];
            dst[x] = av_clip_uintp2((((sum >> 6) * wx + offset) >> shift) + ox_s, 10);
        }
        base += MAX_PB_SIZE;
        dst  += dststride;
    }
}

static void put_hevc_qpel_bi_w_hv_10_altivec(uint8_t *_dst, ptrdiff_t _dststride,
                                             const uint8_t *_src, ptrdiff_t _srcstride,
                                             const int16_t *src2, int height,
                                             int denom, int wx0, int wx1,
                                             int ox0, int ox1,
                                             intptr_t mx, intptr_t my, int width)
{
    int16_t tmp_arr[(MAX_PB_SIZE + QPEL_EXTRA) * MAX_PB_SIZE] __attribute__((aligned(16)));
    put_hevc_qpel_h_10_altivec(tmp_arr, _src - QPEL_EXTRA_BEFORE * _srcstride, _srcstride,
                               height + QPEL_EXTRA, mx, my, width);

    uint16_t *dst       = (uint16_t *)_dst;
    ptrdiff_t dststride = _dststride >> 1;
    const int8_t *f = ff_hevc_qpel_filters[my];
    const vec_s16 w0 = qpel_w_vec[my][0], w1 = qpel_w_vec[my][1];
    const vec_s16 w2 = qpel_w_vec[my][2], w3 = qpel_w_vec[my][3];
    const vec_u32 v_sh6 = vec_splat_u32(6);
    const vec_s32 zero  = vec_splat_s32(0);
    const int16_t *base = tmp_arr;
    McBiWParams bp;
    init_mc_bi_w_params(&bp, 10, denom, wx0, wx1, ox0, ox1);
    const int log2Wd    = denom + 4;
    const int round_add = ((ox0 << 2) + (ox1 << 2) + 1) * (1 << log2Wd);

    for (int y = 0; y < height; y++) {
        int x = 0;
        for (; x + 8 <= width; x += 8) {
            vec_s16 hi[4], lo[4];
            load_8x_s16_pairs(base + x, MAX_PB_SIZE, 4, hi, lo);
            vec_s32 s0 = vec_msums(hi[0], w0, zero);
            s0 = vec_msums(hi[1], w1, s0); s0 = vec_msums(hi[2], w2, s0); s0 = vec_msums(hi[3], w3, s0);
            vec_s32 s1 = vec_msums(lo[0], w0, zero);
            s1 = vec_msums(lo[1], w1, s1); s1 = vec_msums(lo[2], w2, s1); s1 = vec_msums(lo[3], w3, s1);
            vec_s32 d0, d1;
            bi_w_apply_s16(vec_packs(vec_sra(s0, v_sh6), vec_sra(s1, v_sh6)),
                           vec_ld(0, src2 + x), &bp, &d0, &d1);
            store_s16_safe((int16_t *)(dst + x), clip_u10_vec(d0, d1), 8);
        }
        if (x + 4 <= width) {
            vec_s16 hi[4], lo[4];
            load_8x_s16_pairs(base + x, MAX_PB_SIZE, 4, hi, lo);
            vec_s32 s0 = vec_msums(hi[0], w0, zero);
            s0 = vec_msums(hi[1], w1, s0); s0 = vec_msums(hi[2], w2, s0); s0 = vec_msums(hi[3], w3, s0);
            vec_s32 d0, d1;
            bi_w_apply_s16(vec_packs(vec_sra(s0, v_sh6), zero),
                           load_s16_4or8(src2, x), &bp, &d0, &d1);
            store_s16_safe((int16_t *)(dst + x), clip_u10_vec(d0, d0), 4);
            x += 4;
        }
        for (; x < width; x++) {
            const int16_t *p = base + 3 * MAX_PB_SIZE + x;
            int sum = f[0]*p[-3*MAX_PB_SIZE] + f[1]*p[-2*MAX_PB_SIZE] +
                      f[2]*p[-1*MAX_PB_SIZE] + f[3]*p[ 0*MAX_PB_SIZE] +
                      f[4]*p[ 1*MAX_PB_SIZE] + f[5]*p[ 2*MAX_PB_SIZE] +
                      f[6]*p[ 3*MAX_PB_SIZE] + f[7]*p[ 4*MAX_PB_SIZE];
            dst[x] = av_clip_uintp2(((sum >> 6) * wx1 + src2[x] * wx0 + round_add) >> (log2Wd + 1), 10);
        }
        base += MAX_PB_SIZE;
        dst  += dststride;
        src2 += MAX_PB_SIZE;
    }
}

static void put_hevc_epel_uni_w_h_10_altivec(uint8_t *_dst, ptrdiff_t _dststride,
                                             const uint8_t *_src, ptrdiff_t _srcstride,
                                             int height, int denom, int wx, int ox,
                                             intptr_t mx, intptr_t my, int width)
{
    const uint16_t *src = (const uint16_t *)_src;
    uint16_t *dst       = (uint16_t *)_dst;
    ptrdiff_t srcstride = _srcstride >> 1;
    ptrdiff_t dststride = _dststride >> 1;
    const int8_t *f = ff_hevc_epel_filters[mx];
    const vec_s16 w0 = epel_w_vec[mx][0], w1 = epel_w_vec[mx][1];
    const vec_u32 v_sh2 = vec_splat_u32(2);
    const vec_s32 zero  = vec_splat_s32(0);
    McUniWParams wp;
    init_mc_uni_w_params(&wp, 10, denom, wx, ox);
    const int ox_s   = ox << 2;
    const int shift  = denom + 4;
    const int offset = 1 << (shift - 1);
    (void)my;

    for (int y = 0; y < height; y++) {
        if (y + 2 < height)
            __builtin_prefetch(src + 2 * srcstride, 0, 3);
        int x = 0;
        for (; x + 8 <= width; x += 8) {
            vec_s32 s0, s1, d0, d1;
            epel_h8_u16(src + x, w0, w1, &s0, &s1);
            vec_s16 vp = vec_packs(vec_sra(s0, v_sh2), vec_sra(s1, v_sh2));
            uni_w_apply_s16(vp, &wp, &d0, &d1);
            store_s16_safe((int16_t *)(dst + x), clip_u10_vec(d0, d1), 8);
        }
        if (x + 4 <= width) {
            vec_s32 d0, d1;
            vec_s16 vp = vec_packs(vec_sra(epel_h4_u16(src + x, w0, w1), v_sh2), zero);
            uni_w_apply_s16(vp, &wp, &d0, &d1);
            store_s16_safe((int16_t *)(dst + x), clip_u10_vec(d0, d0), 4);
            x += 4;
        }
        for (; x < width; x++) {
            const uint16_t *p = src + x;
            int sum = f[0]*p[-1] + f[1]*p[0] + f[2]*p[1] + f[3]*p[2];
            dst[x] = av_clip_uintp2((((sum >> 2) * wx + offset) >> shift) + ox_s, 10);
        }
        src += srcstride;
        dst += dststride;
    }
}

static void put_hevc_epel_bi_w_h_10_altivec(uint8_t *_dst, ptrdiff_t _dststride,
                                            const uint8_t *_src, ptrdiff_t _srcstride,
                                            const int16_t *src2, int height,
                                            int denom, int wx0, int wx1,
                                            int ox0, int ox1,
                                            intptr_t mx, intptr_t my, int width)
{
    const uint16_t *src = (const uint16_t *)_src;
    uint16_t *dst       = (uint16_t *)_dst;
    ptrdiff_t srcstride = _srcstride >> 1;
    ptrdiff_t dststride = _dststride >> 1;
    const int8_t *f = ff_hevc_epel_filters[mx];
    const vec_s16 w0 = epel_w_vec[mx][0], w1 = epel_w_vec[mx][1];
    const vec_u32 v_sh2 = vec_splat_u32(2);
    const vec_s32 zero  = vec_splat_s32(0);
    McBiWParams bp;
    init_mc_bi_w_params(&bp, 10, denom, wx0, wx1, ox0, ox1);
    const int log2Wd    = denom + 4;
    const int round_add = ((ox0 << 2) + (ox1 << 2) + 1) * (1 << log2Wd);
    (void)my;

    for (int y = 0; y < height; y++) {
        if (y + 2 < height)
            __builtin_prefetch(src + 2 * srcstride, 0, 3);
        int x = 0;
        for (; x + 8 <= width; x += 8) {
            vec_s32 s0, s1, d0, d1;
            epel_h8_u16(src + x, w0, w1, &s0, &s1);
            vec_s16 vp = vec_packs(vec_sra(s0, v_sh2), vec_sra(s1, v_sh2));
            bi_w_apply_s16(vp, vec_ld(0, src2 + x), &bp, &d0, &d1);
            store_s16_safe((int16_t *)(dst + x), clip_u10_vec(d0, d1), 8);
        }
        if (x + 4 <= width) {
            vec_s32 d0, d1;
            vec_s16 vp = vec_packs(vec_sra(epel_h4_u16(src + x, w0, w1), v_sh2), zero);
            bi_w_apply_s16(vp, load_s16_4or8(src2, x), &bp, &d0, &d1);
            store_s16_safe((int16_t *)(dst + x), clip_u10_vec(d0, d0), 4);
            x += 4;
        }
        for (; x < width; x++) {
            const uint16_t *p = src + x;
            int sum = f[0]*p[-1] + f[1]*p[0] + f[2]*p[1] + f[3]*p[2];
            dst[x] = av_clip_uintp2(((sum >> 2) * wx1 + src2[x] * wx0 + round_add) >> (log2Wd + 1), 10);
        }
        src  += srcstride;
        dst  += dststride;
        src2 += MAX_PB_SIZE;
    }
}

static void put_hevc_epel_uni_w_v_10_altivec(uint8_t *_dst, ptrdiff_t _dststride,
                                             const uint8_t *_src, ptrdiff_t _srcstride,
                                             int height, int denom, int wx, int ox,
                                             intptr_t mx, intptr_t my, int width)
{
    const uint16_t *src = (const uint16_t *)_src;
    uint16_t *dst       = (uint16_t *)_dst;
    ptrdiff_t srcstride = _srcstride >> 1;
    ptrdiff_t dststride = _dststride >> 1;
    const int8_t *f = ff_hevc_epel_filters[my];
    const vec_s16 w0 = epel_w_vec[my][0], w1 = epel_w_vec[my][1];
    const vec_u32 v_sh2 = vec_splat_u32(2);
    const vec_s32 zero  = vec_splat_s32(0);
    const uint16_t *base = src - srcstride;
    McUniWParams wp;
    init_mc_uni_w_params(&wp, 10, denom, wx, ox);
    const int ox_s   = ox << 2;
    const int shift  = denom + 4;
    const int offset = 1 << (shift - 1);
    (void)mx;

    for (int y = 0; y < height; y++) {
        if (y + 2 < height)
            __builtin_prefetch(src + 2 * srcstride, 0, 3);
        int x = 0;
        for (; x + 8 <= width; x += 8) {
            vec_s16 hi[2], lo[2];
            load_8x_u16_pairs(base + x, srcstride, 2, hi, lo);
            vec_s32 s0 = vec_msums(hi[1], w1, vec_msums(hi[0], w0, zero));
            vec_s32 s1 = vec_msums(lo[1], w1, vec_msums(lo[0], w0, zero));
            vec_s32 d0, d1;
            uni_w_apply_s16(vec_packs(vec_sra(s0, v_sh2), vec_sra(s1, v_sh2)), &wp, &d0, &d1);
            store_s16_safe((int16_t *)(dst + x), clip_u10_vec(d0, d1), 8);
        }
        if (x + 4 <= width) {
            vec_s16 hi[2], lo[2];
            load_8x_u16_pairs(base + x, srcstride, 2, hi, lo);
            vec_s32 s0 = vec_msums(hi[1], w1, vec_msums(hi[0], w0, zero));
            vec_s32 d0, d1;
            uni_w_apply_s16(vec_packs(vec_sra(s0, v_sh2), zero), &wp, &d0, &d1);
            store_s16_safe((int16_t *)(dst + x), clip_u10_vec(d0, d0), 4);
            x += 4;
        }
        for (; x < width; x++) {
            const uint16_t *p = src + x;
            int sum = f[0]*p[-srcstride] + f[1]*p[0] + f[2]*p[srcstride] + f[3]*p[2*srcstride];
            dst[x] = av_clip_uintp2((((sum >> 2) * wx + offset) >> shift) + ox_s, 10);
        }
        base += srcstride;
        src  += srcstride;
        dst  += dststride;
    }
}

static void put_hevc_epel_bi_w_v_10_altivec(uint8_t *_dst, ptrdiff_t _dststride,
                                            const uint8_t *_src, ptrdiff_t _srcstride,
                                            const int16_t *src2, int height,
                                            int denom, int wx0, int wx1,
                                            int ox0, int ox1,
                                            intptr_t mx, intptr_t my, int width)
{
    const uint16_t *src = (const uint16_t *)_src;
    uint16_t *dst       = (uint16_t *)_dst;
    ptrdiff_t srcstride = _srcstride >> 1;
    ptrdiff_t dststride = _dststride >> 1;
    const int8_t *f = ff_hevc_epel_filters[my];
    const vec_s16 w0 = epel_w_vec[my][0], w1 = epel_w_vec[my][1];
    const vec_u32 v_sh2 = vec_splat_u32(2);
    const vec_s32 zero  = vec_splat_s32(0);
    const uint16_t *base = src - srcstride;
    McBiWParams bp;
    init_mc_bi_w_params(&bp, 10, denom, wx0, wx1, ox0, ox1);
    const int log2Wd    = denom + 4;
    const int round_add = ((ox0 << 2) + (ox1 << 2) + 1) * (1 << log2Wd);
    (void)mx;

    for (int y = 0; y < height; y++) {
        if (y + 2 < height)
            __builtin_prefetch(src + 2 * srcstride, 0, 3);
        int x = 0;
        for (; x + 8 <= width; x += 8) {
            vec_s16 hi[2], lo[2];
            load_8x_u16_pairs(base + x, srcstride, 2, hi, lo);
            vec_s32 s0 = vec_msums(hi[1], w1, vec_msums(hi[0], w0, zero));
            vec_s32 s1 = vec_msums(lo[1], w1, vec_msums(lo[0], w0, zero));
            vec_s32 d0, d1;
            bi_w_apply_s16(vec_packs(vec_sra(s0, v_sh2), vec_sra(s1, v_sh2)),
                           vec_ld(0, src2 + x), &bp, &d0, &d1);
            store_s16_safe((int16_t *)(dst + x), clip_u10_vec(d0, d1), 8);
        }
        if (x + 4 <= width) {
            vec_s16 hi[2], lo[2];
            load_8x_u16_pairs(base + x, srcstride, 2, hi, lo);
            vec_s32 s0 = vec_msums(hi[1], w1, vec_msums(hi[0], w0, zero));
            vec_s32 d0, d1;
            bi_w_apply_s16(vec_packs(vec_sra(s0, v_sh2), zero),
                           load_s16_4or8(src2, x), &bp, &d0, &d1);
            store_s16_safe((int16_t *)(dst + x), clip_u10_vec(d0, d0), 4);
            x += 4;
        }
        for (; x < width; x++) {
            const uint16_t *p = src + x;
            int sum = f[0]*p[-srcstride] + f[1]*p[0] + f[2]*p[srcstride] + f[3]*p[2*srcstride];
            dst[x] = av_clip_uintp2(((sum >> 2) * wx1 + src2[x] * wx0 + round_add) >> (log2Wd + 1), 10);
        }
        base += srcstride;
        src  += srcstride;
        dst  += dststride;
        src2 += MAX_PB_SIZE;
    }
}

static void put_hevc_epel_uni_w_hv_10_altivec(uint8_t *_dst, ptrdiff_t _dststride,
                                              const uint8_t *_src, ptrdiff_t _srcstride,
                                              int height, int denom, int wx, int ox,
                                              intptr_t mx, intptr_t my, int width)
{
    int16_t tmp_arr[(MAX_PB_SIZE + EPEL_EXTRA) * MAX_PB_SIZE] __attribute__((aligned(16)));
    put_hevc_epel_h_10_altivec(tmp_arr, _src - EPEL_EXTRA_BEFORE * _srcstride, _srcstride,
                               height + EPEL_EXTRA, mx, my, width);

    uint16_t *dst       = (uint16_t *)_dst;
    ptrdiff_t dststride = _dststride >> 1;
    const int8_t *f = ff_hevc_epel_filters[my];
    const vec_s16 w0 = epel_w_vec[my][0], w1 = epel_w_vec[my][1];
    const vec_u32 v_sh6 = vec_splat_u32(6);
    const vec_s32 zero  = vec_splat_s32(0);
    const int16_t *base = tmp_arr;
    McUniWParams wp;
    init_mc_uni_w_params(&wp, 10, denom, wx, ox);
    const int ox_s   = ox << 2;
    const int shift  = denom + 4;
    const int offset = 1 << (shift - 1);

    for (int y = 0; y < height; y++) {
        int x = 0;
        for (; x + 8 <= width; x += 8) {
            vec_s16 hi[2], lo[2];
            load_8x_s16_pairs(base + x, MAX_PB_SIZE, 2, hi, lo);
            vec_s32 s0 = vec_msums(hi[1], w1, vec_msums(hi[0], w0, zero));
            vec_s32 s1 = vec_msums(lo[1], w1, vec_msums(lo[0], w0, zero));
            vec_s32 d0, d1;
            uni_w_apply_s16(vec_packs(vec_sra(s0, v_sh6), vec_sra(s1, v_sh6)), &wp, &d0, &d1);
            store_s16_safe((int16_t *)(dst + x), clip_u10_vec(d0, d1), 8);
        }
        if (x + 4 <= width) {
            vec_s16 hi[2], lo[2];
            load_8x_s16_pairs(base + x, MAX_PB_SIZE, 2, hi, lo);
            vec_s32 s0 = vec_msums(hi[1], w1, vec_msums(hi[0], w0, zero));
            vec_s32 d0, d1;
            uni_w_apply_s16(vec_packs(vec_sra(s0, v_sh6), zero), &wp, &d0, &d1);
            store_s16_safe((int16_t *)(dst + x), clip_u10_vec(d0, d0), 4);
            x += 4;
        }
        for (; x < width; x++) {
            const int16_t *p = base + MAX_PB_SIZE + x;
            int sum = f[0]*p[-MAX_PB_SIZE] + f[1]*p[0] + f[2]*p[MAX_PB_SIZE] + f[3]*p[2*MAX_PB_SIZE];
            dst[x] = av_clip_uintp2((((sum >> 6) * wx + offset) >> shift) + ox_s, 10);
        }
        base += MAX_PB_SIZE;
        dst  += dststride;
    }
}

static void put_hevc_epel_bi_w_hv_10_altivec(uint8_t *_dst, ptrdiff_t _dststride,
                                             const uint8_t *_src, ptrdiff_t _srcstride,
                                             const int16_t *src2, int height,
                                             int denom, int wx0, int wx1,
                                             int ox0, int ox1,
                                             intptr_t mx, intptr_t my, int width)
{
    int16_t tmp_arr[(MAX_PB_SIZE + EPEL_EXTRA) * MAX_PB_SIZE] __attribute__((aligned(16)));
    put_hevc_epel_h_10_altivec(tmp_arr, _src - EPEL_EXTRA_BEFORE * _srcstride, _srcstride,
                               height + EPEL_EXTRA, mx, my, width);

    uint16_t *dst       = (uint16_t *)_dst;
    ptrdiff_t dststride = _dststride >> 1;
    const int8_t *f = ff_hevc_epel_filters[my];
    const vec_s16 w0 = epel_w_vec[my][0], w1 = epel_w_vec[my][1];
    const vec_u32 v_sh6 = vec_splat_u32(6);
    const vec_s32 zero  = vec_splat_s32(0);
    const int16_t *base = tmp_arr;
    McBiWParams bp;
    init_mc_bi_w_params(&bp, 10, denom, wx0, wx1, ox0, ox1);
    const int log2Wd    = denom + 4;
    const int round_add = ((ox0 << 2) + (ox1 << 2) + 1) * (1 << log2Wd);

    for (int y = 0; y < height; y++) {
        int x = 0;
        for (; x + 8 <= width; x += 8) {
            vec_s16 hi[2], lo[2];
            load_8x_s16_pairs(base + x, MAX_PB_SIZE, 2, hi, lo);
            vec_s32 s0 = vec_msums(hi[1], w1, vec_msums(hi[0], w0, zero));
            vec_s32 s1 = vec_msums(lo[1], w1, vec_msums(lo[0], w0, zero));
            vec_s32 d0, d1;
            bi_w_apply_s16(vec_packs(vec_sra(s0, v_sh6), vec_sra(s1, v_sh6)),
                           vec_ld(0, src2 + x), &bp, &d0, &d1);
            store_s16_safe((int16_t *)(dst + x), clip_u10_vec(d0, d1), 8);
        }
        if (x + 4 <= width) {
            vec_s16 hi[2], lo[2];
            load_8x_s16_pairs(base + x, MAX_PB_SIZE, 2, hi, lo);
            vec_s32 s0 = vec_msums(hi[1], w1, vec_msums(hi[0], w0, zero));
            vec_s32 d0, d1;
            bi_w_apply_s16(vec_packs(vec_sra(s0, v_sh6), zero),
                           load_s16_4or8(src2, x), &bp, &d0, &d1);
            store_s16_safe((int16_t *)(dst + x), clip_u10_vec(d0, d0), 4);
            x += 4;
        }
        for (; x < width; x++) {
            const int16_t *p = base + MAX_PB_SIZE + x;
            int sum = f[0]*p[-MAX_PB_SIZE] + f[1]*p[0] + f[2]*p[MAX_PB_SIZE] + f[3]*p[2*MAX_PB_SIZE];
            dst[x] = av_clip_uintp2(((sum >> 6) * wx1 + src2[x] * wx0 + round_add) >> (log2Wd + 1), 10);
        }
        base += MAX_PB_SIZE;
        dst  += dststride;
        src2 += MAX_PB_SIZE;
    }
}

#endif /* HAVE_ALTIVEC */

av_cold void ff_hevc_mc_init_ppc(HEVCDSPContext *c, const int bit_depth)
{
#if HAVE_ALTIVEC
    if (!PPC_ALTIVEC(av_get_cpu_flags()) || (ff_hevc_ppc_skip_mask & 0x80000000u))
        return;

    init_mc_vec_tables();

    if (bit_depth == 8 && !(ff_hevc_ppc_skip_mask & 0x10u)) {
        for (int i = 0; i < 10; i++) {
            c->put_hevc_qpel[i][0][0]     = put_hevc_pel_pixels_8_altivec;
            c->put_hevc_qpel[i][0][1]     = put_hevc_qpel_h_8_altivec;
            c->put_hevc_qpel[i][1][0]     = put_hevc_qpel_v_8_altivec;
            c->put_hevc_qpel[i][1][1]     = put_hevc_qpel_hv_8_altivec;
            c->put_hevc_qpel_uni[i][0][0] = put_hevc_pel_uni_pixels_8_altivec;
            c->put_hevc_qpel_uni[i][0][1] = put_hevc_qpel_uni_h_8_altivec;
            c->put_hevc_qpel_uni[i][1][0] = put_hevc_qpel_uni_v_8_altivec;
            c->put_hevc_qpel_uni[i][1][1] = put_hevc_qpel_uni_hv_8_altivec;
            c->put_hevc_qpel_bi[i][0][0]  = put_hevc_pel_bi_pixels_8_altivec;
            c->put_hevc_qpel_bi[i][0][1]  = put_hevc_qpel_bi_h_8_altivec;
            c->put_hevc_qpel_bi[i][1][0]  = put_hevc_qpel_bi_v_8_altivec;
            c->put_hevc_qpel_bi[i][1][1]  = put_hevc_qpel_bi_hv_8_altivec;
            c->put_hevc_qpel_uni_w[i][0][0] = put_hevc_pel_uni_w_pixels_8_altivec;
            c->put_hevc_qpel_uni_w[i][0][1] = put_hevc_qpel_uni_w_h_8_altivec;
            c->put_hevc_qpel_uni_w[i][1][0] = put_hevc_qpel_uni_w_v_8_altivec;
            c->put_hevc_qpel_uni_w[i][1][1] = put_hevc_qpel_uni_w_hv_8_altivec;
            c->put_hevc_qpel_bi_w[i][0][0]  = put_hevc_pel_bi_w_pixels_8_altivec;
            c->put_hevc_qpel_bi_w[i][0][1]  = put_hevc_qpel_bi_w_h_8_altivec;
            c->put_hevc_qpel_bi_w[i][1][0]  = put_hevc_qpel_bi_w_v_8_altivec;
            c->put_hevc_qpel_bi_w[i][1][1]  = put_hevc_qpel_bi_w_hv_8_altivec;

            c->put_hevc_epel[i][0][0]     = put_hevc_pel_pixels_8_altivec;
            c->put_hevc_epel[i][0][1]     = put_hevc_epel_h_8_altivec;
            c->put_hevc_epel[i][1][0]     = put_hevc_epel_v_8_altivec;
            c->put_hevc_epel[i][1][1]     = put_hevc_epel_hv_8_altivec;
            c->put_hevc_epel_uni[i][0][0] = put_hevc_pel_uni_pixels_8_altivec;
            c->put_hevc_epel_uni[i][0][1] = put_hevc_epel_uni_h_8_altivec;
            c->put_hevc_epel_uni[i][1][0] = put_hevc_epel_uni_v_8_altivec;
            c->put_hevc_epel_uni[i][1][1] = put_hevc_epel_uni_hv_8_altivec;
            c->put_hevc_epel_bi[i][0][0]  = put_hevc_pel_bi_pixels_8_altivec;
            c->put_hevc_epel_bi[i][0][1]  = put_hevc_epel_bi_h_8_altivec;
            c->put_hevc_epel_bi[i][1][0]  = put_hevc_epel_bi_v_8_altivec;
            c->put_hevc_epel_bi[i][1][1]  = put_hevc_epel_bi_hv_8_altivec;
            c->put_hevc_epel_uni_w[i][0][0] = put_hevc_pel_uni_w_pixels_8_altivec;
            c->put_hevc_epel_uni_w[i][0][1] = put_hevc_epel_uni_w_h_8_altivec;
            c->put_hevc_epel_uni_w[i][1][0] = put_hevc_epel_uni_w_v_8_altivec;
            c->put_hevc_epel_uni_w[i][1][1] = put_hevc_epel_uni_w_hv_8_altivec;
            c->put_hevc_epel_bi_w[i][0][0]  = put_hevc_pel_bi_w_pixels_8_altivec;
            c->put_hevc_epel_bi_w[i][0][1]  = put_hevc_epel_bi_w_h_8_altivec;
            c->put_hevc_epel_bi_w[i][1][0]  = put_hevc_epel_bi_w_v_8_altivec;
            c->put_hevc_epel_bi_w[i][1][1]  = put_hevc_epel_bi_w_hv_8_altivec;
        }
    } else if (bit_depth == 10 && !(ff_hevc_ppc_skip_mask & 0x20u)) {
        for (int i = 0; i < 10; i++) {
            c->put_hevc_qpel[i][0][0]     = put_hevc_pel_pixels_10_altivec;
            c->put_hevc_qpel[i][0][1]     = put_hevc_qpel_h_10_altivec;
            c->put_hevc_qpel[i][1][0]     = put_hevc_qpel_v_10_altivec;
            c->put_hevc_qpel[i][1][1]     = put_hevc_qpel_hv_10_altivec;
            c->put_hevc_qpel_uni[i][0][0] = put_hevc_pel_uni_pixels_10_altivec;
            c->put_hevc_qpel_uni[i][0][1] = put_hevc_qpel_uni_h_10_altivec;
            c->put_hevc_qpel_uni[i][1][0] = put_hevc_qpel_uni_v_10_altivec;
            c->put_hevc_qpel_uni[i][1][1] = put_hevc_qpel_uni_hv_10_altivec;
            c->put_hevc_qpel_bi[i][0][0]  = put_hevc_pel_bi_pixels_10_altivec;
            c->put_hevc_qpel_bi[i][0][1]  = put_hevc_qpel_bi_h_10_altivec;
            c->put_hevc_qpel_bi[i][1][0]  = put_hevc_qpel_bi_v_10_altivec;
            c->put_hevc_qpel_bi[i][1][1]  = put_hevc_qpel_bi_hv_10_altivec;
            c->put_hevc_qpel_uni_w[i][0][0] = put_hevc_pel_uni_w_pixels_10_altivec;
            c->put_hevc_qpel_uni_w[i][0][1] = put_hevc_qpel_uni_w_h_10_altivec;
            c->put_hevc_qpel_uni_w[i][1][0] = put_hevc_qpel_uni_w_v_10_altivec;
            c->put_hevc_qpel_uni_w[i][1][1] = put_hevc_qpel_uni_w_hv_10_altivec;
            c->put_hevc_qpel_bi_w[i][0][0]  = put_hevc_pel_bi_w_pixels_10_altivec;
            c->put_hevc_qpel_bi_w[i][0][1]  = put_hevc_qpel_bi_w_h_10_altivec;
            c->put_hevc_qpel_bi_w[i][1][0]  = put_hevc_qpel_bi_w_v_10_altivec;
            c->put_hevc_qpel_bi_w[i][1][1]  = put_hevc_qpel_bi_w_hv_10_altivec;

            c->put_hevc_epel[i][0][0]     = put_hevc_pel_pixels_10_altivec;
            c->put_hevc_epel[i][0][1]     = put_hevc_epel_h_10_altivec;
            c->put_hevc_epel[i][1][0]     = put_hevc_epel_v_10_altivec;
            c->put_hevc_epel[i][1][1]     = put_hevc_epel_hv_10_altivec;
            c->put_hevc_epel_uni[i][0][0] = put_hevc_pel_uni_pixels_10_altivec;
            c->put_hevc_epel_uni[i][0][1] = put_hevc_epel_uni_h_10_altivec;
            c->put_hevc_epel_uni[i][1][0] = put_hevc_epel_uni_v_10_altivec;
            c->put_hevc_epel_uni[i][1][1] = put_hevc_epel_uni_hv_10_altivec;
            c->put_hevc_epel_bi[i][0][0]  = put_hevc_pel_bi_pixels_10_altivec;
            c->put_hevc_epel_bi[i][0][1]  = put_hevc_epel_bi_h_10_altivec;
            c->put_hevc_epel_bi[i][1][0]  = put_hevc_epel_bi_v_10_altivec;
            c->put_hevc_epel_bi[i][1][1]  = put_hevc_epel_bi_hv_10_altivec;
            c->put_hevc_epel_uni_w[i][0][0] = put_hevc_pel_uni_w_pixels_10_altivec;
            c->put_hevc_epel_uni_w[i][0][1] = put_hevc_epel_uni_w_h_10_altivec;
            c->put_hevc_epel_uni_w[i][1][0] = put_hevc_epel_uni_w_v_10_altivec;
            c->put_hevc_epel_uni_w[i][1][1] = put_hevc_epel_uni_w_hv_10_altivec;
            c->put_hevc_epel_bi_w[i][0][0]  = put_hevc_pel_bi_w_pixels_10_altivec;
            c->put_hevc_epel_bi_w[i][0][1]  = put_hevc_epel_bi_w_h_10_altivec;
            c->put_hevc_epel_bi_w[i][1][0]  = put_hevc_epel_bi_w_v_10_altivec;
            c->put_hevc_epel_bi_w[i][1][1]  = put_hevc_epel_bi_w_hv_10_altivec;
        }
    }
#endif
}
