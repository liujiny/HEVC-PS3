/*
 * Cell Broadband Engine / PowerPC AltiVec HEVC Kernel Bit-Exactness Self-Test
 *
 * Runs once on PS3 startup (~0.5 ms) comparing every PPC AltiVec DSP, MC, and
 * Intra Prediction kernel against FFmpeg's scalar C reference. Any mismatching
 * kernel group is automatically disabled via `ff_hevc_ppc_skip_mask` and
 * reported to Movian diagnostics.
 *
 * Copyright (c) 2026 HEVC-PS3 Project
 */

#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "config.h"
#include "libavutil/mem.h"
#include "libavcodec/hevc/dsp.h"
#include "libavcodec/hevc/pred.h"

extern uint32_t ff_hevc_ppc_skip_mask;

static uint32_t st_rng(uint32_t *s)
{
    uint32_t x = *s;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *s = x;
    return x;
}

static void record_fail(char *out, int cap, int *pos, uint32_t bit,
                        uint32_t *mask, const char *name)
{
    *mask |= bit;
    if (*pos < cap - 2) {
        int n = snprintf(out + *pos, (size_t)(cap - *pos), "%s%s",
                         *pos ? "," : "", name);
        if (n > 0)
            *pos += n;
    }
}

static int test_dsp_bitdepth(int bd, char *out, int cap, int *pos, uint32_t *mask)
{
    HEVCDSPContext c_ref, c_vec;
    int fails = 0;
    uint32_t rng = (uint32_t)(0x5A170000u + bd);

    ff_hevc_ppc_skip_mask = 0x80000000u;
    ff_hevc_dsp_init(&c_ref, bd);
    ff_hevc_ppc_skip_mask = 0u;
    ff_hevc_dsp_init(&c_vec, bd);

    /* Heap-allocate scratch buffers (32B aligned) to avoid large PPU stack frames */
    typedef struct {
        int16_t a_ref[32 * 32];
        int16_t a_vec[32 * 32];
        uint8_t p_ref[64 * 64 * 2];
        uint8_t p_vec[64 * 64 * 2];
        uint8_t ref_plane[32 * 128];
        int16_t src2_buf[MAX_PB_SIZE * MAX_PB_SIZE];
        int16_t t_ref[MAX_PB_SIZE * MAX_PB_SIZE];
        int16_t t_vec[MAX_PB_SIZE * MAX_PB_SIZE];
        uint8_t u_ref[32 * 128];
        uint8_t u_vec[32 * 128];
    } st_dsp_buf_t;

    st_dsp_buf_t *b = av_mallocz(sizeof(*b));
    if (!b)
        return 0;
    int16_t *a_ref = b->a_ref, *a_vec = b->a_vec;
    uint8_t *p_ref = b->p_ref, *p_vec = b->p_vec;
    const int max_pix = (1 << bd) - 1;

    /* 1. dequant */
    for (int ls = 2; ls <= 5; ls++) {
        int n = 1 << (2 * ls);
        for (int i = 0; i < n; i++)
            a_ref[i] = a_vec[i] = (int16_t)((int)(st_rng(&rng) % 4001u) - 2000);
        c_ref.dequant(a_ref, (int16_t)ls);
        c_vec.dequant(a_vec, (int16_t)ls);
        if (memcmp(a_ref, a_vec, (size_t)n * 2) != 0) {
            record_fail(out, cap, pos, 0x01u, mask, bd == 8 ? "dequant8" : "dequant10");
            fails++;
            break;
        }
    }

    /* 2. transform_4x4_luma */
    for (int i = 0; i < 16; i++)
        a_ref[i] = a_vec[i] = (int16_t)((int)(st_rng(&rng) % 1001u) - 500);
    c_ref.transform_4x4_luma(a_ref);
    c_vec.transform_4x4_luma(a_vec);
    if (memcmp(a_ref, a_vec, 16 * 2) != 0) {
        record_fail(out, cap, pos, 0x01u, mask, bd == 8 ? "dst4_8" : "dst4_10");
        fails++;
    }

    /* 3. idct_dc[0..3] */
    for (int idx = 0; idx < 4; idx++) {
        int sz = 1 << (idx + 2);
        int n  = sz * sz;
        memset(a_ref, 0, (size_t)n * 2);
        memset(a_vec, 0, (size_t)n * 2);
        a_ref[0] = a_vec[0] = (int16_t)((int)(st_rng(&rng) % 2001u) - 1000);
        c_ref.idct_dc[idx](a_ref);
        c_vec.idct_dc[idx](a_vec);
        if (memcmp(a_ref, a_vec, (size_t)n * 2) != 0) {
            record_fail(out, cap, pos, 0x01u, mask, bd == 8 ? "idct_dc8" : "idct_dc10");
            fails++;
            break;
        }
    }

    /* 4. idct[0..3] across col_limit */
    for (int idx = 0; idx < 4; idx++) {
        int sz = 1 << (idx + 2);
        int n  = sz * sz;
        static const int limits[4] = { 1, 4, 8, 32 };
        for (int li = 0; li < 4; li++) {
            int col_lim = limits[li] > sz ? sz : limits[li];
            memset(a_ref, 0, (size_t)n * 2);
            memset(a_vec, 0, (size_t)n * 2);
            for (int y = 0; y < sz && y < col_lim; y++)
                for (int x = 0; x < sz && x < col_lim; x++)
                    a_ref[y * sz + x] = a_vec[y * sz + x] =
                        (int16_t)((int)(st_rng(&rng) % 601u) - 300);
            c_ref.idct[idx](a_ref, col_lim);
            c_vec.idct[idx](a_vec, col_lim);
            if (memcmp(a_ref, a_vec, (size_t)n * 2) != 0) {
                uint32_t bit = (idx <= 1) ? 0x02u : (idx == 2 ? 0x04u : 0x08u);
                char nm[24];
                snprintf(nm, sizeof(nm), "idct%d_%d", sz, bd);
                record_fail(out, cap, pos, bit, mask, nm);
                fails++;
                break;
            }
        }
    }

    /* 5. add_residual[0..3] */
    for (int idx = 0; idx < 4; idx++) {
        int sz = 1 << (idx + 2);
        ptrdiff_t stride = 64 * (bd > 8 ? 2 : 1);
        for (int y = 0; y < sz; y++) {
            for (int x = 0; x < sz; x++) {
                uint16_t pv = (uint16_t)(st_rng(&rng) & (uint32_t)max_pix);
                if (bd == 8) {
                    p_ref[y * stride + x] = p_vec[y * stride + x] = (uint8_t)pv;
                } else {
                    ((uint16_t *)(p_ref + y * stride))[x] = pv;
                    ((uint16_t *)(p_vec + y * stride))[x] = pv;
                }
                a_ref[y * sz + x] = (int16_t)((int)(st_rng(&rng) % 401u) - 200);
            }
        }
        c_ref.add_residual[idx](p_ref, a_ref, stride);
        c_vec.add_residual[idx](p_vec, a_ref, stride);
        if (memcmp(p_ref, p_vec, (size_t)(sz * stride)) != 0) {
            record_fail(out, cap, pos, 0x01u, mask, bd == 8 ? "addres8" : "addres10");
            fails++;
            break;
        }
    }

    /* 6. Motion compensation (qpel & epel: put, uni, bi) */
    {
        const uint32_t mc_bit = (bd == 8) ? 0x10u : 0x20u;
        const int ps = (bd > 8) ? 1 : 0;
        const ptrdiff_t s_str = 128;
        const ptrdiff_t d_str = 128;
        uint8_t *ref_plane = b->ref_plane;
        int16_t *src2_buf  = b->src2_buf;
        int16_t *t_ref     = b->t_ref;
        int16_t *t_vec     = b->t_vec;
        uint8_t *u_ref     = b->u_ref;
        uint8_t *u_vec     = b->u_vec;

        for (int i = 0; i < 32 * 64; i++) {
            uint16_t px = (uint16_t)(st_rng(&rng) & (uint32_t)max_pix);
            if (ps == 0)
                ref_plane[i] = (uint8_t)px;
            else
                ((uint16_t *)ref_plane)[i] = px;
        }
        for (int i = 0; i < MAX_PB_SIZE * MAX_PB_SIZE; i++)
            src2_buf[i] = (int16_t)(st_rng(&rng) & 0x3FFFu);

        const uint8_t *src_ptr = ref_plane + 6 * s_str + (8 << ps);
        static const int widths[4] = { 4, 8, 12, 16 };
        static const int qmvs[5][2] = { {0,0}, {1,0}, {0,2}, {2,3}, {3,1} };
        static const int emvs[5][2] = { {0,0}, {1,0}, {0,4}, {3,7}, {7,2} };
        int mc_failed = 0;

        for (int wi = 0; wi < 4 && !mc_failed; wi++) {
            int w = widths[wi];
            int h = 8;
            for (int mi = 0; mi < 5 && !mc_failed; mi++) {
                int mx = qmvs[mi][0], my = qmvs[mi][1];
                int hx = !!mx, hy = !!my;
                c_ref.put_hevc_qpel[3][hy][hx](t_ref, src_ptr, s_str, h, mx, my, w);
                c_vec.put_hevc_qpel[3][hy][hx](t_vec, src_ptr, s_str, h, mx, my, w);
                for (int y = 0; y < h; y++) {
                    if (memcmp(t_ref + y * MAX_PB_SIZE, t_vec + y * MAX_PB_SIZE, (size_t)w * 2) != 0) {
                        record_fail(out, cap, pos, mc_bit, mask, bd == 8 ? "qpel8" : "qpel10");
                        mc_failed = 1; fails++; break;
                    }
                }
                if (mc_failed) break;

                c_ref.put_hevc_qpel_uni[3][hy][hx](u_ref, d_str, src_ptr, s_str, h, mx, my, w);
                c_vec.put_hevc_qpel_uni[3][hy][hx](u_vec, d_str, src_ptr, s_str, h, mx, my, w);
                for (int y = 0; y < h; y++) {
                    if (memcmp(u_ref + y * d_str, u_vec + y * d_str, (size_t)w << ps) != 0) {
                        record_fail(out, cap, pos, mc_bit, mask, bd == 8 ? "qpel_uni8" : "qpel_uni10");
                        mc_failed = 1; fails++; break;
                    }
                }
                if (mc_failed) break;

                c_ref.put_hevc_qpel_bi[3][hy][hx](u_ref, d_str, src_ptr, s_str, src2_buf, h, mx, my, w);
                c_vec.put_hevc_qpel_bi[3][hy][hx](u_vec, d_str, src_ptr, s_str, src2_buf, h, mx, my, w);
                for (int y = 0; y < h; y++) {
                    if (memcmp(u_ref + y * d_str, u_vec + y * d_str, (size_t)w << ps) != 0) {
                        record_fail(out, cap, pos, mc_bit, mask, bd == 8 ? "qpel_bi8" : "qpel_bi10");
                        mc_failed = 1; fails++; break;
                    }
                }
            }

            for (int mi = 0; mi < 5 && !mc_failed; mi++) {
                int mx = emvs[mi][0], my = emvs[mi][1];
                int hx = !!mx, hy = !!my;
                c_ref.put_hevc_epel[3][hy][hx](t_ref, src_ptr, s_str, h, mx, my, w);
                c_vec.put_hevc_epel[3][hy][hx](t_vec, src_ptr, s_str, h, mx, my, w);
                for (int y = 0; y < h; y++) {
                    if (memcmp(t_ref + y * MAX_PB_SIZE, t_vec + y * MAX_PB_SIZE, (size_t)w * 2) != 0) {
                        record_fail(out, cap, pos, mc_bit, mask, bd == 8 ? "epel8" : "epel10");
                        mc_failed = 1; fails++; break;
                    }
                }
                if (mc_failed) break;

                c_ref.put_hevc_epel_uni[3][hy][hx](u_ref, d_str, src_ptr, s_str, h, mx, my, w);
                c_vec.put_hevc_epel_uni[3][hy][hx](u_vec, d_str, src_ptr, s_str, h, mx, my, w);
                for (int y = 0; y < h; y++) {
                    if (memcmp(u_ref + y * d_str, u_vec + y * d_str, (size_t)w << ps) != 0) {
                        record_fail(out, cap, pos, mc_bit, mask, bd == 8 ? "epel_uni8" : "epel_uni10");
                        mc_failed = 1; fails++; break;
                    }
                }
                if (mc_failed) break;

                c_ref.put_hevc_epel_bi[3][hy][hx](u_ref, d_str, src_ptr, s_str, src2_buf, h, mx, my, w);
                c_vec.put_hevc_epel_bi[3][hy][hx](u_vec, d_str, src_ptr, s_str, src2_buf, h, mx, my, w);
                for (int y = 0; y < h; y++) {
                    if (memcmp(u_ref + y * d_str, u_vec + y * d_str, (size_t)w << ps) != 0) {
                        record_fail(out, cap, pos, mc_bit, mask, bd == 8 ? "epel_bi8" : "epel_bi10");
                        mc_failed = 1; fails++; break;
                    }
                }
            }

            {
                static const int w_denoms[2] = { 0, 5 };
                static const int w_wx0[2]    = { 41, -23 };
                static const int w_wx1[2]    = { 87, 19 };
                static const int w_ox0[2]    = { -17, 29 };
                static const int w_ox1[2]    = { 11, -35 };
                int wp_idx = wi & 1;
                int denom = w_denoms[wp_idx];
                int wx0 = w_wx0[wp_idx], wx1 = w_wx1[wp_idx];
                int ox0 = w_ox0[wp_idx], ox1 = w_ox1[wp_idx];

                for (int mi = 0; mi < 5 && !mc_failed; mi++) {
                    int mx = qmvs[mi][0], my = qmvs[mi][1];
                    int hx = !!mx, hy = !!my;
                    c_ref.put_hevc_qpel_uni_w[3][hy][hx](u_ref, d_str, src_ptr, s_str, h, denom, wx1, ox1, mx, my, w);
                    c_vec.put_hevc_qpel_uni_w[3][hy][hx](u_vec, d_str, src_ptr, s_str, h, denom, wx1, ox1, mx, my, w);
                    for (int y = 0; y < h; y++) {
                        if (memcmp(u_ref + y * d_str, u_vec + y * d_str, (size_t)w << ps) != 0) {
                            record_fail(out, cap, pos, mc_bit, mask, bd == 8 ? "qpel_uniw8" : "qpel_uniw10");
                            mc_failed = 1; fails++; break;
                        }
                    }
                    if (mc_failed) break;

                    c_ref.put_hevc_qpel_bi_w[3][hy][hx](u_ref, d_str, src_ptr, s_str, src2_buf, h, denom, wx0, wx1, ox0, ox1, mx, my, w);
                    c_vec.put_hevc_qpel_bi_w[3][hy][hx](u_vec, d_str, src_ptr, s_str, src2_buf, h, denom, wx0, wx1, ox0, ox1, mx, my, w);
                    for (int y = 0; y < h; y++) {
                        if (memcmp(u_ref + y * d_str, u_vec + y * d_str, (size_t)w << ps) != 0) {
                            record_fail(out, cap, pos, mc_bit, mask, bd == 8 ? "qpel_biw8" : "qpel_biw10");
                            mc_failed = 1; fails++; break;
                        }
                    }
                }

                for (int mi = 0; mi < 5 && !mc_failed; mi++) {
                    int mx = emvs[mi][0], my = emvs[mi][1];
                    int hx = !!mx, hy = !!my;
                    c_ref.put_hevc_epel_uni_w[3][hy][hx](u_ref, d_str, src_ptr, s_str, h, denom, wx0, ox0, mx, my, w);
                    c_vec.put_hevc_epel_uni_w[3][hy][hx](u_vec, d_str, src_ptr, s_str, h, denom, wx0, ox0, mx, my, w);
                    for (int y = 0; y < h; y++) {
                        if (memcmp(u_ref + y * d_str, u_vec + y * d_str, (size_t)w << ps) != 0) {
                            record_fail(out, cap, pos, mc_bit, mask, bd == 8 ? "epel_uniw8" : "epel_uniw10");
                            mc_failed = 1; fails++; break;
                        }
                    }
                    if (mc_failed) break;

                    c_ref.put_hevc_epel_bi_w[3][hy][hx](u_ref, d_str, src_ptr, s_str, src2_buf, h, denom, wx0, wx1, ox0, ox1, mx, my, w);
                    c_vec.put_hevc_epel_bi_w[3][hy][hx](u_vec, d_str, src_ptr, s_str, src2_buf, h, denom, wx0, wx1, ox0, ox1, mx, my, w);
                    for (int y = 0; y < h; y++) {
                        if (memcmp(u_ref + y * d_str, u_vec + y * d_str, (size_t)w << ps) != 0) {
                            record_fail(out, cap, pos, mc_bit, mask, bd == 8 ? "epel_biw8" : "epel_biw10");
                            mc_failed = 1; fails++; break;
                        }
                    }
                }
            }
        }
    }

    av_free(b);
    return fails;
}

static int test_pred_bitdepth(int bd, char *out, int cap, int *pos, uint32_t *mask)
{
    HEVCPredContext p_ref, p_vec;
    int fails = 0;
    const uint32_t pred_bit = (bd == 8) ? 0x40u : 0x80u;
    const int ps = (bd > 8) ? 1 : 0;
    const int max_pix = (1 << bd) - 1;
    uint32_t rng = (uint32_t)(0xCAFE0000u + bd);

    ff_hevc_ppc_skip_mask = 0x80000000u;
    ff_hevc_pred_init(&p_ref, bd);
    ff_hevc_ppc_skip_mask = 0u;
    ff_hevc_pred_init(&p_vec, bd);

    typedef struct {
        uint8_t top_buf[128 * 2];
        uint8_t left_buf[128 * 2];
        uint8_t d_ref[64 * 64 * 2];
        uint8_t d_vec[64 * 64 * 2];
    } st_pred_buf_t;

    st_pred_buf_t *b = av_mallocz(sizeof(*b));
    if (!b)
        return 0;
    uint8_t *top_buf = b->top_buf, *left_buf = b->left_buf;
    uint8_t *d_ref = b->d_ref, *d_vec = b->d_vec;

    for (int i = 0; i < 128; i++) {
        uint16_t vt = (uint16_t)(st_rng(&rng) & (uint32_t)max_pix);
        uint16_t vl = (uint16_t)(st_rng(&rng) & (uint32_t)max_pix);
        if (ps == 0) {
            top_buf[i] = (uint8_t)vt;
            left_buf[i] = (uint8_t)vl;
        } else {
            ((uint16_t *)top_buf)[i]  = vt;
            ((uint16_t *)left_buf)[i] = vl;
        }
    }
    const uint8_t *top  = top_buf  + (16 << ps);
    const uint8_t *left = left_buf + (16 << ps);
    const ptrdiff_t stride_px = 64; /* HEVC pred_* stride is in pixels */
    const size_t row_bytes = (size_t)(stride_px << ps);

    for (int idx = 0; idx < 4; idx++) {
        int sz = 1 << (idx + 2);
        memset(d_ref, 0, (size_t)sz * row_bytes);
        memset(d_vec, 0, (size_t)sz * row_bytes);
        p_ref.pred_planar[idx](d_ref, top, left, stride_px);
        p_vec.pred_planar[idx](d_vec, top, left, stride_px);
        if (memcmp(d_ref, d_vec, (size_t)sz * row_bytes) != 0) {
            record_fail(out, cap, pos, pred_bit, mask, bd == 8 ? "planar8" : "planar10");
            fails++;
            break;
        }
    }

    for (int log2_sz = 2; log2_sz <= 5; log2_sz++) {
        int sz = 1 << log2_sz;
        for (int c_idx = 0; c_idx <= 1; c_idx++) {
            memset(d_ref, 0, (size_t)sz * row_bytes);
            memset(d_vec, 0, (size_t)sz * row_bytes);
            p_ref.pred_dc(d_ref, top, left, stride_px, log2_sz, c_idx);
            p_vec.pred_dc(d_vec, top, left, stride_px, log2_sz, c_idx);
            if (memcmp(d_ref, d_vec, (size_t)sz * row_bytes) != 0) {
                record_fail(out, cap, pos, pred_bit, mask, bd == 8 ? "dc8" : "dc10");
                fails++;
                log2_sz = 99;
                break;
            }
        }
    }

    static const int ang_modes[9] = { 2, 6, 10, 14, 18, 22, 26, 30, 34 };
    for (int idx = 1; idx <= 3; idx++) {
        int sz = 1 << (idx + 2);
        for (int m = 0; m < 9; m++) {
            memset(d_ref, 0, (size_t)sz * row_bytes);
            memset(d_vec, 0, (size_t)sz * row_bytes);
            p_ref.pred_angular[idx](d_ref, top, left, stride_px, 0, ang_modes[m]);
            p_vec.pred_angular[idx](d_vec, top, left, stride_px, 0, ang_modes[m]);
            if (memcmp(d_ref, d_vec, (size_t)sz * row_bytes) != 0) {
                record_fail(out, cap, pos, pred_bit, mask, bd == 8 ? "ang8" : "ang10");
                fails++;
                idx = 99;
                break;
            }
        }
    }

    av_free(b);
    return fails;
}

int ff_hevc_ppc_selftest(char *report, int cap);

int ff_hevc_ppc_selftest(char *report, int cap)
{
    static int ran = 0;
    static int cached_fails = 0;
    static char cached_msg[192] = "untested";

    if (!ran) {
        uint32_t mask = 0;
        char bad[128] = {0};
        int pos = 0;
        int fails = 0;

        fails += test_dsp_bitdepth(8,  bad, (int)sizeof(bad), &pos, &mask);
        fails += test_dsp_bitdepth(10, bad, (int)sizeof(bad), &pos, &mask);
        fails += test_pred_bitdepth(8,  bad, (int)sizeof(bad), &pos, &mask);
        fails += test_pred_bitdepth(10, bad, (int)sizeof(bad), &pos, &mask);

        ff_hevc_ppc_skip_mask = mask;
        cached_fails = fails;
        if (fails == 0) {
            snprintf(cached_msg, sizeof(cached_msg),
                     "PASS (8b+10b dequant/DST/IDCT/Res/MC/Pred bit-exact vs C)");
        } else {
            snprintf(cached_msg, sizeof(cached_msg),
                     "FAIL=%d mask=0x%02x (%s) -> C fallback active",
                     fails, (unsigned)mask, bad);
        }
        ran = 1;
    }

    if (report && cap > 0) {
        snprintf(report, (size_t)cap, "%s", cached_msg);
    }
    return cached_fails;
}
