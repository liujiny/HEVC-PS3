/*
 * Cell SPU SIMD HEVC CTU Reconstruction Engine (8-bit & 10-bit 4:2:0)
 *
 * Executes Wavefront (WPP) CTU reconstruction across up to 6 Cell SPEs:
 *   - Motion Compensation (8-tap QPel, 4-tap Chroma EPel, Weighted Uni & Bi)
 *     using hardware MFC DMA scatter-gather lists (mfc_getl / mfc_putl) & spu_madd
 *   - Intra Prediction (Planar, DC, Angular 2..34 with reference smoothing)
 *   - Inverse Transforms (IDCT_DC, DST-VII 4x4, IDCT-II 4/8/16/32, TSkip/Dequant/RDPCM)
 *     and direct LS CTB residual accumulation (zero main-RAM round-trip between PU & TU!)
 *
 * Reuses hevc_spu_ls_pix / hevc_spu_ls_dma / hevc_spu_sao_src / hevc_spu_sao_dst
 * so total SPU ELF memory fits comfortably inside 256 KB Local Store.
 *
 * Copyright (C) 2026 HEVC-PS3 Project
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with this program.  If not, see <http://www.gnu.org/licenses/>.
 */
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include <spu_intrinsics.h>
#include <spu_mfcio.h>

#include "hevc_spu_job.h"
#include "spu_dma.h"

/* Shared SPU Local Store arenas defined in hevc_spu_deblock.c & hevc_spu_sao.c */
extern uint8_t hevc_spu_ls_pix[]  __attribute__((aligned(16)));   /* 72 * 288 * 2 = 41,472 bytes */
extern uint8_t hevc_spu_ls_dma[]  __attribute__((aligned(16)));   /* 8,256 bytes */
extern uint8_t hevc_spu_sao_src[] __attribute__((aligned(16)));  /* 68 * 160 = 10,880 bytes */
extern uint8_t hevc_spu_sao_dst[] __attribute__((aligned(16)));  /* 68 * 160 = 10,880 bytes */

/* Sub-allocations inside hevc_spu_ls_pix (41,472 B total): */
#define OFF_CTB_Y    0u
#define OFF_CTB_CB   8192u
#define OFF_CTB_CR   10240u
#define OFF_MC_REF   12288u  /* 72 * 160 = 11,520 bytes */
#define OFF_MC_SRC2  23808u  /* 64 * 64 * 2 = 8,192 bytes */
#define OFF_MC_TMP   32000u  /* 72 * 64 * 2 = 9,216 bytes (total 41,216 <= 41,472) */

#define MC_REF_STRIDE   160
#define MC_REF_C_STRIDE  96
static uint8_t mc_ref_l1[72 * MC_REF_STRIDE]     __attribute__((aligned(16)));
static uint8_t mc_ref_c[2][36 * MC_REF_C_STRIDE] __attribute__((aligned(16)));
static mfc_list_element_t ls_put_lst[128]        __attribute__((aligned(16)));
static mfc_list_element_t ls_c_lst[2][40]        __attribute__((aligned(16)));
static uint32_t ls_rec_atomic[32]                __attribute__((aligned(128)));

/* Sub-allocations inside hevc_spu_sao_src (10,880 B total): */
#define OFF_TOP_Y     0u     /* 304 B: index 1 = x_ctb, [0] = x_ctb - 1 */
#define OFF_TOP_CB    304u   /* 160 B */
#define OFF_TOP_CR    464u   /* 160 B */
#define OFF_LEFT_Y    624u   /* 160 B: index 1 = row 0, [0] = (-1, -1) */
#define OFF_LEFT_CB   784u   /*  96 B */
#define OFF_LEFT_CR   880u   /*  96 B */
#define OFF_TU_COEFFS 976u   /* 2,048 B: 32 * 32 * int16_t */
#define OFF_MFC_LIST  3024u  /* 1,536 B: up to 192 mfc_list_element_t */
#define OFF_CTU_TAB   4560u  /* 1,024 B: up to 128 CTUs/row * 8 B */
#define OFF_INTRA_TMP 5584u  /* 2,048 B: left/top/filtered/ref_array */

/* Sub-allocations inside hevc_spu_sao_dst (10,880 B total): */
#define OFF_HDR       0u     /* sizeof(hevc_spu_recon_hdr_t) == 7,040 B */
#define OFF_PROG_LINE 7168u  /* 128 B (128-byte aligned) */
#define OFF_EDGE_SCR  7296u  /* 3,584 B scratch for unaligned border/ctu_tab DMA */

typedef char hevc_chk_hdr_fits[(sizeof(hevc_spu_recon_hdr_t) <= OFF_PROG_LINE) ? 1 : -1];
typedef char hevc_chk_scr_fits[(OFF_EDGE_SCR + 1280u <= 10880u) ? 1 : -1];

static inline int32_t clamp_i32(int32_t v, int32_t lo, int32_t hi)
{
  return v < lo ? lo : (v > hi ? hi : v);
}

static inline int16_t clip_i16(int32_t v)
{
  if (v < -32768) return -32768;
  if (v >  32767) return  32767;
  return (int16_t)v;
}

static inline int32_t iabs_s32(int32_t v)
{
  return v < 0 ? -v : v;
}

/* ---------- Constant Tables (HEVC QPel, EPel, IDCT, Intra) ---------- */

static const int8_t spu_qpel_filters[4][8] = {
  {  0,  0,   0, 64,  0,   0,  0,  0 },
  { -1,  4, -10, 58, 17,  -5,  1,  0 },
  { -1,  4, -11, 40, 40, -11,  4, -1 },
  {  0,  1,  -5, 17, 58, -10,  4, -1 }
};

static const int8_t spu_epel_filters[8][4] = {
  {  0, 64,  0,  0 },
  { -2, 58, 10, -2 },
  { -4, 54, 16, -2 },
  { -6, 46, 28, -4 },
  { -4, 36, 36, -4 },
  { -4, 28, 46, -6 },
  { -2, 16, 54, -4 },
  { -2, 10, 58, -2 }
};

static const int8_t spu_idct_mat[32][32] __attribute__((aligned(16))) = {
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
  {  9, -25,  43, -57,  70, -80,  87, -90,  90, -87,  80, -70,  57, -43,  25, -9,
    -9,  25, -43,  57, -70,  80, -87,  90, -90,  87, -80,  70, -57,  43, -25,   9 },
  {  4, -13,  22, -31,  38, -46,  54, -61,  67, -73,  78, -82,  85, -88,  90, -90,
    90, -90,  88, -85,  82, -78,  73, -67,  61, -54,  46, -38,  31, -22,  13,  -4 },
};

/* ---------- SPU DMA List Helper ---------- */

typedef struct {
  uint8_t *buf;
  uint8_t *ret_ptr;
  uint32_t stride;
  uint32_t max_str;
  uint32_t tag;
  uint8_t  pending;
  uint8_t  mode; /* 0 = done, 1 = pad top/bot, 2 = memmove + pad l/r/top/bot */
  int      bpp, hh, cw, pad_l, pad_r, y_top, y_bot, n_valid;
  uint32_t al_len, off, row_bytes, ext_xb, ext_yb;
} ref_fetch_state_t;

static void fetch_ref_window_start(ref_fetch_state_t *st,
                                   uint8_t *buf, uint32_t max_str,
                                   mfc_list_element_t *lst, uint32_t dma_tag,
                                   uint8_t *fallback_scr,
                                   uint64_t plane_ea, int32_t linesize,
                                   int pw, int ph, int bd,
                                   int x_off, int y_off, int w, int h,
                                   int ext_xb, int ext_xa, int ext_yb, int ext_ya)
{
  const int bpp = (bd > 8) ? 2 : 1;
  const int ww = w + ext_xb + ext_xa;
  const int hh = h + ext_yb + ext_ya;
  const int rx0 = x_off - ext_xb;
  const int ry0 = y_off - ext_yb;
  const int rx1 = rx0 + ww - 1;
  const int ry1 = ry0 + hh - 1;

  st->buf     = buf;
  st->max_str = max_str;
  st->tag     = dma_tag;
  st->pending = 0;
  st->mode    = 0;
  st->bpp     = bpp;
  st->hh      = hh;
  st->ext_xb  = (uint32_t)ext_xb;
  st->ext_yb  = (uint32_t)ext_yb;

  /* Fast interior path: all pixels inside [0..pw-1] x [0..ph-1], aligned MFC list */
  if (rx0 >= 0 && ry0 >= 0 && rx1 < pw && ry1 < ph && ((uint32_t)linesize & 15u) == 0u) {
    uint64_t row0_ea = plane_ea + (int64_t)ry0 * linesize + (int64_t)rx0 * bpp;
    uint32_t off = (uint32_t)(row0_ea & 15u);
    uint64_t ea_al = row0_ea & ~15ULL;
    uint32_t al_len = (off + (uint32_t)ww * (uint32_t)bpp + 15u) & ~15u;
    if (al_len <= max_str) {
      for (int y = 0; y < hh; y++) {
        lst[y].notify   = 0;
        lst[y].reserved = 0;
        lst[y].size     = al_len;
        lst[y].eal      = (uint32_t)(ea_al + (uint64_t)y * (uint64_t)linesize);
      }
      mfc_getl(buf, ea_al, lst, (uint32_t)hh * (uint32_t)sizeof(mfc_list_element_t), dma_tag, 0, 0);
      st->pending = 1;
      st->stride  = al_len;
      st->ret_ptr = buf + off + (uint32_t)ext_yb * al_len + (uint32_t)ext_xb * (uint32_t)bpp;
      return;
    }
  }

  /* Clipped/replicated border path: batch distinct valid rows with mfc_getl when stride allows */
  int cx0, cx1, cw, pad_l, pad_r;
  if (rx0 >= pw) {
    cx0   = pw - 1;
    cx1   = pw - 1;
    cw    = 1;
    pad_l = 0;
    pad_r = ww - 1;
  } else if (rx1 < 0) {
    cx0   = 0;
    cx1   = 0;
    cw    = 1;
    pad_l = ww - 1;
    pad_r = 0;
  } else {
    cx0   = clamp_i32(rx0, 0, pw - 1);
    cx1   = clamp_i32(rx1, 0, pw - 1);
    cw    = cx1 - cx0 + 1;
    pad_l = cx0 - rx0;
    pad_r = rx1 - cx1;
  }

  int y_top = (ry0 < 0) ? -ry0 : 0;
  if (y_top > hh) y_top = hh;
  int y_bot = hh - 1;
  if (ry0 + y_bot >= ph) y_bot = ph - 1 - ry0;

  if (y_top <= y_bot && ((uint32_t)linesize & 15u) == 0u) {
    uint64_t row_t_ea = plane_ea + (int64_t)(ry0 + y_top) * linesize + (int64_t)cx0 * bpp;
    uint32_t off = (uint32_t)(row_t_ea & 15u);
    uint64_t ea_al = row_t_ea & ~15ULL;
    uint32_t row_bytes = (uint32_t)cw * (uint32_t)bpp;
    uint32_t al_len = (off + row_bytes + 15u) & ~15u;
    if (al_len <= max_str) {
      int n_valid = y_bot - y_top + 1;
      for (int i = 0; i < n_valid; i++) {
        lst[i].notify   = 0;
        lst[i].reserved = 0;
        lst[i].size     = al_len;
        lst[i].eal      = (uint32_t)(ea_al + (uint64_t)i * (uint64_t)linesize);
      }
      st->cw        = cw;
      st->pad_l     = pad_l;
      st->pad_r     = pad_r;
      st->y_top     = y_top;
      st->y_bot     = y_bot;
      st->n_valid   = n_valid;
      st->al_len    = al_len;
      st->off       = off;
      st->row_bytes = row_bytes;
      st->pending   = 1;

      if (pad_l == 0 && pad_r == 0) {
        mfc_getl(buf + (uint32_t)y_top * al_len, ea_al, lst,
                 (uint32_t)n_valid * (uint32_t)sizeof(mfc_list_element_t), dma_tag, 0, 0);
        st->mode    = 1;
        st->stride  = al_len;
        st->ret_ptr = buf + off + (uint32_t)ext_yb * al_len + (uint32_t)ext_xb * (uint32_t)bpp;
        return;
      }

      mfc_getl(buf, ea_al, lst,
               (uint32_t)n_valid * (uint32_t)sizeof(mfc_list_element_t), dma_tag, 0, 0);
      st->mode    = 2;
      st->stride  = max_str;
      st->ret_ptr = buf + (uint32_t)ext_yb * max_str + (uint32_t)ext_xb * (uint32_t)bpp;
      return;
    }
  }

  /* Fallback unaligned/oversized path (synchronous into dst buf) */
  for (int y = 0; y < hh; y++) {
    int sy = clamp_i32(ry0 + y, 0, ph - 1);
    uint64_t ea = plane_ea + (int64_t)sy * linesize + (int64_t)cx0 * bpp;
    uint8_t *dp = buf + (uint32_t)y * max_str;
    const uint8_t *sp = spu_dma_get_unaligned(fallback_scr, ea, (uint32_t)cw * (uint32_t)bpp, dma_tag);
    if (bpp == 1) {
      uint8_t lv = sp[0], rv = sp[cw - 1];
      for (int i = 0; i < pad_l; i++) dp[i] = lv;
      memcpy(dp + pad_l, sp, (size_t)cw);
      for (int i = 0; i < pad_r; i++) dp[pad_l + cw + i] = rv;
    } else {
      const uint16_t *sp16 = (const uint16_t *)(const void *)sp;
      uint16_t *dp16 = (uint16_t *)(void *)dp;
      uint16_t lv = sp16[0], rv = sp16[cw - 1];
      for (int i = 0; i < pad_l; i++) dp16[i] = lv;
      memcpy(dp16 + pad_l, sp16, (size_t)cw * 2u);
      for (int i = 0; i < pad_r; i++) dp16[pad_l + cw + i] = rv;
    }
  }
  st->stride  = max_str;
  st->ret_ptr = buf + (uint32_t)ext_yb * max_str + (uint32_t)ext_xb * (uint32_t)bpp;
}

static uint8_t *fetch_ref_window_finish(ref_fetch_state_t *st, uint32_t *out_ls_stride)
{
  if (st->pending) {
    spu_dma_wait(st->tag);
    st->pending = 0;
  }
  uint8_t *buf = st->buf;
  const uint32_t max_str = st->max_str;
  if (st->mode == 1) {
    const uint32_t al_len    = st->al_len;
    const uint32_t off       = st->off;
    const uint32_t row_bytes = st->row_bytes;
    for (int y = 0; y < st->y_top; y++)
      memcpy(buf + (uint32_t)y * al_len + off, buf + (uint32_t)st->y_top * al_len + off, row_bytes);
    for (int y = st->y_bot + 1; y < st->hh; y++)
      memcpy(buf + (uint32_t)y * al_len + off, buf + (uint32_t)st->y_bot * al_len + off, row_bytes);
  } else if (st->mode == 2) {
    const int n_valid = st->n_valid;
    const int pad_l   = st->pad_l;
    const int pad_r   = st->pad_r;
    const int cw      = st->cw;
    const int bpp     = st->bpp;
    const uint32_t al_len    = st->al_len;
    const uint32_t off       = st->off;
    const uint32_t row_bytes = st->row_bytes;
    uint32_t pad_l_b = (uint32_t)pad_l * (uint32_t)bpp;
    for (int i = n_valid - 1; i >= 0; i--) {
      int y = st->y_top + i;
      uint8_t *sp = buf + (uint32_t)i * al_len + off;
      uint8_t *dp = buf + (uint32_t)y * max_str;
      memmove(dp + pad_l_b, sp, row_bytes);
      if (bpp == 1) {
        uint8_t lv = dp[pad_l], rv = dp[pad_l + cw - 1];
        for (int k = 0; k < pad_l; k++) dp[k] = lv;
        for (int k = 0; k < pad_r; k++) dp[pad_l + cw + k] = rv;
      } else {
        uint16_t *dp16 = (uint16_t *)(void *)dp;
        uint16_t lv = dp16[pad_l], rv = dp16[pad_l + cw - 1];
        for (int k = 0; k < pad_l; k++) dp16[k] = lv;
        for (int k = 0; k < pad_r; k++) dp16[pad_l + cw + k] = rv;
      }
    }
    uint32_t full_b = (uint32_t)(pad_l + cw + pad_r) * (uint32_t)bpp;
    for (int y = 0; y < st->y_top; y++)
      memcpy(buf + (uint32_t)y * max_str, buf + (uint32_t)st->y_top * max_str, full_b);
    for (int y = st->y_bot + 1; y < st->hh; y++)
      memcpy(buf + (uint32_t)y * max_str, buf + (uint32_t)st->y_bot * max_str, full_b);
  }
  *out_ls_stride = st->stride;
  return st->ret_ptr;
}

/* ---------- SPU SIMD Helpers & Bit-Exact Motion Compensation ---------- */

#if !defined(__SPU__) && defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
#define SPU_RECON_LE 1
#else
#define SPU_RECON_LE 0
#endif

static const vec_uchar16 pat_even_pairs = {
   0,  1, 16, 17,  4,  5, 20, 21,  8,  9, 24, 25, 12, 13, 28, 29
};
static const vec_uchar16 pat_odd_pairs = {
   2,  3, 18, 19,  6,  7, 22, 23, 10, 11, 26, 27, 14, 15, 30, 31
};
#if SPU_RECON_LE
static const vec_uchar16 pat_pack_eo = {
   0,  1, 16, 17,  4,  5, 20, 21,  8,  9, 24, 25, 12, 13, 28, 29
};
static const vec_uchar16 pat_pack_u8_2 = {
   0,  2,  4,  6,  8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30
};
static const vec_uchar16 pat_u8_lo = {
   0, 16,  1, 16,  2, 16,  3, 16,  4, 16,  5, 16,  6, 16,  7, 16
};
static const vec_uchar16 pat_u8_hi = {
   8, 16,  9, 16, 10, 16, 11, 16, 12, 16, 13, 16, 14, 16, 15, 16
};
#else
static const vec_uchar16 pat_pack_eo = {
   2,  3, 18, 19,  6,  7, 22, 23, 10, 11, 26, 27, 14, 15, 30, 31
};
static const vec_uchar16 pat_pack_u8_2 = {
   1,  3,  5,  7,  9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31
};
static const vec_uchar16 pat_u8_lo = {
  16,  0, 16,  1, 16,  2, 16,  3, 16,  4, 16,  5, 16,  6, 16,  7
};
static const vec_uchar16 pat_u8_hi = {
  16,  8, 16,  9, 16, 10, 16, 11, 16, 12, 16, 13, 16, 14, 16, 15
};
#endif

static const vec_uchar16 pat_sh_half[7] = {
  {  2,  3,  4,  5,  6,  7,  8,  9, 10, 11, 12, 13, 14, 15, 16, 17 },
  {  4,  5,  6,  7,  8,  9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19 },
  {  6,  7,  8,  9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21 },
  {  8,  9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23 },
  { 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25 },
  { 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27 },
  { 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29 }
};

static const vec_uchar16 unaligned_pat_tab[16] __attribute__((aligned(16))) = {
  {  0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,15 },
  {  1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,15,16 },
  {  2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,15,16,17 },
  {  3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,15,16,17,18 },
  {  4, 5, 6, 7, 8, 9,10,11,12,13,14,15,16,17,18,19 },
  {  5, 6, 7, 8, 9,10,11,12,13,14,15,16,17,18,19,20 },
  {  6, 7, 8, 9,10,11,12,13,14,15,16,17,18,19,20,21 },
  {  7, 8, 9,10,11,12,13,14,15,16,17,18,19,20,21,22 },
  {  8, 9,10,11,12,13,14,15,16,17,18,19,20,21,22,23 },
  {  9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24 },
  { 10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25 },
  { 11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26 },
  { 12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27 },
  { 13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28 },
  { 14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29 },
  { 15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30 }
};

static const vec_short8 spu_qpel_vec[4][4] __attribute__((aligned(16))) = {
  {
    {  0,  0,  0,  0,  0,  0,  0,  0 },
    {  0, 64,  0, 64,  0, 64,  0, 64 },
    {  0,  0,  0,  0,  0,  0,  0,  0 },
    {  0,  0,  0,  0,  0,  0,  0,  0 }
  },
  {
    { -1,  4, -1,  4, -1,  4, -1,  4 },
    {-10, 58,-10, 58,-10, 58,-10, 58 },
    { 17, -5, 17, -5, 17, -5, 17, -5 },
    {  1,  0,  1,  0,  1,  0,  1,  0 }
  },
  {
    { -1,  4, -1,  4, -1,  4, -1,  4 },
    {-11, 40,-11, 40,-11, 40,-11, 40 },
    { 40,-11, 40,-11, 40,-11, 40,-11 },
    {  4, -1,  4, -1,  4, -1,  4, -1 }
  },
  {
    {  0,  1,  0,  1,  0,  1,  0,  1 },
    { -5, 17, -5, 17, -5, 17, -5, 17 },
    { 58,-10, 58,-10, 58,-10, 58,-10 },
    {  4, -1,  4, -1,  4, -1,  4, -1 }
  }
};

static const vec_short8 spu_epel_vec[8][2] __attribute__((aligned(16))) = {
  { {  0, 64,  0, 64,  0, 64,  0, 64 }, {  0,  0,  0,  0,  0,  0,  0,  0 } },
  { { -2, 58, -2, 58, -2, 58, -2, 58 }, { 10, -2, 10, -2, 10, -2, 10, -2 } },
  { { -4, 54, -4, 54, -4, 54, -4, 54 }, { 16, -2, 16, -2, 16, -2, 16, -2 } },
  { { -6, 46, -6, 46, -6, 46, -6, 46 }, { 28, -4, 28, -4, 28, -4, 28, -4 } },
  { { -4, 36, -4, 36, -4, 36, -4, 36 }, { 36, -4, 36, -4, 36, -4, 36, -4 } },
  { { -4, 28, -4, 28, -4, 28, -4, 28 }, { 46, -6, 46, -6, 46, -6, 46, -6 } },
  { { -2, 16, -2, 16, -2, 16, -2, 16 }, { 54, -4, 54, -4, 54, -4, 54, -4 } },
  { { -2, 10, -2, 10, -2, 10, -2, 10 }, { 58, -2, 58, -2, 58, -2, 58, -2 } }
};

static inline vec_uchar16 make_unaligned_pat(uint32_t off)
{
  return unaligned_pat_tab[off & 15u];
}

static inline vec_uchar16 load_unaligned_vec16(const void *p)
{
#ifdef __SPU__
  uintptr_t a = (uintptr_t)p;
  const uint32_t off = (uint32_t)(a & 15u);
  const vec_uchar16 *vp = (const vec_uchar16 *)(a & ~(uintptr_t)15u);
  if (off == 0u)
    return vp[0];
  return spu_shuffle(vp[0], vp[1], make_unaligned_pat(off));
#else
  vec_uchar16 r;
  memcpy(&r, p, 16);
  return r;
#endif
}

static inline vec_short8 load_s16x8_pat(const void *p, uint32_t off, vec_uchar16 pat)
{
#ifdef __SPU__
  const vec_uchar16 *vp = (const vec_uchar16 *)((uintptr_t)p & ~(uintptr_t)15u);
  if (off == 0u)
    return (vec_short8)vp[0];
  return (vec_short8)spu_shuffle(vp[0], vp[1], pat);
#else
  (void)off; (void)pat;
  return (vec_short8)load_unaligned_vec16(p);
#endif
}

static inline vec_short8 load_row_s16x8_pat(const void *p, int bd, uint32_t off, vec_uchar16 pat)
{
  vec_uchar16 raw = (vec_uchar16)load_s16x8_pat(p, off, pat);
  if (bd == 8) {
    vec_uchar16 z = (vec_uchar16)spu_splats((int16_t)0);
    return (vec_short8)spu_shuffle(raw, z, pat_u8_lo);
  }
  return (vec_short8)raw;
}

static inline vec_short8 load_row_s16x8(const void *p, int bd)
{
  vec_uchar16 raw = load_unaligned_vec16(p);
  if (bd == 8) {
    vec_uchar16 z = (vec_uchar16)spu_splats((int16_t)0);
    return (vec_short8)spu_shuffle(raw, z, pat_u8_lo);
  }
  return (vec_short8)raw;
}

static inline vec_short8 splat_pair_s16(int16_t a, int16_t b)
{
  return (vec_short8){ a, b, a, b, a, b, a, b };
}

static inline vec_short8 pack_eo_shift(vec_int4 acc_e, vec_int4 acc_o, int rshift)
{
  if (rshift > 0) {
    acc_e = spu_rlmaska(acc_e, -rshift);
    acc_o = spu_rlmaska(acc_o, -rshift);
  }
  return (vec_short8)spu_shuffle((vec_uchar16)acc_e, (vec_uchar16)acc_o, pat_pack_eo);
}

static inline uint32_t recon_ticks(void)
{
#ifdef __SPU__
  return spu_readch(SPU_RdDec);
#else
  return 0u;
#endif
}

static inline vec_int4 spu_madd_pair(vec_short8 a, vec_short8 b, vec_int4 c)
{
  /* Cell SPU spu_madd (mpya) multiplies only odd halfwords [1,3,5,7];
   * pair with spu_mhhadd (mpyhha) for even halfwords [0,2,4,6]. */
  return spu_mhhadd(a, b, spu_madd(a, b, c));
}

static inline vec_short8 simd_qpel_h_8px(vec_short8 v0, vec_short8 v1,
                                         vec_short8 f01, vec_short8 f23,
                                         vec_short8 f45, vec_short8 f67, int rshift)
{
  vec_int4 z = spu_splats((int32_t)0);
  vec_short8 s1 = spu_shuffle(v0, v1, pat_sh_half[0]);
  vec_short8 s2 = spu_shuffle(v0, v1, pat_sh_half[1]);
  vec_short8 s3 = spu_shuffle(v0, v1, pat_sh_half[2]);
  vec_short8 s4 = spu_shuffle(v0, v1, pat_sh_half[3]);
  vec_short8 s5 = spu_shuffle(v0, v1, pat_sh_half[4]);
  vec_short8 s6 = spu_shuffle(v0, v1, pat_sh_half[5]);
  vec_short8 s7 = spu_shuffle(v0, v1, pat_sh_half[6]);

  vec_int4 ae = spu_madd_pair(v0, f01, z);
  vec_int4 ao = spu_madd_pair(s1, f01, z);
  ae = spu_madd_pair(s2, f23, ae);
  ao = spu_madd_pair(s3, f23, ao);
  ae = spu_madd_pair(s4, f45, ae);
  ao = spu_madd_pair(s5, f45, ao);
  ae = spu_madd_pair(s6, f67, ae);
  ao = spu_madd_pair(s7, f67, ao);
  return pack_eo_shift(ae, ao, rshift);
}

static inline vec_short8 simd_epel_h_8px(vec_short8 v0, vec_short8 v1,
                                         vec_short8 f01, vec_short8 f23, int rshift)
{
  vec_int4 z = spu_splats((int32_t)0);
  vec_short8 s1 = spu_shuffle(v0, v1, pat_sh_half[0]);
  vec_short8 s2 = spu_shuffle(v0, v1, pat_sh_half[1]);
  vec_short8 s3 = spu_shuffle(v0, v1, pat_sh_half[2]);
  vec_int4 ae = spu_madd_pair(v0, f01, z);
  vec_int4 ao = spu_madd_pair(s1, f01, z);
  ae = spu_madd_pair(s2, f23, ae);
  ao = spu_madd_pair(s3, f23, ao);
  return pack_eo_shift(ae, ao, rshift);
}

static inline vec_short8 simd_qpel_v_8px(vec_short8 r0, vec_short8 r1, vec_short8 r2, vec_short8 r3,
                                         vec_short8 r4, vec_short8 r5, vec_short8 r6, vec_short8 r7,
                                         vec_short8 f01, vec_short8 f23,
                                         vec_short8 f45, vec_short8 f67, int rshift)
{
  vec_int4 z = spu_splats((int32_t)0);
  vec_int4 ae = spu_madd_pair(spu_shuffle(r0, r1, pat_even_pairs), f01, z);
  vec_int4 ao = spu_madd_pair(spu_shuffle(r0, r1, pat_odd_pairs),  f01, z);
  ae = spu_madd_pair(spu_shuffle(r2, r3, pat_even_pairs), f23, ae);
  ao = spu_madd_pair(spu_shuffle(r2, r3, pat_odd_pairs),  f23, ao);
  ae = spu_madd_pair(spu_shuffle(r4, r5, pat_even_pairs), f45, ae);
  ao = spu_madd_pair(spu_shuffle(r4, r5, pat_odd_pairs),  f45, ao);
  ae = spu_madd_pair(spu_shuffle(r6, r7, pat_even_pairs), f67, ae);
  ao = spu_madd_pair(spu_shuffle(r6, r7, pat_odd_pairs),  f67, ao);
  return pack_eo_shift(ae, ao, rshift);
}

/* Symmetric half-pel 8-tap (mx==2 or my==2: {-1,4,-11,40,40,-11,4,-1}).
 * Safe whenever inputs are raw 8/10-bit samples (pair sum <= 2046 << 32767). */
static inline vec_short8 simd_qpel_v_sym_8px(vec_short8 r0, vec_short8 r1, vec_short8 r2, vec_short8 r3,
                                             vec_short8 r4, vec_short8 r5, vec_short8 r6, vec_short8 r7,
                                             vec_short8 f01, vec_short8 f23, int rshift)
{
  vec_int4 z = spu_splats((int32_t)0);
  vec_short8 p07 = spu_add(r0, r7);
  vec_short8 p16 = spu_add(r1, r6);
  vec_short8 p25 = spu_add(r2, r5);
  vec_short8 p34 = spu_add(r3, r4);
  vec_int4 ae = spu_madd_pair(spu_shuffle(p07, p16, pat_even_pairs), f01, z);
  vec_int4 ao = spu_madd_pair(spu_shuffle(p07, p16, pat_odd_pairs),  f01, z);
  ae = spu_madd_pair(spu_shuffle(p25, p34, pat_even_pairs), f23, ae);
  ao = spu_madd_pair(spu_shuffle(p25, p34, pat_odd_pairs),  f23, ao);
  return pack_eo_shift(ae, ao, rshift);
}

static inline vec_short8 simd_qpel_h_sym_8px(vec_short8 v0, vec_short8 v1,
                                             vec_short8 f01, vec_short8 f23, int rshift)
{
  vec_short8 s1 = spu_shuffle(v0, v1, pat_sh_half[0]);
  vec_short8 s2 = spu_shuffle(v0, v1, pat_sh_half[1]);
  vec_short8 s3 = spu_shuffle(v0, v1, pat_sh_half[2]);
  vec_short8 s4 = spu_shuffle(v0, v1, pat_sh_half[3]);
  vec_short8 s5 = spu_shuffle(v0, v1, pat_sh_half[4]);
  vec_short8 s6 = spu_shuffle(v0, v1, pat_sh_half[5]);
  vec_short8 s7 = spu_shuffle(v0, v1, pat_sh_half[6]);
  return simd_qpel_v_sym_8px(v0, s1, s2, s3, s4, s5, s6, s7, f01, f23, rshift);
}

static inline vec_short8 simd_epel_v_8px(vec_short8 r0, vec_short8 r1, vec_short8 r2, vec_short8 r3,
                                         vec_short8 f01, vec_short8 f23, int rshift)
{
  vec_int4 z = spu_splats((int32_t)0);
  vec_int4 ae = spu_madd_pair(spu_shuffle(r0, r1, pat_even_pairs), f01, z);
  vec_int4 ao = spu_madd_pair(spu_shuffle(r0, r1, pat_odd_pairs),  f01, z);
  ae = spu_madd_pair(spu_shuffle(r2, r3, pat_even_pairs), f23, ae);
  ao = spu_madd_pair(spu_shuffle(r2, r3, pat_odd_pairs),  f23, ao);
  return pack_eo_shift(ae, ao, rshift);
}

static inline int32_t mc_qpel_h_px(const void *p, int bd, const int8_t *f)
{
  if (bd == 8) {
    const uint8_t *s = (const uint8_t *)p;
    return f[0]*s[-3] + f[1]*s[-2] + f[2]*s[-1] + f[3]*s[0] +
           f[4]*s[1]  + f[5]*s[2]  + f[6]*s[3]  + f[7]*s[4];
  } else {
    const uint16_t *s = (const uint16_t *)p;
    return (f[0]*s[-3] + f[1]*s[-2] + f[2]*s[-1] + f[3]*s[0] +
            f[4]*s[1]  + f[5]*s[2]  + f[6]*s[3]  + f[7]*s[4]) >> (bd - 8);
  }
}

static inline int32_t mc_qpel_v_px(const void *p, ptrdiff_t sstride, int bd, const int8_t *f)
{
  if (bd == 8) {
    const uint8_t *s = (const uint8_t *)p;
    return f[0]*s[-3*sstride] + f[1]*s[-2*sstride] + f[2]*s[-1*sstride] + f[3]*s[0] +
           f[4]*s[ 1*sstride] + f[5]*s[ 2*sstride] + f[6]*s[ 3*sstride] + f[7]*s[4*sstride];
  } else {
    const uint16_t *s = (const uint16_t *)p;
    return (f[0]*s[-3*sstride] + f[1]*s[-2*sstride] + f[2]*s[-1*sstride] + f[3]*s[0] +
            f[4]*s[ 1*sstride] + f[5]*s[ 2*sstride] + f[6]*s[ 3*sstride] + f[7]*s[4*sstride]) >> (bd - 8);
  }
}

static inline int32_t mc_epel_h_px(const void *p, int bd, const int8_t *f)
{
  if (bd == 8) {
    const uint8_t *s = (const uint8_t *)p;
    return f[0]*s[-1] + f[1]*s[0] + f[2]*s[1] + f[3]*s[2];
  } else {
    const uint16_t *s = (const uint16_t *)p;
    return (f[0]*s[-1] + f[1]*s[0] + f[2]*s[1] + f[3]*s[2]) >> (bd - 8);
  }
}

static inline int32_t mc_epel_v_px(const void *p, ptrdiff_t sstride, int bd, const int8_t *f)
{
  if (bd == 8) {
    const uint8_t *s = (const uint8_t *)p;
    return f[0]*s[-sstride] + f[1]*s[0] + f[2]*s[sstride] + f[3]*s[2*sstride];
  } else {
    const uint16_t *s = (const uint16_t *)p;
    return (f[0]*s[-sstride] + f[1]*s[0] + f[2]*s[sstride] + f[3]*s[2*sstride]) >> (bd - 8);
  }
}

static inline void mc_copy_shift(int16_t *dst_tmp, const uint8_t *src_b, uint32_t src_str_b,
                                 int bd, int w, int h)
{
  const int sh = 14 - bd;
  if (bd == 8) {
    const vec_uchar16 z = (vec_uchar16)spu_splats((int16_t)0);
    for (int y = 0; y < h; y++) {
      const uint8_t *s = src_b + (ptrdiff_t)y * src_str_b;
      int x = 0;
      for (; x + 16 <= w; x += 16) {
        vec_uchar16 raw = load_unaligned_vec16(s + x);
        *(vec_short8 *)(void *)(dst_tmp + x)     = spu_sl((vec_short8)spu_shuffle(raw, z, pat_u8_lo), 6u);
        *(vec_short8 *)(void *)(dst_tmp + x + 8) = spu_sl((vec_short8)spu_shuffle(raw, z, pat_u8_hi), 6u);
      }
      for (; x + 8 <= w; x += 8) {
        vec_uchar16 raw = load_unaligned_vec16(s + x);
        *(vec_short8 *)(void *)(dst_tmp + x) = spu_sl((vec_short8)spu_shuffle(raw, z, pat_u8_lo), 6u);
      }
      for (; x < w; x++)
        dst_tmp[x] = (int16_t)(s[x] << 6);
      dst_tmp += 64;
    }
  } else {
    if ((src_str_b & 15u) == 0u && w >= 8) {
      const uint32_t off = (uint32_t)((uintptr_t)src_b & 15u);
      const vec_uchar16 pat = make_unaligned_pat(off);
      for (int y = 0; y < h; y++) {
        const uint16_t *s = (const uint16_t *)(const void *)(src_b + (ptrdiff_t)y * src_str_b);
        int x = 0;
        for (; x + 8 <= w; x += 8)
          *(vec_short8 *)(void *)(dst_tmp + x) = spu_sl(load_s16x8_pat(s + x, off, pat), (unsigned int)sh);
        for (; x < w; x++)
          dst_tmp[x] = (int16_t)(s[x] << sh);
        dst_tmp += 64;
      }
    } else {
      for (int y = 0; y < h; y++) {
        const uint16_t *s = (const uint16_t *)(const void *)(src_b + (ptrdiff_t)y * src_str_b);
        int x = 0;
        for (; x + 8 <= w; x += 8) {
          vec_short8 v = (vec_short8)load_unaligned_vec16(s + x);
          *(vec_short8 *)(void *)(dst_tmp + x) = spu_sl(v, (unsigned int)sh);
        }
        for (; x < w; x++)
          dst_tmp[x] = (int16_t)(s[x] << sh);
        dst_tmp += 64;
      }
    }
  }
}

static void __attribute__((optimize("O3"))) mc_filter_qpel_raw(int16_t *dst_tmp, const uint8_t *src_b, uint32_t src_str_b,
                               int bd, int mx, int my, int w, int h)
{
  const int bpp = (bd > 8) ? 2 : 1;
  const ptrdiff_t sstr = (ptrdiff_t)src_str_b / bpp;
  const int8_t *fh = spu_qpel_filters[mx];
  const int8_t *fv = spu_qpel_filters[my];
  const int rsh_s1 = (bd > 8) ? (bd - 8) : 0;
  int16_t *hv_tmp = (int16_t *)(void *)(hevc_spu_ls_pix + OFF_MC_TMP);
  const vec_short8 fh01 = spu_qpel_vec[mx][0];
  const vec_short8 fh23 = spu_qpel_vec[mx][1];
  const vec_short8 fh45 = spu_qpel_vec[mx][2];
  const vec_short8 fh67 = spu_qpel_vec[mx][3];
  const vec_short8 fv01 = spu_qpel_vec[my][0];
  const vec_short8 fv23 = spu_qpel_vec[my][1];
  const vec_short8 fv45 = spu_qpel_vec[my][2];
  const vec_short8 fv67 = spu_qpel_vec[my][3];

  if (mx == 0 && my == 0) {
    mc_copy_shift(dst_tmp, src_b, src_str_b, bd, w, h);
    return;
  }

  if (my == 0) {
    const vec_uchar16 z = (vec_uchar16)spu_splats((int16_t)0);
    const uint32_t row_off16 = (bd > 8 && (src_str_b & 15u) == 0u)
      ? (uint32_t)(((uintptr_t)((const uint16_t *)(const void *)src_b - 3)) & 15u) : 0u;
    const vec_uchar16 row_pat = make_unaligned_pat(row_off16);
    const int const_off = (bd > 8 && (src_str_b & 15u) == 0u);
    for (int y = 0; y < h; y++) {
      const uint8_t *row = src_b + (ptrdiff_t)y * src_str_b;
      int x = 0;
      if (w >= 4) {
        if (bd == 8) {
          vec_uchar16 raw = load_unaligned_vec16(row - 3);
          vec_short8 v0 = (vec_short8)spu_shuffle(raw, z, pat_u8_lo);
          vec_short8 v1 = (vec_short8)spu_shuffle(raw, z, pat_u8_hi);
          for (; x + 16 <= w; x += 16) {
            vec_uchar16 rn = load_unaligned_vec16(row + x + 13);
            vec_short8 v2  = (vec_short8)spu_shuffle(rn, z, pat_u8_lo);
            vec_short8 v3  = (vec_short8)spu_shuffle(rn, z, pat_u8_hi);
            *(vec_short8 *)(void *)(dst_tmp + x)     = simd_qpel_h_8px(v0, v1, fh01, fh23, fh45, fh67, 0);
            *(vec_short8 *)(void *)(dst_tmp + x + 8) = simd_qpel_h_8px(v1, v2, fh01, fh23, fh45, fh67, 0);
            v0 = v2;
            v1 = v3;
          }
          if (x < w) {
            *(vec_short8 *)(void *)(dst_tmp + x) = simd_qpel_h_8px(v0, v1, fh01, fh23, fh45, fh67, 0);
            x += 8;
          }
        } else if (const_off) {
          const uint16_t *r16 = (const uint16_t *)(const void *)row;
#ifdef __SPU__
          const vec_uchar16 *vp = (const vec_uchar16 *)((uintptr_t)(r16 - 3) & ~(uintptr_t)15u);
          if (row_off16 == 0u) {
            vec_short8 v0 = (vec_short8)vp[0];
            if (mx == 2) {
              for (; x + 16 <= w; x += 16, vp += 2) {
                vec_short8 v1 = (vec_short8)vp[1];
                vec_short8 v2 = (vec_short8)vp[2];
                *(vec_short8 *)(void *)(dst_tmp + x)     = simd_qpel_h_sym_8px(v0, v1, fh01, fh23, rsh_s1);
                *(vec_short8 *)(void *)(dst_tmp + x + 8) = simd_qpel_h_sym_8px(v1, v2, fh01, fh23, rsh_s1);
                v0 = v2;
              }
              for (; x < w; x += 8, vp++) {
                vec_short8 v1 = (vec_short8)vp[1];
                *(vec_short8 *)(void *)(dst_tmp + x) = simd_qpel_h_sym_8px(v0, v1, fh01, fh23, rsh_s1);
                v0 = v1;
              }
            } else {
              for (; x + 16 <= w; x += 16, vp += 2) {
                vec_short8 v1 = (vec_short8)vp[1];
                vec_short8 v2 = (vec_short8)vp[2];
                *(vec_short8 *)(void *)(dst_tmp + x)     = simd_qpel_h_8px(v0, v1, fh01, fh23, fh45, fh67, rsh_s1);
                *(vec_short8 *)(void *)(dst_tmp + x + 8) = simd_qpel_h_8px(v1, v2, fh01, fh23, fh45, fh67, rsh_s1);
                v0 = v2;
              }
              for (; x < w; x += 8, vp++) {
                vec_short8 v1 = (vec_short8)vp[1];
                *(vec_short8 *)(void *)(dst_tmp + x) = simd_qpel_h_8px(v0, v1, fh01, fh23, fh45, fh67, rsh_s1);
                v0 = v1;
              }
            }
          } else {
            vec_uchar16 a0 = vp[0];
            vec_uchar16 a1 = vp[1];
            vec_short8 v0 = (vec_short8)spu_shuffle(a0, a1, row_pat);
            if (mx == 2) {
              for (; x + 16 <= w; x += 16, vp += 2) {
                vec_uchar16 a2 = vp[2];
                vec_uchar16 a3 = vp[3];
                vec_short8 v1 = (vec_short8)spu_shuffle(a1, a2, row_pat);
                vec_short8 v2 = (vec_short8)spu_shuffle(a2, a3, row_pat);
                *(vec_short8 *)(void *)(dst_tmp + x)     = simd_qpel_h_sym_8px(v0, v1, fh01, fh23, rsh_s1);
                *(vec_short8 *)(void *)(dst_tmp + x + 8) = simd_qpel_h_sym_8px(v1, v2, fh01, fh23, rsh_s1);
                v0 = v2;
                a1 = a3;
              }
              for (; x < w; x += 8, vp++) {
                vec_uchar16 a2 = vp[2];
                vec_short8 v1 = (vec_short8)spu_shuffle(a1, a2, row_pat);
                *(vec_short8 *)(void *)(dst_tmp + x) = simd_qpel_h_sym_8px(v0, v1, fh01, fh23, rsh_s1);
                v0 = v1;
                a1 = a2;
              }
            } else {
              for (; x + 16 <= w; x += 16, vp += 2) {
                vec_uchar16 a2 = vp[2];
                vec_uchar16 a3 = vp[3];
                vec_short8 v1 = (vec_short8)spu_shuffle(a1, a2, row_pat);
                vec_short8 v2 = (vec_short8)spu_shuffle(a2, a3, row_pat);
                *(vec_short8 *)(void *)(dst_tmp + x)     = simd_qpel_h_8px(v0, v1, fh01, fh23, fh45, fh67, rsh_s1);
                *(vec_short8 *)(void *)(dst_tmp + x + 8) = simd_qpel_h_8px(v1, v2, fh01, fh23, fh45, fh67, rsh_s1);
                v0 = v2;
                a1 = a3;
              }
              for (; x < w; x += 8, vp++) {
                vec_uchar16 a2 = vp[2];
                vec_short8 v1 = (vec_short8)spu_shuffle(a1, a2, row_pat);
                *(vec_short8 *)(void *)(dst_tmp + x) = simd_qpel_h_8px(v0, v1, fh01, fh23, fh45, fh67, rsh_s1);
                v0 = v1;
                a1 = a2;
              }
            }
          }
#else
          vec_short8 v0 = load_s16x8_pat(r16 - 3, row_off16, row_pat);
          for (; x + 16 <= w; x += 16) {
            vec_short8 v1 = load_s16x8_pat(r16 + x + 5,  row_off16, row_pat);
            vec_short8 v2 = load_s16x8_pat(r16 + x + 13, row_off16, row_pat);
            *(vec_short8 *)(void *)(dst_tmp + x)     = simd_qpel_h_8px(v0, v1, fh01, fh23, fh45, fh67, rsh_s1);
            *(vec_short8 *)(void *)(dst_tmp + x + 8) = simd_qpel_h_8px(v1, v2, fh01, fh23, fh45, fh67, rsh_s1);
            v0 = v2;
          }
          for (; x < w; x += 8) {
            vec_short8 v1 = load_s16x8_pat(r16 + x + 5, row_off16, row_pat);
            *(vec_short8 *)(void *)(dst_tmp + x) = simd_qpel_h_8px(v0, v1, fh01, fh23, fh45, fh67, rsh_s1);
            v0 = v1;
          }
#endif
        } else {
          const uint16_t *r16 = (const uint16_t *)(const void *)row;
          vec_short8 v0 = (vec_short8)load_unaligned_vec16(r16 - 3);
          for (; x < w; x += 8) {
            vec_short8 v1 = (vec_short8)load_unaligned_vec16(r16 + x + 5);
            *(vec_short8 *)(void *)(dst_tmp + x) = simd_qpel_h_8px(v0, v1, fh01, fh23, fh45, fh67, rsh_s1);
            v0 = v1;
          }
        }
      }
      for (; x < w; x++)
        dst_tmp[x] = (int16_t)mc_qpel_h_px(row + (ptrdiff_t)x * bpp, bd, fh);
      dst_tmp += 64;
    }
    return;
  }

  if (mx == 0) {
    int x = 0;
    const int const_str = ((src_str_b & 15u) == 0u);
    for (; x < w; x += 8) {
      const uint8_t *p = src_b + (ptrdiff_t)x * bpp - 3 * (ptrdiff_t)src_str_b;
      if (const_str) {
        const uint32_t off = (uint32_t)((uintptr_t)p & 15u);
        if (bd > 8 && off == 0u) {
          vec_short8 r0 = *(const vec_short8 *)(const void *)p; p += src_str_b;
          vec_short8 r1 = *(const vec_short8 *)(const void *)p; p += src_str_b;
          vec_short8 r2 = *(const vec_short8 *)(const void *)p; p += src_str_b;
          vec_short8 r3 = *(const vec_short8 *)(const void *)p; p += src_str_b;
          vec_short8 r4 = *(const vec_short8 *)(const void *)p; p += src_str_b;
          vec_short8 r5 = *(const vec_short8 *)(const void *)p; p += src_str_b;
          vec_short8 r6 = *(const vec_short8 *)(const void *)p; p += src_str_b;
          int16_t *dp = dst_tmp + x;
          int y = 0;
          if (my == 2) {
            for (; y + 2 <= h; y += 2, dp += 128, p += 2 * src_str_b) {
              vec_short8 r7 = *(const vec_short8 *)(const void *)p;
              vec_short8 r8 = *(const vec_short8 *)(const void *)(p + src_str_b);
              *(vec_short8 *)(void *)dp        = simd_qpel_v_sym_8px(r0, r1, r2, r3, r4, r5, r6, r7, fv01, fv23, rsh_s1);
              *(vec_short8 *)(void *)(dp + 64) = simd_qpel_v_sym_8px(r1, r2, r3, r4, r5, r6, r7, r8, fv01, fv23, rsh_s1);
              r0 = r2; r1 = r3; r2 = r4; r3 = r5; r4 = r6; r5 = r7; r6 = r8;
            }
            for (; y < h; y++, dp += 64, p += src_str_b) {
              vec_short8 r7 = *(const vec_short8 *)(const void *)p;
              *(vec_short8 *)(void *)dp = simd_qpel_v_sym_8px(r0, r1, r2, r3, r4, r5, r6, r7, fv01, fv23, rsh_s1);
              r0 = r1; r1 = r2; r2 = r3; r3 = r4; r4 = r5; r5 = r6; r6 = r7;
            }
          } else {
            for (; y + 2 <= h; y += 2, dp += 128, p += 2 * src_str_b) {
              vec_short8 r7 = *(const vec_short8 *)(const void *)p;
              vec_short8 r8 = *(const vec_short8 *)(const void *)(p + src_str_b);
              *(vec_short8 *)(void *)dp        = simd_qpel_v_8px(r0, r1, r2, r3, r4, r5, r6, r7,
                                                                 fv01, fv23, fv45, fv67, rsh_s1);
              *(vec_short8 *)(void *)(dp + 64) = simd_qpel_v_8px(r1, r2, r3, r4, r5, r6, r7, r8,
                                                                 fv01, fv23, fv45, fv67, rsh_s1);
              r0 = r2; r1 = r3; r2 = r4; r3 = r5; r4 = r6; r5 = r7; r6 = r8;
            }
            for (; y < h; y++, dp += 64, p += src_str_b) {
              vec_short8 r7 = *(const vec_short8 *)(const void *)p;
              *(vec_short8 *)(void *)dp = simd_qpel_v_8px(r0, r1, r2, r3, r4, r5, r6, r7,
                                                          fv01, fv23, fv45, fv67, rsh_s1);
              r0 = r1; r1 = r2; r2 = r3; r3 = r4; r4 = r5; r5 = r6; r6 = r7;
            }
          }
          continue;
        }
        const vec_uchar16 pat = make_unaligned_pat(off);
        vec_short8 r0 = load_row_s16x8_pat(p, bd, off, pat); p += src_str_b;
        vec_short8 r1 = load_row_s16x8_pat(p, bd, off, pat); p += src_str_b;
        vec_short8 r2 = load_row_s16x8_pat(p, bd, off, pat); p += src_str_b;
        vec_short8 r3 = load_row_s16x8_pat(p, bd, off, pat); p += src_str_b;
        vec_short8 r4 = load_row_s16x8_pat(p, bd, off, pat); p += src_str_b;
        vec_short8 r5 = load_row_s16x8_pat(p, bd, off, pat); p += src_str_b;
        vec_short8 r6 = load_row_s16x8_pat(p, bd, off, pat); p += src_str_b;
        int16_t *dp = dst_tmp + x;
        int y = 0;
        if (my == 2) {
          for (; y + 2 <= h; y += 2, dp += 128, p += 2 * src_str_b) {
            vec_short8 r7 = load_row_s16x8_pat(p, bd, off, pat);
            vec_short8 r8 = load_row_s16x8_pat(p + src_str_b, bd, off, pat);
            *(vec_short8 *)(void *)dp        = simd_qpel_v_sym_8px(r0, r1, r2, r3, r4, r5, r6, r7, fv01, fv23, rsh_s1);
            *(vec_short8 *)(void *)(dp + 64) = simd_qpel_v_sym_8px(r1, r2, r3, r4, r5, r6, r7, r8, fv01, fv23, rsh_s1);
            r0 = r2; r1 = r3; r2 = r4; r3 = r5; r4 = r6; r5 = r7; r6 = r8;
          }
          for (; y < h; y++, dp += 64, p += src_str_b) {
            vec_short8 r7 = load_row_s16x8_pat(p, bd, off, pat);
            *(vec_short8 *)(void *)dp = simd_qpel_v_sym_8px(r0, r1, r2, r3, r4, r5, r6, r7, fv01, fv23, rsh_s1);
            r0 = r1; r1 = r2; r2 = r3; r3 = r4; r4 = r5; r5 = r6; r6 = r7;
          }
        } else {
          for (; y + 2 <= h; y += 2, dp += 128, p += 2 * src_str_b) {
            vec_short8 r7 = load_row_s16x8_pat(p, bd, off, pat);
            vec_short8 r8 = load_row_s16x8_pat(p + src_str_b, bd, off, pat);
            *(vec_short8 *)(void *)dp        = simd_qpel_v_8px(r0, r1, r2, r3, r4, r5, r6, r7,
                                                               fv01, fv23, fv45, fv67, rsh_s1);
            *(vec_short8 *)(void *)(dp + 64) = simd_qpel_v_8px(r1, r2, r3, r4, r5, r6, r7, r8,
                                                               fv01, fv23, fv45, fv67, rsh_s1);
            r0 = r2; r1 = r3; r2 = r4; r3 = r5; r4 = r6; r5 = r7; r6 = r8;
          }
          for (; y < h; y++, dp += 64, p += src_str_b) {
            vec_short8 r7 = load_row_s16x8_pat(p, bd, off, pat);
            *(vec_short8 *)(void *)dp = simd_qpel_v_8px(r0, r1, r2, r3, r4, r5, r6, r7,
                                                        fv01, fv23, fv45, fv67, rsh_s1);
            r0 = r1; r1 = r2; r2 = r3; r3 = r4; r4 = r5; r5 = r6; r6 = r7;
          }
        }
      } else {
        vec_short8 r0 = load_row_s16x8(p, bd); p += src_str_b;
        vec_short8 r1 = load_row_s16x8(p, bd); p += src_str_b;
        vec_short8 r2 = load_row_s16x8(p, bd); p += src_str_b;
        vec_short8 r3 = load_row_s16x8(p, bd); p += src_str_b;
        vec_short8 r4 = load_row_s16x8(p, bd); p += src_str_b;
        vec_short8 r5 = load_row_s16x8(p, bd); p += src_str_b;
        vec_short8 r6 = load_row_s16x8(p, bd); p += src_str_b;
        int16_t *dp = dst_tmp + x;
        int y = 0;
        for (; y + 2 <= h; y += 2, dp += 128, p += 2 * src_str_b) {
          vec_short8 r7 = load_row_s16x8(p, bd);
          vec_short8 r8 = load_row_s16x8(p + src_str_b, bd);
          *(vec_short8 *)(void *)dp        = simd_qpel_v_8px(r0, r1, r2, r3, r4, r5, r6, r7,
                                                             fv01, fv23, fv45, fv67, rsh_s1);
          *(vec_short8 *)(void *)(dp + 64) = simd_qpel_v_8px(r1, r2, r3, r4, r5, r6, r7, r8,
                                                             fv01, fv23, fv45, fv67, rsh_s1);
          r0 = r2; r1 = r3; r2 = r4; r3 = r5; r4 = r6; r5 = r7; r6 = r8;
        }
        for (; y < h; y++, dp += 64, p += src_str_b) {
          vec_short8 r7 = load_row_s16x8(p, bd);
          *(vec_short8 *)(void *)dp = simd_qpel_v_8px(r0, r1, r2, r3, r4, r5, r6, r7,
                                                      fv01, fv23, fv45, fv67, rsh_s1);
          r0 = r1; r1 = r2; r2 = r3; r3 = r4; r4 = r5; r5 = r6; r6 = r7;
        }
      }
    }
    for (; x < w; x++) {
      const uint8_t *p = src_b + (ptrdiff_t)x * bpp;
      int16_t *dp = dst_tmp + x;
      for (int y = 0; y < h; y++, dp += 64, p += src_str_b)
        *dp = (int16_t)mc_qpel_v_px(p, sstr, bd, fv);
    }
    return;
  }

  /* HV two-pass (backward-safe if dst_tmp == hv_tmp) */
  const uint8_t *src_h = src_b - 3 * (ptrdiff_t)src_str_b;
  int16_t *tp = hv_tmp;
  const vec_uchar16 z = (vec_uchar16)spu_splats((int16_t)0);
  const int hv_const = (bd > 8 && (src_str_b & 15u) == 0u);
  const uint32_t hv_off16 = hv_const ? (uint32_t)(((uintptr_t)((const uint16_t *)(const void *)src_h - 3)) & 15u) : 0u;
  const vec_uchar16 hv_pat = make_unaligned_pat(hv_off16);
  for (int y = 0; y < h + 7; y++) {
    const uint8_t *row = src_h + (ptrdiff_t)y * src_str_b;
    int x = 0;
    if (w >= 4) {
      if (bd == 8) {
        vec_uchar16 raw = load_unaligned_vec16(row - 3);
        vec_short8 v0 = (vec_short8)spu_shuffle(raw, z, pat_u8_lo);
        vec_short8 v1 = (vec_short8)spu_shuffle(raw, z, pat_u8_hi);
        for (; x + 16 <= w; x += 16) {
          vec_uchar16 rn = load_unaligned_vec16(row + x + 13);
          vec_short8 v2  = (vec_short8)spu_shuffle(rn, z, pat_u8_lo);
          vec_short8 v3  = (vec_short8)spu_shuffle(rn, z, pat_u8_hi);
          *(vec_short8 *)(void *)(tp + x)     = simd_qpel_h_8px(v0, v1, fh01, fh23, fh45, fh67, 0);
          *(vec_short8 *)(void *)(tp + x + 8) = simd_qpel_h_8px(v1, v2, fh01, fh23, fh45, fh67, 0);
          v0 = v2;
          v1 = v3;
        }
        if (x < w) {
          *(vec_short8 *)(void *)(tp + x) = simd_qpel_h_8px(v0, v1, fh01, fh23, fh45, fh67, 0);
          x += 8;
        }
      } else if (hv_const) {
        const uint16_t *r16 = (const uint16_t *)(const void *)row;
#ifdef __SPU__
        const vec_uchar16 *vp = (const vec_uchar16 *)((uintptr_t)(r16 - 3) & ~(uintptr_t)15u);
        if (hv_off16 == 0u) {
          vec_short8 v0 = (vec_short8)vp[0];
          if (mx == 2) {
            for (; x + 16 <= w; x += 16, vp += 2) {
              vec_short8 v1 = (vec_short8)vp[1];
              vec_short8 v2 = (vec_short8)vp[2];
              *(vec_short8 *)(void *)(tp + x)     = simd_qpel_h_sym_8px(v0, v1, fh01, fh23, rsh_s1);
              *(vec_short8 *)(void *)(tp + x + 8) = simd_qpel_h_sym_8px(v1, v2, fh01, fh23, rsh_s1);
              v0 = v2;
            }
            for (; x < w; x += 8, vp++) {
              vec_short8 v1 = (vec_short8)vp[1];
              *(vec_short8 *)(void *)(tp + x) = simd_qpel_h_sym_8px(v0, v1, fh01, fh23, rsh_s1);
              v0 = v1;
            }
          } else {
            for (; x + 16 <= w; x += 16, vp += 2) {
              vec_short8 v1 = (vec_short8)vp[1];
              vec_short8 v2 = (vec_short8)vp[2];
              *(vec_short8 *)(void *)(tp + x)     = simd_qpel_h_8px(v0, v1, fh01, fh23, fh45, fh67, rsh_s1);
              *(vec_short8 *)(void *)(tp + x + 8) = simd_qpel_h_8px(v1, v2, fh01, fh23, fh45, fh67, rsh_s1);
              v0 = v2;
            }
            for (; x < w; x += 8, vp++) {
              vec_short8 v1 = (vec_short8)vp[1];
              *(vec_short8 *)(void *)(tp + x) = simd_qpel_h_8px(v0, v1, fh01, fh23, fh45, fh67, rsh_s1);
              v0 = v1;
            }
          }
        } else {
          vec_uchar16 a0 = vp[0];
          vec_uchar16 a1 = vp[1];
          vec_short8 v0 = (vec_short8)spu_shuffle(a0, a1, hv_pat);
          if (mx == 2) {
            for (; x + 16 <= w; x += 16, vp += 2) {
              vec_uchar16 a2 = vp[2];
              vec_uchar16 a3 = vp[3];
              vec_short8 v1 = (vec_short8)spu_shuffle(a1, a2, hv_pat);
              vec_short8 v2 = (vec_short8)spu_shuffle(a2, a3, hv_pat);
              *(vec_short8 *)(void *)(tp + x)     = simd_qpel_h_sym_8px(v0, v1, fh01, fh23, rsh_s1);
              *(vec_short8 *)(void *)(tp + x + 8) = simd_qpel_h_sym_8px(v1, v2, fh01, fh23, rsh_s1);
              v0 = v2;
              a1 = a3;
            }
            for (; x < w; x += 8, vp++) {
              vec_uchar16 a2 = vp[2];
              vec_short8 v1 = (vec_short8)spu_shuffle(a1, a2, hv_pat);
              *(vec_short8 *)(void *)(tp + x) = simd_qpel_h_sym_8px(v0, v1, fh01, fh23, rsh_s1);
              v0 = v1;
              a1 = a2;
            }
          } else {
            for (; x + 16 <= w; x += 16, vp += 2) {
              vec_uchar16 a2 = vp[2];
              vec_uchar16 a3 = vp[3];
              vec_short8 v1 = (vec_short8)spu_shuffle(a1, a2, hv_pat);
              vec_short8 v2 = (vec_short8)spu_shuffle(a2, a3, hv_pat);
              *(vec_short8 *)(void *)(tp + x)     = simd_qpel_h_8px(v0, v1, fh01, fh23, fh45, fh67, rsh_s1);
              *(vec_short8 *)(void *)(tp + x + 8) = simd_qpel_h_8px(v1, v2, fh01, fh23, fh45, fh67, rsh_s1);
              v0 = v2;
              a1 = a3;
            }
            for (; x < w; x += 8, vp++) {
              vec_uchar16 a2 = vp[2];
              vec_short8 v1 = (vec_short8)spu_shuffle(a1, a2, hv_pat);
              *(vec_short8 *)(void *)(tp + x) = simd_qpel_h_8px(v0, v1, fh01, fh23, fh45, fh67, rsh_s1);
              v0 = v1;
              a1 = a2;
            }
          }
        }
#else
        vec_short8 v0 = load_s16x8_pat(r16 - 3, hv_off16, hv_pat);
        for (; x + 16 <= w; x += 16) {
          vec_short8 v1 = load_s16x8_pat(r16 + x + 5,  hv_off16, hv_pat);
          vec_short8 v2 = load_s16x8_pat(r16 + x + 13, hv_off16, hv_pat);
          *(vec_short8 *)(void *)(tp + x)     = simd_qpel_h_8px(v0, v1, fh01, fh23, fh45, fh67, rsh_s1);
          *(vec_short8 *)(void *)(tp + x + 8) = simd_qpel_h_8px(v1, v2, fh01, fh23, fh45, fh67, rsh_s1);
          v0 = v2;
        }
        for (; x < w; x += 8) {
          vec_short8 v1 = load_s16x8_pat(r16 + x + 5, hv_off16, hv_pat);
          *(vec_short8 *)(void *)(tp + x) = simd_qpel_h_8px(v0, v1, fh01, fh23, fh45, fh67, rsh_s1);
          v0 = v1;
        }
#endif
      } else {
        const uint16_t *r16 = (const uint16_t *)(const void *)row;
        vec_short8 v0 = (vec_short8)load_unaligned_vec16(r16 - 3);
        for (; x < w; x += 8) {
          vec_short8 v1 = (vec_short8)load_unaligned_vec16(r16 + x + 5);
          *(vec_short8 *)(void *)(tp + x) = simd_qpel_h_8px(v0, v1, fh01, fh23, fh45, fh67, rsh_s1);
          v0 = v1;
        }
      }
    }
    for (; x < w; x++)
      tp[x] = (int16_t)mc_qpel_h_px(row + (ptrdiff_t)x * bpp, bd, fh);
    tp += 64;
  }
  const int16_t *vp = hv_tmp + 3 * 64;
  int xv = 0;
  for (; xv < w; xv += 8) {
    const int16_t *p = vp + xv - 192;
    vec_short8 r0 = *(const vec_short8 *)(const void *)p; p += 64;
    vec_short8 r1 = *(const vec_short8 *)(const void *)p; p += 64;
    vec_short8 r2 = *(const vec_short8 *)(const void *)p; p += 64;
    vec_short8 r3 = *(const vec_short8 *)(const void *)p; p += 64;
    vec_short8 r4 = *(const vec_short8 *)(const void *)p; p += 64;
    vec_short8 r5 = *(const vec_short8 *)(const void *)p; p += 64;
    vec_short8 r6 = *(const vec_short8 *)(const void *)p; p += 64;
    int16_t *dp = dst_tmp + xv;
    int y = 0;
    for (; y + 2 <= h; y += 2, dp += 128, p += 128) {
      vec_short8 r7 = *(const vec_short8 *)(const void *)p;
      vec_short8 r8 = *(const vec_short8 *)(const void *)(p + 64);
      *(vec_short8 *)(void *)dp        = simd_qpel_v_8px(r0, r1, r2, r3, r4, r5, r6, r7,
                                                         fv01, fv23, fv45, fv67, 6);
      *(vec_short8 *)(void *)(dp + 64) = simd_qpel_v_8px(r1, r2, r3, r4, r5, r6, r7, r8,
                                                         fv01, fv23, fv45, fv67, 6);
      r0 = r2; r1 = r3; r2 = r4; r3 = r5; r4 = r6; r5 = r7; r6 = r8;
    }
    for (; y < h; y++, dp += 64, p += 64) {
      vec_short8 r7 = *(const vec_short8 *)(const void *)p;
      *(vec_short8 *)(void *)dp = simd_qpel_v_8px(r0, r1, r2, r3, r4, r5, r6, r7,
                                                  fv01, fv23, fv45, fv67, 6);
      r0 = r1; r1 = r2; r2 = r3; r3 = r4; r4 = r5; r5 = r6; r6 = r7;
    }
  }
  for (; xv < w; xv++) {
    const int16_t *p = vp + xv;
    int16_t *dp = dst_tmp + xv;
    for (int y = 0; y < h; y++, dp += 64, p += 64) {
      int32_t sum = fv[0]*p[-192] + fv[1]*p[-128] + fv[2]*p[-64] + fv[3]*p[0] +
                    fv[4]*p[  64] + fv[5]*p[ 128] + fv[6]*p[192] + fv[7]*p[256];
      *dp = (int16_t)(sum >> 6);
    }
  }
}

static void __attribute__((optimize("O2"))) mc_filter_epel_raw(int16_t *dst_tmp, const uint8_t *src_b, uint32_t src_str_b,
                               int bd, int mx, int my, int w, int h)
{
  const int bpp = (bd > 8) ? 2 : 1;
  const ptrdiff_t sstr = (ptrdiff_t)src_str_b / bpp;
  const int8_t *fh = spu_epel_filters[mx];
  const int8_t *fv = spu_epel_filters[my];
  const int rsh_s1 = (bd > 8) ? (bd - 8) : 0;
  int16_t *hv_tmp = (int16_t *)(void *)(hevc_spu_ls_pix + OFF_MC_TMP);
  const vec_short8 fh01 = spu_epel_vec[mx][0];
  const vec_short8 fh23 = spu_epel_vec[mx][1];
  const vec_short8 fv01 = spu_epel_vec[my][0];
  const vec_short8 fv23 = spu_epel_vec[my][1];

  if (mx == 0 && my == 0) {
    mc_copy_shift(dst_tmp, src_b, src_str_b, bd, w, h);
    return;
  }

  if (my == 0) {
    const int const_off = (bd > 8 && (src_str_b & 15u) == 0u && w >= 4);
    const uint32_t row_off16 = const_off ? (uint32_t)(((uintptr_t)((const uint16_t *)(const void *)src_b - 1)) & 15u) : 0u;
    const vec_uchar16 row_pat = make_unaligned_pat(row_off16);
    for (int y = 0; y < h; y++) {
      const uint8_t *row = src_b + (ptrdiff_t)y * src_str_b;
      int x = 0;
      if (x + 4 <= w) {
        if (bd == 8) {
          vec_uchar16 z = (vec_uchar16)spu_splats((int16_t)0);
          for (; x + 8 <= w; x += 8) {
            vec_uchar16 raw = load_unaligned_vec16(row + x - 1);
            vec_short8 v0 = (vec_short8)spu_shuffle(raw, z, pat_u8_lo);
            vec_short8 v1 = (vec_short8)spu_shuffle(raw, z, pat_u8_hi);
            *(vec_short8 *)(void *)(dst_tmp + x) = simd_epel_h_8px(v0, v1, fh01, fh23, 0);
          }
          if (x + 4 <= w) {
            vec_uchar16 raw = load_unaligned_vec16(row + x - 1);
            vec_short8 v0 = (vec_short8)spu_shuffle(raw, z, pat_u8_lo);
            *(vec_short8 *)(void *)(dst_tmp + x) = simd_epel_h_8px(v0, v0, fh01, fh23, 0);
            x += 4;
          }
        } else {
          const uint16_t *r16 = (const uint16_t *)(const void *)row;
          if (w >= 4) {
            if (const_off) {
#ifdef __SPU__
              const vec_uchar16 *vp = (const vec_uchar16 *)((uintptr_t)(r16 - 1) & ~(uintptr_t)15u);
              if (row_off16 == 0u) {
                vec_short8 v0 = (vec_short8)vp[0];
                for (; x < w; x += 8, vp++) {
                  vec_short8 v1 = (vec_short8)vp[1];
                  *(vec_short8 *)(void *)(dst_tmp + x) = simd_epel_h_8px(v0, v1, fh01, fh23, rsh_s1);
                  v0 = v1;
                }
              } else {
                vec_uchar16 a0 = vp[0];
                vec_uchar16 a1 = vp[1];
                vec_short8 v0 = (vec_short8)spu_shuffle(a0, a1, row_pat);
                for (; x < w; x += 8, vp++) {
                  vec_uchar16 a2 = vp[2];
                  vec_short8 v1 = (vec_short8)spu_shuffle(a1, a2, row_pat);
                  *(vec_short8 *)(void *)(dst_tmp + x) = simd_epel_h_8px(v0, v1, fh01, fh23, rsh_s1);
                  v0 = v1;
                  a1 = a2;
                }
              }
#else
              vec_short8 v0 = load_s16x8_pat(r16 - 1, row_off16, row_pat);
              for (; x < w; x += 8) {
                vec_short8 v1 = load_s16x8_pat(r16 + x + 7, row_off16, row_pat);
                *(vec_short8 *)(void *)(dst_tmp + x) = simd_epel_h_8px(v0, v1, fh01, fh23, rsh_s1);
                v0 = v1;
              }
#endif
            } else {
              vec_short8 v0 = (vec_short8)load_unaligned_vec16(r16 - 1);
              for (; x < w; x += 8) {
                vec_short8 v1 = (vec_short8)load_unaligned_vec16(r16 + x + 7);
                *(vec_short8 *)(void *)(dst_tmp + x) = simd_epel_h_8px(v0, v1, fh01, fh23, rsh_s1);
                v0 = v1;
              }
            }
          }
          if (x + 4 <= w) {
            vec_short8 v0 = (vec_short8)load_unaligned_vec16(r16 + x - 1);
            *(vec_short8 *)(void *)(dst_tmp + x) = simd_epel_h_8px(v0, v0, fh01, fh23, rsh_s1);
            x += 4;
          }
        }
      }
      for (; x < w; x++)
        dst_tmp[x] = (int16_t)mc_epel_h_px(row + (ptrdiff_t)x * bpp, bd, fh);
      dst_tmp += 64;
    }
    return;
  }

  if (mx == 0) {
    int x = 0;
    const int const_str = ((src_str_b & 15u) == 0u);
    for (; x < w; x += 8) {
      if (x + 4 > w) break;
      const uint8_t *p = src_b + (ptrdiff_t)x * bpp - (ptrdiff_t)src_str_b;
      if (const_str) {
        const uint32_t off = (uint32_t)((uintptr_t)p & 15u);
        const vec_uchar16 pat = make_unaligned_pat(off);
        vec_short8 r0 = load_row_s16x8_pat(p, bd, off, pat); p += src_str_b;
        vec_short8 r1 = load_row_s16x8_pat(p, bd, off, pat); p += src_str_b;
        vec_short8 r2 = load_row_s16x8_pat(p, bd, off, pat); p += src_str_b;
        int16_t *dp = dst_tmp + x;
        for (int y = 0; y < h; y++, dp += 64, p += src_str_b) {
          vec_short8 r3 = load_row_s16x8_pat(p, bd, off, pat);
          *(vec_short8 *)(void *)dp = simd_epel_v_8px(r0, r1, r2, r3, fv01, fv23, rsh_s1);
          r0 = r1; r1 = r2; r2 = r3;
        }
      } else {
        vec_short8 r0 = load_row_s16x8(p, bd); p += src_str_b;
        vec_short8 r1 = load_row_s16x8(p, bd); p += src_str_b;
        vec_short8 r2 = load_row_s16x8(p, bd); p += src_str_b;
        int16_t *dp = dst_tmp + x;
        for (int y = 0; y < h; y++, dp += 64, p += src_str_b) {
          vec_short8 r3 = load_row_s16x8(p, bd);
          *(vec_short8 *)(void *)dp = simd_epel_v_8px(r0, r1, r2, r3, fv01, fv23, rsh_s1);
          r0 = r1; r1 = r2; r2 = r3;
        }
      }
      if (x + 8 > w) { x += 4; break; }
    }
    for (; x < w; x++) {
      const uint8_t *p = src_b + (ptrdiff_t)x * bpp;
      int16_t *dp = dst_tmp + x;
      for (int y = 0; y < h; y++, dp += 64, p += src_str_b)
        *dp = (int16_t)mc_epel_v_px(p, sstr, bd, fv);
    }
    return;
  }

  /* HV two-pass (backward-safe if dst_tmp == hv_tmp) */
  const uint8_t *src_h = src_b - (ptrdiff_t)src_str_b;
  const int hv_const = (bd > 8 && (src_str_b & 15u) == 0u && w >= 4);
  const uint32_t hv_off16 = hv_const ? (uint32_t)(((uintptr_t)((const uint16_t *)(const void *)src_h - 1)) & 15u) : 0u;
  const vec_uchar16 hv_pat = make_unaligned_pat(hv_off16);
  int16_t *tp = hv_tmp;
  for (int y = 0; y < h + 3; y++) {
    const uint8_t *row = src_h + (ptrdiff_t)y * src_str_b;
    int x = 0;
    if (x + 4 <= w) {
      if (bd == 8) {
        vec_uchar16 z = (vec_uchar16)spu_splats((int16_t)0);
        for (; x + 8 <= w; x += 8) {
          vec_uchar16 raw = load_unaligned_vec16(row + x - 1);
          vec_short8 v0 = (vec_short8)spu_shuffle(raw, z, pat_u8_lo);
          vec_short8 v1 = (vec_short8)spu_shuffle(raw, z, pat_u8_hi);
          *(vec_short8 *)(void *)(tp + x) = simd_epel_h_8px(v0, v1, fh01, fh23, 0);
        }
        if (x + 4 <= w) {
          vec_uchar16 raw = load_unaligned_vec16(row + x - 1);
          vec_short8 v0 = (vec_short8)spu_shuffle(raw, z, pat_u8_lo);
          *(vec_short8 *)(void *)(tp + x) = simd_epel_h_8px(v0, v0, fh01, fh23, 0);
          x += 4;
        }
      } else {
        const uint16_t *r16 = (const uint16_t *)(const void *)row;
        if (w >= 4) {
          if (hv_const) {
#ifdef __SPU__
            const vec_uchar16 *vp = (const vec_uchar16 *)((uintptr_t)(r16 - 1) & ~(uintptr_t)15u);
            if (hv_off16 == 0u) {
              vec_short8 v0 = (vec_short8)vp[0];
              for (; x < w; x += 8, vp++) {
                vec_short8 v1 = (vec_short8)vp[1];
                *(vec_short8 *)(void *)(tp + x) = simd_epel_h_8px(v0, v1, fh01, fh23, rsh_s1);
                v0 = v1;
              }
            } else {
              vec_uchar16 a0 = vp[0];
              vec_uchar16 a1 = vp[1];
              vec_short8 v0 = (vec_short8)spu_shuffle(a0, a1, hv_pat);
              for (; x < w; x += 8, vp++) {
                vec_uchar16 a2 = vp[2];
                vec_short8 v1 = (vec_short8)spu_shuffle(a1, a2, hv_pat);
                *(vec_short8 *)(void *)(tp + x) = simd_epel_h_8px(v0, v1, fh01, fh23, rsh_s1);
                v0 = v1;
                a1 = a2;
              }
            }
#else
            vec_short8 v0 = load_s16x8_pat(r16 - 1, hv_off16, hv_pat);
            for (; x < w; x += 8) {
              vec_short8 v1 = load_s16x8_pat(r16 + x + 7, hv_off16, hv_pat);
              *(vec_short8 *)(void *)(tp + x) = simd_epel_h_8px(v0, v1, fh01, fh23, rsh_s1);
              v0 = v1;
            }
#endif
          } else {
            vec_short8 v0 = (vec_short8)load_unaligned_vec16(r16 - 1);
            for (; x < w; x += 8) {
              vec_short8 v1 = (vec_short8)load_unaligned_vec16(r16 + x + 7);
              *(vec_short8 *)(void *)(tp + x) = simd_epel_h_8px(v0, v1, fh01, fh23, rsh_s1);
              v0 = v1;
            }
          }
        }
        if (x + 4 <= w) {
          vec_short8 v0 = (vec_short8)load_unaligned_vec16(r16 + x - 1);
          *(vec_short8 *)(void *)(tp + x) = simd_epel_h_8px(v0, v0, fh01, fh23, rsh_s1);
          x += 4;
        }
      }
    }
    for (; x < w; x++)
      tp[x] = (int16_t)mc_epel_h_px(row + (ptrdiff_t)x * bpp, bd, fh);
    tp += 64;
  }
  const int16_t *vp = hv_tmp + 64;
  int xv = 0;
  for (; xv < w; xv += 8) {
    if (xv + 4 > w) break;
    const int16_t *p = vp + xv - 64;
    vec_short8 r0 = *(const vec_short8 *)(const void *)p; p += 64;
    vec_short8 r1 = *(const vec_short8 *)(const void *)p; p += 64;
    vec_short8 r2 = *(const vec_short8 *)(const void *)p; p += 64;
    int16_t *dp = dst_tmp + xv;
    for (int y = 0; y < h; y++, dp += 64, p += 64) {
      vec_short8 r3 = *(const vec_short8 *)(const void *)p;
      *(vec_short8 *)(void *)dp = simd_epel_v_8px(r0, r1, r2, r3, fv01, fv23, 6);
      r0 = r1; r1 = r2; r2 = r3;
    }
    if (xv + 8 > w) { xv += 4; break; }
  }
  for (; xv < w; xv++) {
    const int16_t *p = vp + xv;
    int16_t *dp = dst_tmp + xv;
    for (int y = 0; y < h; y++, dp += 64, p += 64) {
      int32_t sum = fv[0]*p[-64] + fv[1]*p[0] + fv[2]*p[64] + fv[3]*p[128];
      *dp = (int16_t)(sum >> 6);
    }
  }
}

static inline void store_u16x8_safe(uint16_t *dp, uint16_t *ctb_base, vec_short8 v)
{
  const uintptr_t addr = (uintptr_t)dp;
  if ((addr & 15u) == 0u) {
    *(vec_short8 *)(void *)dp = v;
  } else if ((addr & 15u) == 8u && addr >= (uintptr_t)ctb_base + 8u) {
    static const vec_uchar16 pat_rmw_lo = { 0, 1, 2, 3, 4, 5, 6, 7, 16, 17, 18, 19, 20, 21, 22, 23 };
    static const vec_uchar16 pat_rmw_hi = { 8, 9, 10, 11, 12, 13, 14, 15, 24, 25, 26, 27, 28, 29, 30, 31 };
    vec_short8 q0 = *(vec_short8 *)(void *)(dp - 4);
    vec_short8 q1 = *(vec_short8 *)(void *)(dp + 4);
    *(vec_short8 *)(void *)(dp - 4) = spu_shuffle(q0, v, pat_rmw_lo);
    *(vec_short8 *)(void *)(dp + 4) = spu_shuffle(v, q1, pat_rmw_hi);
  } else {
    int16_t t[8] __attribute__((aligned(16)));
    *(vec_short8 *)(void *)t = v;
    memcpy(dp, t, 16);
  }
}

static inline void wait_ctb_put(int *put_pending)
{
  if (*put_pending) {
    spu_dma_wait(4);
    *put_pending = 0;
  }
}

static inline void store_u16x8_rmw8(uint16_t *dp, vec_short8 v)
{
  static const vec_uchar16 pat_rmw_lo = { 0, 1, 2, 3, 4, 5, 6, 7, 16, 17, 18, 19, 20, 21, 22, 23 };
  static const vec_uchar16 pat_rmw_hi = { 8, 9, 10, 11, 12, 13, 14, 15, 24, 25, 26, 27, 28, 29, 30, 31 };
  vec_short8 q0 = *(vec_short8 *)(void *)(dp - 4);
  vec_short8 q1 = *(vec_short8 *)(void *)(dp + 4);
  *(vec_short8 *)(void *)(dp - 4) = spu_shuffle(q0, v, pat_rmw_lo);
  *(vec_short8 *)(void *)(dp + 4) = spu_shuffle(v, q1, pat_rmw_hi);
}

typedef struct {
  ref_fetch_state_t st0, st1;
  int plane;
  int local_x, local_y, w, h;
  int mx0, my0, mx1, my1;
  int is_l1, ref_slot, ref_idx;
} mc_plane_fetch_t;

static void mc_plane_start(mc_plane_fetch_t *pf,
                           const hevc_spu_recon_hdr_t *hdr,
                           const hevc_spu_job_t *job,
                           int plane, int pw, int ph,
                           int ctb_x0, int ctb_y0,
                           int local_x, int local_y, int w, int h,
                           const hevc_rec_inter_t *rec,
                           uint8_t *buf0, uint32_t max_str, mfc_list_element_t *lst0, uint32_t tag0, uint8_t *scr0,
                           uint8_t *buf1, mfc_list_element_t *lst1, uint32_t tag1, uint8_t *scr1)
{
  const int bd = (int)job->bit_depth;
  const int pred_flag = rec->flags & 3;
  const int abs_x = (plane == 0) ? (ctb_x0 + local_x) : ((ctb_x0 >> 1) + local_x);
  const int abs_y = (plane == 0) ? (ctb_y0 + local_y) : ((ctb_y0 >> 1) + local_y);
  const int ext_b = (plane == 0) ? 3 : 1;
  const int ext_a = (plane == 0) ? 4 : 2;

  pf->plane   = plane;
  pf->local_x = local_x;
  pf->local_y = local_y;
  pf->w       = w;
  pf->h       = h;

  if (pred_flag == 1 || pred_flag == 2) {
    const int is_l1    = (pred_flag == 2);
    const int ref_slot = is_l1 ? rec->ref1 : rec->ref0;
    const int ref_idx  = is_l1 ? rec->ref_idx1 : rec->ref_idx0;
    const int mvx = is_l1 ? rec->mv1x : rec->mv0x;
    const int mvy = is_l1 ? rec->mv1y : rec->mv0y;
    const int mx = (plane == 0) ? (mvx & 3) : (mvx & 7);
    const int my = (plane == 0) ? (mvy & 3) : (mvy & 7);
    const int x_off = abs_x + (mvx >> (plane == 0 ? 2 : 3));
    const int y_off = abs_y + (mvy >> (plane == 0 ? 2 : 3));
    pf->is_l1    = is_l1;
    pf->ref_slot = ref_slot;
    pf->ref_idx  = ref_idx;
    pf->mx0      = mx;
    pf->my0      = my;
    fetch_ref_window_start(&pf->st0, buf0, max_str, lst0, tag0, scr0,
                           hdr->ref_ea[ref_slot][plane], hdr->ref_ls[ref_slot][plane],
                           pw, ph, bd, x_off, y_off, w, h,
                           mx ? ext_b : 0, mx ? ext_a : 0,
                           my ? ext_b : 0, my ? ext_a : 0);
  } else {
    const int mx0 = (plane == 0) ? (rec->mv0x & 3) : (rec->mv0x & 7);
    const int my0 = (plane == 0) ? (rec->mv0y & 3) : (rec->mv0y & 7);
    const int x_off0 = abs_x + (rec->mv0x >> (plane == 0 ? 2 : 3));
    const int y_off0 = abs_y + (rec->mv0y >> (plane == 0 ? 2 : 3));
    const int mx1 = (plane == 0) ? (rec->mv1x & 3) : (rec->mv1x & 7);
    const int my1 = (plane == 0) ? (rec->mv1y & 3) : (rec->mv1y & 7);
    const int x_off1 = abs_x + (rec->mv1x >> (plane == 0 ? 2 : 3));
    const int y_off1 = abs_y + (rec->mv1y >> (plane == 0 ? 2 : 3));
    pf->mx0 = mx0;
    pf->my0 = my0;
    pf->mx1 = mx1;
    pf->my1 = my1;
    fetch_ref_window_start(&pf->st0, buf0, max_str, lst0, tag0, scr0,
                           hdr->ref_ea[rec->ref0][plane], hdr->ref_ls[rec->ref0][plane],
                           pw, ph, bd, x_off0, y_off0, w, h,
                           mx0 ? ext_b : 0, mx0 ? ext_a : 0,
                           my0 ? ext_b : 0, my0 ? ext_a : 0);
    fetch_ref_window_start(&pf->st1, buf1, max_str, lst1, tag1, scr1,
                           hdr->ref_ea[rec->ref1][plane], hdr->ref_ls[rec->ref1][plane],
                           pw, ph, bd, x_off1, y_off1, w, h,
                           mx1 ? ext_b : 0, mx1 ? ext_a : 0,
                           my1 ? ext_b : 0, my1 ? ext_a : 0);
  }
}

static void __attribute__((optimize("O3"))) mc_plane_finish(uint8_t *ctb_dst, int dst_stride_px,
                            const hevc_spu_recon_hdr_t *hdr,
                            const hevc_spu_job_t *job,
                            const hevc_rec_inter_t *rec,
                            mc_plane_fetch_t *pf, int *put_pending)
{
  const int bd = (int)job->bit_depth;
  const int bpp = (bd > 8) ? 2 : 1;
  const int max_pix = (1 << bd) - 1;
  const int pred_flag = rec->flags & 3;
  const int wflag = (rec->flags >> 2) & 1;
  const int plane = pf->plane;
  const int local_x = pf->local_x;
  const int local_y = pf->local_y;
  const int w = pf->w;
  const int h = pf->h;
  const int16_t *src2_buf = (const int16_t *)(const void *)(hevc_spu_ls_pix + OFF_MC_SRC2);
  int16_t *tmp_pred = (int16_t *)(void *)(hevc_spu_ls_pix + OFF_MC_SRC2);
  const hevc_spu_slice_wp_t *wp = &hdr->wp[rec->slice_idx];

  /* Wait/compute L0 or single-list directly */
  if (pred_flag == 1 || pred_flag == 2) {
    const int is_l1    = pf->is_l1;
    const int ref_idx  = pf->ref_idx;
    const int mx = pf->mx0;
    const int my = pf->my0;
    uint32_t ref_str_b = 0;
    const uint8_t *ref_p = fetch_ref_window_finish(&pf->st0, &ref_str_b);

    /* Fast integer unweighted pel copy */
    if (mx == 0 && my == 0 && !wflag) {
      wait_ctb_put(put_pending);
      if (bpp == 2 && w >= 8) {
        uint16_t *dp0 = (uint16_t *)(void *)ctb_dst + (ptrdiff_t)local_y * dst_stride_px + local_x;
        const uint32_t soff = (uint32_t)((uintptr_t)ref_p & 15u);
        const vec_uchar16 spat = make_unaligned_pat(soff);
        uint16_t *ctb16 = (uint16_t *)(void *)ctb_dst;
        for (int y = 0; y < h; y++) {
          const uint16_t *sp = (const uint16_t *)(const void *)(ref_p + (ptrdiff_t)y * ref_str_b);
          uint16_t *dp = dp0 + (ptrdiff_t)y * dst_stride_px;
          int x = 0;
          for (; x + 8 <= w; x += 8) {
            vec_short8 v = load_s16x8_pat(sp + x, soff, spat);
            store_u16x8_safe(dp + x, ctb16, v);
          }
          for (; x < w; x++)
            dp[x] = sp[x];
        }
      } else {
        for (int y = 0; y < h; y++) {
          uint8_t *dp = ctb_dst + ((ptrdiff_t)(local_y + y) * dst_stride_px + local_x) * bpp;
          const uint8_t *sp = ref_p + (ptrdiff_t)y * ref_str_b;
          memcpy(dp, sp, (size_t)w * (size_t)bpp);
        }
      }
      return;
    }

    if (plane == 0)
      mc_filter_qpel_raw(tmp_pred, ref_p, ref_str_b, bd, mx, my, w, h);
    else
      mc_filter_epel_raw(tmp_pred, ref_p, ref_str_b, bd, mx, my, w, h);

    wait_ctb_put(put_pending);

    if (!wflag && bd == 8) {
      const vec_short8 v_add16 = spu_splats((int16_t)32);
      const vec_short8 v_z16   = spu_splats((int16_t)0);
      const vec_short8 v_m16   = spu_splats((int16_t)255);
      for (int y = 0; y < h; y++) {
        const int16_t *sp = tmp_pred + y * 64;
        uint8_t *dp = ctb_dst + (ptrdiff_t)(local_y + y) * dst_stride_px + local_x;
        int x = 0;
        if (x + 16 <= w && (((uintptr_t)dp) & 15u) == 0u) {
          for (; x + 16 <= w; x += 16) {
            vec_short8 s0 = spu_rlmaska(spu_add(*(const vec_short8 *)(const void *)(sp + x), v_add16), -6);
            vec_short8 s1 = spu_rlmaska(spu_add(*(const vec_short8 *)(const void *)(sp + x + 8), v_add16), -6);
            s0 = spu_sel(spu_sel(s0, v_z16, spu_cmpgt(v_z16, s0)), v_m16, spu_cmpgt(s0, v_m16));
            s1 = spu_sel(spu_sel(s1, v_z16, spu_cmpgt(v_z16, s1)), v_m16, spu_cmpgt(s1, v_m16));
            *(vec_uchar16 *)(void *)(dp + x) = spu_shuffle((vec_uchar16)s0, (vec_uchar16)s1, pat_pack_u8_2);
          }
        }
        for (; x + 8 <= w; x += 8) {
          vec_short8 s0 = spu_rlmaska(spu_add(*(const vec_short8 *)(const void *)(sp + x), v_add16), -6);
          s0 = spu_sel(spu_sel(s0, v_z16, spu_cmpgt(v_z16, s0)), v_m16, spu_cmpgt(s0, v_m16));
          vec_uchar16 pk = spu_shuffle((vec_uchar16)s0, (vec_uchar16)s0, pat_pack_u8_2);
          memcpy(dp + x, &pk, 8);
        }
        for (; x < w; x++)
          dp[x] = (uint8_t)clamp_i32((((int32_t)sp[x] + 32) >> 6), 0, 255);
      }
      return;
    }

    if (!wflag && bd > 8 && bd <= 10) {
      const int sh = 14 - bd;
      const vec_short8 v_add16 = spu_splats((int16_t)(1 << (sh - 1)));
      const vec_short8 v_z16   = spu_splats((int16_t)0);
      const vec_short8 v_m16   = spu_splats((int16_t)max_pix);
      const int off_i = 1 << (sh - 1);
      uint16_t *dp0 = (uint16_t *)(void *)ctb_dst + (ptrdiff_t)local_y * dst_stride_px + local_x;
      const uint32_t align_type = ((((uint32_t)dst_stride_px * 2u) & 15u) == 0u && w >= 8)
        ? ((((uintptr_t)dp0 & 15u) == 0u) ? 0u : ((((uintptr_t)dp0 & 15u) == 8u && (uintptr_t)dp0 >= (uintptr_t)ctb_dst + 8u) ? 1u : 2u))
        : 2u;
      for (int y = 0; y < h; y++) {
        const int16_t *sp = tmp_pred + y * 64;
        uint16_t *dp = dp0 + (ptrdiff_t)y * dst_stride_px;
        int x = 0;
        if (align_type == 0u) {
          for (; x + 8 <= w; x += 8) {
            vec_short8 s0 = spu_rlmaska(spu_add(*(const vec_short8 *)(const void *)(sp + x), v_add16), -sh);
            s0 = spu_sel(spu_sel(s0, v_z16, spu_cmpgt(v_z16, s0)), v_m16, spu_cmpgt(s0, v_m16));
            *(vec_short8 *)(void *)(dp + x) = s0;
          }
        } else if (align_type == 1u) {
          for (; x + 8 <= w; x += 8) {
            vec_short8 s0 = spu_rlmaska(spu_add(*(const vec_short8 *)(const void *)(sp + x), v_add16), -sh);
            s0 = spu_sel(spu_sel(s0, v_z16, spu_cmpgt(v_z16, s0)), v_m16, spu_cmpgt(s0, v_m16));
            store_u16x8_rmw8(dp + x, s0);
          }
        } else {
          for (; x + 8 <= w; x += 8) {
            vec_short8 s0 = spu_rlmaska(spu_add(*(const vec_short8 *)(const void *)(sp + x), v_add16), -sh);
            s0 = spu_sel(spu_sel(s0, v_z16, spu_cmpgt(v_z16, s0)), v_m16, spu_cmpgt(s0, v_m16));
            store_u16x8_safe(dp + x, (uint16_t *)(void *)ctb_dst, s0);
          }
        }
        if (x + 4 <= w) {
          vec_short8 s0 = spu_rlmaska(spu_add(*(const vec_short8 *)(const void *)(sp + x), v_add16), -sh);
          s0 = spu_sel(spu_sel(s0, v_z16, spu_cmpgt(v_z16, s0)), v_m16, spu_cmpgt(s0, v_m16));
          memcpy(dp + x, &s0, 8);
          x += 4;
        }
        for (; x < w; x++)
          dp[x] = (uint16_t)clamp_i32((((int32_t)sp[x] + off_i) >> sh), 0, max_pix);
      }
      return;
    }

    const int denom = (plane == 0) ? wp->luma_log2_denom : wp->chroma_log2_denom;
    const int wx = wflag ? ((plane == 0) ? wp->luma_weight[is_l1][ref_idx]
                                         : wp->chroma_weight[is_l1][ref_idx][plane - 1]) : 1;
    const int ox = wflag ? (((plane == 0) ? wp->luma_offset[is_l1][ref_idx]
                                          : wp->chroma_offset[is_l1][ref_idx][plane - 1]) * (1 << (bd - 8))) : 0;
    const int sh = (wflag ? denom : 0) + 14 - bd;
    const int off = (1 << (sh - 1)) + ox * (1 << sh);
    const vec_short8 v_wx = spu_splats((int16_t)wx);
    const vec_int4 v_off32 = spu_splats((int32_t)off);
    const vec_int4 v_z32 = spu_splats((int32_t)0);
    const vec_int4 v_m32 = spu_splats((int32_t)max_pix);

    for (int y = 0; y < h; y++) {
      const int16_t *sp = tmp_pred + y * 64;
      if (bd == 8) {
        uint8_t *dp = ctb_dst + (ptrdiff_t)(local_y + y) * dst_stride_px + local_x;
        int x = 0;
        if (x + 16 <= w && (((uintptr_t)dp) & 15u) == 0u) {
          for (; x + 16 <= w; x += 16) {
            vec_short8 s0 = *(const vec_short8 *)(const void *)(sp + x);
            vec_int4 ae0 = spu_rlmaska(spu_mhhadd(s0, v_wx, v_off32), -sh);
            vec_int4 ao0 = spu_rlmaska(spu_madd(s0,   v_wx, v_off32), -sh);
            ae0 = spu_sel(spu_sel(ae0, v_z32, spu_cmpgt(v_z32, ae0)), v_m32, spu_cmpgt(ae0, v_m32));
            ao0 = spu_sel(spu_sel(ao0, v_z32, spu_cmpgt(v_z32, ao0)), v_m32, spu_cmpgt(ao0, v_m32));
            vec_short8 r0 = (vec_short8)spu_shuffle((vec_uchar16)ae0, (vec_uchar16)ao0, pat_pack_eo);
            vec_short8 s1 = *(const vec_short8 *)(const void *)(sp + x + 8);
            vec_int4 ae1 = spu_rlmaska(spu_mhhadd(s1, v_wx, v_off32), -sh);
            vec_int4 ao1 = spu_rlmaska(spu_madd(s1,   v_wx, v_off32), -sh);
            ae1 = spu_sel(spu_sel(ae1, v_z32, spu_cmpgt(v_z32, ae1)), v_m32, spu_cmpgt(ae1, v_m32));
            ao1 = spu_sel(spu_sel(ao1, v_z32, spu_cmpgt(v_z32, ao1)), v_m32, spu_cmpgt(ao1, v_m32));
            vec_short8 r1 = (vec_short8)spu_shuffle((vec_uchar16)ae1, (vec_uchar16)ao1, pat_pack_eo);
            *(vec_uchar16 *)(void *)(dp + x) = spu_shuffle((vec_uchar16)r0, (vec_uchar16)r1, pat_pack_u8_2);
          }
        }
        for (; x + 8 <= w; x += 8) {
          vec_short8 s0 = *(const vec_short8 *)(const void *)(sp + x);
          vec_int4 ae = spu_rlmaska(spu_mhhadd(s0, v_wx, v_off32), -sh);
          vec_int4 ao = spu_rlmaska(spu_madd(s0,   v_wx, v_off32), -sh);
          ae = spu_sel(spu_sel(ae, v_z32, spu_cmpgt(v_z32, ae)), v_m32, spu_cmpgt(ae, v_m32));
          ao = spu_sel(spu_sel(ao, v_z32, spu_cmpgt(v_z32, ao)), v_m32, spu_cmpgt(ao, v_m32));
          vec_short8 r = (vec_short8)spu_shuffle((vec_uchar16)ae, (vec_uchar16)ao, pat_pack_eo);
          vec_uchar16 pk = spu_shuffle((vec_uchar16)r, (vec_uchar16)r, pat_pack_u8_2);
          memcpy(dp + x, &pk, 8);
        }
        for (; x < w; x++)
          dp[x] = (uint8_t)clamp_i32((((int32_t)sp[x] * wx + off) >> sh), 0, 255);
      } else {
        uint16_t *dp = (uint16_t *)(void *)ctb_dst + (ptrdiff_t)(local_y + y) * dst_stride_px + local_x;
        int x = 0;
        for (; x + 8 <= w; x += 8) {
          vec_short8 s0 = *(const vec_short8 *)(const void *)(sp + x);
          vec_int4 ae = spu_rlmaska(spu_mhhadd(s0, v_wx, v_off32), -sh);
          vec_int4 ao = spu_rlmaska(spu_madd(s0,   v_wx, v_off32), -sh);
          ae = spu_sel(spu_sel(ae, v_z32, spu_cmpgt(v_z32, ae)), v_m32, spu_cmpgt(ae, v_m32));
          ao = spu_sel(spu_sel(ao, v_z32, spu_cmpgt(v_z32, ao)), v_m32, spu_cmpgt(ao, v_m32));
          vec_short8 res = (vec_short8)spu_shuffle((vec_uchar16)ae, (vec_uchar16)ao, pat_pack_eo);
          store_u16x8_safe(dp + x, (uint16_t *)(void *)ctb_dst, res);
        }
        for (; x < w; x++)
          dp[x] = (uint16_t)clamp_i32((((int32_t)sp[x] * wx + off) >> sh), 0, max_pix);
      }
    }
    return;
  }

  /* Bi-prediction (pred_flag == 3): L0 & L1 DMAs already in flight; overlap L1 DMA with L0 filter */
  {
    const int mx0 = pf->mx0;
    const int my0 = pf->my0;
    const int mx1 = pf->mx1;
    const int my1 = pf->my1;
    uint32_t r0_str = 0, r1_str = 0;
    const uint8_t *r0_p = fetch_ref_window_finish(&pf->st0, &r0_str);

    /* Ultra-fast integer-pel unweighted bi-pred: direct (r0 + r1 + 1) >> 1 into ctb_dst */
    if (!wflag && mx0 == 0 && my0 == 0 && mx1 == 0 && my1 == 0) {
      const uint8_t *r1_p = fetch_ref_window_finish(&pf->st1, &r1_str);
      wait_ctb_put(put_pending);
      if (bd == 8) {
        const vec_uchar16 z = (vec_uchar16)spu_splats((int16_t)0);
        const vec_short8 v_one = spu_splats((int16_t)1);
        for (int y = 0; y < h; y++) {
          const uint8_t *p0 = r0_p + (ptrdiff_t)y * r0_str;
          const uint8_t *p1 = r1_p + (ptrdiff_t)y * r1_str;
          uint8_t *dp = ctb_dst + (ptrdiff_t)(local_y + y) * dst_stride_px + local_x;
          int x = 0;
          for (; x + 8 <= w; x += 8) {
            vec_uchar16 raw0 = load_unaligned_vec16(p0 + x);
            vec_uchar16 raw1 = load_unaligned_vec16(p1 + x);
            vec_short8 a = (vec_short8)spu_shuffle(raw0, z, pat_u8_lo);
            vec_short8 b = (vec_short8)spu_shuffle(raw1, z, pat_u8_lo);
            vec_short8 avg = (vec_short8)spu_rlmask((vec_ushort8)spu_add(spu_add(a, b), v_one), -1);
            vec_uchar16 pk = spu_shuffle((vec_uchar16)avg, (vec_uchar16)avg, pat_pack_u8_2);
            memcpy(dp + x, &pk, 8);
          }
          for (; x < w; x++)
            dp[x] = (uint8_t)((p0[x] + p1[x] + 1) >> 1);
        }
      } else {
        const vec_short8 v_one = spu_splats((int16_t)1);
        uint16_t *dp0 = (uint16_t *)(void *)ctb_dst + (ptrdiff_t)local_y * dst_stride_px + local_x;
        const uint32_t align_type = ((((uint32_t)dst_stride_px * 2u) & 15u) == 0u && w >= 8)
          ? ((((uintptr_t)dp0 & 15u) == 0u) ? 0u : ((((uintptr_t)dp0 & 15u) == 8u && (uintptr_t)dp0 >= (uintptr_t)ctb_dst + 8u) ? 1u : 2u))
          : 2u;
        const uint32_t off0 = ((r0_str & 15u) == 0u) ? (uint32_t)((uintptr_t)r0_p & 15u) : 0u;
        const uint32_t off1 = ((r1_str & 15u) == 0u) ? (uint32_t)((uintptr_t)r1_p & 15u) : 0u;
        const int const_both = (((r0_str | r1_str) & 15u) == 0u);
        const vec_uchar16 pat0 = make_unaligned_pat(off0);
        const vec_uchar16 pat1 = make_unaligned_pat(off1);
        for (int y = 0; y < h; y++) {
          const uint16_t *p0 = (const uint16_t *)(const void *)(r0_p + (ptrdiff_t)y * r0_str);
          const uint16_t *p1 = (const uint16_t *)(const void *)(r1_p + (ptrdiff_t)y * r1_str);
          uint16_t *dp = dp0 + (ptrdiff_t)y * dst_stride_px;
          int x = 0;
          if (align_type == 0u) {
            for (; x + 8 <= w; x += 8) {
              vec_short8 a = const_both ? load_s16x8_pat(p0 + x, off0, pat0) : (vec_short8)load_unaligned_vec16(p0 + x);
              vec_short8 b = const_both ? load_s16x8_pat(p1 + x, off1, pat1) : (vec_short8)load_unaligned_vec16(p1 + x);
              *(vec_short8 *)(void *)(dp + x) = (vec_short8)spu_rlmask((vec_ushort8)spu_add(spu_add(a, b), v_one), -1);
            }
          } else if (align_type == 1u) {
            for (; x + 8 <= w; x += 8) {
              vec_short8 a = const_both ? load_s16x8_pat(p0 + x, off0, pat0) : (vec_short8)load_unaligned_vec16(p0 + x);
              vec_short8 b = const_both ? load_s16x8_pat(p1 + x, off1, pat1) : (vec_short8)load_unaligned_vec16(p1 + x);
              store_u16x8_rmw8(dp + x, (vec_short8)spu_rlmask((vec_ushort8)spu_add(spu_add(a, b), v_one), -1));
            }
          } else {
            for (; x + 8 <= w; x += 8) {
              vec_short8 a = const_both ? load_s16x8_pat(p0 + x, off0, pat0) : (vec_short8)load_unaligned_vec16(p0 + x);
              vec_short8 b = const_both ? load_s16x8_pat(p1 + x, off1, pat1) : (vec_short8)load_unaligned_vec16(p1 + x);
              vec_short8 avg = (vec_short8)spu_rlmask((vec_ushort8)spu_add(spu_add(a, b), v_one), -1);
              store_u16x8_safe(dp + x, (uint16_t *)(void *)ctb_dst, avg);
            }
          }
          for (; x < w; x++)
            dp[x] = (uint16_t)((p0[x] + p1[x] + 1) >> 1);
        }
      }
      return;
    }

    if (plane == 0)
      mc_filter_qpel_raw(tmp_pred, r0_p, r0_str, bd, mx0, my0, w, h);
    else
      mc_filter_epel_raw(tmp_pred, r0_p, r0_str, bd, mx0, my0, w, h);

    const uint8_t *r1_p = fetch_ref_window_finish(&pf->st1, &r1_str);
    int16_t *l1_buf = (int16_t *)(void *)(hevc_spu_ls_pix + OFF_MC_TMP);
    if (plane == 0)
      mc_filter_qpel_raw(l1_buf, r1_p, r1_str, bd, mx1, my1, w, h);
    else
      mc_filter_epel_raw(l1_buf, r1_p, r1_str, bd, mx1, my1, w, h);

    wait_ctb_put(put_pending);

    const int sh_bi = 14 + 1 - bd;
    const int off_bi = 1 << (sh_bi - 1);
    const int denom = (plane == 0) ? wp->luma_log2_denom : wp->chroma_log2_denom;
    const int log2Wd = denom + sh_bi - 1;
    const int wx0 = wflag ? ((plane == 0) ? wp->luma_weight[0][rec->ref_idx0]
                                          : wp->chroma_weight[0][rec->ref_idx0][plane - 1]) : 1;
    const int wx1 = wflag ? ((plane == 0) ? wp->luma_weight[1][rec->ref_idx1]
                                          : wp->chroma_weight[1][rec->ref_idx1][plane - 1]) : 1;
    const int ox0 = wflag ? (((plane == 0) ? wp->luma_offset[0][rec->ref_idx0]
                                           : wp->chroma_offset[0][rec->ref_idx0][plane - 1]) * (1 << (bd - 8))) : 0;
    const int ox1 = wflag ? (((plane == 0) ? wp->luma_offset[1][rec->ref_idx1]
                                           : wp->chroma_offset[1][rec->ref_idx1][plane - 1]) * (1 << (bd - 8))) : 0;
    const int comb_sh = wflag ? (log2Wd + 1) : sh_bi;
    const int comb_off = wflag ? ((ox0 + ox1 + 1) * (1 << log2Wd)) : off_bi;
    const vec_short8 v_w0 = spu_splats((int16_t)wx0);
    const vec_short8 v_w1 = spu_splats((int16_t)wx1);
    const vec_int4 v_off32 = spu_splats((int32_t)comb_off);
    const vec_int4 v_z32 = spu_splats((int32_t)0);
    const vec_int4 v_m32 = spu_splats((int32_t)max_pix);

    if (bd > 8) {
      uint16_t *dp0 = (uint16_t *)(void *)ctb_dst + (ptrdiff_t)local_y * dst_stride_px + local_x;
      const uint32_t align_type = ((((uint32_t)dst_stride_px * 2u) & 15u) == 0u && w >= 8)
        ? ((((uintptr_t)dp0 & 15u) == 0u) ? 0u : ((((uintptr_t)dp0 & 15u) == 8u && (uintptr_t)dp0 >= (uintptr_t)ctb_dst + 8u) ? 1u : 2u))
        : 2u;
      for (int y = 0; y < h; y++) {
        const int16_t *s0 = src2_buf + y * 64;
        const int16_t *s1 = l1_buf + y * 64;
        uint16_t *dp = dp0 + (ptrdiff_t)y * dst_stride_px;
        int x = 0;
        if (align_type == 0u) {
          for (; x + 8 <= w; x += 8) {
            vec_short8 a = *(const vec_short8 *)(const void *)(s0 + x);
            vec_short8 b = *(const vec_short8 *)(const void *)(s1 + x);
            vec_int4 ae = spu_rlmaska(spu_mhhadd(a, v_w0, spu_mhhadd(b, v_w1, v_off32)), -comb_sh);
            vec_int4 ao = spu_rlmaska(spu_madd(a,   v_w0, spu_madd(b,   v_w1, v_off32)), -comb_sh);
            ae = spu_sel(spu_sel(ae, v_z32, spu_cmpgt(v_z32, ae)), v_m32, spu_cmpgt(ae, v_m32));
            ao = spu_sel(spu_sel(ao, v_z32, spu_cmpgt(v_z32, ao)), v_m32, spu_cmpgt(ao, v_m32));
            *(vec_short8 *)(void *)(dp + x) = (vec_short8)spu_shuffle((vec_uchar16)ae, (vec_uchar16)ao, pat_pack_eo);
          }
        } else if (align_type == 1u) {
          for (; x + 8 <= w; x += 8) {
            vec_short8 a = *(const vec_short8 *)(const void *)(s0 + x);
            vec_short8 b = *(const vec_short8 *)(const void *)(s1 + x);
            vec_int4 ae = spu_rlmaska(spu_mhhadd(a, v_w0, spu_mhhadd(b, v_w1, v_off32)), -comb_sh);
            vec_int4 ao = spu_rlmaska(spu_madd(a,   v_w0, spu_madd(b,   v_w1, v_off32)), -comb_sh);
            ae = spu_sel(spu_sel(ae, v_z32, spu_cmpgt(v_z32, ae)), v_m32, spu_cmpgt(ae, v_m32));
            ao = spu_sel(spu_sel(ao, v_z32, spu_cmpgt(v_z32, ao)), v_m32, spu_cmpgt(ao, v_m32));
            store_u16x8_rmw8(dp + x, (vec_short8)spu_shuffle((vec_uchar16)ae, (vec_uchar16)ao, pat_pack_eo));
          }
        } else {
          for (; x + 8 <= w; x += 8) {
            vec_short8 a = *(const vec_short8 *)(const void *)(s0 + x);
            vec_short8 b = *(const vec_short8 *)(const void *)(s1 + x);
            vec_int4 ae = spu_rlmaska(spu_mhhadd(a, v_w0, spu_mhhadd(b, v_w1, v_off32)), -comb_sh);
            vec_int4 ao = spu_rlmaska(spu_madd(a,   v_w0, spu_madd(b,   v_w1, v_off32)), -comb_sh);
            ae = spu_sel(spu_sel(ae, v_z32, spu_cmpgt(v_z32, ae)), v_m32, spu_cmpgt(ae, v_m32));
            ao = spu_sel(spu_sel(ao, v_z32, spu_cmpgt(v_z32, ao)), v_m32, spu_cmpgt(ao, v_m32));
            store_u16x8_safe(dp + x, (uint16_t *)(void *)ctb_dst,
                             (vec_short8)spu_shuffle((vec_uchar16)ae, (vec_uchar16)ao, pat_pack_eo));
          }
        }
        if (x + 4 <= w) {
          vec_short8 a = *(const vec_short8 *)(const void *)(s0 + x);
          vec_short8 b = *(const vec_short8 *)(const void *)(s1 + x);
          vec_int4 ae = spu_rlmaska(spu_mhhadd(a, v_w0, spu_mhhadd(b, v_w1, v_off32)), -comb_sh);
          vec_int4 ao = spu_rlmaska(spu_madd(a,   v_w0, spu_madd(b,   v_w1, v_off32)), -comb_sh);
          ae = spu_sel(spu_sel(ae, v_z32, spu_cmpgt(v_z32, ae)), v_m32, spu_cmpgt(ae, v_m32));
          ao = spu_sel(spu_sel(ao, v_z32, spu_cmpgt(v_z32, ao)), v_m32, spu_cmpgt(ao, v_m32));
          vec_short8 res = (vec_short8)spu_shuffle((vec_uchar16)ae, (vec_uchar16)ao, pat_pack_eo);
          memcpy(dp + x, &res, 8);
          x += 4;
        }
        for (; x < w; x++) {
          int32_t out_v = clamp_i32((s0[x] * wx0 + s1[x] * wx1 + comb_off) >> comb_sh, 0, max_pix);
          dp[x] = (uint16_t)out_v;
        }
      }
      return;
    }

    for (int y = 0; y < h; y++) {
      const int16_t *s0 = src2_buf + y * 64;
      const int16_t *s1 = l1_buf + y * 64;
      uint8_t *dp = ctb_dst + (ptrdiff_t)(local_y + y) * dst_stride_px + local_x;
      int x = 0;
      if (x + 16 <= w && (((uintptr_t)dp) & 15u) == 0u) {
        for (; x + 16 <= w; x += 16) {
          vec_short8 a0 = *(const vec_short8 *)(const void *)(s0 + x);
          vec_short8 b0 = *(const vec_short8 *)(const void *)(s1 + x);
          vec_int4 ae0 = spu_rlmaska(spu_mhhadd(a0, v_w0, spu_mhhadd(b0, v_w1, v_off32)), -comb_sh);
          vec_int4 ao0 = spu_rlmaska(spu_madd(a0,   v_w0, spu_madd(b0,   v_w1, v_off32)), -comb_sh);
          ae0 = spu_sel(spu_sel(ae0, v_z32, spu_cmpgt(v_z32, ae0)), v_m32, spu_cmpgt(ae0, v_m32));
          ao0 = spu_sel(spu_sel(ao0, v_z32, spu_cmpgt(v_z32, ao0)), v_m32, spu_cmpgt(ao0, v_m32));
          vec_short8 r0 = (vec_short8)spu_shuffle((vec_uchar16)ae0, (vec_uchar16)ao0, pat_pack_eo);
          vec_short8 a1 = *(const vec_short8 *)(const void *)(s0 + x + 8);
          vec_short8 b1 = *(const vec_short8 *)(const void *)(s1 + x + 8);
          vec_int4 ae1 = spu_rlmaska(spu_mhhadd(a1, v_w0, spu_mhhadd(b1, v_w1, v_off32)), -comb_sh);
          vec_int4 ao1 = spu_rlmaska(spu_madd(a1,   v_w0, spu_madd(b1,   v_w1, v_off32)), -comb_sh);
          ae1 = spu_sel(spu_sel(ae1, v_z32, spu_cmpgt(v_z32, ae1)), v_m32, spu_cmpgt(ae1, v_m32));
          ao1 = spu_sel(spu_sel(ao1, v_z32, spu_cmpgt(v_z32, ao1)), v_m32, spu_cmpgt(ao1, v_m32));
          vec_short8 r1 = (vec_short8)spu_shuffle((vec_uchar16)ae1, (vec_uchar16)ao1, pat_pack_eo);
          *(vec_uchar16 *)(void *)(dp + x) = spu_shuffle((vec_uchar16)r0, (vec_uchar16)r1, pat_pack_u8_2);
        }
      }
      for (; x + 8 <= w; x += 8) {
        vec_short8 a = *(const vec_short8 *)(const void *)(s0 + x);
        vec_short8 b = *(const vec_short8 *)(const void *)(s1 + x);
        vec_int4 ae = spu_rlmaska(spu_mhhadd(a, v_w0, spu_mhhadd(b, v_w1, v_off32)), -comb_sh);
        vec_int4 ao = spu_rlmaska(spu_madd(a,   v_w0, spu_madd(b,   v_w1, v_off32)), -comb_sh);
        ae = spu_sel(spu_sel(ae, v_z32, spu_cmpgt(v_z32, ae)), v_m32, spu_cmpgt(ae, v_m32));
        ao = spu_sel(spu_sel(ao, v_z32, spu_cmpgt(v_z32, ao)), v_m32, spu_cmpgt(ao, v_m32));
        vec_short8 r = (vec_short8)spu_shuffle((vec_uchar16)ae, (vec_uchar16)ao, pat_pack_eo);
        vec_uchar16 pk = spu_shuffle((vec_uchar16)r, (vec_uchar16)r, pat_pack_u8_2);
        memcpy(dp + x, &pk, 8);
      }
      for (; x < w; x++) {
        int32_t out_v = clamp_i32((s0[x] * wx0 + s1[x] * wx1 + comb_off) >> comb_sh, 0, 255);
        dp[x] = (uint8_t)out_v;
      }
    }
  }
}

static void spu_mc_cu(uint8_t *ctb_y, uint8_t *ctb_cb, uint8_t *ctb_cr,
                      int ctb_sz, int ctb_c_sz,
                      const hevc_spu_recon_hdr_t *hdr, const hevc_spu_job_t *job,
                      int w_y, int h_y, int w_c, int h_c,
                      int x0, int y0, const hevc_rec_inter_t *ri, int *put_pending)
{
  mfc_list_element_t *lst_y0 = (mfc_list_element_t *)(void *)(hevc_spu_sao_src + OFF_MFC_LIST);
  mfc_list_element_t *lst_y1 = lst_y0 + 96;
  uint8_t *scr = hevc_spu_sao_dst + OFF_EDGE_SCR;
  mc_plane_fetch_t pf_y, pf_cb, pf_cr;

  mc_plane_start(&pf_y, hdr, job, 0, w_y, h_y, x0, y0, ri->x0, ri->y0, ri->w, ri->h, ri,
                 hevc_spu_ls_pix + OFF_MC_REF, MC_REF_STRIDE, lst_y0, 2, scr,
                 mc_ref_l1, lst_y1, 3, scr + 160);
  if (job->chroma_format_idc) {
    mc_plane_start(&pf_cb, hdr, job, 1, w_c, h_c, x0, y0, ri->x0 >> 1, ri->y0 >> 1, ri->w >> 1, ri->h >> 1, ri,
                   mc_ref_c[0], MC_REF_C_STRIDE, ls_c_lst[0], 5, scr + 320,
                   mc_ref_c[1], ls_c_lst[1], 6, scr + 480);
  }
  mc_plane_finish(ctb_y, ctb_sz, hdr, job, ri, &pf_y, put_pending);
  if (job->chroma_format_idc) {
    mc_plane_start(&pf_cr, hdr, job, 2, w_c, h_c, x0, y0, ri->x0 >> 1, ri->y0 >> 1, ri->w >> 1, ri->h >> 1, ri,
                   hevc_spu_ls_pix + OFF_MC_REF, MC_REF_STRIDE, lst_y0, 2, scr,
                   mc_ref_l1, lst_y1, 3, scr + 160);
    mc_plane_finish(ctb_cb, ctb_c_sz, hdr, job, ri, &pf_cb, put_pending);
    mc_plane_finish(ctb_cr, ctb_c_sz, hdr, job, ri, &pf_cr, put_pending);
  }
}

/* ---------- SPU Transforms & Residual Addition (SIMD + Bit-Exact) ---------- */

static inline vec_short8 spu_clip_pack_i16(vec_int4 hi, vec_int4 lo)
{
  const vec_int4 v_min = spu_splats((int32_t)-32768);
  const vec_int4 v_max = spu_splats((int32_t)32767);
  hi = spu_sel(hi, v_max, spu_cmpgt(hi, v_max));
  hi = spu_sel(hi, v_min, spu_cmpgt(v_min, hi));
  lo = spu_sel(lo, v_max, spu_cmpgt(lo, v_max));
  lo = spu_sel(lo, v_min, spu_cmpgt(v_min, lo));
#if SPU_RECON_LE
  static const vec_uchar16 pack_pat = {
    0, 1, 4, 5, 8, 9, 12, 13, 16, 17, 20, 21, 24, 25, 28, 29
  };
#else
  static const vec_uchar16 pack_pat = {
    2, 3, 6, 7, 10, 11, 14, 15, 18, 19, 22, 23, 26, 27, 30, 31
  };
#endif
  return spu_shuffle((vec_short8)hi, (vec_short8)lo, pack_pat);
}

static void __attribute__((optimize("O3"))) spu_tr4x4_dst(int16_t *coeffs, int bd)
{
  static const vec_uchar16 sh_interleave = {
    0, 1, 8, 9, 2, 3, 10, 11, 4, 5, 12, 13, 6, 7, 14, 15
  };
  static const vec_uchar16 sh_row01 = {
    0, 1, 2, 3, 8, 9, 10, 11, 16, 17, 18, 19, 24, 25, 26, 27
  };
  static const vec_uchar16 sh_row23 = {
    4, 5, 6, 7, 12, 13, 14, 15, 20, 21, 22, 23, 28, 29, 30, 31
  };
  static const vec_uchar16 sh_out01 = {
    0, 1, 8, 9, 16, 17, 24, 25, 2, 3, 10, 11, 18, 19, 26, 27
  };
  static const vec_uchar16 sh_out23 = {
    4, 5, 12, 13, 20, 21, 28, 29, 6, 7, 14, 15, 22, 23, 30, 31
  };
  const vec_short8 k0_01 = { 29,  74, 29,  74, 29,  74, 29,  74 };
  const vec_short8 k0_23 = { 84,  55, 84,  55, 84,  55, 84,  55 };
  const vec_short8 k1_01 = { 55,  74, 55,  74, 55,  74, 55,  74 };
  const vec_short8 k1_23 = {-29, -84,-29, -84,-29, -84,-29, -84 };
  const vec_short8 k2_01 = { 74,   0, 74,   0, 74,   0, 74,   0 };
  const vec_short8 k2_23 = {-74,  74,-74,  74,-74,  74,-74,  74 };
  const vec_short8 k3_01 = { 84, -74, 84, -74, 84, -74, 84, -74 };
  const vec_short8 k3_23 = { 55, -29, 55, -29, 55, -29, 55, -29 };

  vec_short8 *vp = (vec_short8 *)(void *)coeffs;
  vec_short8 v0 = vp[0];
  vec_short8 v1 = vp[1];

  /* Pass 1: 4 columns in parallel -> r01=[t0(0..3), t1(0..3)], r23=[t2(0..3), t3(0..3)] */
  vec_short8 a01 = spu_shuffle(v0, v0, sh_interleave);
  vec_short8 b23 = spu_shuffle(v1, v1, sh_interleave);
  const vec_int4 add1 = spu_splats((int32_t)64);
  vec_int4 t0 = spu_rlmaska(spu_mhhadd(a01, k0_01, spu_madd(a01, k0_01, spu_mhhadd(b23, k0_23, spu_madd(b23, k0_23, add1)))), -7);
  vec_int4 t1 = spu_rlmaska(spu_mhhadd(a01, k1_01, spu_madd(a01, k1_01, spu_mhhadd(b23, k1_23, spu_madd(b23, k1_23, add1)))), -7);
  vec_int4 t2 = spu_rlmaska(spu_mhhadd(a01, k2_01, spu_madd(a01, k2_01, spu_mhhadd(b23, k2_23, spu_madd(b23, k2_23, add1)))), -7);
  vec_int4 t3 = spu_rlmaska(spu_mhhadd(a01, k3_01, spu_madd(a01, k3_01, spu_mhhadd(b23, k3_23, spu_madd(b23, k3_23, add1)))), -7);

  vec_short8 r01 = spu_clip_pack_i16(t0, t1);
  vec_short8 r23 = spu_clip_pack_i16(t2, t3);

  /* Repack rows for Pass 2: a01=[(t[r][0], t[r][1]) r=0..3], b23=[(t[r][2], t[r][3]) r=0..3] */
  a01 = spu_shuffle(r01, r23, sh_row01);
  b23 = spu_shuffle(r01, r23, sh_row23);

  /* Pass 2: 4 rows in parallel -> u_k holds output column k across rows 0..3 */
  const int shift2 = 20 - bd;
  const vec_int4 add2 = spu_splats((int32_t)(1 << (shift2 - 1)));
  vec_int4 u0 = spu_rlmaska(spu_mhhadd(a01, k0_01, spu_madd(a01, k0_01, spu_mhhadd(b23, k0_23, spu_madd(b23, k0_23, add2)))), -shift2);
  vec_int4 u1 = spu_rlmaska(spu_mhhadd(a01, k1_01, spu_madd(a01, k1_01, spu_mhhadd(b23, k1_23, spu_madd(b23, k1_23, add2)))), -shift2);
  vec_int4 u2 = spu_rlmaska(spu_mhhadd(a01, k2_01, spu_madd(a01, k2_01, spu_mhhadd(b23, k2_23, spu_madd(b23, k2_23, add2)))), -shift2);
  vec_int4 u3 = spu_rlmaska(spu_mhhadd(a01, k3_01, spu_madd(a01, k3_01, spu_mhhadd(b23, k3_23, spu_madd(b23, k3_23, add2)))), -shift2);

  /* Transpose output columns u0..u3 back to row-major {row0, row1} & {row2, row3} */
  vec_short8 c01 = spu_clip_pack_i16(u0, u1);
  vec_short8 c23 = spu_clip_pack_i16(u2, u3);
  vp[0] = spu_shuffle(c01, c23, sh_out01);
  vp[1] = spu_shuffle(c01, c23, sh_out23);
}

static inline vec_short8 clip_pack_s32_s16(vec_int4 ae, vec_int4 ao,
                                           vec_int4 v_min, vec_int4 v_max)
{
  ae = spu_sel(spu_sel(ae, v_min, spu_cmpgt(v_min, ae)), v_max, spu_cmpgt(ae, v_max));
  ao = spu_sel(spu_sel(ao, v_min, spu_cmpgt(v_min, ao)), v_max, spu_cmpgt(ao, v_max));
  return (vec_short8)spu_shuffle((vec_uchar16)ae, (vec_uchar16)ao, pat_pack_eo);
}

static void __attribute__((noinline, optimize("O2"))) transpose_8x8_s16(vec_short8 r[8])
{
  static const vec_uchar16 p16l = {  0, 1, 16,17,  2, 3, 18,19,  4, 5, 20,21,  6, 7, 22,23 };
  static const vec_uchar16 p16h = {  8, 9, 24,25, 10,11, 26,27, 12,13, 28,29, 14,15, 30,31 };
  static const vec_uchar16 p32l = {  0, 1,  2, 3, 16,17, 18,19,  4, 5,  6, 7, 20,21, 22,23 };
  static const vec_uchar16 p32h = {  8, 9, 10,11, 24,25, 26,27, 12,13, 14,15, 28,29, 30,31 };
  static const vec_uchar16 p64l = {  0, 1,  2, 3,  4, 5,  6, 7, 16,17, 18,19, 20,21, 22,23 };
  static const vec_uchar16 p64h = {  8, 9, 10,11, 12,13, 14,15, 24,25, 26,27, 28,29, 30,31 };

  vec_short8 a0 = spu_shuffle(r[0], r[1], p16l), a1 = spu_shuffle(r[0], r[1], p16h);
  vec_short8 a2 = spu_shuffle(r[2], r[3], p16l), a3 = spu_shuffle(r[2], r[3], p16h);
  vec_short8 a4 = spu_shuffle(r[4], r[5], p16l), a5 = spu_shuffle(r[4], r[5], p16h);
  vec_short8 a6 = spu_shuffle(r[6], r[7], p16l), a7 = spu_shuffle(r[6], r[7], p16h);

  vec_short8 b0 = spu_shuffle(a0, a2, p32l), b1 = spu_shuffle(a0, a2, p32h);
  vec_short8 b2 = spu_shuffle(a1, a3, p32l), b3 = spu_shuffle(a1, a3, p32h);
  vec_short8 b4 = spu_shuffle(a4, a6, p32l), b5 = spu_shuffle(a4, a6, p32h);
  vec_short8 b6 = spu_shuffle(a5, a7, p32l), b7 = spu_shuffle(a5, a7, p32h);

  r[0] = spu_shuffle(b0, b4, p64l); r[1] = spu_shuffle(b0, b4, p64h);
  r[2] = spu_shuffle(b1, b5, p64l); r[3] = spu_shuffle(b1, b5, p64h);
  r[4] = spu_shuffle(b2, b6, p64l); r[5] = spu_shuffle(b2, b6, p64h);
  r[6] = spu_shuffle(b3, b7, p64l); r[7] = spu_shuffle(b3, b7, p64h);
}

static void __attribute__((optimize("O3"))) spu_transpose_s16(int16_t *p, int H)
{
  for (int ty = 0; ty < H; ty += 8) {
    vec_short8 d[8];
    for (int k = 0; k < 8; k++) d[k] = *(const vec_short8 *)(const void *)(p + (ty + k) * H + ty);
    transpose_8x8_s16(d);
    for (int k = 0; k < 8; k++) *(vec_short8 *)(void *)(p + (ty + k) * H + ty) = d[k];
    for (int tx = ty + 8; tx < H; tx += 8) {
      vec_short8 a[8], b[8];
      for (int k = 0; k < 8; k++) {
        a[k] = *(const vec_short8 *)(const void *)(p + (ty + k) * H + tx);
        b[k] = *(const vec_short8 *)(const void *)(p + (tx + k) * H + ty);
      }
      transpose_8x8_s16(a);
      transpose_8x8_s16(b);
      for (int k = 0; k < 8; k++) {
        *(vec_short8 *)(void *)(p + (tx + k) * H + ty) = a[k];
        *(vec_short8 *)(void *)(p + (ty + k) * H + tx) = b[k];
      }
    }
  }
}

static inline int vec_s16_is_zero(vec_short8 v)
{
#ifdef __SPU__
  return spu_extract(spu_orx((vec_uint4)v), 0) == 0u;
#else
  return (spu_extract(v, 0) | spu_extract(v, 1) | spu_extract(v, 2) | spu_extract(v, 3) |
          spu_extract(v, 4) | spu_extract(v, 5) | spu_extract(v, 6) | spu_extract(v, 7)) == 0;
#endif
}

static const vec_uchar16 idct_sp_h[8] = {
  {  0, 1,  0, 1,  0, 1,  0, 1,  0, 1,  0, 1,  0, 1,  0, 1 },
  {  2, 3,  2, 3,  2, 3,  2, 3,  2, 3,  2, 3,  2, 3,  2, 3 },
  {  4, 5,  4, 5,  4, 5,  4, 5,  4, 5,  4, 5,  4, 5,  4, 5 },
  {  6, 7,  6, 7,  6, 7,  6, 7,  6, 7,  6, 7,  6, 7,  6, 7 },
  {  8, 9,  8, 9,  8, 9,  8, 9,  8, 9,  8, 9,  8, 9,  8, 9 },
  { 10,11, 10,11, 10,11, 10,11, 10,11, 10,11, 10,11, 10,11 },
  { 12,13, 12,13, 12,13, 12,13, 12,13, 12,13, 12,13, 12,13 },
  { 14,15, 14,15, 14,15, 14,15, 14,15, 14,15, 14,15, 14,15 },
};

/* 8-column SIMD IDCT pass (H in {8, 16, 32}; p points to 8-aligned column block) */
static void __attribute__((optimize("O3"))) spu_idct_cols8(int16_t *p, int H, const uint8_t *col_lim, int add, int shift)
{
  const int half = H >> 1;
  const int lim_max = (int)col_lim[0];
  const int lim_min = (int)col_lim[7];
  const int uniform_lim = (lim_min == lim_max);
  const vec_short8 z16 = spu_splats((int16_t)0);
  vec_short8 rrows[32];

  if (uniform_lim) {
    for (int j = 0; j < lim_max; j++)
      rrows[j] = *(const vec_short8 *)(const void *)(p + j * H);
  } else {
    const vec_short8 v_lim = {
      (int16_t)col_lim[0], (int16_t)col_lim[1], (int16_t)col_lim[2], (int16_t)col_lim[3],
      (int16_t)col_lim[4], (int16_t)col_lim[5], (int16_t)col_lim[6], (int16_t)col_lim[7]
    };
    int j = 0;
    for (; j < lim_min; j++)
      rrows[j] = *(const vec_short8 *)(const void *)(p + j * H);
    for (; j < lim_max; j++) {
      vec_short8 rj = *(const vec_short8 *)(const void *)(p + j * H);
      rrows[j] = spu_and(rj, (vec_short8)spu_cmpgt(v_lim, spu_splats((int16_t)j)));
    }
  }

  vec_int4 e_e[16], e_o[16], o_e[8], o_o[8];
  const vec_int4 z = spu_splats((int32_t)0);

  /* 4-point base transform */
  {
    const unsigned step4 = (unsigned)H >> 2;
    const unsigned ulim = (unsigned)(lim_max > 0 ? lim_max : 0);
    const vec_short8 b0 = (0u < ulim) ? rrows[0] : z16;
    const vec_short8 b1 = (step4 < ulim && step4 < 32u) ? rrows[step4] : z16;
    const vec_short8 b2 = (2u * step4 < ulim && 2u * step4 < 32u) ? rrows[2u * step4] : z16;
    const vec_short8 b3 = (3u * step4 < ulim && 3u * step4 < 32u) ? rrows[3u * step4] : z16;
    const vec_short8 v64  = spu_splats((int16_t)64);
    const vec_short8 vm64 = spu_splats((int16_t)-64);
    const vec_short8 v83  = spu_splats((int16_t)83);
    const vec_short8 v36  = spu_splats((int16_t)36);
    const vec_short8 vm83 = spu_splats((int16_t)-83);

    vec_int4 e0e = spu_mhhadd(b0, v64, spu_mhhadd(b2, v64, z));
    vec_int4 e0o = spu_madd(b0,   v64, spu_madd(b2,   v64, z));
    vec_int4 e1e = spu_mhhadd(b0, v64, spu_mhhadd(b2, vm64, z));
    vec_int4 e1o = spu_madd(b0,   v64, spu_madd(b2,   vm64, z));
    vec_int4 o0e = spu_mhhadd(b1, v83, spu_mhhadd(b3, v36, z));
    vec_int4 o0o = spu_madd(b1,   v83, spu_madd(b3,   v36, z));
    vec_int4 o1e = spu_mhhadd(b1, v36, spu_mhhadd(b3, vm83, z));
    vec_int4 o1o = spu_madd(b1,   v36, spu_madd(b3,   vm83, z));

    e_e[0] = spu_add(e0e, o0e); e_o[0] = spu_add(e0o, o0o);
    e_e[1] = spu_add(e1e, o1e); e_o[1] = spu_add(e1o, o1o);
    e_e[2] = spu_sub(e1e, o1e); e_o[2] = spu_sub(e1o, o1o);
    e_e[3] = spu_sub(e0e, o0e); e_o[3] = spu_sub(e0o, o0o);
  }

  for (int sub = 8; sub < H; sub <<= 1) {
    const int shalf = sub >> 1;
    const int rstep = (sub == 8) ? (H >> 3) : (H >> 4);
    const int sm = (sub == 8) ? 4 : 2;
    int max_end = ((lim_max << (sub == 8 ? 3 : 4)) + H - 1) >> (H == 32 ? 5 : 4);
    if (max_end > sub) max_end = sub;

    vec_short8 rnz[16], me[16], mo[16];
    int nnz = 0;
    for (int j = 1; j < max_end; j += 2) {
      vec_short8 rj = rrows[j * rstep];
      if (!vec_s16_is_zero(rj)) {
        const vec_short8 mv = *(const vec_short8 *)(const void *)spu_idct_mat[sm * j];
        rnz[nnz] = rj;
        me[nnz]  = spu_rlmaska(mv, -8);
        mo[nnz]  = spu_extend((vec_char16)mv);
        nnz++;
      }
    }
    for (int i = 0; i < shalf; i += 4) {
      const vec_uchar16 p0 = idct_sp_h[i >> 1];
      const vec_uchar16 p1 = idct_sp_h[(i >> 1) + 1];
      vec_int4 ae0 = z, ao0 = z, ae1 = z, ao1 = z;
      vec_int4 ae2 = z, ao2 = z, ae3 = z, ao3 = z;
      for (int k = 0; k < nnz; k++) {
        vec_short8 rj  = rnz[k];
        vec_short8 mev = me[k];
        vec_short8 mod = mo[k];
        vec_short8 vm0 = spu_shuffle(mev, mev, p0);
        vec_short8 vm1 = spu_shuffle(mod, mod, p0);
        vec_short8 vm2 = spu_shuffle(mev, mev, p1);
        vec_short8 vm3 = spu_shuffle(mod, mod, p1);
        ae0 = spu_mhhadd(rj, vm0, ae0);
        ao0 = spu_madd(rj,   vm0, ao0);
        ae1 = spu_mhhadd(rj, vm1, ae1);
        ao1 = spu_madd(rj,   vm1, ao1);
        ae2 = spu_mhhadd(rj, vm2, ae2);
        ao2 = spu_madd(rj,   vm2, ao2);
        ae3 = spu_mhhadd(rj, vm3, ae3);
        ao3 = spu_madd(rj,   vm3, ao3);
      }
      o_e[i]     = ae0; o_o[i]     = ao0;
      o_e[i + 1] = ae1; o_o[i + 1] = ao1;
      o_e[i + 2] = ae2; o_o[i + 2] = ao2;
      o_e[i + 3] = ae3; o_o[i + 3] = ao3;
    }
    for (int i = shalf - 1; i >= 0; i--) {
      vec_int4 eve = e_e[i], evo = e_o[i];
      vec_int4 ode = o_e[i], odo = o_o[i];
      e_e[i]           = spu_add(eve, ode);
      e_o[i]           = spu_add(evo, odo);
      e_e[sub - 1 - i] = spu_sub(eve, ode);
      e_o[sub - 1 - i] = spu_sub(evo, odo);
    }
  }

  /* Final stage (sub == H) with direct store */
  {
    const int sm = (H == 32) ? 1 : ((H == 16) ? 2 : 4);
    const int max_end = lim_max;
    const vec_int4 v_add = spu_splats((int32_t)add);
    const vec_int4 v_min = spu_splats((int32_t)-32768);
    const vec_int4 v_max = spu_splats((int32_t)32767);

    vec_short8 rnz[16], me[16], mo[16];
    int nnz = 0;
    for (int j = 1; j < max_end; j += 2) {
      vec_short8 rj = rrows[j];
      if (!vec_s16_is_zero(rj)) {
        const vec_short8 mv = *(const vec_short8 *)(const void *)spu_idct_mat[sm * j];
        rnz[nnz] = rj;
        me[nnz]  = spu_rlmaska(mv, -8);
        mo[nnz]  = spu_extend((vec_char16)mv);
        nnz++;
      }
    }
    for (int i = 0; i < half; i += 4) {
      const vec_uchar16 p0 = idct_sp_h[i >> 1];
      const vec_uchar16 p1 = idct_sp_h[(i >> 1) + 1];
      vec_int4 ae0 = z, ao0 = z, ae1 = z, ao1 = z;
      vec_int4 ae2 = z, ao2 = z, ae3 = z, ao3 = z;
      for (int k = 0; k < nnz; k++) {
        vec_short8 rj  = rnz[k];
        vec_short8 mev = me[k];
        vec_short8 mod = mo[k];
        vec_short8 vm0 = spu_shuffle(mev, mev, p0);
        vec_short8 vm1 = spu_shuffle(mod, mod, p0);
        vec_short8 vm2 = spu_shuffle(mev, mev, p1);
        vec_short8 vm3 = spu_shuffle(mod, mod, p1);
        ae0 = spu_mhhadd(rj, vm0, ae0);
        ao0 = spu_madd(rj,   vm0, ao0);
        ae1 = spu_mhhadd(rj, vm1, ae1);
        ao1 = spu_madd(rj,   vm1, ao1);
        ae2 = spu_mhhadd(rj, vm2, ae2);
        ao2 = spu_madd(rj,   vm2, ao2);
        ae3 = spu_mhhadd(rj, vm3, ae3);
        ao3 = spu_madd(rj,   vm3, ao3);
      }
      {
        vec_int4 eve0 = e_e[i],     evo0 = e_o[i];
        vec_int4 eve1 = e_e[i + 1], evo1 = e_o[i + 1];
        vec_int4 t1e0 = spu_rlmaska(spu_add(spu_add(eve0, ae0), v_add), -shift);
        vec_int4 t1o0 = spu_rlmaska(spu_add(spu_add(evo0, ao0), v_add), -shift);
        *(vec_short8 *)(void *)(p + i * H) = clip_pack_s32_s16(t1e0, t1o0, v_min, v_max);
        vec_int4 t2e0 = spu_rlmaska(spu_add(spu_sub(eve0, ae0), v_add), -shift);
        vec_int4 t2o0 = spu_rlmaska(spu_add(spu_sub(evo0, ao0), v_add), -shift);
        *(vec_short8 *)(void *)(p + (H - 1 - i) * H) = clip_pack_s32_s16(t2e0, t2o0, v_min, v_max);

        vec_int4 t1e1 = spu_rlmaska(spu_add(spu_add(eve1, ae1), v_add), -shift);
        vec_int4 t1o1 = spu_rlmaska(spu_add(spu_add(evo1, ao1), v_add), -shift);
        *(vec_short8 *)(void *)(p + (i + 1) * H) = clip_pack_s32_s16(t1e1, t1o1, v_min, v_max);
        vec_int4 t2e1 = spu_rlmaska(spu_add(spu_sub(eve1, ae1), v_add), -shift);
        vec_int4 t2o1 = spu_rlmaska(spu_add(spu_sub(evo1, ao1), v_add), -shift);
        *(vec_short8 *)(void *)(p + (H - 2 - i) * H) = clip_pack_s32_s16(t2e1, t2o1, v_min, v_max);
      }
      {
        vec_int4 eve2 = e_e[i + 2], evo2 = e_o[i + 2];
        vec_int4 eve3 = e_e[i + 3], evo3 = e_o[i + 3];
        vec_int4 t1e2 = spu_rlmaska(spu_add(spu_add(eve2, ae2), v_add), -shift);
        vec_int4 t1o2 = spu_rlmaska(spu_add(spu_add(evo2, ao2), v_add), -shift);
        *(vec_short8 *)(void *)(p + (i + 2) * H) = clip_pack_s32_s16(t1e2, t1o2, v_min, v_max);
        vec_int4 t2e2 = spu_rlmaska(spu_add(spu_sub(eve2, ae2), v_add), -shift);
        vec_int4 t2o2 = spu_rlmaska(spu_add(spu_sub(evo2, ao2), v_add), -shift);
        *(vec_short8 *)(void *)(p + (H - 3 - i) * H) = clip_pack_s32_s16(t2e2, t2o2, v_min, v_max);

        vec_int4 t1e3 = spu_rlmaska(spu_add(spu_add(eve3, ae3), v_add), -shift);
        vec_int4 t1o3 = spu_rlmaska(spu_add(spu_add(evo3, ao3), v_add), -shift);
        *(vec_short8 *)(void *)(p + (i + 3) * H) = clip_pack_s32_s16(t1e3, t1o3, v_min, v_max);
        vec_int4 t2e3 = spu_rlmaska(spu_add(spu_sub(eve3, ae3), v_add), -shift);
        vec_int4 t2o3 = spu_rlmaska(spu_add(spu_sub(evo3, ao3), v_add), -shift);
        *(vec_short8 *)(void *)(p + (H - 4 - i) * H) = clip_pack_s32_s16(t2e3, t2o3, v_min, v_max);
      }
    }
  }
}

static void __attribute__((optimize("O3"))) spu_tr4x4_idct(int16_t *coeffs, int bd)
{
  static const vec_uchar16 sh_interleave = {
    0, 1, 8, 9, 2, 3, 10, 11, 4, 5, 12, 13, 6, 7, 14, 15
  };
  static const vec_uchar16 sh_row01 = {
    0, 1, 2, 3, 8, 9, 10, 11, 16, 17, 18, 19, 24, 25, 26, 27
  };
  static const vec_uchar16 sh_row23 = {
    4, 5, 6, 7, 12, 13, 14, 15, 20, 21, 22, 23, 28, 29, 30, 31
  };
  static const vec_uchar16 sh_out01 = {
    0, 1, 8, 9, 16, 17, 24, 25, 2, 3, 10, 11, 18, 19, 26, 27
  };
  static const vec_uchar16 sh_out23 = {
    4, 5, 12, 13, 20, 21, 28, 29, 6, 7, 14, 15, 22, 23, 30, 31
  };
  const vec_short8 k0_01 = { 64,  83, 64,  83, 64,  83, 64,  83 };
  const vec_short8 k0_23 = { 64,  36, 64,  36, 64,  36, 64,  36 };
  const vec_short8 k1_01 = { 64,  36, 64,  36, 64,  36, 64,  36 };
  const vec_short8 k1_23 = {-64, -83,-64, -83,-64, -83,-64, -83 };
  const vec_short8 k2_01 = { 64, -36, 64, -36, 64, -36, 64, -36 };
  const vec_short8 k2_23 = {-64,  83,-64,  83,-64,  83,-64,  83 };
  const vec_short8 k3_01 = { 64, -83, 64, -83, 64, -83, 64, -83 };
  const vec_short8 k3_23 = { 64, -36, 64, -36, 64, -36, 64, -36 };

  vec_short8 *vp = (vec_short8 *)(void *)coeffs;
  vec_short8 v0 = vp[0];
  vec_short8 v1 = vp[1];

  vec_short8 a01 = spu_shuffle(v0, v0, sh_interleave);
  vec_short8 b23 = spu_shuffle(v1, v1, sh_interleave);
  const vec_int4 add1 = spu_splats((int32_t)64);
  vec_int4 t0 = spu_rlmaska(spu_mhhadd(a01, k0_01, spu_madd(a01, k0_01, spu_mhhadd(b23, k0_23, spu_madd(b23, k0_23, add1)))), -7);
  vec_int4 t1 = spu_rlmaska(spu_mhhadd(a01, k1_01, spu_madd(a01, k1_01, spu_mhhadd(b23, k1_23, spu_madd(b23, k1_23, add1)))), -7);
  vec_int4 t2 = spu_rlmaska(spu_mhhadd(a01, k2_01, spu_madd(a01, k2_01, spu_mhhadd(b23, k2_23, spu_madd(b23, k2_23, add1)))), -7);
  vec_int4 t3 = spu_rlmaska(spu_mhhadd(a01, k3_01, spu_madd(a01, k3_01, spu_mhhadd(b23, k3_23, spu_madd(b23, k3_23, add1)))), -7);

  vec_short8 r01 = spu_clip_pack_i16(t0, t1);
  vec_short8 r23 = spu_clip_pack_i16(t2, t3);

  a01 = spu_shuffle(r01, r23, sh_row01);
  b23 = spu_shuffle(r01, r23, sh_row23);

  const int shift2 = 20 - bd;
  const vec_int4 add2 = spu_splats((int32_t)(1 << (shift2 - 1)));
  vec_int4 u0 = spu_rlmaska(spu_mhhadd(a01, k0_01, spu_madd(a01, k0_01, spu_mhhadd(b23, k0_23, spu_madd(b23, k0_23, add2)))), -shift2);
  vec_int4 u1 = spu_rlmaska(spu_mhhadd(a01, k1_01, spu_madd(a01, k1_01, spu_mhhadd(b23, k1_23, spu_madd(b23, k1_23, add2)))), -shift2);
  vec_int4 u2 = spu_rlmaska(spu_mhhadd(a01, k2_01, spu_madd(a01, k2_01, spu_mhhadd(b23, k2_23, spu_madd(b23, k2_23, add2)))), -shift2);
  vec_int4 u3 = spu_rlmaska(spu_mhhadd(a01, k3_01, spu_madd(a01, k3_01, spu_mhhadd(b23, k3_23, spu_madd(b23, k3_23, add2)))), -shift2);

  vec_short8 c01 = spu_clip_pack_i16(u0, u1);
  vec_short8 c23 = spu_clip_pack_i16(u2, u3);
  vp[0] = spu_shuffle(c01, c23, sh_out01);
  vp[1] = spu_shuffle(c01, c23, sh_out23);
}

static void __attribute__((noinline, optimize("O2"))) spu_tr8x8_idct_pass(vec_short8 r[8], int add, int shift)
{
  const vec_int4 v_add = spu_splats((int32_t)add);
  const vec_int4 v_min = spu_splats((int32_t)-32768);
  const vec_int4 v_max = spu_splats((int32_t)32767);
  const vec_short8 v64  = spu_splats((int16_t)64);
  const vec_short8 vm64 = spu_splats((int16_t)-64);
  const vec_short8 v83  = spu_splats((int16_t)83);
  const vec_short8 v36  = spu_splats((int16_t)36);
  const vec_short8 vm83 = spu_splats((int16_t)-83);
  const vec_int4 z = spu_splats((int32_t)0);

  vec_short8 r0 = r[0], r1 = r[1], r2 = r[2], r3 = r[3];
  vec_short8 r4 = r[4], r5 = r[5], r6 = r[6], r7 = r[7];

  vec_int4 t0e = spu_mhhadd(r0, v64, spu_mhhadd(r4, v64, z));
  vec_int4 t0o = spu_madd(r0,   v64, spu_madd(r4,   v64, z));
  vec_int4 t1e = spu_mhhadd(r0, v64, spu_mhhadd(r4, vm64, z));
  vec_int4 t1o = spu_madd(r0,   v64, spu_madd(r4,   vm64, z));
  vec_int4 u0e = spu_mhhadd(r2, v83, spu_mhhadd(r6, v36, z));
  vec_int4 u0o = spu_madd(r2,   v83, spu_madd(r6,   v36, z));
  vec_int4 u1e = spu_mhhadd(r2, v36, spu_mhhadd(r6, vm83, z));
  vec_int4 u1o = spu_madd(r2,   v36, spu_madd(r6,   vm83, z));
  vec_int4 e0e = spu_add(t0e, u0e), e0o = spu_add(t0o, u0o);
  vec_int4 e1e = spu_add(t1e, u1e), e1o = spu_add(t1o, u1o);
  vec_int4 e2e = spu_sub(t1e, u1e), e2o = spu_sub(t1o, u1o);
  vec_int4 e3e = spu_sub(t0e, u0e), e3o = spu_sub(t0o, u0o);

  if (vec_s16_is_zero(spu_or(spu_or(r1, r3), spu_or(r5, r7)))) {
    r[0] = clip_pack_s32_s16(spu_rlmaska(spu_add(e0e, v_add), -shift),
                             spu_rlmaska(spu_add(e0o, v_add), -shift), v_min, v_max);
    r[7] = r[0];
    r[1] = clip_pack_s32_s16(spu_rlmaska(spu_add(e1e, v_add), -shift),
                             spu_rlmaska(spu_add(e1o, v_add), -shift), v_min, v_max);
    r[6] = r[1];
    r[2] = clip_pack_s32_s16(spu_rlmaska(spu_add(e2e, v_add), -shift),
                             spu_rlmaska(spu_add(e2o, v_add), -shift), v_min, v_max);
    r[5] = r[2];
    r[3] = clip_pack_s32_s16(spu_rlmaska(spu_add(e3e, v_add), -shift),
                             spu_rlmaska(spu_add(e3o, v_add), -shift), v_min, v_max);
    r[4] = r[3];
    return;
  }

  const vec_short8 v89  = spu_splats((int16_t)89);
  const vec_short8 vm89 = spu_splats((int16_t)-89);
  const vec_short8 v75  = spu_splats((int16_t)75);
  const vec_short8 v50  = spu_splats((int16_t)50);
  const vec_short8 vm50 = spu_splats((int16_t)-50);
  const vec_short8 v18  = spu_splats((int16_t)18);
  const vec_short8 vm18 = spu_splats((int16_t)-18);

  vec_int4 o0e = spu_mhhadd(r1, v89, spu_mhhadd(r3, v75, spu_mhhadd(r5, v50, spu_mhhadd(r7, v18, z))));
  vec_int4 o0o = spu_madd(r1,   v89, spu_madd(r3,   v75, spu_madd(r5,   v50, spu_madd(r7,   v18, z))));
  vec_int4 o1e = spu_mhhadd(r1, v75, spu_mhhadd(r3, vm18, spu_mhhadd(r5, vm89, spu_mhhadd(r7, vm50, z))));
  vec_int4 o1o = spu_madd(r1,   v75, spu_madd(r3,   vm18, spu_madd(r5,   vm89, spu_madd(r7,   vm50, z))));
  vec_int4 o2e = spu_mhhadd(r1, v50, spu_mhhadd(r3, vm89, spu_mhhadd(r5, v18, spu_mhhadd(r7, v75, z))));
  vec_int4 o2o = spu_madd(r1,   v50, spu_madd(r3,   vm89, spu_madd(r5,   v18, spu_madd(r7,   v75, z))));
  vec_int4 o3e = spu_mhhadd(r1, v18, spu_mhhadd(r3, vm50, spu_mhhadd(r5, v75, spu_mhhadd(r7, vm89, z))));
  vec_int4 o3o = spu_madd(r1,   v18, spu_madd(r3,   vm50, spu_madd(r5,   v75, spu_madd(r7,   vm89, z))));

  r[0] = clip_pack_s32_s16(spu_rlmaska(spu_add(spu_add(e0e, o0e), v_add), -shift),
                           spu_rlmaska(spu_add(spu_add(e0o, o0o), v_add), -shift), v_min, v_max);
  r[7] = clip_pack_s32_s16(spu_rlmaska(spu_add(spu_sub(e0e, o0e), v_add), -shift),
                           spu_rlmaska(spu_add(spu_sub(e0o, o0o), v_add), -shift), v_min, v_max);
  r[1] = clip_pack_s32_s16(spu_rlmaska(spu_add(spu_add(e1e, o1e), v_add), -shift),
                           spu_rlmaska(spu_add(spu_add(e1o, o1o), v_add), -shift), v_min, v_max);
  r[6] = clip_pack_s32_s16(spu_rlmaska(spu_add(spu_sub(e1e, o1e), v_add), -shift),
                           spu_rlmaska(spu_add(spu_sub(e1o, o1o), v_add), -shift), v_min, v_max);
  r[2] = clip_pack_s32_s16(spu_rlmaska(spu_add(spu_add(e2e, o2e), v_add), -shift),
                           spu_rlmaska(spu_add(spu_add(e2o, o2o), v_add), -shift), v_min, v_max);
  r[5] = clip_pack_s32_s16(spu_rlmaska(spu_add(spu_sub(e2e, o2e), v_add), -shift),
                           spu_rlmaska(spu_add(spu_sub(e2o, o2o), v_add), -shift), v_min, v_max);
  r[3] = clip_pack_s32_s16(spu_rlmaska(spu_add(spu_add(e3e, o3e), v_add), -shift),
                           spu_rlmaska(spu_add(spu_add(e3o, o3o), v_add), -shift), v_min, v_max);
  r[4] = clip_pack_s32_s16(spu_rlmaska(spu_add(spu_sub(e3e, o3e), v_add), -shift),
                           spu_rlmaska(spu_add(spu_sub(e3o, o3o), v_add), -shift), v_min, v_max);
}

static void __attribute__((noinline, noclone, optimize("O2"))) spu_tr8x8_idct(int16_t *coeffs, int bd, int col_limit)
{
  vec_short8 *vp = (vec_short8 *)(void *)__builtin_assume_aligned(coeffs, 16);
  vec_short8 r[8] __attribute__((aligned(16))) = { vp[0], vp[1], vp[2], vp[3], vp[4], vp[5], vp[6], vp[7] };
  spu_tr8x8_idct_pass(r, 64, 7);
  transpose_8x8_s16(r);
  const int lim = (col_limit < 8) ? col_limit : 8;
  const vec_short8 z = spu_splats((int16_t)0);
  for (int i = lim; i < 8; i++)
    r[i] = z;
  const int sh2 = 20 - bd;
  spu_tr8x8_idct_pass(r, 1 << (sh2 - 1), sh2);
  transpose_8x8_s16(r);
  vp[0] = r[0]; vp[1] = r[1]; vp[2] = r[2]; vp[3] = r[3];
  vp[4] = r[4]; vp[5] = r[5]; vp[6] = r[6]; vp[7] = r[7];
}

static void spu_idct(int16_t *coeffs, int log2_sz, int bd, int col_limit)
{
  const int H = 1 << log2_sz;
  if (H == 4) {
    (void)col_limit;
    spu_tr4x4_idct(coeffs, bd);
    return;
  }
  if (H == 8 && col_limit >= 4) {
    spu_tr8x8_idct(coeffs, bd, col_limit);
    return;
  }

  int limit = col_limit < H ? col_limit : H;
  int limit2 = (col_limit + 4) < H ? (col_limit + 4) : H;
  const int sh2 = 20 - bd;
  const int add2 = 1 << (sh2 - 1);

  uint8_t lim_v[40], lim_h[16];
  int cur = limit2;
  for (int i = 0; i < H; i++) {
    lim_v[i] = (uint8_t)(cur < 0 ? 0 : cur);
    if (cur < H && (i % 4) == 0 && i != 0)
      cur -= 4;
  }
  for (int i = 0; i < 8; i++) lim_h[i] = (uint8_t)limit;

  for (int c = 0; c < limit; c += 8)
    spu_idct_cols8(coeffs + c, H, &lim_v[c], 64, 7);

  spu_transpose_s16(coeffs, H);

  for (int c = 0; c < H; c += 8)
    spu_idct_cols8(coeffs + c, H, lim_h, add2, sh2);

  spu_transpose_s16(coeffs, H);
}

static void __attribute__((optimize("O3"))) spu_exec_tu(uint8_t *ctb_dst, int dst_stride_px, int bd,
                        const hevc_rec_tu_t *tu, const int16_t *payload)
{
  const int size = 1 << tu->log2_sz;
  const int max_pix = (1 << bd) - 1;
  int16_t *coeffs = (int16_t *)(void *)(hevc_spu_sao_src + OFF_TU_COEFFS);

  if (tu->kind == HEVC_TU_KIND_IDCT_DC) {
    const int sh = 14 - bd;
    const int add = 1 << (sh - 1);
    const int32_t val = (((int32_t)tu->dc_val + 1) >> 1) + add;
    const int16_t dc = (int16_t)(val >> sh);
    if (bd == 8) {
      const vec_short8 v_dc   = spu_splats(dc);
      const vec_short8 v_zero = spu_splats((int16_t)0);
      const vec_short8 v_max8 = spu_splats((int16_t)255);
      const vec_uchar16 hi_unpack = (vec_uchar16){16,0, 17,1, 18,2, 19,3, 20,4, 21,5, 22,6, 23,7};
      const vec_uchar16 lo_unpack = (vec_uchar16){24,8, 25,9, 26,10, 27,11, 28,12, 29,13, 30,14, 31,15};
#if !defined(__SPU__) && defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
      const vec_uchar16 hi_u = (vec_uchar16){0,16, 1,17, 2,18, 3,19, 4,20, 5,21, 6,22, 7,23};
      const vec_uchar16 lo_u = (vec_uchar16){8,24, 9,25, 10,26, 11,27, 12,28, 13,29, 14,30, 15,31};
      const vec_uchar16 pk   = (vec_uchar16){0, 2, 4, 6, 8,10,12,14, 16,18,20,22,24,26,28,30};
#else
      const vec_uchar16 hi_u = hi_unpack;
      const vec_uchar16 lo_u = lo_unpack;
      const vec_uchar16 pk   = (vec_uchar16){1, 3, 5, 7, 9,11,13,15, 17,19,21,23,25,27,29,31};
#endif
      (void)hi_unpack; (void)lo_unpack;
      if (size >= 16 && ((tu->x0 & 15) == 0)) {
        for (int y = 0; y < size; y++) {
          uint8_t *dp = ctb_dst + (ptrdiff_t)(tu->y0 + y) * dst_stride_px + tu->x0;
          for (int x = 0; x < size; x += 16) {
            vec_uchar16 px = *(const vec_uchar16 *)(const void *)(dp + x);
            vec_short8 s0 = (vec_short8)spu_shuffle(px, (vec_uchar16)v_zero, hi_u);
            vec_short8 s1 = (vec_short8)spu_shuffle(px, (vec_uchar16)v_zero, lo_u);
            s0 = spu_add(s0, v_dc);
            s1 = spu_add(s1, v_dc);
            s0 = spu_sel(s0, v_zero, spu_cmpgt(v_zero, s0));
            s0 = spu_sel(s0, v_max8, spu_cmpgt(s0, v_max8));
            s1 = spu_sel(s1, v_zero, spu_cmpgt(v_zero, s1));
            s1 = spu_sel(s1, v_max8, spu_cmpgt(s1, v_max8));
            *(vec_uchar16 *)(void *)(dp + x) = spu_shuffle((vec_uchar16)s0, (vec_uchar16)s1, pk);
          }
        }
      } else {
        for (int y = 0; y < size; y++) {
          uint8_t *dp = ctb_dst + (ptrdiff_t)(tu->y0 + y) * dst_stride_px + tu->x0;
          for (int x = 0; x < size; x++)
            dp[x] = (uint8_t)clamp_i32((int32_t)dp[x] + dc, 0, 255);
        }
      }
    } else {
      const vec_short8 v_dc   = spu_splats(dc);
      const vec_short8 v_zero = spu_splats((int16_t)0);
      const vec_short8 v_max  = spu_splats((int16_t)max_pix);
      const int use_simd = (size >= 8 && ((tu->x0 & 7) == 0));
      for (int y = 0; y < size; y++) {
        uint16_t *dp = (uint16_t *)(void *)ctb_dst + (ptrdiff_t)(tu->y0 + y) * dst_stride_px + tu->x0;
        int x = 0;
        if (use_simd) {
          for (; x + 8 <= size; x += 8) {
            vec_short8 d = *(const vec_short8 *)(const void *)(dp + x);
            vec_short8 sum = spu_add(d, v_dc);
            sum = spu_sel(sum, v_zero, spu_cmpgt(v_zero, sum));
            sum = spu_sel(sum, v_max,  spu_cmpgt(sum, v_max));
            *(vec_short8 *)(void *)(dp + x) = sum;
          }
        }
        for (; x < size; x++)
          dp[x] = (uint16_t)clamp_i32((int32_t)dp[x] + dc, 0, max_pix);
      }
    }
    return;
  }

  /* Clear zero-tail rows if nz_rows < size (avoid self-memcpy when payload == coeffs) */
  const int nz_elems = (int)tu->nz_rows * size;
  if (payload != coeffs && nz_elems > 0)
    memcpy(coeffs, payload, (size_t)nz_elems * 2u);
  if ((int)tu->nz_rows < size) {
    if (size >= 8) {
      vec_short8 *zp = (vec_short8 *)(void *)(coeffs + nz_elems);
      const vec_short8 vz = spu_splats((int16_t)0);
      int zvec = (size * size - nz_elems) >> 3;
      for (int vi = 0; vi < zvec; vi++)
        zp[vi] = vz;
    } else {
      memset(coeffs + nz_elems, 0, (size_t)(size * size - nz_elems) * 2u);
    }
  }

  if (tu->kind == HEVC_TU_KIND_DST4) {
    spu_tr4x4_dst(coeffs, bd);
  } else if (tu->kind == HEVC_TU_KIND_IDCT) {
    spu_idct(coeffs, tu->log2_sz, bd, tu->col_limit);
  } else if (tu->kind == HEVC_TU_KIND_TSKIP || tu->kind == HEVC_TU_KIND_TSKIP_ROT) {
    if (tu->kind == HEVC_TU_KIND_TSKIP_ROT) {
      for (int i = 0; i < 8; i++) {
        int16_t t = coeffs[i];
        coeffs[i] = coeffs[15 - i];
        coeffs[15 - i] = t;
      }
    }
    const int dsh = 15 - bd - (int)tu->log2_sz;
    if (dsh > 0) {
      const int doff = 1 << (dsh - 1);
      for (int i = 0; i < size * size; i++)
        coeffs[i] = (int16_t)((coeffs[i] + doff) >> dsh);
    }
  }

  if (tu->rdpcm_mode != 0) {
    if (tu->rdpcm_mode == 2) {
      int16_t *cp = coeffs + size;
      for (int y = 0; y < size - 1; y++, cp += size)
        for (int x = 0; x < size; x++)
          cp[x] += cp[x - size];
    } else {
      int16_t *cp = coeffs;
      for (int y = 0; y < size; y++, cp += size)
        for (int x = 1; x < size; x++)
          cp[x] += cp[x - 1];
    }
  }

  /* Residual accumulation (SPU SIMD 8-bit & 10-bit incl. 8B-aligned RMW) */
  const int16_t *rp = coeffs;
  const vec_short8 v_zero_tu = spu_splats((int16_t)0);
  const vec_short8 v_max_tu  = spu_splats((int16_t)max_pix);
#if SPU_RECON_LE
  static const vec_uchar16 tu_hi_u8 = { 0,16, 1,17, 2,18, 3,19, 4,20, 5,21, 6,22, 7,23 };
  static const vec_uchar16 tu_lo_u8 = { 8,24, 9,25, 10,26, 11,27, 12,28, 13,29, 14,30, 15,31 };
  static const vec_uchar16 tu_pk_u8 = { 0, 2, 4, 6, 8,10,12,14, 16,18,20,22,24,26,28,30 };
#else
  static const vec_uchar16 tu_hi_u8 = { 16,0, 17,1, 18,2, 19,3, 20,4, 21,5, 22,6, 23,7 };
  static const vec_uchar16 tu_lo_u8 = { 24,8, 25,9, 26,10, 27,11, 28,12, 29,13, 30,14, 31,15 };
  static const vec_uchar16 tu_pk_u8 = { 1, 3, 5, 7, 9,11,13,15, 17,19,21,23,25,27,29,31 };
#endif
  if (bd == 8) {
    for (int y = 0; y < size; y++, rp += size) {
      uint8_t *dp = ctb_dst + (ptrdiff_t)(tu->y0 + y) * dst_stride_px + tu->x0;
      int x = 0;
      if (size >= 16 && ((((uintptr_t)dp | (uintptr_t)rp) & 15u) == 0u)) {
        for (; x + 16 <= size; x += 16) {
          vec_uchar16 px = *(const vec_uchar16 *)(const void *)(dp + x);
          vec_short8 r0  = *(const vec_short8 *)(const void *)(rp + x);
          vec_short8 r1  = *(const vec_short8 *)(const void *)(rp + x + 8);
          vec_short8 d0  = spu_add((vec_short8)spu_shuffle(px, (vec_uchar16)v_zero_tu, tu_hi_u8), r0);
          vec_short8 d1  = spu_add((vec_short8)spu_shuffle(px, (vec_uchar16)v_zero_tu, tu_lo_u8), r1);
          d0 = spu_sel(d0, v_zero_tu, spu_cmpgt(v_zero_tu, d0));
          d0 = spu_sel(d0, v_max_tu,  spu_cmpgt(d0, v_max_tu));
          d1 = spu_sel(d1, v_zero_tu, spu_cmpgt(v_zero_tu, d1));
          d1 = spu_sel(d1, v_max_tu,  spu_cmpgt(d1, v_max_tu));
          *(vec_uchar16 *)(void *)(dp + x) = spu_shuffle((vec_uchar16)d0, (vec_uchar16)d1, tu_pk_u8);
        }
      }
      for (; x < size; x++)
        dp[x] = (uint8_t)clamp_i32((int32_t)dp[x] + rp[x], 0, 255);
    }
  } else {
    uint16_t *dp0 = (uint16_t *)(void *)ctb_dst + (ptrdiff_t)tu->y0 * dst_stride_px + tu->x0;
    const uint32_t align_type = (size >= 8 && (((uintptr_t)rp) & 15u) == 0u && (((uint32_t)dst_stride_px * 2u) & 15u) == 0u)
      ? ((((uintptr_t)dp0 & 15u) == 0u) ? 0u : ((((uintptr_t)dp0 & 15u) == 8u && (uintptr_t)dp0 >= (uintptr_t)ctb_dst + 8u) ? 1u : 2u))
      : 3u;
    if (align_type == 0u) {
      if (size >= 16) {
        for (int y = 0; y < size; y++, rp += size, dp0 += dst_stride_px) {
          for (int x = 0; x < size; x += 16) {
            vec_short8 d0 = *(const vec_short8 *)(const void *)(dp0 + x);
            vec_short8 r0 = *(const vec_short8 *)(const void *)(rp + x);
            vec_short8 d1 = *(const vec_short8 *)(const void *)(dp0 + x + 8);
            vec_short8 r1 = *(const vec_short8 *)(const void *)(rp + x + 8);
            vec_short8 s0 = spu_add(d0, r0);
            vec_short8 s1 = spu_add(d1, r1);
            s0 = spu_sel(s0, v_zero_tu, spu_cmpgt(v_zero_tu, s0));
            s1 = spu_sel(s1, v_zero_tu, spu_cmpgt(v_zero_tu, s1));
            s0 = spu_sel(s0, v_max_tu,  spu_cmpgt(s0, v_max_tu));
            s1 = spu_sel(s1, v_max_tu,  spu_cmpgt(s1, v_max_tu));
            *(vec_short8 *)(void *)(dp0 + x)     = s0;
            *(vec_short8 *)(void *)(dp0 + x + 8) = s1;
          }
        }
      } else {
        for (int y = 0; y < size; y++, rp += size, dp0 += dst_stride_px) {
          vec_short8 d = *(const vec_short8 *)(const void *)dp0;
          vec_short8 r = *(const vec_short8 *)(const void *)rp;
          vec_short8 sum = spu_add(d, r);
          sum = spu_sel(sum, v_zero_tu, spu_cmpgt(v_zero_tu, sum));
          sum = spu_sel(sum, v_max_tu,  spu_cmpgt(sum, v_max_tu));
          *(vec_short8 *)(void *)dp0 = sum;
        }
      }
    } else if (align_type == 1u) {
      if (size >= 16) {
        static const vec_uchar16 p_lh = { 8,9,10,11,12,13,14,15, 16,17,18,19,20,21,22,23 };
        static const vec_uchar16 p_lo = { 0,1,2,3,4,5,6,7, 16,17,18,19,20,21,22,23 };
        static const vec_uchar16 p_hi = { 8,9,10,11,12,13,14,15, 24,25,26,27,28,29,30,31 };
        for (int y = 0; y < size; y++, rp += size, dp0 += dst_stride_px) {
          vec_short8 *vp = (vec_short8 *)(void *)(dp0 - 4);
          vec_short8 a0 = vp[0];
          for (int x = 0; x < size; x += 16, vp += 2) {
            vec_short8 a1 = vp[1];
            vec_short8 a2 = vp[2];
            vec_short8 d0 = spu_shuffle(a0, a1, p_lh);
            vec_short8 d1 = spu_shuffle(a1, a2, p_lh);
            vec_short8 r0 = *(const vec_short8 *)(const void *)(rp + x);
            vec_short8 r1 = *(const vec_short8 *)(const void *)(rp + x + 8);
            vec_short8 s0 = spu_add(d0, r0);
            vec_short8 s1 = spu_add(d1, r1);
            s0 = spu_sel(s0, v_zero_tu, spu_cmpgt(v_zero_tu, s0));
            s1 = spu_sel(s1, v_zero_tu, spu_cmpgt(v_zero_tu, s1));
            s0 = spu_sel(s0, v_max_tu,  spu_cmpgt(s0, v_max_tu));
            s1 = spu_sel(s1, v_max_tu,  spu_cmpgt(s1, v_max_tu));
            vp[0] = spu_shuffle(a0, s0, p_lo);
            vp[1] = spu_shuffle(s0, s1, p_lh);
            a0    = spu_shuffle(s1, a2, p_hi);
          }
          vp[0] = a0;
        }
      } else {
        for (int y = 0; y < size; y++, rp += size, dp0 += dst_stride_px) {
          vec_short8 d = (vec_short8)load_unaligned_vec16(dp0);
          vec_short8 r = *(const vec_short8 *)(const void *)rp;
          vec_short8 sum = spu_add(d, r);
          sum = spu_sel(sum, v_zero_tu, spu_cmpgt(v_zero_tu, sum));
          sum = spu_sel(sum, v_max_tu,  spu_cmpgt(sum, v_max_tu));
          store_u16x8_rmw8(dp0, sum);
        }
      }
    } else {
      for (int y = 0; y < size; y++, rp += size, dp0 += dst_stride_px) {
        int x = 0;
        if (align_type == 2u) {
          for (; x + 8 <= size; x += 8) {
            vec_short8 d = (vec_short8)load_unaligned_vec16(dp0 + x);
            vec_short8 r = *(const vec_short8 *)(const void *)(rp + x);
            vec_short8 sum = spu_add(d, r);
            sum = spu_sel(sum, v_zero_tu, spu_cmpgt(v_zero_tu, sum));
            sum = spu_sel(sum, v_max_tu,  spu_cmpgt(sum, v_max_tu));
            store_u16x8_safe(dp0 + x, (uint16_t *)(void *)ctb_dst, sum);
          }
        }
        for (; x < size; x++)
          dp0[x] = (uint16_t)clamp_i32((int32_t)dp0[x] + rp[x], 0, max_pix);
      }
    }
  }
}

/* ---------- SPU Intra Prediction (Planar, DC, Angular 2..34) ---------- */

static inline int32_t intra_read_nb(const uint8_t *ctb_dst, int stride_px, int bd,
                                    const uint8_t *top_row, const uint8_t *left_col,
                                    int bx, int by, int rx, int ry)
{
  const int ax = bx + rx;
  const int ay = by + ry;
  if (bd == 8) {
    if (ax >= 0 && ay >= 0) return ctb_dst[(ptrdiff_t)ay * stride_px + ax];
    if (ay < 0)             return top_row[1 + ax];
    return left_col[1 + ay];
  } else {
    if (ax >= 0 && ay >= 0) return ((const uint16_t *)(const void *)ctb_dst)[(ptrdiff_t)ay * stride_px + ax];
    if (ay < 0)             return ((const uint16_t *)(const void *)top_row)[1 + ax];
    return ((const uint16_t *)(const void *)left_col)[1 + ay];
  }
}

static void __attribute__((optimize("O3"))) spu_exec_intra(uint8_t *ctb_dst, int stride_px, int bd,
                           const uint8_t *top_row, const uint8_t *left_col,
                           const hevc_spu_recon_hdr_t *hdr,
                           const hevc_rec_intra_t *rec)
{
  static const int intra_pred_angle[33] = {
     32,  26,  21,  17, 13,  9,  5, 2, 0, -2, -5, -9, -13, -17, -21, -26, -32,
    -26, -21, -17, -13, -9, -5, -2, 0, 2,  5,  9, 13,  17,  21,  26,  32
  };
  static const int inv_angle[15] = {
    -4096, -1638, -910, -630, -482, -390, -315, -256, -315, -390, -482,
    -630, -910, -1638, -4096
  };
  static const int hv_thresh[3] = { 7, 1, 0 };

  const int size = 1 << rec->log2_sz;
  const int max_pix = (1 << bd) - 1;
  const int bx = rec->x0, by = rec->y0;
  int cand_left   = (rec->cand_mask & 1) != 0;
  int cand_up     = (rec->cand_mask & 2) != 0;
  int cand_ul     = (rec->cand_mask & 4) != 0;
  const int cand_bl = (rec->cand_mask & 8) != 0;
  const int cand_ur = (rec->cand_mask & 16) != 0;

  int32_t *work = (int32_t *)(void *)(hevc_spu_sao_src + OFF_INTRA_TMP);
  int32_t *left  = work + 1;
  int32_t *top   = work + 68 + 1;
  int32_t *fleft = work + 136 + 1;
  int32_t *ftop  = work + 204 + 1;
  int32_t *ref_tmp = work + 272 + size;

  if (bd == 8) {
    const uint8_t *up_row = (by > 0) ? (ctb_dst + (ptrdiff_t)(by - 1) * stride_px + bx) : (top_row + 1 + bx);
    const uint8_t *lf_col = (bx > 0) ? (ctb_dst + (ptrdiff_t)by * stride_px + (bx - 1)) : (left_col + 1 + by);
    const ptrdiff_t lf_step = (bx > 0) ? stride_px : 1;
    if (cand_ul)
      top[-1] = left[-1] = (bx > 0 && by > 0) ? ctb_dst[(ptrdiff_t)(by - 1) * stride_px + (bx - 1)]
                         : (by == 0 ? top_row[bx] : left_col[by]);
    if (cand_up) {
      for (int i = 0; i < size; i++) top[i] = up_row[i];
    }
    if (cand_ur) {
      int tr = (int)rec->tr_size;
      if (tr > size) tr = size;
      if (tr > 0) {
        for (int i = 0; i < tr; i++) top[size + i] = up_row[size + i];
        int32_t ext = top[size + tr - 1];
        for (int i = tr; i < size; i++) top[size + i] = ext;
      } else {
        int32_t ext = top[size - 1];
        for (int i = 0; i < size; i++) top[size + i] = ext;
      }
    }
    if (cand_left) {
      for (int i = 0; i < size; i++) left[i] = lf_col[(ptrdiff_t)i * lf_step];
    }
    if (cand_bl) {
      int bl = (int)rec->bl_size;
      if (bl > size) bl = size;
      if (bl > 0) {
        for (int i = 0; i < bl; i++) left[size + i] = lf_col[(ptrdiff_t)(size + i) * lf_step];
        int32_t ext = left[size + bl - 1];
        for (int i = bl; i < size; i++) left[size + i] = ext;
      } else {
        int32_t ext = left[size - 1];
        for (int i = 0; i < size; i++) left[size + i] = ext;
      }
    }
  } else {
    const uint16_t *dst16 = (const uint16_t *)(const void *)ctb_dst;
    const uint16_t *top16 = (const uint16_t *)(const void *)top_row;
    const uint16_t *lft16 = (const uint16_t *)(const void *)left_col;
    const uint16_t *up_row = (by > 0) ? (dst16 + (ptrdiff_t)(by - 1) * stride_px + bx) : (top16 + 1 + bx);
    const uint16_t *lf_col = (bx > 0) ? (dst16 + (ptrdiff_t)by * stride_px + (bx - 1)) : (lft16 + 1 + by);
    const ptrdiff_t lf_step = (bx > 0) ? stride_px : 1;
    if (cand_ul)
      top[-1] = left[-1] = (bx > 0 && by > 0) ? dst16[(ptrdiff_t)(by - 1) * stride_px + (bx - 1)]
                         : (by == 0 ? top16[bx] : lft16[by]);
    if (cand_up) {
      for (int i = 0; i < size; i++) top[i] = up_row[i];
    }
    if (cand_ur) {
      int tr = (int)rec->tr_size;
      if (tr > size) tr = size;
      if (tr > 0) {
        for (int i = 0; i < tr; i++) top[size + i] = up_row[size + i];
        int32_t ext = top[size + tr - 1];
        for (int i = tr; i < size; i++) top[size + i] = ext;
      } else {
        int32_t ext = top[size - 1];
        for (int i = 0; i < size; i++) top[size + i] = ext;
      }
    }
    if (cand_left) {
      for (int i = 0; i < size; i++) left[i] = lf_col[(ptrdiff_t)i * lf_step];
    }
    if (cand_bl) {
      int bl = (int)rec->bl_size;
      if (bl > size) bl = size;
      if (bl > 0) {
        for (int i = 0; i < bl; i++) left[size + i] = lf_col[(ptrdiff_t)(size + i) * lf_step];
        int32_t ext = left[size + bl - 1];
        for (int i = bl; i < size; i++) left[size + i] = ext;
      } else {
        int32_t ext = left[size - 1];
        for (int i = 0; i < size; i++) left[size + i] = ext;
      }
    }
  }

  /* Unavailable inference (verbatim pred_template.c) */
  if (!cand_bl) {
    if (cand_left) {
      int32_t v = left[size - 1];
      for (int i = 0; i < size; i++) left[size + i] = v;
    } else if (cand_ul) {
      int32_t v = left[-1];
      for (int i = 0; i < 2 * size; i++) left[i] = v;
      cand_left = 1;
    } else if (cand_up) {
      int32_t v = top[0];
      left[-1] = v;
      for (int i = 0; i < 2 * size; i++) left[i] = v;
      cand_ul = 1; cand_left = 1;
    } else if (cand_ur) {
      int32_t v = top[size];
      for (int i = 0; i < size; i++) top[i] = v;
      left[-1] = v;
      for (int i = 0; i < 2 * size; i++) left[i] = v;
      cand_up = 1; cand_ul = 1; cand_left = 1;
    } else {
      int32_t v = 1 << (bd - 1);
      left[-1] = v;
      for (int i = 0; i < 2 * size; i++) { top[i] = v; left[i] = v; }
    }
  }
  if (!cand_left) {
    int32_t v = left[size];
    for (int i = 0; i < size; i++) left[i] = v;
  }
  if (!cand_ul) left[-1] = left[0];
  if (!cand_up) {
    int32_t v = left[-1];
    for (int i = 0; i < size; i++) top[i] = v;
  }
  if (!cand_ur) {
    int32_t v = top[size - 1];
    for (int i = 0; i < size; i++) top[size + i] = v;
  }
  top[-1] = left[-1];

  const int32_t *tp = top;
  const int32_t *lp = left;

  if (!hdr->intra_smoothing_disabled && rec->c_idx == 0 && rec->mode != 1 && size != 4) {
    int md = iabs_s32((int32_t)rec->mode - 26);
    int mh = iabs_s32((int32_t)rec->mode - 10);
    if ((md < mh ? md : mh) > hv_thresh[rec->log2_sz - 3]) {
      int thresh = 1 << (bd - 5);
      if (hdr->strong_intra_smoothing && rec->log2_sz == 5 &&
          iabs_s32(top[-1]  + top[63]  - 2 * top[31])  < thresh &&
          iabs_s32(left[-1] + left[63] - 2 * left[31]) < thresh) {
        ftop[-1] = top[-1]; ftop[63] = top[63];
        for (int i = 0; i < 63; i++) {
          ftop[i] = ((63 - i) * top[-1]  + (i + 1) * top[63]  + 32) >> 6;
          left[i] = ((63 - i) * left[-1] + (i + 1) * left[63] + 32) >> 6;
        }
        tp = ftop;
      } else {
        int n = 2 * size;
        fleft[n - 1] = left[n - 1];
        ftop[n - 1]  = top[n - 1];
        for (int i = n - 2; i >= 0; i--) {
          fleft[i] = (left[i + 1] + 2 * left[i] + left[i - 1] + 2) >> 2;
          ftop[i]  = (top[i + 1]  + 2 * top[i]  + top[i - 1]  + 2) >> 2;
        }
        fleft[-1] = ftop[-1] = (left[0] + 2 * left[-1] + top[0] + 2) >> 2;
        lp = fleft;
        tp = ftop;
      }
    }
  }

  /* Execute Planar / DC / Angular directly into ctb_dst (SIMD + aligned stores) */
  if (rec->mode == 0) {
    const int sh = rec->log2_sz + 1;
    if (size >= 8) {
      int16_t *tp16 = (int16_t *)(void *)(work + 340);
      for (int x = 0; x < size; x++)
        tp16[x] = (int16_t)tp[x];
      for (int y = 0; y < size; y++) {
        const int32_t wy = size - 1 - y;
        const int32_t base_y = (size - 1) * lp[y] + tp[size] + (y + 1) * lp[size] + size;
        const int32_t dx_y = tp[size] - lp[y];
        const vec_short8 v_wy = spu_splats((int16_t)wy);
        const vec_int4 v_8dx  = spu_splats((int32_t)(8 * dx_y));
        const int32_t dx2 = 2 * dx_y, dx3 = 3 * dx_y, dx4 = 4 * dx_y, dx5 = 5 * dx_y, dx6 = 6 * dx_y, dx7 = 7 * dx_y;
        vec_int4 vacc_e = (vec_int4){ base_y, base_y + dx2, base_y + dx4, base_y + dx6 };
        vec_int4 vacc_o = (vec_int4){ base_y + dx_y, base_y + dx3, base_y + dx5, base_y + dx7 };
        if (bd == 8) {
          uint8_t *dp = ctb_dst + (ptrdiff_t)(by + y) * stride_px + bx;
          if (size >= 16 && (((uintptr_t)dp & 15u) == 0u)) {
            for (int x = 0; x < size; x += 16) {
              vec_short8 v_tp0 = *(const vec_short8 *)(const void *)(tp16 + x);
              vec_int4 ae0 = spu_rlmaska(spu_mhhadd(v_tp0, v_wy, vacc_e), -sh);
              vec_int4 ao0 = spu_rlmaska(spu_madd(v_tp0,   v_wy, vacc_o), -sh);
              vacc_e = spu_add(vacc_e, v_8dx); vacc_o = spu_add(vacc_o, v_8dx);
              vec_short8 r0 = (vec_short8)spu_shuffle((vec_uchar16)ae0, (vec_uchar16)ao0, pat_pack_eo);
              vec_short8 v_tp1 = *(const vec_short8 *)(const void *)(tp16 + x + 8);
              vec_int4 ae1 = spu_rlmaska(spu_mhhadd(v_tp1, v_wy, vacc_e), -sh);
              vec_int4 ao1 = spu_rlmaska(spu_madd(v_tp1,   v_wy, vacc_o), -sh);
              vacc_e = spu_add(vacc_e, v_8dx); vacc_o = spu_add(vacc_o, v_8dx);
              vec_short8 r1 = (vec_short8)spu_shuffle((vec_uchar16)ae1, (vec_uchar16)ao1, pat_pack_eo);
              *(vec_uchar16 *)(void *)(dp + x) = spu_shuffle((vec_uchar16)r0, (vec_uchar16)r1, pat_pack_u8_2);
            }
          } else {
            uint64_t pk_row[4];
            for (int x = 0; x < size; x += 8) {
              vec_short8 v_tp0 = *(const vec_short8 *)(const void *)(tp16 + x);
              vec_int4 ae0 = spu_rlmaska(spu_mhhadd(v_tp0, v_wy, vacc_e), -sh);
              vec_int4 ao0 = spu_rlmaska(spu_madd(v_tp0,   v_wy, vacc_o), -sh);
              vacc_e = spu_add(vacc_e, v_8dx); vacc_o = spu_add(vacc_o, v_8dx);
              vec_short8 r0 = (vec_short8)spu_shuffle((vec_uchar16)ae0, (vec_uchar16)ao0, pat_pack_eo);
              vec_uchar16 pk = spu_shuffle((vec_uchar16)r0, (vec_uchar16)r0, pat_pack_u8_2);
              memcpy(&pk_row, &pk, 8);
              memcpy(dp + x, &pk_row, 8);
            }
          }
        } else {
          uint16_t *dp = (uint16_t *)(void *)ctb_dst + (ptrdiff_t)(by + y) * stride_px + bx;
          if (((uintptr_t)dp & 15u) == 0u) {
            for (int x = 0; x < size; x += 8) {
              vec_short8 v_tp0 = *(const vec_short8 *)(const void *)(tp16 + x);
              vec_int4 ae0 = spu_rlmaska(spu_mhhadd(v_tp0, v_wy, vacc_e), -sh);
              vec_int4 ao0 = spu_rlmaska(spu_madd(v_tp0,   v_wy, vacc_o), -sh);
              vacc_e = spu_add(vacc_e, v_8dx); vacc_o = spu_add(vacc_o, v_8dx);
              *(vec_short8 *)(void *)(dp + x) = (vec_short8)spu_shuffle((vec_uchar16)ae0, (vec_uchar16)ao0, pat_pack_eo);
            }
          } else {
            for (int x = 0; x < size; x += 8) {
              vec_short8 v_tp0 = *(const vec_short8 *)(const void *)(tp16 + x);
              vec_int4 ae0 = spu_rlmaska(spu_mhhadd(v_tp0, v_wy, vacc_e), -sh);
              vec_int4 ao0 = spu_rlmaska(spu_madd(v_tp0,   v_wy, vacc_o), -sh);
              vacc_e = spu_add(vacc_e, v_8dx); vacc_o = spu_add(vacc_o, v_8dx);
              store_u16x8_safe(dp + x, (uint16_t *)(void *)ctb_dst,
                               (vec_short8)spu_shuffle((vec_uchar16)ae0, (vec_uchar16)ao0, pat_pack_eo));
            }
          }
        }
      }
    } else {
      for (int y = 0; y < size; y++) {
        const int32_t wy = size - 1 - y;
        const int32_t base_y = (size - 1) * lp[y] + tp[size] + (y + 1) * lp[size] + size;
        const int32_t dx_y = tp[size] - lp[y];
        if (bd == 8) {
          uint8_t *dp = ctb_dst + (ptrdiff_t)(by + y) * stride_px + bx;
          for (int x = 0, acc = base_y; x < size; x++, acc += dx_y)
            dp[x] = (uint8_t)((acc + wy * tp[x]) >> sh);
        } else {
          uint16_t *dp = (uint16_t *)(void *)ctb_dst + (ptrdiff_t)(by + y) * stride_px + bx;
          for (int x = 0, acc = base_y; x < size; x++, acc += dx_y)
            dp[x] = (uint16_t)((acc + wy * tp[x]) >> sh);
        }
      }
    }
  } else if (rec->mode == 1) {
    int32_t dc = size;
    for (int i = 0; i < size; i++) dc += lp[i] + tp[i];
    dc >>= (rec->log2_sz + 1);
    if (bd == 8) {
      for (int y = 0; y < size; y++)
        memset(ctb_dst + (ptrdiff_t)(by + y) * stride_px + bx, (uint8_t)dc, (size_t)size);
    } else {
      const vec_short8 vdc = spu_splats((int16_t)dc);
      const int use_simd = (size >= 8 && ((bx & 7) == 0));
      for (int y = 0; y < size; y++) {
        uint16_t *dp = (uint16_t *)(void *)ctb_dst + (ptrdiff_t)(by + y) * stride_px + bx;
        int x = 0;
        if (use_simd) {
          for (; x + 8 <= size; x += 8) *(vec_short8 *)(void *)(dp + x) = vdc;
        }
        for (; x < size; x++) dp[x] = (uint16_t)dc;
      }
    }
    if (rec->c_idx == 0 && size < 32) {
      int32_t v00 = (lp[0] + 2 * dc + tp[0] + 2) >> 2;
      if (bd == 8) {
        uint8_t *dp = ctb_dst + (ptrdiff_t)by * stride_px + bx;
        dp[0] = (uint8_t)v00;
        for (int x = 1; x < size; x++) dp[x] = (uint8_t)((tp[x] + 3 * dc + 2) >> 2);
        for (int y = 1; y < size; y++) dp[(ptrdiff_t)y * stride_px] = (uint8_t)((lp[y] + 3 * dc + 2) >> 2);
      } else {
        uint16_t *dp = (uint16_t *)(void *)ctb_dst + (ptrdiff_t)by * stride_px + bx;
        dp[0] = (uint16_t)v00;
        for (int x = 1; x < size; x++) dp[x] = (uint16_t)((tp[x] + 3 * dc + 2) >> 2);
        for (int y = 1; y < size; y++) dp[(ptrdiff_t)y * stride_px] = (uint16_t)((lp[y] + 3 * dc + 2) >> 2);
      }
    }
  } else {
    const int angle = intra_pred_angle[rec->mode - 2];
    const int last = (size * angle) >> 5;
    const int32_t *ref;
    if (rec->mode >= 18) {
      ref = tp - 1;
      if (angle < 0 && last < -1) {
        for (int x = 0; x <= size; x++) ref_tmp[x] = tp[x - 1];
        for (int x = last; x <= -1; x++)
          ref_tmp[x] = lp[-1 + ((x * inv_angle[rec->mode - 11] + 128) >> 8)];
        ref = ref_tmp;
      }
      if (size >= 8) {
        int16_t *rp16_c = (int16_t *)(void *)(work + 372) + 40;
        int idx_min = (angle < 0) ? ((size * angle) >> 5) : 0;
        int idx_max = (angle > 0) ? ((size * angle) >> 5) : 0;
        for (int i = idx_min + 1; i <= idx_max + size + 1; i++)
          rp16_c[i] = (int16_t)ref[i];
        const vec_int4 v_16 = spu_splats((int32_t)16);
        for (int y = 0; y < size; y++) {
          int idx = ((y + 1) * angle) >> 5;
          int fact = ((y + 1) * angle) & 31;
          const int16_t *rp = rp16_c + idx + 1;
          if (bd == 8) {
            uint8_t *dp = ctb_dst + (ptrdiff_t)(by + y) * stride_px + bx;
            if (fact) {
              const vec_short8 vw = splat_pair_s16((int16_t)(32 - fact), (int16_t)fact);
              for (int x = 0; x < size; x += 8) {
                vec_short8 v0 = (vec_short8)load_unaligned_vec16(rp + x);
                vec_short8 v1 = (vec_short8)load_unaligned_vec16(rp + x + 8);
                vec_short8 s1 = spu_shuffle(v0, v1, pat_sh_half[0]);
                vec_short8 ve = spu_shuffle(v0, s1, pat_even_pairs);
                vec_short8 vo = spu_shuffle(v0, s1, pat_odd_pairs);
                vec_int4 ae = spu_rlmaska(spu_madd_pair(ve, vw, v_16), -5);
                vec_int4 ao = spu_rlmaska(spu_madd_pair(vo, vw, v_16), -5);
                vec_short8 r = (vec_short8)spu_shuffle((vec_uchar16)ae, (vec_uchar16)ao, pat_pack_eo);
                vec_uchar16 pk = spu_shuffle((vec_uchar16)r, (vec_uchar16)r, pat_pack_u8_2);
                memcpy(dp + x, &pk, 8);
              }
            } else {
              for (int x = 0; x < size; x += 8) {
                vec_short8 v0 = (vec_short8)load_unaligned_vec16(rp + x);
                vec_uchar16 pk = spu_shuffle((vec_uchar16)v0, (vec_uchar16)v0, pat_pack_u8_2);
                memcpy(dp + x, &pk, 8);
              }
            }
          } else {
            uint16_t *dp = (uint16_t *)(void *)ctb_dst + (ptrdiff_t)(by + y) * stride_px + bx;
            const int is_al16 = (((uintptr_t)dp & 15u) == 0u);
            if (fact) {
              const vec_short8 vw = splat_pair_s16((int16_t)(32 - fact), (int16_t)fact);
              for (int x = 0; x < size; x += 8) {
                vec_short8 v0 = (vec_short8)load_unaligned_vec16(rp + x);
                vec_short8 v1 = (vec_short8)load_unaligned_vec16(rp + x + 8);
                vec_short8 s1 = spu_shuffle(v0, v1, pat_sh_half[0]);
                vec_short8 ve = spu_shuffle(v0, s1, pat_even_pairs);
                vec_short8 vo = spu_shuffle(v0, s1, pat_odd_pairs);
                vec_int4 ae = spu_rlmaska(spu_madd_pair(ve, vw, v_16), -5);
                vec_int4 ao = spu_rlmaska(spu_madd_pair(vo, vw, v_16), -5);
                vec_short8 r = (vec_short8)spu_shuffle((vec_uchar16)ae, (vec_uchar16)ao, pat_pack_eo);
                if (is_al16) *(vec_short8 *)(void *)(dp + x) = r;
                else store_u16x8_safe(dp + x, (uint16_t *)(void *)ctb_dst, r);
              }
            } else {
              for (int x = 0; x < size; x += 8) {
                vec_short8 r = (vec_short8)load_unaligned_vec16(rp + x);
                if (is_al16) *(vec_short8 *)(void *)(dp + x) = r;
                else store_u16x8_safe(dp + x, (uint16_t *)(void *)ctb_dst, r);
              }
            }
          }
        }
      } else {
        for (int y = 0; y < size; y++) {
          int idx = ((y + 1) * angle) >> 5;
          int fact = ((y + 1) * angle) & 31;
          const int32_t *rp = ref + idx + 1;
          if (bd == 8) {
            uint8_t *dp = ctb_dst + (ptrdiff_t)(by + y) * stride_px + bx;
            if (fact) {
              const int w0 = 32 - fact;
              for (int x = 0; x < size; x++) dp[x] = (uint8_t)((w0 * rp[x] + fact * rp[x + 1] + 16) >> 5);
            } else {
              for (int x = 0; x < size; x++) dp[x] = (uint8_t)rp[x];
            }
          } else {
            uint16_t *dp = (uint16_t *)(void *)ctb_dst + (ptrdiff_t)(by + y) * stride_px + bx;
            if (fact) {
              const int w0 = 32 - fact;
              for (int x = 0; x < size; x++) dp[x] = (uint16_t)((w0 * rp[x] + fact * rp[x + 1] + 16) >> 5);
            } else {
              for (int x = 0; x < size; x++) dp[x] = (uint16_t)rp[x];
            }
          }
        }
      }
      if (rec->mode == 26 && rec->c_idx == 0 && size < 32) {
        for (int y = 0; y < size; y++) {
          int32_t v = clamp_i32(tp[0] + ((lp[y] - lp[-1]) >> 1), 0, max_pix);
          if (bd == 8) ctb_dst[(ptrdiff_t)(by + y) * stride_px + bx] = (uint8_t)v;
          else ((uint16_t *)(void *)ctb_dst)[(ptrdiff_t)(by + y) * stride_px + bx] = (uint16_t)v;
        }
      }
    } else {
      ref = lp - 1;
      if (angle < 0 && last < -1) {
        for (int x = 0; x <= size; x++) ref_tmp[x] = lp[x - 1];
        for (int x = last; x <= -1; x++)
          ref_tmp[x] = tp[-1 + ((x * inv_angle[rec->mode - 11] + 128) >> 8)];
        ref = ref_tmp;
      }
      if (angle == 0 && size >= 8) {
        for (int y = 0; y < size; y++) {
          if (bd == 8) {
            memset(ctb_dst + (ptrdiff_t)(by + y) * stride_px + bx, (uint8_t)lp[y], (size_t)size);
          } else {
            uint16_t *dp = (uint16_t *)(void *)ctb_dst + (ptrdiff_t)(by + y) * stride_px + bx;
            const vec_short8 vy = spu_splats((int16_t)lp[y]);
            const int is_al16 = (((uintptr_t)dp & 15u) == 0u);
            for (int x = 0; x < size; x += 8) {
              if (is_al16) *(vec_short8 *)(void *)(dp + x) = vy;
              else store_u16x8_safe(dp + x, (uint16_t *)(void *)ctb_dst, vy);
            }
          }
        }
      } else if (size >= 8) {
        int16_t rp16_buf[128] __attribute__((aligned(16)));
        int16_t *rp16_h = rp16_buf + 40;
        int idx_min = (angle < 0) ? ((size * angle) >> 5) : 0;
        int idx_max = (angle > 0) ? ((size * angle) >> 5) : 0;
        for (int i = idx_min + 1; i <= idx_max + size + 1; i++)
          rp16_h[i] = (int16_t)ref[i];
        const vec_int4 v_16 = spu_splats((int32_t)16);
        for (int y0 = 0; y0 < size; y0 += 8) {
          for (int x0 = 0; x0 < size; x0 += 8) {
            vec_short8 col[8];
            for (int k = 0; k < 8; k++) {
              int x = x0 + k;
              int idx = ((x + 1) * angle) >> 5;
              int fact = ((x + 1) * angle) & 31;
              const int16_t *rp = rp16_h + idx + 1 + y0;
              vec_short8 v0 = (vec_short8)load_unaligned_vec16(rp);
              if (fact) {
                vec_short8 v1 = (vec_short8)load_unaligned_vec16(rp + 8);
                vec_short8 s1 = spu_shuffle(v0, v1, pat_sh_half[0]);
                vec_short8 ve = spu_shuffle(v0, s1, pat_even_pairs);
                vec_short8 vo = spu_shuffle(v0, s1, pat_odd_pairs);
                vec_short8 vw = splat_pair_s16((int16_t)(32 - fact), (int16_t)fact);
                vec_int4 ae = spu_rlmaska(spu_madd_pair(ve, vw, v_16), -5);
                vec_int4 ao = spu_rlmaska(spu_madd_pair(vo, vw, v_16), -5);
                col[k] = (vec_short8)spu_shuffle((vec_uchar16)ae, (vec_uchar16)ao, pat_pack_eo);
              } else {
                col[k] = v0;
              }
            }
            transpose_8x8_s16(col);
            if (bd == 8) {
              for (int r = 0; r < 8; r++) {
                vec_uchar16 pk = spu_shuffle((vec_uchar16)col[r], (vec_uchar16)col[r], pat_pack_u8_2);
                memcpy(ctb_dst + (ptrdiff_t)(by + y0 + r) * stride_px + bx + x0, &pk, 8);
              }
            } else {
              for (int r = 0; r < 8; r++) {
                uint16_t *dp = (uint16_t *)(void *)ctb_dst + (ptrdiff_t)(by + y0 + r) * stride_px + bx + x0;
                if (((uintptr_t)dp & 15u) == 0u) *(vec_short8 *)(void *)dp = col[r];
                else store_u16x8_safe(dp, (uint16_t *)(void *)ctb_dst, col[r]);
              }
            }
          }
        }
      } else {
        for (int x = 0; x < size; x++) {
          int idx = ((x + 1) * angle) >> 5;
          int fact = ((x + 1) * angle) & 31;
          const int32_t *rp = ref + idx + 1;
          if (bd == 8) {
            uint8_t *dp = ctb_dst + (ptrdiff_t)by * stride_px + bx + x;
            if (fact) {
              const int w0 = 32 - fact;
              for (int y = 0; y < size; y++) dp[(ptrdiff_t)y * stride_px] = (uint8_t)((w0 * rp[y] + fact * rp[y + 1] + 16) >> 5);
            } else {
              for (int y = 0; y < size; y++) dp[(ptrdiff_t)y * stride_px] = (uint8_t)rp[y];
            }
          } else {
            uint16_t *dp = (uint16_t *)(void *)ctb_dst + (ptrdiff_t)by * stride_px + bx + x;
            if (fact) {
              const int w0 = 32 - fact;
              for (int y = 0; y < size; y++) dp[(ptrdiff_t)y * stride_px] = (uint16_t)((w0 * rp[y] + fact * rp[y + 1] + 16) >> 5);
            } else {
              for (int y = 0; y < size; y++) dp[(ptrdiff_t)y * stride_px] = (uint16_t)rp[y];
            }
          }
        }
      }
      if (rec->mode == 10 && rec->c_idx == 0 && size < 32) {
        for (int x = 0; x < size; x++) {
          int32_t v = clamp_i32(lp[0] + ((tp[x] - tp[-1]) >> 1), 0, max_pix);
          if (bd == 8) ctb_dst[(ptrdiff_t)by * stride_px + bx + x] = (uint8_t)v;
          else ((uint16_t *)(void *)ctb_dst)[(ptrdiff_t)by * stride_px + bx + x] = (uint16_t)v;
        }
      }
    }
  }
}

/* ---------- Sliding Record Reader ---------- */

typedef struct {
  uint64_t ea_cur;
  uint32_t rem;
  uint32_t pos;
  uint32_t len;
} rec_reader_t;

static void rec_reader_refill(rec_reader_t *r)
{
  if (r->rem == 0)
    return;
  uint32_t chunk = r->rem > 8192u ? 8192u : r->rem;
  uint32_t al = (chunk + 15u) & ~15u;
  uint8_t *buf = hevc_spu_ls_dma;
  uint32_t off = (uint32_t)(r->ea_cur & 15u);
  if (off == 0) {
    spu_dma_get_sync(buf, r->ea_cur, al, 1);
    r->pos = 0;
  } else {
    uint64_t ea_al = r->ea_cur & ~15ULL;
    uint32_t fetch = (off + chunk + 15u) & ~15u;
    if (fetch > 8256u) {
      chunk = 8256u - off - 16u;
      fetch = 8256u;
    }
    spu_dma_get_sync(buf, ea_al, fetch, 1);
    r->pos = off;
  }
  r->len = r->pos + chunk;
  r->ea_cur += chunk;
  r->rem -= chunk;
}

static void rec_reader_init(rec_reader_t *r, uint64_t ea, uint32_t total_bytes)
{
  r->ea_cur = ea;
  r->rem = total_bytes;
  r->pos = 0;
  r->len = 0;
  rec_reader_refill(r);
}

static int rec_read_bytes_slow(rec_reader_t *r, void *out, uint32_t bytes)
{
  uint8_t *dst = (uint8_t *)out;
  while (bytes > 0) {
    if (r->pos >= r->len) {
      if (r->rem == 0) return -1;
      rec_reader_refill(r);
    }
    uint32_t avail = r->len - r->pos;
    uint32_t take = bytes < avail ? bytes : avail;
    memcpy(dst, hevc_spu_ls_dma + r->pos, take);
    r->pos += take;
    dst += take;
    bytes -= take;
  }
  return 0;
}

static inline int rec_read_u8(rec_reader_t *r, uint8_t *out)
{
  if (__builtin_expect(r->pos < r->len, 1)) {
    *out = hevc_spu_ls_dma[r->pos++];
    return 0;
  }
  return rec_read_bytes_slow(r, out, 1u);
}

static int rec_read_bytes(rec_reader_t *r, void *out, uint32_t bytes)
{
  if (__builtin_expect(r->pos + bytes <= r->len, 1)) {
    memcpy(out, hevc_spu_ls_dma + r->pos, bytes);
    r->pos += bytes;
    return 0;
  }
  return rec_read_bytes_slow(r, out, bytes);
}

/* ---------- Top-Level Wavefront Row Reconstruction ---------- */

void hevc_spu_recon_rows(const hevc_spu_job_t *job)
{
  uint32_t t_start = recon_ticks();
  uint32_t tk_wait_top = 0, tk_mc = 0, tk_intra = 0, tk_tu = 0, tk_putl = 0, tk_ctus = 0;

  hevc_spu_recon_hdr_t *hdr = (hevc_spu_recon_hdr_t *)(void *)(hevc_spu_sao_dst + OFF_HDR);
  spu_dma_get_sync(hdr, job->recon_hdr_ea, sizeof(*hdr), 0);

  uint8_t *ctb_y  = hevc_spu_ls_pix + OFF_CTB_Y;
  uint8_t *ctb_cb = hevc_spu_ls_pix + OFF_CTB_CB;
  uint8_t *ctb_cr = hevc_spu_ls_pix + OFF_CTB_CR;

  uint8_t *top_y  = hevc_spu_sao_src + OFF_TOP_Y;
  uint8_t *top_cb = hevc_spu_sao_src + OFF_TOP_CB;
  uint8_t *top_cr = hevc_spu_sao_src + OFF_TOP_CR;
  uint8_t *left_y  = hevc_spu_sao_src + OFF_LEFT_Y;
  uint8_t *left_cb = hevc_spu_sao_src + OFF_LEFT_CB;
  uint8_t *left_cr = hevc_spu_sao_src + OFF_LEFT_CR;
  uint32_t *prog_out  = (uint32_t *)(void *)(hevc_spu_sao_dst + OFF_PROG_LINE);
  uint32_t *prog_in   = (uint32_t *)(void *)(hevc_spu_sao_dst + OFF_PROG_LINE + 16u);
  hevc_spu_ctu_entry_t *ctu_row = (hevc_spu_ctu_entry_t *)(void *)(hevc_spu_sao_src + OFF_CTU_TAB);
  int16_t *tu_pay = (int16_t *)(void *)(hevc_spu_sao_src + OFF_TU_COEFFS);

  const int ctb_sz = 1 << job->log2_ctb_size;
  const int ctb_c_sz = ctb_sz >> 1;
  const int bd = (int)job->bit_depth;
  const int bpp = (bd > 8) ? 2 : 1;
  const int w_y = (int)job->width, h_y = (int)job->height;
  const int w_c = (w_y + 1) >> 1, h_c = (h_y + 1) >> 1;
  const uint64_t ctr_ea = ((uint64_t)job->pad[3] << 32) | (uint64_t)job->pad[2];
  const uint32_t step = job->ctb_y_step ? job->ctb_y_step : 1u;

  int ctb_put_pending = 0;

  for (uint32_t cy = ctr_ea ? spu_dma_fetch_add32(ctr_ea, 1u, ls_rec_atomic) : job->ctb_y_start;
       cy < job->ctb_height;
       cy = ctr_ea ? spu_dma_fetch_add32(ctr_ea, 1u, ls_rec_atomic) : (cy + step)) {
    uint64_t ctu_row_ea = job->ctu_tab_ea + (uint64_t)cy * job->ctb_width * sizeof(hevc_spu_ctu_entry_t);
    uint32_t tab_bytes = (uint32_t)(job->ctb_width * sizeof(hevc_spu_ctu_entry_t));
    if (((ctu_row_ea | (uint64_t)tab_bytes) & 15ULL) == 0ULL) {
      spu_dma_get_sync(ctu_row, ctu_row_ea, tab_bytes, 0);
    } else {
      const uint8_t *sp = spu_dma_get_unaligned(hevc_spu_sao_dst + OFF_EDGE_SCR, ctu_row_ea, tab_bytes, 0);
      memcpy(ctu_row, sp, tab_bytes);
    }

    for (uint32_t cx = 0; cx < job->ctb_width; cx++) {
      const int x0 = (int)cx * ctb_sz;
      const int y0 = (int)cy * ctb_sz;
      const int cw = (w_y - x0 < ctb_sz) ? (w_y - x0) : ctb_sz;
      const int ch = (h_y - y0 < ctb_sz) ? (h_y - y0) : ctb_sz;
      const int x0_c = x0 >> 1, y0_c = y0 >> 1;
      const int cw_c = (w_c - x0_c < ctb_c_sz) ? (w_c - x0_c) : ctb_c_sz;
      const int ch_c = (h_c - y0_c < ctb_c_sz) ? (h_c - y0_c) : ctb_c_sz;
      int top_ready = 0;
      tk_ctus++;

      /* Execute CTU command stream (wait for wavefront & fetch top_row lazily on first Intra) */
      const hevc_spu_ctu_entry_t *ent = &ctu_row[cx];
      if (ent->bytes > 0) {
        rec_reader_t rr;
        rec_reader_init(&rr, job->rec_ea + ent->off, ent->bytes);
        uint8_t op;
        while (rec_read_u8(&rr, &op) == 0) {
          if (op == HEVC_REC_OP_END)
            break;
          if (op == HEVC_REC_OP_INTER) {
            hevc_rec_inter_t ri;
            ri.op = op;
            if (rec_read_bytes(&rr, &ri.flags, sizeof(ri) - 1u) != 0) break;
            uint32_t t0 = recon_ticks();
            spu_mc_cu(ctb_y, ctb_cb, ctb_cr, ctb_sz, ctb_c_sz, hdr, job,
                      w_y, h_y, w_c, h_c, x0, y0, &ri, &ctb_put_pending);
            tk_mc += t0 - recon_ticks();
          } else if (op == HEVC_REC_OP_INTRA) {
            hevc_rec_intra_t in;
            in.op = op;
            if (rec_read_bytes(&rr, &in.c_idx, sizeof(in) - 1u) != 0) break;
            if (cy > 0 && !top_ready) {
              uint32_t tw0 = recon_ticks();
              top_ready = 1;
              uint32_t need = (cx + 2u <= job->ctb_width) ? (cx + 2u) : job->ctb_width;
              uint64_t prev_prog_ea = job->row_prog_ea + (uint64_t)(cy - 1u) * 128u;
              for (;;) {
                spu_dma_get_sync(prog_in, prev_prog_ea, 16u, 0);
                if (prog_in[0] >= need)
                  break;
                for (volatile int spin = 0; spin < 256; spin++) {}
              }
              int tx_start = (x0 > 0) ? (x0 - 1) : 0;
              int tx_end = x0 + 2 * ctb_sz;
              if (tx_end > w_y) tx_end = w_y;
              int tlen = tx_end - tx_start;
              uint8_t *scr = hevc_spu_sao_dst + OFF_EDGE_SCR;
              const uint8_t *sp = spu_dma_get_unaligned_async(scr, job->data_ea[0] + (int64_t)(y0 - 1) * job->linesize[0] + (int64_t)tx_start * bpp, (uint32_t)tlen * (uint32_t)bpp, 0);

              int txc_start = (x0_c > 0) ? (x0_c - 1) : 0;
              int txc_end = x0_c + 2 * ctb_c_sz;
              if (txc_end > w_c) txc_end = w_c;
              int tclen = txc_end - txc_start;
              const uint8_t *sp_cb = spu_dma_get_unaligned_async(scr + 320, job->data_ea[1] + (int64_t)(y0_c - 1) * job->linesize[1] + (int64_t)txc_start * bpp, (uint32_t)tclen * (uint32_t)bpp, 1);
              const uint8_t *sp_cr = spu_dma_get_unaligned_async(scr + 640, job->data_ea[2] + (int64_t)(y0_c - 1) * job->linesize[2] + (int64_t)txc_start * bpp, (uint32_t)tclen * (uint32_t)bpp, 2);

              spu_dma_wait_mask(7u);
              memcpy(top_y + ((x0 > 0 ? 0 : 1) * bpp), sp, (size_t)tlen * (size_t)bpp);
              memcpy(top_cb + ((x0_c > 0 ? 0 : 1) * bpp), sp_cb, (size_t)tclen * (size_t)bpp);
              memcpy(top_cr + ((x0_c > 0 ? 0 : 1) * bpp), sp_cr, (size_t)tclen * (size_t)bpp);

              memcpy(left_y,  top_y,  (size_t)bpp);
              memcpy(left_cb, top_cb, (size_t)bpp);
              memcpy(left_cr, top_cr, (size_t)bpp);
              tk_wait_top += tw0 - recon_ticks();
            }
            wait_ctb_put(&ctb_put_pending);
            uint32_t ti0 = recon_ticks();
            if (in.c_idx == 0)
              spu_exec_intra(ctb_y, ctb_sz, bd, top_y, left_y, hdr, &in);
            else if (in.c_idx == 1)
              spu_exec_intra(ctb_cb, ctb_c_sz, bd, top_cb, left_cb, hdr, &in);
            else
              spu_exec_intra(ctb_cr, ctb_c_sz, bd, top_cr, left_cr, hdr, &in);
            tk_intra += ti0 - recon_ticks();
          } else if (op == HEVC_REC_OP_TU) {
            hevc_rec_tu_t tu;
            tu.op = op;
            if (rec_read_bytes(&rr, &tu.c_idx, sizeof(tu) - 1u) != 0) break;
            if (tu.kind == HEVC_TU_KIND_SPARSE) {
              uint32_t n_sp = (uint16_t)tu.dc_val;
              uint32_t *sp_buf = (uint32_t *)(void *)(hevc_spu_sao_dst + OFF_EDGE_SCR);
              int sz_t = 1 << tu.log2_sz;
              int n_vec = (sz_t * sz_t) >> 3;
              vec_short8 *vp = (vec_short8 *)(void *)tu_pay;
              const vec_short8 v_z = spu_splats((int16_t)0);
              for (int vi = 0; vi < n_vec; vi++)
                vp[vi] = v_z;
              while (n_sp > 0u) {
                uint32_t chk = n_sp > 512u ? 512u : n_sp;
                if (rec_read_bytes(&rr, sp_buf, chk * 4u) != 0) break;
                for (uint32_t k = 0; k < chk; k++) {
                  uint32_t e = sp_buf[k];
                  tu_pay[e >> 16] = (int16_t)(e & 0xFFFFu);
                }
                n_sp -= chk;
              }
              if (n_sp != 0u) break;
              tu.kind = tu.pad;
              tu.nz_rows = (uint8_t)sz_t;
            } else if (tu.nz_rows > 0) {
              uint32_t pay_b = (uint32_t)tu.nz_rows * (1u << tu.log2_sz) * 2u;
              if (rec_read_bytes(&rr, tu_pay, pay_b) != 0) break;
            }
            wait_ctb_put(&ctb_put_pending);
            uint32_t tt0 = recon_ticks();
            if (tu.c_idx == 0)
              spu_exec_tu(ctb_y, ctb_sz, bd, &tu, tu_pay);
            else if (tu.c_idx == 1)
              spu_exec_tu(ctb_cb, ctb_c_sz, bd, &tu, tu_pay);
            else
              spu_exec_tu(ctb_cr, ctb_c_sz, bd, &tu, tu_pay);
            tk_tu += tt0 - recon_ticks();
          } else if (op == HEVC_REC_OP_PCM) {
            hevc_rec_pcm_t pcm;
            pcm.op = op;
            if (rec_read_bytes(&rr, &pcm.x0, sizeof(pcm) - 1u) != 0) break;
            wait_ctb_put(&ctb_put_pending);
            int psz = 1 << pcm.log2_cb;
            int cpsz = psz >> 1;
            uint32_t yb = (uint32_t)psz * (uint32_t)psz * (uint32_t)bpp;
            uint32_t cb = (uint32_t)cpsz * (uint32_t)cpsz * (uint32_t)bpp;
            uint8_t *pbuf = (uint8_t *)tu_pay;
            for (int r = 0; r < psz; r++) {
              if (rec_read_bytes(&rr, pbuf, (uint32_t)psz * (uint32_t)bpp) != 0) break;
              memcpy(ctb_y + ((ptrdiff_t)(pcm.y0 + r) * ctb_sz + pcm.x0) * bpp, pbuf, (size_t)psz * (size_t)bpp);
            }
            if (job->chroma_format_idc) {
              for (int r = 0; r < cpsz; r++) {
                if (rec_read_bytes(&rr, pbuf, (uint32_t)cpsz * (uint32_t)bpp) != 0) break;
                memcpy(ctb_cb + ((ptrdiff_t)((pcm.y0 >> 1) + r) * ctb_c_sz + (pcm.x0 >> 1)) * bpp, pbuf, (size_t)cpsz * (size_t)bpp);
              }
              for (int r = 0; r < cpsz; r++) {
                if (rec_read_bytes(&rr, pbuf, (uint32_t)cpsz * (uint32_t)bpp) != 0) break;
                memcpy(ctb_cr + ((ptrdiff_t)((pcm.y0 >> 1) + r) * ctb_c_sz + (pcm.x0 >> 1)) * bpp, pbuf, (size_t)cpsz * (size_t)bpp);
              }
            }
            (void)yb; (void)cb;
          } else {
            break;
          }
        }
      }

      wait_ctb_put(&ctb_put_pending);

      /* Save rightmost column into left_col for (cx + 1, cy) */
      if (cx + 1u < job->ctb_width) {
        if (bpp == 1) {
          for (int r = 0; r < ch; r++)
            left_y[1 + r] = ctb_y[(ptrdiff_t)r * ctb_sz + (cw - 1)];
          for (int r = 0; r < ch_c; r++) {
            left_cb[1 + r] = ctb_cb[(ptrdiff_t)r * ctb_c_sz + (cw_c - 1)];
            left_cr[1 + r] = ctb_cr[(ptrdiff_t)r * ctb_c_sz + (cw_c - 1)];
          }
        } else {
          const uint16_t *cy16 = (const uint16_t *)(const void *)ctb_y;
          const uint16_t *cb16 = (const uint16_t *)(const void *)ctb_cb;
          const uint16_t *cr16 = (const uint16_t *)(const void *)ctb_cr;
          uint16_t *ly16 = (uint16_t *)(void *)left_y;
          uint16_t *lb16 = (uint16_t *)(void *)left_cb;
          uint16_t *lr16 = (uint16_t *)(void *)left_cr;
          for (int r = 0; r < ch; r++)
            ly16[1 + r] = cy16[(ptrdiff_t)r * ctb_sz + (cw - 1)];
          for (int r = 0; r < ch_c; r++) {
            lb16[1 + r] = cb16[(ptrdiff_t)r * ctb_c_sz + (cw_c - 1)];
            lr16[1 + r] = cr16[(ptrdiff_t)r * ctb_c_sz + (cw_c - 1)];
          }
        }
      }

      uint32_t tp0 = recon_ticks();
      /* Async DMA finished CTB back to cur_frame using tag 4 + dedicated ls_put_lst */
      uint32_t row_bytes_y = (uint32_t)cw * (uint32_t)bpp;
      uint32_t row_bytes_c = (uint32_t)cw_c * (uint32_t)bpp;
      uint64_t dst_y0 = job->data_ea[0] + (int64_t)y0 * job->linesize[0] + (int64_t)x0 * bpp;
      uint64_t dst_cb0 = job->data_ea[1] + (int64_t)y0_c * job->linesize[1] + (int64_t)x0_c * bpp;
      uint64_t dst_cr0 = job->data_ea[2] + (int64_t)y0_c * job->linesize[2] + (int64_t)x0_c * bpp;
      mfc_list_element_t *lst_y  = ls_put_lst;
      mfc_list_element_t *lst_cb = ls_put_lst + 64;
      mfc_list_element_t *lst_cr = ls_put_lst + 96;
      uint8_t *scr = hevc_spu_sao_dst + OFF_EDGE_SCR;
      int all_aligned = (cw == ctb_sz && ((dst_y0 | (uint64_t)job->linesize[0] | row_bytes_y) & 15ULL) == 0ULL);

      if (all_aligned) {
        for (int r = 0; r < ch; r++) {
          lst_y[r].notify = 0; lst_y[r].reserved = 0;
          lst_y[r].size = row_bytes_y;
          lst_y[r].eal = (uint32_t)(dst_y0 + (uint64_t)r * (uint64_t)job->linesize[0]);
        }
        mfc_putl(ctb_y, dst_y0, lst_y, (uint32_t)ch * (uint32_t)sizeof(mfc_list_element_t), 4, 0, 0);
      } else {
        for (int r = 0; r < ch; r++) {
          spu_dma_put_unaligned(scr, dst_y0 + (int64_t)r * job->linesize[0],
                                ctb_y + (ptrdiff_t)r * ctb_sz * bpp, row_bytes_y, 4);
        }
      }

      if (job->chroma_format_idc) {
        if (cw_c == ctb_c_sz && ((dst_cb0 | (uint64_t)job->linesize[1] | row_bytes_c) & 15ULL) == 0ULL) {
          for (int r = 0; r < ch_c; r++) {
            lst_cb[r].notify = 0; lst_cb[r].reserved = 0;
            lst_cb[r].size = row_bytes_c;
            lst_cb[r].eal = (uint32_t)(dst_cb0 + (uint64_t)r * (uint64_t)job->linesize[1]);
          }
          mfc_putl(ctb_cb, dst_cb0, lst_cb, (uint32_t)ch_c * (uint32_t)sizeof(mfc_list_element_t), 4, 0, 0);
          for (int r = 0; r < ch_c; r++) {
            lst_cr[r].notify = 0; lst_cr[r].reserved = 0;
            lst_cr[r].size = row_bytes_c;
            lst_cr[r].eal = (uint32_t)(dst_cr0 + (uint64_t)r * (uint64_t)job->linesize[2]);
          }
          mfc_putl(ctb_cr, dst_cr0, lst_cr, (uint32_t)ch_c * (uint32_t)sizeof(mfc_list_element_t), 4, 0, 0);
        } else {
          for (int r = 0; r < ch_c; r++) {
            spu_dma_put_unaligned(scr, dst_cb0 + (int64_t)r * job->linesize[1],
                                  ctb_cb + (ptrdiff_t)r * ctb_c_sz * bpp, row_bytes_c, 4);
            spu_dma_put_unaligned(scr, dst_cr0 + (int64_t)r * job->linesize[2],
                                  ctb_cr + (ptrdiff_t)r * ctb_c_sz * bpp, row_bytes_c, 4);
          }
          all_aligned = 0;
        }
      }

      /* Publish Wavefront progress using barrier put on tag 4 (separate prog_out avoids prog_in clobber!) */
      prog_out[0] = cx + 1u;
      spu_dma_putb_async(prog_out, job->row_prog_ea + (uint64_t)cy * 128u, 16u, 4);
      if (all_aligned) {
        ctb_put_pending = 1;
      } else {
        spu_dma_wait(4);
      }
      tk_putl += tp0 - recon_ticks();
    }
    wait_ctb_put(&ctb_put_pending);
  }
  uint64_t prof_ea = ((uint64_t)job->pad[1] << 32) | (uint64_t)job->pad[0];
  if (prof_ea != 0ULL) {
    uint32_t *prof = (uint32_t *)(void *)(hevc_spu_sao_dst + OFF_EDGE_SCR);
    prof[0] = t_start - recon_ticks();
    prof[1] = tk_wait_top;
    prof[2] = tk_mc;
    prof[3] = tk_intra;
    prof[4] = tk_tu;
    prof[5] = tk_putl;
    prof[6] = tk_ctus;
    prof[7] = 0u;
    spu_dma_put_sync(prof, prof_ea, 32u, 0);
  }
}
