/*
 * Cell SPU SIMD HEVC Sample Adaptive Offset (SAO) Filter (8-bit & 10-bit 4:2:0)
 *
 * Implements bit-exact ITU-T H.265 / FFmpeg SAO Band and Edge filters across
 * CTB row stripes in parallel across up to 6 Cell SPEs. Uses pre-SAO top/bottom
 * border snapshots (`sao_hborder_ea`) so concurrent SPEs never race on CTB
 * row boundaries.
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
#include <stdint.h>
#include <string.h>
#include <spu_intrinsics.h>

#include "hevc_spu_job.h"
#include "spu_dma.h"

#define SAO_MAX_CTB_W  64
#define SAO_LS_STRIDE  160 /* Bytes per row in LS tile: 16 left pad + up to 65*2 + pad, multiple of 16 */
#define SAO_LS_ROWS    68  /* 1 top border + 64 CTB rows + 1 bottom border + 2 pad */

#ifdef HEVC_SAO_ENT
/* Reuse Entropy SPE scratch union (zero extra .bss) */
extern void hevc_ent_get_sao_arenas(uint8_t **src, uint8_t **dst, uint8_t **pix, uint8_t **dma);
static uint8_t *ent_sao_src;
static uint8_t *ent_sao_dst;
static uint8_t *ent_sao_pix;
static uint8_t *ent_sao_dma;
#define hevc_spu_sao_src ent_sao_src
#define hevc_spu_sao_dst ent_sao_dst
#define hevc_spu_ls_pix  ent_sao_pix
#define hevc_spu_ls_dma  ent_sao_dma
#define SAO_TILE_ATTR __attribute__((noinline, optimize("O2")))
#else
/* Shared SPU scratch buffers for SAO and RSX Pack passes (~21.7 KB) */
uint8_t hevc_spu_sao_src[SAO_LS_ROWS * SAO_LS_STRIDE] __attribute__((aligned(16)));
uint8_t hevc_spu_sao_dst[SAO_LS_ROWS * SAO_LS_STRIDE] __attribute__((aligned(16)));

/* Reuse Deblock LS arena (`41,472` B + `8,256` B DMA) when SAO is active */
extern uint8_t hevc_spu_ls_pix[] __attribute__((aligned(16)));
extern uint8_t hevc_spu_ls_dma[] __attribute__((aligned(16)));
#define SAO_TILE_ATTR __attribute__((noinline))
#endif

#define ls_row_dma   hevc_spu_ls_dma
#define ls_hb_top    (hevc_spu_ls_pix)
#define ls_hb_bot    (hevc_spu_ls_pix + 8256)
#define ls_sao_prev  ((hevc_spu_sao_ctb_t *)(void *)(hevc_spu_ls_pix + 16512))
#define ls_sao_curr  ((hevc_spu_sao_ctb_t *)(void *)(hevc_spu_ls_pix + 22656))
#define ls_sao_next  ((hevc_spu_sao_ctb_t *)(void *)(hevc_spu_ls_pix + 28800))
#define ls_pcm_row   (hevc_spu_ls_pix + 34944)
static int16_t            ls_left_col[SAO_LS_ROWS]        __attribute__((aligned(16)));
static uint32_t           ls_sao_atomic[32]               __attribute__((aligned(128)));

static inline int clip_i32(int v, int lo, int hi)
{
  return v < lo ? lo : (v > hi ? hi : v);
}

static inline vec_short8 spu_clip_s16(vec_short8 v, vec_short8 lo, vec_short8 hi)
{
  v = spu_sel(v, lo, spu_cmpgt(lo, v));
  v = spu_sel(v, hi, spu_cmpgt(v, hi));
  return v;
}

static inline int get_sao_pix(const uint8_t *base, int stride, int pshift, int x, int y)
{
  const uint8_t *row = base + (y + 1) * stride;
  if (pshift)
    return ((const uint16_t *)(row + 16))[x];
  return row[16 + x];
}

static inline void set_sao_pix(uint8_t *base, int stride, int pshift, int x, int y, int val)
{
  uint8_t *row = base + (y + 1) * stride;
  if (pshift)
    ((uint16_t *)(row + 16))[x] = (uint16_t)val;
  else
    row[16 + x] = (uint8_t)val;
}

static void fetch_sao_ctb_row(uint64_t sao_ea, int ctb_w, int ctb_y, hevc_spu_sao_ctb_t *dst)
{
  uint32_t bytes = (uint32_t)ctb_w * (uint32_t)sizeof(hevc_spu_sao_ctb_t);
  uint64_t ea    = sao_ea + (uint64_t)ctb_y * bytes;
  uint8_t *raw   = spu_dma_get_unaligned(ls_row_dma, ea, bytes, SPU_DMA_TAG);
  memcpy(dst, raw, bytes);
}

/*
 * Computes SAO edge flags [0]=left, [1]=top, [2]=right, [3]=bottom matching
 * FFmpeg's sao_filter_CTB() boundary/slice/tile rules.
 */
static void compute_sao_edges(const hevc_spu_job_t *j, int rx, int ry, uint8_t edges[4])
{
  const hevc_spu_sao_ctb_t *cur = &ls_sao_curr[rx];
  const int ctb_w = (int)j->ctb_width;
  const int ctb_h = (int)j->ctb_height;
  const int tiles = (int)j->tiles_enabled && !j->loop_filter_across_tiles;

  /* Left edge */
  edges[0] = (rx == 0);
  if (!edges[0]) {
    const hevc_spu_sao_ctb_t *left = &ls_sao_curr[rx - 1];
    if (tiles && cur->tile_id != left->tile_id)
      edges[0] = 1;
    else if (!cur->filter_slice_edges && cur->slice_addr != left->slice_addr)
      edges[0] = 1;
  }

  /* Top edge */
  edges[1] = (ry == 0);
  if (!edges[1]) {
    const hevc_spu_sao_ctb_t *top = &ls_sao_prev[rx];
    if (tiles && cur->tile_id != top->tile_id)
      edges[1] = 1;
    else if (!cur->filter_slice_edges && cur->slice_addr != top->slice_addr)
      edges[1] = 1;
  }

  /* Right edge */
  edges[2] = (rx == ctb_w - 1);
  if (!edges[2]) {
    const hevc_spu_sao_ctb_t *right = &ls_sao_curr[rx + 1];
    if (tiles && cur->tile_id != right->tile_id)
      edges[2] = 1;
    else if (!right->filter_slice_edges && cur->slice_addr != right->slice_addr)
      edges[2] = 1;
  }

  /* Bottom edge */
  edges[3] = (ry == ctb_h - 1);
  if (!edges[3]) {
    const hevc_spu_sao_ctb_t *bot = &ls_sao_next[rx];
    if (tiles && cur->tile_id != bot->tile_id)
      edges[3] = 1;
    else if (!bot->filter_slice_edges && cur->slice_addr != bot->slice_addr)
      edges[3] = 1;
  }
}

static void SAO_TILE_ATTR sao_band_filter_tile(int w, int h, int pshift, int bit_depth,
                                 const int16_t offset_val[5], uint8_t band_position)
{
  const int max_pix = (1 << bit_depth) - 1;
  const int shift   = bit_depth - 5;
  int16_t offset_table[32];

  for (int i = 0; i < 32; i++)
    offset_table[i] = 0;
  for (int k = 0; k < 4; k++)
    offset_table[(k + band_position) & 31] = offset_val[k + 1];

  const vec_short8 v_zero = spu_splats((int16_t)0);
  const vec_short8 v_max  = spu_splats((int16_t)max_pix);

  if (pshift == 0) {
    int8_t off_8[32] __attribute__((aligned(16)));
    for (int i = 0; i < 32; i++)
      off_8[i] = (int8_t)offset_table[i];
    const vec_uchar16 v_tab0 = *(const vec_uchar16 *)(const void *)off_8;
    const vec_uchar16 v_tab1 = *(const vec_uchar16 *)(const void *)(off_8 + 16);
    const vec_ushort8 v_u5   = spu_splats((uint16_t)0x1F1Fu);
    const vec_uchar16 v_127  = spu_splats((uint8_t)127);
    const vec_short8  v_max8 = spu_splats((int16_t)255);
#if !defined(__SPU__) && defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
    const vec_uchar16 v_hi8  = (vec_uchar16){0,16, 1,17, 2,18, 3,19, 4,20, 5,21, 6,22, 7,23};
    const vec_uchar16 v_lo8  = (vec_uchar16){8,24, 9,25, 10,26, 11,27, 12,28, 13,29, 14,30, 15,31};
    const vec_uchar16 v_pk8  = (vec_uchar16){0, 2, 4, 6, 8,10,12,14, 16,18,20,22,24,26,28,30};
#else
    const vec_uchar16 v_hi8  = (vec_uchar16){16,0, 17,1, 18,2, 19,3, 20,4, 21,5, 22,6, 23,7};
    const vec_uchar16 v_lo8  = (vec_uchar16){24,8, 25,9, 26,10, 27,11, 28,12, 29,13, 30,14, 31,15};
    const vec_uchar16 v_pk8  = (vec_uchar16){1, 3, 5, 7, 9,11,13,15, 17,19,21,23,25,27,29,31};
#endif
    for (int y = 0; y < h; y++) {
      uint8_t *srow = hevc_spu_sao_src + (y + 1) * SAO_LS_STRIDE + 16;
      uint8_t *drow = hevc_spu_sao_dst + (y + 1) * SAO_LS_STRIDE + 16;
      int x = 0;
      for (; x + 16 <= w; x += 16) {
        vec_uchar16 vpx = *(const vec_uchar16 *)(const void *)(srow + x);
        vec_uchar16 idx = (vec_uchar16)spu_and(spu_rlmask((vec_ushort8)vpx, -shift), v_u5);
        vec_uchar16 vof = spu_shuffle(v_tab0, v_tab1, idx);
        vec_uchar16 vof_neg = (vec_uchar16)spu_cmpgt(vof, v_127);
        vec_short8 p0 = (vec_short8)spu_shuffle(vpx, (vec_uchar16)v_zero, v_hi8);
        vec_short8 p1 = (vec_short8)spu_shuffle(vpx, (vec_uchar16)v_zero, v_lo8);
        vec_short8 o0 = (vec_short8)spu_shuffle(vof, vof_neg, v_hi8);
        vec_short8 o1 = (vec_short8)spu_shuffle(vof, vof_neg, v_lo8);
        p0 = spu_clip_s16(spu_add(p0, o0), v_zero, v_max8);
        p1 = spu_clip_s16(spu_add(p1, o1), v_zero, v_max8);
        *(vec_uchar16 *)(void *)(drow + x) = spu_shuffle((vec_uchar16)p0, (vec_uchar16)p1, v_pk8);
      }
      for (; x < w; x++) {
        uint8_t px = srow[x];
        drow[x] = (uint8_t)clip_i32((int)px + offset_table[px >> shift], 0, 255);
      }
    }
  } else {
    int16_t band_off[8] __attribute__((aligned(16))) = {
      offset_val[1], offset_val[2], offset_val[3], offset_val[4], 0, 0, 0, 0
    };
    const vec_short8 v_band_off = *(const vec_short8 *)band_off;
    const vec_ushort8 v_bp = spu_splats((uint16_t)band_position);
    const vec_ushort8 v_31 = spu_splats((uint16_t)31);
    const vec_ushort8 v_3  = spu_splats((uint16_t)3);
    const vec_ushort8 v_4  = spu_splats((uint16_t)4);
#if !defined(__SPU__) && defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
    const vec_uchar16 v_lo_byte = (vec_uchar16){ 0, 0, 2, 2, 4, 4, 6, 6, 8, 8, 10, 10, 12, 12, 14, 14 };
#else
    const vec_uchar16 v_lo_byte = (vec_uchar16){ 1, 1, 3, 3, 5, 5, 7, 7, 9, 9, 11, 11, 13, 13, 15, 15 };
#endif
    const vec_uchar16 v_hi_lo   = (vec_uchar16){ 0, 1, 0, 1, 0, 1, 0, 1, 0, 1,  0,  1,  0,  1,  0,  1 };

    for (int y = 0; y < h; y++) {
      const uint16_t *srow = (const uint16_t *)(hevc_spu_sao_src + (y + 1) * SAO_LS_STRIDE + 16);
      uint16_t *drow       = (uint16_t *)(hevc_spu_sao_dst + (y + 1) * SAO_LS_STRIDE + 16);
      int x = 0;
      for (; x + 8 <= w; x += 8) {
        vec_short8 vp = *(const vec_short8 *)(srow + x);
        vec_ushort8 idx = spu_and(spu_rlmask((vec_ushort8)vp, -shift), v_31);
        vec_ushort8 rel = spu_and(spu_sub(idx, v_bp), v_31);
        vec_ushort8 cl  = spu_sel(rel, v_4, spu_cmpgt(rel, v_3));
        vec_ushort8 c2  = spu_add(cl, cl);
        vec_uchar16 pat = spu_or(spu_shuffle((vec_uchar16)c2, (vec_uchar16)c2, v_lo_byte), v_hi_lo);
        vec_short8 vo   = (vec_short8)spu_shuffle((vec_uchar16)v_band_off, (vec_uchar16)v_band_off, pat);
        vec_short8 vr   = spu_clip_s16(spu_add(vp, vo), v_zero, v_max);
        *(vec_short8 *)(drow + x) = vr;
      }
      for (; x < w; x++) {
        int px = srow[x];
        drow[x] = (uint16_t)clip_i32(px + offset_table[(px >> shift) & 31], 0, max_pix);
      }
    }
  }
}

/*
 * Vectorized SAO Edge Offset filter for 8-bit and 10-bit tiles.
 * Source layout in `hevc_spu_sao_src`: row `(y + 1)` holds image line `y`,
 * with column `0` placed at byte offset 16 so neighbor reads at `x = -1`
 * stay inside the 16-byte padded row.
 */
static void SAO_TILE_ATTR sao_edge_filter_tile(int w, int h, int pshift, int bit_depth,
                                 const int16_t offset_val[5], uint8_t eo,
                                 const uint8_t edges[4])
{
  static const int8_t pos[4][2][2] = {
    { { -1,  0 }, {  1,  0 } }, /* Horizontal */
    { {  0, -1 }, {  0,  1 } }, /* Vertical   */
    { { -1, -1 }, {  1,  1 } }, /* 135 deg    */
    { {  1, -1 }, { -1,  1 } }, /* 45 deg     */
  };

  /* Only copy the 1-pixel border strips that EO filtering does not overwrite */
  int x_start = 0, x_end = w;
  int y_start = 0, y_end = h;
  if (eo == 0 || eo >= 2) {
    if (edges[0]) x_start = 1;
    if (edges[2]) x_end   = w - 1;
  }
  if (eo >= 1) {
    if (edges[1]) y_start = 1;
    if (edges[3]) y_end   = h - 1;
  }
  if (x_start >= x_end || y_start >= y_end) {
    for (int y = 0; y < h; y++) {
      const uint8_t *srow = hevc_spu_sao_src + (y + 1) * SAO_LS_STRIDE + 16;
      uint8_t *drow       = hevc_spu_sao_dst + (y + 1) * SAO_LS_STRIDE + 16;
      memcpy(drow, srow, (size_t)w << pshift);
    }
    return;
  }
  if (y_start > 0)
    memcpy(hevc_spu_sao_dst + SAO_LS_STRIDE + 16,
           hevc_spu_sao_src + SAO_LS_STRIDE + 16, (size_t)w << pshift);
  if (y_end < h)
    memcpy(hevc_spu_sao_dst + h * SAO_LS_STRIDE + 16,
           hevc_spu_sao_src + h * SAO_LS_STRIDE + 16, (size_t)w << pshift);
  if (x_start > 0) {
    for (int y = y_start; y < y_end; y++) {
      const uint8_t *sr = hevc_spu_sao_src + (y + 1) * SAO_LS_STRIDE + 16;
      uint8_t *dr       = hevc_spu_sao_dst + (y + 1) * SAO_LS_STRIDE + 16;
      if (pshift) ((uint16_t *)dr)[0] = ((const uint16_t *)sr)[0];
      else        dr[0] = sr[0];
    }
  }
  if (x_end < w) {
    for (int y = y_start; y < y_end; y++) {
      const uint8_t *sr = hevc_spu_sao_src + (y + 1) * SAO_LS_STRIDE + 16;
      uint8_t *dr       = hevc_spu_sao_dst + (y + 1) * SAO_LS_STRIDE + 16;
      if (pshift) ((uint16_t *)dr)[w - 1] = ((const uint16_t *)sr)[w - 1];
      else        dr[w - 1] = sr[w - 1];
    }
  }

  const int dx_a = pos[eo][0][0];
  const int dy_a = pos[eo][0][1];
  const int dx_b = pos[eo][1][0];
  const int dy_b = pos[eo][1][1];
  const int max_pix = (1 << bit_depth) - 1;

  /* Lookup vector: map raw index (2 + cmp(p,a) + cmp(p,b)) in {0..4} -> offset_val */
  int16_t eo_lut[8] __attribute__((aligned(16))) = {
    offset_val[1], offset_val[2], 0, offset_val[3], offset_val[4], 0, 0, 0
  };
  const vec_short8 v_lut      = *(const vec_short8 *)eo_lut;
  const vec_short8 v_two      = spu_splats((int16_t)2);
  const vec_short8 v_zero     = spu_splats((int16_t)0);
  const vec_short8 v_max      = spu_splats((int16_t)max_pix);
#if !defined(__SPU__) && defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
  const vec_uchar16 v_lo_byte = (vec_uchar16){ 0, 0, 2, 2, 4, 4, 6, 6, 8, 8, 10, 10, 12, 12, 14, 14 };
  const vec_uchar16 v_hi_lo   = (vec_uchar16){ 0, 1, 0, 1, 0, 1, 0, 1, 0, 1,  0,  1,  0,  1,  0,  1 };
#else
  const vec_uchar16 v_lo_byte = (vec_uchar16){ 1, 1, 3, 3, 5, 5, 7, 7, 9, 9, 11, 11, 13, 13, 15, 15 };
  const vec_uchar16 v_hi_lo   = (vec_uchar16){ 0, 1, 0, 1, 0, 1, 0, 1, 0, 1,  0,  1,  0,  1,  0,  1 };
#endif

  if (pshift == 1 && dx_a >= -1 && dx_b >= -1) {
    static const vec_uchar16 pat_m1 = {14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29};
    static const vec_uchar16 pat_p1 = { 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,15,16,17};
    const int fix_l = (x_start > 0);
    const int fix_r = (x_end < w);

#define SAO_EO_CORE_U16(VP, VA, VB) do { \
    vec_short8 _ca = (vec_short8)spu_sub(spu_cmpgt((VA), (VP)), spu_cmpgt((VP), (VA))); \
    vec_short8 _cb = (vec_short8)spu_sub(spu_cmpgt((VB), (VP)), spu_cmpgt((VP), (VB))); \
    vec_short8 _r2 = spu_add(v_two, spu_add(_ca, _cb)); \
    _r2 = spu_add(_r2, _r2); \
    vec_uchar16 _sp = spu_or(spu_shuffle((vec_uchar16)_r2, (vec_uchar16)_r2, v_lo_byte), v_hi_lo); \
    vec_short8 _vo = (vec_short8)spu_shuffle((vec_uchar16)v_lut, (vec_uchar16)v_lut, _sp); \
    *(vec_short8 *)(dp + x) = spu_clip_s16(spu_add((VP), _vo), v_zero, v_max); \
} while (0)

    if (eo == 0) {
      for (int y = y_start; y < y_end; y++) {
        const uint16_t *sp = (const uint16_t *)(hevc_spu_sao_src + (y + 1) * SAO_LS_STRIDE + 16);
        uint16_t *dp       = (uint16_t *)(hevc_spu_sao_dst + (y + 1) * SAO_LS_STRIDE + 16);
        int x = 0;
        if (w >= 8) {
          vec_short8 prev = *(const vec_short8 *)(sp - 8);
          vec_short8 cur  = *(const vec_short8 *)(sp);
          for (; x + 8 <= w; x += 8) {
            vec_short8 nxt = *(const vec_short8 *)(sp + x + 8);
            vec_short8 va  = spu_shuffle(prev, cur, pat_m1);
            vec_short8 vb  = spu_shuffle(cur, nxt, pat_p1);
            SAO_EO_CORE_U16(cur, va, vb);
            prev = cur;
            cur  = nxt;
          }
        }
        for (; x < w; x++) {
          int p = sp[x], a = sp[x - 1], b = sp[x + 1];
          dp[x] = (uint16_t)clip_i32(p + eo_lut[2 + ((p > a) - (p < a)) + ((p > b) - (p < b))], 0, max_pix);
        }
        if (fix_l) dp[0]     = sp[0];
        if (fix_r) dp[w - 1] = sp[w - 1];
      }
      return;
    }
    if (eo == 1) {
      for (int y = y_start; y < y_end; y++) {
        const uint16_t *sp = (const uint16_t *)(hevc_spu_sao_src + (y + 1) * SAO_LS_STRIDE + 16);
        const uint16_t *sa = (const uint16_t *)(hevc_spu_sao_src + y * SAO_LS_STRIDE + 16);
        const uint16_t *sb = (const uint16_t *)(hevc_spu_sao_src + (y + 2) * SAO_LS_STRIDE + 16);
        uint16_t *dp       = (uint16_t *)(hevc_spu_sao_dst + (y + 1) * SAO_LS_STRIDE + 16);
        int x = 0;
        for (; x + 8 <= w; x += 8) {
          vec_short8 vp = *(const vec_short8 *)(sp + x);
          vec_short8 va = *(const vec_short8 *)(sa + x);
          vec_short8 vb = *(const vec_short8 *)(sb + x);
          SAO_EO_CORE_U16(vp, va, vb);
        }
        for (; x < w; x++) {
          int p = sp[x], a = sa[x], b = sb[x];
          dp[x] = (uint16_t)clip_i32(p + eo_lut[2 + ((p > a) - (p < a)) + ((p > b) - (p < b))], 0, max_pix);
        }
      }
      return;
    }
    /* eo == 2 (135 deg: a=(-1,-1), b=(+1,+1)) or eo == 3 (45 deg: a=(+1,-1), b=(-1,+1)) */
    {
      const int rev = (eo == 3);
      for (int y = y_start; y < y_end; y++) {
        const uint16_t *sp = (const uint16_t *)(hevc_spu_sao_src + (y + 1) * SAO_LS_STRIDE + 16);
        const uint16_t *sm = (const uint16_t *)(hevc_spu_sao_src + (y + 1 + (rev ?  1 : -1)) * SAO_LS_STRIDE + 16);
        const uint16_t *sr = (const uint16_t *)(hevc_spu_sao_src + (y + 1 + (rev ? -1 :  1)) * SAO_LS_STRIDE + 16);
        uint16_t *dp       = (uint16_t *)(hevc_spu_sao_dst + (y + 1) * SAO_LS_STRIDE + 16);
        int x = 0;
        if (w >= 8) {
          vec_short8 m_prev = *(const vec_short8 *)(sm - 8);
          vec_short8 m_cur  = *(const vec_short8 *)(sm);
          vec_short8 r_cur  = *(const vec_short8 *)(sr);
          for (; x + 8 <= w; x += 8) {
            vec_short8 vp    = *(const vec_short8 *)(sp + x);
            vec_short8 r_nxt = *(const vec_short8 *)(sr + x + 8);
            vec_short8 va    = spu_shuffle(m_prev, m_cur, pat_m1);
            vec_short8 vb    = spu_shuffle(r_cur, r_nxt, pat_p1);
            SAO_EO_CORE_U16(vp, va, vb);
            m_prev = m_cur;
            m_cur  = *(const vec_short8 *)(sm + x + 8);
            r_cur  = r_nxt;
          }
        }
        for (; x < w; x++) {
          int p = sp[x], a = sm[x - 1], b = sr[x + 1];
          dp[x] = (uint16_t)clip_i32(p + eo_lut[2 + ((p > a) - (p < a)) + ((p > b) - (p < b))], 0, max_pix);
        }
        if (fix_l) dp[0]     = sp[0];
        if (fix_r) dp[w - 1] = sp[w - 1];
      }
      return;
    }
#undef SAO_EO_CORE_U16
  }

  if (pshift == 0 && dx_a >= -1 && dx_b >= -1) {
    static const vec_uchar16 pat_m1 = {15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30};
    static const vec_uchar16 pat_p1 = { 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,15,16};
    const int fix_l = (x_start > 0);
    const int fix_r = (x_end < w);
    const vec_uchar16 v_lut8 = (vec_uchar16){
      (uint8_t)(int8_t)eo_lut[0], (uint8_t)(int8_t)eo_lut[1], 0u,
      (uint8_t)(int8_t)eo_lut[3], (uint8_t)(int8_t)eo_lut[4],
      0,0,0, 0,0,0,0,0,0,0,0
    };
    const vec_uchar16 v_one8 = spu_splats((uint8_t)1);
    const vec_uchar16 v_127  = spu_splats((uint8_t)127);
#if !defined(__SPU__) && defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
    const vec_uchar16 v_hi8  = (vec_uchar16){0,16, 1,17, 2,18, 3,19, 4,20, 5,21, 6,22, 7,23};
    const vec_uchar16 v_lo8  = (vec_uchar16){8,24, 9,25, 10,26, 11,27, 12,28, 13,29, 14,30, 15,31};
    const vec_uchar16 v_pk8  = (vec_uchar16){0, 2, 4, 6, 8,10,12,14, 16,18,20,22,24,26,28,30};
#else
    const vec_uchar16 v_hi8  = (vec_uchar16){16,0, 17,1, 18,2, 19,3, 20,4, 21,5, 22,6, 23,7};
    const vec_uchar16 v_lo8  = (vec_uchar16){24,8, 25,9, 26,10, 27,11, 28,12, 29,13, 30,14, 31,15};
    const vec_uchar16 v_pk8  = (vec_uchar16){1, 3, 5, 7, 9,11,13,15, 17,19,21,23,25,27,29,31};
#endif

#define SAO_EO_CORE_U8(VP, VA, VB) do { \
    vec_uchar16 _gta = spu_and((vec_uchar16)spu_cmpgt((VP), (VA)), v_one8); \
    vec_uchar16 _gea = spu_andc(v_one8, (vec_uchar16)spu_cmpgt((VA), (VP))); \
    vec_uchar16 _gtb = spu_and((vec_uchar16)spu_cmpgt((VP), (VB)), v_one8); \
    vec_uchar16 _geb = spu_andc(v_one8, (vec_uchar16)spu_cmpgt((VB), (VP))); \
    vec_uchar16 _raw = (vec_uchar16)spu_add(spu_add((vec_ushort8)_gta, (vec_ushort8)_gea), \
                                            spu_add((vec_ushort8)_gtb, (vec_ushort8)_geb)); \
    vec_uchar16 _vof = spu_shuffle(v_lut8, v_lut8, _raw); \
    vec_uchar16 _neg = (vec_uchar16)spu_cmpgt(_vof, v_127); \
    vec_short8 _p0 = spu_clip_s16(spu_add((vec_short8)spu_shuffle((VP), (vec_uchar16)v_zero, v_hi8), \
                                          (vec_short8)spu_shuffle(_vof, _neg, v_hi8)), v_zero, v_max); \
    vec_short8 _p1 = spu_clip_s16(spu_add((vec_short8)spu_shuffle((VP), (vec_uchar16)v_zero, v_lo8), \
                                          (vec_short8)spu_shuffle(_vof, _neg, v_lo8)), v_zero, v_max); \
    *(vec_uchar16 *)(void *)(dp + x) = spu_shuffle((vec_uchar16)_p0, (vec_uchar16)_p1, v_pk8); \
} while (0)

    if (eo == 0) {
      for (int y = y_start; y < y_end; y++) {
        const uint8_t *sp = hevc_spu_sao_src + (y + 1) * SAO_LS_STRIDE + 16;
        uint8_t *dp       = hevc_spu_sao_dst + (y + 1) * SAO_LS_STRIDE + 16;
        int x = 0;
        if (w >= 16) {
          vec_uchar16 prev = *(const vec_uchar16 *)(const void *)(sp - 16);
          vec_uchar16 cur  = *(const vec_uchar16 *)(const void *)(sp);
          for (; x + 16 <= w; x += 16) {
            vec_uchar16 nxt = *(const vec_uchar16 *)(const void *)(sp + x + 16);
            vec_uchar16 va  = spu_shuffle(prev, cur, pat_m1);
            vec_uchar16 vb  = spu_shuffle(cur, nxt, pat_p1);
            SAO_EO_CORE_U8(cur, va, vb);
            prev = cur;
            cur  = nxt;
          }
        }
        for (; x < w; x++) {
          int p = sp[x], a = sp[x - 1], b = sp[x + 1];
          dp[x] = (uint8_t)clip_i32(p + eo_lut[2 + ((p > a) - (p < a)) + ((p > b) - (p < b))], 0, 255);
        }
        if (fix_l) dp[0]     = sp[0];
        if (fix_r) dp[w - 1] = sp[w - 1];
      }
      return;
    }
    if (eo == 1) {
      for (int y = y_start; y < y_end; y++) {
        const uint8_t *sp = hevc_spu_sao_src + (y + 1) * SAO_LS_STRIDE + 16;
        const uint8_t *sa = hevc_spu_sao_src + y * SAO_LS_STRIDE + 16;
        const uint8_t *sb = hevc_spu_sao_src + (y + 2) * SAO_LS_STRIDE + 16;
        uint8_t *dp       = hevc_spu_sao_dst + (y + 1) * SAO_LS_STRIDE + 16;
        int x = 0;
        for (; x + 16 <= w; x += 16) {
          vec_uchar16 vp = *(const vec_uchar16 *)(const void *)(sp + x);
          vec_uchar16 va = *(const vec_uchar16 *)(const void *)(sa + x);
          vec_uchar16 vb = *(const vec_uchar16 *)(const void *)(sb + x);
          SAO_EO_CORE_U8(vp, va, vb);
        }
        for (; x < w; x++) {
          int p = sp[x], a = sa[x], b = sb[x];
          dp[x] = (uint8_t)clip_i32(p + eo_lut[2 + ((p > a) - (p < a)) + ((p > b) - (p < b))], 0, 255);
        }
      }
      return;
    }
    {
      const int rev = (eo == 3);
      for (int y = y_start; y < y_end; y++) {
        const uint8_t *sp = hevc_spu_sao_src + (y + 1) * SAO_LS_STRIDE + 16;
        const uint8_t *sm = hevc_spu_sao_src + (y + 1 + (rev ?  1 : -1)) * SAO_LS_STRIDE + 16;
        const uint8_t *sr = hevc_spu_sao_src + (y + 1 + (rev ? -1 :  1)) * SAO_LS_STRIDE + 16;
        uint8_t *dp       = hevc_spu_sao_dst + (y + 1) * SAO_LS_STRIDE + 16;
        int x = 0;
        if (w >= 16) {
          vec_uchar16 m_prev = *(const vec_uchar16 *)(const void *)(sm - 16);
          vec_uchar16 m_cur  = *(const vec_uchar16 *)(const void *)(sm);
          vec_uchar16 r_cur  = *(const vec_uchar16 *)(const void *)(sr);
          for (; x + 16 <= w; x += 16) {
            vec_uchar16 vp    = *(const vec_uchar16 *)(const void *)(sp + x);
            vec_uchar16 r_nxt = *(const vec_uchar16 *)(const void *)(sr + x + 16);
            vec_uchar16 va    = spu_shuffle(m_prev, m_cur, pat_m1);
            vec_uchar16 vb    = spu_shuffle(r_cur, r_nxt, pat_p1);
            SAO_EO_CORE_U8(vp, va, vb);
            m_prev = m_cur;
            m_cur  = *(const vec_uchar16 *)(const void *)(sm + x + 16);
            r_cur  = r_nxt;
          }
        }
        for (; x < w; x++) {
          int p = sp[x], a = sm[x - 1], b = sr[x + 1];
          dp[x] = (uint8_t)clip_i32(p + eo_lut[2 + ((p > a) - (p < a)) + ((p > b) - (p < b))], 0, 255);
        }
        if (fix_l) dp[0]     = sp[0];
        if (fix_r) dp[w - 1] = sp[w - 1];
      }
      return;
    }
#undef SAO_EO_CORE_U8
  }

  /* General fallback */
  static const uint8_t edge_idx[5] = { 1, 2, 0, 3, 4 };
  for (int y = y_start; y < y_end; y++) {
    for (int x = x_start; x < x_end; x++) {
      int p = get_sao_pix(hevc_spu_sao_src, SAO_LS_STRIDE, pshift, x, y);
      int a = get_sao_pix(hevc_spu_sao_src, SAO_LS_STRIDE, pshift, x + dx_a, y + dy_a);
      int b = get_sao_pix(hevc_spu_sao_src, SAO_LS_STRIDE, pshift, x + dx_b, y + dy_b);
      int cmp_a = (p > a) - (p < a);
      int cmp_b = (p > b) - (p < b);
      int off   = offset_val[edge_idx[2 + cmp_a + cmp_b]];
      set_sao_pix(hevc_spu_sao_dst, SAO_LS_STRIDE, pshift, x, y, clip_i32(p + off, 0, max_pix));
    }
  }
}

/*
 * Loads one CTB `[0..w-1] x [0..h-1]` plus 1-pixel border around all 4 sides into
 * `hevc_spu_sao_src`, reading top/bottom lines from immutable pre-SAO `sao_hborder_ea`,
 * left column from `ls_left_col` (saved from rx-1 before filtering), and interior +
 * right column from `data_ea`.
 */
static void load_sao_tile(const hevc_spu_job_t *j, int c_idx, int rx, int ry,
                          int x_p, int y_p, int w, int h, int width_p, int need_borders)
{
  const int pshift = (int)j->pixel_shift;
  const uint64_t plane_ea = j->data_ea[c_idx];
  const int32_t stride    = j->linesize[c_idx];

  if (!need_borders) {
    /* Band SAO uses only interior CTB pixels: 16B-aligned direct DMA avoids borders & memcpy */
    const uint32_t bytes = (uint32_t)w << pshift;
    if (((plane_ea | (uint32_t)stride | bytes | ((uint32_t)x_p << pshift)) & 15u) == 0u) {
      for (int y = 0; y < h; y++) {
        uint64_t row_ea = plane_ea + (int64_t)(y_p + y) * stride + ((uint64_t)x_p << pshift);
        uint8_t *drow   = hevc_spu_sao_src + (y + 1) * SAO_LS_STRIDE + 16;
        spu_dma_get_async(drow, row_ea, bytes, 1u);
      }
      spu_dma_wait(1u);
      return;
    }
  }

  const int rx_has_left  = (rx > 0);
  const int rx_has_right = need_borders && (x_p + w < width_p);
  const int ry_has_top   = need_borders && (ry > 0);
  const int ry_has_bot   = need_borders && (ry + 1 < (int)j->ctb_height);

  const int fetch_x   = x_p;
  const int fetch_len = (w + (rx_has_right ? 1 : 0)) << pshift;
  const int row_x_off = x_p - (rx_has_left ? 1 : 0);
  const int hb_bytes  = (w + (rx_has_left ? 1 : 0) + (rx_has_right ? 1 : 0)) << pshift;

  /* Top pre-SAO border from ls_hb_top */
  if (ry_has_top) {
    uint8_t *dst_row = hevc_spu_sao_src + 0 * SAO_LS_STRIDE + 16 - ((rx_has_left ? 1 : 0) << pshift);
    memcpy(dst_row, ls_hb_top + (row_x_off << pshift), (size_t)hb_bytes);
  }

  /* Bottom pre-SAO border from ls_hb_bot */
  if (ry_has_bot) {
    uint8_t *dst_row = hevc_spu_sao_src + (h + 1) * SAO_LS_STRIDE + 16 - ((rx_has_left ? 1 : 0) << pshift);
    memcpy(dst_row, ls_hb_bot + (row_x_off << pshift), (size_t)hb_bytes);
  }

  /* Interior rows [0..h-1] + right neighbor pixel */
  if (((plane_ea | (uint32_t)stride | ((uint32_t)x_p << pshift)) & 15u) == 0u) {
    /* Aligned direct DMA into padded LS rows: skip scratch copy entirely.
     * Row slot has 144 bytes after the 16-byte left pad, so rounding the
     * 128/130-byte row up to 16 bytes stays inside the slot. */
    const uint32_t dma_len = ((uint32_t)fetch_len + 15u) & ~15u;
    for (int y = 0; y < h; y++) {
      uint64_t row_ea = plane_ea + (int64_t)(y_p + y) * stride + ((uint64_t)fetch_x << pshift);
      uint8_t *drow   = hevc_spu_sao_src + (y + 1) * SAO_LS_STRIDE + 16;
      spu_dma_get_async(drow, row_ea, dma_len, 1u);
      if (rx_has_left) {
        if (pshift)
          ((uint16_t *)drow)[-1] = (uint16_t)ls_left_col[y];
        else
          drow[-1] = (uint8_t)ls_left_col[y];
      }
    }
    spu_dma_wait(1u);
    return;
  }

  /* Unaligned fallback (16-deep async DMA pipeline) */
  const int pipe_slots    = 16; /* 16 * 256 = 4096 <= sizeof(ls_row_dma) */
  uint8_t *ptrs[16];
  const int prefetch = h < pipe_slots ? h : pipe_slots;

  for (int y = 0; y < prefetch; y++) {
    uint64_t row_ea = plane_ea + (int64_t)(y_p + y) * stride + ((uint64_t)fetch_x << pshift);
    ptrs[y] = spu_dma_get_unaligned_async(ls_row_dma + (size_t)y * 256u, row_ea,
                                          (uint32_t)fetch_len, (uint32_t)(1 + y));
  }
  for (int y = 0; y < h; y++) {
    int slot = y & 15;
    spu_dma_wait((uint32_t)(1 + slot));
    uint8_t *drow = hevc_spu_sao_src + (y + 1) * SAO_LS_STRIDE + 16;
    memcpy(drow, ptrs[slot], (size_t)fetch_len);

    int nxt = y + pipe_slots;
    if (nxt < h) {
      uint64_t row_ea = plane_ea + (int64_t)(y_p + nxt) * stride + ((uint64_t)fetch_x << pshift);
      ptrs[slot] = spu_dma_get_unaligned_async(ls_row_dma + (size_t)slot * 256u, row_ea,
                                               (uint32_t)fetch_len, (uint32_t)(1 + slot));
    }

    if (rx_has_left) {
      if (pshift)
        ((uint16_t *)drow)[-1] = (uint16_t)ls_left_col[y];
      else
        drow[-1] = (uint8_t)ls_left_col[y];
    }
  }
}

static void store_sao_tile(const hevc_spu_job_t *j, int c_idx, int x_p, int y_p, int w, int h,
                           uint32_t *out_store_mask)
{
  const int pshift        = (int)j->pixel_shift;
  const int store_bytes   = w << pshift;
  const uint64_t plane_ea = j->data_ea[c_idx];
  const int32_t stride    = j->linesize[c_idx];
  const int log2_min_pu   = (int)j->log2_min_pu_size;
  const int shift_x       = c_idx ? 1 : 0;
  const int shift_y       = c_idx ? 1 : 0;

  if (j->pcmf && (y_p << shift_y) >= 0) {
    for (int y = 0; y < h; y++) {
      int luma_y = (y_p + y) << shift_y;
      int py     = luma_y >> log2_min_pu;
      uint64_t pcm_ea = j->is_pcm_ea + (uint64_t)py * j->min_pu_width;
      const uint8_t *pcm_raw = spu_dma_get_unaligned(ls_pcm_row, pcm_ea, j->min_pu_width, SPU_DMA_TAG);
      const uint8_t *srow = hevc_spu_sao_src + (y + 1) * SAO_LS_STRIDE + 16;
      uint8_t *drow       = hevc_spu_sao_dst + (y + 1) * SAO_LS_STRIDE + 16;
      for (int x = 0; x < w; x++) {
        int px = ((x_p + x) << shift_x) >> log2_min_pu;
        if (pcm_raw[px]) {
          if (pshift)
            ((uint16_t *)drow)[x] = ((const uint16_t *)srow)[x];
          else
            drow[x] = srow[x];
        }
      }
    }
  }

  /* Aligned rows DMA asynchronously on single FIFO tag 2 so next CTB load_sao_tile overlaps */
  if (((plane_ea | (uint32_t)stride | (uint32_t)store_bytes | ((uint32_t)x_p << pshift)) & 15u) == 0u) {
    for (int y = 0; y < h; y++) {
      uint64_t row_ea     = plane_ea + (int64_t)(y_p + y) * stride + ((uint64_t)x_p << pshift);
      const uint8_t *drow = hevc_spu_sao_dst + (y + 1) * SAO_LS_STRIDE + 16;
      spu_dma_put_async(drow, row_ea, (uint32_t)store_bytes, 2u);
    }
    *out_store_mask = (1u << 2);
    return;
  }

  *out_store_mask = 0u;
  for (int y = 0; y < h; y++) {
    uint64_t row_ea     = plane_ea + (int64_t)(y_p + y) * stride + ((uint64_t)x_p << pshift);
    const uint8_t *drow = hevc_spu_sao_dst + (y + 1) * SAO_LS_STRIDE + 16;
    spu_dma_put_unaligned(ls_row_dma, row_ea, drow, (uint32_t)store_bytes, SPU_DMA_TAG);
  }
}

void __attribute__((optimize("O2"))) hevc_spu_sao_rows(const hevc_spu_job_t *j)
{
#ifdef HEVC_SAO_ENT
  hevc_ent_get_sao_arenas(&ent_sao_src, &ent_sao_dst, &ent_sao_pix, &ent_sao_dma);
#endif
  const int pshift   = (int)j->pixel_shift;
  const int ctb_size = 1 << j->log2_ctb_size;
  const int ctb_w    = (int)j->ctb_width;
  const int ctb_h    = (int)j->ctb_height;
  const int width    = (int)j->width;
  const int height   = (int)j->height;
  const int num_comp = j->chroma_format_idc ? 3 : 1;
  const uint64_t ctr_ea = ((uint64_t)j->pad[3] << 32) | (uint64_t)j->pad[2];

  for (uint32_t y_ctb = (ctr_ea ? spu_dma_fetch_add32(ctr_ea, 1u, ls_sao_atomic) : j->ctb_y_start);
       ctr_ea ? (y_ctb < j->ctb_height) : (y_ctb < j->ctb_y_end);
       y_ctb = ctr_ea ? spu_dma_fetch_add32(ctr_ea, 1u, ls_sao_atomic) : (y_ctb + 1u)) {
    const int ry = (int)y_ctb;

    fetch_sao_ctb_row(j->sao_ea, ctb_w, ry, ls_sao_curr);
    if (ry > 0)
      fetch_sao_ctb_row(j->sao_ea, ctb_w, ry - 1, ls_sao_prev);
    if (ry + 1 < ctb_h)
      fetch_sao_ctb_row(j->sao_ea, ctb_w, ry + 1, ls_sao_next);

    for (int c_idx = 0; c_idx < num_comp; c_idx++) {
      const int shift_h = c_idx ? 1 : 0;
      const int shift_v = c_idx ? 1 : 0;
      const int ctb_w_p = ctb_size >> shift_h;
      const int ctb_h_p = ctb_size >> shift_v;
      const int width_p  = width >> shift_h;
      const int height_p = height >> shift_v;
      const int y_p      = ry * ctb_h_p;
      const int h        = (y_p + ctb_h_p <= height_p) ? ctb_h_p : (height_p - y_p);
      if (h <= 0)
        continue;

      /* Fetch pre-SAO top and bottom borders only if at least one CTU uses non-zero Edge SAO */
      int row_needs_edge = 0;
      for (int rx = 0; rx < ctb_w; rx++) {
        const hevc_spu_sao_ctb_t *cs = &ls_sao_curr[rx];
        if (cs->type_idx[c_idx] == HEVC_SAO_EDGE &&
            (cs->offset_val[c_idx][0] | cs->offset_val[c_idx][1] |
             cs->offset_val[c_idx][2] | cs->offset_val[c_idx][3] |
             cs->offset_val[c_idx][4]) != 0) {
          row_needs_edge = 1;
          break;
        }
      }
      const uint32_t hb_stride = (uint32_t)width_p << pshift;
      if (row_needs_edge && ry > 0 && j->sao_hborder_ea[c_idx]) {
        uint8_t *raw = spu_dma_get_unaligned(ls_row_dma,
            j->sao_hborder_ea[c_idx] + (uint64_t)(2 * ry) * hb_stride, hb_stride, SPU_DMA_TAG);
        memcpy(ls_hb_top, raw, hb_stride);
      }
      if (row_needs_edge && ry + 1 < ctb_h && j->sao_hborder_ea[c_idx]) {
        uint8_t *raw = spu_dma_get_unaligned(ls_row_dma,
            j->sao_hborder_ea[c_idx] + (uint64_t)(2 * ry + 1) * hb_stride, hb_stride, SPU_DMA_TAG);
        memcpy(ls_hb_bot, raw, hb_stride);
      }

      uint32_t store_mask = 0u;
      for (int rx = 0; rx < ctb_w; rx++) {
        const hevc_spu_sao_ctb_t *sao = &ls_sao_curr[rx];
        const int x_p = rx * ctb_w_p;
        const int w   = (x_p + ctb_w_p <= width_p) ? ctb_w_p : (width_p - x_p);
        if (w <= 0)
          continue;

        const uint8_t type = sao->type_idx[c_idx];
        const int non_zero_sao = (sao->offset_val[c_idx][0] | sao->offset_val[c_idx][1] |
                                  sao->offset_val[c_idx][2] | sao->offset_val[c_idx][3] |
                                  sao->offset_val[c_idx][4]) != 0;
        const hevc_spu_sao_ctb_t *ns = (rx + 1 < ctb_w) ? &ls_sao_curr[rx + 1] : NULL;
        const int next_needs_left = ns != NULL &&
          ns->type_idx[c_idx] == HEVC_SAO_EDGE &&
          ns->eo_class[c_idx] != 1 &&
          (ns->offset_val[c_idx][0] | ns->offset_val[c_idx][1] |
           ns->offset_val[c_idx][2] | ns->offset_val[c_idx][3] |
           ns->offset_val[c_idx][4]) != 0;

        if ((type == HEVC_SAO_BAND || type == HEVC_SAO_EDGE) && non_zero_sao) {
          load_sao_tile(j, c_idx, rx, ry, x_p, y_p, w, h, width_p, type == HEVC_SAO_EDGE);

          /* ls_left_col is no longer read for this tile after load; store directly */
          if (next_needs_left) {
            for (int y = 0; y < h; y++)
              ls_left_col[y] = (int16_t)get_sao_pix(hevc_spu_sao_src, SAO_LS_STRIDE, pshift, w - 1, y);
          }

          if (store_mask != 0u) {
            spu_dma_wait_mask(store_mask);
            store_mask = 0u;
          }

          if (type == HEVC_SAO_BAND) {
            sao_band_filter_tile(w, h, pshift, (int)j->bit_depth,
                                 sao->offset_val[c_idx], sao->band_position[c_idx]);
          } else {
            uint8_t edges[4];
            compute_sao_edges(j, rx, ry, edges);
            sao_edge_filter_tile(w, h, pshift, (int)j->bit_depth,
                                 sao->offset_val[c_idx], sao->eo_class[c_idx], edges);
          }

          store_sao_tile(j, c_idx, x_p, y_p, w, h, &store_mask);
        } else if (next_needs_left) {
          const uint64_t plane_ea = j->data_ea[c_idx];
          const int32_t stride    = j->linesize[c_idx];
          const int col_x         = x_p + w - 1;
          const uint32_t elem_sz  = 1u << pshift;
          const int pipe_slots    = 16; /* 16 * 32 = 512 <= sizeof(ls_row_dma) */
          uint8_t *ptrs[16];
          const int prefetch = h < pipe_slots ? h : pipe_slots;
          for (int y = 0; y < prefetch; y++) {
            uint64_t ea = plane_ea + (int64_t)(y_p + y) * stride + ((uint64_t)col_x << pshift);
            ptrs[y] = spu_dma_get_unaligned_async(ls_row_dma + (size_t)y * 32u, ea, elem_sz, (uint32_t)(1 + y));
          }
          for (int y = 0; y < h; y++) {
            int slot = y & 15;
            spu_dma_wait((uint32_t)(1 + slot));
            const uint8_t *px = ptrs[slot];
            ls_left_col[y] = pshift ? (int16_t)(*(const uint16_t *)px) : (int16_t)px[0];
            int nxt = y + pipe_slots;
            if (nxt < h) {
              uint64_t ea = plane_ea + (int64_t)(y_p + nxt) * stride + ((uint64_t)col_x << pshift);
              ptrs[slot] = spu_dma_get_unaligned_async(ls_row_dma + (size_t)slot * 32u, ea, elem_sz, (uint32_t)(1 + slot));
            }
          }
        }
      }
      if (store_mask != 0u) {
        spu_dma_wait_mask(store_mask);
        store_mask = 0u;
      }
    }
  }
}
