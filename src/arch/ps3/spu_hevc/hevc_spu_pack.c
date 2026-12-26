/*
 * Cell SPU SIMD 10-bit -> 8-bit Ordered Dither & RSX Pitch Pack
 *
 * Converts decoded Big-Endian 10-bit YUV420P planes to 8-bit RSX main-memory
 * planes with 2x2 Bayer ordered dithering (or copies 8-bit planes to RSX
 * pitch) across up to 6 SPEs in parallel.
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

/* Reuse Deblock/SAO LS buffers (Pixel SPE) or Entropy LS buffers (Entropy SPE) */
#ifdef HEVC_PACK_ENT
extern void hevc_ent_get_pack_arenas(uint8_t **pix, uint8_t **src, uint8_t **dst);
static uint8_t *pk_ls_pix;
static uint8_t *pk_sao_src;
static uint8_t *pk_sao_dst;
#define hevc_spu_ls_pix  pk_ls_pix
#define hevc_spu_sao_src pk_sao_src
#define hevc_spu_sao_dst pk_sao_dst
#else
extern uint8_t hevc_spu_sao_src[] __attribute__((aligned(16)));
extern uint8_t hevc_spu_sao_dst[] __attribute__((aligned(16)));
extern uint8_t hevc_spu_ls_pix[]  __attribute__((aligned(16)));
#endif

#define pack_src_scratch (hevc_spu_ls_pix)
#define pack_dst_scratch (hevc_spu_ls_pix + 8256)

static void pack_row_10to8_simd(const uint16_t *sp, uint8_t *dp, int w, int y, int shift_extra)
{
  /* 2x2 Bayer ordered dither offsets scaled for 10-bit -> 8-bit shift */
  static const int16_t bayer2x2[2][2] = { { 0, 2 }, { 3, 1 } };
#if !defined(__SPU__) && defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
  const vec_uchar16 pack_pat = (vec_uchar16){
     0,  2,  4,  6,  8, 10, 12, 14,
    16, 18, 20, 22, 24, 26, 28, 30
  };
#else
  const vec_uchar16 pack_pat = (vec_uchar16){
     1,  3,  5,  7,  9, 11, 13, 15,
    17, 19, 21, 23, 25, 27, 29, 31
  };
#endif
  const int rshift = 2 + shift_extra;
  const vec_ushort8 v_max8 = spu_splats((uint16_t)255);
  const int16_t *drow = bayer2x2[y & 1];
  const vec_short8 v_d = (vec_short8){
    (int16_t)(drow[0] << shift_extra), (int16_t)(drow[1] << shift_extra),
    (int16_t)(drow[0] << shift_extra), (int16_t)(drow[1] << shift_extra),
    (int16_t)(drow[0] << shift_extra), (int16_t)(drow[1] << shift_extra),
    (int16_t)(drow[0] << shift_extra), (int16_t)(drow[1] << shift_extra)
  };

  int x = 0;
  if (rshift == 2 && (((uintptr_t)sp | (uintptr_t)dp) & 15u) == 0u) {
    for (; x + 16 <= w; x += 16) {
      vec_ushort8 p0 = (vec_ushort8)spu_add(*(const vec_short8 *)(sp + x), v_d);
      vec_ushort8 p1 = (vec_ushort8)spu_add(*(const vec_short8 *)(sp + x + 8), v_d);
      p0 = spu_rlmask(p0, -2);
      p1 = spu_rlmask(p1, -2);
      p0 = spu_sel(p0, v_max8, spu_cmpgt(p0, v_max8));
      p1 = spu_sel(p1, v_max8, spu_cmpgt(p1, v_max8));
      *(vec_uchar16 *)(dp + x) = spu_shuffle((vec_uchar16)p0, (vec_uchar16)p1, pack_pat);
    }
  } else if ((((uintptr_t)sp | (uintptr_t)dp) & 15u) == 0u) {
    for (; x + 16 <= w; x += 16) {
      vec_ushort8 p0 = (vec_ushort8)spu_add(*(const vec_short8 *)(sp + x), v_d);
      vec_ushort8 p1 = (vec_ushort8)spu_add(*(const vec_short8 *)(sp + x + 8), v_d);
      p0 = spu_rlmask(p0, -rshift);
      p1 = spu_rlmask(p1, -rshift);
      p0 = spu_sel(p0, v_max8, spu_cmpgt(p0, v_max8));
      p1 = spu_sel(p1, v_max8, spu_cmpgt(p1, v_max8));
      *(vec_uchar16 *)(dp + x) = spu_shuffle((vec_uchar16)p0, (vec_uchar16)p1, pack_pat);
    }
  }

  for (; x < w; x++) {
    int v = ((int)sp[x] + (drow[x & 1] << shift_extra)) >> rshift;
    dp[x] = (uint8_t)(v > 255 ? 255 : v);
  }
}

static void pack_plane_10to8(uint64_t src_ea, int32_t src_stride,
                             uint64_t dst_ea, int32_t dst_pitch,
                             int w, int y_start, int y_end, int shift_extra)
{
  const uint32_t src_bytes = (uint32_t)w * 2u;

  /*
   * 2-row batched double-buffered async DMA pipeline when width <= 2048 and
   * 16B-aligned: reuses `hevc_spu_ls_pix` (2 x 8192 B src) + `hevc_spu_sao_src`
   * (2 x 4096 B dst) so GET(next 2 rows), SIMD dither(curr 2 rows), and
   * PUT(prev 2 rows) overlap with half the DMA setups and tag waits.
   */
  if (w <= 2048 && y_start < y_end &&
      ((src_ea | (uint32_t)src_stride | dst_ea | (uint32_t)dst_pitch | (uint32_t)w) & 15u) == 0u) {
    uint8_t *const s_buf[2] = { hevc_spu_ls_pix, hevc_spu_ls_pix + 8192 };
    uint8_t *const d_buf[2] = { hevc_spu_sao_src, hevc_spu_sao_src + 4096 };
    uint32_t put_active = 0;

    int first_n = (y_end - y_start >= 2) ? 2 : 1;
    for (int k = 0; k < first_n; k++) {
      spu_dma_get_async(s_buf[0] + (uint32_t)k * src_bytes,
                        src_ea + (int64_t)(y_start + k) * src_stride, src_bytes, 1);
    }

    int iter = 0;
    for (int y = y_start; y < y_end; y += 2, iter++) {
      int idx = iter & 1;
      int nxt = idx ^ 1;
      int cur_n = (y_end - y >= 2) ? 2 : 1;
      int y_nxt = y + 2;
      if (y_nxt < y_end) {
        int nxt_n = (y_end - y_nxt >= 2) ? 2 : 1;
        for (int k = 0; k < nxt_n; k++) {
          spu_dma_get_async(s_buf[nxt] + (uint32_t)k * src_bytes,
                            src_ea + (int64_t)(y_nxt + k) * src_stride,
                            src_bytes, (uint32_t)(1 + nxt));
        }
      }
      spu_dma_wait((uint32_t)(1 + idx));
      if (put_active & (1u << (3 + idx)))
        spu_dma_wait((uint32_t)(3 + idx));

      for (int k = 0; k < cur_n; k++) {
        pack_row_10to8_simd((const uint16_t *)(s_buf[idx] + (uint32_t)k * src_bytes),
                            d_buf[idx] + (uint32_t)k * (uint32_t)w,
                            w, y + k, shift_extra);
        spu_dma_put_async(d_buf[idx] + (uint32_t)k * (uint32_t)w,
                          dst_ea + (int64_t)(y + k) * dst_pitch,
                          (uint32_t)w, (uint32_t)(3 + idx));
      }
      put_active |= (1u << (3 + idx));
    }
    spu_dma_wait_mask(put_active);
    return;
  }

  for (int y = y_start; y < y_end; y++) {
    uint64_t s_ea = src_ea + (int64_t)y * src_stride;
    uint64_t d_ea = dst_ea + (int64_t)y * dst_pitch;
    uint8_t *s_raw = spu_dma_get_unaligned(pack_src_scratch, s_ea, src_bytes, SPU_DMA_TAG);
    /* Realign into hevc_spu_sao_src if s_raw is not 16B aligned for vector loads */
    const uint16_t *sp;
    if (((uintptr_t)s_raw & 15u) == 0u) {
      sp = (const uint16_t *)s_raw;
    } else {
      memcpy(hevc_spu_sao_src, s_raw, src_bytes);
      sp = (const uint16_t *)hevc_spu_sao_src;
    }
    pack_row_10to8_simd(sp, hevc_spu_sao_dst, w, y, shift_extra);
    spu_dma_put_unaligned(pack_dst_scratch, d_ea, hevc_spu_sao_dst, (uint32_t)w, SPU_DMA_TAG);
  }
}

static void pack_plane_8bit(uint64_t src_ea, int32_t src_stride,
                            uint64_t dst_ea, int32_t dst_pitch,
                            int w, int y_start, int y_end)
{
  const uint32_t bytes = (uint32_t)w;
  if (w <= 4096 && y_start < y_end &&
      ((src_ea | (uint32_t)src_stride | dst_ea | (uint32_t)dst_pitch | bytes) & 15u) == 0u) {
    uint8_t *const buf[2] = { pack_src_scratch, hevc_spu_sao_src };
    uint32_t put_active = 0;

    spu_dma_get_async(buf[0], src_ea + (int64_t)y_start * src_stride, bytes, 1);
    for (int y = y_start; y < y_end; y++) {
      int idx = (y - y_start) & 1;
      int nxt = idx ^ 1;
      spu_dma_wait((uint32_t)(1 + idx));
      if (y + 1 < y_end) {
        if (put_active & (1u << (3 + nxt))) {
          spu_dma_wait((uint32_t)(3 + nxt));
          put_active &= ~(1u << (3 + nxt));
        }
        spu_dma_get_async(buf[nxt], src_ea + (int64_t)(y + 1) * src_stride,
                          bytes, (uint32_t)(1 + nxt));
      }
      spu_dma_put_async(buf[idx], dst_ea + (int64_t)y * dst_pitch,
                        bytes, (uint32_t)(3 + idx));
      put_active |= (1u << (3 + idx));
    }
    spu_dma_wait_mask(put_active);
    return;
  }

  for (int y = y_start; y < y_end; y++) {
    uint64_t s_ea = src_ea + (int64_t)y * src_stride;
    uint64_t d_ea = dst_ea + (int64_t)y * dst_pitch;
    uint8_t *s_raw = spu_dma_get_unaligned(pack_src_scratch, s_ea, bytes, SPU_DMA_TAG);
    spu_dma_put_unaligned(pack_dst_scratch, d_ea, s_raw, bytes, SPU_DMA_TAG);
  }
}

void hevc_spu_pack_rsx(const hevc_spu_job_t *j)
{
#ifdef HEVC_PACK_ENT
  hevc_ent_get_pack_arenas(&pk_ls_pix, &pk_sao_src, &pk_sao_dst);
#endif
  const int w         = (int)j->width;
  const int y0        = (int)j->row_start;
  const int y1        = (int)j->row_end;
  const int cw        = w >> 1;
  const int cy0       = y0 >> 1;
  const int cy1       = (y1 + 1) >> 1;
  const int bit_depth = (int)j->bit_depth;

  if (y0 >= y1)
    return;

  if (j->pixel_shift) {
    const int extra = (bit_depth > 10) ? (bit_depth - 10) : 0;
    pack_plane_10to8(j->data_ea[0], j->linesize[0], j->dst_ea[0], j->dst_pitch[0], w, y0, y1, extra);
    if (j->chroma_format_idc && cy0 < cy1) {
      pack_plane_10to8(j->data_ea[1], j->linesize[1], j->dst_ea[1], j->dst_pitch[1], cw, cy0, cy1, extra);
      pack_plane_10to8(j->data_ea[2], j->linesize[2], j->dst_ea[2], j->dst_pitch[2], cw, cy0, cy1, extra);
    }
  } else {
    pack_plane_8bit(j->data_ea[0], j->linesize[0], j->dst_ea[0], j->dst_pitch[0], w, y0, y1);
    if (j->chroma_format_idc && cy0 < cy1) {
      pack_plane_8bit(j->data_ea[1], j->linesize[1], j->dst_ea[1], j->dst_pitch[1], cw, cy0, cy1);
      pack_plane_8bit(j->data_ea[2], j->linesize[2], j->dst_ea[2], j->dst_pitch[2], cw, cy0, cy1);
    }
  }
}
