/*
 * Cell SPU SIMD HEVC In-Loop Deblocking Filter (8-bit & 10-bit 4:2:0)
 *
 * Implements bit-exact ITU-T H.265 vertical & horizontal edge deblocking
 * across CTB rows in parallel across up to 6 Cell SPEs using chunked
 * 16-byte aligned MFC DMA and branchless SPU vector clamping.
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

#define MAX_CTB_W 64
#define MAX_WIDTH 4096
#define CHUNK_W   256
/* Local store row stride for chunk: 16 left overlap + 256 + 16 pad = 288 pixels */
#define LS_PITCH_PX 288
/* Max rows per chunk: 64 CTB + 4 top + 4 bottom = 72 */
#define LS_MAX_ROWS 72

static const uint8_t tc_lut[96] __attribute__((aligned(16))) = {
   0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
   0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
   0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 3,
   3, 3, 3, 4, 4, 4, 5, 5, 6, 6, 7, 8, 9,10,11,13,
  14,16,18,20,22,24,24,24,24,24,24,24,24,24,24,24,
  24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,24,
};

static const uint8_t beta_lut[96] __attribute__((aligned(16))) = {
   0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
   0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
   6, 7, 8, 9,10,11,12,13,14,15,16,17,18,20,22,24,
  26,28,30,32,34,36,38,40,42,44,46,48,50,52,54,56,
  58,60,62,64,64,64,64,64,64,64,64,64,64,64,64,64,
  64,64,64,64,64,64,64,64,64,64,64,64,64,64,64,64,
};

static const uint8_t qpc2_lut[96] __attribute__((aligned(16))) = {
   2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
   2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,15,16,17,
  18,19,20,21,22,23,24,25,26,27,28,29,30,31,31,32,
  33,34,35,35,36,36,37,37,38,38,39,39,40,41,42,43,
  44,45,46,47,48,49,50,51,52,53,53,53,53,53,53,53,
  53,53,53,53,53,53,53,53,53,53,53,53,53,53,53,53,
};

static const vec_ushort8 db_lr_mask[4] __attribute__((aligned(16))) = {
  {      0u,      0u,      0u,      0u,      0u,      0u,      0u,      0u },
  { 0xFFFFu, 0xFFFFu, 0xFFFFu, 0xFFFFu,      0u,      0u,      0u,      0u },
  {      0u,      0u,      0u,      0u, 0xFFFFu, 0xFFFFu, 0xFFFFu, 0xFFFFu },
  { 0xFFFFu, 0xFFFFu, 0xFFFFu, 0xFFFFu, 0xFFFFu, 0xFFFFu, 0xFFFFu, 0xFFFFu }
};

/* Local store buffers (16-byte aligned, exported so recon phase shares arena) */
uint8_t         hevc_spu_ls_pix[LS_MAX_ROWS * LS_PITCH_PX * 2] __attribute__((aligned(16)));
uint8_t         hevc_spu_ls_dma[MAX_WIDTH * 2 + 64]            __attribute__((aligned(16)));
#define ls_pix  hevc_spu_ls_pix
#define ls_dma  hevc_spu_ls_dma
static hevc_spu_deblock_ctb_t ls_db[128]              __attribute__((aligned(16)));
static uint32_t ls_db_atomic[32]                      __attribute__((aligned(128)));

/* SAO LS buffers are idle during deblock and hold 1-CTB-row metadata.
 * hevc_spu_sao_src (10,880 B) layout during deblock:
 *   [0..8,704)   cached-mode bs rows / uncached row scratch / fused V-bs rows
 *   [8,704..10,880) pcm rows (2 x 1,088 B, always live) */
extern uint8_t hevc_spu_sao_src[] __attribute__((aligned(16)));
extern uint8_t hevc_spu_sao_dst[] __attribute__((aligned(16)));
#define ls_bs0      (hevc_spu_sao_src + 0)
#define ls_bs1      (hevc_spu_sao_src + 1088)
#define ls_qp_prev  ((int8_t *)(hevc_spu_sao_src + 2176))
#define ls_qp_curr  ((int8_t *)(hevc_spu_sao_src + 3264))
#define ls_pcm_prev (hevc_spu_ls_dma + 2048)
#define ls_pcm_curr (hevc_spu_ls_dma + 3136)

#if 0
static inline int db_cache_fits(const hevc_spu_job_t *j)
{
  return (j->log2_ctb_size <= 6u) &&
         (j->bs_width <= 512u) &&
         (j->min_cb_width <= 256u);
}

static void db_prefetch_row_meta(const hevc_spu_job_t *j, uint64_t bs_ea,
                                 int y0, int y_end, int is_h,
                                 const uint8_t *bs_ptrs[16],
                                 const int8_t *qp_ptrs[16])
{
  /* hevc_spu_sao_src (10,880B): up to 16 bs rows * 544B = 8,704B */
  const uint32_t bs_slot = 544u;
  uint32_t bs_cnt = 0;
  for (int y = y0; y < y_end; y += 4) {
    uint64_t ea = bs_ea + (uint64_t)(y >> 2) * j->bs_width;
    bs_ptrs[bs_cnt] = spu_dma_get_unaligned_async(
        hevc_spu_sao_src + (size_t)bs_cnt * bs_slot, ea, j->bs_width, (uint32_t)(1u + bs_cnt));
    bs_cnt++;
  }
  spu_dma_wait_mask(bs_cnt ? ((1u << (bs_cnt + 1u)) - 2u) : 0u);

  /* hevc_spu_sao_dst (10,880B): up to 9 qp rows * 288B = 2,592B */
  const uint32_t qp_slot = 288u;
  int last_cb = -1;
  const int8_t *last_qp = NULL;
  uint32_t qp_slots_used = 0;
  uint32_t tag_mask = 0;
  if (is_h) {
    int y_cb = ((y0 > 0) ? (y0 - 1) : 0) >> j->log2_min_cb_size;
    uint32_t tag = 1u + qp_slots_used;
    last_qp = (const int8_t *)spu_dma_get_unaligned_async(
        hevc_spu_sao_dst + (size_t)qp_slots_used * qp_slot,
        j->qp_y_tab_ea + (uint64_t)y_cb * j->min_cb_width,
        j->min_cb_width, tag);
    qp_ptrs[15] = last_qp;
    last_cb = y_cb;
    tag_mask |= (1u << tag);
    qp_slots_used++;
  }
  for (int y = y0; y < y_end; y += 8) {
    int idx = (y - y0) >> 3;
    int y_cb = y >> j->log2_min_cb_size;
    if (y_cb == last_cb) {
      qp_ptrs[idx] = last_qp;
    } else {
      uint32_t tag = 1u + qp_slots_used;
      last_qp = (const int8_t *)spu_dma_get_unaligned_async(
          hevc_spu_sao_dst + (size_t)qp_slots_used * qp_slot,
          j->qp_y_tab_ea + (uint64_t)y_cb * j->min_cb_width,
          j->min_cb_width, tag);
      qp_ptrs[idx] = last_qp;
      last_cb = y_cb;
      tag_mask |= (1u << tag);
      qp_slots_used++;
    }
  }
  spu_dma_wait_mask(tag_mask);
}
#endif

static inline int clip_i32(int v, int lo, int hi)
{
  return v < lo ? lo : (v > hi ? hi : v);
}

static inline int abs_i32(int v)
{
  int m = v >> 31;
  return (v ^ m) - m;
}

static inline vec_int4 spu_clip_s32(vec_int4 v, vec_int4 lo, vec_int4 hi)
{
  v = spu_sel(v, lo, spu_cmpgt(lo, v));
  v = spu_sel(v, hi, spu_cmpgt(v, hi));
  return v;
}

static inline vec_int4 spu_abs_s32(vec_int4 v)
{
  vec_int4 z = spu_splats((int32_t)0);
  return spu_sel(spu_sub(z, v), v, spu_cmpgt(v, z));
}

#ifdef __SPU__
typedef vec_uchar16 vec_uchar16_ma __attribute__((__may_alias__));
typedef vec_ushort8 vec_ushort8_ma __attribute__((__may_alias__));
#endif

static inline vec_int4 db_load4(const uint8_t *base, int pshift, int xs, int ys, int k)
{
  if (pshift == 0) {
    const uint8_t *p = base + k * xs;
    return (vec_int4){ p[0], p[ys], p[2 * ys], p[3 * ys] };
  } else {
    const int xs16 = xs >> 1;
    const int ys16 = ys >> 1;
    const uint16_t *p = (const uint16_t *)(const void *)base + k * xs16;
#ifdef __SPU__
    if (ys16 == 1 && (((uintptr_t)p & 7u) == 0u)) {
      const vec_uchar16 qw = *(const vec_uchar16_ma *)(const void *)((uintptr_t)p & ~(uintptr_t)15u);
      static const vec_uchar16 pat0 = {
        0x80, 0x80, 0, 1,  0x80, 0x80, 2, 3,
        0x80, 0x80, 4, 5,  0x80, 0x80, 6, 7
      };
      static const vec_uchar16 pat8 = {
        0x80, 0x80,  8,  9,  0x80, 0x80, 10, 11,
        0x80, 0x80, 12, 13,  0x80, 0x80, 14, 15
      };
      return (vec_int4)spu_shuffle(qw, qw, ((uintptr_t)p & 8u) ? pat8 : pat0);
    }
#endif
    return (vec_int4){ p[0], p[ys16], p[2 * ys16], p[3 * ys16] };
  }
}

static inline void db_store4(uint8_t *base, int pshift, int xs, int ys, int k, vec_int4 v)
{
  if (pshift == 0) {
    uint8_t *p = base + k * xs;
    p[0]      = (uint8_t)spu_extract(v, 0);
    p[ys]     = (uint8_t)spu_extract(v, 1);
    p[2 * ys] = (uint8_t)spu_extract(v, 2);
    p[3 * ys] = (uint8_t)spu_extract(v, 3);
  } else {
    const int xs16 = xs >> 1;
    const int ys16 = ys >> 1;
    uint16_t *p = (uint16_t *)(void *)base + k * xs16;
#ifdef __SPU__
    if (ys16 == 1 && (((uintptr_t)p & 7u) == 0u)) {
      vec_uchar16_ma *qp = (vec_uchar16_ma *)(void *)((uintptr_t)p & ~(uintptr_t)15u);
      vec_uchar16 old = *qp;
      static const vec_uchar16 pat0 = {
        18, 19, 22, 23, 26, 27, 30, 31,
         8,  9, 10, 11, 12, 13, 14, 15
      };
      static const vec_uchar16 pat8 = {
         0,  1,  2,  3,  4,  5,  6,  7,
        18, 19, 22, 23, 26, 27, 30, 31
      };
      *qp = spu_shuffle(old, (vec_uchar16)v, ((uintptr_t)p & 8u) ? pat8 : pat0);
      return;
    }
#endif
    p[0]        = (uint16_t)spu_extract(v, 0);
    p[ys16]     = (uint16_t)spu_extract(v, 1);
    p[2 * ys16] = (uint16_t)spu_extract(v, 2);
    p[3 * ys16] = (uint16_t)spu_extract(v, 3);
  }
}

static inline int chroma_tc(const hevc_spu_job_t *j, int qp_y, int c_idx, int tc_offset)
{
  int offset = (c_idx == 1) ? j->cb_qp_offset : j->cr_qp_offset;
  return tc_lut[qpc2_lut[qp_y + offset + 16] + tc_offset + 16];
}

static inline int tc_calc(int qp, int bs, int tc_offset)
{
  return tc_lut[qp + 2 * (bs - 1) + (tc_offset & -2) + 16];
}

static inline vec_short8 db_load_row8_u16(const uint16_t *p)
{
  const uintptr_t addr = (uintptr_t)p;
  if ((addr & 15u) == 0u)
    return *(const vec_short8 *)(const void *)p;
  if ((addr & 15u) == 8u) {
    static const vec_uchar16 pat8 = { 8,9,10,11,12,13,14,15, 16,17,18,19,20,21,22,23 };
    const vec_short8 lo = *(const vec_short8 *)(const void *)(p - 4);
    const vec_short8 hi = *(const vec_short8 *)(const void *)(p + 4);
    return spu_shuffle(lo, hi, pat8);
  }
  uint16_t tmp[8] __attribute__((aligned(16)));
  memcpy(tmp, p, 16);
  return *(const vec_short8 *)(const void *)tmp;
}

static inline void db_store_row6_u16(uint16_t *pm4, vec_short8 row, int write_p, int write_q)
{
  const uintptr_t addr = (uintptr_t)pm4;
  if ((addr & 15u) == 0u) {
    if (write_p && write_q) {
      *(vec_short8 *)(void *)pm4 = row;
    } else {
      uint16_t tmp[8] __attribute__((aligned(16)));
      *(vec_short8 *)(void *)tmp = row;
      if (write_p) memcpy(pm4 + 1, tmp + 1, 6);
      if (write_q) memcpy(pm4 + 4, tmp + 4, 6);
    }
  } else if ((addr & 15u) == 8u) {
    static const vec_uchar16 rmw_lo = { 0,1,2,3,4,5,6,7, 16,17,18,19,20,21,22,23 };
    static const vec_uchar16 rmw_hi = { 8,9,10,11,12,13,14,15, 24,25,26,27,28,29,30,31 };
    if (write_p) {
      vec_short8 q0 = *(vec_short8 *)(void *)(pm4 - 4);
      *(vec_short8 *)(void *)(pm4 - 4) = spu_shuffle(q0, row, rmw_lo);
    }
    if (write_q) {
      vec_short8 q1 = *(vec_short8 *)(void *)(pm4 + 4);
      *(vec_short8 *)(void *)(pm4 + 4) = spu_shuffle(row, q1, rmw_hi);
    }
  } else {
    uint16_t tmp[8] __attribute__((aligned(16)));
    *(vec_short8 *)(void *)tmp = row;
    if (write_p) memcpy(pm4 + 1, tmp + 1, 6);
    if (write_q) memcpy(pm4 + 4, tmp + 4, 6);
  }
}

/* Branchless 4-lane SPU SIMD luma filter (strong + weak, zero array boxing) */
static void __attribute__((noinline, noclone, optimize("Os"))) filter_luma_edge_4(uint8_t *pix, int xstride, int ystride,
                               int pshift, int bd_shift, int max_pix,
                               int beta_8, const int tc_8[2],
                               const uint8_t no_p[2], const uint8_t no_q[2])
{
  const int beta   = beta_8 << bd_shift;
  const int beta_3 = beta >> 3;
  const int beta_2 = beta >> 2;
  const int b_weak = (beta + (beta >> 1)) >> 3;
  const int is_dv10 = (pshift == 1 && xstride == 2 && ystride > 2);
  const int is_dh10 = (pshift == 1 && ystride == 2 && xstride > 2 && (((uintptr_t)pix & 15u) == 0u));
  const int ys16    = ystride >> 1;
  const vec_int4 v_zero = spu_splats((int32_t)0);
  const vec_int4 v_max  = spu_splats((int32_t)max_pix);
  const vec_int4 v1     = spu_splats((int32_t)1);
  const vec_int4 v2     = spu_splats((int32_t)2);
  const vec_int4 v4     = spu_splats((int32_t)4);
  const vec_int4 v8     = spu_splats((int32_t)8);
  static const vec_uchar16 p16l = {  0, 1, 16,17,  2, 3, 18,19,  4, 5, 20,21,  6, 7, 22,23 };
  static const vec_uchar16 p16h = {  8, 9, 24,25, 10,11, 26,27, 12,13, 28,29, 14,15, 30,31 };
  static const vec_uchar16 p32l = {  0, 1,  2, 3, 16,17, 18,19,  4, 5,  6, 7, 20,21, 22,23 };
  static const vec_uchar16 p32h = {  8, 9, 10,11, 24,25, 26,27, 12,13, 14,15, 28,29, 30,31 };
  static const vec_uchar16 t4a  = {  0, 1,  8, 9, 16,17, 24,25,  2, 3, 10,11, 18,19, 26,27 };
  static const vec_uchar16 t4b  = {  4, 5, 12,13, 20,21, 28,29,  6, 7, 14,15, 22,23, 30,31 };
  static const vec_uchar16 mlo  = {  0, 1,  2, 3,  4, 5,  6, 7, 16,17, 18,19, 20,21, 22,23 };
  static const vec_uchar16 mhi  = {  8, 9, 10,11, 12,13, 14,15, 24,25, 26,27, 28,29, 30,31 };
#if !defined(__SPU__) && defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
  static const vec_uchar16 u16_hi = { 0,1,16,16, 2,3,16,16, 4,5,16,16, 6,7,16,16 };
  static const vec_uchar16 u16_lo = { 8,9,16,16, 10,11,16,16, 12,13,16,16, 14,15,16,16 };
  static const vec_uchar16 pk_eo  = { 0,1, 4,5, 8,9, 12,13, 16,17, 20,21, 24,25, 28,29 };
#else
  static const vec_uchar16 u16_hi = { 16,16,0,1, 16,16,2,3, 16,16,4,5, 16,16,6,7 };
  static const vec_uchar16 u16_lo = { 16,16,8,9, 16,16,10,11, 16,16,12,13, 16,16,14,15 };
  static const vec_uchar16 pk_eo  = { 2,3, 6,7, 10,11, 14,15, 18,19, 22,23, 26,27, 30,31 };
#endif

  vec_short8 hr_m4 = {0}, hr_p3 = {0};
  vec_int4 h_p2[2], h_p1[2], h_p0[2], h_q0[2], h_q1[2], h_q2[2];
  int h_did_p = 0, h_did_q = 0;
  if (is_dh10) {
    if (tc_8[0] <= 0 && tc_8[1] <= 0)
      return;
    const vec_short8 hr_m3 = *(const vec_short8 *)(const void *)(pix - 3 * xstride);
    const vec_short8 hr_m2 = *(const vec_short8 *)(const void *)(pix - 2 * xstride);
    const vec_short8 hr_m1 = *(const vec_short8 *)(const void *)(pix - xstride);
    const vec_short8 hr_p0 = *(const vec_short8 *)(const void *)(pix);
    const vec_short8 hr_p1 = *(const vec_short8 *)(const void *)(pix + xstride);
    const vec_short8 hr_p2 = *(const vec_short8 *)(const void *)(pix + 2 * xstride);
    hr_m4 = *(const vec_short8 *)(const void *)(pix - 4 * xstride);
    hr_p3 = *(const vec_short8 *)(const void *)(pix + 3 * xstride);
    h_p2[0] = (vec_int4)spu_shuffle((vec_uchar16)hr_m3, (vec_uchar16)v_zero, u16_hi);
    h_p2[1] = (vec_int4)spu_shuffle((vec_uchar16)hr_m3, (vec_uchar16)v_zero, u16_lo);
    h_p1[0] = (vec_int4)spu_shuffle((vec_uchar16)hr_m2, (vec_uchar16)v_zero, u16_hi);
    h_p1[1] = (vec_int4)spu_shuffle((vec_uchar16)hr_m2, (vec_uchar16)v_zero, u16_lo);
    h_p0[0] = (vec_int4)spu_shuffle((vec_uchar16)hr_m1, (vec_uchar16)v_zero, u16_hi);
    h_p0[1] = (vec_int4)spu_shuffle((vec_uchar16)hr_m1, (vec_uchar16)v_zero, u16_lo);
    h_q0[0] = (vec_int4)spu_shuffle((vec_uchar16)hr_p0, (vec_uchar16)v_zero, u16_hi);
    h_q0[1] = (vec_int4)spu_shuffle((vec_uchar16)hr_p0, (vec_uchar16)v_zero, u16_lo);
    h_q1[0] = (vec_int4)spu_shuffle((vec_uchar16)hr_p1, (vec_uchar16)v_zero, u16_hi);
    h_q1[1] = (vec_int4)spu_shuffle((vec_uchar16)hr_p1, (vec_uchar16)v_zero, u16_lo);
    h_q2[0] = (vec_int4)spu_shuffle((vec_uchar16)hr_p2, (vec_uchar16)v_zero, u16_hi);
    h_q2[1] = (vec_int4)spu_shuffle((vec_uchar16)hr_p2, (vec_uchar16)v_zero, u16_lo);
  }

  for (int j = 0; j < 2; j++) {
    const int tc = tc_8[j] << bd_shift;
    if (tc <= 0)
      continue;

    uint8_t *base = pix + j * 4 * ystride;
    vec_int4 vp2, vp1, vp0, vq0, vq1, vq2, vp3_v = v_zero, vq3_v = v_zero;
    vec_short8 tb0 = {0}, tb3 = {0};
    uint16_t *pm4 = (uint16_t *)(void *)base - 4;
    if (is_dv10) {
      vec_short8 r0 = db_load_row8_u16(pm4);
      vec_short8 r1 = db_load_row8_u16(pm4 + ys16);
      vec_short8 r2 = db_load_row8_u16(pm4 + 2 * ys16);
      vec_short8 r3 = db_load_row8_u16(pm4 + 3 * ys16);
      vec_short8 a0 = spu_shuffle(r0, r1, p16l), a1 = spu_shuffle(r0, r1, p16h);
      vec_short8 a2 = spu_shuffle(r2, r3, p16l), a3 = spu_shuffle(r2, r3, p16h);
      tb0 = spu_shuffle(a0, a2, p32l);
      vec_short8 tb1 = spu_shuffle(a0, a2, p32h);
      vec_short8 tb2 = spu_shuffle(a1, a3, p32l);
      tb3 = spu_shuffle(a1, a3, p32h);
      vp2 = (vec_int4)spu_shuffle((vec_uchar16)tb0, (vec_uchar16)v_zero, u16_lo);
      vp1 = (vec_int4)spu_shuffle((vec_uchar16)tb1, (vec_uchar16)v_zero, u16_hi);
      vp0 = (vec_int4)spu_shuffle((vec_uchar16)tb1, (vec_uchar16)v_zero, u16_lo);
      vq0 = (vec_int4)spu_shuffle((vec_uchar16)tb2, (vec_uchar16)v_zero, u16_hi);
      vq1 = (vec_int4)spu_shuffle((vec_uchar16)tb2, (vec_uchar16)v_zero, u16_lo);
      vq2 = (vec_int4)spu_shuffle((vec_uchar16)tb3, (vec_uchar16)v_zero, u16_hi);
    } else if (is_dh10) {
      vp2 = h_p2[j]; vp1 = h_p1[j]; vp0 = h_p0[j];
      vq0 = h_q0[j]; vq1 = h_q1[j]; vq2 = h_q2[j];
    } else {
      vp2 = db_load4(base, pshift, xstride, ystride, -3);
      vp1 = db_load4(base, pshift, xstride, ystride, -2);
      vp0 = db_load4(base, pshift, xstride, ystride, -1);
      vq0 = db_load4(base, pshift, xstride, ystride,  0);
      vq1 = db_load4(base, pshift, xstride, ystride,  1);
      vq2 = db_load4(base, pshift, xstride, ystride,  2);
    }

    vec_int4 vdp = spu_abs_s32(spu_sub(spu_add(vp2, vp0), spu_sl(vp1, 1)));
    vec_int4 vdq = spu_abs_s32(spu_sub(spu_add(vq2, vq0), spu_sl(vq1, 1)));
    const int dp0 = spu_extract(vdp, 0);
    const int dp3 = spu_extract(vdp, 3);
    const int dq0 = spu_extract(vdq, 0);
    const int dq3 = spu_extract(vdq, 3);
    const int d0  = dp0 + dq0;
    const int d3  = dp3 + dq3;

    if (d0 + d3 >= beta)
      continue;

    const int np   = no_p[j];
    const int nq   = no_q[j];
    const int tc25 = (tc * 5 + 1) >> 1;
    const vec_int4 vtc  = spu_splats((int32_t)tc);
    const vec_int4 vntc = spu_splats((int32_t)-tc);

    vec_int4 vp3, vq3;
    if (is_dv10) {
      vp3 = vp3_v = (vec_int4)spu_shuffle((vec_uchar16)tb0, (vec_uchar16)v_zero, u16_hi);
      vq3 = vq3_v = (vec_int4)spu_shuffle((vec_uchar16)tb3, (vec_uchar16)v_zero, u16_lo);
    } else if (is_dh10) {
      const vec_uchar16 pat_hl = j ? u16_lo : u16_hi;
      vp3 = (vec_int4)spu_shuffle((vec_uchar16)hr_m4, (vec_uchar16)v_zero, pat_hl);
      vq3 = (vec_int4)spu_shuffle((vec_uchar16)hr_p3, (vec_uchar16)v_zero, pat_hl);
    } else {
      vp3 = db_load4(base, pshift, xstride, ystride, -4);
      vq3 = db_load4(base, pshift, xstride, ystride,  3);
    }
    vec_int4 v30 = spu_add(spu_abs_s32(spu_sub(vp3, vp0)), spu_abs_s32(spu_sub(vq3, vq0)));
    vec_int4 v00 = spu_abs_s32(spu_sub(vp0, vq0));

    vec_int4 out_p2 = vp2, out_p1 = vp1, out_p0 = vp0;
    vec_int4 out_q0 = vq0, out_q1 = vq1, out_q2 = vq2;
    int did_write = 0;

    if ((d0 << 1) < beta_2 && (d3 << 1) < beta_2 &&
        spu_extract(v30, 0) < beta_3 && spu_extract(v30, 3) < beta_3 &&
        spu_extract(v00, 0) < tc25   && spu_extract(v00, 3) < tc25) {
      const int tc2 = tc << 1;
      const vec_int4 vtc2  = spu_splats((int32_t)tc2);
      const vec_int4 vntc2 = spu_splats((int32_t)-tc2);

      if (!np) {
        vec_int4 t0  = spu_add(spu_add(vp2, spu_sl(spu_add(spu_add(vp1, vp0), vq0), 1)), spu_add(vq1, v4));
        vec_int4 np0 = spu_add(vp0, spu_clip_s32(spu_sub(spu_rlmaska(t0, -3), vp0), vntc2, vtc2));
        vec_int4 t1  = spu_add(spu_add(spu_add(vp2, vp1), spu_add(vp0, vq0)), v2);
        vec_int4 np1 = spu_add(vp1, spu_clip_s32(spu_sub(spu_rlmaska(t1, -2), vp1), vntc2, vtc2));
        vec_int4 t2  = spu_add(spu_add(spu_sl(vp3, 1), spu_add(spu_sl(vp2, 1), vp2)),
                               spu_add(spu_add(vp1, vp0), spu_add(vq0, v4)));
        vec_int4 np2 = spu_add(vp2, spu_clip_s32(spu_sub(spu_rlmaska(t2, -3), vp2), vntc, vtc));
        if (is_dv10) {
          out_p2 = np2; out_p1 = np1; out_p0 = np0; did_write = 1;
        } else if (is_dh10) {
          h_p2[j] = np2; h_p1[j] = np1; h_p0[j] = np0; h_did_p = 1;
        } else {
          db_store4(base, pshift, xstride, ystride, -3, np2);
          db_store4(base, pshift, xstride, ystride, -2, np1);
          db_store4(base, pshift, xstride, ystride, -1, np0);
        }
      }
      if (!nq) {
        vec_int4 t0  = spu_add(spu_add(vq2, spu_sl(spu_add(spu_add(vq1, vq0), vp0), 1)), spu_add(vp1, v4));
        vec_int4 nq0 = spu_add(vq0, spu_clip_s32(spu_sub(spu_rlmaska(t0, -3), vq0), vntc2, vtc2));
        vec_int4 t1  = spu_add(spu_add(spu_add(vp0, vq0), spu_add(vq1, vq2)), v2);
        vec_int4 nq1 = spu_add(vq1, spu_clip_s32(spu_sub(spu_rlmaska(t1, -2), vq1), vntc2, vtc2));
        vec_int4 t2  = spu_add(spu_add(spu_sl(vq3, 1), spu_add(spu_sl(vq2, 1), vq2)),
                               spu_add(spu_add(vq1, vq0), spu_add(vp0, v4)));
        vec_int4 nq2 = spu_add(vq2, spu_clip_s32(spu_sub(spu_rlmaska(t2, -3), vq2), vntc, vtc));
        if (is_dv10) {
          out_q0 = nq0; out_q1 = nq1; out_q2 = nq2; did_write = 1;
        } else if (is_dh10) {
          h_q0[j] = nq0; h_q1[j] = nq1; h_q2[j] = nq2; h_did_q = 1;
        } else {
          db_store4(base, pshift, xstride, ystride, 0, nq0);
          db_store4(base, pshift, xstride, ystride, 1, nq1);
          db_store4(base, pshift, xstride, ystride, 2, nq2);
        }
      }
    } else {
      const int nd_p = (dp0 + dp3 < b_weak) ? 2 : 1;
      const int nd_q = (dq0 + dq3 < b_weak) ? 2 : 1;
      const int tc_2 = tc >> 1;
      vec_int4 v_dq0  = spu_sub(vq0, vp0);
      vec_int4 v_dq1  = spu_sub(vq1, vp1);
      vec_int4 v_num  = spu_add(spu_sub(spu_add(spu_sl(v_dq0, 3), v_dq0),
                                        spu_add(spu_sl(v_dq1, 1), v_dq1)),
                                v8);
      vec_int4 v_d0   = spu_rlmaska(v_num, -4);
      vec_uint4 v_act = spu_cmpgt(spu_splats((int32_t)(10 * tc)), spu_abs_s32(v_d0));
      uint32_t any    = spu_extract(v_act, 0) | spu_extract(v_act, 1) |
                        spu_extract(v_act, 2) | spu_extract(v_act, 3);
      if (!any)
        continue;

      vec_int4 v_delta = spu_and(spu_clip_s32(v_d0, vntc, vtc), (vec_int4)v_act);
      if (!np) {
        vec_int4 np0 = spu_clip_s32(spu_add(vp0, v_delta), v_zero, v_max);
        if (is_dv10) { out_p0 = np0; did_write = 1; }
        else if (is_dh10) { h_p0[j] = np0; h_did_p = 1; }
        else db_store4(base, pshift, xstride, ystride, -1, np0);
        if (nd_p > 1) {
          vec_int4 v_t   = spu_add(spu_sub(spu_rlmaska(spu_add(spu_add(vp2, np0), v1), -1), vp1), v_delta);
          vec_int4 v_dp1 = spu_and(spu_clip_s32(spu_rlmaska(v_t, -1),
                                                spu_splats((int32_t)-tc_2), spu_splats((int32_t)tc_2)),
                                   (vec_int4)v_act);
          vec_int4 np1   = spu_clip_s32(spu_add(vp1, v_dp1), v_zero, v_max);
          if (is_dv10) out_p1 = np1;
          else if (is_dh10) h_p1[j] = np1;
          else db_store4(base, pshift, xstride, ystride, -2, np1);
        }
      }
      if (!nq) {
        vec_int4 nq0 = spu_clip_s32(spu_sub(vq0, v_delta), v_zero, v_max);
        if (is_dv10) { out_q0 = nq0; did_write = 1; }
        else if (is_dh10) { h_q0[j] = nq0; h_did_q = 1; }
        else db_store4(base, pshift, xstride, ystride, 0, nq0);
        if (nd_q > 1) {
          vec_int4 v_t   = spu_sub(spu_sub(spu_rlmaska(spu_add(spu_add(vq2, nq0), v1), -1), vq1), v_delta);
          vec_int4 v_dq  = spu_and(spu_clip_s32(spu_rlmaska(v_t, -1),
                                                spu_splats((int32_t)-tc_2), spu_splats((int32_t)tc_2)),
                                   (vec_int4)v_act);
          vec_int4 nq1   = spu_clip_s32(spu_add(vq1, v_dq), v_zero, v_max);
          if (is_dv10) out_q1 = nq1;
          else if (is_dh10) h_q1[j] = nq1;
          else db_store4(base, pshift, xstride, ystride, 1, nq1);
        }
      }
    }
    if (is_dv10 && did_write) {
      vec_short8 ob0 = (vec_short8)spu_shuffle((vec_uchar16)vp3_v,  (vec_uchar16)out_p2, pk_eo);
      vec_short8 ob1 = (vec_short8)spu_shuffle((vec_uchar16)out_p1, (vec_uchar16)out_p0, pk_eo);
      vec_short8 ob2 = (vec_short8)spu_shuffle((vec_uchar16)out_q0, (vec_uchar16)out_q1, pk_eo);
      vec_short8 ob3 = (vec_short8)spu_shuffle((vec_uchar16)out_q2, (vec_uchar16)vq3_v,  pk_eo);
      vec_short8 e01 = spu_shuffle(ob0, ob1, t4a), e23 = spu_shuffle(ob0, ob1, t4b);
      vec_short8 f01 = spu_shuffle(ob2, ob3, t4a), f23 = spu_shuffle(ob2, ob3, t4b);
      vec_short8 or0 = spu_shuffle(e01, f01, mlo);
      vec_short8 or1 = spu_shuffle(e01, f01, mhi);
      vec_short8 or2 = spu_shuffle(e23, f23, mlo);
      vec_short8 or3 = spu_shuffle(e23, f23, mhi);
      db_store_row6_u16(pm4,            or0, !np, !nq);
      db_store_row6_u16(pm4 + ys16,     or1, !np, !nq);
      db_store_row6_u16(pm4 + 2 * ys16, or2, !np, !nq);
      db_store_row6_u16(pm4 + 3 * ys16, or3, !np, !nq);
    }
  }
  if (is_dh10) {
    if (h_did_p) {
      *(vec_short8 *)(void *)(pix - 3 * xstride) = (vec_short8)spu_shuffle((vec_uchar16)h_p2[0], (vec_uchar16)h_p2[1], pk_eo);
      *(vec_short8 *)(void *)(pix - 2 * xstride) = (vec_short8)spu_shuffle((vec_uchar16)h_p1[0], (vec_uchar16)h_p1[1], pk_eo);
      *(vec_short8 *)(void *)(pix -     xstride) = (vec_short8)spu_shuffle((vec_uchar16)h_p0[0], (vec_uchar16)h_p0[1], pk_eo);
    }
    if (h_did_q) {
      *(vec_short8 *)(void *)(pix)               = (vec_short8)spu_shuffle((vec_uchar16)h_q0[0], (vec_uchar16)h_q0[1], pk_eo);
      *(vec_short8 *)(void *)(pix +     xstride) = (vec_short8)spu_shuffle((vec_uchar16)h_q1[0], (vec_uchar16)h_q1[1], pk_eo);
      *(vec_short8 *)(void *)(pix + 2 * xstride) = (vec_short8)spu_shuffle((vec_uchar16)h_q2[0], (vec_uchar16)h_q2[1], pk_eo);
    }
  }
}

#ifdef __SPU__
static inline vec_short8 db_clip_s16(vec_short8 v, vec_short8 lo, vec_short8 hi)
{
  v = spu_sel(v, lo, spu_cmpgt(lo, v));
  v = spu_sel(v, hi, spu_cmpgt(v, hi));
  return v;
}

static inline vec_short8 db_abs_s16(vec_short8 v)
{
  vec_short8 z = spu_splats((int16_t)0);
  return spu_sel(spu_sub(z, v), v, spu_cmpgt(v, z));
}

/* 8-lane 10-bit vec_short8 horizontal luma filter (both 4-px halves in parallel,
 * zero unpack/pack shuffles, bit-exact with filter_luma_edge_4 for bd_shift==2). */
static void __attribute__((noinline)) filter_luma_h8_u16(uint8_t *pix, int ystride_b,
                                                       int max_pix, int beta_8,
                                                       const int tc_8[2],
                                                       const uint8_t no_p[2],
                                                       const uint8_t no_q[2])
{
  const int tc0 = tc_8[0] << 2;
  const int tc1 = tc_8[1] << 2;
  if (tc0 <= 0 && tc1 <= 0)
    return;

  const int beta   = beta_8 << 2;
  const int beta_3 = beta >> 3;
  const int beta_2 = beta >> 2;
  const int b_weak = (beta + (beta >> 1)) >> 3;
  const int str16  = ystride_b >> 1;
  uint16_t *p = (uint16_t *)(void *)pix;

  const vec_short8 vp2 = *(const vec_short8 *)(const void *)(p - 3 * str16);
  const vec_short8 vp1 = *(const vec_short8 *)(const void *)(p - 2 * str16);
  const vec_short8 vp0 = *(const vec_short8 *)(const void *)(p -     str16);
  const vec_short8 vq0 = *(const vec_short8 *)(const void *)(p);
  const vec_short8 vq1 = *(const vec_short8 *)(const void *)(p +     str16);
  const vec_short8 vq2 = *(const vec_short8 *)(const void *)(p + 2 * str16);

  const vec_short8 vdp = db_abs_s16(spu_sub(spu_add(vp2, vp0), spu_sl(vp1, 1)));
  const vec_short8 vdq = db_abs_s16(spu_sub(spu_add(vq2, vq0), spu_sl(vq1, 1)));

  const int dp0 = spu_extract(vdp, 0), dp3 = spu_extract(vdp, 3);
  const int dq0 = spu_extract(vdq, 0), dq3 = spu_extract(vdq, 3);
  const int dp4 = spu_extract(vdp, 4), dp7 = spu_extract(vdp, 7);
  const int dq4 = spu_extract(vdq, 4), dq7 = spu_extract(vdq, 7);
  const int d0_L = dp0 + dq0, d3_L = dp3 + dq3;
  const int d0_R = dp4 + dq4, d3_R = dp7 + dq7;
  const int act_L = (tc0 > 0) && (d0_L + d3_L < beta);
  const int act_R = (tc1 > 0) && (d0_R + d3_R < beta);
  if (!act_L && !act_R)
    return;

  const vec_short8 vp3 = *(const vec_short8 *)(const void *)(p - 4 * str16);
  const vec_short8 vq3 = *(const vec_short8 *)(const void *)(p + 3 * str16);
  const vec_short8 v30 = spu_add(db_abs_s16(spu_sub(vp3, vp0)), db_abs_s16(spu_sub(vq3, vq0)));
  const vec_short8 v00 = db_abs_s16(spu_sub(vp0, vq0));

  const int tc25_L = (tc0 * 5 + 1) >> 1;
  const int tc25_R = (tc1 * 5 + 1) >> 1;
  const int str_L = act_L && (d0_L << 1) < beta_2 && (d3_L << 1) < beta_2 &&
                    spu_extract(v30, 0) < beta_3 && spu_extract(v30, 3) < beta_3 &&
                    spu_extract(v00, 0) < tc25_L && spu_extract(v00, 3) < tc25_L;
  const int str_R = act_R && (d0_R << 1) < beta_2 && (d3_R << 1) < beta_2 &&
                    spu_extract(v30, 4) < beta_3 && spu_extract(v30, 7) < beta_3 &&
                    spu_extract(v00, 4) < tc25_R && spu_extract(v00, 7) < tc25_R;

  const vec_short8 v_zero = spu_splats((int16_t)0);
  const vec_short8 v_max  = spu_splats((int16_t)max_pix);
  const vec_short8 v1     = spu_splats((int16_t)1);
  const vec_short8 v2     = spu_splats((int16_t)2);
  const vec_short8 v4     = spu_splats((int16_t)4);
  const vec_short8 v8     = spu_splats((int16_t)8);
  const vec_short8 vtc    = (vec_short8){ (int16_t)tc0, (int16_t)tc0, (int16_t)tc0, (int16_t)tc0,
                                          (int16_t)tc1, (int16_t)tc1, (int16_t)tc1, (int16_t)tc1 };
  const vec_short8 vntc   = spu_sub(v_zero, vtc);
  const vec_ushort8 v_act = db_lr_mask[act_L | (act_R << 1)];
  const vec_ushort8 v_str = db_lr_mask[str_L | (str_R << 1)];

  vec_short8 out_p2 = vp2, out_p1 = vp1, out_p0 = vp0;
  vec_short8 out_q0 = vq0, out_q1 = vq1, out_q2 = vq2;

  if (str_L || str_R) {
    const vec_short8 vtc2  = spu_sl(vtc, 1);
    const vec_short8 vntc2 = spu_sub(v_zero, vtc2);

    vec_short8 t0p = spu_add(spu_add(vp2, spu_sl(spu_add(spu_add(vp1, vp0), vq0), 1)), spu_add(vq1, v4));
    vec_short8 sp0 = spu_add(vp0, db_clip_s16(spu_sub((vec_short8)spu_rlmask((vec_ushort8)t0p, -3), vp0), vntc2, vtc2));
    vec_short8 t1p = spu_add(spu_add(spu_add(vp2, vp1), spu_add(vp0, vq0)), v2);
    vec_short8 sp1 = spu_add(vp1, db_clip_s16(spu_sub((vec_short8)spu_rlmask((vec_ushort8)t1p, -2), vp1), vntc2, vtc2));
    vec_short8 t2p = spu_add(spu_add(spu_sl(vp3, 1), spu_add(spu_sl(vp2, 1), vp2)),
                             spu_add(spu_add(vp1, vp0), spu_add(vq0, v4)));
    vec_short8 sp2 = spu_add(vp2, db_clip_s16(spu_sub((vec_short8)spu_rlmask((vec_ushort8)t2p, -3), vp2), vntc, vtc));

    vec_short8 t0q = spu_add(spu_add(vq2, spu_sl(spu_add(spu_add(vq1, vq0), vp0), 1)), spu_add(vp1, v4));
    vec_short8 sq0 = spu_add(vq0, db_clip_s16(spu_sub((vec_short8)spu_rlmask((vec_ushort8)t0q, -3), vq0), vntc2, vtc2));
    vec_short8 t1q = spu_add(spu_add(spu_add(vp0, vq0), spu_add(vq1, vq2)), v2);
    vec_short8 sq1 = spu_add(vq1, db_clip_s16(spu_sub((vec_short8)spu_rlmask((vec_ushort8)t1q, -2), vq1), vntc2, vtc2));
    vec_short8 t2q = spu_add(spu_add(spu_sl(vq3, 1), spu_add(spu_sl(vq2, 1), vq2)),
                             spu_add(spu_add(vq1, vq0), spu_add(vp0, v4)));
    vec_short8 sq2 = spu_add(vq2, db_clip_s16(spu_sub((vec_short8)spu_rlmask((vec_ushort8)t2q, -3), vq2), vntc, vtc));

    out_p2 = spu_sel(out_p2, sp2, v_str);
    out_p1 = spu_sel(out_p1, sp1, v_str);
    out_p0 = spu_sel(out_p0, sp0, v_str);
    out_q0 = spu_sel(out_q0, sq0, v_str);
    out_q1 = spu_sel(out_q1, sq1, v_str);
    out_q2 = spu_sel(out_q2, sq2, v_str);
  }

  if ((act_L && !str_L) || (act_R && !str_R)) {
    const vec_short8 v_b16   = spu_splats((int16_t)16384);
    const vec_short8 v_b4    = spu_splats((int16_t)1024);
    const vec_short8 v_b1    = spu_splats((int16_t)8192);
    const vec_short8 v_dq0   = spu_sub(vq0, vp0);
    const vec_short8 v_dq1   = spu_sub(vq1, vp1);
    const vec_short8 v_num   = spu_add(spu_sub(spu_add(spu_sl(v_dq0, 3), v_dq0),
                                               spu_add(spu_sl(v_dq1, 1), v_dq1)), v8);
    const vec_short8 v_d0    = spu_sub((vec_short8)spu_rlmask((vec_ushort8)spu_add(v_num, v_b16), -4), v_b4);
    const vec_short8 v_10tc  = (vec_short8){ (int16_t)(10 * tc0), (int16_t)(10 * tc0), (int16_t)(10 * tc0), (int16_t)(10 * tc0),
                                             (int16_t)(10 * tc1), (int16_t)(10 * tc1), (int16_t)(10 * tc1), (int16_t)(10 * tc1) };
    const vec_ushort8 v_wact = spu_andc(spu_and(spu_cmpgt(v_10tc, db_abs_s16(v_d0)), v_act), v_str);
    const vec_short8 v_delta = spu_and(db_clip_s16(v_d0, vntc, vtc), (vec_short8)v_wact);

    const vec_short8 wp0 = db_clip_s16(spu_add(vp0, v_delta), v_zero, v_max);
    const vec_short8 wq0 = db_clip_s16(spu_sub(vq0, v_delta), v_zero, v_max);
    out_p0 = spu_sel(out_p0, wp0, v_wact);
    out_q0 = spu_sel(out_q0, wq0, v_wact);

    const vec_short8 v_tc2  = (vec_short8)spu_rlmask((vec_ushort8)vtc, -1);
    const vec_short8 v_ntc2 = spu_sub(v_zero, v_tc2);
    const vec_ushort8 v_mp  = db_lr_mask[(dp0 + dp3 < b_weak) | ((dp4 + dp7 < b_weak) << 1)];
    const vec_ushort8 v_mq  = db_lr_mask[(dq0 + dq3 < b_weak) | ((dq4 + dq7 < b_weak) << 1)];
    const vec_ushort8 v_wp1 = spu_and(v_wact, v_mp);
    const vec_ushort8 v_wq1 = spu_and(v_wact, v_mq);

    vec_short8 v_tp  = spu_add(spu_sub((vec_short8)spu_rlmask((vec_ushort8)spu_add(spu_add(vp2, wp0), v1), -1), vp1), v_delta);
    vec_short8 v_dp1 = db_clip_s16(spu_sub((vec_short8)spu_rlmask((vec_ushort8)spu_add(v_tp, v_b16), -1), v_b1), v_ntc2, v_tc2);
    out_p1 = spu_sel(out_p1, db_clip_s16(spu_add(vp1, v_dp1), v_zero, v_max), v_wp1);

    vec_short8 v_tq  = spu_sub(spu_sub((vec_short8)spu_rlmask((vec_ushort8)spu_add(spu_add(vq2, wq0), v1), -1), vq1), v_delta);
    vec_short8 v_dq  = db_clip_s16(spu_sub((vec_short8)spu_rlmask((vec_ushort8)spu_add(v_tq, v_b16), -1), v_b1), v_ntc2, v_tc2);
    out_q1 = spu_sel(out_q1, db_clip_s16(spu_add(vq1, v_dq), v_zero, v_max), v_wq1);
  }

  if (!no_p[0] || !no_p[1]) {
    const vec_ushort8 v_np = db_lr_mask[(no_p[0] != 0) | ((no_p[1] != 0) << 1)];
    *(vec_short8 *)(void *)(p - 3 * str16) = spu_sel(out_p2, vp2, v_np);
    *(vec_short8 *)(void *)(p - 2 * str16) = spu_sel(out_p1, vp1, v_np);
    *(vec_short8 *)(void *)(p -     str16) = spu_sel(out_p0, vp0, v_np);
  }
  if (!no_q[0] || !no_q[1]) {
    const vec_ushort8 v_nq = db_lr_mask[(no_q[0] != 0) | ((no_q[1] != 0) << 1)];
    *(vec_short8 *)(void *)(p)             = spu_sel(out_q0, vq0, v_nq);
    *(vec_short8 *)(void *)(p +     str16) = spu_sel(out_q1, vq1, v_nq);
    *(vec_short8 *)(void *)(p + 2 * str16) = spu_sel(out_q2, vq2, v_nq);
  }
}

/* 4-row 10-bit vec_short8 vertical luma filter: computes p (lanes 0..3) and
 * q (lanes 4..7) simultaneously with zero 16<->32 unpack/pack shuffles.
 * Bit-exact with filter_luma_edge_4 (is_dv10, bd_shift==2). */
static void __attribute__((noinline, optimize("O2"))) filter_luma_v4_u16(uint8_t *pix, int ystride_b,
                                                       int max_pix, int beta_8,
                                                       int tc_8, uint8_t no_p, uint8_t no_q)
{
  const int tc = tc_8 << 2;
  if (tc <= 0 || (no_p && no_q))
    return;

  const int beta   = beta_8 << 2;
  const int beta_3 = beta >> 3;
  const int beta_2 = beta >> 2;
  const int b_weak = (beta + (beta >> 1)) >> 3;
  const int ys16   = ystride_b >> 1;
  uint16_t *pm4    = (uint16_t *)(void *)pix - 4;

  static const vec_uchar16 p16l   = {  0, 1, 16,17,  2, 3, 18,19,  4, 5, 20,21,  6, 7, 22,23 };
  static const vec_uchar16 p16h   = {  8, 9, 24,25, 10,11, 26,27, 12,13, 28,29, 14,15, 30,31 };
  static const vec_uchar16 p32l   = {  0, 1,  2, 3, 16,17, 18,19,  4, 5,  6, 7, 20,21, 22,23 };
  static const vec_uchar16 p32h   = {  8, 9, 10,11, 24,25, 26,27, 12,13, 14,15, 28,29, 30,31 };
  static const vec_uchar16 pat_lh = {  8, 9, 10,11, 12,13, 14,15, 16,17, 18,19, 20,21, 22,23 };
  static const vec_uchar16 pat_hl = {  0, 1,  2, 3,  4, 5,  6, 7, 24,25, 26,27, 28,29, 30,31 };
  static const vec_uchar16 pat_sw = {  8, 9, 10,11, 12,13, 14,15,  0, 1,  2, 3,  4, 5,  6, 7 };
  static const vec_uchar16 pat_ll = {  0, 1,  2, 3,  4, 5,  6, 7, 16,17, 18,19, 20,21, 22,23 };
  static const vec_uchar16 pat_hh = {  8, 9, 10,11, 12,13, 14,15, 24,25, 26,27, 28,29, 30,31 };
  static const vec_uchar16 t4a    = {  0, 1,  8, 9, 16,17, 24,25,  2, 3, 10,11, 18,19, 26,27 };
  static const vec_uchar16 t4b    = {  4, 5, 12,13, 20,21, 28,29,  6, 7, 14,15, 22,23, 30,31 };

  const int fast_al16 = ((((uintptr_t)pix | (uint32_t)ystride_b) & 15u) == 0u);
  static const vec_uchar16 pat8   = { 8,9,10,11,12,13,14,15, 16,17,18,19,20,21,22,23 };
  static const vec_uchar16 rmw_lo = { 0,1,2,3,4,5,6,7, 16,17,18,19,20,21,22,23 };
  static const vec_uchar16 rmw_hi = { 8,9,10,11,12,13,14,15, 24,25,26,27,28,29,30,31 };
  vec_short8 q00, q01, q02, q03, q10, q11, q12, q13;
  vec_short8 r0, r1, r2, r3;
  if (__builtin_expect(fast_al16, 1)) {
    q00 = *(const vec_short8 *)(const void *)(pix - 16);
    q10 = *(const vec_short8 *)(const void *)(pix);
    q01 = *(const vec_short8 *)(const void *)(pix - 16 + ystride_b);
    q11 = *(const vec_short8 *)(const void *)(pix + ystride_b);
    q02 = *(const vec_short8 *)(const void *)(pix - 16 + 2 * ystride_b);
    q12 = *(const vec_short8 *)(const void *)(pix + 2 * ystride_b);
    q03 = *(const vec_short8 *)(const void *)(pix - 16 + 3 * ystride_b);
    q13 = *(const vec_short8 *)(const void *)(pix + 3 * ystride_b);
    r0 = spu_shuffle(q00, q10, pat8);
    r1 = spu_shuffle(q01, q11, pat8);
    r2 = spu_shuffle(q02, q12, pat8);
    r3 = spu_shuffle(q03, q13, pat8);
  } else {
    r0 = db_load_row8_u16(pm4);
    r1 = db_load_row8_u16(pm4 + ys16);
    r2 = db_load_row8_u16(pm4 + 2 * ys16);
    r3 = db_load_row8_u16(pm4 + 3 * ys16);
    q00 = q01 = q02 = q03 = q10 = q11 = q12 = q13 = r0;
  }
  vec_short8 a0 = spu_shuffle(r0, r1, p16l), a1 = spu_shuffle(r0, r1, p16h);
  vec_short8 a2 = spu_shuffle(r2, r3, p16l), a3 = spu_shuffle(r2, r3, p16h);
  vec_short8 tb0 = spu_shuffle(a0, a2, p32l);
  vec_short8 tb1 = spu_shuffle(a0, a2, p32h);
  vec_short8 tb2 = spu_shuffle(a1, a3, p32l);
  vec_short8 tb3 = spu_shuffle(a1, a3, p32h);

  /* Pack p (lanes 0..3) and q (lanes 4..7) together */
  const vec_short8 vpq3 = spu_shuffle(tb0, tb3, pat_hl);
  const vec_short8 vpq2 = spu_shuffle(tb0, tb3, pat_lh);
  const vec_short8 vpq1 = spu_shuffle(tb1, tb2, pat_hl);
  const vec_short8 vpq0 = spu_shuffle(tb1, tb2, pat_lh);

  const vec_short8 vdpq = db_abs_s16(spu_add(spu_sub(vpq2, spu_sl(vpq1, 1)), vpq0));
  const int dp0 = spu_extract(vdpq, 0), dp3 = spu_extract(vdpq, 3);
  const int dq0 = spu_extract(vdpq, 4), dq3 = spu_extract(vdpq, 7);
  const int d0 = dp0 + dq0, d3 = dp3 + dq3;
  if (d0 + d3 >= beta)
    return;

  const vec_short8 v30_v = db_abs_s16(spu_sub(vpq3, vpq0));
  const vec_short8 vopp0 = spu_shuffle(vpq0, vpq0, pat_sw);
  const vec_short8 vopp1 = spu_shuffle(vpq1, vpq1, pat_sw);
  const vec_short8 v00_v = db_abs_s16(spu_sub(vpq0, vopp0));
  const int tc25 = (tc * 5 + 1) >> 1;
  const int is_strong = ((d0 << 1) < beta_2) && ((d3 << 1) < beta_2) &&
                        (spu_extract(v30_v, 0) + spu_extract(v30_v, 4) < beta_3) &&
                        (spu_extract(v30_v, 3) + spu_extract(v30_v, 7) < beta_3) &&
                        (spu_extract(v00_v, 0) < tc25) && (spu_extract(v00_v, 3) < tc25);

  const vec_short8 v_zero = spu_splats((int16_t)0);
  const vec_short8 v_max  = spu_splats((int16_t)max_pix);
  const vec_short8 vtc    = spu_splats((int16_t)tc);
  const vec_short8 vntc   = spu_sub(v_zero, vtc);
  vec_short8 out_pq2 = vpq2, out_pq1 = vpq1, out_pq0 = vpq0;

  if (is_strong) {
    const vec_short8 vtc2  = spu_sl(vtc, 1);
    const vec_short8 vntc2 = spu_sub(v_zero, vtc2);
    const vec_short8 v2    = spu_splats((int16_t)2);
    const vec_short8 v4    = spu_splats((int16_t)4);

    vec_short8 s0sum = spu_add(spu_add(vpq2, spu_sl(spu_add(spu_add(vpq1, vpq0), vopp0), 1)),
                               spu_add(vopp1, v4));
    out_pq0 = spu_add(vpq0, db_clip_s16(spu_sub((vec_short8)spu_rlmask((vec_ushort8)s0sum, -3), vpq0), vntc2, vtc2));

    vec_short8 s1sum = spu_add(spu_add(spu_add(vpq2, vpq1), spu_add(vpq0, vopp0)), v2);
    out_pq1 = spu_add(vpq1, db_clip_s16(spu_sub((vec_short8)spu_rlmask((vec_ushort8)s1sum, -2), vpq1), vntc2, vtc2));

    vec_short8 s2sum = spu_add(spu_add(spu_sl(vpq3, 1), spu_add(spu_sl(vpq2, 1), vpq2)),
                               spu_add(spu_add(vpq1, vpq0), spu_add(vopp0, v4)));
    out_pq2 = spu_add(vpq2, db_clip_s16(spu_sub((vec_short8)spu_rlmask((vec_ushort8)s2sum, -3), vpq2), vntc, vtc));
  } else {
    const vec_short8 v1     = spu_splats((int16_t)1);
    const vec_short8 v8     = spu_splats((int16_t)8);
    const vec_short8 v_b16  = spu_splats((int16_t)16384);
    const vec_short8 v_b4   = spu_splats((int16_t)1024);
    const vec_short8 v_b1   = spu_splats((int16_t)8192);
    const vec_short8 v_dq0  = spu_sub(vopp0, vpq0);
    const vec_short8 v_dq1  = spu_sub(vopp1, vpq1);
    const vec_short8 v_num  = spu_add(spu_sub(spu_add(spu_sl(v_dq0, 3), v_dq0),
                                              spu_add(spu_sl(v_dq1, 1), v_dq1)), v8);
    const vec_short8 v_d0   = spu_sub((vec_short8)spu_rlmask((vec_ushort8)spu_add(v_num, v_b16), -4), v_b4);
    const vec_short8 v_10tc = spu_splats((int16_t)(10 * tc));
    const vec_ushort8 v_act_p = spu_cmpgt(v_10tc, db_abs_s16(v_d0));
    const vec_ushort8 v_act   = spu_shuffle(v_act_p, v_act_p, pat_ll);
    const vec_short8 v_dp     = spu_and(db_clip_s16(v_d0, vntc, vtc), (vec_short8)v_act_p);
    static const vec_ushort8 hi_mask = { 0, 0, 0, 0, 0xFFFFu, 0xFFFFu, 0xFFFFu, 0xFFFFu };
    const vec_short8 v_delta  = spu_sel(v_dp, spu_sub(v_zero, spu_shuffle(v_dp, v_dp, pat_sw)), hi_mask);

    const vec_short8 wpq0 = db_clip_s16(spu_add(vpq0, v_delta), v_zero, v_max);
    out_pq0 = spu_sel(vpq0, wpq0, v_act);

    const vec_short8 v_tc2  = spu_splats((int16_t)(tc >> 1));
    const vec_short8 v_ntc2 = spu_sub(v_zero, v_tc2);
    const vec_ushort8 v_mpq = db_lr_mask[(dp0 + dp3 < b_weak) | ((dq0 + dq3 < b_weak) << 1)];
    const vec_ushort8 v_w1  = spu_and(v_act, v_mpq);
    vec_short8 v_t  = spu_add(spu_sub((vec_short8)spu_rlmask((vec_ushort8)spu_add(spu_add(vpq2, wpq0), v1), -1),
                                      vpq1), v_delta);
    vec_short8 v_d1 = db_clip_s16(spu_sub((vec_short8)spu_rlmask((vec_ushort8)spu_add(v_t, v_b16), -1), v_b1),
                                  v_ntc2, v_tc2);
    out_pq1 = spu_sel(vpq1, db_clip_s16(spu_add(vpq1, v_d1), v_zero, v_max), v_w1);
  }

  vec_short8 ob0 = spu_shuffle(vpq3,    out_pq2, pat_ll); /* [p3, p2] */
  vec_short8 ob1 = spu_shuffle(out_pq1, out_pq0, pat_ll); /* [p1, p0] */
  vec_short8 ob2 = spu_shuffle(out_pq0, out_pq1, pat_hh); /* [q0, q1] */
  vec_short8 ob3 = spu_shuffle(out_pq2, vpq3,    pat_hh); /* [q2, q3] */
  vec_short8 e01 = spu_shuffle(ob0, ob1, t4a), e23 = spu_shuffle(ob0, ob1, t4b);
  vec_short8 f01 = spu_shuffle(ob2, ob3, t4a), f23 = spu_shuffle(ob2, ob3, t4b);
  vec_short8 out0 = spu_shuffle(e01, f01, pat_ll);
  vec_short8 out1 = spu_shuffle(e01, f01, pat_hh);
  vec_short8 out2 = spu_shuffle(e23, f23, pat_ll);
  vec_short8 out3 = spu_shuffle(e23, f23, pat_hh);
  if (__builtin_expect(fast_al16, 1)) {
    if (!no_p) {
      *(vec_short8 *)(void *)(pix - 16)                 = spu_shuffle(q00, out0, rmw_lo);
      *(vec_short8 *)(void *)(pix - 16 + ystride_b)     = spu_shuffle(q01, out1, rmw_lo);
      *(vec_short8 *)(void *)(pix - 16 + 2 * ystride_b) = spu_shuffle(q02, out2, rmw_lo);
      *(vec_short8 *)(void *)(pix - 16 + 3 * ystride_b) = spu_shuffle(q03, out3, rmw_lo);
    }
    if (!no_q) {
      *(vec_short8 *)(void *)(pix)                 = spu_shuffle(out0, q10, rmw_hi);
      *(vec_short8 *)(void *)(pix + ystride_b)     = spu_shuffle(out1, q11, rmw_hi);
      *(vec_short8 *)(void *)(pix + 2 * ystride_b) = spu_shuffle(out2, q12, rmw_hi);
      *(vec_short8 *)(void *)(pix + 3 * ystride_b) = spu_shuffle(out3, q13, rmw_hi);
    }
  } else {
    db_store_row6_u16(pm4,            out0, !no_p, !no_q);
    db_store_row6_u16(pm4 + ys16,     out1, !no_p, !no_q);
    db_store_row6_u16(pm4 + 2 * ys16, out2, !no_p, !no_q);
    db_store_row6_u16(pm4 + 3 * ys16, out3, !no_p, !no_q);
  }
}

/* ---------- 8-bit vec_short8 SIMD luma deblock (bit-exact with filter_luma_edge_4, bd_shift==0) ---------- */

static inline vec_short8 db_load_row8_u8(const uint8_t *p)
{
  const uintptr_t a  = (uintptr_t)p;
  const uintptr_t al = a & ~15u;
  const unsigned off = (unsigned)(a & 15u);
  const vec_uchar16 q0 = *(const vec_uchar16 *)(const void *)al;
  const vec_uchar16 q1 = (off > 8u) ? *(const vec_uchar16 *)(const void *)(al + 16u) : q0;
  const vec_uchar16 b8 = spu_or(spu_slqwbyte(q0, off),
                                spu_rlmaskqwbyte(q1, (int)off - 16));
  const vec_uchar16 z  = spu_splats((uint8_t)0);
  static const vec_uchar16 u8_to_s16 = { 16,0, 16,1, 16,2, 16,3, 16,4, 16,5, 16,6, 16,7 };
  return (vec_short8)spu_shuffle(b8, z, u8_to_s16);
}

/* Store 8 bytes of row to an 8-byte aligned pointer p (single 16-byte quadword, off is 0 or 8) */
static inline void db_store_row8_u8_al8(uint8_t *p, vec_short8 row, int write_l, int write_r)
{
  const uintptr_t a   = (uintptr_t)p;
  const unsigned off  = (unsigned)(a & 8u);
  vec_uchar16 *qp     = (vec_uchar16 *)(void *)(a & ~15u);
  static const vec_uchar16 s16_to_u8 = { 1,3,5,7, 9,11,13,15, 1,3,5,7, 9,11,13,15 };
  const vec_uchar16 packed = spu_shuffle((vec_uchar16)row, (vec_uchar16)row, s16_to_u8);
  const vec_uchar16 orig   = *qp;
  const uint8_t mL = write_l ? 0xFFu : 0u;
  const uint8_t mR = write_r ? 0xFFu : 0u;
  const vec_uchar16 mask = off
    ? (vec_uchar16){ 0,0,0,0, 0,0,0,0, mL,mL,mL,mL, mR,mR,mR,mR }
    : (vec_uchar16){ mL,mL,mL,mL, mR,mR,mR,mR, 0,0,0,0, 0,0,0,0 };
  *qp = spu_sel(orig, packed, mask);
}

/* Store inner 6 bytes (lanes 1..3 = p2..p0, lanes 4..6 = q0..q2) of row at arbitrary byte ptr pm4 */
static inline void db_store_row6_u8(uint8_t *pm4, vec_short8 row, int write_p, int write_q)
{
  if (!write_p && !write_q)
    return;
  static const vec_uchar16 s16_to_u8 = { 1,3,5,7, 9,11,13,15, 16,16,16,16, 16,16,16,16 };
  const vec_uchar16 packed = spu_shuffle((vec_uchar16)row, (vec_uchar16)row, s16_to_u8);
  const uint8_t mp = write_p ? 0xFFu : 0u;
  const uint8_t mq = write_q ? 0xFFu : 0u;
  const uintptr_t a   = (uintptr_t)pm4;
  const uintptr_t al  = a & ~15u;
  const unsigned off  = (unsigned)(a & 15u);
  vec_uchar16 *qp0 = (vec_uchar16 *)(void *)al;
  const vec_uchar16 m_src = { 0, mp,mp,mp, mq,mq,mq, 0, 0,0,0,0, 0,0,0,0 };
  const vec_uchar16 b_ins0 = spu_rlmaskqwbyte(packed, -(int)off);
  const vec_uchar16 m_ins0 = spu_rlmaskqwbyte(m_src,  -(int)off);
  *qp0 = spu_sel(*qp0, b_ins0, m_ins0);
  if (off > 9u) {
    vec_uchar16 *qp1 = qp0 + 1;
    const unsigned shl = 16u - off;
    const vec_uchar16 b_ins1 = spu_slqwbyte(packed, shl);
    const vec_uchar16 m_ins1 = spu_slqwbyte(m_src,  shl);
    *qp1 = spu_sel(*qp1, b_ins1, m_ins1);
  }
}

static void __attribute__((noinline, optimize("O2"))) filter_luma_h8_u8(uint8_t *pix, int ystride_b,
                                                      int beta_8, const int tc_8[2],
                                                      const uint8_t no_p[2], const uint8_t no_q[2])
{
  const int tc0 = tc_8[0];
  const int tc1 = tc_8[1];
  if (tc0 <= 0 && tc1 <= 0)
    return;

  const int beta   = beta_8;
  const int beta_3 = beta >> 3;
  const int beta_2 = beta >> 2;
  const int b_weak = (beta + (beta >> 1)) >> 3;

  const unsigned off8 = (unsigned)((uintptr_t)pix & 8u);
  const int al_fast   = ((((uintptr_t)pix | (uint32_t)ystride_b) & 7u) == 0u) && ((ystride_b & 15) == 0);
  const vec_uchar16 z8 = spu_splats((uint8_t)0);
  static const vec_uchar16 u8_s16_lo = { 16,0, 16,1, 16,2, 16,3, 16,4, 16,5, 16,6, 16,7 };
  static const vec_uchar16 u8_s16_hi = { 16,8, 16,9, 16,10, 16,11, 16,12, 16,13, 16,14, 16,15 };
  const vec_uchar16 sh_u8 = off8 ? u8_s16_hi : u8_s16_lo;
  const vec_uchar16 *qb = (const vec_uchar16 *)((uintptr_t)pix & ~(uintptr_t)15u);
  const int qstr = ystride_b >> 4;
#define DB_LD_H8(ROW) (__builtin_expect(al_fast, 1) \
    ? (vec_short8)spu_shuffle(qb[(ROW) * qstr], z8, sh_u8) \
    : db_load_row8_u8(pix + (ROW) * ystride_b))

  const vec_short8 vp2 = DB_LD_H8(-3);
  const vec_short8 vp1 = DB_LD_H8(-2);
  const vec_short8 vp0 = DB_LD_H8(-1);
  const vec_short8 vq0 = DB_LD_H8(0);
  const vec_short8 vq1 = DB_LD_H8(1);
  const vec_short8 vq2 = DB_LD_H8(2);

  const vec_short8 vdp = db_abs_s16(spu_sub(spu_add(vp2, vp0), spu_sl(vp1, 1)));
  const vec_short8 vdq = db_abs_s16(spu_sub(spu_add(vq2, vq0), spu_sl(vq1, 1)));

  const int dp0 = spu_extract(vdp, 0), dp3 = spu_extract(vdp, 3);
  const int dq0 = spu_extract(vdq, 0), dq3 = spu_extract(vdq, 3);
  const int dp4 = spu_extract(vdp, 4), dp7 = spu_extract(vdp, 7);
  const int dq4 = spu_extract(vdq, 4), dq7 = spu_extract(vdq, 7);
  const int d0_L = dp0 + dq0, d3_L = dp3 + dq3;
  const int d0_R = dp4 + dq4, d3_R = dp7 + dq7;
  const int act_L = (tc0 > 0) && (d0_L + d3_L < beta);
  const int act_R = (tc1 > 0) && (d0_R + d3_R < beta);
  if (!act_L && !act_R)
    return;

  const vec_short8 vp3 = DB_LD_H8(-4);
  const vec_short8 vq3 = DB_LD_H8(3);
#undef DB_LD_H8
  const vec_short8 v30 = spu_add(db_abs_s16(spu_sub(vp3, vp0)), db_abs_s16(spu_sub(vq3, vq0)));
  const vec_short8 v00 = db_abs_s16(spu_sub(vp0, vq0));

  const int tc25_L = (tc0 * 5 + 1) >> 1;
  const int tc25_R = (tc1 * 5 + 1) >> 1;
  const int str_L = act_L && (d0_L << 1) < beta_2 && (d3_L << 1) < beta_2 &&
                    spu_extract(v30, 0) < beta_3 && spu_extract(v30, 3) < beta_3 &&
                    spu_extract(v00, 0) < tc25_L && spu_extract(v00, 3) < tc25_L;
  const int str_R = act_R && (d0_R << 1) < beta_2 && (d3_R << 1) < beta_2 &&
                    spu_extract(v30, 4) < beta_3 && spu_extract(v30, 7) < beta_3 &&
                    spu_extract(v00, 4) < tc25_R && spu_extract(v00, 7) < tc25_R;

  const vec_short8 v_zero = spu_splats((int16_t)0);
  const vec_short8 v_max  = spu_splats((int16_t)255);
  const vec_short8 v1     = spu_splats((int16_t)1);
  const vec_short8 v2     = spu_splats((int16_t)2);
  const vec_short8 v4     = spu_splats((int16_t)4);
  const vec_short8 v8     = spu_splats((int16_t)8);
  const vec_short8 vtc    = (vec_short8){ (int16_t)tc0, (int16_t)tc0, (int16_t)tc0, (int16_t)tc0,
                                          (int16_t)tc1, (int16_t)tc1, (int16_t)tc1, (int16_t)tc1 };
  const vec_short8 vntc   = spu_sub(v_zero, vtc);
  const vec_ushort8 v_act = db_lr_mask[act_L | (act_R << 1)];
  const vec_ushort8 v_str = db_lr_mask[str_L | (str_R << 1)];

  vec_short8 out_p2 = vp2, out_p1 = vp1, out_p0 = vp0;
  vec_short8 out_q0 = vq0, out_q1 = vq1, out_q2 = vq2;

  if (str_L || str_R) {
    const vec_short8 vtc2  = spu_sl(vtc, 1);
    const vec_short8 vntc2 = spu_sub(v_zero, vtc2);

    vec_short8 t0p = spu_add(spu_add(vp2, spu_sl(spu_add(spu_add(vp1, vp0), vq0), 1)), spu_add(vq1, v4));
    vec_short8 sp0 = spu_add(vp0, db_clip_s16(spu_sub((vec_short8)spu_rlmask((vec_ushort8)t0p, -3), vp0), vntc2, vtc2));
    vec_short8 t1p = spu_add(spu_add(spu_add(vp2, vp1), spu_add(vp0, vq0)), v2);
    vec_short8 sp1 = spu_add(vp1, db_clip_s16(spu_sub((vec_short8)spu_rlmask((vec_ushort8)t1p, -2), vp1), vntc2, vtc2));
    vec_short8 t2p = spu_add(spu_add(spu_sl(vp3, 1), spu_add(spu_sl(vp2, 1), vp2)),
                             spu_add(spu_add(vp1, vp0), spu_add(vq0, v4)));
    vec_short8 sp2 = spu_add(vp2, db_clip_s16(spu_sub((vec_short8)spu_rlmask((vec_ushort8)t2p, -3), vp2), vntc, vtc));

    vec_short8 t0q = spu_add(spu_add(vq2, spu_sl(spu_add(spu_add(vq1, vq0), vp0), 1)), spu_add(vp1, v4));
    vec_short8 sq0 = spu_add(vq0, db_clip_s16(spu_sub((vec_short8)spu_rlmask((vec_ushort8)t0q, -3), vq0), vntc2, vtc2));
    vec_short8 t1q = spu_add(spu_add(spu_add(vp0, vq0), spu_add(vq1, vq2)), v2);
    vec_short8 sq1 = spu_add(vq1, db_clip_s16(spu_sub((vec_short8)spu_rlmask((vec_ushort8)t1q, -2), vq1), vntc2, vtc2));
    vec_short8 t2q = spu_add(spu_add(spu_sl(vq3, 1), spu_add(spu_sl(vq2, 1), vq2)),
                             spu_add(spu_add(vq1, vq0), spu_add(vp0, v4)));
    vec_short8 sq2 = spu_add(vq2, db_clip_s16(spu_sub((vec_short8)spu_rlmask((vec_ushort8)t2q, -3), vq2), vntc, vtc));

    out_p2 = spu_sel(out_p2, sp2, v_str);
    out_p1 = spu_sel(out_p1, sp1, v_str);
    out_p0 = spu_sel(out_p0, sp0, v_str);
    out_q0 = spu_sel(out_q0, sq0, v_str);
    out_q1 = spu_sel(out_q1, sq1, v_str);
    out_q2 = spu_sel(out_q2, sq2, v_str);
  }

  if ((act_L && !str_L) || (act_R && !str_R)) {
    const vec_short8 v_b16  = spu_splats((int16_t)16384);
    const vec_short8 v_b4   = spu_splats((int16_t)1024);
    const vec_short8 v_b1   = spu_splats((int16_t)8192);
    const vec_short8 v_dq0  = spu_sub(vq0, vp0);
    const vec_short8 v_dq1  = spu_sub(vq1, vp1);
    const vec_short8 v_num  = spu_add(spu_sub(spu_add(spu_sl(v_dq0, 3), v_dq0),
                                              spu_add(spu_sl(v_dq1, 1), v_dq1)), v8);
    const vec_short8 v_d0   = spu_sub((vec_short8)spu_rlmask((vec_ushort8)spu_add(v_num, v_b16), -4), v_b4);
    const vec_short8 v_10tc = (vec_short8){ (int16_t)(10 * tc0), (int16_t)(10 * tc0), (int16_t)(10 * tc0), (int16_t)(10 * tc0),
                                            (int16_t)(10 * tc1), (int16_t)(10 * tc1), (int16_t)(10 * tc1), (int16_t)(10 * tc1) };
    const vec_ushort8 v_wact = spu_andc(spu_and(spu_cmpgt(v_10tc, db_abs_s16(v_d0)), v_act), v_str);
    const vec_short8 v_delta = spu_and(db_clip_s16(v_d0, vntc, vtc), (vec_short8)v_wact);

    const vec_short8 wp0 = db_clip_s16(spu_add(vp0, v_delta), v_zero, v_max);
    const vec_short8 wq0 = db_clip_s16(spu_sub(vq0, v_delta), v_zero, v_max);
    out_p0 = spu_sel(out_p0, wp0, v_wact);
    out_q0 = spu_sel(out_q0, wq0, v_wact);

    const vec_short8 v_tc2  = (vec_short8)spu_rlmask((vec_ushort8)vtc, -1);
    const vec_short8 v_ntc2 = spu_sub(v_zero, v_tc2);
    const vec_ushort8 v_mp  = db_lr_mask[(dp0 + dp3 < b_weak) | ((dp4 + dp7 < b_weak) << 1)];
    const vec_ushort8 v_mq  = db_lr_mask[(dq0 + dq3 < b_weak) | ((dq4 + dq7 < b_weak) << 1)];
    const vec_ushort8 v_wp1 = spu_and(v_wact, v_mp);
    const vec_ushort8 v_wq1 = spu_and(v_wact, v_mq);

    vec_short8 v_tp  = spu_add(spu_sub((vec_short8)spu_rlmask((vec_ushort8)spu_add(spu_add(vp2, wp0), v1), -1), vp1), v_delta);
    vec_short8 v_dp1 = db_clip_s16(spu_sub((vec_short8)spu_rlmask((vec_ushort8)spu_add(v_tp, v_b16), -1), v_b1), v_ntc2, v_tc2);
    out_p1 = spu_sel(out_p1, db_clip_s16(spu_add(vp1, v_dp1), v_zero, v_max), v_wp1);

    vec_short8 v_tq  = spu_sub(spu_sub((vec_short8)spu_rlmask((vec_ushort8)spu_add(spu_add(vq2, wq0), v1), -1), vq1), v_delta);
    vec_short8 v_dq  = db_clip_s16(spu_sub((vec_short8)spu_rlmask((vec_ushort8)spu_add(v_tq, v_b16), -1), v_b1), v_ntc2, v_tc2);
    out_q1 = spu_sel(out_q1, db_clip_s16(spu_add(vq1, v_dq), v_zero, v_max), v_wq1);
  }

  if (__builtin_expect(al_fast, 1)) {
    static const vec_uchar16 s16_to_u8 = { 1,3,5,7, 9,11,13,15, 1,3,5,7, 9,11,13,15 };
    vec_uchar16 *qw = (vec_uchar16 *)(void *)((uintptr_t)pix & ~(uintptr_t)15u);
    if (!no_p[0] || !no_p[1]) {
      const uint8_t mL = no_p[0] ? 0u : 0xFFu;
      const uint8_t mR = no_p[1] ? 0u : 0xFFu;
      const vec_uchar16 mk = off8
        ? (vec_uchar16){ 0,0,0,0, 0,0,0,0, mL,mL,mL,mL, mR,mR,mR,mR }
        : (vec_uchar16){ mL,mL,mL,mL, mR,mR,mR,mR, 0,0,0,0, 0,0,0,0 };
      qw[-3 * qstr] = spu_sel(qw[-3 * qstr], spu_shuffle((vec_uchar16)out_p2, (vec_uchar16)out_p2, s16_to_u8), mk);
      qw[-2 * qstr] = spu_sel(qw[-2 * qstr], spu_shuffle((vec_uchar16)out_p1, (vec_uchar16)out_p1, s16_to_u8), mk);
      qw[-1 * qstr] = spu_sel(qw[-1 * qstr], spu_shuffle((vec_uchar16)out_p0, (vec_uchar16)out_p0, s16_to_u8), mk);
    }
    if (!no_q[0] || !no_q[1]) {
      const uint8_t mL = no_q[0] ? 0u : 0xFFu;
      const uint8_t mR = no_q[1] ? 0u : 0xFFu;
      const vec_uchar16 mk = off8
        ? (vec_uchar16){ 0,0,0,0, 0,0,0,0, mL,mL,mL,mL, mR,mR,mR,mR }
        : (vec_uchar16){ mL,mL,mL,mL, mR,mR,mR,mR, 0,0,0,0, 0,0,0,0 };
      qw[0]        = spu_sel(qw[0],        spu_shuffle((vec_uchar16)out_q0, (vec_uchar16)out_q0, s16_to_u8), mk);
      qw[1 * qstr] = spu_sel(qw[1 * qstr], spu_shuffle((vec_uchar16)out_q1, (vec_uchar16)out_q1, s16_to_u8), mk);
      qw[2 * qstr] = spu_sel(qw[2 * qstr], spu_shuffle((vec_uchar16)out_q2, (vec_uchar16)out_q2, s16_to_u8), mk);
    }
  } else {
    if (!no_p[0] || !no_p[1]) {
      db_store_row8_u8_al8(pix - 3 * ystride_b, out_p2, !no_p[0], !no_p[1]);
      db_store_row8_u8_al8(pix - 2 * ystride_b, out_p1, !no_p[0], !no_p[1]);
      db_store_row8_u8_al8(pix -     ystride_b, out_p0, !no_p[0], !no_p[1]);
    }
    if (!no_q[0] || !no_q[1]) {
      db_store_row8_u8_al8(pix,                 out_q0, !no_q[0], !no_q[1]);
      db_store_row8_u8_al8(pix +     ystride_b, out_q1, !no_q[0], !no_q[1]);
      db_store_row8_u8_al8(pix + 2 * ystride_b, out_q2, !no_q[0], !no_q[1]);
    }
  }
}

static void __attribute__((noinline, optimize("O2"))) filter_luma_v4_u8(uint8_t *pix, int ystride_b,
                                                      int beta_8, int tc_8,
                                                      uint8_t no_p, uint8_t no_q)
{
  const int tc = tc_8;
  if (tc <= 0 || (no_p && no_q))
    return;

  const int beta   = beta_8;
  const int beta_3 = beta >> 3;
  const int beta_2 = beta >> 2;
  const int b_weak = (beta + (beta >> 1)) >> 3;
  uint8_t *pm4     = pix - 4;

  static const vec_uchar16 p16l   = {  0, 1, 16,17,  2, 3, 18,19,  4, 5, 20,21,  6, 7, 22,23 };
  static const vec_uchar16 p16h   = {  8, 9, 24,25, 10,11, 26,27, 12,13, 28,29, 14,15, 30,31 };
  static const vec_uchar16 p32l   = {  0, 1,  2, 3, 16,17, 18,19,  4, 5,  6, 7, 20,21, 22,23 };
  static const vec_uchar16 p32h   = {  8, 9, 10,11, 24,25, 26,27, 12,13, 14,15, 28,29, 30,31 };
  static const vec_uchar16 pat_lh = {  8, 9, 10,11, 12,13, 14,15, 16,17, 18,19, 20,21, 22,23 };
  static const vec_uchar16 pat_hl = {  0, 1,  2, 3,  4, 5,  6, 7, 24,25, 26,27, 28,29, 30,31 };
  static const vec_uchar16 pat_sw = {  8, 9, 10,11, 12,13, 14,15,  0, 1,  2, 3,  4, 5,  6, 7 };
  static const vec_uchar16 pat_ll = {  0, 1,  2, 3,  4, 5,  6, 7, 16,17, 18,19, 20,21, 22,23 };
  static const vec_uchar16 pat_hh = {  8, 9, 10,11, 12,13, 14,15, 24,25, 26,27, 28,29, 30,31 };
  static const vec_uchar16 t4a    = {  0, 1,  8, 9, 16,17, 24,25,  2, 3, 10,11, 18,19, 26,27 };
  static const vec_uchar16 t4b    = {  4, 5, 12,13, 20,21, 28,29,  6, 7, 14,15, 22,23, 30,31 };

  const int al_v8 = ((((uintptr_t)pix | (uint32_t)ystride_b) & 7u) == 0u) && ((ystride_b & 15) == 0);
  const unsigned off_v8 = (unsigned)((uintptr_t)pix & 8u);
  const vec_uchar16 z8_v = spu_splats((uint8_t)0);
  vec_uchar16 va0, va1, va2, va3, vb0, vb1, vb2, vb3;
  vec_short8 r0, r1, r2, r3;
  if (__builtin_expect(al_v8, 1)) {
    if (off_v8) {
      static const vec_uchar16 sh_mid8 = { 16,4, 16,5, 16,6, 16,7, 16,8, 16,9, 16,10, 16,11 };
      va0 = *(const vec_uchar16 *)(const void *)(pix - 8);
      va1 = *(const vec_uchar16 *)(const void *)(pix - 8 + ystride_b);
      va2 = *(const vec_uchar16 *)(const void *)(pix - 8 + 2 * ystride_b);
      va3 = *(const vec_uchar16 *)(const void *)(pix - 8 + 3 * ystride_b);
      vb0 = vb1 = vb2 = vb3 = va0;
      r0 = (vec_short8)spu_shuffle(va0, z8_v, sh_mid8);
      r1 = (vec_short8)spu_shuffle(va1, z8_v, sh_mid8);
      r2 = (vec_short8)spu_shuffle(va2, z8_v, sh_mid8);
      r3 = (vec_short8)spu_shuffle(va3, z8_v, sh_mid8);
    } else {
      static const vec_uchar16 sh_join = { 12,13,14,15, 16,17,18,19, 0,0,0,0, 0,0,0,0 };
      static const vec_uchar16 sh_exp  = { 16,0, 16,1, 16,2, 16,3, 16,4, 16,5, 16,6, 16,7 };
      va0 = *(const vec_uchar16 *)(const void *)(pix - 16);
      vb0 = *(const vec_uchar16 *)(const void *)(pix);
      va1 = *(const vec_uchar16 *)(const void *)(pix - 16 + ystride_b);
      vb1 = *(const vec_uchar16 *)(const void *)(pix + ystride_b);
      va2 = *(const vec_uchar16 *)(const void *)(pix - 16 + 2 * ystride_b);
      vb2 = *(const vec_uchar16 *)(const void *)(pix + 2 * ystride_b);
      va3 = *(const vec_uchar16 *)(const void *)(pix - 16 + 3 * ystride_b);
      vb3 = *(const vec_uchar16 *)(const void *)(pix + 3 * ystride_b);
      r0 = (vec_short8)spu_shuffle(spu_shuffle(va0, vb0, sh_join), z8_v, sh_exp);
      r1 = (vec_short8)spu_shuffle(spu_shuffle(va1, vb1, sh_join), z8_v, sh_exp);
      r2 = (vec_short8)spu_shuffle(spu_shuffle(va2, vb2, sh_join), z8_v, sh_exp);
      r3 = (vec_short8)spu_shuffle(spu_shuffle(va3, vb3, sh_join), z8_v, sh_exp);
    }
  } else {
    va0 = va1 = va2 = va3 = vb0 = vb1 = vb2 = vb3 = z8_v;
    r0 = db_load_row8_u8(pm4);
    r1 = db_load_row8_u8(pm4 + ystride_b);
    r2 = db_load_row8_u8(pm4 + 2 * ystride_b);
    r3 = db_load_row8_u8(pm4 + 3 * ystride_b);
  }
  vec_short8 a0 = spu_shuffle(r0, r1, p16l), a1 = spu_shuffle(r0, r1, p16h);
  vec_short8 a2 = spu_shuffle(r2, r3, p16l), a3 = spu_shuffle(r2, r3, p16h);
  vec_short8 tb0 = spu_shuffle(a0, a2, p32l);
  vec_short8 tb1 = spu_shuffle(a0, a2, p32h);
  vec_short8 tb2 = spu_shuffle(a1, a3, p32l);
  vec_short8 tb3 = spu_shuffle(a1, a3, p32h);

  const vec_short8 vpq3 = spu_shuffle(tb0, tb3, pat_hl);
  const vec_short8 vpq2 = spu_shuffle(tb0, tb3, pat_lh);
  const vec_short8 vpq1 = spu_shuffle(tb1, tb2, pat_hl);
  const vec_short8 vpq0 = spu_shuffle(tb1, tb2, pat_lh);

  const vec_short8 vdpq = db_abs_s16(spu_add(spu_sub(vpq2, spu_sl(vpq1, 1)), vpq0));
  const int dp0 = spu_extract(vdpq, 0), dp3 = spu_extract(vdpq, 3);
  const int dq0 = spu_extract(vdpq, 4), dq3 = spu_extract(vdpq, 7);
  const int d0 = dp0 + dq0, d3 = dp3 + dq3;
  if (d0 + d3 >= beta)
    return;

  const vec_short8 v30_v = db_abs_s16(spu_sub(vpq3, vpq0));
  const vec_short8 vopp0 = spu_shuffle(vpq0, vpq0, pat_sw);
  const vec_short8 vopp1 = spu_shuffle(vpq1, vpq1, pat_sw);
  const vec_short8 v00_v = db_abs_s16(spu_sub(vpq0, vopp0));
  const int tc25 = (tc * 5 + 1) >> 1;
  const int is_strong = ((d0 << 1) < beta_2) && ((d3 << 1) < beta_2) &&
                        (spu_extract(v30_v, 0) + spu_extract(v30_v, 4) < beta_3) &&
                        (spu_extract(v30_v, 3) + spu_extract(v30_v, 7) < beta_3) &&
                        (spu_extract(v00_v, 0) < tc25) && (spu_extract(v00_v, 3) < tc25);

  const vec_short8 v_zero = spu_splats((int16_t)0);
  const vec_short8 v_max  = spu_splats((int16_t)255);
  const vec_short8 vtc    = spu_splats((int16_t)tc);
  const vec_short8 vntc   = spu_sub(v_zero, vtc);
  vec_short8 out_pq2 = vpq2, out_pq1 = vpq1, out_pq0 = vpq0;

  if (is_strong) {
    const vec_short8 vtc2  = spu_sl(vtc, 1);
    const vec_short8 vntc2 = spu_sub(v_zero, vtc2);
    const vec_short8 v2    = spu_splats((int16_t)2);
    const vec_short8 v4    = spu_splats((int16_t)4);

    vec_short8 s0sum = spu_add(spu_add(vpq2, spu_sl(spu_add(spu_add(vpq1, vpq0), vopp0), 1)),
                               spu_add(vopp1, v4));
    out_pq0 = spu_add(vpq0, db_clip_s16(spu_sub((vec_short8)spu_rlmask((vec_ushort8)s0sum, -3), vpq0), vntc2, vtc2));

    vec_short8 s1sum = spu_add(spu_add(spu_add(vpq2, vpq1), spu_add(vpq0, vopp0)), v2);
    out_pq1 = spu_add(vpq1, db_clip_s16(spu_sub((vec_short8)spu_rlmask((vec_ushort8)s1sum, -2), vpq1), vntc2, vtc2));

    vec_short8 s2sum = spu_add(spu_add(spu_sl(vpq3, 1), spu_add(spu_sl(vpq2, 1), vpq2)),
                               spu_add(spu_add(vpq1, vpq0), spu_add(vopp0, v4)));
    out_pq2 = spu_add(vpq2, db_clip_s16(spu_sub((vec_short8)spu_rlmask((vec_ushort8)s2sum, -3), vpq2), vntc, vtc));
  } else {
    const vec_short8 v1     = spu_splats((int16_t)1);
    const vec_short8 v8     = spu_splats((int16_t)8);
    const vec_short8 v_b16  = spu_splats((int16_t)16384);
    const vec_short8 v_b4   = spu_splats((int16_t)1024);
    const vec_short8 v_b1   = spu_splats((int16_t)8192);
    const vec_short8 v_dq0  = spu_sub(vopp0, vpq0);
    const vec_short8 v_dq1  = spu_sub(vopp1, vpq1);
    const vec_short8 v_num  = spu_add(spu_sub(spu_add(spu_sl(v_dq0, 3), v_dq0),
                                              spu_add(spu_sl(v_dq1, 1), v_dq1)), v8);
    const vec_short8 v_d0   = spu_sub((vec_short8)spu_rlmask((vec_ushort8)spu_add(v_num, v_b16), -4), v_b4);
    const vec_short8 v_10tc = spu_splats((int16_t)(10 * tc));
    const vec_ushort8 v_act_p = spu_cmpgt(v_10tc, db_abs_s16(v_d0));
    const vec_ushort8 v_act   = spu_shuffle(v_act_p, v_act_p, pat_ll);
    const vec_short8 v_dp     = spu_and(db_clip_s16(v_d0, vntc, vtc), (vec_short8)v_act_p);
    static const vec_ushort8 hi_mask = { 0, 0, 0, 0, 0xFFFFu, 0xFFFFu, 0xFFFFu, 0xFFFFu };
    const vec_short8 v_delta  = spu_sel(v_dp, spu_sub(v_zero, spu_shuffle(v_dp, v_dp, pat_sw)), hi_mask);

    const vec_short8 wpq0 = db_clip_s16(spu_add(vpq0, v_delta), v_zero, v_max);
    out_pq0 = spu_sel(vpq0, wpq0, v_act);

    const vec_short8 v_tc2  = spu_splats((int16_t)(tc >> 1));
    const vec_short8 v_ntc2 = spu_sub(v_zero, v_tc2);
    const vec_ushort8 v_mpq = db_lr_mask[(dp0 + dp3 < b_weak) | ((dq0 + dq3 < b_weak) << 1)];
    const vec_ushort8 v_w1  = spu_and(v_act, v_mpq);
    vec_short8 v_t  = spu_add(spu_sub((vec_short8)spu_rlmask((vec_ushort8)spu_add(spu_add(vpq2, wpq0), v1), -1),
                                      vpq1), v_delta);
    vec_short8 v_d1 = db_clip_s16(spu_sub((vec_short8)spu_rlmask((vec_ushort8)spu_add(v_t, v_b16), -1), v_b1),
                                  v_ntc2, v_tc2);
    out_pq1 = spu_sel(vpq1, db_clip_s16(spu_add(vpq1, v_d1), v_zero, v_max), v_w1);
  }

  vec_short8 ob0 = spu_shuffle(vpq3,    out_pq2, pat_ll);
  vec_short8 ob1 = spu_shuffle(out_pq1, out_pq0, pat_ll);
  vec_short8 ob2 = spu_shuffle(out_pq0, out_pq1, pat_hh);
  vec_short8 ob3 = spu_shuffle(out_pq2, vpq3,    pat_hh);
  vec_short8 e01 = spu_shuffle(ob0, ob1, t4a), e23 = spu_shuffle(ob0, ob1, t4b);
  vec_short8 f01 = spu_shuffle(ob2, ob3, t4a), f23 = spu_shuffle(ob2, ob3, t4b);
  vec_short8 out0 = spu_shuffle(e01, f01, pat_ll);
  vec_short8 out1 = spu_shuffle(e01, f01, pat_hh);
  vec_short8 out2 = spu_shuffle(e23, f23, pat_ll);
  vec_short8 out3 = spu_shuffle(e23, f23, pat_hh);
  if (__builtin_expect(al_v8, 1)) {
    const uint8_t mp = no_p ? 0u : 0xFFu;
    const uint8_t mq = no_q ? 0u : 0xFFu;
    if (off_v8) {
      static const vec_uchar16 pk_mid8 = { 0,0,0,0, 1,3,5,7, 9,11,13,15, 0,0,0,0 };
      const vec_uchar16 mk = { 0,0,0,0, 0,mp,mp,mp, mq,mq,mq,0, 0,0,0,0 };
      *(vec_uchar16 *)(void *)(pix - 8)                 = spu_sel(va0, spu_shuffle((vec_uchar16)out0, (vec_uchar16)out0, pk_mid8), mk);
      *(vec_uchar16 *)(void *)(pix - 8 + ystride_b)     = spu_sel(va1, spu_shuffle((vec_uchar16)out1, (vec_uchar16)out1, pk_mid8), mk);
      *(vec_uchar16 *)(void *)(pix - 8 + 2 * ystride_b) = spu_sel(va2, spu_shuffle((vec_uchar16)out2, (vec_uchar16)out2, pk_mid8), mk);
      *(vec_uchar16 *)(void *)(pix - 8 + 3 * ystride_b) = spu_sel(va3, spu_shuffle((vec_uchar16)out3, (vec_uchar16)out3, pk_mid8), mk);
    } else {
      if (!no_p) {
        static const vec_uchar16 pk_lo0 = { 0,0,0,0, 0,0,0,0, 0,0,0,0, 1,3,5,7 };
        static const vec_uchar16 mk_lo0 = { 0,0,0,0, 0,0,0,0, 0,0,0,0, 0,0xFFu,0xFFu,0xFFu };
        *(vec_uchar16 *)(void *)(pix - 16)                 = spu_sel(va0, spu_shuffle((vec_uchar16)out0, (vec_uchar16)out0, pk_lo0), mk_lo0);
        *(vec_uchar16 *)(void *)(pix - 16 + ystride_b)     = spu_sel(va1, spu_shuffle((vec_uchar16)out1, (vec_uchar16)out1, pk_lo0), mk_lo0);
        *(vec_uchar16 *)(void *)(pix - 16 + 2 * ystride_b) = spu_sel(va2, spu_shuffle((vec_uchar16)out2, (vec_uchar16)out2, pk_lo0), mk_lo0);
        *(vec_uchar16 *)(void *)(pix - 16 + 3 * ystride_b) = spu_sel(va3, spu_shuffle((vec_uchar16)out3, (vec_uchar16)out3, pk_lo0), mk_lo0);
      }
      if (!no_q) {
        static const vec_uchar16 pk_hi0 = { 9,11,13,15, 0,0,0,0, 0,0,0,0, 0,0,0,0 };
        static const vec_uchar16 mk_hi0 = { 0xFFu,0xFFu,0xFFu,0, 0,0,0,0, 0,0,0,0, 0,0,0,0 };
        *(vec_uchar16 *)(void *)(pix)                 = spu_sel(vb0, spu_shuffle((vec_uchar16)out0, (vec_uchar16)out0, pk_hi0), mk_hi0);
        *(vec_uchar16 *)(void *)(pix + ystride_b)     = spu_sel(vb1, spu_shuffle((vec_uchar16)out1, (vec_uchar16)out1, pk_hi0), mk_hi0);
        *(vec_uchar16 *)(void *)(pix + 2 * ystride_b) = spu_sel(vb2, spu_shuffle((vec_uchar16)out2, (vec_uchar16)out2, pk_hi0), mk_hi0);
        *(vec_uchar16 *)(void *)(pix + 3 * ystride_b) = spu_sel(vb3, spu_shuffle((vec_uchar16)out3, (vec_uchar16)out3, pk_hi0), mk_hi0);
      }
    }
  } else {
    db_store_row6_u8(pm4,                 out0, !no_p, !no_q);
    db_store_row6_u8(pm4 + ystride_b,     out1, !no_p, !no_q);
    db_store_row6_u8(pm4 + 2 * ystride_b, out2, !no_p, !no_q);
    db_store_row6_u8(pm4 + 3 * ystride_b, out3, !no_p, !no_q);
  }
}
#endif

static void __attribute__((noinline, optimize("Os"))) filter_chroma_edge_4_scalar(uint8_t *pix, int xstride, int ystride,
                                        int pshift, int bd_shift, int max_pix,
                                        const int tc_8[2],
                                        const uint8_t no_p[2], const uint8_t no_q[2])
{
  const vec_int4 v_zero = spu_splats((int32_t)0);
  const vec_int4 v_max  = spu_splats((int32_t)max_pix);
  const vec_int4 v4     = spu_splats((int32_t)4);

  for (int j = 0; j < 2; j++) {
    const int tc = tc_8[j] << bd_shift;
    if (tc <= 0)
      continue;
    const int np = no_p[j];
    const int nq = no_q[j];
    uint8_t *base = pix + j * 4 * ystride;
    vec_int4 vp1 = db_load4(base, pshift, xstride, ystride, -2);
    vec_int4 vp0 = db_load4(base, pshift, xstride, ystride, -1);
    vec_int4 vq0 = db_load4(base, pshift, xstride, ystride,  0);
    vec_int4 vq1 = db_load4(base, pshift, xstride, ystride,  1);
    vec_int4 v_num = spu_add(spu_add(spu_sl(spu_sub(vq0, vp0), 2), spu_sub(vp1, vq1)), v4);
    vec_int4 v_delta = spu_clip_s32(spu_rlmaska(v_num, -3),
                                    spu_splats((int32_t)-tc), spu_splats((int32_t)tc));
    if (!np)
      db_store4(base, pshift, xstride, ystride, -1, spu_clip_s32(spu_add(vp0, v_delta), v_zero, v_max));
    if (!nq)
      db_store4(base, pshift, xstride, ystride,  0, spu_clip_s32(spu_sub(vq0, v_delta), v_zero, v_max));
  }
}

static void __attribute__((noinline, noclone, optimize("O2"))) filter_chroma_edge_4(uint8_t *pix, int xstride, int ystride,
                                        int pshift, int bd_shift, int max_pix,
                                        const int tc_8[2],
                                        const uint8_t no_p[2], const uint8_t no_q[2])
{
#ifdef __SPU__
  const int tc0 = tc_8[0] << bd_shift;
  const int tc1 = tc_8[1] << bd_shift;
  if (tc0 <= 0 && tc1 <= 0)
    return;

  const vec_short8 v_z16   = spu_splats((int16_t)0);
  const vec_short8 v_max16 = spu_splats((int16_t)max_pix);
  const vec_short8 v4_16   = spu_splats((int16_t)4);
  const vec_short8 v_b16   = spu_splats((int16_t)16384);
  const vec_short8 v_b2k   = spu_splats((int16_t)2048);

  /* Fast SIMD horizontal chroma edge (8 pixels wide: j=0 in lanes 0..3, j=1 in lanes 4..7) */
  if (ystride == (1 << pshift)) {
    const int wp0 = (!no_p[0] && tc0 > 0);
    const int wp1 = (!no_p[1] && tc1 > 0);
    const int wq0 = (!no_q[0] && tc0 > 0);
    const int wq1 = (!no_q[1] && tc1 > 0);
    if (!wp0 && !wp1 && !wq0 && !wq1)
      return;
    const int a_ok = (pshift == 1) ? (((uintptr_t)pix & 15u) == 0u) : (((uintptr_t)pix & 7u) == 0u);
    if (a_ok) {
      vec_short8 vp1, vp0, vq0, vq1;
      if (pshift == 1) {
        vp1 = *(const vec_short8 *)(const void *)(pix - 2 * xstride);
        vp0 = *(const vec_short8 *)(const void *)(pix - xstride);
        vq0 = *(const vec_short8 *)(const void *)pix;
        vq1 = *(const vec_short8 *)(const void *)(pix + xstride);
      } else {
        vp1 = db_load_row8_u8(pix - 2 * xstride);
        vp0 = db_load_row8_u8(pix - xstride);
        vq0 = db_load_row8_u8(pix);
        vq1 = db_load_row8_u8(pix + xstride);
      }
      const vec_short8 vtc  = (vec_short8){ (int16_t)tc0, (int16_t)tc0, (int16_t)tc0, (int16_t)tc0,
                                            (int16_t)tc1, (int16_t)tc1, (int16_t)tc1, (int16_t)tc1 };
      const vec_short8 vntc = spu_sub(v_z16, vtc);
      const vec_short8 vnum = spu_add(spu_add(spu_sl(spu_sub(vq0, vp0), 2), spu_sub(vp1, vq1)), v4_16);
      const vec_short8 vraw = spu_sub((vec_short8)spu_rlmask((vec_ushort8)spu_add(vnum, v_b16), -3), v_b2k);
      const vec_short8 vd   = db_clip_s16(vraw, vntc, vtc);
      if (wp0 || wp1) {
        const vec_short8 op0 = db_clip_s16(spu_add(vp0, vd), v_z16, v_max16);
        if (pshift == 1) {
          const vec_ushort8 mk = db_lr_mask[wp0 | (wp1 << 1)];
          *(vec_short8 *)(void *)(pix - xstride) = spu_sel(vp0, op0, mk);
        } else {
          db_store_row8_u8_al8(pix - xstride, op0, wp0, wp1);
        }
      }
      if (wq0 || wq1) {
        const vec_short8 oq0 = db_clip_s16(spu_sub(vq0, vd), v_z16, v_max16);
        if (pshift == 1) {
          const vec_ushort8 mk = db_lr_mask[wq0 | (wq1 << 1)];
          *(vec_short8 *)(void *)pix = spu_sel(vq0, oq0, mk);
        } else {
          db_store_row8_u8_al8(pix, oq0, wq0, wq1);
        }
      }
      return;
    }
  }

  /* Fast SIMD vertical chroma edge (4 rows tall, 16-byte aligned 10-bit pix: j=0 only) */
  if (pshift == 1 && xstride == 2 && tc1 == 0 && (((uintptr_t)pix & 15u) == 0u)) {
    const int wp = !no_p[0];
    const int wq = !no_q[0];
    if (!wp && !wq)
      return;
    vec_short8 a0 = *(const vec_short8 *)(const void *)(pix - 16);
    vec_short8 b0 = *(const vec_short8 *)(const void *)(pix);
    vec_short8 a1 = *(const vec_short8 *)(const void *)(pix - 16 + ystride);
    vec_short8 b1 = *(const vec_short8 *)(const void *)(pix + ystride);
    vec_short8 a2 = *(const vec_short8 *)(const void *)(pix - 16 + 2 * ystride);
    vec_short8 b2 = *(const vec_short8 *)(const void *)(pix + 2 * ystride);
    vec_short8 a3 = *(const vec_short8 *)(const void *)(pix - 16 + 3 * ystride);
    vec_short8 b3 = *(const vec_short8 *)(const void *)(pix + 3 * ystride);
    static const vec_uchar16 sh_r01 = { 12,13, 14,15, 28,29, 30,31, 16,17, 18,19, 16,17, 18,19 };
    static const vec_uchar16 sh_p10 = {  0, 1,  4, 5, 16,17, 20,21,  2, 3,  6, 7, 18,19, 22,23 };
    static const vec_uchar16 sh_b01 = {  0, 1,  2, 3, 16,17, 18,19,  0, 1,  2, 3, 16,17, 18,19 };
    static const vec_uchar16 sh_dup_hi = { 8, 9, 10,11, 12,13, 14,15,  8, 9, 10,11, 12,13, 14,15 };
    vec_short8 pa01 = spu_shuffle(a0, a1, sh_r01);
    vec_short8 pa23 = spu_shuffle(a2, a3, sh_r01);
    vec_short8 qb01 = spu_shuffle(b0, b1, sh_b01);
    vec_short8 qb23 = spu_shuffle(b2, b3, sh_b01);
    vec_short8 p10  = spu_shuffle(pa01, pa23, sh_p10);
    vec_short8 q01  = spu_shuffle(qb01, qb23, sh_p10);
    vec_short8 vp1  = p10;
    vec_short8 vp0  = spu_shuffle(p10, p10, sh_dup_hi);
    vec_short8 vq0  = q01;
    vec_short8 vq1  = spu_shuffle(q01, q01, sh_dup_hi);
    const vec_short8 vtc  = spu_splats((int16_t)tc0);
    const vec_short8 vntc = spu_sub(v_z16, vtc);
    const vec_short8 vnum = spu_add(spu_add(spu_sl(spu_sub(vq0, vp0), 2), spu_sub(vp1, vq1)), v4_16);
    const vec_short8 vraw = spu_sub((vec_short8)spu_rlmask((vec_ushort8)spu_add(vnum, v_b16), -3), v_b2k);
    const vec_short8 vd   = db_clip_s16(vraw, vntc, vtc);
    if (wp) {
      const vec_short8 op0 = db_clip_s16(spu_add(vp0, vd), v_z16, v_max16);
      *(vec_short8 *)(void *)(pix - 16)               = spu_insert(spu_extract(op0, 0), a0, 7);
      *(vec_short8 *)(void *)(pix - 16 + ystride)     = spu_insert(spu_extract(op0, 1), a1, 7);
      *(vec_short8 *)(void *)(pix - 16 + 2 * ystride) = spu_insert(spu_extract(op0, 2), a2, 7);
      *(vec_short8 *)(void *)(pix - 16 + 3 * ystride) = spu_insert(spu_extract(op0, 3), a3, 7);
    }
    if (wq) {
      const vec_short8 oq0 = db_clip_s16(spu_sub(vq0, vd), v_z16, v_max16);
      *(vec_short8 *)(void *)(pix)               = spu_insert(spu_extract(oq0, 0), b0, 0);
      *(vec_short8 *)(void *)(pix + ystride)     = spu_insert(spu_extract(oq0, 1), b1, 0);
      *(vec_short8 *)(void *)(pix + 2 * ystride) = spu_insert(spu_extract(oq0, 2), b2, 0);
      *(vec_short8 *)(void *)(pix + 3 * ystride) = spu_insert(spu_extract(oq0, 3), b3, 0);
    }
    return;
  }
#endif
  filter_chroma_edge_4_scalar(pix, xstride, ystride, pshift, bd_shift, max_pix, tc_8, no_p, no_q);
}

/* Load a horizontal stripe of `rows` lines starting at (x_start, y_start) into ls_pix */
static void fetch_stripe(uint64_t plane_ea, int32_t linesize, int pshift,
                         int x_start, int y_start, int w_px, int rows,
                         int ls_x_off)
{
  const int ls_stride = LS_PITCH_PX << pshift;
  const uint32_t bytes = (uint32_t)(w_px << pshift);
  uint8_t *const dst_base = ls_pix + (ls_x_off << pshift);
  const int pipe_slots = 8; /* 8 * 576 = 4608 <= sizeof(ls_dma) */

  if (((plane_ea | (uint32_t)linesize | bytes | (uint32_t)(uintptr_t)dst_base | (uint32_t)(x_start << pshift)) & 15u) == 0u &&
      (ls_stride & 15) == 0) {
    for (int r = 0; r < rows; r++) {
      uint64_t ea = plane_ea + (int64_t)(y_start + r) * linesize + (x_start << pshift);
      spu_dma_get_async(dst_base + r * ls_stride, ea, bytes, 1u);
    }
    spu_dma_wait(1u);
    return;
  }

  uint8_t *ptrs[8];
  const int prefetch = rows < pipe_slots ? rows : pipe_slots;
  for (int r = 0; r < prefetch; r++) {
    uint64_t ea = plane_ea + (int64_t)(y_start + r) * linesize + (x_start << pshift);
    ptrs[r] = spu_dma_get_unaligned_async(ls_dma + (size_t)r * 576u, ea, bytes, (uint32_t)(1 + r));
  }
  for (int r = 0; r < rows; r++) {
    int slot = r & 7;
    spu_dma_wait((uint32_t)(1 + slot));
    memcpy(dst_base + r * ls_stride, ptrs[slot], bytes);
    int nxt = r + pipe_slots;
    if (nxt < rows) {
      uint64_t ea = plane_ea + (int64_t)(y_start + nxt) * linesize + (x_start << pshift);
      ptrs[slot] = spu_dma_get_unaligned_async(ls_dma + (size_t)slot * 576u, ea, bytes, (uint32_t)(1 + slot));
    }
  }
}

static void store_stripe(uint64_t plane_ea, int32_t linesize, int pshift,
                         int x_start, int y_start, int w_px, int rows,
                         int ls_x_off)
{
  const int ls_stride = LS_PITCH_PX << pshift;
  const uint32_t bytes = (uint32_t)(w_px << pshift);
  const uint8_t *const src_base = ls_pix + (ls_x_off << pshift);

  if (((plane_ea | (uint32_t)linesize | bytes | (uint32_t)(uintptr_t)src_base | (uint32_t)(x_start << pshift)) & 15u) == 0u &&
      (ls_stride & 15) == 0) {
    for (int r = 0; r < rows; r++) {
      uint64_t ea = plane_ea + (int64_t)(y_start + r) * linesize + (x_start << pshift);
      spu_dma_put_async(src_base + r * ls_stride, ea, bytes, 1u);
    }
    spu_dma_wait(1u);
    return;
  }

  for (int r = 0; r < rows; r++) {
    uint64_t ea = plane_ea + (int64_t)(y_start + r) * linesize + (x_start << pshift);
    spu_dma_put_unaligned(ls_dma, ea, src_base + r * ls_stride, bytes, SPU_DMA_TAG);
  }
}

#if 0
static void fetch_qp_row(const hevc_spu_job_t *j, int8_t *dst, int y_px)
{
  uint32_t y_cb = (uint32_t)(y_px >> j->log2_min_cb_size);
  uint64_t ea = j->qp_y_tab_ea + (uint64_t)y_cb * j->min_cb_width;
  uint8_t *p = spu_dma_get_unaligned(ls_dma, ea, j->min_cb_width, SPU_DMA_TAG);
  memcpy(dst, p, j->min_cb_width);
}

static void fetch_bs_row(uint64_t bs_ea, uint32_t bs_width, uint8_t *dst, int y_px)
{
  uint64_t ea = bs_ea + (uint64_t)(y_px >> 2) * bs_width;
  uint8_t *p = spu_dma_get_unaligned(ls_dma, ea, bs_width, SPU_DMA_TAG);
  memcpy(dst, p, bs_width);
}
#endif

static void fetch_pcm_row(const hevc_spu_job_t *j, uint8_t *dst, int y_px)
{
  if (!j->pcmf || y_px < 0) {
    memset(dst, 0, j->min_pu_width);
    return;
  }
  uint32_t y_pu = (uint32_t)(y_px >> j->log2_min_pu_size);
  if (y_pu >= j->min_pu_height) {
    memset(dst, 2, j->min_pu_width);
    return;
  }
  uint64_t ea = j->is_pcm_ea + (uint64_t)y_pu * j->min_pu_width;
  uint8_t *p = spu_dma_get_unaligned(ls_dma, ea, j->min_pu_width, SPU_DMA_TAG);
  memcpy(dst, p, j->min_pu_width);
}

static inline uint8_t pcm_at(const hevc_spu_job_t *j, const uint8_t *row, int x_px)
{
  if (!j->pcmf) return 0;
  if (x_px < 0) return 2;
  uint32_t x_pu = (uint32_t)(x_px >> j->log2_min_pu_size);
  if (x_pu >= j->min_pu_width) return 2;
  return row[x_pu];
}

#if 0
void __attribute__((optimize("O2"))) hevc_spu_deblock_v(const hevc_spu_job_t *j)
{
  const int pshift    = (int)j->pixel_shift;
  const int max_pix   = (1 << j->bit_depth) - 1;
  const int ctb_size  = 1 << j->log2_ctb_size;
  const int ctb_w     = (int)j->ctb_width;
  const int width     = (int)j->width;
  const int height    = (int)j->height;
  const int ls_stride = LS_PITCH_PX << pshift;
  const int px_sz     = 1 << pshift;
  const uint64_t ctr_ea = ((uint64_t)j->pad[3] << 32) | (uint64_t)j->pad[2];

  for (uint32_t y_ctb = ctr_ea ? spu_dma_fetch_add32(ctr_ea, 1u, ls_db_atomic) : j->ctb_y_start;
       ctr_ea ? (y_ctb < j->ctb_height) : (y_ctb < j->ctb_y_end);
       y_ctb = ctr_ea ? spu_dma_fetch_add32(ctr_ea, 1u, ls_db_atomic) : (y_ctb + 1u)) {
    const int y0 = (int)(y_ctb << j->log2_ctb_size);
    const int y_end = (y0 + ctb_size < height) ? (y0 + ctb_size) : height;
    const int row_h = y_end - y0;

    /* Fetch CTB deblock params for this row */
    uint32_t db_bytes = (uint32_t)ctb_w * sizeof(hevc_spu_deblock_ctb_t);
    uint8_t *db_raw = spu_dma_get_unaligned(ls_dma,
        j->deblock_ea + (uint64_t)y_ctb * db_bytes, db_bytes, SPU_DMA_TAG);
    memcpy(ls_db, db_raw, db_bytes);

    const int use_cache = db_cache_fits(j);
    const uint8_t *bs_rows[16];
    const int8_t  *qp_rows[16];
    if (use_cache)
      db_prefetch_row_meta(j, j->vertical_bs_ea, y0, y_end, 0, bs_rows, qp_rows);

    /* ---- Luma Vertical Edges ---- */
    int prev_valid = 0;
    for (int xb = 0; xb < width; xb += CHUNK_W) {
      const int cw = (xb + CHUNK_W <= width) ? CHUNK_W : (width - xb);
      const int ls_x0 = (xb == 0) ? 0 : 16;

      if (use_cache) {
        int any = 0;
        const int x_start_chk = (xb == 0) ? 8 : xb;
        const int x_stop_chk  = xb + cw;
        for (int y = y0; y < y_end && !any; y += 8) {
          const uint8_t *bs0_p = bs_rows[(y - y0) >> 2];
          const uint8_t *bs1_p = bs_rows[((y - y0) >> 2) + 1];
          for (int x = x_start_chk; x < x_stop_chk; x += 8) {
            if (bs0_p[x >> 2] | bs1_p[x >> 2]) { any = 1; break; }
          }
        }
        if (!any) {
          if (prev_valid) {
            const int prev_ls_x0 = (xb == CHUNK_W) ? 0 : 16;
            store_stripe(j->data_ea[0], j->linesize[0], pshift, xb - 16, y0, 16, row_h, prev_ls_x0 + CHUNK_W - 16);
            prev_valid = 0;
          }
          continue;
        }
      }

      if (xb > 0) {
        if (prev_valid) {
          /* Shift previous chunk's rightmost 16 columns to LS [0..15] */
          const int prev_ls_x0 = (xb == CHUNK_W) ? 0 : 16;
          const int src_off = (prev_ls_x0 + CHUNK_W - 16) << pshift;
          for (int r = 0; r < row_h; r++)
            memcpy(ls_pix + r * ls_stride, ls_pix + r * ls_stride + src_off, 16 << pshift);
        } else {
          fetch_stripe(j->data_ea[0], j->linesize[0], pshift, xb - 16, y0, 16, row_h, 0);
        }
      }
      fetch_stripe(j->data_ea[0], j->linesize[0], pshift, xb, y0, cw, row_h, ls_x0);

      for (int y = y0; y < y_end; y += 8) {
        const uint8_t *bs0_p;
        const uint8_t *bs1_p;
        const int8_t  *qp_p;
        if (use_cache) {
          int bi = (y - y0) >> 2;
          bs0_p = bs_rows[bi];
          bs1_p = bs_rows[bi + 1];
          qp_p  = qp_rows[(y - y0) >> 3];
        } else {
          fetch_bs_row(j->vertical_bs_ea, j->bs_width, ls_bs0, y);
          fetch_bs_row(j->vertical_bs_ea, j->bs_width, ls_bs1, y + 4);
          fetch_qp_row(j, ls_qp_curr, y);
          bs0_p = ls_bs0; bs1_p = ls_bs1; qp_p = ls_qp_curr;
        }
        if (j->pcmf) {
          fetch_pcm_row(j, ls_pcm_prev, y);
          fetch_pcm_row(j, ls_pcm_curr, y + 4);
        }

        const int ry = y - y0;
        const int x_start = (xb == 0) ? 8 : xb;
        const int x_stop  = xb + cw;

        for (int x = x_start; x < x_stop; x += 8) {
          const int bs0 = bs0_p[x >> 2];
          const int bs1 = bs1_p[x >> 2];
          if (!bs0 && !bs1)
            continue;

          const int ctb_x = x >> j->log2_ctb_size;
          const int tc_offset   = ls_db[ctb_x].tc_offset;
          const int beta_offset = ls_db[ctb_x].beta_offset;
          const int qp = (qp_p[(x - 1) >> j->log2_min_cb_size] +
                          qp_p[x >> j->log2_min_cb_size] + 1) >> 1;
          const int beta = beta_lut[qp + beta_offset + 16];
          const int tc[2] = {
            bs0 ? tc_calc(qp, bs0, tc_offset) : 0,
            bs1 ? tc_calc(qp, bs1, tc_offset) : 0
          };
          uint8_t no_p[2] = { 0, 0 };
          uint8_t no_q[2] = { 0, 0 };
          if (j->pcmf) {
            no_p[0] = pcm_at(j, ls_pcm_prev, x - 1);
            no_p[1] = pcm_at(j, ls_pcm_curr, x - 1);
            no_q[0] = pcm_at(j, ls_pcm_prev, x);
            no_q[1] = pcm_at(j, ls_pcm_curr, x);
          }
          uint8_t *pix = ls_pix + ry * ls_stride + ((ls_x0 + (x - xb)) << pshift);
          filter_luma_edge_4(pix, px_sz, ls_stride, pshift, (int)j->bit_depth - 8, max_pix, beta, tc, no_p, no_q);
        }
      }

      /* Store completed pixels: leave last 16 px in LS if more chunks remain */
      if (xb + cw < width) {
        const int store_x = (xb == 0) ? 0 : (xb - 16);
        const int store_w = (xb == 0) ? (CHUNK_W - 16) : CHUNK_W;
        store_stripe(j->data_ea[0], j->linesize[0], pshift, store_x, y0, store_w, row_h, 0);
        prev_valid = 1;
      } else {
        const int store_x = (xb == 0) ? 0 : (xb - 16);
        const int store_w = width - store_x;
        store_stripe(j->data_ea[0], j->linesize[0], pshift, store_x, y0, store_w, row_h, 0);
        prev_valid = 0;
      }
    }

    /* ---- Chroma Vertical Edges (4:2:0) ---- */
    if (j->chroma_format_idc) {
      const int cw_tot = width >> 1;
      const int ch_row = row_h >> 1;
      const int cy0    = y0 >> 1;

      for (int chroma = 1; chroma <= 2; chroma++) {
        int c_prev_valid = 0;
        for (int xb = 0; xb < cw_tot; xb += CHUNK_W) {
          const int cw = (xb + CHUNK_W <= cw_tot) ? CHUNK_W : (cw_tot - xb);
          const int ls_x0 = (xb == 0) ? 0 : 16;

          if (use_cache) {
            int any = 0;
            const int x_start_chk = (xb == 0) ? 16 : (xb << 1);
            const int x_stop_chk  = (xb + cw) << 1;
            for (int y = y0; y < y_end && !any; y += 16) {
              const uint8_t *bs0_p = bs_rows[(y - y0) >> 2];
              const uint8_t *bs1_p = bs_rows[((y - y0) >> 2) + 2];
              for (int x = x_start_chk; x < x_stop_chk; x += 16) {
                if (bs0_p[x >> 2] == 2 || bs1_p[x >> 2] == 2) { any = 1; break; }
              }
            }
            if (!any) {
              if (c_prev_valid) {
                const int prev_ls_x0 = (xb == CHUNK_W) ? 0 : 16;
                store_stripe(j->data_ea[chroma], j->linesize[chroma], pshift, xb - 16, cy0, 16, ch_row, prev_ls_x0 + CHUNK_W - 16);
                c_prev_valid = 0;
              }
              continue;
            }
          }

          if (xb > 0) {
            if (c_prev_valid) {
              const int prev_ls_x0 = (xb == CHUNK_W) ? 0 : 16;
              const int src_off = (prev_ls_x0 + CHUNK_W - 16) << pshift;
              for (int r = 0; r < ch_row; r++)
                memcpy(ls_pix + r * ls_stride, ls_pix + r * ls_stride + src_off, 16 << pshift);
            } else {
              fetch_stripe(j->data_ea[chroma], j->linesize[chroma], pshift, xb - 16, cy0, 16, ch_row, 0);
            }
          }
          fetch_stripe(j->data_ea[chroma], j->linesize[chroma], pshift, xb, cy0, cw, ch_row, ls_x0);

          for (int y = y0; y < y_end; y += 16) {
            const uint8_t *bs0_p;
            const uint8_t *bs1_p;
            const int8_t  *qp0_p;
            const int8_t  *qp1_p;
            if (use_cache) {
              int bi = (y - y0) >> 2;
              int qi = (y - y0) >> 3;
              bs0_p = bs_rows[bi];
              bs1_p = bs_rows[bi + 2];
              qp0_p = qp_rows[qi];
              qp1_p = qp_rows[qi + 1];
            } else {
              fetch_bs_row(j->vertical_bs_ea, j->bs_width, ls_bs0, y);
              fetch_bs_row(j->vertical_bs_ea, j->bs_width, ls_bs1, y + 8);
              fetch_qp_row(j, ls_qp_prev, y);
              fetch_qp_row(j, ls_qp_curr, y + 8);
              bs0_p = ls_bs0; bs1_p = ls_bs1; qp0_p = ls_qp_prev; qp1_p = ls_qp_curr;
            }
            if (j->pcmf) {
              fetch_pcm_row(j, ls_pcm_prev, y);
              fetch_pcm_row(j, ls_pcm_curr, y + 8);
            }

            const int ry = (y - y0) >> 1;
            const int x_start = (xb == 0) ? 16 : (xb << 1);
            const int x_stop  = (xb + cw) << 1;

            for (int x = x_start; x < x_stop; x += 16) {
              const int bs0 = bs0_p[x >> 2];
              const int bs1 = bs1_p[x >> 2];
              if (bs0 != 2 && bs1 != 2)
                continue;

              const int ctb_x = x >> j->log2_ctb_size;
              const int tc_offset = ls_db[ctb_x].tc_offset;
              const int qp0 = (qp0_p[(x - 1) >> j->log2_min_cb_size] +
                               qp0_p[x >> j->log2_min_cb_size] + 1) >> 1;
              const int qp1 = (qp1_p[(x - 1) >> j->log2_min_cb_size] +
                               qp1_p[x >> j->log2_min_cb_size] + 1) >> 1;
              const int c_tc[2] = {
                bs0 == 2 ? chroma_tc(j, qp0, chroma, tc_offset) : 0,
                bs1 == 2 ? chroma_tc(j, qp1, chroma, tc_offset) : 0
              };
              uint8_t no_p[2] = { 0, 0 };
              uint8_t no_q[2] = { 0, 0 };
              if (j->pcmf) {
                no_p[0] = pcm_at(j, ls_pcm_prev, x - 1);
                no_p[1] = pcm_at(j, ls_pcm_curr, x - 1);
                no_q[0] = pcm_at(j, ls_pcm_prev, x);
                no_q[1] = pcm_at(j, ls_pcm_curr, x);
              }
              uint8_t *pix = ls_pix + ry * ls_stride + ((ls_x0 + ((x >> 1) - xb)) << pshift);
              filter_chroma_edge_4(pix, px_sz, ls_stride, pshift, (int)j->bit_depth - 8, max_pix, c_tc, no_p, no_q);
            }
          }

          if (xb + cw < cw_tot) {
            const int store_x = (xb == 0) ? 0 : (xb - 16);
            const int store_w = (xb == 0) ? (CHUNK_W - 16) : CHUNK_W;
            store_stripe(j->data_ea[chroma], j->linesize[chroma], pshift, store_x, cy0, store_w, ch_row, 0);
            c_prev_valid = 1;
          } else {
            const int store_x = (xb == 0) ? 0 : (xb - 16);
            const int store_w = cw_tot - store_x;
            store_stripe(j->data_ea[chroma], j->linesize[chroma], pshift, store_x, cy0, store_w, ch_row, 0);
            c_prev_valid = 0;
          }
        }
      }
    }
  }
}

void __attribute__((optimize("O2"))) hevc_spu_deblock_h(const hevc_spu_job_t *j)
{
  const int pshift    = (int)j->pixel_shift;
  const int max_pix   = (1 << j->bit_depth) - 1;
  const int ctb_size  = 1 << j->log2_ctb_size;
  const int ctb_w     = (int)j->ctb_width;
  const int width     = (int)j->width;
  const int height    = (int)j->height;
  const int ls_stride = LS_PITCH_PX << pshift;
  const int px_sz     = 1 << pshift;
  const uint64_t ctr_ea = ((uint64_t)j->pad[3] << 32) | (uint64_t)j->pad[2];

  for (uint32_t y_ctb = ctr_ea ? spu_dma_fetch_add32(ctr_ea, 1u, ls_db_atomic) : j->ctb_y_start;
       ctr_ea ? (y_ctb < j->ctb_height) : (y_ctb < j->ctb_y_end);
       y_ctb = ctr_ea ? spu_dma_fetch_add32(ctr_ea, 1u, ls_db_atomic) : (y_ctb + 1u)) {
    const int y0     = (int)(y_ctb << j->log2_ctb_size);
    const int y_end  = (y0 + ctb_size < height) ? (y0 + ctb_size) : height;
    const int y_top  = (y0 > 0) ? (y0 - 4) : 0;
    const int y_bot  = (y_end < height) ? (y_end - 4) : height;
    const int rows   = y_bot - y_top;
    if (rows <= 0)
      continue;

    uint32_t db_bytes = (uint32_t)ctb_w * sizeof(hevc_spu_deblock_ctb_t);
    uint8_t *db_raw = spu_dma_get_unaligned(ls_dma,
        j->deblock_ea + (uint64_t)y_ctb * db_bytes, db_bytes, SPU_DMA_TAG);
    memcpy(ls_db, db_raw, db_bytes);

    const int use_cache = db_cache_fits(j);
    const uint8_t *bs_rows[16];
    const int8_t  *qp_rows[16];
    if (use_cache)
      db_prefetch_row_meta(j, j->horizontal_bs_ea, y0, y_end, 1, bs_rows, qp_rows);

    /* ---- Luma Horizontal Edges ---- */
    for (int xb = 0; xb < width; xb += CHUNK_W) {
      const int cw = (xb + CHUNK_W <= width) ? CHUNK_W : (width - xb);
      if (use_cache) {
        int any = 0;
        for (int y = y0; y < y_end && !any; y += 8) {
          if (y == 0) continue;
          const uint8_t *bs_p = bs_rows[(y - y0) >> 2];
          for (int x = xb; x < xb + cw; x += 8) {
            if (bs_p[x >> 2] | bs_p[(x + 4) >> 2]) { any = 1; break; }
          }
        }
        if (!any)
          continue;
      }
      fetch_stripe(j->data_ea[0], j->linesize[0], pshift, xb, y_top, cw, rows, 0);

      for (int y = y0; y < y_end; y += 8) {
        if (y == 0)
          continue;
        const uint8_t *bs_p;
        const int8_t  *qpp_p;
        const int8_t  *qpc_p;
        if (use_cache) {
          int bi = (y - y0) >> 2;
          int qi = (y - y0) >> 3;
          bs_p  = bs_rows[bi];
          qpc_p = qp_rows[qi];
          qpp_p = (y == y0) ? qp_rows[15] : ((((y - 1) >> j->log2_min_cb_size) == (y >> j->log2_min_cb_size)) ? qpc_p : qp_rows[qi - 1]);
        } else {
          fetch_bs_row(j->horizontal_bs_ea, j->bs_width, ls_bs0, y);
          fetch_qp_row(j, ls_qp_prev, y - 1);
          fetch_qp_row(j, ls_qp_curr, y);
          bs_p = ls_bs0; qpp_p = ls_qp_prev; qpc_p = ls_qp_curr;
        }
        if (j->pcmf) {
          fetch_pcm_row(j, ls_pcm_prev, y - 1);
          fetch_pcm_row(j, ls_pcm_curr, y);
        }

        const int ry = y - y_top;
        const int x_stop = xb + cw;
        for (int x = xb; x < x_stop; x += 8) {
          const int bs0 = bs_p[x >> 2];
          const int bs1 = bs_p[(x + 4) >> 2];
          if (!bs0 && !bs1)
            continue;

          const int ctb_x = x >> j->log2_ctb_size;
          const int tc_offset   = ls_db[ctb_x].tc_offset;
          const int beta_offset = ls_db[ctb_x].beta_offset;
          const int qp = (qpp_p[x >> j->log2_min_cb_size] +
                          qpc_p[x >> j->log2_min_cb_size] + 1) >> 1;
          const int beta = beta_lut[qp + beta_offset + 16];
          const int tc[2] = {
            bs0 ? tc_calc(qp, bs0, tc_offset) : 0,
            bs1 ? tc_calc(qp, bs1, tc_offset) : 0
          };
          uint8_t no_p[2] = { 0, 0 };
          uint8_t no_q[2] = { 0, 0 };
          if (j->pcmf) {
            no_p[0] = pcm_at(j, ls_pcm_prev, x);
            no_p[1] = pcm_at(j, ls_pcm_prev, x + 4);
            no_q[0] = pcm_at(j, ls_pcm_curr, x);
            no_q[1] = pcm_at(j, ls_pcm_curr, x + 4);
          }
          uint8_t *pix = ls_pix + ry * ls_stride + ((x - xb) << pshift);
          filter_luma_edge_4(pix, ls_stride, px_sz, pshift, (int)j->bit_depth - 8, max_pix, beta, tc, no_p, no_q);
        }
      }

      store_stripe(j->data_ea[0], j->linesize[0], pshift, xb, y_top, cw, rows, 0);
    }

    /* ---- Chroma Horizontal Edges (4:2:0) ---- */
    if (j->chroma_format_idc) {
      const int cw_tot  = width >> 1;
      const int cy_top  = (y0 > 0) ? ((y0 >> 1) - 2) : 0;
      const int cy_end  = y_end >> 1;
      const int cy_bot  = (y_end < height) ? (cy_end - 2) : cy_end;
      const int ch_rows = cy_bot - cy_top;
      if (ch_rows <= 0)
        continue;

      for (int chroma = 1; chroma <= 2; chroma++) {
        for (int xb = 0; xb < cw_tot; xb += CHUNK_W) {
          const int cw = (xb + CHUNK_W <= cw_tot) ? CHUNK_W : (cw_tot - xb);
          if (use_cache) {
            int any = 0;
            for (int y = y0; y < y_end && !any; y += 16) {
              if (y == 0) continue;
              const uint8_t *bs_p = bs_rows[(y - y0) >> 2];
              for (int x = xb << 1; x < (xb + cw) << 1; x += 16) {
                if (bs_p[x >> 2] == 2 || bs_p[(x + 8) >> 2] == 2) { any = 1; break; }
              }
            }
            if (!any)
              continue;
          }
          fetch_stripe(j->data_ea[chroma], j->linesize[chroma], pshift, xb, cy_top, cw, ch_rows, 0);

          for (int y = y0; y < y_end; y += 16) {
            if (y == 0)
              continue;
            const uint8_t *bs_p;
            const int8_t  *qpp_p;
            const int8_t  *qpc_p;
            if (use_cache) {
              int bi = (y - y0) >> 2;
              int qi = (y - y0) >> 3;
              bs_p  = bs_rows[bi];
              qpc_p = qp_rows[qi];
              qpp_p = (y == y0) ? qp_rows[15] : ((((y - 1) >> j->log2_min_cb_size) == (y >> j->log2_min_cb_size)) ? qpc_p : qp_rows[qi - 1]);
            } else {
              fetch_bs_row(j->horizontal_bs_ea, j->bs_width, ls_bs0, y);
              fetch_qp_row(j, ls_qp_prev, y - 1);
              fetch_qp_row(j, ls_qp_curr, y);
              bs_p = ls_bs0; qpp_p = ls_qp_prev; qpc_p = ls_qp_curr;
            }
            if (j->pcmf) {
              fetch_pcm_row(j, ls_pcm_prev, y - 1);
              fetch_pcm_row(j, ls_pcm_curr, y);
            }

            const int ry = (y >> 1) - cy_top;
            const int x_stop = (xb + cw) << 1;
            for (int x = xb << 1; x < x_stop; x += 16) {
              const int bs0 = bs_p[x >> 2];
              const int bs1 = bs_p[(x + 8) >> 2];
              if (bs0 != 2 && bs1 != 2)
                continue;

              const int ctb_x = x >> j->log2_ctb_size;
              const int tc_offset = ls_db[ctb_x].tc_offset;
              const int qp0 = (bs0 == 2) ? ((qpp_p[x >> j->log2_min_cb_size] +
                                             qpc_p[x >> j->log2_min_cb_size] + 1) >> 1) : 0;
              const int qp1 = (bs1 == 2) ? ((qpp_p[(x + 8) >> j->log2_min_cb_size] +
                                             qpc_p[(x + 8) >> j->log2_min_cb_size] + 1) >> 1) : 0;
              const int c_tc[2] = {
                (bs0 == 2) ? chroma_tc(j, qp0, chroma, tc_offset) : 0,
                (bs1 == 2) ? chroma_tc(j, qp1, chroma, tc_offset) : 0
              };
              uint8_t no_p[2] = { 0, 0 };
              uint8_t no_q[2] = { 0, 0 };
              if (j->pcmf) {
                no_p[0] = pcm_at(j, ls_pcm_prev, x);
                no_p[1] = pcm_at(j, ls_pcm_prev, x + 8);
                no_q[0] = pcm_at(j, ls_pcm_curr, x);
                no_q[1] = pcm_at(j, ls_pcm_curr, x + 8);
              }
              uint8_t *pix = ls_pix + ry * ls_stride + (((x >> 1) - xb) << pshift);
              filter_chroma_edge_4(pix, ls_stride, px_sz, pshift, (int)j->bit_depth - 8, max_pix, c_tc, no_p, no_q);
            }
          }

          store_stripe(j->data_ea[chroma], j->linesize[chroma], pshift, xb, cy_top, cw, ch_rows, 0);
        }
      }
    }
  }
}
#endif

/* ============================================================================
 * r37: Fused vertical + horizontal deblocking per CTB row (TEE-style single
 * pass over the frame).
 *
 * Every CTB row owns a disjoint 4-row-aligned stripe:
 *   luma   [max(0,y0-4), min(height,y_end-4))  (last row extends to height)
 *   chroma [max(0,cy0-4), min(ch_h,cy_end-4))  (last row extends to ch_h)
 * Vertical edges are filtered on every row of the stripe, then the horizontal
 * edges of the CTB row.  Each stripe is fetched once and stored once instead
 * of a full-frame V pass plus a full-frame H pass, and the PPU needs one
 * barrier fewer.  Bit-exact with hevc_spu_deblock_v followed by
 * hevc_spu_deblock_h.
 *
 * Requirements (checked by PPU): log2_ctb_size <= 6, log2_min_cb_size >= 3,
 * bs_width <= 480, min_cb_width <= 240, ctb_y_start/end or ctr_ea set.
 * ========================================================================== */

#define FUSED_BS_SLOT 496u   /* bs_width(481) + 15-byte unaligned headroom, 16B aligned */
#define FUSED_QP_SLOT 288u   /* min_cb_width(240) + headroom */
#define FUSED_HBS_OFF 0u
#define FUSED_QP_OFF  7936u  /* 16 * FUSED_BS_SLOT */

static void db_prefetch_fused(const hevc_spu_job_t *j,
                              int y0, int y_end, int y_bot,
                              const uint8_t *vbs[20], const uint8_t *hbs[16],
                              const int8_t *qps[12],
                              int *y_bs_start, int *y_qp_start)
{
  const int ybs = (y0 >= 8) ? (y0 - 8) : 0;
  const int yqp = (y0 >= 8) ? (y0 - 8) : 0;
  *y_bs_start = ybs;
  *y_qp_start = yqp;

  /* Issue all V-bs, H-bs, and QP GETs on a single FIFO tag (one barrier total) */
  int n = 0;
  for (int y = ybs; y < y_bot; y += 4) {
    uint64_t ea = j->vertical_bs_ea + (uint64_t)(y >> 2) * j->bs_width;
    vbs[n] = spu_dma_get_unaligned_async(
        hevc_spu_sao_src + (size_t)n * FUSED_BS_SLOT, ea, j->bs_width, 1u);
    n++;
  }
  n = 0;
  for (int y = y0; y < y_end; y += 4) {
    uint64_t ea = j->horizontal_bs_ea + (uint64_t)(y >> 2) * j->bs_width;
    hbs[n] = spu_dma_get_unaligned_async(
        hevc_spu_sao_dst + FUSED_HBS_OFF + (size_t)n * FUSED_BS_SLOT, ea, j->bs_width, 1u);
    n++;
  }
  n = 0;
  const int ymax = (y_bot > y_end) ? (y_bot - 1) : (y_end - 1);
  for (int y = yqp; y <= ymax; y += 8) {
    uint64_t ea = j->qp_y_tab_ea + (uint64_t)(y >> j->log2_min_cb_size) * j->min_cb_width;
    qps[n] = (const int8_t *)spu_dma_get_unaligned_async(
        hevc_spu_sao_dst + FUSED_QP_OFF + (size_t)n * FUSED_QP_SLOT, ea, j->min_cb_width, 1u);
    n++;
  }
  spu_dma_wait(1u);
}

void __attribute__((optimize("O2"))) hevc_spu_deblock_vh(const hevc_spu_job_t *j)
{
  const int pshift    = (int)j->pixel_shift;
  const int bd_shift  = (int)j->bit_depth - 8;
  const int max_pix   = (1 << j->bit_depth) - 1;
  const int ctb_size  = 1 << j->log2_ctb_size;
  const int ctb_w     = (int)j->ctb_width;
  const int width     = (int)j->width;
  const int height    = (int)j->height;
  const int ls_stride = LS_PITCH_PX << pshift;
  const int px_sz     = 1 << pshift;
  const int cw_tot    = width >> 1;
  const uint64_t ctr_ea = ((uint64_t)j->pad[3] << 32) | (uint64_t)j->pad[2];

  for (uint32_t y_ctb = ctr_ea ? spu_dma_fetch_add32(ctr_ea, 1u, ls_db_atomic) : j->ctb_y_start;
       ctr_ea ? (y_ctb < j->ctb_height) : (y_ctb < j->ctb_y_end);
       y_ctb = ctr_ea ? spu_dma_fetch_add32(ctr_ea, 1u, ls_db_atomic) : (y_ctb + 1u)) {
    const int y0    = (int)(y_ctb << j->log2_ctb_size);
    const int y_end = (y0 + ctb_size < height) ? (y0 + ctb_size) : height;
    const int y_top = (y0 >= 4) ? (y0 - 4) : 0;
    const int y_bot = (y_end < height) ? (y_end - 4) : y_end;
    const int rows  = y_bot - y_top;
    if (rows <= 0)
      continue;

    uint32_t db_bytes = (uint32_t)ctb_w * sizeof(hevc_spu_deblock_ctb_t);
    uint8_t *db_raw = spu_dma_get_unaligned(ls_dma,
        j->deblock_ea + (uint64_t)y_ctb * db_bytes, db_bytes, SPU_DMA_TAG);
    memcpy(ls_db, db_raw, db_bytes);

    const uint8_t *vbs[20];
    const uint8_t *hbs[16];
    const int8_t  *qps[12];
    int y_bs_start = 0, y_qp_start = 0;
    db_prefetch_fused(j, y0, y_end, y_bot, vbs, hbs, qps, &y_bs_start, &y_qp_start);

    /* Top 4 luma rows (and top 4 chroma rows) of this stripe belong to the previous CTB row
     * and use its deblock tc/beta offsets. Fetch lazily only if any V-edge in [y_top..y0-1]
     * (or chroma [y0-8..y0-1]) is non-zero. */
    hevc_spu_deblock_ctb_t db_prev[64];
    if (y0 > 0) {
      int need_prev = 0;
      const int y_p_top = (j->chroma_format_idc && y0 >= 8) ? (y0 - 8) : y_top;
      for (int y = y_p_top; y < y0 && !need_prev; y += 4) {
        const uint8_t *bs_p = vbs[(y - y_bs_start) >> 2];
        for (int x = 8; x < width; x += 8) {
          if (bs_p[x >> 2]) { need_prev = 1; break; }
        }
      }
      if (need_prev) {
        uint8_t *raw = spu_dma_get_unaligned(ls_dma,
            j->deblock_ea + (uint64_t)(y_ctb - 1u) * db_bytes, db_bytes, SPU_DMA_TAG);
        memcpy(db_prev, raw, db_bytes);
      }
    }

    /* ---- Luma ---- */
    for (int xb = 0; xb < width; xb += CHUNK_W) {
      const int cw = (xb + CHUNK_W <= width) ? CHUNK_W : (width - xb);
      const int more = (xb + cw < width);
      const int x_start = (xb == 0) ? 8 : (xb + 8);
      const int x_end = more ? (xb + cw) : (((width - 1) >> 3) << 3);

      int any_lv = 0, any_lh = 0;
      for (int y = y_top; y < y_bot && !any_lv; y += 4) {
        const uint8_t *bs_p = vbs[(y - y_bs_start) >> 2];
        for (int x = x_start; x <= x_end; x += 8) {
          if (bs_p[x >> 2]) { any_lv = 1; break; }
        }
      }
      for (int y = y0; y < y_end && !any_lh; y += 8) {
        if (y == 0)
          continue;
        const uint8_t *bs_p = hbs[(y - y0) >> 2];
        for (int x = xb; x < xb + cw; x += 8) {
          if (bs_p[x >> 2] | bs_p[(x + 4) >> 2]) { any_lh = 1; break; }
        }
      }
      if (!any_lv && !any_lh)
        continue;

      const int fetch_w = (more && any_lv) ? (cw + 16) : cw;
      const int store_w = (more && any_lv) ? (cw + 8) : cw;
      fetch_stripe(j->data_ea[0], j->linesize[0], pshift, xb, y_top, fetch_w, rows, 0);

      /* Vertical edges on every row of the stripe (4-row groups) */
      if (any_lv)
      for (int y = y_top; y < y_bot; y += 4) {
        const uint8_t *bs_p = vbs[(y - y_bs_start) >> 2];
        const int8_t  *qp_p = qps[(y - y_qp_start) >> 3];
        if (j->pcmf)
          fetch_pcm_row(j, ls_pcm_prev, y);
        const int ry = y - y_top;
        const hevc_spu_deblock_ctb_t *db_row = (y < y0) ? db_prev : ls_db;
        for (int x = x_start; x <= x_end; x += 8) {
          const int bs0 = bs_p[x >> 2];
          if (!bs0)
            continue;
          const int ctb_x = x >> j->log2_ctb_size;
          const int tc_offset   = db_row[ctb_x].tc_offset;
          const int beta_offset = db_row[ctb_x].beta_offset;
          const int qp = (qp_p[(x - 1) >> j->log2_min_cb_size] +
                          qp_p[x >> j->log2_min_cb_size] + 1) >> 1;
          const int beta = beta_lut[qp + beta_offset + 16];
          const int tc[2] = { tc_calc(qp, bs0, tc_offset), 0 };
          uint8_t no_p[2] = { 0, 0 }, no_q[2] = { 0, 0 };
          if (j->pcmf) {
            no_p[0] = pcm_at(j, ls_pcm_prev, x - 1);
            no_q[0] = pcm_at(j, ls_pcm_prev, x);
          }
          uint8_t *pix = ls_pix + ry * ls_stride + ((x - xb) << pshift);
#ifdef __SPU__
          if (pshift == 1 && bd_shift == 2)
            filter_luma_v4_u16(pix, ls_stride, max_pix, beta, tc[0], no_p[0], no_q[0]);
          else if (pshift == 0 && bd_shift == 0)
            filter_luma_v4_u8(pix, ls_stride, beta, tc[0], no_p[0], no_q[0]);
          else
#endif
          filter_luma_edge_4(pix, px_sz, ls_stride, pshift, bd_shift, max_pix, beta, tc, no_p, no_q);
        }
      }

      /* Horizontal edges of the CTB row (8-column groups) */
      if (any_lh)
      for (int y = y0; y < y_end; y += 8) {
        if (y == 0)
          continue;
        const uint8_t *bs_p = hbs[(y - y0) >> 2];
        const int8_t  *qpp_p = qps[(y - 1 - y_qp_start) >> 3];
        const int8_t  *qpc_p = qps[(y - y_qp_start) >> 3];
        if (j->pcmf) {
          fetch_pcm_row(j, ls_pcm_prev, y - 1);
          fetch_pcm_row(j, ls_pcm_curr, y);
        }
        const int ry = y - y_top;
        for (int x = xb; x < xb + cw; x += 8) {
          const int bs0 = bs_p[x >> 2];
          const int bs1 = bs_p[(x + 4) >> 2];
          if (!bs0 && !bs1)
            continue;
          const int ctb_x = x >> j->log2_ctb_size;
          const int tc_offset   = ls_db[ctb_x].tc_offset;
          const int beta_offset = ls_db[ctb_x].beta_offset;
          const int qp = (qpp_p[x >> j->log2_min_cb_size] +
                          qpc_p[x >> j->log2_min_cb_size] + 1) >> 1;
          const int beta = beta_lut[qp + beta_offset + 16];
          const int tc[2] = {
            bs0 ? tc_calc(qp, bs0, tc_offset) : 0,
            bs1 ? tc_calc(qp, bs1, tc_offset) : 0
          };
          uint8_t no_p[2] = { 0, 0 }, no_q[2] = { 0, 0 };
          if (j->pcmf) {
            no_p[0] = pcm_at(j, ls_pcm_prev, x);
            no_p[1] = pcm_at(j, ls_pcm_prev, x + 4);
            no_q[0] = pcm_at(j, ls_pcm_curr, x);
            no_q[1] = pcm_at(j, ls_pcm_curr, x + 4);
          }
          uint8_t *pix = ls_pix + ry * ls_stride + ((x - xb) << pshift);
#ifdef __SPU__
          if (pshift == 1 && bd_shift == 2 && (((uintptr_t)pix & 15u) == 0u))
            filter_luma_h8_u16(pix, ls_stride, max_pix, beta, tc, no_p, no_q);
          else if (pshift == 0 && bd_shift == 0 && (((uintptr_t)pix & 7u) == 0u))
            filter_luma_h8_u8(pix, ls_stride, beta, tc, no_p, no_q);
          else
#endif
          filter_luma_edge_4(pix, ls_stride, px_sz, pshift, bd_shift, max_pix, beta, tc, no_p, no_q);
        }
      }

      store_stripe(j->data_ea[0], j->linesize[0], pshift, xb, y_top, store_w, rows, 0);
    }

    /* ---- Chroma ---- */
    if (j->chroma_format_idc && cw_tot > 0) {
      const int cy_end = y_end >> 1;
      const int cy_top = (y0 >= 8) ? ((y0 >> 1) - 4) : 0;
      const int cy_bot = (y_end < height) ? (cy_end - 4) : cy_end;
      const int ch_rows = cy_bot - cy_top;
      if (ch_rows > 0) {
        for (int xb = 0; xb < cw_tot; xb += CHUNK_W) {
          const int cw = (xb + CHUNK_W <= cw_tot) ? CHUNK_W : (cw_tot - xb);
          const int more = (xb + cw < cw_tot);
          const int xc_start = (xb == 0) ? 8 : (xb + 8);
          const int xc_end = more ? (xb + cw) : (((cw_tot - 1) >> 3) << 3);

          int any_cv = 0, any_ch = 0;
          for (int c = cy_top; c < cy_bot && !any_cv; c += 4) {
            const uint8_t *bs_p = vbs[((c << 1) - y_bs_start) >> 2];
            for (int xc = xc_start; xc <= xc_end; xc += 8) {
              if (bs_p[xc >> 1] == 2) { any_cv = 1; break; }
            }
          }
          for (int y = y0; y < y_end && !any_ch; y += 16) {
            if (y == 0)
              continue;
            const uint8_t *bs_p = hbs[(y - y0) >> 2];
            for (int lx = xb << 1; lx < (xb + cw) << 1; lx += 16) {
              if (bs_p[lx >> 2] == 2 || bs_p[(lx + 8) >> 2] == 2) { any_ch = 1; break; }
            }
          }
          if (!any_cv && !any_ch)
            continue;

          const int fetch_w = (more && any_cv) ? (cw + 16) : cw;
          const int store_w = (more && any_cv) ? (cw + 8) : cw;
          for (int chroma = 1; chroma <= 2; chroma++) {
            fetch_stripe(j->data_ea[chroma], j->linesize[chroma], pshift, xb, cy_top, fetch_w, ch_rows, 0);

            /* Chroma vertical edges: 4-row chroma groups, edges at chroma x multiples of 8 */
            if (any_cv)
            for (int c = cy_top; c < cy_bot; c += 4) {
              const int ly = c << 1;
              const uint8_t *bs_p = vbs[(ly - y_bs_start) >> 2];
              const int8_t  *qp_p = qps[(ly - y_qp_start) >> 3];
              if (j->pcmf)
                fetch_pcm_row(j, ls_pcm_prev, ly);
              const int ry = c - cy_top;
              const hevc_spu_deblock_ctb_t *db_row = (ly < y0) ? db_prev : ls_db;
              for (int xc = xc_start; xc <= xc_end; xc += 8) {
                const int bs0 = bs_p[xc >> 1];
                if (bs0 != 2)
                  continue;
                const int lx = xc << 1;
                const int ctb_x = lx >> j->log2_ctb_size;
                const int tc_offset = db_row[ctb_x].tc_offset;
                const int qp = (qp_p[(lx - 1) >> j->log2_min_cb_size] +
                                qp_p[lx >> j->log2_min_cb_size] + 1) >> 1;
                const int c_tc[2] = { chroma_tc(j, qp, chroma, tc_offset), 0 };
                uint8_t no_p[2] = { 0, 0 }, no_q[2] = { 0, 0 };
                if (j->pcmf) {
                  no_p[0] = pcm_at(j, ls_pcm_prev, lx - 1);
                  no_q[0] = pcm_at(j, ls_pcm_prev, lx);
                }
                uint8_t *pix = ls_pix + ry * ls_stride + ((xc - xb) << pshift);
                filter_chroma_edge_4(pix, px_sz, ls_stride, pshift, bd_shift, max_pix, c_tc, no_p, no_q);
              }
            }

            /* Chroma horizontal edges: luma y multiples of 16, y < y_end */
            if (any_ch)
            for (int y = y0; y < y_end; y += 16) {
              if (y == 0)
                continue;
              const uint8_t *bs_p = hbs[(y - y0) >> 2];
              const int8_t  *qpp_p = qps[(y - 1 - y_qp_start) >> 3];
              const int8_t  *qpc_p = qps[(y - y_qp_start) >> 3];
              if (j->pcmf) {
                fetch_pcm_row(j, ls_pcm_prev, y - 1);
                fetch_pcm_row(j, ls_pcm_curr, y);
              }
              const int ry = (y >> 1) - cy_top;
              for (int lx = xb << 1; lx < (xb + cw) << 1; lx += 16) {
                const int bs0 = bs_p[lx >> 2];
                const int bs1 = bs_p[(lx + 8) >> 2];
                if (bs0 != 2 && bs1 != 2)
                  continue;
                const int ctb_x = lx >> j->log2_ctb_size;
                const int tc_offset = ls_db[ctb_x].tc_offset;
                const int qp0 = (bs0 == 2) ? ((qpp_p[lx >> j->log2_min_cb_size] +
                                               qpc_p[lx >> j->log2_min_cb_size] + 1) >> 1) : 0;
                const int qp1 = (bs1 == 2) ? ((qpp_p[(lx + 8) >> j->log2_min_cb_size] +
                                               qpc_p[(lx + 8) >> j->log2_min_cb_size] + 1) >> 1) : 0;
                const int c_tc[2] = {
                  (bs0 == 2) ? chroma_tc(j, qp0, chroma, tc_offset) : 0,
                  (bs1 == 2) ? chroma_tc(j, qp1, chroma, tc_offset) : 0
                };
                uint8_t no_p[2] = { 0, 0 }, no_q[2] = { 0, 0 };
                if (j->pcmf) {
                  no_p[0] = pcm_at(j, ls_pcm_prev, lx);
                  no_p[1] = pcm_at(j, ls_pcm_prev, lx + 8);
                  no_q[0] = pcm_at(j, ls_pcm_curr, lx);
                  no_q[1] = pcm_at(j, ls_pcm_curr, lx + 8);
                }
                uint8_t *pix = ls_pix + ry * ls_stride + (((lx >> 1) - xb) << pshift);
                filter_chroma_edge_4(pix, ls_stride, px_sz, pshift, bd_shift, max_pix, c_tc, no_p, no_q);
              }
            }

            store_stripe(j->data_ea[chroma], j->linesize[chroma], pshift, xb, cy_top, store_w, ch_rows, 0);
          }
        }
      }
    }
  }
}

