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

static const uint8_t tctable[54] = {
  0, 0, 0, 0, 0, 0, 0,  0,  0,  0,  0,  0,  0,  0,  0,  0, 0, 0, 1,
  1, 1, 1, 1, 1, 1, 1,  1,  2,  2,  2,  2,  3,  3,  3,  3, 4, 4, 4,
  5, 5, 6, 6, 7, 8, 9, 10, 11, 13, 14, 16, 18, 20, 22, 24
};

static const uint8_t betatable[52] = {
   0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  6,  7,  8,
   9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 20, 22, 24, 26, 28, 30, 32, 34, 36,
  38, 40, 42, 44, 46, 48, 50, 52, 54, 56, 58, 60, 62, 64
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
extern uint8_t hevc_spu_sao_src[];
extern uint8_t hevc_spu_sao_dst[];
#define ls_bs0      (hevc_spu_sao_src + 0)
#define ls_bs1      (hevc_spu_sao_src + 1088)
#define ls_qp_prev  ((int8_t *)(hevc_spu_sao_src + 2176))
#define ls_qp_curr  ((int8_t *)(hevc_spu_sao_src + 3264))
#define ls_pcm_prev (hevc_spu_sao_src + 8704)
#define ls_pcm_curr (hevc_spu_sao_src + 9792)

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

static int chroma_tc(const hevc_spu_job_t *j, int qp_y, int c_idx, int tc_offset)
{
  static const int qp_c[14] = { 29, 30, 31, 32, 33, 33, 34, 34, 35, 35, 36, 36, 37, 37 };
  int offset = (c_idx == 1) ? j->cb_qp_offset : j->cr_qp_offset;
  int qp_i = clip_i32(qp_y + offset, 0, 57);
  int qp;
  if (qp_i < 30)
    qp = qp_i;
  else if (qp_i > 43)
    qp = qp_i - 6;
  else
    qp = qp_c[qp_i - 30];
  return tctable[clip_i32(qp + 2 + tc_offset, 0, 53)];
}

static inline int tc_calc(int qp, int bs, int tc_offset)
{
  return tctable[clip_i32(qp + 2 * (bs - 1) + (tc_offset & -2), 0, 53)];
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
static void __attribute__((noinline)) filter_luma_edge_4(uint8_t *pix, int xstride, int ystride,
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

static inline void filter_chroma_edge_4(uint8_t *pix, int xstride, int ystride,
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
      spu_dma_get_async(dst_base + r * ls_stride, ea, bytes, (uint32_t)(1 + (r & 15)));
    }
    spu_dma_wait_mask(0x1FFFEu);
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
    uint32_t active_mask = 0;
    for (int r = 0; r < rows; r++) {
      uint32_t tag = (uint32_t)(1 + (r & 15));
      if (r >= 16)
        spu_dma_wait(tag);
      uint64_t ea = plane_ea + (int64_t)(y_start + r) * linesize + (x_start << pshift);
      spu_dma_put_async(src_base + r * ls_stride, ea, bytes, tag);
      active_mask |= (1u << tag);
    }
    spu_dma_wait_mask(active_mask);
    return;
  }

  for (int r = 0; r < rows; r++) {
    uint64_t ea = plane_ea + (int64_t)(y_start + r) * linesize + (x_start << pshift);
    spu_dma_put_unaligned(ls_dma, ea, src_base + r * ls_stride, bytes, SPU_DMA_TAG);
  }
}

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
          const int beta = betatable[clip_i32(qp + beta_offset, 0, 51)];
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
          const int beta = betatable[clip_i32(qp + beta_offset, 0, 51)];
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

#define FUSED_BS_SLOT 496u   /* bs_width(480) + 16-byte unaligned headroom */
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

  /* Vertical-edge bs rows (luma + chroma V) into hevc_spu_sao_src */
  uint32_t mask = 0;
  int n = 0;
  for (int y = ybs; y < y_bot; y += 4) {
    uint64_t ea = j->vertical_bs_ea + (uint64_t)(y >> 2) * j->bs_width;
    uint32_t tag = (uint32_t)(1 + n);
    vbs[n] = spu_dma_get_unaligned_async(
        hevc_spu_sao_src + (size_t)n * FUSED_BS_SLOT, ea, j->bs_width, tag);
    mask |= (1u << tag);
    n++;
  }
  spu_dma_wait_mask(mask);

  /* Horizontal-edge bs rows into hevc_spu_sao_dst */
  mask = 0;
  n = 0;
  for (int y = y0; y < y_end; y += 4) {
    uint64_t ea = j->horizontal_bs_ea + (uint64_t)(y >> 2) * j->bs_width;
    uint32_t tag = (uint32_t)(1 + n);
    hbs[n] = spu_dma_get_unaligned_async(
        hevc_spu_sao_dst + FUSED_HBS_OFF + (size_t)n * FUSED_BS_SLOT, ea, j->bs_width, tag);
    mask |= (1u << tag);
    n++;
  }
  spu_dma_wait_mask(mask);

  /* qp rows shared by V and H into hevc_spu_sao_dst after the H bs rows */
  mask = 0;
  n = 0;
  const int ymax = (y_bot > y_end) ? (y_bot - 1) : (y_end - 1);
  for (int y = yqp; y <= ymax; y += 8) {
    uint64_t ea = j->qp_y_tab_ea + (uint64_t)(y >> j->log2_min_cb_size) * j->min_cb_width;
    uint32_t tag = (uint32_t)(1 + n);
    qps[n] = (const int8_t *)spu_dma_get_unaligned_async(
        hevc_spu_sao_dst + FUSED_QP_OFF + (size_t)n * FUSED_QP_SLOT, ea, j->min_cb_width, tag);
    mask |= (1u << tag);
    n++;
  }
  spu_dma_wait_mask(mask);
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

    /* Top 4 luma rows of this stripe belong to the previous CTB row and use its
     * deblock tc/beta offsets (the horizontal pass still uses this row's). */
    hevc_spu_deblock_ctb_t db_prev[64];
    if (y0 > 0) {
      uint8_t *raw = spu_dma_get_unaligned(ls_dma,
          j->deblock_ea + (uint64_t)(y_ctb - 1u) * db_bytes, db_bytes, SPU_DMA_TAG);
      memcpy(db_prev, raw, db_bytes);
    }

    const uint8_t *vbs[20];
    const uint8_t *hbs[16];
    const int8_t  *qps[12];
    int y_bs_start = 0, y_qp_start = 0;
    db_prefetch_fused(j, y0, y_end, y_bot, vbs, hbs, qps, &y_bs_start, &y_qp_start);

    /* ---- Luma ---- */
    for (int xb = 0; xb < width; xb += CHUNK_W) {
      const int cw = (xb + CHUNK_W <= width) ? CHUNK_W : (width - xb);
      const int more = (xb + cw < width);
      const int fetch_w = more ? (cw + 16) : cw;
      const int store_w = more ? (cw + 8) : cw;
      fetch_stripe(j->data_ea[0], j->linesize[0], pshift, xb, y_top, fetch_w, rows, 0);

      /* Vertical edges on every row of the stripe (4-row groups) */
      const int x_start = (xb == 0) ? 8 : (xb + 8);
      const int x_end = more ? (xb + cw) : (((width - 1) >> 3) << 3);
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
          const int beta = betatable[clip_i32(qp + beta_offset, 0, 51)];
          const int tc[2] = { tc_calc(qp, bs0, tc_offset), 0 };
          uint8_t no_p[2] = { 0, 0 }, no_q[2] = { 0, 0 };
          if (j->pcmf) {
            no_p[0] = pcm_at(j, ls_pcm_prev, x - 1);
            no_q[0] = pcm_at(j, ls_pcm_prev, x);
          }
          uint8_t *pix = ls_pix + ry * ls_stride + ((x - xb) << pshift);
          filter_luma_edge_4(pix, px_sz, ls_stride, pshift, bd_shift, max_pix, beta, tc, no_p, no_q);
        }
      }

      /* Horizontal edges of the CTB row (8-column groups) */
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
          const int beta = betatable[clip_i32(qp + beta_offset, 0, 51)];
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
        for (int chroma = 1; chroma <= 2; chroma++) {
          for (int xb = 0; xb < cw_tot; xb += CHUNK_W) {
            const int cw = (xb + CHUNK_W <= cw_tot) ? CHUNK_W : (cw_tot - xb);
            const int more = (xb + cw < cw_tot);
            const int fetch_w = more ? (cw + 16) : cw;
            const int store_w = more ? (cw + 8) : cw;
            fetch_stripe(j->data_ea[chroma], j->linesize[chroma], pshift, xb, cy_top, fetch_w, ch_rows, 0);

            /* Chroma vertical edges: 4-row chroma groups, edges at chroma x multiples of 8 */
            const int xc_start = (xb == 0) ? 8 : (xb + 8);
            const int xc_end = more ? (xb + cw) : (((cw_tot - 1) >> 3) << 3);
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

