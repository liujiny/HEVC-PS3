/*
 * PlayStation 3 Cell SPU HEVC Offload Pool Manager (PPU Side)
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
#ifndef PS3_HEVC_SPU_H
#define PS3_HEVC_SPU_H

#include <stdint.h>
#include "spu_hevc/hevc_spu_job.h"
#include "spu_hevc/hevc_ent_job.h"

typedef struct ps3_hevc_spu_frame_desc {
  uint32_t width;
  uint32_t height;
  uint32_t ctb_width;
  uint32_t ctb_height;
  uint32_t log2_ctb_size;
  uint32_t log2_min_cb_size;
  uint32_t log2_min_pu_size;
  uint32_t min_cb_width;
  uint32_t min_pu_width;
  uint32_t min_pu_height;
  uint32_t bs_width;
  uint32_t bit_depth;
  uint32_t pixel_shift;
  uint32_t chroma_format_idc;

  uint32_t pcmf;
  uint32_t tiles_enabled;
  uint32_t loop_filter_across_tiles;
  int32_t  cb_qp_offset;
  int32_t  cr_qp_offset;

  uint32_t do_deblock;
  uint32_t do_sao;

  uint8_t *data[3];
  int32_t  linesize[3];

  const uint8_t *vertical_bs;
  const uint8_t *horizontal_bs;
  const int8_t  *qp_y_tab;
  const uint8_t *is_pcm;

  const hevc_spu_deblock_ctb_t *deblock_ctbs; /* length ctb_width * ctb_height */
  const hevc_spu_sao_ctb_t     *sao_ctbs;     /* length ctb_width * ctb_height */
} ps3_hevc_spu_frame_desc_t;

typedef struct ps3_hevc_spu_recon_desc {
  uint32_t width;
  uint32_t height;
  uint32_t ctb_width;
  uint32_t ctb_height;
  uint32_t log2_ctb_size;
  uint32_t bit_depth;
  uint32_t pixel_shift;
  uint32_t chroma_format_idc;
  uint8_t *data[3];
  int32_t  linesize[3];
  const hevc_spu_recon_hdr_t *hdr;
  const uint8_t              *rec_buf;
  uint32_t                    rec_bytes;
  const hevc_spu_ctu_entry_t *ctu_tab;
  uint32_t                    async_mode;
  uint32_t                    has_filter;
  ps3_hevc_spu_frame_desc_t   filter_desc;
  const void                 *cur_avframe;
  const void *const          *ref_avframes;
} ps3_hevc_spu_recon_desc_t;

typedef struct ps3_hevc_spu_ent_desc {
  uint32_t width;
  uint32_t height;
  uint32_t ctb_width;
  uint32_t ctb_height;
  uint32_t log2_ctb_size;
  uint32_t log2_min_cb_size;
  uint32_t log2_min_pu_size;
  uint32_t min_cb_width;
  uint32_t min_pu_width;
  uint32_t min_pu_height;
  uint32_t log2_min_tb_size;
  uint32_t min_tb_width;
  uint32_t bs_width;
  uint32_t bit_depth;
  uint32_t pixel_shift;
  uint32_t chroma_format_idc;
  uint32_t qp_bd_offset;
  uint32_t max_tr_depth_intra;
  uint32_t max_tr_depth_inter;
  uint32_t log2_max_trafo_size;
  uint32_t log2_max_transform_skip_block_size;

  uint8_t pcm_enabled;
  uint8_t log2_min_pcm_cb_size;
  uint8_t log2_max_pcm_cb_size;
  uint8_t pcm_bit_depth;
  uint8_t pcm_bit_depth_chroma;
  uint8_t pcm_loop_filter_disabled;
  uint8_t amp_enabled;
  uint8_t sao_enabled;
  uint8_t scaling_list_enabled;
  uint8_t sign_data_hiding_flag;
  uint8_t transform_skip_enabled_flag;
  uint8_t transform_skip_rotation_enabled;
  uint8_t transform_skip_context_enabled;
  uint8_t implicit_rdpcm_enabled;
  uint8_t explicit_rdpcm_enabled;
  uint8_t persistent_rice_adaptation_enabled;
  uint8_t transquant_bypass_enable_flag;
  uint8_t cu_qp_delta_enabled_flag;
  uint8_t diff_cu_qp_delta_depth;
  uint8_t entropy_coding_sync_enabled_flag;
  uint8_t weighted_pred_flag;
  uint8_t weighted_bipred_flag;
  uint8_t log2_parallel_merge_level;
  uint8_t cabac_bypass_alignment_enabled_flag;

  int8_t  pps_cb_qp_offset;
  int8_t  pps_cr_qp_offset;
  int8_t  log2_sao_offset_scale_luma;
  int8_t  log2_sao_offset_scale_chroma;
  int8_t  chroma_qp_offset_list_len_minus1;
  int8_t  cb_qp_offset_list[6];
  int8_t  cr_qp_offset_list[6];

  uint8_t slice_type;
  uint8_t cabac_init_flag;
  uint8_t mvd_l1_zero_flag;
  uint8_t slice_temporal_mvp_enabled_flag;
  uint8_t collocated_list;
  uint8_t collocated_ref_idx;
  uint8_t max_num_merge_cand;
  uint8_t slice_sao_flag[3];
  uint8_t disable_deblocking_filter_flag;
  uint8_t slice_loop_filter_across_slices_enabled_flag;
  uint8_t cu_chroma_qp_offset_enabled_flag;
  uint8_t is_ref_frame;
  int8_t  slice_qp;
  int8_t  slice_cb_qp_offset;
  int8_t  slice_cr_qp_offset;
  int8_t  beta_offset;
  int8_t  tc_offset;
  int8_t  has_colocated_ref;
  uint8_t diff_cu_chroma_qp_offset_depth;

  int32_t poc;
  int32_t col_poc;

  const uint8_t              *nal_data;
  uint32_t                    nal_size;
  const hevc_ent_entry_t     *entries;
  uint32_t                    num_entry_points;

  uint8_t                    *rec_buf;
  uint32_t                    rec_row_stride;
  hevc_spu_ctu_entry_t       *ctu_tab;
  uint8_t                    *vertical_bs;
  uint8_t                    *horizontal_bs;
  int8_t                     *qp_y_tab;
  uint8_t                    *is_pcm;
  hevc_spu_sao_ctb_t         *sao_ctbs;
  hevc_spu_deblock_ctb_t     *deblock_ctbs;
  void                       *mv_col16_out;
  const void                 *mv_col16_in;
  const hevc_ent_sl_t        *sl;

  hevc_ent_rpl_t rpl[2];
  hevc_ent_rpl_t col_rpl[2];
} ps3_hevc_spu_ent_desc_t;

typedef struct ps3_hevc_spu_pool ps3_hevc_spu_pool_t;

ps3_hevc_spu_pool_t *ps3_hevc_spu_create(int max_spes);
void ps3_hevc_spu_destroy(ps3_hevc_spu_pool_t *pool);

int ps3_hevc_spu_active_count(const ps3_hevc_spu_pool_t *pool);
int ps3_hevc_spu_ent_count(const ps3_hevc_spu_pool_t *pool);
int ps3_hevc_spu_set_split(ps3_hevc_spu_pool_t *pool, int want_ent);

int ps3_hevc_spu_ent_frame(ps3_hevc_spu_pool_t *pool,
                           const hevc_ent_job_t *job_tmpl,
                           const hevc_ent_entry_t *entries,
                           uint32_t num_entry_points,
                           const hevc_ent_sl_t *sl);

void ps3_hevc_spu_filter_frame(ps3_hevc_spu_pool_t *pool,
                               const ps3_hevc_spu_frame_desc_t *desc);

int ps3_hevc_spu_recon_frame(ps3_hevc_spu_pool_t *pool,
                             const ps3_hevc_spu_recon_desc_t *desc);

void ps3_hevc_spu_get_recon_prof(const ps3_hevc_spu_pool_t *pool, uint32_t out_ticks[7]);
void ps3_hevc_spu_get_ent_prof(const ps3_hevc_spu_pool_t *pool, uint32_t out_ticks[6]);
void ps3_hevc_spu_get_filter_prof(const ps3_hevc_spu_pool_t *pool, uint64_t out_us[3]);

void ps3_hevc_spu_pack_rsx(ps3_hevc_spu_pool_t *pool,
                           uint32_t width, uint32_t height,
                           uint32_t bit_depth, uint32_t chroma_format_idc,
                           uint8_t *const src_data[3], const int32_t src_linesize[3],
                           uint8_t *const dst_data[3], const int32_t dst_pitch[3]);

void ps3_hevc_spu_pack_rsx_ent(ps3_hevc_spu_pool_t *pool,
                               uint32_t width, uint32_t height,
                               uint32_t bit_depth, uint32_t chroma_format_idc,
                               uint8_t *const src_data[3], const int32_t src_linesize[3],
                               uint8_t *const dst_data[3], const int32_t dst_pitch[3]);

uint64_t ps3_hevc_spu_get_total_ticks(const ps3_hevc_spu_pool_t *pool);
uint64_t ps3_hevc_spu_get_ent_ticks(const ps3_hevc_spu_pool_t *pool);

#endif /* PS3_HEVC_SPU_H */
