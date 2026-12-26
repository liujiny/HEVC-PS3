/*
 * Shared PPU <-> Cell SPU HEVC Entropy Decoder Job Contract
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
#ifndef HEVC_ENT_JOB_H
#define HEVC_ENT_JOB_H

#include <stdint.h>
#include "hevc_spu_job.h"

#define HEVC_ENT_CMD_FRAME    1u
#define HEVC_ENT_CMD_PACK_RSX 2u
#define HEVC_ENT_CMD_SAO_ROWS 3u
#define HEVC_ENT_CMD_STOP     0xFFu

#define HEVC_ENT_EVENT_PORT 2u
#define HEVC_ENT_WPP_ABORT  0xFFFFFFFFu
#define HEVC_ENT_ANSWER(seq, status) ((((uint32_t)(seq) & 0xFFu) << 16) | ((uint32_t)(status) & 0xFFFFu))

#define HEVC_ENT_SLICE_B 0
#define HEVC_ENT_SLICE_P 1
#define HEVC_ENT_SLICE_I 2

#define HEVC_ENT_PF_INTRA 0
#define HEVC_ENT_PF_L0    1
#define HEVC_ENT_PF_L1    2
#define HEVC_ENT_PF_BI    3

typedef struct hevc_ent_mv {
  int16_t x;
  int16_t y;
} hevc_ent_mv_t;

typedef struct hevc_ent_mvf {
  hevc_ent_mv_t mv[2];
  int8_t  ref_idx0;
  int8_t  ref_idx1;
  int8_t  pred_flag;
  uint8_t pad;
} hevc_ent_mvf_t; /* 12 bytes */

typedef struct hevc_ent_entry {
  uint32_t off;
  uint32_t size;
} hevc_ent_entry_t; /* 8 bytes */

typedef struct hevc_ent_rpl {
  int32_t list[16];
  uint8_t is_lt[16];
  uint8_t slot[16]; /* index into Pixel SPE hevc_spu_recon_hdr_t.ref_ea[] */
  uint8_t nb_refs;
  uint8_t pad[15];
} hevc_ent_rpl_t; /* 112 bytes */

typedef struct hevc_ent_sl {
  uint8_t sl[4][6][64];
  uint8_t sl_dc[2][6];
  uint8_t pad[4];
} hevc_ent_sl_t; /* 1,552 bytes */

typedef struct hevc_ent_wpp_sync {
  volatile uint32_t ctb_done; /* 16-byte isolated flag header in 128B cache line */
  uint32_t pad0[3];
  uint8_t  stat_coeff[4];
  uint8_t  cabac_state[200];
  uint8_t  pad[36];
} __attribute__((aligned(128))) hevc_ent_wpp_sync_t; /* 256 bytes */

/* Per-CTB top-neighbor strip in Main RAM (320 bytes, 16-byte aligned) */
typedef struct hevc_ent_wpp_ctb {
  hevc_ent_mvf_t     mvf[16];  /* 192 B (supports up to 64x64 CTB = 16 min-PUs) */
  hevc_spu_sao_ctb_t sao;      /*  48 B (SAO merge up across WPP rows) */
  uint8_t            ipm[16];  /*  16 B */
  uint8_t            cbf[16];  /*  16 B */
  uint8_t            pcm[16];  /*  16 B */
  int8_t             qp[8];    /*   8 B */
  uint8_t            skip[8];  /*   8 B */
  uint8_t            ctd[8];   /*   8 B */
  uint8_t            pad[8];   /*   8 B -> 320 B total */
} __attribute__((aligned(16))) hevc_ent_wpp_ctb_t;

/* Fixed per-CTB-row top-neighbor strip in Main RAM for multi-SPE WPP sync */
typedef struct hevc_ent_wpp_top {
  hevc_ent_wpp_ctb_t ctb[64];  /* 20,480 B per row (supports up to 64 CTBs/row) */
} __attribute__((aligned(128))) hevc_ent_wpp_top_t;

typedef struct hevc_ent_job {
  uint32_t cmd;
  uint32_t seq;
  uint32_t ent_idx;
  uint32_t ent_count;

  /* Geometry */
  uint32_t width;
  uint32_t height;
  uint32_t ctb_width;
  uint32_t ctb_height;
  uint32_t log2_ctb_size;
  uint32_t log2_min_cb_size;
  uint32_t log2_min_pu_size;
  uint32_t log2_min_tb_size;
  uint32_t min_cb_width;
  uint32_t min_pu_width;
  uint32_t min_pu_height;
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

  /* SPS / PPS flags */
  uint8_t  pcm_enabled;
  uint8_t  log2_min_pcm_cb_size;
  uint8_t  log2_max_pcm_cb_size;
  uint8_t  pcm_bit_depth;
  uint8_t  pcm_bit_depth_chroma;
  uint8_t  pcm_loop_filter_disabled;
  uint8_t  amp_enabled;
  uint8_t  sao_enabled;
  uint8_t  scaling_list_enabled;
  uint8_t  sign_data_hiding_flag;
  uint8_t  transform_skip_enabled_flag;
  uint8_t  transform_skip_rotation_enabled;
  uint8_t  transform_skip_context_enabled;
  uint8_t  implicit_rdpcm_enabled;
  uint8_t  explicit_rdpcm_enabled;
  uint8_t  persistent_rice_adaptation_enabled;
  uint8_t  transquant_bypass_enable_flag;
  uint8_t  cu_qp_delta_enabled_flag;
  uint8_t  diff_cu_qp_delta_depth;
  uint8_t  entropy_coding_sync_enabled_flag;
  uint8_t  weighted_pred_flag;
  uint8_t  weighted_bipred_flag;
  uint8_t  log2_parallel_merge_level;
  uint8_t  cabac_bypass_alignment_enabled_flag;

  int8_t   pps_cb_qp_offset;
  int8_t   pps_cr_qp_offset;
  int8_t   log2_sao_offset_scale_luma;
  int8_t   log2_sao_offset_scale_chroma;
  int8_t   chroma_qp_offset_list_len_minus1;
  int8_t   cb_qp_offset_list[6];
  int8_t   cr_qp_offset_list[6];

  /* Slice Header */
  uint8_t  slice_type;
  uint8_t  cabac_init_flag;
  uint8_t  mvd_l1_zero_flag;
  uint8_t  slice_temporal_mvp_enabled_flag;
  uint8_t  collocated_list;
  uint8_t  collocated_ref_idx;
  uint8_t  max_num_merge_cand;
  uint8_t  slice_sao_flag[3];
  uint8_t  disable_deblocking_filter_flag;
  uint8_t  slice_loop_filter_across_slices_enabled_flag;
  uint8_t  cu_chroma_qp_offset_enabled_flag;
  uint8_t  is_ref_frame; /* 1 => emit 16x16 tab_mvf_col16 for future TMVP */
  int8_t   slice_qp;
  int8_t   slice_cb_qp_offset;
  int8_t   slice_cr_qp_offset;
  int8_t   beta_offset;
  int8_t   tc_offset;
  int8_t   has_colocated_ref;
  uint8_t  diff_cu_chroma_qp_offset_depth;
  uint8_t  pad0;

  int32_t  poc;
  int32_t  col_poc;

  /* Bitstream / WPP entries */
  uint64_t nal_ea;
  uint32_t nal_size;
  uint32_t num_entry_points;
  uint64_t entry_meta_ea;

  /* Output Main-RAM EAs */
  uint64_t rec_ea;
  uint32_t rec_row_stride; /* bytes allocated per CTB row inside rec_ea */
  uint32_t pad1;
  uint64_t ctu_tab_ea;     /* hevc_spu_ctu_entry_t[ctb_width * ctb_height] */
  uint64_t vertical_bs_ea;
  uint64_t horizontal_bs_ea;
  uint64_t qp_y_tab_ea;
  uint64_t is_pcm_ea;
  uint64_t sao_ea;
  uint64_t deblock_ea;

  /* Temporal MV (16x16 grid: width_16 = (width + 15) >> 4 -> ctb_width * 4) */
  uint64_t mv_col16_out_ea;
  uint64_t mv_col16_in_ea;
  uint64_t sl_ea;          /* optional hevc_ent_sl_t when scaling_list_enabled */

  /* Multi-SPE WPP row sync */
  uint64_t wpp_sync_ea;    /* hevc_ent_wpp_sync_t[ctb_height] */
  uint64_t wpp_top_ea;     /* hevc_ent_wpp_top_t[ctb_height] */
  uint64_t wpp_ctr_ea;     /* 128-byte aligned atomic row counter EA (or 0) */

  hevc_ent_rpl_t rpl[2];
  hevc_ent_rpl_t col_rpl[2];
} __attribute__((aligned(128))) hevc_ent_job_t;

typedef struct hevc_ent_pack_job {
  uint32_t       cmd;
  uint32_t       seq;
  uint32_t       pad[30];
  hevc_spu_job_t pack;
} __attribute__((aligned(128))) hevc_ent_pack_job_t;

#endif /* HEVC_ENT_JOB_H */
