/*
 * PlayStation 3 Cell SPU H.265/HEVC Offload Engine - Shared PPU/SPU ABI
 *
 * Copyright (C) 2026 HEVC-PS3 Project
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 */
#ifndef HEVC_SPU_JOB_H
#define HEVC_SPU_JOB_H

#include <stdint.h>

#define HEVC_SPU_MAX_SPES    6
#define HEVC_SPU_EVENT_PORT  14

/* Job commands sent to SPU worker threads */
enum {
  HEVC_SPU_CMD_STOP       = 0,
  HEVC_SPU_CMD_DEBLOCK_V  = 1, /* Vertical deblocking edges across ctb_y_start..ctb_y_end */
  HEVC_SPU_CMD_DEBLOCK_H  = 2, /* Horizontal deblocking edges across ctb_y_start..ctb_y_end */
  HEVC_SPU_CMD_SAO_ROWS   = 3, /* SAO band + edge filter across ctb_y_start..ctb_y_end */
  HEVC_SPU_CMD_PACK_RSX   = 4, /* 10-bit->8-bit dither pack or 8-bit aligned copy to RSX buffer */
  HEVC_SPU_CMD_RECON_ROWS = 5, /* Wavefront CTU recon (MC + Intra + Deq/IDCT/AddRes) */
  HEVC_SPU_CMD_DEBLOCK_VH = 6, /* Fused vertical + horizontal deblocking per CTB row */
};

/* Recon record opcodes (emitted by PPU per CTU in main memory rec_ea) */
enum {
  HEVC_REC_OP_END   = 0,
  HEVC_REC_OP_INTER = 1, /* Inter prediction: L0, L1, or BI (+ optional weighted pred) */
  HEVC_REC_OP_INTRA = 2, /* Intra prediction: Planar, DC, Angular 2..34 */
  HEVC_REC_OP_TU    = 3, /* Residual TU: DC, DST4, IDCT 4..32, TSkip, RDPCM */
  HEVC_REC_OP_PCM   = 4, /* Raw PCM CU samples */
};

enum {
  HEVC_TU_KIND_IDCT_DC   = 0,
  HEVC_TU_KIND_DST4      = 1,
  HEVC_TU_KIND_IDCT      = 2,
  HEVC_TU_KIND_TSKIP     = 3,
  HEVC_TU_KIND_TSKIP_ROT = 4,
  HEVC_TU_KIND_BYPASS    = 5,
  HEVC_TU_KIND_SPARSE    = 6,
};

#define HEVC_REC_MAX_REFS      16
#define HEVC_REC_MAX_SLICE_WP  16

typedef struct hevc_spu_ctu_entry {
  uint32_t off;
  uint32_t bytes;
} hevc_spu_ctu_entry_t;

typedef struct hevc_spu_slice_wp {
  int32_t luma_log2_denom;
  int32_t chroma_log2_denom;
  int16_t luma_weight[2][16];
  int16_t luma_offset[2][16];
  int16_t chroma_weight[2][16][2];
  int16_t chroma_offset[2][16][2];
} __attribute__((aligned(16))) hevc_spu_slice_wp_t;

typedef struct hevc_spu_recon_hdr {
  uint64_t ref_ea[HEVC_REC_MAX_REFS][3];
  int32_t  ref_ls[HEVC_REC_MAX_REFS][3];
  uint32_t num_refs;
  uint32_t num_slices;
  uint32_t intra_smoothing_disabled;
  uint32_t strong_intra_smoothing;
  uint32_t pad[2];
  hevc_spu_slice_wp_t wp[HEVC_REC_MAX_SLICE_WP];
} __attribute__((aligned(128))) hevc_spu_recon_hdr_t;

typedef struct hevc_rec_inter {
  uint8_t  op;        /* HEVC_REC_OP_INTER */
  uint8_t  flags;     /* bit0:L0, bit1:L1, bit2:weight_flag */
  uint8_t  ref0;
  uint8_t  ref1;
  uint8_t  x0;        /* CTB-local luma x (0..63) */
  uint8_t  y0;        /* CTB-local luma y (0..63) */
  uint8_t  w;         /* luma PU width (4..64) */
  uint8_t  h;         /* luma PU height (4..64) */
  int16_t  mv0x;
  int16_t  mv0y;
  int16_t  mv1x;
  int16_t  mv1y;
  uint16_t slice_idx;
  uint8_t  ref_idx0;
  uint8_t  ref_idx1;
} hevc_rec_inter_t;   /* 20 bytes */

typedef struct hevc_rec_intra {
  uint8_t  op;        /* HEVC_REC_OP_INTRA */
  uint8_t  c_idx;     /* 0=Y, 1=Cb, 2=Cr */
  uint8_t  x0;        /* plane-local CTB x (0..63 Y, 0..31 C) */
  uint8_t  y0;        /* plane-local CTB y (0..63 Y, 0..31 C) */
  uint8_t  log2_sz;   /* 2..5 */
  uint8_t  mode;      /* 0..34 */
  uint8_t  cand_mask; /* bit0:left, bit1:up, bit2:up_left, bit3:bottom_left, bit4:up_right */
  uint8_t  pad;
  uint16_t bl_size;   /* available bottom_left pixels (0..2*size) */
  uint16_t tr_size;   /* available top_right pixels (0..2*size) */
} hevc_rec_intra_t;   /* 12 bytes */

typedef struct hevc_rec_tu {
  uint8_t  op;        /* HEVC_REC_OP_TU */
  uint8_t  c_idx;     /* 0, 1, 2 */
  uint8_t  x0;        /* plane-local CTB x */
  uint8_t  y0;        /* plane-local CTB y */
  uint8_t  log2_sz;   /* 2..5 */
  uint8_t  kind;      /* HEVC_TU_KIND_* */
  uint8_t  col_limit; /* idct column limit */
  uint8_t  nz_rows;   /* rows serialized (0 if DC-only) */
  int16_t  dc_val;    /* coeff[0] when kind == IDCT_DC */
  uint8_t  rdpcm_mode;/* 0=none, 1=H, 2=V */
  uint8_t  pad;
} hevc_rec_tu_t;      /* 12 bytes (+ nz_rows * trafo_size * 2 bytes when nz_rows > 0) */

typedef struct hevc_rec_pcm {
  uint8_t  op;        /* HEVC_REC_OP_PCM */
  uint8_t  x0;        /* CTB-local luma x */
  uint8_t  y0;        /* CTB-local luma y */
  uint8_t  log2_cb;   /* 3..5 */
  uint8_t  pad[4];
} hevc_rec_pcm_t;     /* 8 bytes (+ Y + Cb + Cr raw samples * sizeof(pixel), padded to 4B) */

/* SAO types matching FFmpeg enum SAOType */
enum {
  HEVC_SAO_NOT_APPLIED = 0,
  HEVC_SAO_BAND        = 1,
  HEVC_SAO_EDGE        = 2,
  HEVC_SAO_APPLIED     = 3,
};

/* Per-CTB deblocking parameters (4 bytes, Big-Endian on both PPU & SPU) */
typedef struct hevc_spu_deblock_ctb {
  int16_t beta_offset;
  int16_t tc_offset;
} hevc_spu_deblock_ctb_t;

/* Per-CTB SAO & slice/tile boundary parameters (48 bytes, 16-byte aligned) */
typedef struct hevc_spu_sao_ctb {
  int16_t offset_val[3][5];
  uint8_t type_idx[3];
  uint8_t band_position[3];
  uint8_t eo_class[3];
  uint8_t filter_slice_edges;
  int32_t slice_addr;
  int32_t tile_id;
} __attribute__((aligned(16))) hevc_spu_sao_ctb_t;

/*
 * 128-byte cache-line aligned PPU->SPU job descriptor.
 * Both Cell PPU and SPU are Big-Endian; all pointers are 64-bit effective addresses.
 */
typedef struct hevc_spu_job {
  uint32_t seq;
  uint32_t cmd;

  /* Frame geometry */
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
  uint32_t pixel_shift;       /* 0 = 8-bit, 1 = 10-bit */
  uint32_t chroma_format_idc; /* 0 = mono, 1 = 4:2:0 */

  /* Filter control flags */
  uint32_t pcmf;              /* pcm_loop_filter_disabled || transquant_bypass */
  uint32_t tiles_enabled;
  uint32_t loop_filter_across_tiles;
  int32_t  cb_qp_offset;
  int32_t  cr_qp_offset;
  uint32_t sao_enabled;

  /* Stripe range for this SPE */
  uint32_t ctb_y_start;
  uint32_t ctb_y_end;

  /* Source / in-place frame planes (main memory, Big-Endian) */
  uint64_t data_ea[3];
  int32_t  linesize[3];

  /* Destination planes for HEVC_SPU_CMD_PACK_RSX */
  uint64_t dst_ea[3];
  int32_t  dst_pitch[3];
  uint32_t row_start;
  uint32_t row_end;

  /* Metadata buffers in main memory */
  uint64_t vertical_bs_ea;
  uint64_t horizontal_bs_ea;
  uint64_t qp_y_tab_ea;
  uint64_t is_pcm_ea;
  uint64_t deblock_ea;        /* hevc_spu_deblock_ctb_t[ctb_count] */
  uint64_t sao_ea;            /* hevc_spu_sao_ctb_t[ctb_count] */
  uint64_t sao_hborder_ea[3]; /* 2 * ctb_height lines of width_p pixels (pre-SAO) */

  /* Recon buffers for HEVC_SPU_CMD_RECON_ROWS */
  uint64_t recon_hdr_ea;      /* hevc_spu_recon_hdr_t * */
  uint64_t rec_ea;            /* base of serialized CTU record stream */
  uint64_t ctu_tab_ea;        /* hevc_spu_ctu_entry_t[ctb_width * ctb_height] */
  uint64_t row_prog_ea;       /* ctb_height * 128-byte progress cache lines */
  uint32_t ctb_y_step;        /* wavefront step (= active SPE count) */
  uint32_t status;
  uint32_t ticks;
  uint32_t pad[5];
} __attribute__((aligned(128))) hevc_spu_job_t;

#define HEVC_SPU_ANSWER(seq, status) ((((seq) & 0xFFFFu) << 8) | ((status) & 0xFFu))

#endif /* HEVC_SPU_JOB_H */
