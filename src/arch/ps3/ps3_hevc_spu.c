/*
 * PlayStation 3 Cell SPU HEVC Offload Pool Manager (PPU Side)
 *
 * Manages a group of up to 6 PSL1GHT SPU worker threads running the embedded
 * `spu_hevc` binary, orchestrating parallel CTB-row Deblocking (V -> H), SAO
 * filtering (with pre-SAO horizontal border snapshots), and 10-bit->8-bit
 * Bayer ordered-dithered packing into mapped RSX main-memory surfaces.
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
#include <stdlib.h>
#include <string.h>
#include <malloc.h>

#include <sys/spu.h>
#include <sys/event_queue.h>

#include "main.h"
#include "ps3_hevc_spu.h"

#define HEVC_SPU_GROUP_PRIO 100
#define HEVC_ENT_MAX_SPES   3

extern const unsigned char spu_hevc_elf[];
extern const unsigned int  spu_hevc_elf_size;
extern const unsigned char spu_hevc_ent_elf[];
extern const unsigned int  spu_hevc_ent_elf_size;

struct ps3_hevc_spu_pool {
  int max_spes;
  int num_spes;
  int started;

  sysSpuImage        image;
  int                image_loaded;
  sys_event_queue_t  event_q;
  int                event_q_created;
  sys_spu_group_t    group;
  int                group_created;
  sys_spu_thread_t   threads[HEVC_SPU_MAX_SPES];
  int                thread_init[HEVC_SPU_MAX_SPES];
  int                thread_conn[HEVC_SPU_MAX_SPES];

  int                num_ent;
  int                ent_started;
  sysSpuImage        ent_image;
  int                ent_image_loaded;
  sys_event_queue_t  ent_q;
  int                ent_q_created;
  sys_spu_group_t    ent_group;
  int                ent_group_created;
  sys_spu_thread_t   ent_threads[HEVC_ENT_MAX_SPES];
  int                ent_thread_init[HEVC_ENT_MAX_SPES];
  int                ent_thread_conn[HEVC_ENT_MAX_SPES];
  hts_mutex_t        ent_lock;
  int                ent_lock_init;

  uint32_t           seq;
  uint32_t           ent_seq;
  uint64_t           total_ticks;
  uint64_t           ent_ticks;
  uint64_t           flt_db_us;
  uint64_t           flt_hb_us;
  uint64_t           flt_sao_us;

  /* Cache-line isolated job descriptors for each SPE */
  hevc_spu_job_t    *jobs;
  hevc_ent_job_t    *ent_jobs;
  hevc_ent_job_t    *ent_pack_jobs;

  hevc_ent_entry_t      *ent_entries_buf;
  size_t                 ent_entries_cap;
  hevc_ent_sl_t         *ent_sl_buf;
  hevc_ent_wpp_sync_t   *wpp_sync_buf;
  size_t                 wpp_sync_cap;
  hevc_ent_wpp_top_t    *wpp_top_buf;
  size_t                 wpp_top_cap;

  /* PPU-owned 16-byte aligned scratch buffers read by SPEs via MFC DMA */
  hevc_spu_deblock_ctb_t *deblock_buf;
  size_t                  deblock_cap;

  hevc_spu_sao_ctb_t     *sao_buf;
  size_t                  sao_cap;

  uint8_t                *hborder_buf[3];
  size_t                  hborder_cap[3];

  uint32_t               *row_prog_buf;
  size_t                  row_prog_cap;

  uint32_t               *filter_ctr_buf;
  size_t                  filter_ctr_cap;
};

static inline uint64_t ptr_to_ea(const void *p)
{
  return (uint64_t)(uintptr_t)p;
}

static int ensure_aligned_buf(void **ptr, size_t *cap, size_t needed)
{
  if (*cap >= needed && *ptr != NULL)
    return 0;

  void *nb = memalign(128, needed);
  if (nb == NULL)
    return -1;

  free(*ptr);
  *ptr = nb;
  *cap = needed;
  return 0;
}

static void stop_spu_groups(ps3_hevc_spu_pool_t *pool)
{
  if (pool->ent_started) {
    for (int i = 0; i < HEVC_ENT_MAX_SPES; i++) {
      if (pool->ent_thread_init[i]) {
        sysSpuThreadWriteMb(pool->ent_threads[i], 0);
        sysSpuThreadWriteMb(pool->ent_threads[i], 0);
      }
    }
    u32 cause = 0, status = 0;
    sysSpuThreadGroupJoin(pool->ent_group, &cause, &status);
    pool->ent_started = 0;
  }

  for (int i = 0; i < HEVC_ENT_MAX_SPES; i++) {
    if (pool->ent_thread_conn[i]) {
      sysSpuThreadDisconnectEvent(pool->ent_threads[i], SPU_THREAD_EVENT_USER, HEVC_ENT_EVENT_PORT);
      pool->ent_thread_conn[i] = 0;
    }
    pool->ent_thread_init[i] = 0;
  }

  if (pool->ent_group_created) {
    sysSpuThreadGroupDestroy(pool->ent_group);
    pool->ent_group_created = 0;
  }
  pool->num_ent = 0;

  if (pool->started) {
    for (int i = 0; i < pool->num_spes; i++) {
      if (pool->thread_init[i]) {
        sysSpuThreadWriteMb(pool->threads[i], 0);
        sysSpuThreadWriteMb(pool->threads[i], 0);
      }
    }
    u32 cause = 0, status = 0;
    sysSpuThreadGroupJoin(pool->group, &cause, &status);
    pool->started = 0;
  }

  for (int i = 0; i < HEVC_SPU_MAX_SPES; i++) {
    if (pool->thread_conn[i]) {
      sysSpuThreadDisconnectEvent(pool->threads[i], SPU_THREAD_EVENT_USER, HEVC_SPU_EVENT_PORT);
      pool->thread_conn[i] = 0;
    }
    pool->thread_init[i] = 0;
  }

  if (pool->group_created) {
    sysSpuThreadGroupDestroy(pool->group);
    pool->group_created = 0;
  }
  pool->num_spes = 0;
}

static int start_spu_groups(ps3_hevc_spu_pool_t *pool, int want_ent)
{
  if (want_ent > HEVC_ENT_MAX_SPES) want_ent = HEVC_ENT_MAX_SPES;
  if (!pool->ent_image_loaded || !pool->ent_q_created) want_ent = 0;

  if (want_ent > 0) {
    static const char ent_grp_name[] = "hevc_ent";
    sysSpuThreadGroupAttribute ent_attr;
    memset(&ent_attr, 0, sizeof(ent_attr));
    ent_attr.nsize = sizeof(ent_grp_name);
    ent_attr.name  = ent_grp_name;
    ent_attr.type  = SPU_THREAD_GROUP_TYPE_NORMAL;
    while (want_ent >= 1) {
      if (sysSpuThreadGroupCreate(&pool->ent_group, (u32)want_ent, HEVC_SPU_GROUP_PRIO, &ent_attr) == 0) {
        pool->ent_group_created = 1;
        break;
      }
      want_ent--;
    }
    if (!pool->ent_group_created)
      want_ent = 0;
  }

  static const char grp_name[] = "hevc_spu";
  sysSpuThreadGroupAttribute grp_attr;
  memset(&grp_attr, 0, sizeof(grp_attr));
  grp_attr.nsize = sizeof(grp_name);
  grp_attr.name  = grp_name;
  grp_attr.type  = SPU_THREAD_GROUP_TYPE_NORMAL;

  int n_spes = pool->max_spes - want_ent;
  while (n_spes >= 1) {
    if (sysSpuThreadGroupCreate(&pool->group, (u32)n_spes, HEVC_SPU_GROUP_PRIO, &grp_attr) == 0) {
      pool->group_created = 1;
      break;
    }
    n_spes--;
  }
  if (!pool->group_created && want_ent > 0) {
    sysSpuThreadGroupDestroy(pool->ent_group);
    pool->ent_group_created = 0;
    want_ent = 0;
    n_spes = pool->max_spes;
    while (n_spes >= 1) {
      if (sysSpuThreadGroupCreate(&pool->group, (u32)n_spes, HEVC_SPU_GROUP_PRIO, &grp_attr) == 0) {
        pool->group_created = 1;
        break;
      }
      n_spes--;
    }
  }
  if (!pool->group_created) {
    TRACE(TRACE_ERROR, "PS3_HEVC", "sysSpuThreadGroupCreate failed");
    return -1;
  }

  pool->num_spes = n_spes;
  pool->num_ent  = want_ent;

  for (int i = 0; i < n_spes; i++) {
    static const char *const thr_names[HEVC_SPU_MAX_SPES] = {
      "hevc_s0", "hevc_s1", "hevc_s2", "hevc_s3", "hevc_s4", "hevc_s5"
    };
    sysSpuThreadAttribute thr_attr;
    sysSpuThreadArgument  thr_arg;
    memset(&thr_attr, 0, sizeof(thr_attr));
    memset(&thr_arg, 0, sizeof(thr_arg));
    thr_attr.name   = thr_names[i];
    thr_attr.nsize  = 8;
    thr_attr.option = SPU_THREAD_ATTR_DEC_SYNC_TB_ENABLE;

    if (sysSpuThreadInitialize(&pool->threads[i], pool->group, (u32)i,
                               &pool->image, &thr_attr, &thr_arg) != 0 ||
        sysSpuThreadConnectEvent(pool->threads[i], pool->event_q,
                                 SPU_THREAD_EVENT_USER, HEVC_SPU_EVENT_PORT) != 0) {
      TRACE(TRACE_ERROR, "PS3_HEVC", "Pixel SPU thread init/connect(%d) failed", i);
      stop_spu_groups(pool);
      return -1;
    }
    pool->thread_init[i] = 1;
    pool->thread_conn[i] = 1;
  }

  if (sysSpuThreadGroupStart(pool->group) != 0) {
    TRACE(TRACE_ERROR, "PS3_HEVC", "sysSpuThreadGroupStart failed");
    stop_spu_groups(pool);
    return -1;
  }
  pool->started = 1;

  if (pool->num_ent > 0) {
    for (int i = 0; i < pool->num_ent; i++) {
      static const char *const ent_names[HEVC_ENT_MAX_SPES] = { "hevc_e0", "hevc_e1", "hevc_e2" };
      sysSpuThreadAttribute thr_attr;
      sysSpuThreadArgument  thr_arg;
      memset(&thr_attr, 0, sizeof(thr_attr));
      memset(&thr_arg, 0, sizeof(thr_arg));
      thr_attr.name   = ent_names[i];
      thr_attr.nsize  = 8;
      thr_attr.option = SPU_THREAD_ATTR_DEC_SYNC_TB_ENABLE;

      if (sysSpuThreadInitialize(&pool->ent_threads[i], pool->ent_group, (u32)i,
                                 &pool->ent_image, &thr_attr, &thr_arg) != 0 ||
          sysSpuThreadConnectEvent(pool->ent_threads[i], pool->ent_q,
                                   SPU_THREAD_EVENT_USER, HEVC_ENT_EVENT_PORT) != 0) {
        TRACE(TRACE_ERROR, "PS3_HEVC", "Entropy SPU thread init/connect(%d) failed; disabling SPE entropy", i);
        pool->num_ent = 0;
        break;
      }
      pool->ent_thread_init[i] = 1;
      pool->ent_thread_conn[i] = 1;
    }
    if (pool->num_ent > 0) {
      if (sysSpuThreadGroupStart(pool->ent_group) != 0) {
        TRACE(TRACE_ERROR, "PS3_HEVC", "sysSpuThreadGroupStart(ent) failed; disabling SPE entropy");
        pool->num_ent = 0;
      } else {
        pool->ent_started = 1;
      }
    }
  }
  return 0;
}

ps3_hevc_spu_pool_t *ps3_hevc_spu_create(int max_spes)
{
  if (max_spes <= 0 || max_spes > HEVC_SPU_MAX_SPES)
    max_spes = HEVC_SPU_MAX_SPES;

  /* Ignore already-initialized errors if another subsystem initialized SPUs */
  sysSpuInitialize(HEVC_SPU_MAX_SPES, 0);

  ps3_hevc_spu_pool_t *pool = calloc(1, sizeof(*pool));
  if (pool == NULL)
    return NULL;
  hts_mutex_init(&pool->ent_lock);
  pool->ent_lock_init = 1;

  pool->jobs = memalign(128, (size_t)HEVC_SPU_MAX_SPES * sizeof(hevc_spu_job_t));
  pool->ent_jobs = memalign(128, (size_t)HEVC_ENT_MAX_SPES * sizeof(hevc_ent_job_t));
  pool->ent_pack_jobs = memalign(128, (size_t)HEVC_ENT_MAX_SPES * sizeof(hevc_ent_job_t));
  pool->ent_sl_buf = memalign(128, sizeof(hevc_ent_sl_t));
  if (pool->jobs == NULL || pool->ent_jobs == NULL || pool->ent_pack_jobs == NULL || pool->ent_sl_buf == NULL) {
    free(pool->ent_sl_buf);
    free(pool->ent_pack_jobs);
    free(pool->ent_jobs);
    free(pool->jobs);
    free(pool);
    return NULL;
  }
  memset(pool->jobs, 0, (size_t)HEVC_SPU_MAX_SPES * sizeof(hevc_spu_job_t));
  memset(pool->ent_jobs, 0, (size_t)HEVC_ENT_MAX_SPES * sizeof(hevc_ent_job_t));
  memset(pool->ent_pack_jobs, 0, (size_t)HEVC_ENT_MAX_SPES * sizeof(hevc_ent_job_t));
  memset(pool->ent_sl_buf, 0, sizeof(hevc_ent_sl_t));
  pool->max_spes = max_spes;

  if (sysSpuImageImport(&pool->image, spu_hevc_elf, SPU_IMAGE_TYPE_USER) != 0) {
    TRACE(TRACE_ERROR, "PS3_HEVC", "sysSpuImageImport failed (%u bytes)", spu_hevc_elf_size);
    ps3_hevc_spu_destroy(pool);
    return NULL;
  }
  pool->image_loaded = 1;

  if (sysSpuImageImport(&pool->ent_image, spu_hevc_ent_elf, SPU_IMAGE_TYPE_USER) == 0) {
    pool->ent_image_loaded = 1;
  } else {
    TRACE(TRACE_ERROR, "PS3_HEVC", "sysSpuImageImport(ent) failed (%u bytes); PPU entropy fallback", spu_hevc_ent_elf_size);
  }

  sys_event_queue_attr_t q_attr;
  memset(&q_attr, 0, sizeof(q_attr));
  q_attr.attr_protocol = SYS_EVENT_QUEUE_FIFO;
  q_attr.type          = SYS_EVENT_QUEUE_PPU;
  memcpy(q_attr.name, "hvspuq", 7);

  if (sysEventQueueCreate(&pool->event_q, &q_attr, SYS_EVENT_QUEUE_KEY_LOCAL, 32) != 0) {
    TRACE(TRACE_ERROR, "PS3_HEVC", "sysEventQueueCreate failed");
    ps3_hevc_spu_destroy(pool);
    return NULL;
  }
  pool->event_q_created = 1;

  int want_ent = 0;
  if (pool->ent_image_loaded) {
    if (max_spes >= 6)      want_ent = 2;
    else if (max_spes >= 4) want_ent = 1;
  }
  if (want_ent > 0) {
    memcpy(q_attr.name, "hventq", 7);
    if (sysEventQueueCreate(&pool->ent_q, &q_attr, SYS_EVENT_QUEUE_KEY_LOCAL, 32) == 0)
      pool->ent_q_created = 1;
    else
      want_ent = 0;
  }

  if (start_spu_groups(pool, want_ent) != 0) {
    ps3_hevc_spu_destroy(pool);
    return NULL;
  }

  TRACE(TRACE_INFO, "PS3_HEVC", "Initialized %d Pixel SPE + %d Entropy SPE workers for H.265 offload",
        pool->num_spes, pool->num_ent);
  return pool;
}

int ps3_hevc_spu_set_split(ps3_hevc_spu_pool_t *pool, int want_ent)
{
  if (pool == NULL || !pool->ent_image_loaded || !pool->ent_q_created || pool->max_spes < 6)
    return -1;
  if (want_ent < 1) want_ent = 1;
  if (want_ent > HEVC_ENT_MAX_SPES) want_ent = HEVC_ENT_MAX_SPES;
  if (want_ent == pool->num_ent)
    return 0;

  int old_pix = pool->num_spes;
  int old_ent = pool->num_ent;
  stop_spu_groups(pool);
  if (start_spu_groups(pool, want_ent) != 0) {
    start_spu_groups(pool, 2);
    return -1;
  }
  TRACE(TRACE_INFO, "PS3_HEVC", "[SPLIT] %d+%d -> %d+%d (Pixel+Entropy SPEs)",
        old_pix, old_ent, pool->num_spes, pool->num_ent);
  return 0;
}

void ps3_hevc_spu_destroy(ps3_hevc_spu_pool_t *pool)
{
  if (pool == NULL)
    return;

  stop_spu_groups(pool);

  if (pool->ent_q_created)
    sysEventQueueDestroy(pool->ent_q, SYS_EVENT_QUEUE_FORCE_DESTROY);

  if (pool->ent_image_loaded)
    sysSpuImageClose(&pool->ent_image);

  if (pool->event_q_created)
    sysEventQueueDestroy(pool->event_q, SYS_EVENT_QUEUE_FORCE_DESTROY);

  if (pool->image_loaded)
    sysSpuImageClose(&pool->image);

  if (pool->ent_lock_init)
    hts_mutex_destroy(&pool->ent_lock);

  free(pool->deblock_buf);
  free(pool->sao_buf);
  for (int c = 0; c < 3; c++)
    free(pool->hborder_buf[c]);
  free(pool->row_prog_buf);
  free(pool->filter_ctr_buf);
  free(pool->ent_entries_buf);
  free(pool->ent_sl_buf);
  free(pool->wpp_sync_buf);
  free(pool->wpp_top_buf);
  free(pool->ent_pack_jobs);
  free(pool->ent_jobs);
  free(pool->jobs);
  free(pool);
}

int ps3_hevc_spu_active_count(const ps3_hevc_spu_pool_t *pool)
{
  return pool ? (pool->num_spes + pool->num_ent) : 0;
}

int ps3_hevc_spu_ent_count(const ps3_hevc_spu_pool_t *pool)
{
  return (pool && pool->ent_started) ? pool->num_ent : 0;
}

uint64_t ps3_hevc_spu_get_total_ticks(const ps3_hevc_spu_pool_t *pool)
{
  return pool ? pool->total_ticks : 0;
}

uint64_t ps3_hevc_spu_get_ent_ticks(const ps3_hevc_spu_pool_t *pool)
{
  return pool ? pool->ent_ticks : 0;
}

static void dispatch_and_wait(ps3_hevc_spu_pool_t *pool, int count)
{
  if (count <= 0)
    return;

  __asm__ volatile("sync" ::: "memory");

  for (int i = 0; i < count; i++) {
    uint64_t ea = ptr_to_ea(&pool->jobs[i]);
    sysSpuThreadWriteMb(pool->threads[i], (u32)(ea >> 32));
    sysSpuThreadWriteMb(pool->threads[i], (u32)(ea & 0xFFFFFFFFu));
  }

  for (int i = 0; i < count; i++) {
    sys_event_t ev;
    s32 rc = sysEventQueueReceive(pool->event_q, &ev, 5000000ULL);
    if (rc == 0) {
      pool->total_ticks += (uint32_t)ev.data_3;
    } else {
      TRACE(TRACE_ERROR, "PS3_HEVC", "Pixel SPU event timeout/err=%d (%d/%d cmd=%u)",
            (int)rc, i, count, (unsigned)pool->jobs[0].cmd);
      break;
    }
  }

  __asm__ volatile("sync" ::: "memory");
}

static void fill_common_job(hevc_spu_job_t *j, const ps3_hevc_spu_frame_desc_t *d,
                            uint32_t seq, uint32_t cmd)
{
  memset(j, 0, sizeof(*j));
  j->seq                      = seq;
  j->cmd                      = cmd;
  j->width                    = d->width;
  j->height                   = d->height;
  j->ctb_width                = d->ctb_width;
  j->ctb_height               = d->ctb_height;
  j->log2_ctb_size            = d->log2_ctb_size;
  j->log2_min_cb_size         = d->log2_min_cb_size;
  j->log2_min_pu_size         = d->log2_min_pu_size;
  j->min_cb_width             = d->min_cb_width;
  j->min_pu_width             = d->min_pu_width;
  j->min_pu_height            = d->min_pu_height;
  j->bs_width                 = d->bs_width;
  j->bit_depth                = d->bit_depth;
  j->pixel_shift              = d->pixel_shift;
  j->chroma_format_idc        = d->chroma_format_idc;
  j->pcmf                     = d->pcmf;
  j->tiles_enabled            = d->tiles_enabled;
  j->loop_filter_across_tiles = d->loop_filter_across_tiles;
  j->cb_qp_offset             = d->cb_qp_offset;
  j->cr_qp_offset             = d->cr_qp_offset;
  j->sao_enabled              = d->do_sao;

  for (int c = 0; c < 3; c++) {
    j->data_ea[c]  = d->data[c] ? ptr_to_ea(d->data[c]) : 0ULL;
    j->linesize[c] = d->linesize[c];
  }

  j->vertical_bs_ea   = ptr_to_ea(d->vertical_bs);
  j->horizontal_bs_ea = ptr_to_ea(d->horizontal_bs);
  j->qp_y_tab_ea      = ptr_to_ea(d->qp_y_tab);
  j->is_pcm_ea        = ptr_to_ea(d->is_pcm);
}

static void snapshot_sao_hborders(ps3_hevc_spu_pool_t *pool,
                                  const ps3_hevc_spu_frame_desc_t *d)
{
  const int ctb_size = 1 << d->log2_ctb_size;
  const int ctb_w    = (int)d->ctb_width;
  const int ctb_h    = (int)d->ctb_height;
  const int num_comp = d->chroma_format_idc ? 3 : 1;

  for (int c = 0; c < num_comp; c++) {
    const int sh_h     = c ? 1 : 0;
    const int sh_v     = c ? 1 : 0;
    const int width_p  = (int)(d->width >> sh_h);
    const int height_p = (int)(d->height >> sh_v);
    const int ctb_h_p  = ctb_size >> sh_v;
    const size_t row_bytes = (size_t)width_p << d->pixel_shift;
    const size_t needed    = (size_t)(2 * ctb_h) * row_bytes + 64;

    if (ensure_aligned_buf((void **)&pool->hborder_buf[c], &pool->hborder_cap[c], needed) != 0)
      return;

    const uint8_t *plane  = d->data[c];
    const int32_t  stride = d->linesize[c];
    uint8_t       *hb     = pool->hborder_buf[c];

    for (int ry = 0; ry < ctb_h; ry++) {
      /* Skip rows where no CTU uses non-zero Edge SAO on this component */
      int row_needs_edge = 0;
      const hevc_spu_sao_ctb_t *srow = d->sao_ctbs + (size_t)ry * (size_t)ctb_w;
      for (int rx = 0; rx < ctb_w; rx++) {
        const hevc_spu_sao_ctb_t *cs = &srow[rx];
        if (cs->type_idx[c] == HEVC_SAO_EDGE &&
            (cs->offset_val[c][0] | cs->offset_val[c][1] |
             cs->offset_val[c][2] | cs->offset_val[c][3] |
             cs->offset_val[c][4]) != 0) {
          row_needs_edge = 1;
          break;
        }
      }
      if (!row_needs_edge)
        continue;
      const int y_p = ry * ctb_h_p;
      if (ry > 0 && y_p - 1 < height_p) {
        memcpy(hb + (size_t)(2 * ry) * row_bytes,
               plane + (ptrdiff_t)(y_p - 1) * stride, row_bytes);
      }
      if (ry + 1 < ctb_h && y_p + ctb_h_p < height_p) {
        memcpy(hb + (size_t)(2 * ry + 1) * row_bytes,
               plane + (ptrdiff_t)(y_p + ctb_h_p) * stride, row_bytes);
      }
    }
  }
}

void ps3_hevc_spu_filter_frame(ps3_hevc_spu_pool_t *pool,
                               const ps3_hevc_spu_frame_desc_t *d)
{
  if (pool == NULL || !pool->started || d == NULL || d->ctb_height == 0)
    return;

  const uint32_t ctb_total = d->ctb_width * d->ctb_height;
  int n_spes = pool->num_spes;
  if ((uint32_t)n_spes > d->ctb_height)
    n_spes = (int)d->ctb_height;

  int ctr_s_ready = 0;
  /* 1. Parallel Vertical -> Horizontal Deblocking across up to 6 SPEs */
  if (d->do_deblock && d->deblock_ctbs != NULL) {
    size_t db_bytes = (size_t)ctb_total * sizeof(hevc_spu_deblock_ctb_t);
    uint64_t db_ea = 0ULL;
    if ((((uintptr_t)d->deblock_ctbs) & 15u) == 0u) {
      db_ea = ptr_to_ea(d->deblock_ctbs);
    } else if (ensure_aligned_buf((void **)&pool->deblock_buf, &pool->deblock_cap, db_bytes + 64) == 0) {
      memcpy(pool->deblock_buf, d->deblock_ctbs, db_bytes);
      db_ea = ptr_to_ea(pool->deblock_buf);
    }
    if (db_ea != 0ULL &&
        ensure_aligned_buf((void **)&pool->filter_ctr_buf, &pool->filter_ctr_cap, 3u * 128u) == 0) {
      memset(pool->filter_ctr_buf, 0, 3u * 128u);
      __asm__ volatile("dcbf 0,%0" :: "r"(pool->filter_ctr_buf) : "memory");
      __asm__ volatile("dcbf 0,%0" :: "r"((uint8_t *)pool->filter_ctr_buf + 128) : "memory");
      __asm__ volatile("dcbf 0,%0" :: "r"((uint8_t *)pool->filter_ctr_buf + 256) : "memory");
      ctr_s_ready = 1;
      uint64_t ctr_v_ea = ptr_to_ea(pool->filter_ctr_buf);

      /* r53: FFmpeg sets bs_width = (width >> 2) + 1 (481 for 1920px). */
      if (d->log2_ctb_size <= 6u && d->bs_width <= 481u && d->min_cb_width <= 240u &&
          d->log2_min_cb_size >= 3u) {
        /* Fused vertical+horizontal deblocking: one pass, one barrier */
        int64_t db_t0 = arch_get_ts();
        uint32_t seq_vh = ++pool->seq;
        for (int i = 0; i < n_spes; i++) {
          hevc_spu_job_t *j = &pool->jobs[i];
          fill_common_job(j, d, seq_vh, HEVC_SPU_CMD_DEBLOCK_VH);
          j->deblock_ea  = db_ea;
          j->ctb_y_start = ((uint32_t)i * d->ctb_height) / (uint32_t)n_spes;
          j->ctb_y_end   = ((uint32_t)(i + 1) * d->ctb_height) / (uint32_t)n_spes;
          j->pad[2]      = (uint32_t)(ctr_v_ea & 0xFFFFFFFFULL);
          j->pad[3]      = (uint32_t)(ctr_v_ea >> 32);
        }
        dispatch_and_wait(pool, n_spes);
        pool->flt_db_us += (uint64_t)(arch_get_ts() - db_t0);
      }
    }
  }

  /* 2. Parallel Sample Adaptive Offset (SAO) across up to 6 SPEs */
  if (d->do_sao && d->sao_ctbs != NULL) {
    size_t sao_bytes = (size_t)ctb_total * sizeof(hevc_spu_sao_ctb_t);
    uint64_t sao_ea = 0ULL;
    if ((((uintptr_t)d->sao_ctbs) & 15u) == 0u) {
      sao_ea = ptr_to_ea(d->sao_ctbs);
    } else if (ensure_aligned_buf((void **)&pool->sao_buf, &pool->sao_cap, sao_bytes + 64) == 0) {
      memcpy(pool->sao_buf, d->sao_ctbs, sao_bytes);
      sao_ea = ptr_to_ea(pool->sao_buf);
    }
    if (sao_ea != 0ULL &&
        ensure_aligned_buf((void **)&pool->filter_ctr_buf, &pool->filter_ctr_cap, 3u * 128u) == 0) {
      int64_t hb_t0 = arch_get_ts();
      snapshot_sao_hborders(pool, d);
      int64_t hb_t1 = arch_get_ts();
      pool->flt_hb_us += (uint64_t)(hb_t1 - hb_t0);
      uint8_t *ctr_s_ptr = (uint8_t *)pool->filter_ctr_buf + 256;
      if (!ctr_s_ready) {
        memset(ctr_s_ptr, 0, 128);
        __asm__ volatile("dcbf 0,%0" :: "r"(ctr_s_ptr) : "memory");
      }
      uint64_t ctr_s_ea = ptr_to_ea(ctr_s_ptr);

      uint32_t seq_s = ++pool->seq;
      for (int i = 0; i < n_spes; i++) {
        hevc_spu_job_t *j = &pool->jobs[i];
        fill_common_job(j, d, seq_s, HEVC_SPU_CMD_SAO_ROWS);
        j->sao_ea      = sao_ea;
        j->ctb_y_start = ((uint32_t)i * d->ctb_height) / (uint32_t)n_spes;
        j->ctb_y_end   = ((uint32_t)(i + 1) * d->ctb_height) / (uint32_t)n_spes;
        j->pad[2]      = (uint32_t)(ctr_s_ea & 0xFFFFFFFFULL);
        j->pad[3]      = (uint32_t)(ctr_s_ea >> 32);
        for (int c = 0; c < 3; c++)
          j->sao_hborder_ea[c] = ptr_to_ea(pool->hborder_buf[c]);
      }

      /* Dynamic 6-SPE SAO work-stealing: if the 2 Entropy SPEs are idle, let
       * them pull rows from the exact same atomic counter ctr_s_ea. */
      int n_ent_sao = 0;
      if (pool->ent_started && pool->num_ent > 0 && pool->ent_pack_jobs != NULL &&
          hts_mutex_trylock(&pool->ent_lock) == 0) {
        n_ent_sao = pool->num_ent;
        uint32_t eseq = ++pool->ent_seq;
        for (int i = 0; i < n_ent_sao; i++) {
          hevc_ent_pack_job_t *pj = (hevc_ent_pack_job_t *)(void *)&pool->ent_pack_jobs[i];
          memset(&pool->ent_pack_jobs[i], 0, sizeof(hevc_ent_job_t));
          pj->cmd  = HEVC_ENT_CMD_SAO_ROWS;
          pj->seq  = eseq;
          pj->pack = pool->jobs[0];
        }
      }

      if (n_ent_sao > 0) {
        __asm__ volatile("sync" ::: "memory");
        for (int i = 0; i < n_spes; i++) {
          uint64_t ea = ptr_to_ea(&pool->jobs[i]);
          sysSpuThreadWriteMb(pool->threads[i], (u32)(ea >> 32));
          sysSpuThreadWriteMb(pool->threads[i], (u32)(ea & 0xFFFFFFFFu));
        }
        for (int i = 0; i < n_ent_sao; i++) {
          uint64_t ea = ptr_to_ea(&pool->ent_pack_jobs[i]);
          sysSpuThreadWriteMb(pool->ent_threads[i], (u32)(ea >> 32));
          sysSpuThreadWriteMb(pool->ent_threads[i], (u32)(ea & 0xFFFFFFFFu));
        }
        for (int i = 0; i < n_spes; i++) {
          sys_event_t ev;
          if (sysEventQueueReceive(pool->event_q, &ev, 0) == 0)
            pool->total_ticks += (uint32_t)ev.data_3;
        }
        for (int i = 0; i < n_ent_sao; i++) {
          sys_event_t ev;
          if (sysEventQueueReceive(pool->ent_q, &ev, 5000000ULL) != 0)
            break;
        }
        __asm__ volatile("sync" ::: "memory");
        hts_mutex_unlock(&pool->ent_lock);
      } else {
        dispatch_and_wait(pool, n_spes);
      }
      pool->flt_sao_us += (uint64_t)(arch_get_ts() - hb_t1);
    }
  }
}

static void pack_rsx_ppu_fallback(uint32_t width, uint32_t height,
                                  uint32_t bit_depth, uint32_t chroma_format_idc,
                                  uint8_t *const src_data[3], const int32_t src_linesize[3],
                                  uint8_t *const dst_data[3], const int32_t dst_pitch[3])
{
  const int planes = chroma_format_idc ? 3 : 1;
  const int pshift = (bit_depth > 8u) ? 1 : 0;
  const int rshift = pshift ? (int)(bit_depth - 8u) : 0;
  for (int c = 0; c < planes; c++) {
    if (!src_data[c] || !dst_data[c])
      continue;
    const uint32_t w = c ? (width >> 1) : width;
    const uint32_t h = c ? ((height + 1u) >> 1) : height;
    for (uint32_t y = 0; y < h; y++) {
      uint8_t *dp = dst_data[c] + (ptrdiff_t)y * dst_pitch[c];
      if (!pshift) {
        memcpy(dp, src_data[c] + (ptrdiff_t)y * src_linesize[c], w);
      } else {
        const uint16_t *sp = (const uint16_t *)(const void *)(src_data[c] + (ptrdiff_t)y * src_linesize[c]);
        for (uint32_t x = 0; x < w; x++) {
          int v = (int)sp[x] >> rshift;
          dp[x] = (uint8_t)(v > 255 ? 255 : v);
        }
      }
    }
  }
}

void ps3_hevc_spu_pack_rsx(ps3_hevc_spu_pool_t *pool,
                           uint32_t width, uint32_t height,
                           uint32_t bit_depth, uint32_t chroma_format_idc,
                           uint8_t *const src_data[3], const int32_t src_linesize[3],
                           uint8_t *const dst_data[3], const int32_t dst_pitch[3])
{
  ps3_hevc_spu_pack_rsx_ent(pool, width, height, bit_depth, chroma_format_idc,
                            src_data, src_linesize, dst_data, dst_pitch);
}

void ps3_hevc_spu_pack_rsx_ent(ps3_hevc_spu_pool_t *pool,
                               uint32_t width, uint32_t height,
                               uint32_t bit_depth, uint32_t chroma_format_idc,
                               uint8_t *const src_data[3], const int32_t src_linesize[3],
                               uint8_t *const dst_data[3], const int32_t dst_pitch[3])
{
  if (pool == NULL || height == 0)
    return;
  if (!pool->ent_started || pool->num_ent <= 0 || pool->ent_pack_jobs == NULL) {
    pack_rsx_ppu_fallback(width, height, bit_depth, chroma_format_idc,
                          src_data, src_linesize, dst_data, dst_pitch);
    return;
  }

  uint32_t pairs = height >> 1;
  int n_ent = pool->num_ent;
  if (pairs == 0)
    n_ent = 1;
  else if ((uint32_t)n_ent > pairs)
    n_ent = (int)pairs;

  hts_mutex_lock(&pool->ent_lock);
  uint32_t seq = ++pool->ent_seq;
  for (int i = 0; i < n_ent; i++) {
    hevc_ent_pack_job_t *pj = (hevc_ent_pack_job_t *)(void *)&pool->ent_pack_jobs[i];
    memset(&pool->ent_pack_jobs[i], 0, sizeof(hevc_ent_job_t));
    pj->cmd = HEVC_ENT_CMD_PACK_RSX;
    pj->seq = seq;
    hevc_spu_job_t *j = &pj->pack;
    j->seq               = seq;
    j->cmd               = HEVC_SPU_CMD_PACK_RSX;
    j->width             = width;
    j->height            = height;
    j->bit_depth         = bit_depth;
    j->pixel_shift       = (bit_depth > 8) ? 1u : 0u;
    j->chroma_format_idc = chroma_format_idc;
    j->row_start         = ((uint32_t)i * pairs / (uint32_t)n_ent) << 1;
    j->row_end           = (i == n_ent - 1) ? height
                           : (((uint32_t)(i + 1) * pairs / (uint32_t)n_ent) << 1);
    for (int c = 0; c < 3; c++) {
      j->data_ea[c]   = src_data[c] ? ptr_to_ea(src_data[c]) : 0ULL;
      j->linesize[c]  = src_linesize[c];
      j->dst_ea[c]    = dst_data[c] ? ptr_to_ea(dst_data[c]) : 0ULL;
      j->dst_pitch[c] = dst_pitch[c];
    }
  }

  __asm__ volatile("sync" ::: "memory");

  for (int i = 0; i < n_ent; i++) {
    uint64_t ea = ptr_to_ea(&pool->ent_pack_jobs[i]);
    sysSpuThreadWriteMb(pool->ent_threads[i], (u32)(ea >> 32));
    sysSpuThreadWriteMb(pool->ent_threads[i], (u32)(ea & 0xFFFFFFFFu));
  }

  for (int i = 0; i < n_ent; i++) {
    sys_event_t ev;
    if (sysEventQueueReceive(pool->ent_q, &ev, 5000000ULL) != 0)
      break;
  }

  __asm__ volatile("sync" ::: "memory");
  hts_mutex_unlock(&pool->ent_lock);
}

int ps3_hevc_spu_recon_frame(ps3_hevc_spu_pool_t *pool,
                             const ps3_hevc_spu_recon_desc_t *d)
{
  if (pool == NULL || !pool->started || d == NULL || d->ctb_height == 0 ||
      d->hdr == NULL || d->ctu_tab == NULL)
    return -1;

  size_t prog_bytes = (size_t)(d->ctb_height + 2u) * 128u;
  if (ensure_aligned_buf((void **)&pool->row_prog_buf, &pool->row_prog_cap, prog_bytes) != 0)
    return -1;
  memset(pool->row_prog_buf, 0, prog_bytes);
  uint64_t ctr_ea = ptr_to_ea(pool->row_prog_buf + (size_t)(d->ctb_height + 1u) * 32u);
  __asm__ volatile("dcbf 0,%0" :: "r"(pool->row_prog_buf + (size_t)(d->ctb_height + 1u) * 32u) : "memory");

  int n_spes = pool->num_spes;
  if ((uint32_t)n_spes > d->ctb_height)
    n_spes = (int)d->ctb_height;
  if (n_spes <= 0)
    n_spes = 1;

  uint32_t seq = ++pool->seq;
  for (int i = 0; i < n_spes; i++) {
    hevc_spu_job_t *j = &pool->jobs[i];
    memset(j, 0, sizeof(*j));
    j->seq               = seq;
    j->cmd               = HEVC_SPU_CMD_RECON_ROWS;
    j->width             = d->width;
    j->height            = d->height;
    j->ctb_width         = d->ctb_width;
    j->ctb_height        = d->ctb_height;
    j->log2_ctb_size     = d->log2_ctb_size;
    j->bit_depth         = d->bit_depth;
    j->pixel_shift       = d->pixel_shift;
    j->chroma_format_idc = d->chroma_format_idc;
    j->ctb_y_start       = (uint32_t)i;
    j->ctb_y_step        = (uint32_t)n_spes;

    for (int c = 0; c < 3; c++) {
      j->data_ea[c]  = d->data[c] ? ptr_to_ea(d->data[c]) : 0ULL;
      j->linesize[c] = d->linesize[c];
    }
    j->recon_hdr_ea = ptr_to_ea(d->hdr);
    j->rec_ea       = d->rec_buf ? ptr_to_ea(d->rec_buf) : 0ULL;
    j->ctu_tab_ea   = ptr_to_ea(d->ctu_tab);
    j->row_prog_ea  = ptr_to_ea(pool->row_prog_buf);
    j->pad[2]       = (uint32_t)(ctr_ea & 0xFFFFFFFFULL);
    j->pad[3]       = (uint32_t)(ctr_ea >> 32);
  }
  uint64_t prof_ea = ptr_to_ea(pool->row_prog_buf + (size_t)d->ctb_height * 32u);
  pool->jobs[0].pad[0] = (uint32_t)(prof_ea & 0xFFFFFFFFULL);
  pool->jobs[0].pad[1] = (uint32_t)(prof_ea >> 32);
  __asm__ volatile("dcbf 0,%0" :: "r"(pool->row_prog_buf + (size_t)d->ctb_height * 32u) : "memory");

  dispatch_and_wait(pool, n_spes);
  return 0;
}

void ps3_hevc_spu_get_recon_prof(const ps3_hevc_spu_pool_t *pool, uint32_t out_ticks[7])
{
  memset(out_ticks, 0, sizeof(uint32_t) * 7u);
  if (pool == NULL || pool->row_prog_buf == NULL || pool->jobs == NULL)
    return;
  uint64_t prof_ea = ((uint64_t)pool->jobs[0].pad[1] << 32) | (uint64_t)pool->jobs[0].pad[0];
  if (prof_ea != 0ULL) {
    const uint32_t *p = (const uint32_t *)(uintptr_t)prof_ea;
    for (int i = 0; i < 7; i++)
      out_ticks[i] = p[i];
  }
}

void ps3_hevc_spu_get_ent_prof(const ps3_hevc_spu_pool_t *pool, uint32_t out_ticks[6])
{
  memset(out_ticks, 0, sizeof(uint32_t) * 6u);
  if (pool == NULL || pool->wpp_sync_buf == NULL || pool->ent_jobs == NULL)
    return;
  uint64_t sync_ea = pool->ent_jobs[0].wpp_sync_ea;
  if (sync_ea != 0ULL && pool->ent_jobs[0].ctb_height > 0u) {
    const uint32_t *p = (const uint32_t *)(uintptr_t)(
        sync_ea + (uint64_t)pool->ent_jobs[0].ctb_height * sizeof(hevc_ent_wpp_sync_t) + 128ULL);
    for (int i = 0; i < 6; i++)
      out_ticks[i] = p[i];
  }
}

void ps3_hevc_spu_get_filter_prof(const ps3_hevc_spu_pool_t *pool, uint64_t out_us[3])
{
  if (pool == NULL) {
    out_us[0] = out_us[1] = out_us[2] = 0ULL;
    return;
  }
  out_us[0] = pool->flt_db_us;
  out_us[1] = pool->flt_hb_us;
  out_us[2] = pool->flt_sao_us;
}

int ps3_hevc_spu_ent_frame(ps3_hevc_spu_pool_t *pool,
                           const hevc_ent_job_t *job_tmpl,
                           const hevc_ent_entry_t *entries,
                           uint32_t num_entry_points,
                           const hevc_ent_sl_t *sl)
{
  if (pool == NULL || !pool->ent_started || pool->num_ent <= 0 || job_tmpl == NULL)
    return -1;

  int is_wpp = (job_tmpl->entropy_coding_sync_enabled_flag && num_entry_points > 0u && entries != NULL);
  int count  = is_wpp ? pool->num_ent : 1;
  if (is_wpp && job_tmpl->ctb_height < (uint32_t)count)
    count = (int)job_tmpl->ctb_height;
  if (count < 1)
    count = 1;

  hts_mutex_lock(&pool->ent_lock);
  int err = -1;
  uint64_t entries_ea = 0ULL;
  if (is_wpp) {
    uint32_t ne = num_entry_points + 1u;
    if (ne > 512u)
      goto ent_out;
    size_t need_e = (size_t)ne * sizeof(hevc_ent_entry_t);
    if (ensure_aligned_buf((void **)&pool->ent_entries_buf, &pool->ent_entries_cap, need_e) != 0)
      goto ent_out;
    memcpy(pool->ent_entries_buf, entries, need_e);
    entries_ea = ptr_to_ea(pool->ent_entries_buf);
  }

  uint64_t sl_ea = 0ULL;
  if (job_tmpl->scaling_list_enabled && sl != NULL) {
    memcpy(pool->ent_sl_buf, sl, sizeof(hevc_ent_sl_t));
    sl_ea = ptr_to_ea(pool->ent_sl_buf);
  }

  uint64_t sync_ea = 0ULL, top_ea = 0ULL, ctr_ea = 0ULL;
  if (count > 1) {
    size_t sync_sz = (size_t)(job_tmpl->ctb_height + 1u) * sizeof(hevc_ent_wpp_sync_t);
    size_t top_sz  = (size_t)job_tmpl->ctb_height * sizeof(hevc_ent_wpp_top_t);
    if (ensure_aligned_buf((void **)&pool->wpp_sync_buf, &pool->wpp_sync_cap, sync_sz) != 0 ||
        ensure_aligned_buf((void **)&pool->wpp_top_buf, &pool->wpp_top_cap, top_sz) != 0)
      goto ent_out;
    memset(pool->wpp_sync_buf, 0, sync_sz);
    __asm__ volatile("dcbf 0,%0" :: "r"(&pool->wpp_sync_buf[job_tmpl->ctb_height]) : "memory");
    sync_ea = ptr_to_ea(pool->wpp_sync_buf);
    top_ea  = ptr_to_ea(pool->wpp_top_buf);
    ctr_ea  = ptr_to_ea(&pool->wpp_sync_buf[job_tmpl->ctb_height]);
  }

  uint32_t seq = ++pool->ent_seq;
  for (int i = 0; i < count; i++) {
    hevc_ent_job_t *j = &pool->ent_jobs[i];
    *j = *job_tmpl;
    j->cmd              = HEVC_ENT_CMD_FRAME;
    j->seq              = seq;
    j->ent_idx          = (uint32_t)i;
    j->ent_count        = (uint32_t)count;
    j->num_entry_points = is_wpp ? num_entry_points : 0u;
    j->entry_meta_ea    = entries_ea;
    j->sl_ea            = sl_ea;
    j->wpp_sync_ea      = sync_ea;
    j->wpp_top_ea       = top_ea;
    j->wpp_ctr_ea       = ctr_ea;
  }

  __asm__ volatile("sync" ::: "memory");

  for (int i = 0; i < count; i++) {
    uint64_t ea = ptr_to_ea(&pool->ent_jobs[i]);
    sysSpuThreadWriteMb(pool->ent_threads[i], (u32)(ea >> 32));
    sysSpuThreadWriteMb(pool->ent_threads[i], (u32)(ea & 0xFFFFFFFFu));
  }

  err = 0;
  for (int i = 0; i < count; i++) {
    sys_event_t ev;
    if (sysEventQueueReceive(pool->ent_q, &ev, 5000000ULL) == 0) {
      pool->ent_ticks += (uint32_t)ev.data_3;
      uint32_t st = (uint32_t)ev.data_2 & 0xFFFFu;
      if (st != 0u && err == 0)
        err = -(int)st;
    } else if (err == 0) {
      err = -99;
    }
  }

  __asm__ volatile("sync" ::: "memory");
ent_out:
  hts_mutex_unlock(&pool->ent_lock);
  return err;
}
