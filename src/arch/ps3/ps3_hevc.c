/*
 * PlayStation 3 Cell SPU + AltiVec + RSX Zero-Copy H.265/HEVC Codec Driver
 *
 * Bridges FFmpeg 9.0's H.265/HEVC entropy/parser/AltiVec-IDCT/MC frontend
 * with a 6-SPE Cell SPU offload pool (parallel Deblocking V/H, SAO, and
 * 10-bit->8-bit Bayer dithered packing) writing directly to 1 MB-aligned
 * gcmMapMainMemory ('CELL') textures sampled zero-copy by the RSX GPU.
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
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <malloc.h>

#include <libavcodec/avcodec.h>
#include <libswscale/swscale.h>
#include <libavutil/frame.h>
#include <libavutil/mem.h>
#include <libavutil/pixfmt.h>

#include <rsx/gcm_sys.h>
#include <rsx/rsx.h>
#include <sys/memory.h>
#include <sys/thread.h>
#include <ppu-lv2.h>

#include "main.h"
#include "arch/threads.h"
#include "media/media.h"
#include "video/video_decoder.h"
#include "misc/cancellable.h"
#include "misc/minmax.h"

#include "ps3_hevc_spu.h"

#define HEVC_CELL_POOL_SLOTS 10
#define HEVC_MB_ROUND_UP(x)  (((size_t)(x) + 0xFFFFFu) & ~(size_t)0xFFFFFu)
#define HEVC_PITCH_ALIGN(x)  (((x) + 63) & ~63)
#define HEVC_BUILD_MARKER    "HEVC-SPU-AltiVec-CELL-r90 (" __DATE__ " " __TIME__ ")"

extern volatile uint32_t glw_ps3_frame_hb;
extern volatile uint32_t glw_ps3_phase;
extern volatile int64_t  glw_ps3_last_frame_us;
extern void glw_ps3_wait_rsx_quiet(void);

/* Registration hooks inside ext/ffmpeg/libavcodec/hevc/hevcdec.c */
extern void ff_ps3_hevc_attach(AVCodecContext *avctx,
                               void (*cb)(void *opaque, const void *frame_desc),
                               void *opaque);
extern void ff_ps3_hevc_attach_recon(AVCodecContext *avctx,
                                     int (*cb)(void *opaque, const void *recon_desc),
                                     void *opaque);
extern void ff_ps3_hevc_attach_ent(AVCodecContext *avctx,
                                   int (*cb)(void *opaque, const void *ent_desc),
                                   void *opaque);
extern void ff_ps3_hevc_set_verify_log(void (*cb)(const char *msg));

static void ps3_hevc_verify_log_cb(const char *msg)
{
  TRACE(TRACE_INFO, "PS3_HEVC", "%s", msg);
}
/* Startup bit-exactness verification in ext/ffmpeg/libavcodec/ppc/hevc_ppc_selftest.c */
extern int ff_hevc_ppc_selftest(char *report, int cap);

/* Cell timebase stage profiling exported by ext/ffmpeg/libavcodec/hevc/hevcdec.c */
typedef struct {
  uint64_t intra_tb;
  uint64_t mc_tb;
  uint64_t mc_px_tb;
  uint64_t tu_tb;
  uint64_t tx_tb;
  uint64_t ctu_tb;
  uint32_t mc_w_cnt;
  uint32_t _pad;
} ff_hevc_ppc_prof_t;
extern ff_hevc_ppc_prof_t ff_hevc_ppc_prof;

static inline uint64_t hevc_read_tb(void)
{
  uint64_t ret;
  __asm__ volatile ("mftb %0" : "=r"(ret));
  return ret;
}

typedef struct hevc_cell_pool hevc_cell_pool_t;

typedef struct hevc_cell_slot {
  hevc_cell_pool_t *pool;
  uint8_t          *ptr[3];
  uint32_t          io_off[3];
  int32_t           pitch[3];
  int               busy;
} hevc_cell_slot_t;

struct hevc_cell_pool {
  hts_mutex_t      lock;
  hts_cond_t       free_cond;
  int              refs;
  int              width;
  int              height;
  int              num_slots;
  sys_mem_addr_t   sys_addr;
  uint8_t         *mem;
  size_t           mem_size;
  uint32_t         base_io_off;
  hevc_cell_slot_t slots[HEVC_CELL_POOL_SLOTS];
  int              next_rr;
};

typedef struct ps3_hevc_dec {
  media_pipe_t        *mp;
  ps3_hevc_spu_pool_t *spu;
  hevc_cell_pool_t    *cell_pool;
  int                  cell_pool_failed;
  AVFrame             *frame;
  prop_t              *metainfo;
  int                  last_w;
  int                  last_h;
  int                  last_depth;
  int                  stream_logged;
  int64_t              last_delivered_pts;
  int                  last_delivered_epoch;

  /* Automatic playback performance telemetry */
  int64_t              win_start_us;
  uint64_t             win_start_tb;
  uint64_t             win_dec_us;
  uint64_t             win_dec_max_us;
  uint64_t             win_spu_ent_us;
  uint64_t             win_spu_rec_us;
  uint64_t             win_spu_flt_us;
  uint64_t             win_spu_pack_us;
  uint64_t             win_dlv_us;
  uint64_t             win_spu_prof[7];
  uint64_t             win_ent_prof[6];
  uint64_t             last_flt_prof[3];
  uint64_t             last_ent_us;
  uint64_t             last_pix_us;
  uint64_t             ema_ent_us;
  uint64_t             ema_pix_us;
  int                  last_ent_wpp;
  int                  split_hi_cnt;
  int                  split_lo_cnt;
  int                  split_cooldown;
  uint32_t             total_frames;
  uint32_t             win_frames;
  uint32_t             stat_warmup_frames;
  uint32_t             drift_seq;
  uint32_t             stat_cell_frames;
  uint32_t             stat_lavc_frames;
  uint32_t             stat_cell_waits;
  uint32_t             stat_cell_timeouts;
  uint32_t             stat_skip_lpf;
  uint32_t             stat_skip_frame;
  int32_t              last_drift_ms;
  int64_t              last_frame_dur_us;
  int32_t              attempt_framedrops;
  int32_t              pkts_without_output;
  int                  key_seek_active;
  int32_t              key_seek_pkts;
  int32_t              key_cooldown;
  uint32_t             stat_key_jumps;
  /* Async SPU worker + 1-frame deferred RSX delivery */
  hts_mutex_t          async_lock;
  hts_cond_t           async_req_cond;
  hts_cond_t           async_done_cond;
  hts_thread_t         async_thread;
  int                  async_init;
  int                  async_has_job;
  int                  async_quit;
  ps3_hevc_spu_recon_desc_t async_recon;
  int                  async_has_filter;
  ps3_hevc_spu_frame_desc_t async_flt;
  uint8_t             *async_vbs[2];
  size_t               async_vbs_cap[2];
  uint8_t             *async_hbs[2];
  size_t               async_hbs_cap[2];
  int8_t              *async_qpy[2];
  size_t               async_qpy_cap[2];
  uint8_t             *async_pcm[2];
  size_t               async_pcm_cap[2];
  hevc_spu_deblock_ctb_t *async_db[2];
  size_t               async_db_cap[2];
  hevc_spu_sao_ctb_t  *async_sao[2];
  size_t               async_sao_cap[2];
  int                  async_buf_idx;
  AVFrame             *async_cur;
  AVFrame             *async_refs[HEVC_REC_MAX_REFS];
  uint32_t             async_num_refs;
  uint64_t             async_rec_us;
  uint64_t             async_flt_us;
  uint32_t             async_spu_prof[7];
  int                  async_have_prof;
  uint64_t             win_spu_wait_us;
  AVFrame             *pending_frame;
  int                  pending_valid;
  video_decoder_t     *pending_vd;
  AVCodecContext      *pending_ctx;
  const media_codec_t *pending_mc;
  media_buf_meta_t     pending_mbm;
} ps3_hevc_dec_t;

#define vd_valid_duration(t) ((t) > 10000ULL && (t) < 1000000ULL)

/* ---------- Ref-counted 1MB-aligned RSX Main-Memory ('CELL') Pool ---------- */

static void cell_pool_unref_locked(hevc_cell_pool_t *p)
{
  p->refs--;
  if (p->refs > 0) {
    hts_mutex_unlock(&p->lock);
    return;
  }

  hts_mutex_unlock(&p->lock);
  if (p->mem != NULL) {
    /* r57: the RSX may still sample the last 'CELL' video texture from queued
     * commands (e.g. during R1/L1 next-file teardown). Wait until the GPU has
     * drained and the last flip finished before unmapping the memory; otherwise
     * the RSX faults and locks up (GET frozen, flip timeout hang). */
    glw_ps3_wait_rsx_quiet();
    __asm__ volatile("sync" ::: "memory");
    gcmUnmapEaIoAddress(p->mem);
    sysMemoryFree(p->sys_addr);
  }
  hts_cond_destroy(&p->free_cond);
  hts_mutex_destroy(&p->lock);
  free(p);
}

static void cell_slot_release(void *aux)
{
  hevc_cell_slot_t *s = (hevc_cell_slot_t *)aux;
  if (s == NULL || s->pool == NULL)
    return;

  hevc_cell_pool_t *p = s->pool;
  hts_mutex_lock(&p->lock);
  s->busy = 0;
  hts_cond_signal(&p->free_cond);
  cell_pool_unref_locked(p);
}

static void hevc_get_mem_mb(uint32_t *sysfree_mb, uint32_t *heap_used_mb)
{
  struct {
    uint32_t total;
    uint32_t avail;
  } mi_sys = { 0, 0 };
  Lv2Syscall1(352, (uint64_t)&mi_sys);
  struct mallinfo mi = mallinfo();
  *sysfree_mb   = mi_sys.avail >> 20;
  *heap_used_mb = (uint32_t)mi.uordblks >> 20;
}

static hevc_cell_pool_t *cell_pool_create(int w, int h)
{
  int cw = (w + 1) >> 1;
  int ch = (h + 1) >> 1;
  int32_t py = HEVC_PITCH_ALIGN(w);
  int32_t pc = HEVC_PITCH_ALIGN(cw);

  size_t y_bytes = (size_t)py * (size_t)h;
  size_t c_bytes = (size_t)pc * (size_t)ch;
  size_t slot_sz = ((y_bytes + 2u * c_bytes) + 127u) & ~(size_t)127u;

  /*
   * Allocate outside the 96 MB TLSF heap via sysMemoryAllocate (1 MB pages) so
   * high-resolution 10-bit HEVC DPB allocations never trigger TLSF OOM panic().
   */
  int nslots = (w >= 1280) ? 6 : HEVC_CELL_POOL_SLOTS;
  sys_mem_addr_t sys_addr = 0;
  size_t tot_sz = 0;
  struct {
    uint32_t total;
    uint32_t avail;
  } mi_sys = { 0, 0 };
  Lv2Syscall1(352, (uint64_t)&mi_sys);

  while (nslots >= 2) {
    tot_sz = HEVC_MB_ROUND_UP(slot_sz * (size_t)nslots);
    /* Preserve >= 8MB headroom before dropping 6->4 and >= 5MB before 4->3.
     * Prefer 3 slots whenever sysMemoryAllocate succeeds (GLW holds 2 slots in
     * flight, so 2 slots causes busy timeouts); only drop 3->2 on real alloc failure. */
    if (nslots > 4 && mi_sys.avail < (uint32_t)(tot_sz + (8u << 20))) {
      nslots -= 2;
      continue;
    }
    if (nslots == 4 && mi_sys.avail < (uint32_t)(tot_sz + (5u << 20))) {
      nslots = 3;
      continue;
    }
    if (nslots == 2 && mi_sys.avail < (uint32_t)(tot_sz + (1u << 20))) {
      break;
    }
    if (sysMemoryAllocate(tot_sz, SYS_MEMORY_PAGE_SIZE_1M, &sys_addr) == 0)
      break;
    sys_addr = 0;
    nslots = (nslots > 4) ? (nslots - 2) : (nslots - 1);
  }
  if (sys_addr == 0) {
    uint32_t sfree = 0, hused = 0;
    hevc_get_mem_mb(&sfree, &hused);
    TRACE(TRACE_INFO, "PS3_HEVC",
          "sysMemoryAllocate(%dx%d) unavailable (sysfree=%uMB heap=%uMB); using RSX fallback",
          w, h, sfree, hused);
    return NULL;
  }

  uint8_t *mem = (uint8_t *)(intptr_t)sys_addr;
  u32 io_off = 0;
  if (gcmMapMainMemory(mem, (u32)tot_sz, &io_off) != 0) {
    TRACE(TRACE_INFO, "PS3_HEVC", "gcmMapMainMemory(%u bytes) unavailable; using RSX fallback",
          (unsigned)tot_sz);
    sysMemoryFree(sys_addr);
    return NULL;
  }

  hevc_cell_pool_t *p = calloc(1, sizeof(*p));
  if (p == NULL) {
    gcmUnmapEaIoAddress(mem);
    sysMemoryFree(sys_addr);
    return NULL;
  }

  hts_mutex_init(&p->lock);
  hts_cond_init(&p->free_cond, &p->lock);
  p->refs        = 1;
  p->width       = w;
  p->height      = h;
  p->num_slots   = nslots;
  p->sys_addr    = sys_addr;
  p->mem         = mem;
  p->mem_size    = tot_sz;
  p->base_io_off = io_off;

  {
    uint32_t sfree = 0, hused = 0;
    hevc_get_mem_mb(&sfree, &hused);
    TRACE(TRACE_INFO, "PS3_HEVC",
          "[CELL_POOL] %dx%d slots=%d mem=%uKB base_io=0x%08x pitch=%d/%d sysfree=%uMB heap=%uMB",
          w, h, nslots, (unsigned)(tot_sz >> 10),
          (unsigned)io_off, (int)py, (int)pc, sfree, hused);
  }

  for (int i = 0; i < nslots; i++) {
    size_t off0 = (size_t)i * slot_sz;
    size_t off1 = off0 + y_bytes;
    size_t off2 = off1 + c_bytes;

    hevc_cell_slot_t *s = &p->slots[i];
    s->pool      = p;
    s->ptr[0]    = mem + off0;
    s->ptr[1]    = mem + off1;
    s->ptr[2]    = mem + off2;
    s->io_off[0] = (uint32_t)(io_off + off0);
    s->io_off[1] = (uint32_t)(io_off + off1);
    s->io_off[2] = (uint32_t)(io_off + off2);
    s->pitch[0]  = py;
    s->pitch[1]  = pc;
    s->pitch[2]  = pc;
    s->busy      = 0;
  }

  return p;
}

static hevc_cell_slot_t *cell_pool_acquire(ps3_hevc_dec_t *hd, hevc_cell_pool_t *p,
                                          int *out_refs, uint32_t *out_busy_mask)
{
  if (p == NULL)
    return NULL;

  if (hd != NULL && hd->mp != NULL && cancellable_is_cancelled(hd->mp->mp_cancellable))
    return NULL;

  /* Fast-drop (1x10ms) only when genuinely far behind audio (>400ms); otherwise
   * allow up to 12x25ms (300ms) so momentary spikes and vd_hold backpressure
   * don't discard valid decoded frames. */
  const int max_attempts = (hd != NULL && hd->last_drift_ms > 400) ? 1 : 12;
  const int wait_ms      = (hd != NULL && hd->last_drift_ms > 400) ? 10 : 25;
  const int nslots = p->num_slots;
  hts_mutex_lock(&p->lock);
  for (int attempt = 0; attempt < max_attempts; attempt++) {
    for (int i = 0; i < nslots; i++) {
      int idx = (p->next_rr + i) % nslots;
      if (!p->slots[idx].busy) {
        p->slots[idx].busy = 1;
        p->next_rr = (idx + 1) % nslots;
        p->refs++;
        hts_mutex_unlock(&p->lock);
        return &p->slots[idx];
      }
    }
    if (hd != NULL && hd->mp != NULL && cancellable_is_cancelled(hd->mp->mp_cancellable)) {
      hts_mutex_unlock(&p->lock);
      return NULL;
    }
    if (hd != NULL)
      hd->stat_cell_waits++;
    hts_cond_wait_timeout(&p->free_cond, &p->lock, wait_ms);
  }
  uint32_t bmask = 0;
  for (int i = 0; i < nslots; i++) {
    if (p->slots[i].busy)
      bmask |= (1u << i);
  }
  if (out_refs != NULL)
    *out_refs = p->refs;
  if (out_busy_mask != NULL)
    *out_busy_mask = bmask;
  hts_mutex_unlock(&p->lock);
  if (hd != NULL && (hd->mp == NULL || !cancellable_is_cancelled(hd->mp->mp_cancellable)))
    hd->stat_cell_timeouts++;
  return NULL;
}

/* ---------- FFmpeg -> Cell SPU Loop-Filter Hook Callback ---------- */

static int ps3_hevc_deliver_frame_mbm_opt(ps3_hevc_dec_t *hd, video_decoder_t *vd,
                                          AVCodecContext *ctx, AVFrame *frame,
                                          const media_codec_t *mc,
                                          const media_buf_meta_t *mbm,
                                          frame_info_t *out_fi,
                                          hevc_cell_slot_t **out_slot,
                                          int64_t *out_dlv_t0,
                                          int use_ent_pack);

static void ps3_hevc_deliver_frame_mbm(ps3_hevc_dec_t *hd, video_decoder_t *vd,
                                       AVCodecContext *ctx, AVFrame *frame,
                                       const media_codec_t *mc,
                                       const media_buf_meta_t *mbm)
{
  (void)ps3_hevc_deliver_frame_mbm_opt(hd, vd, ctx, frame, mc, mbm, NULL, NULL, NULL, 0);
}

static int copy_async_staging_buf(void **buf, size_t *cap, const void *src, size_t bytes)
{
  if (bytes == 0 || src == NULL)
    return 0;
  if (*cap < bytes) {
    void *nb = realloc(*buf, bytes);
    if (nb == NULL)
      return -1;
    *buf = nb;
    *cap = bytes;
  }
  memcpy(*buf, src, bytes);
  return 0;
}

static void *ps3_hevc_async_worker(void *aux)
{
  ps3_hevc_dec_t *hd = (ps3_hevc_dec_t *)aux;
  hts_mutex_lock(&hd->async_lock);
  for (;;) {
    while (!hd->async_has_job && !hd->async_quit)
      hts_cond_wait(&hd->async_req_cond, &hd->async_lock);
    if (hd->async_quit) {
      hts_mutex_unlock(&hd->async_lock);
      return NULL;
    }
    ps3_hevc_spu_recon_desc_t rd = hd->async_recon;
    int has_flt = hd->async_has_filter;
    ps3_hevc_spu_frame_desc_t fd = hd->async_flt;
    hts_mutex_unlock(&hd->async_lock);

    int64_t t0 = arch_get_ts();
    ps3_hevc_spu_recon_frame(hd->spu, &rd);
    int64_t t1 = arch_get_ts();
    uint32_t prof[7];
    ps3_hevc_spu_get_recon_prof(hd->spu, prof);
    if (has_flt)
      ps3_hevc_spu_filter_frame(hd->spu, &fd);
    int64_t t2 = arch_get_ts();

    hts_mutex_lock(&hd->async_lock);
    hd->async_rec_us = (uint64_t)(t1 - t0);
    hd->async_flt_us = has_flt ? (uint64_t)(t2 - t1) : 0ULL;
    memcpy(hd->async_spu_prof, prof, sizeof(prof));
    hd->async_have_prof = 1;
    hd->async_has_job   = 0;
    hts_cond_signal(&hd->async_done_cond);
  }
}

static void ps3_hevc_wait_async(ps3_hevc_dec_t *hd)
{
  if (hd == NULL || !hd->async_init)
    return;

  int64_t w0 = arch_get_ts();
  hts_mutex_lock(&hd->async_lock);
  while (hd->async_has_job)
    hts_cond_wait(&hd->async_done_cond, &hd->async_lock);
  uint64_t rec_us = hd->async_rec_us;
  uint64_t flt_us = hd->async_flt_us;
  int have_prof   = hd->async_have_prof;
  uint32_t prof[7];
  if (have_prof)
    memcpy(prof, hd->async_spu_prof, sizeof(prof));
  hd->async_rec_us    = 0;
  hd->async_flt_us    = 0;
  hd->async_have_prof = 0;
  hts_mutex_unlock(&hd->async_lock);

  if (have_prof) {
    hd->win_spu_wait_us += (uint64_t)(arch_get_ts() - w0);
    hd->win_spu_rec_us  += rec_us;
    hd->win_spu_flt_us  += flt_us;
    hd->last_pix_us      = rec_us + flt_us;
    for (int i = 0; i < 7; i++)
      hd->win_spu_prof[i] += (uint64_t)prof[i];
  }

  if (hd->async_cur != NULL)
    av_frame_unref(hd->async_cur);
  for (uint32_t i = 0; i < hd->async_num_refs; i++) {
    if (hd->async_refs[i] != NULL)
      av_frame_unref(hd->async_refs[i]);
  }
  hd->async_num_refs = 0;
}

static void ps3_hevc_flush_pending(ps3_hevc_dec_t *hd, int deliver)
{
  if (hd == NULL || !hd->pending_valid)
    return;
  if (deliver)
    ps3_hevc_deliver_frame_mbm(hd, hd->pending_vd, hd->pending_ctx,
                               hd->pending_frame, hd->pending_mc,
                               &hd->pending_mbm);
  av_frame_unref(hd->pending_frame);
  hd->pending_valid = 0;
}

static int ps3_hevc_pack_pending_defer(ps3_hevc_dec_t *hd,
                                       video_decoder_t **out_vd,
                                       frame_info_t *out_fi,
                                       hevc_cell_slot_t **out_slot,
                                       int64_t *out_dlv_t0,
                                       int use_ent_pack)
{
  *out_vd = NULL;
  *out_slot = NULL;
  if (hd == NULL || !hd->pending_valid)
    return 0;
  video_decoder_t *vd = hd->pending_vd;
  int deferred = ps3_hevc_deliver_frame_mbm_opt(hd, vd, hd->pending_ctx,
                                                hd->pending_frame, hd->pending_mc,
                                                &hd->pending_mbm,
                                                out_fi, out_slot, out_dlv_t0,
                                                use_ent_pack);
  if (deferred)
    *out_vd = vd;
  av_frame_unref(hd->pending_frame);
  hd->pending_valid = 0;
  return deferred;
}

static void ps3_hevc_spu_filter_cb(void *opaque, const void *raw_desc)
{
  ps3_hevc_dec_t *hd = (ps3_hevc_dec_t *)opaque;
  const ps3_hevc_spu_frame_desc_t *desc = (const ps3_hevc_spu_frame_desc_t *)raw_desc;

  if (hd == NULL || hd->spu == NULL || desc == NULL)
    return;

  ps3_hevc_wait_async(hd);
  int64_t t0 = arch_get_ts();
  ps3_hevc_spu_filter_frame(hd->spu, desc);
  hd->win_spu_flt_us += (uint64_t)(arch_get_ts() - t0);
}

static int ps3_hevc_spu_recon_cb(void *opaque, const void *raw_desc)
{
  ps3_hevc_dec_t *hd = (ps3_hevc_dec_t *)opaque;
  const ps3_hevc_spu_recon_desc_t *desc = (const ps3_hevc_spu_recon_desc_t *)raw_desc;

  if (hd == NULL || hd->spu == NULL)
    return -1;

  /* Double-buffered staging: copy ~450KB filter metadata into the idle slot
   * BEFORE waiting on async_worker, overlapping 100% with frame N-1 on the SPEs. */
  int widx = hd->async_buf_idx ^ 1;
  int has_flt = 0;
  int staged_ok = 0;
  ps3_hevc_spu_frame_desc_t flt;
  memset(&flt, 0, sizeof(flt));
  if (desc != NULL && desc->async_mode && hd->async_init && desc->has_filter != 0) {
    has_flt = 1;
    flt = desc->filter_desc;
    size_t bs_bytes  = (size_t)flt.bs_width * (size_t)((flt.height >> 2) + 1u);
    size_t ctb_total = (size_t)flt.ctb_width * (size_t)flt.ctb_height;
    size_t qpy_bytes = (size_t)(flt.min_cb_width + 1u) * (size_t)((flt.height >> flt.log2_min_cb_size) + 1u);
    size_t pcm_bytes = (size_t)(flt.min_pu_width + 1u) * (size_t)(flt.min_pu_height + 1u);
    size_t db_bytes  = ctb_total * sizeof(hevc_spu_deblock_ctb_t);
    size_t sao_bytes = ctb_total * sizeof(hevc_spu_sao_ctb_t);
    if (copy_async_staging_buf((void **)&hd->async_vbs[widx], &hd->async_vbs_cap[widx], flt.vertical_bs, bs_bytes) == 0 &&
        copy_async_staging_buf((void **)&hd->async_hbs[widx], &hd->async_hbs_cap[widx], flt.horizontal_bs, bs_bytes) == 0 &&
        copy_async_staging_buf((void **)&hd->async_qpy[widx], &hd->async_qpy_cap[widx], flt.qp_y_tab, qpy_bytes) == 0 &&
        copy_async_staging_buf((void **)&hd->async_pcm[widx], &hd->async_pcm_cap[widx], flt.is_pcm, pcm_bytes) == 0 &&
        copy_async_staging_buf((void **)&hd->async_db[widx],  &hd->async_db_cap[widx],  flt.deblock_ctbs, db_bytes) == 0 &&
        copy_async_staging_buf((void **)&hd->async_sao[widx], &hd->async_sao_cap[widx], flt.sao_ctbs, sao_bytes) == 0) {
      flt.vertical_bs   = hd->async_vbs[widx];
      flt.horizontal_bs = hd->async_hbs[widx];
      flt.qp_y_tab      = hd->async_qpy[widx];
      flt.is_pcm        = hd->async_pcm[widx];
      flt.deblock_ctbs  = hd->async_db[widx];
      flt.sao_ctbs      = hd->async_sao[widx];
      staged_ok = 1;
    }
  }

  ps3_hevc_wait_async(hd);

  if (desc == NULL) {
    ps3_hevc_flush_pending(hd, 0);
    return 0;
  }

  /* Dynamic 4+2 <-> 3+3 SPU rebalance while all 6 SPEs are idle (with hysteresis). */
  if (hd->split_cooldown > 0) {
    hd->split_cooldown--;
  } else if (hd->total_frames >= 4 && hd->last_ent_us > 0 && hd->last_pix_us > 0) {
    hd->ema_ent_us = hd->ema_ent_us ? ((hd->ema_ent_us * 3ULL + hd->last_ent_us) >> 2) : hd->last_ent_us;
    hd->ema_pix_us = hd->ema_pix_us ? ((hd->ema_pix_us * 3ULL + hd->last_pix_us) >> 2) : hd->last_pix_us;
    int cur_ent = ps3_hevc_spu_ent_count(hd->spu);
    if (cur_ent == 2 && hd->last_ent_wpp && hd->ema_ent_us * 20ULL > hd->ema_pix_us * 27ULL) {
      hd->split_lo_cnt = 0;
      if (++hd->split_hi_cnt >= 12) {
        ps3_hevc_spu_set_split(hd->spu, 3);
        hd->split_hi_cnt = 0;
        hd->split_cooldown = 45;
        hd->ema_ent_us = 0;
        hd->ema_pix_us = 0;
      }
    } else if (cur_ent == 3 && hd->ema_pix_us * 10ULL > hd->ema_ent_us * 15ULL) {
      hd->split_hi_cnt = 0;
      if (++hd->split_lo_cnt >= 24) {
        ps3_hevc_spu_set_split(hd->spu, 2);
        hd->split_lo_cnt = 0;
        hd->split_cooldown = 30;
        hd->ema_ent_us = 0;
        hd->ema_pix_us = 0;
      }
    } else {
      hd->split_hi_cnt = 0;
      hd->split_lo_cnt = 0;
    }
  }

  /* Dispatch frame N to the 4 Pixel SPEs FIRST when possible, then pack pending
   * frame N-1 on the 2 idle Entropy SPEs + call video_deliver_frame() in parallel! */
  if (desc->async_mode && hd->async_init && (!has_flt || staged_ok)) {
    uint32_t nrefs = desc->hdr ? desc->hdr->num_refs : 0;
    if (nrefs > HEVC_REC_MAX_REFS)
      nrefs = HEVC_REC_MAX_REFS;
    if (desc->cur_avframe == NULL || hd->async_cur == NULL ||
        av_frame_ref(hd->async_cur, (const AVFrame *)desc->cur_avframe) < 0)
      goto fallback_sync;
    hd->async_num_refs = 0;
    for (uint32_t i = 0; i < nrefs; i++) {
      const AVFrame *rf = desc->ref_avframes ? (const AVFrame *)desc->ref_avframes[i] : NULL;
      if (rf != NULL) {
        if (hd->async_refs[i] == NULL || av_frame_ref(hd->async_refs[i], rf) < 0) {
          av_frame_unref(hd->async_cur);
          for (uint32_t k = 0; k < i; k++)
            av_frame_unref(hd->async_refs[k]);
          goto fallback_sync;
        }
      }
      hd->async_num_refs = i + 1;
    }

    hts_mutex_lock(&hd->async_lock);
    hd->async_recon      = *desc;
    hd->async_has_filter = has_flt;
    if (has_flt) {
      hd->async_flt     = flt;
      hd->async_buf_idx = widx;
    }
    hd->async_has_job = 1;
    hts_cond_signal(&hd->async_req_cond);
    hts_mutex_unlock(&hd->async_lock);

    video_decoder_t  *def_vd   = NULL;
    hevc_cell_slot_t *def_slot = NULL;
    frame_info_t      def_fi;
    int64_t           def_t0   = 0;
    if (ps3_hevc_pack_pending_defer(hd, &def_vd, &def_fi, &def_slot, &def_t0, 1)) {
      if (video_deliver_frame(def_vd, &def_fi) != 0)
        cell_slot_release(def_slot);
      hd->win_dlv_us += (uint64_t)(arch_get_ts() - def_t0);
    }
    return 0;
  }

fallback_sync:;
  ps3_hevc_flush_pending(hd, 0);
  int64_t t0 = arch_get_ts();
  int r = ps3_hevc_spu_recon_frame(hd->spu, desc);
  hd->win_spu_rec_us += (uint64_t)(arch_get_ts() - t0);
  uint32_t sp_prof[7];
  ps3_hevc_spu_get_recon_prof(hd->spu, sp_prof);
  for (int i = 0; i < 7; i++)
    hd->win_spu_prof[i] += (uint64_t)sp_prof[i];
  if (desc->has_filter) {
    int64_t ft0 = arch_get_ts();
    ps3_hevc_spu_filter_frame(hd->spu, &desc->filter_desc);
    hd->win_spu_flt_us += (uint64_t)(arch_get_ts() - ft0);
  }
  return r;
}

static int ps3_hevc_spu_ent_cb(void *opaque, const void *raw_desc)
{
  ps3_hevc_dec_t *hd = (ps3_hevc_dec_t *)opaque;
  const ps3_hevc_spu_ent_desc_t *d = (const ps3_hevc_spu_ent_desc_t *)raw_desc;

  if (hd == NULL || hd->spu == NULL || d == NULL || ps3_hevc_spu_ent_count(hd->spu) <= 0)
    return -1;

  hevc_ent_job_t job;
  memset(&job, 0, sizeof(job));
  job.width                              = d->width;
  job.height                             = d->height;
  job.ctb_width                          = d->ctb_width;
  job.ctb_height                         = d->ctb_height;
  job.log2_ctb_size                      = d->log2_ctb_size;
  job.log2_min_cb_size                   = d->log2_min_cb_size;
  job.log2_min_pu_size                   = d->log2_min_pu_size;
  job.log2_min_tb_size                   = d->log2_min_tb_size;
  job.min_cb_width                       = d->min_cb_width;
  job.min_pu_width                       = d->min_pu_width;
  job.min_pu_height                      = d->min_pu_height;
  job.min_tb_width                       = d->min_tb_width;
  job.bs_width                           = d->bs_width;
  job.bit_depth                          = d->bit_depth;
  job.pixel_shift                        = d->pixel_shift;
  job.chroma_format_idc                  = d->chroma_format_idc;
  job.qp_bd_offset                       = d->qp_bd_offset;
  job.max_tr_depth_intra                 = d->max_tr_depth_intra;
  job.max_tr_depth_inter                 = d->max_tr_depth_inter;
  job.log2_max_trafo_size                = d->log2_max_trafo_size;
  job.log2_max_transform_skip_block_size = d->log2_max_transform_skip_block_size;

  job.pcm_enabled                        = d->pcm_enabled;
  job.log2_min_pcm_cb_size               = d->log2_min_pcm_cb_size;
  job.log2_max_pcm_cb_size               = d->log2_max_pcm_cb_size;
  job.pcm_bit_depth                      = d->pcm_bit_depth;
  job.pcm_bit_depth_chroma               = d->pcm_bit_depth_chroma;
  job.pcm_loop_filter_disabled           = d->pcm_loop_filter_disabled;
  job.amp_enabled                        = d->amp_enabled;
  job.sao_enabled                        = d->sao_enabled;
  job.scaling_list_enabled               = d->scaling_list_enabled;
  job.sign_data_hiding_flag              = d->sign_data_hiding_flag;
  job.transform_skip_enabled_flag        = d->transform_skip_enabled_flag;
  job.transform_skip_rotation_enabled    = d->transform_skip_rotation_enabled;
  job.transform_skip_context_enabled     = d->transform_skip_context_enabled;
  job.implicit_rdpcm_enabled             = d->implicit_rdpcm_enabled;
  job.explicit_rdpcm_enabled             = d->explicit_rdpcm_enabled;
  job.persistent_rice_adaptation_enabled = d->persistent_rice_adaptation_enabled;
  job.transquant_bypass_enable_flag      = d->transquant_bypass_enable_flag;
  job.cu_qp_delta_enabled_flag           = d->cu_qp_delta_enabled_flag;
  job.diff_cu_qp_delta_depth             = d->diff_cu_qp_delta_depth;
  job.entropy_coding_sync_enabled_flag   = d->entropy_coding_sync_enabled_flag;
  job.weighted_pred_flag                 = d->weighted_pred_flag;
  job.weighted_bipred_flag               = d->weighted_bipred_flag;
  job.log2_parallel_merge_level          = d->log2_parallel_merge_level;
  job.cabac_bypass_alignment_enabled_flag = d->cabac_bypass_alignment_enabled_flag;

  job.pps_cb_qp_offset                  = d->pps_cb_qp_offset;
  job.pps_cr_qp_offset                  = d->pps_cr_qp_offset;
  job.log2_sao_offset_scale_luma        = d->log2_sao_offset_scale_luma;
  job.log2_sao_offset_scale_chroma      = d->log2_sao_offset_scale_chroma;
  job.chroma_qp_offset_list_len_minus1  = d->chroma_qp_offset_list_len_minus1;
  memcpy(job.cb_qp_offset_list, d->cb_qp_offset_list, sizeof(job.cb_qp_offset_list));
  memcpy(job.cr_qp_offset_list, d->cr_qp_offset_list, sizeof(job.cr_qp_offset_list));

  job.slice_type                         = d->slice_type;
  job.cabac_init_flag                    = d->cabac_init_flag;
  job.mvd_l1_zero_flag                   = d->mvd_l1_zero_flag;
  job.slice_temporal_mvp_enabled_flag    = d->slice_temporal_mvp_enabled_flag;
  job.collocated_list                    = d->collocated_list;
  job.collocated_ref_idx                 = d->collocated_ref_idx;
  job.max_num_merge_cand                 = d->max_num_merge_cand;
  memcpy(job.slice_sao_flag, d->slice_sao_flag, sizeof(job.slice_sao_flag));
  job.disable_deblocking_filter_flag             = d->disable_deblocking_filter_flag;
  job.slice_loop_filter_across_slices_enabled_flag = d->slice_loop_filter_across_slices_enabled_flag;
  job.cu_chroma_qp_offset_enabled_flag           = d->cu_chroma_qp_offset_enabled_flag;
  job.is_ref_frame                               = d->is_ref_frame;
  job.slice_qp                                   = d->slice_qp;
  job.slice_cb_qp_offset                         = d->slice_cb_qp_offset;
  job.slice_cr_qp_offset                         = d->slice_cr_qp_offset;
  job.beta_offset                                = d->beta_offset;
  job.tc_offset                                  = d->tc_offset;
  job.has_colocated_ref                          = d->has_colocated_ref;
  job.diff_cu_chroma_qp_offset_depth             = d->diff_cu_chroma_qp_offset_depth;
  job.poc                                        = d->poc;
  job.col_poc                                    = d->col_poc;

  job.nal_ea           = (uint64_t)(uintptr_t)d->nal_data;
  job.nal_size         = d->nal_size;
  job.rec_ea           = (uint64_t)(uintptr_t)d->rec_buf;
  job.rec_row_stride   = d->rec_row_stride;
  job.ctu_tab_ea       = (uint64_t)(uintptr_t)d->ctu_tab;
  job.vertical_bs_ea   = (uint64_t)(uintptr_t)d->vertical_bs;
  job.horizontal_bs_ea = (uint64_t)(uintptr_t)d->horizontal_bs;
  job.qp_y_tab_ea      = (uint64_t)(uintptr_t)d->qp_y_tab;
  job.is_pcm_ea        = (uint64_t)(uintptr_t)d->is_pcm;
  job.sao_ea           = (uint64_t)(uintptr_t)d->sao_ctbs;
  job.deblock_ea       = (uint64_t)(uintptr_t)d->deblock_ctbs;
  job.mv_col16_out_ea  = (uint64_t)(uintptr_t)d->mv_col16_out;
  job.mv_col16_in_ea   = (uint64_t)(uintptr_t)d->mv_col16_in;
  memcpy(job.rpl, d->rpl, sizeof(job.rpl));
  memcpy(job.col_rpl, d->col_rpl, sizeof(job.col_rpl));

  int64_t t0 = arch_get_ts();
  int r = ps3_hevc_spu_ent_frame(hd->spu, &job, d->entries, d->num_entry_points, d->sl);
  uint64_t ent_us = (uint64_t)(arch_get_ts() - t0);
  hd->win_spu_ent_us += ent_us;
  if (r == 0) {
    hd->last_ent_us  = ent_us;
    hd->last_ent_wpp = (job.entropy_coding_sync_enabled_flag && d->num_entry_points > 0u) ? 1 : 0;
    uint32_t ep[6];
    ps3_hevc_spu_get_ent_prof(hd->spu, ep);
    for (int i = 0; i < 6; i++)
      hd->win_ent_prof[i] += ep[i];
  }
  return r;
}

/* ---------- Movian Delivery & A/V Drift Helpers ---------- */

static int hevc_colorspace_from_av(enum AVColorSpace cs)
{
  switch (cs) {
    case AVCOL_SPC_BT709:      return COLOR_SPACE_BT_709;
    case AVCOL_SPC_BT470BG:
    case AVCOL_SPC_SMPTE170M:  return COLOR_SPACE_BT_601;
    case AVCOL_SPC_SMPTE240M:  return COLOR_SPACE_SMPTE_240M;
    case AVCOL_SPC_BT2020_NCL:
    case AVCOL_SPC_BT2020_CL:  return COLOR_SPACE_BT_2020;
    default:                   return COLOR_SPACE_UNSET;
  }
}

static int hevc_pixfmt_bit_depth(enum AVPixelFormat fmt)
{
  switch (fmt) {
    case AV_PIX_FMT_YUV420P10BE:
    case AV_PIX_FMT_YUV420P10LE:
      return 10;
    case AV_PIX_FMT_YUV420P12BE:
    case AV_PIX_FMT_YUV420P12LE:
      return 12;
    default:
      return 8;
  }
}

static void hevc_copy_mbm_from_mb(media_buf_meta_t *mbm, const media_buf_t *mb)
{
  copy_mbm_from_mb(mbm, mb);
}

static void hevc_update_metainfo(ps3_hevc_dec_t *hd, int w, int h, int bit_depth, int using_cell)
{
  if (hd->metainfo == NULL)
    return;
  if (hd->last_w == w && hd->last_h == h && hd->last_depth == bit_depth)
    return;

  hd->last_w     = w;
  hd->last_h     = h;
  hd->last_depth = bit_depth;

  char info[64];
  snprintf(info, sizeof(info), "HEVC %dx%d %dbit (%d SPU%s)",
           w, h, bit_depth,
           ps3_hevc_spu_active_count(hd->spu),
           using_cell ? "+RSX" : "");
  prop_set_string(hd->metainfo, info);
}

static void hevc_log_perf(ps3_hevc_dec_t *hd, int force)
{
  if (hd->win_frames == 0)
    return;
  uint32_t win_target = (hd->last_w >= 1280) ? 20u : 60u;
  if (!force && hd->win_frames < win_target)
    return;

  int64_t now = arch_get_ts();
  uint64_t now_tb = hevc_read_tb();
  uint64_t wall_us = (now > hd->win_start_us) ? (uint64_t)(now - hd->win_start_us) : 1ULL;
  uint64_t wall_tb = (now_tb > hd->win_start_tb) ? (now_tb - hd->win_start_tb) : 0ULL;
  uint64_t tb_per_ms = (wall_us >= 1000ULL && wall_tb > 0ULL) ? ((wall_tb * 1000ULL) / wall_us) : 79800ULL;
  if (tb_per_ms < 1000ULL)
    tb_per_ms = 79800ULL;
  uint64_t tb_per_x10 = tb_per_ms / 10ULL;
  if (tb_per_x10 == 0ULL)
    tb_per_x10 = 1ULL;

  uint32_t fps_x10 = (uint32_t)(((uint64_t)hd->win_frames * 10000000ULL) / wall_us);
  uint32_t dec_x10 = (uint32_t)((hd->win_dec_us / hd->win_frames) / 100ULL);
  uint32_t max_x10 = (uint32_t)(hd->win_dec_max_us / 100ULL);
  uint32_t ent_x10 = (uint32_t)((hd->win_spu_ent_us / hd->win_frames) / 100ULL);
  uint32_t rec_x10 = (uint32_t)((hd->win_spu_rec_us / hd->win_frames) / 100ULL);
  uint32_t flt_x10 = (uint32_t)((hd->win_spu_flt_us / hd->win_frames) / 100ULL);
  uint64_t cur_flt_prof[3] = { 0, 0, 0 };
  ps3_hevc_spu_get_filter_prof(hd->spu, cur_flt_prof);
  uint32_t db_x10  = (uint32_t)(((cur_flt_prof[0] - hd->last_flt_prof[0]) / hd->win_frames) / 100ULL);
  uint32_t hb_x10  = (uint32_t)(((cur_flt_prof[1] - hd->last_flt_prof[1]) / hd->win_frames) / 100ULL);
  uint32_t sao_x10 = (uint32_t)(((cur_flt_prof[2] - hd->last_flt_prof[2]) / hd->win_frames) / 100ULL);
  hd->last_flt_prof[0] = cur_flt_prof[0];
  hd->last_flt_prof[1] = cur_flt_prof[1];
  hd->last_flt_prof[2] = cur_flt_prof[2];
  uint32_t pck_x10  = (uint32_t)((hd->win_spu_pack_us / hd->win_frames) / 100ULL);
  uint32_t sw_x10   = (uint32_t)((hd->win_spu_wait_us / hd->win_frames) / 100ULL);
  uint32_t dlv_x10  = (uint32_t)((hd->win_dlv_us / hd->win_frames) / 100ULL);

  uint32_t ctu_x10   = (uint32_t)((ff_hevc_ppc_prof.ctu_tb / hd->win_frames) / tb_per_x10);
  uint32_t intra_x10 = (uint32_t)((ff_hevc_ppc_prof.intra_tb / hd->win_frames) / tb_per_x10);
  uint32_t mc_x10    = (uint32_t)((ff_hevc_ppc_prof.mc_tb / hd->win_frames) / tb_per_x10);
  uint32_t mc_px_x10 = (uint32_t)((ff_hevc_ppc_prof.mc_px_tb / hd->win_frames) / tb_per_x10);
  uint32_t tu_x10    = (uint32_t)((ff_hevc_ppc_prof.tu_tb / hd->win_frames) / tb_per_x10);
  uint32_t tx_x10    = (uint32_t)((ff_hevc_ppc_prof.tx_tb / hd->win_frames) / tb_per_x10);
  uint32_t w_cnt     = ff_hevc_ppc_prof.mc_w_cnt;

  uint32_t sfree = 0, hused = 0;
  hevc_get_mem_mb(&sfree, &hused);

  TRACE(TRACE_INFO, "PS3_HEVC",
        "[PERF] f=%u fps=%u.%u dec=%u.%ums(max=%u.%u) [ctu=%u.%u intra=%u.%u mc=%u.%u(px=%u.%u,w=%u) tu=%u.%u(tx=%u.%u)] spu_ent=%u.%ums spu_rec=%u.%ums spu_flt=%u.%ums spu_w=%u.%ums spu_pck=%u.%ums dlv=%u.%ums cell=%u lavc=%u wait=%u/%u skip=%u/%u(b=%d,k=%u) drift=%dms sys=%uMB heap=%uMB",
        hd->total_frames,
        fps_x10 / 10u, fps_x10 % 10u,
        dec_x10 / 10u, dec_x10 % 10u,
        max_x10 / 10u, max_x10 % 10u,
        ctu_x10 / 10u, ctu_x10 % 10u,
        intra_x10 / 10u, intra_x10 % 10u,
        mc_x10 / 10u, mc_x10 % 10u,
        mc_px_x10 / 10u, mc_px_x10 % 10u, w_cnt,
        tu_x10 / 10u, tu_x10 % 10u,
        tx_x10 / 10u, tx_x10 % 10u,
        ent_x10 / 10u, ent_x10 % 10u,
        rec_x10 / 10u, rec_x10 % 10u,
        flt_x10 / 10u, flt_x10 % 10u,
        sw_x10 / 10u, sw_x10 % 10u,
        pck_x10 / 10u, pck_x10 % 10u,
        dlv_x10 / 10u, dlv_x10 % 10u,
        hd->stat_cell_frames, hd->stat_lavc_frames,
        hd->stat_cell_waits, hd->stat_cell_timeouts,
        hd->stat_skip_lpf, hd->stat_skip_frame,
        (int)hd->attempt_framedrops,
        hd->stat_key_jumps,
        (int)hd->last_drift_ms, sfree, hused);

  uint32_t sp_tot   = (uint32_t)((hd->win_spu_prof[0] / hd->win_frames) / tb_per_x10);
  uint32_t sp_wtop  = (uint32_t)((hd->win_spu_prof[1] / hd->win_frames) / tb_per_x10);
  uint32_t sp_mc    = (uint32_t)((hd->win_spu_prof[2] / hd->win_frames) / tb_per_x10);
  uint32_t sp_intra = (uint32_t)((hd->win_spu_prof[3] / hd->win_frames) / tb_per_x10);
  uint32_t sp_tu    = (uint32_t)((hd->win_spu_prof[4] / hd->win_frames) / tb_per_x10);
  uint32_t sp_putl  = (uint32_t)((hd->win_spu_prof[5] / hd->win_frames) / tb_per_x10);
  uint32_t sp_ctus  = (uint32_t)(hd->win_spu_prof[6] / hd->win_frames);

  TRACE(TRACE_INFO, "PS3_HEVC",
        "[SPU_PROF] spe0: tot=%u.%u wait_top=%u.%u mc=%u.%u intra=%u.%u tu=%u.%u putl=%u.%u ctus=%u flt=(db=%u.%u,hb=%u.%u,sao=%u.%u)",
        sp_tot / 10u, sp_tot % 10u,
        sp_wtop / 10u, sp_wtop % 10u,
        sp_mc / 10u, sp_mc % 10u,
        sp_intra / 10u, sp_intra % 10u,
        sp_tu / 10u, sp_tu % 10u,
        sp_putl / 10u, sp_putl % 10u,
        sp_ctus,
        db_x10 / 10u, db_x10 % 10u,
        hb_x10 / 10u, hb_x10 % 10u,
        sao_x10 / 10u, sao_x10 % 10u);

  uint32_t ep_tot   = (uint32_t)((hd->win_ent_prof[0] / hd->win_frames) / tb_per_x10);
  uint32_t ep_resid = (uint32_t)((hd->win_ent_prof[1] / hd->win_frames) / tb_per_x10);
  uint32_t ep_bs    = (uint32_t)((hd->win_ent_prof[2] / hd->win_frames) / tb_per_x10);
  uint32_t ep_dma   = (uint32_t)((hd->win_ent_prof[3] / hd->win_frames) / tb_per_x10);
  uint32_t ep_wpp   = (uint32_t)((hd->win_ent_prof[4] / hd->win_frames) / tb_per_x10);
  uint64_t ep_sub   = hd->win_ent_prof[1] + hd->win_ent_prof[2] + hd->win_ent_prof[3] + hd->win_ent_prof[4];
  uint32_t ep_rest  = (hd->win_ent_prof[0] > ep_sub)
                      ? (uint32_t)(((hd->win_ent_prof[0] - ep_sub) / hd->win_frames) / tb_per_x10)
                      : 0u;

  TRACE(TRACE_INFO, "PS3_HEVC",
        "[ENT_PROF] ent0: tot=%u.%u resid=%u.%u bs=%u.%u wpp=%u.%u dma=%u.%u rest=%u.%u",
        ep_tot / 10u, ep_tot % 10u,
        ep_resid / 10u, ep_resid % 10u,
        ep_bs / 10u, ep_bs % 10u,
        ep_wpp / 10u, ep_wpp % 10u,
        ep_dma / 10u, ep_dma % 10u,
        ep_rest / 10u, ep_rest % 10u);

  hd->win_start_us            = now;
  hd->win_start_tb            = now_tb;
  hd->win_frames              = 0;
  hd->win_dec_us              = 0;
  hd->win_dec_max_us          = 0;
  hd->win_spu_ent_us          = 0;
  hd->win_spu_rec_us          = 0;
  hd->win_spu_flt_us          = 0;
  hd->win_spu_pack_us         = 0;
  hd->win_spu_wait_us         = 0;
  hd->win_dlv_us              = 0;
  memset(hd->win_spu_prof, 0, sizeof(hd->win_spu_prof));
  memset(hd->win_ent_prof, 0, sizeof(hd->win_ent_prof));
  ff_hevc_ppc_prof.intra_tb   = 0;
  ff_hevc_ppc_prof.mc_tb      = 0;
  ff_hevc_ppc_prof.mc_px_tb   = 0;
  ff_hevc_ppc_prof.tu_tb      = 0;
  ff_hevc_ppc_prof.tx_tb      = 0;
  ff_hevc_ppc_prof.ctu_tb     = 0;
  ff_hevc_ppc_prof.mc_w_cnt   = 0;
}

static int ps3_hevc_deliver_frame_mbm_opt(ps3_hevc_dec_t *hd, video_decoder_t *vd,
                                          AVCodecContext *ctx, AVFrame *frame,
                                          const media_codec_t *mc,
                                          const media_buf_meta_t *mbm,
                                          frame_info_t *out_fi,
                                          hevc_cell_slot_t **out_slot,
                                          int64_t *out_dlv_t0,
                                          int use_ent_pack)
{
  if (mbm->mbm_skip)
    return 0;

  if (frame->width <= 0 || frame->height <= 0)
    return 0;

  const int w = frame->width;
  const int h = frame->height;
  const int bit_depth = hevc_pixfmt_bit_depth(frame->format);
  const int chroma_idc = 1;

  frame_info_t fi;
  memset(&fi, 0, sizeof(fi));

  switch (mbm->mbm_aspect_override) {
    case 0:
    default:
      fi.fi_dar_num = w;
      fi.fi_dar_den = h;
      if (frame->sample_aspect_ratio.num > 0 && frame->sample_aspect_ratio.den > 0) {
        fi.fi_dar_num *= frame->sample_aspect_ratio.num;
        fi.fi_dar_den *= frame->sample_aspect_ratio.den;
      } else if (ctx->sample_aspect_ratio.num > 0 && ctx->sample_aspect_ratio.den > 0) {
        fi.fi_dar_num *= ctx->sample_aspect_ratio.num;
        fi.fi_dar_den *= ctx->sample_aspect_ratio.den;
      } else if (mc->sar_num > 0 && mc->sar_den > 0) {
        fi.fi_dar_num *= mc->sar_num;
        fi.fi_dar_den *= mc->sar_den;
      }
      break;
    case 1:
      fi.fi_dar_num = 4;
      fi.fi_dar_den = 3;
      break;
    case 2:
      fi.fi_dar_num = 16;
      fi.fi_dar_den = 9;
      break;
  }
  if (fi.fi_dar_num <= 0 || fi.fi_dar_den <= 0) {
    fi.fi_dar_num = w;
    fi.fi_dar_den = h;
  }

  int64_t pts = video_decoder_infer_pts(mbm, vd, frame->pict_type == AV_PICTURE_TYPE_B);
  int duration = mbm->mbm_duration;
  if (!vd_valid_duration(duration)) {
    if (vd->vd_prevpts != AV_NOPTS_VALUE && pts != AV_NOPTS_VALUE && pts > vd->vd_prevpts) {
      int64_t t = pts - vd->vd_prevpts;
      if (vd_valid_duration(t))
        vd->vd_estimated_duration = t;
    }
    duration = vd->vd_estimated_duration;
  } else {
    vd->vd_estimated_duration = duration;
  }
  if (pts != AV_NOPTS_VALUE)
    vd->vd_prevpts = pts;

  if (duration == 0 && ctx->framerate.num > 0 && ctx->framerate.den > 0)
    duration = 1000000LL * ctx->framerate.den / ctx->framerate.num;
  if (duration < 10000)
    duration = 40000;
  if (duration <= 100000)
    hd->last_frame_dur_us = duration;

  fi.fi_width       = w;
  fi.fi_height      = h;
  fi.fi_pts         = pts;
  fi.fi_epoch       = mbm->mbm_epoch;
  fi.fi_user_time   = mbm->mbm_user_time;
  fi.fi_duration    = duration;
  fi.fi_drive_clock = mbm->mbm_drive_clock;
  fi.fi_interlaced  = 0;
  fi.fi_tff         = 0;
  fi.fi_prescaled   = 0;
  fi.fi_color_space = hevc_colorspace_from_av(ctx->colorspace);

  if (pts != PTS_UNSET && pts != AV_NOPTS_VALUE) {
    hd->last_delivered_pts   = pts;
    hd->last_delivered_epoch = mbm->mbm_epoch;
  }

  /* Ensure mapped 'CELL' pool matches current video resolution */
  if (!hd->cell_pool_failed &&
      (hd->cell_pool == NULL || hd->cell_pool->width != w || hd->cell_pool->height != h)) {
    if (hd->cell_pool != NULL) {
      hts_mutex_lock(&hd->cell_pool->lock);
      cell_pool_unref_locked(hd->cell_pool);
      hd->cell_pool = NULL;
    }
    hd->cell_pool = cell_pool_create(w, h);
    if (hd->cell_pool == NULL)
      hd->cell_pool_failed = 1;
  }

  if (hd->mp != NULL && cancellable_is_cancelled(hd->mp->mp_cancellable))
    return 0;

  const int64_t dlv_t0 = arch_get_ts();
  hevc_cell_slot_t *slot = NULL;
  int pool_refs = 0;
  uint32_t busy_mask = 0;
  if (hd->cell_pool != NULL && hd->spu != NULL &&
      (frame->format == AV_PIX_FMT_YUV420P ||
       frame->format == AV_PIX_FMT_YUV420P10BE ||
       frame->format == AV_PIX_FMT_YUV420P12BE)) {
    slot = cell_pool_acquire(hd, hd->cell_pool, &pool_refs, &busy_mask);
  }

  if (slot != NULL) {
    /*
     * 6-SPE SPU Pack + 10-bit->8-bit Ordered Dither directly into
     * 1MB-aligned gcmMapMainMemory ('CELL') slot -> zero-copy RSX sample!
     */
    uint8_t *const src_data[3]    = { frame->data[0], frame->data[1], frame->data[2] };
    const int32_t src_linesize[3] = { frame->linesize[0], frame->linesize[1], frame->linesize[2] };

    const int64_t pck_t0 = arch_get_ts();
    if (use_ent_pack) {
      ps3_hevc_spu_pack_rsx_ent(hd->spu, (uint32_t)w, (uint32_t)h,
                                (uint32_t)bit_depth, (uint32_t)chroma_idc,
                                src_data, src_linesize,
                                slot->ptr, slot->pitch);
    } else {
      ps3_hevc_spu_pack_rsx(hd->spu, (uint32_t)w, (uint32_t)h,
                            (uint32_t)bit_depth, (uint32_t)chroma_idc,
                            src_data, src_linesize,
                            slot->ptr, slot->pitch);
    }
    hd->win_spu_pack_us += (uint64_t)(arch_get_ts() - pck_t0);

    fi.fi_type        = 'CELL';
    fi.fi_pix_fmt     = AV_PIX_FMT_YUV420P;
    fi.fi_u32[0]      = slot->io_off[0];
    fi.fi_u32[1]      = slot->io_off[1];
    fi.fi_u32[2]      = slot->io_off[2];
    fi.fi_pitch[0]    = slot->pitch[0];
    fi.fi_pitch[1]    = slot->pitch[1];
    fi.fi_pitch[2]    = slot->pitch[2];
    fi.fi_ref_release = cell_slot_release;
    fi.fi_ref_aux     = slot;

    hevc_update_metainfo(hd, w, h, bit_depth, 1);
    hd->stat_cell_frames++;
    hd->stat_warmup_frames++;

    if (!hd->stream_logged) {
      hd->stream_logged = 1;
      TRACE(TRACE_INFO, "PS3_HEVC",
            "[STREAM] %dx%d fmt=%d (%dbit) cs=%d fps=%d/%d engine=CELL y_io=0x%08x pitch=%d/%d src_ls=%d/%d",
            w, h, (int)frame->format, bit_depth, (int)ctx->colorspace,
            ctx->framerate.num, ctx->framerate.den,
            (unsigned)slot->io_off[0], (int)slot->pitch[0], (int)slot->pitch[1],
            frame->linesize[0], frame->linesize[1]);
    }

    if (out_fi != NULL && out_slot != NULL && out_dlv_t0 != NULL) {
      *out_fi     = fi;
      *out_slot   = slot;
      *out_dlv_t0 = dlv_t0;
      return 1;
    }

    if (video_deliver_frame(vd, &fi) != 0)
      cell_slot_release(slot);
    hd->win_dlv_us += (uint64_t)(arch_get_ts() - dlv_t0);
    return 0;
  }

  /* Avoid switching GLW video engine mid-stream if CELL pool is already active */
  if (hd->cell_pool != NULL) {
    if ((hd->mp == NULL || !cancellable_is_cancelled(hd->mp->mp_cancellable)) &&
        (hd->stat_cell_timeouts & 15u) == 1u) {
      int64_t now_us = arch_get_ts();
      int64_t glw_ts = glw_ps3_last_frame_us;
      uint32_t glw_age_ms = (glw_ts > 0 && now_us > glw_ts) ? (uint32_t)((now_us - glw_ts) / 1000) : 0u;
      uint32_t sfree = 0, hused = 0;
      hevc_get_mem_mb(&sfree, &hused);
      TRACE(TRACE_INFO, "PS3_HEVC",
            "CELL slot pool busy (timeout #%u): %dx%d refs=%d mask=0x%x/%d eof=%d hold=%d vd_hold=%d glw_hb=%u ph=%u age=%ums sys=%uMB heap=%uMB",
            hd->stat_cell_timeouts, w, h,
            pool_refs, (unsigned)busy_mask, hd->cell_pool->num_slots,
            hd->mp ? hd->mp->mp_eof : -1,
            hd->mp ? hd->mp->mp_hold_gate : -1,
            vd ? vd->vd_hold : -1,
            (unsigned)glw_ps3_frame_hb, (unsigned)glw_ps3_phase, glw_age_ms,
            sfree, hused);
    }
    hd->win_dlv_us += (uint64_t)(arch_get_ts() - dlv_t0);
    return 0;
  }

  /* Fallback: deliver AVFrame directly via Movian's standard 'LAVC' swscale/YUVP path */
  hevc_update_metainfo(hd, w, h, bit_depth, 0);
  hd->stat_lavc_frames++;
  if (!hd->stream_logged) {
    hd->stream_logged = 1;
    TRACE(TRACE_INFO, "PS3_HEVC",
          "[STREAM] %dx%d fmt=%d (%dbit) cs=%d engine=LAVC_FALLBACK",
          w, h, (int)frame->format, bit_depth, (int)ctx->colorspace);
  }
  fi.fi_type    = 'LAVC';
  fi.fi_pix_fmt = frame->format;
  fi.fi_avframe = frame;
  fi.fi_data[0] = frame->data[0];
  fi.fi_data[1] = frame->data[1];
  fi.fi_data[2] = frame->data[2];
  fi.fi_pitch[0] = frame->linesize[0];
  fi.fi_pitch[1] = frame->linesize[1];
  fi.fi_pitch[2] = frame->linesize[2];

  if (frame->format == AV_PIX_FMT_YUV420P) {
    video_deliver_frame(vd, &fi);
  } else {
    /* Let libswscale convert rare/non-420 formats if slot exhausted */
    if (vd->vd_convert_width != w || vd->vd_convert_height != h ||
        vd->vd_convert_pixfmt != frame->format ||
        vd->vd_convert_frame == NULL || vd->vd_convert_frame->data[0] == NULL) {
      sws_freeContext(vd->vd_sws);
      vd->vd_sws = sws_getContext(w, h, frame->format, w, h, AV_PIX_FMT_YUV420P,
                                  SWS_POINT, NULL, NULL, NULL);
      if (vd->vd_convert_frame == NULL)
        vd->vd_convert_frame = av_frame_alloc();
      if (vd->vd_sws == NULL || vd->vd_convert_frame == NULL) {
        vd->vd_convert_width  = 0;
        vd->vd_convert_height = 0;
        vd->vd_convert_pixfmt = AV_PIX_FMT_NONE;
        return 0;
      }
      av_frame_unref(vd->vd_convert_frame);
      vd->vd_convert_frame->width  = w;
      vd->vd_convert_frame->height = h;
      vd->vd_convert_frame->format = AV_PIX_FMT_YUV420P;
      if (av_frame_get_buffer(vd->vd_convert_frame, 32) < 0) {
        vd->vd_convert_width  = 0;
        vd->vd_convert_height = 0;
        vd->vd_convert_pixfmt = AV_PIX_FMT_NONE;
        return 0;
      }
      vd->vd_convert_width  = w;
      vd->vd_convert_height = h;
      vd->vd_convert_pixfmt = frame->format;
    }
    if (vd->vd_sws != NULL && vd->vd_convert_frame != NULL &&
        vd->vd_convert_frame->data[0] != NULL) {
      sws_scale(vd->vd_sws, (const uint8_t *const *)frame->data, frame->linesize,
                0, h, vd->vd_convert_frame->data, vd->vd_convert_frame->linesize);
      fi.fi_data[0]  = vd->vd_convert_frame->data[0];
      fi.fi_data[1]  = vd->vd_convert_frame->data[1];
      fi.fi_data[2]  = vd->vd_convert_frame->data[2];
      fi.fi_pitch[0] = vd->vd_convert_frame->linesize[0];
      fi.fi_pitch[1] = vd->vd_convert_frame->linesize[1];
      fi.fi_pitch[2] = vd->vd_convert_frame->linesize[2];
      fi.fi_pix_fmt  = AV_PIX_FMT_YUV420P;
      fi.fi_avframe  = NULL;
      hd->win_dlv_us += (uint64_t)(arch_get_ts() - dlv_t0);
      video_deliver_frame(vd, &fi);
    }
  }
  return 0;
}

/* ---------- mpv-style Proportional A/V-Sync Framedrop Controller ---------- */

static inline void hevc_note_output_frame(ps3_hevc_dec_t *hd, const AVFrame *frame)
{
  if (hd->pkts_without_output > 1) {
    int32_t dropped = hd->pkts_without_output - 1;
    hd->stat_skip_frame += (uint32_t)dropped;
    if (hd->attempt_framedrops > dropped)
      hd->attempt_framedrops -= dropped;
    else
      hd->attempt_framedrops = 0;
  }
  hd->pkts_without_output = 0;

  if (hd->key_seek_active && frame != NULL &&
      (frame->pict_type == AV_PICTURE_TYPE_I || (frame->flags & AV_FRAME_FLAG_KEY))) {
    hd->key_seek_active    = 0;
    hd->key_seek_pkts      = 0;
    hd->attempt_framedrops = 0;
    hd->key_cooldown       = 400;
  }
}

static int hevc_apply_drift_policy(ps3_hevc_dec_t *hd, AVCodecContext *ctx,
                                   const media_pipe_t *mp, const media_buf_t *mb)
{
  /* Always keep SPU async deblocking + SAO enabled so P/B-ref frames never
   * accumulate blocky artifacts; skipping happens cleanly at NAL/slice level. */
  ctx->skip_loop_filter = AVDISCARD_DEFAULT;

  if (hd->stat_warmup_frames < 15) {
    hd->attempt_framedrops  = 0;
    hd->pkts_without_output = 0;
    hd->key_seek_active     = 0;
    hd->key_seek_pkts       = 0;
    hd->key_cooldown        = 0;
    ctx->skip_frame         = AVDISCARD_DEFAULT;
    return 0;
  }

  if (hd->key_cooldown > 0)
    hd->key_cooldown--;

  /* Frame duration (clamped 10..100ms, fallback to framerate or 30fps) */
  int64_t frame_dur_us = hd->last_frame_dur_us;
  if (frame_dur_us < 10000 || frame_dur_us > 100000) {
    if (ctx->framerate.num > 0 && ctx->framerate.den > 0)
      frame_dur_us = 1000000LL * ctx->framerate.den / ctx->framerate.num;
    if (frame_dur_us < 10000 || frame_dur_us > 100000)
      frame_dur_us = 33333;
  }

  /* Prefer stashed pending frame PTS so drift isn't 1-frame stale */
  int64_t ref_vpts  = hd->last_delivered_pts;
  int     ref_epoch = hd->last_delivered_epoch;
  if (hd->pending_valid && hd->pending_mbm.mbm_pts != PTS_UNSET &&
      hd->pending_mbm.mbm_pts != AV_NOPTS_VALUE) {
    ref_vpts  = hd->pending_mbm.mbm_pts;
    ref_epoch = hd->pending_mbm.mbm_epoch;
  }

  int64_t drift = 0;
  int     have_drift = 0;
  if (mp != NULL && ref_vpts != PTS_UNSET && ref_epoch == mb->mb_epoch) {
    hts_mutex_lock((hts_mutex_t *)&mp->mp_clock_mutex);
    int64_t aclock        = mp->mp_audio_clock;
    int64_t aclock_avtime = mp->mp_audio_clock_avtime;
    int     epoch         = mp->mp_audio_clock_epoch;
    int     avdelta       = mp->mp_avdelta;
    int64_t hold_start    = mp->mp_hold_start_avtime;
    int     hold_gate     = mp->mp_hold_gate;
    hts_mutex_unlock((hts_mutex_t *)&mp->mp_clock_mutex);

    if (aclock != PTS_UNSET && aclock_avtime > 0 && epoch == ref_epoch) {
      int64_t cur_avtime = (hold_gate && hold_start > 0) ? hold_start : arch_get_ts();
      int64_t est_aclock = aclock + (cur_avtime - aclock_avtime) + avdelta;
      drift              = est_aclock - ref_vpts;
      hd->last_drift_ms  = (int32_t)(drift / 1000);
      have_drift         = 1;

      /* Tier 1 (mpv-style proportional drop budget with PS3 jitter hysteresis):
       * deadzone = 15ms; engage above 1 frame + 15ms; clear at <= 15ms. */
      const int64_t deadzone_us = 15000;
      const int64_t start_us    = frame_dur_us + deadzone_us;
      if (drift > start_us) {
        int32_t need = (int32_t)((drift - deadzone_us) / frame_dur_us);
        if (need < 1)
          need = 1;
        else if (need > 100)
          need = 100;
        if (need > hd->attempt_framedrops)
          hd->attempt_framedrops = need;
      } else if (drift <= deadzone_us) {
        hd->attempt_framedrops  = 0;
        hd->pkts_without_output = 0;
        hd->key_seek_active     = 0;
        hd->key_seek_pkts       = 0;
      }
    }
  }

  /* Honor Movian's own late-packet hint (vd_hold) without touching LPF */
  if (mb->mb_skip && hd->attempt_framedrops < 1)
    hd->attempt_framedrops = 1;

  /* Tier 2 (severe lag recovery, e.g. 60fps where AVDISCARD_NONREF is saturated):
   * Skip cleanly to the next IRAP keyframe via AVDISCARD_NONKEY, with a higher
   * threshold (1.5s) and long cooldown (400 pkts) so 30fps streams stay in smooth
   * Tier 1 and never chain-jump across GOPs. */
  if (!hd->key_seek_active && have_drift && drift > 1500000 &&
      hd->key_cooldown == 0 && hd->attempt_framedrops >= 16) {
    hd->key_seek_active = 1;
    hd->key_seek_pkts   = 0;
    hd->stat_key_jumps++;
  }

  if (hd->key_seek_active) {
    int is_key = (mb->mb_keyframe != 0) || ((mb->mb_pkt.flags & AV_PKT_FLAG_KEY) != 0);
    if (is_key) {
      /* Found next IRAP keyframe: flush stale DPB cleanly and resume full decode
       * with a fresh warmup window so the new GOP outputs frames & updates PTS. */
      ps3_hevc_wait_async(hd);
      ps3_hevc_flush_pending(hd, 0);
      avcodec_flush_buffers(ctx);
      hd->key_seek_active     = 0;
      hd->key_seek_pkts       = 0;
      hd->attempt_framedrops  = 0;
      hd->pkts_without_output = 0;
      hd->stat_warmup_frames  = 0;
      hd->key_cooldown        = 400;
      ctx->skip_frame         = AVDISCARD_DEFAULT;
      return 0;
    }
    hd->key_seek_pkts++;
    if (hd->key_seek_pkts > 300) {
      hd->key_seek_active     = 0;
      hd->key_seek_pkts       = 0;
      hd->attempt_framedrops  = 0;
      hd->pkts_without_output = 0;
      hd->key_cooldown        = 400;
      ctx->skip_frame         = AVDISCARD_DEFAULT;
      return 0;
    }
    return 1;
  } else if (hd->attempt_framedrops > 0) {
    ctx->skip_frame = AVDISCARD_NONREF;
    hd->pkts_without_output++;
  } else {
    ctx->skip_frame = AVDISCARD_DEFAULT;
  }
  return 0;
}

/* ---------- Codec Ops (Movian media_codec_t) ---------- */

static void ps3_hevc_flush(media_codec_t *mc, video_decoder_t *vd)
{
  (void)vd;
  ps3_hevc_dec_t *hd = (ps3_hevc_dec_t *)mc->opaque;
  ps3_hevc_wait_async(hd);
  ps3_hevc_flush_pending(hd, 0);
  if (hd != NULL) {
    hd->last_delivered_pts  = PTS_UNSET;
    hd->stat_warmup_frames  = 0;
    hd->attempt_framedrops  = 0;
    hd->pkts_without_output = 0;
    hd->key_seek_active     = 0;
    hd->key_seek_pkts       = 0;
    hd->key_cooldown        = 0;
    hd->last_drift_ms       = 0;
  }
  if (mc->ctx != NULL) {
    mc->ctx->skip_frame       = AVDISCARD_DEFAULT;
    mc->ctx->skip_loop_filter = AVDISCARD_DEFAULT;
    avcodec_flush_buffers(mc->ctx);
  }
}

static void ps3_hevc_close(media_codec_t *mc)
{
  ps3_hevc_dec_t *hd = (ps3_hevc_dec_t *)mc->opaque;
  if (hd == NULL)
    return;

  ps3_hevc_wait_async(hd);
  ps3_hevc_flush_pending(hd, 0);
  hevc_log_perf(hd, 1);

  if (mc->ctx != NULL) {
    ff_ps3_hevc_attach(mc->ctx, NULL, NULL);
    ff_ps3_hevc_attach_recon(mc->ctx, NULL, NULL);
    ff_ps3_hevc_attach_ent(mc->ctx, NULL, NULL);
  }

  if (hd->async_init) {
    hts_mutex_lock(&hd->async_lock);
    hd->async_quit = 1;
    hts_cond_signal(&hd->async_req_cond);
    hts_mutex_unlock(&hd->async_lock);
    hts_thread_join(&hd->async_thread);
    hts_cond_destroy(&hd->async_done_cond);
    hts_cond_destroy(&hd->async_req_cond);
    hts_mutex_destroy(&hd->async_lock);
    hd->async_init = 0;
  }

  for (int b = 0; b < 2; b++) {
    free(hd->async_vbs[b]);
    free(hd->async_hbs[b]);
    free(hd->async_qpy[b]);
    free(hd->async_pcm[b]);
    free(hd->async_db[b]);
    free(hd->async_sao[b]);
  }
  av_frame_free(&hd->pending_frame);
  av_frame_free(&hd->async_cur);
  for (int i = 0; i < HEVC_REC_MAX_REFS; i++)
    av_frame_free(&hd->async_refs[i]);

  if (hd->spu != NULL) {
    ps3_hevc_spu_destroy(hd->spu);
    hd->spu = NULL;
  }

  if (hd->cell_pool != NULL) {
    hts_mutex_lock(&hd->cell_pool->lock);
    cell_pool_unref_locked(hd->cell_pool);
    hd->cell_pool = NULL;
  }

  av_frame_free(&hd->frame);
  prop_ref_dec(hd->metainfo);
  free(hd);
  mc->opaque = NULL;
}

static void ps3_hevc_deliver_or_stash(ps3_hevc_dec_t *hd, video_decoder_t *vd,
                                      AVCodecContext *ctx, AVFrame *frame,
                                      const media_codec_t *mc)
{
  uintptr_t reorder_idx = ((uintptr_t)frame->opaque) & VIDEO_DECODER_REORDER_MASK;
  const media_buf_meta_t *mbm = &vd->vd_reorder[reorder_idx];

  /* First 3 frames (VERIFY/warmup) or fallback without async worker deliver synchronously */
  if (!hd->async_init || hd->total_frames <= 3) {
    ps3_hevc_wait_async(hd);
    ps3_hevc_flush_pending(hd, 1);
    ps3_hevc_deliver_frame_mbm(hd, vd, ctx, frame, mc, mbm);
    return;
  }

  if (hd->pending_valid) {
    ps3_hevc_wait_async(hd);
    ps3_hevc_flush_pending(hd, 1);
  }
  av_frame_unref(hd->pending_frame);
  av_frame_move_ref(hd->pending_frame, frame);
  hd->pending_vd    = vd;
  hd->pending_ctx   = ctx;
  hd->pending_mc    = mc;
  hd->pending_mbm   = *mbm;
  hd->pending_valid = 1;
}

static void ps3_hevc_decode(media_codec_t *mc, video_decoder_t *vd,
                            media_queue_t *mq, media_buf_t *mb, int reqsize)
{
  (void)reqsize;
  ps3_hevc_dec_t *hd = (ps3_hevc_dec_t *)mc->opaque;
  AVCodecContext *ctx = mc->ctx;

  if (hd->metainfo == NULL && mq != NULL)
    hd->metainfo = prop_ref_inc(mq->mq_prop_codec);

  if (mb->mb_data == NULL || mb->mb_size == 0) {
    /* EOF / Drain remaining DPB frames */
    avcodec_send_packet(ctx, NULL);
    for (;;) {
      if (hd->mp != NULL && cancellable_is_cancelled(hd->mp->mp_cancellable))
        break;
      avgtime_start(&vd->vd_decode_time);
      int r = avcodec_receive_frame(ctx, hd->frame);
      if (mq != NULL)
        avgtime_stop(&vd->vd_decode_time, mq->mq_prop_decode_avg, mq->mq_prop_decode_peak);
      if (r != 0)
        break;
      ps3_hevc_wait_async(hd);
      ps3_hevc_flush_pending(hd, 1);
      uintptr_t ridx = ((uintptr_t)hd->frame->opaque) & VIDEO_DECODER_REORDER_MASK;
      ps3_hevc_deliver_frame_mbm(hd, vd, ctx, hd->frame, mc, &vd->vd_reorder[ridx]);
      av_frame_unref(hd->frame);
    }
    ps3_hevc_wait_async(hd);
    ps3_hevc_flush_pending(hd, (hd->mp == NULL || !cancellable_is_cancelled(hd->mp->mp_cancellable)));
    avcodec_flush_buffers(ctx);
    return;
  }

  if (hevc_apply_drift_policy(hd, ctx, mc->mp, mb)) {
    hd->stat_skip_frame++;
    return;
  }

  hevc_copy_mbm_from_mb(&vd->vd_reorder[vd->vd_reorder_ptr], mb);
  mb->mb_pkt.opaque = (void *)(uintptr_t)vd->vd_reorder_ptr;
  vd->vd_reorder_ptr = (vd->vd_reorder_ptr + 1) & VIDEO_DECODER_REORDER_MASK;

  avgtime_start(&vd->vd_decode_time);
  int64_t dec_t0 = arch_get_ts();
  int ret = avcodec_send_packet(ctx, &mb->mb_pkt);
  if (ret == AVERROR(EAGAIN)) {
    for (;;) {
      int r = avcodec_receive_frame(ctx, hd->frame);
      if (mq != NULL)
        avgtime_stop(&vd->vd_decode_time, mq->mq_prop_decode_avg, mq->mq_prop_decode_peak);
      if (r != 0)
        break;
      uint64_t dt = (uint64_t)(arch_get_ts() - dec_t0);
      hd->win_dec_us += dt;
      if (dt > hd->win_dec_max_us)
        hd->win_dec_max_us = dt;
      hd->total_frames++;
      hd->win_frames++;
      hevc_note_output_frame(hd, hd->frame);
      ps3_hevc_deliver_or_stash(hd, vd, ctx, hd->frame, mc);
      av_frame_unref(hd->frame);
      hevc_log_perf(hd, 0);
      avgtime_start(&vd->vd_decode_time);
      dec_t0 = arch_get_ts();
    }
    ret = avcodec_send_packet(ctx, &mb->mb_pkt);
  }

  if (ret < 0 && ret != AVERROR_EOF) {
    if (mq != NULL)
      avgtime_stop(&vd->vd_decode_time, mq->mq_prop_decode_avg, mq->mq_prop_decode_peak);
    static uint32_t send_err_cnt = 0;
    if ((send_err_cnt++ & 63u) == 0u)
      TRACE(TRACE_ERROR, "PS3_HEVC", "avcodec_send_packet failed ret=%d (cnt=%u)", ret, send_err_cnt);
    return;
  }

  for (;;) {
    int r = avcodec_receive_frame(ctx, hd->frame);
    if (mq != NULL)
      avgtime_stop(&vd->vd_decode_time, mq->mq_prop_decode_avg, mq->mq_prop_decode_peak);
    if (r != 0)
      break;
    uint64_t dt = (uint64_t)(arch_get_ts() - dec_t0);
    hd->win_dec_us += dt;
    if (dt > hd->win_dec_max_us)
      hd->win_dec_max_us = dt;
    hd->total_frames++;
    hd->win_frames++;
    hevc_note_output_frame(hd, hd->frame);
    ps3_hevc_deliver_or_stash(hd, vd, ctx, hd->frame, mc);
    av_frame_unref(hd->frame);
    hevc_log_perf(hd, 0);
    avgtime_start(&vd->vd_decode_time);
    dec_t0 = arch_get_ts();
  }
  sysThreadYield();
}

static int ps3_hevc_codec_create(media_codec_t *mc, const media_codec_params_t *mcp,
                                 media_pipe_t *mp)
{
  if (mc->codec_id != AV_CODEC_ID_HEVC || mp == NULL)
    return 1;

  const AVCodec *codec = avcodec_find_decoder(AV_CODEC_ID_HEVC);
  if (codec == NULL)
    return 1;

  ps3_hevc_dec_t *hd = calloc(1, sizeof(*hd));
  if (hd == NULL)
    return 1;
  hd->mp = mp;

  hd->frame = av_frame_alloc();
  if (hd->frame == NULL) {
    free(hd);
    return 1;
  }

  hd->spu = ps3_hevc_spu_create(HEVC_SPU_MAX_SPES);
  if (hd->spu == NULL) {
    TRACE(TRACE_INFO, "PS3_HEVC", "SPU pool creation failed; falling back to software HEVC");
    av_frame_free(&hd->frame);
    free(hd);
    return 1;
  }

  AVCodecContext *ctx = avcodec_alloc_context3(codec);
  if (ctx == NULL) {
    ps3_hevc_spu_destroy(hd->spu);
    av_frame_free(&hd->frame);
    free(hd);
    return 1;
  }

  ctx->codec_id     = AV_CODEC_ID_HEVC;
  ctx->codec_type   = AVMEDIA_TYPE_VIDEO;
  ctx->thread_count = 1;
  ctx->flags       |= AV_CODEC_FLAG_COPY_OPAQUE;

  if (mcp != NULL) {
    if (mcp->width > 0 && mcp->height > 0) {
      ctx->width  = mcp->width;
      ctx->height = mcp->height;
    }
    if (mcp->extradata != NULL && mcp->extradata_size > 0) {
      ctx->extradata = av_mallocz((size_t)mcp->extradata_size + AV_INPUT_BUFFER_PADDING_SIZE);
      if (ctx->extradata != NULL) {
        memcpy(ctx->extradata, mcp->extradata, (size_t)mcp->extradata_size);
        ctx->extradata_size = mcp->extradata_size;
      }
    }
  }

  char st_report[192];
  int st_fails = ff_hevc_ppc_selftest(st_report, (int)sizeof(st_report));
  TRACE(st_fails ? TRACE_ERROR : TRACE_INFO, "PS3_HEVC",
        "[SELFTEST] %s", st_report);

  if (avcodec_open2(ctx, codec, NULL) < 0) {
    TRACE(TRACE_ERROR, "PS3_HEVC", "avcodec_open2(HEVC) failed");
    avcodec_free_context(&ctx);
    ps3_hevc_spu_destroy(hd->spu);
    av_frame_free(&hd->frame);
    free(hd);
    return 1;
  }

  ff_ps3_hevc_set_verify_log(ps3_hevc_verify_log_cb);
  ff_ps3_hevc_attach(ctx, ps3_hevc_spu_filter_cb, hd);
  ff_ps3_hevc_attach_recon(ctx, ps3_hevc_spu_recon_cb, hd);
  ff_ps3_hevc_attach_ent(ctx, ps3_hevc_spu_ent_cb, hd);
  hd->win_start_us       = arch_get_ts();
  hd->win_start_tb       = hevc_read_tb();
  hd->last_delivered_pts = PTS_UNSET;
  ff_hevc_ppc_prof.intra_tb = 0;
  ff_hevc_ppc_prof.mc_tb    = 0;
  ff_hevc_ppc_prof.mc_px_tb = 0;
  ff_hevc_ppc_prof.tu_tb    = 0;
  ff_hevc_ppc_prof.tx_tb    = 0;
  ff_hevc_ppc_prof.ctu_tb   = 0;
  ff_hevc_ppc_prof.mc_w_cnt = 0;

  mc->ctx            = ctx;
  mc->opaque         = hd;
  mc->decode         = ps3_hevc_decode;
  mc->flush          = ps3_hevc_flush;
  mc->close          = ps3_hevc_close;
  mc->mc_accelerated = 1;

  hd->pending_frame = av_frame_alloc();
  hd->async_cur     = av_frame_alloc();
  int ref_alloc_ok  = (hd->pending_frame != NULL && hd->async_cur != NULL);
  for (int i = 0; i < HEVC_REC_MAX_REFS; i++) {
    hd->async_refs[i] = av_frame_alloc();
    if (hd->async_refs[i] == NULL)
      ref_alloc_ok = 0;
  }
  if (ref_alloc_ok) {
    hts_mutex_init(&hd->async_lock);
    hts_cond_init(&hd->async_req_cond, &hd->async_lock);
    hts_cond_init(&hd->async_done_cond, &hd->async_lock);
    hts_thread_create_joinable("hevc_spu_async", &hd->async_thread,
                               ps3_hevc_async_worker, hd, THREAD_PRIO_VDEC);
    hd->async_init = 1;
  }

  TRACE(TRACE_INFO, "PS3_HEVC", "Opened [%s] (%d SPEs)",
        HEVC_BUILD_MARKER, ps3_hevc_spu_active_count(hd->spu));
  return 0;
}

/* Registered at priority 110 (after hardware ps3_vdec @ 100, before generic libav @ 1000) */
REGISTER_CODEC(NULL, ps3_hevc_codec_create, 110);
