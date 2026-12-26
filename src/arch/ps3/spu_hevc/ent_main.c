/*
 * Cell SPU HEVC Entropy Decoder Worker Entry Point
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
#include <spu_intrinsics.h>
#include <spu_mfcio.h>
#include <sys/spu_event.h>
#include <sys/spu_thread.h>

#include "hevc_ent_job.h"
#include "spu_dma.h"

int hevc_spu_ent_run(const hevc_ent_job_t *j);
void hevc_spu_pack_rsx(const hevc_spu_job_t *j);
#define HEVC_SAO_ENT
#include "hevc_spu_sao.c"

static hevc_ent_job_t ls_ent_job __attribute__((aligned(128)));
typedef char hevc_chk_pack_job_fits[(sizeof(hevc_ent_pack_job_t) <= sizeof(hevc_ent_job_t)) ? 1 : -1];
typedef char hevc_chk_pack_cmd_off[(offsetof(hevc_ent_pack_job_t, cmd) == offsetof(hevc_ent_job_t, cmd)) ? 1 : -1];
typedef char hevc_chk_pack_seq_off[(offsetof(hevc_ent_pack_job_t, seq) == offsetof(hevc_ent_job_t, seq)) ? 1 : -1];

int main(uint64_t arg0, uint64_t arg1, uint64_t arg2, uint64_t arg3)
{
  (void)arg0;
  (void)arg1;
  (void)arg2;
  (void)arg3;

  for (;;) {
    uint32_t hi = spu_read_in_mbox();
    uint32_t lo = spu_read_in_mbox();
    uint64_t job_ea = ((uint64_t)hi << 32) | (uint64_t)lo;

    if (job_ea == 0ULL)
      break;

    spu_dma_get_sync(&ls_ent_job, job_ea, sizeof(ls_ent_job), SPU_DMA_TAG);
    if (ls_ent_job.cmd == HEVC_ENT_CMD_STOP)
      break;

    uint32_t t0 = (uint32_t)spu_readch(SPU_RdDec);
    uint32_t status = 0;
    if (ls_ent_job.cmd == HEVC_ENT_CMD_FRAME) {
      int rr = hevc_spu_ent_run(&ls_ent_job);
      status = (rr < 0) ? (uint32_t)(-rr & 0xFFFF) : 0u;
    } else if (ls_ent_job.cmd == HEVC_ENT_CMD_PACK_RSX) {
      const hevc_ent_pack_job_t *pj = (const hevc_ent_pack_job_t *)(const void *)&ls_ent_job;
      hevc_spu_pack_rsx(&pj->pack);
    } else if (ls_ent_job.cmd == HEVC_ENT_CMD_SAO_ROWS) {
      const hevc_ent_pack_job_t *pj = (const hevc_ent_pack_job_t *)(const void *)&ls_ent_job;
      hevc_spu_sao_rows(&pj->pack);
    } else {
      status = 1u;
    }
    uint32_t t1 = (uint32_t)spu_readch(SPU_RdDec);

    mfc_sync(0);
    spu_dsync();
    spu_thread_send_event(HEVC_ENT_EVENT_PORT,
                          HEVC_ENT_ANSWER(ls_ent_job.seq, status),
                          t0 - t1);
  }

  spu_thread_exit(0);
  return 0;
}
