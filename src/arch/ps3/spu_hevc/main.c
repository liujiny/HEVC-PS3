/*
 * Cell SPU HEVC Offload Worker Entry Point
 *
 * Mailbox protocol modeled after TEE-Vanced-PS3 (`tv9_plat_ps3.c`):
 *   - PPU passes 32-bit job EA upper/lower halves via initial thread arg or mailbox
 *   - Wait for command sequence trigger via spu_read_in_mbox():
 *       arg_hi = spu_read_in_mbox(), arg_lo = spu_read_in_mbox()
 *       EA == 0 => terminate cleanly via spu_thread_exit(0)
 *       Otherwise DMA in 128-byte `hevc_spu_job_t`, execute command,
 *       report decrementer ticks via spu_thread_send_event(HEVC_SPU_EVENT_PORT, ...).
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
#include <spu_intrinsics.h>
#include <spu_mfcio.h>
#include <sys/spu_event.h>
#include <sys/spu_thread.h>

#include "hevc_spu_job.h"
#include "spu_dma.h"

void hevc_spu_deblock_v(const hevc_spu_job_t *j);
void hevc_spu_deblock_h(const hevc_spu_job_t *j);
void hevc_spu_deblock_vh(const hevc_spu_job_t *j);
void hevc_spu_sao_rows(const hevc_spu_job_t *j);
void hevc_spu_pack_rsx(const hevc_spu_job_t *j);
void hevc_spu_recon_rows(const hevc_spu_job_t *j);

static hevc_spu_job_t ls_job __attribute__((aligned(128)));

static inline uint32_t read_dec(void)
{
  return (uint32_t)spu_readch(SPU_RdDec);
}

int main(uint64_t arg0, uint64_t arg1, uint64_t arg2, uint64_t arg3)
{
  (void)arg0;
  (void)arg1;
  (void)arg2;
  (void)arg3;

#ifdef __SPU__
  /* Start Cell SPU decrementer if LV2 initialized it stopped at 0 */
  if (spu_readch(SPU_RdDec) == 0u)
    spu_writech(SPU_WrDec, 0xFFFFFFFFu);
#endif

  for (;;) {
    uint32_t hi = spu_read_in_mbox();
    uint32_t lo = spu_read_in_mbox();
    uint64_t job_ea = ((uint64_t)hi << 32) | (uint64_t)lo;

    if (job_ea == 0ULL)
      break;

    uint32_t t0 = read_dec();
    spu_dma_get_sync(&ls_job, job_ea, sizeof(ls_job), SPU_DMA_TAG);

    if (ls_job.cmd == HEVC_SPU_CMD_STOP)
      break;

    uint32_t status = 0;
    switch (ls_job.cmd) {
      case HEVC_SPU_CMD_DEBLOCK_V:
        hevc_spu_deblock_v(&ls_job);
        break;
      case HEVC_SPU_CMD_DEBLOCK_H:
        hevc_spu_deblock_h(&ls_job);
        break;
      case HEVC_SPU_CMD_DEBLOCK_VH:
        hevc_spu_deblock_vh(&ls_job);
        break;
      case HEVC_SPU_CMD_SAO_ROWS:
        hevc_spu_sao_rows(&ls_job);
        break;
      case HEVC_SPU_CMD_PACK_RSX:
        hevc_spu_pack_rsx(&ls_job);
        break;
      case HEVC_SPU_CMD_RECON_ROWS:
        hevc_spu_recon_rows(&ls_job);
        break;
      default:
        status = 1;
        break;
    }

    uint32_t t1 = read_dec();
    uint32_t elapsed = t0 - t1; /* Cell SPU decrementer counts down at ~79.8 MHz */

    mfc_sync(0);
    spu_dsync();
    spu_thread_send_event(HEVC_SPU_EVENT_PORT, HEVC_SPU_ANSWER(ls_job.seq, status), elapsed);
  }

  spu_thread_exit(0);
  return 0;
}
